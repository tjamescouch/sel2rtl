"""slice: compile a SEL recurrence into fixed-point Verilog -- stage 1.

A SEL recurrence is already a register update: in

    ph[t] = ph[t-1] + om[t-1] + kp * sin(y[t-1] - ph[t-1])

`ph` is a register, `y` is an input sampled on the clock edge, and the
right-hand side is the logic between them. slice reads the .sel file's
own syntax tree (no per-model code), lowers the named function to a
fixed-point op graph, and emits the integer reference and the Verilog
from that one lowering. Two modes:

  post-training  the sidecar names a selection to SOLVE; the witness's
                 values become hardware constants (gains, weights).
  pre-training   no solve: the learning step is itself a recurrence in
                 the program, so the weights become registers and the
                 chip keeps updating them, one step per clock.

Honesty rules (the compiler-for-SEL note, 17 Dec 2026):
  - it reads the program: change the equation, the hardware changes;
  - it refuses what it cannot compile, naming the construct and the
    definition it sits in (sel's nodes carry no line numbers yet);
  - the integer reference and the RTL come from the SAME lowering, so
    bit-exactness alone cannot catch a lowering bug -- every build is
    also checked against SEL's own float answer, and that check is the
    one that matters;
  - EVERY register must track a float run of the same graph (F60): wrap
    or blow-up in a register the sidecar never names is a refusal, a
    non-finite error is a refusal, and a constant, base case or stream
    sample that does not fit the word is refused before anything runs;
  - sin is a 1024-entry table indexed by (x * K) >> 2F mod 1024 with
    K = round(1024/(2*pi) * 2^F): bit-exact between reference and RTL
    by construction, and only approximately 2*pi-periodic for large
    arguments -- stated here, not hidden.

Supported today: scalar recurrences over + - * and sin, same-step
helper wires, streams sampled at t-1, constants from the sidecar or a
witness. Everything else is a refusal, each with a test.
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))

import sel  # noqa: E402
import sel.nodes as N  # noqa: E402
from sel.parser import parse  # noqa: E402

SINN = 1024


class Refuse(Exception):
    """slice never guesses: unsupported input is named and refused."""


# ---------------------------------------------------------------- op graph
@dataclasses.dataclass(frozen=True)
class Op:
    kind: str                  # const | in | reg | wire | add | sub | mul | neg | sin
    a: object = None
    b: object = None


def _is_prev(idx, tname):
    return (isinstance(idx, N.BinOp) and idx.op == "-"
            and isinstance(idx.left, N.Name) and idx.left.id == tname
            and isinstance(idx.right, N.Num) and idx.right.text == "1")


def _is_now(idx, tname):
    return isinstance(idx, N.Name) and idx.id == tname


def lower(expr, ctx, where_of: str):
    """SEL expression -> op tree. ctx: name -> ('const', v) | ('stream',)
    | ('reg',) | ('wire',); where_of names the definition for refusals."""
    if isinstance(expr, N.Num):
        return Op("const", float(expr.text))
    if isinstance(expr, N.Name):
        k = ctx.get(expr.id)
        if k is None:
            raise Refuse(f"unknown name '{expr.id}' in the definition of '{where_of}'")
        if k[0] == "const":
            return Op("const", k[1])
        raise Refuse(f"'{expr.id}' used without an index in the definition of "
                     f"'{where_of}' -- streams and state are sampled as x[t-1]")
    if isinstance(expr, N.Index):
        if not isinstance(expr.base, N.Name) or len(expr.args) != 1:
            raise Refuse(f"only simple x[t-1] / x[t] indexing compiles "
                         f"(in the definition of '{where_of}')")
        name, idx, tname = expr.base.id, expr.args[0], ctx["__t__"][1]
        k = ctx.get(name)
        if k is None:
            raise Refuse(f"unknown name '{name}' in the definition of '{where_of}'")
        if _is_prev(idx, tname):
            if k[0] == "stream":
                return Op("in", name)
            if k[0] in ("reg", "wire"):
                return Op("reg", name)     # previous value: always the register
        if _is_now(idx, tname):
            if k[0] == "wire":
                return Op("wire", name)
            raise Refuse(f"'{name}[{tname}]' refers to the value being computed "
                         f"this step; only helper wires may be read at [{tname}] "
                         f"(in the definition of '{where_of}')")
        raise Refuse(f"cannot compile the lag in '{name}[...]' (in the definition "
                     f"of '{where_of}'): only [{tname}-1] and [{tname}] are supported")
    if isinstance(expr, N.BinOp):
        if expr.op in ("+", "-", "*"):
            a = lower(expr.left, ctx, where_of)
            b = lower(expr.right, ctx, where_of)
            kind = {"+": "add", "-": "sub", "*": "mul"}[expr.op]
            return Op(kind, a, b)
        raise Refuse(f"cannot compile '{expr.op}' (in the definition of "
                     f"'{where_of}'): supported operators are + - *")
    if isinstance(expr, N.Neg):
        return Op("neg", lower(expr.expr, ctx, where_of))
    if isinstance(expr, N.Call):
        fn = expr.fn.id if isinstance(expr.fn, N.Name) else None
        if fn == "sin" and len(expr.args) == 1:
            return Op("sin", lower(expr.args[0], ctx, where_of))
        raise Refuse(f"cannot compile the call to '{fn}' (in the definition of "
                     f"'{where_of}'): sin is the only supported function")
    raise Refuse(f"cannot compile a {type(expr).__name__} node "
                 f"(in the definition of '{where_of}')")


# ------------------------------------------------------------------ front
@dataclasses.dataclass
class Design:
    name: str
    width: int
    frac: int
    streams: list
    consts: dict               # name -> float
    wires: list                # (name, Op) in evaluation order
    regs: list                 # (name, Op, base_float)
    src: str


def read_function(src: str, fn_name: str, streams: list, consts: dict,
                  width: int, frac: int, name: str) -> Design:
    mod = parse(src)
    fns = [d for d in mod if getattr(d, "name", None) == fn_name
           and getattr(d, "params", None) is not None]
    if not fns:
        raise Refuse(f"no function named '{fn_name}' in the program")
    fn = fns[0]
    for p in fn.params:
        if p not in streams and p not in consts:
            raise Refuse(f"parameter '{p}' of '{fn_name}' is neither a stream "
                         "nor a constant in the sidecar")

    bodies, bases, order = {}, {}, []
    tname = None
    for d in fn.where:
        if d.params is not None or d.index is None:
            raise Refuse(f"only indexed definitions compile; '{d.name}' "
                         f"(in '{fn_name}') is not one")
        idx = d.index[0]
        if isinstance(idx, N.BindIn):
            if tname is None:
                tname = idx.name
            elif idx.name != tname:
                raise Refuse(f"all recurrences must share one index; '{d.name}' "
                             f"uses '{idx.name}', others use '{tname}'")
            bodies[d.name] = d.body
            order.append(d.name)
        elif isinstance(idx, N.Num) and idx.text == "0":
            bases[d.name] = d.body
        else:
            raise Refuse(f"the base case of '{d.name}' must be [0] = value")
    if tname is None:
        raise Refuse(f"'{fn_name}' has no recurrence to compile")

    # every recurrence is a register. A same-step helper (e[t] used by
    # w[t]) is refused because SEL itself refuses to evaluate it -- and
    # a build that SEL cannot evaluate cannot be checked against SEL's
    # own answer, which is the check that matters. Inline the helper.
    regs = [n for n in order if n in bases]
    for n in order:
        if n not in bases:
            raise Refuse(f"'{n}' (in '{fn_name}') has no base case: same-step "
                         "helpers cannot be checked against SEL's own answer "
                         "(SEL refuses them too) -- inline the expression")
    wires = []

    ctx = {"__t__": ("t", tname)}
    for s in streams:
        ctx[s] = ("stream",)
    for c, v in consts.items():
        ctx[c] = ("const", float(v))
    for n in regs:
        ctx[n] = ("reg",)

    base_vals = {}
    for n in regs:
        b = bases[n]
        op = lower(b, ctx, f"{n}[0]")
        if op.kind != "const":
            raise Refuse(f"the base case of '{n}' must be a constant")
        base_vals[n] = op.a

    wire_ops = [(n, lower(bodies[n], ctx, n)) for n in wires]
    reg_ops = [(n, lower(bodies[n], ctx, n), base_vals[n]) for n in regs]
    return Design(name=name, width=width, frac=frac, streams=list(streams),
                  consts={k: float(v) for k, v in consts.items()},
                  wires=wire_ops, regs=reg_ops, src=src)


# -------------------------------------------------------- integer reference
def _mask(v, w):
    m = (1 << w) - 1
    v &= m
    return v - (1 << w) if v >> (w - 1) else v


def _q(x, f):
    return int(round(x * (1 << f)))


def _sin_lut(f):
    return [_q(math.sin(2 * math.pi * i / SINN), f) for i in range(SINN)]


def reference_run(d: Design, stream_vals: dict) -> dict:
    """Run the lowered graph in exact integers, masked to the hardware
    width after every op -- the program the RTL must match bit for bit."""
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    K = _q(SINN / (2 * math.pi), f)
    steps = len(next(iter(stream_vals.values())))
    state = {n: _mask(_q(b, f), w) for n, _, b in d.regs}
    trace = {n: [] for n, _, _ in d.regs}

    def ev(op, ins, wv):
        if op.kind == "const":
            return _mask(_q(op.a, f), w)
        if op.kind == "in":
            return ins[op.a]
        if op.kind == "reg":
            return state[op.a]
        if op.kind == "wire":
            return wv[op.a]
        if op.kind == "add":
            return _mask(ev(op.a, ins, wv) + ev(op.b, ins, wv), w)
        if op.kind == "sub":
            return _mask(ev(op.a, ins, wv) - ev(op.b, ins, wv), w)
        if op.kind == "mul":
            return _mask((ev(op.a, ins, wv) * ev(op.b, ins, wv)) >> f, w)
        if op.kind == "neg":
            return _mask(-ev(op.a, ins, wv), w)
        if op.kind == "sin":
            x = ev(op.a, ins, wv)
            return lut[((x * K) >> (2 * f)) & (SINN - 1)]
        raise AssertionError(op.kind)

    for t in range(steps):
        ins = {s: _mask(_q(stream_vals[s][t], f), w) for s in d.streams}
        wv = {}
        for n, op in d.wires:
            wv[n] = ev(op, ins, wv)
        nxt = {n: ev(op, ins, wv) for n, op, _ in d.regs}
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


def float_run(d: Design, stream_vals: dict) -> dict:
    """The same lowered graph in float64, nothing masked: what the fixed
    datapath approximates. Comparing EVERY register's fixed trace with
    this catches wrap or drift in registers that the sidecar's
    float_check never names (F60)."""
    steps = len(next(iter(stream_vals.values())))
    state = {n: float(b) for n, _, b in d.regs}
    trace = {n: [] for n, _, _ in d.regs}

    def ev(op, ins, wv):
        if op.kind == "const":
            return float(op.a)
        if op.kind == "in":
            return ins[op.a]
        if op.kind == "reg":
            return state[op.a]
        if op.kind == "wire":
            return wv[op.a]
        if op.kind == "add":
            return ev(op.a, ins, wv) + ev(op.b, ins, wv)
        if op.kind == "sub":
            return ev(op.a, ins, wv) - ev(op.b, ins, wv)
        if op.kind == "mul":
            return ev(op.a, ins, wv) * ev(op.b, ins, wv)
        if op.kind == "neg":
            return -ev(op.a, ins, wv)
        if op.kind == "sin":
            return math.sin(ev(op.a, ins, wv))
        raise AssertionError(op.kind)

    for ti in range(steps):
        ins = {s: float(stream_vals[s][ti]) for s in d.streams}
        wv = {}
        for n, op in d.wires:
            wv[n] = ev(op, ins, wv)
        nxt = {n: ev(op, ins, wv) for n, op, _ in d.regs}
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


# ------------------------------------------------------------------ verilog
def emit_verilog(d: Design) -> str:
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    K = _q(SINN / (2 * math.pi), f)
    tmp, lines = [0], []

    def ev(op) -> str:
        if op.kind == "const":
            v = _mask(_q(op.a, f), w)
            return f"{w}'sd{v}" if v >= 0 else f"-{w}'sd{-v}"
        if op.kind == "in":
            return f"in_{op.a}"
        if op.kind == "reg":
            return f"r_{op.a}"
        if op.kind == "wire":
            return f"w_{op.a}"
        if op.kind in ("add", "sub"):
            # own wire of the word width: written inline inside a wider
            # product or the sine index, the carry survives in Verilog
            # where the reference has already masked it away (F61)
            sym = "+" if op.kind == "add" else "-"
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = {a} {sym} {b};")
            return n
        if op.kind == "neg":
            a = ev(op.a)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = -{a};")
            return n
        if op.kind == "mul":
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"p_{tmp[0]}"
            lines.append(f"  wire signed [{2 * w - 1}:0] {n} = {a} * {b};")
            lines.append(f"  wire signed [{w - 1}:0] {n}s = {n} >>> {f};")
            return f"{n}s"
        if op.kind == "sin":
            x = ev(op.a)
            tmp[0] += 1
            n = f"s_{tmp[0]}"
            lines.append(f"  wire signed [{2 * w + 31}:0] {n}a = {x} * SINK;")
            lines.append(f"  wire [9:0] {n}i = {n}a >>> {2 * f};")
            lines.append(f"  wire signed [{w - 1}:0] {n} = slut[{n}i];")
            return n
        raise AssertionError(op.kind)

    ports = ["  input clk", "  input rst"]
    ports += [f"  input signed [{w - 1}:0] in_{s}" for s in d.streams]
    ports += [f"  output reg signed [{w - 1}:0] r_{n}" for n, _, _ in d.regs]
    head = (f"// generated by sel2rtl slice from SEL source -- do not edit\n"
            f"// Q{w - f}.{f}; sin: {SINN}-entry table, index (x*K)>>2F mod {SINN}\n"
            f"module {d.name}(\n" + ",\n".join(ports) + "\n);\n")
    body = []
    if any(_has_sin(op) for _, op in d.wires) or \
       any(_has_sin(op) for _, op, _ in d.regs):
        body.append(f"  localparam signed [31:0] SINK = {K};")
        body.append(f"  reg signed [{w - 1}:0] slut [0:{SINN - 1}];")
        body.append("  integer gi;")
        body.append("  initial begin")
        for i in range(0, SINN, 8):
            vals = " ".join(f"slut[{i + j}]={lut[i + j]};" for j in range(8))
            body.append(f"    {vals}")
        body.append("  end")

    for n, op in d.wires:
        rhs = ev(op)
        lines.append(f"  wire signed [{w - 1}:0] w_{n} = {rhs};")
    nxt = []
    for n, op, _ in d.regs:
        rhs = ev(op)
        lines.append(f"  wire signed [{w - 1}:0] n_{n} = {rhs};")
        nxt.append(n)

    seq = ["  always @(posedge clk) begin", "    if (rst) begin"]
    for n, _, b in d.regs:
        v = _mask(_q(b, d.frac), w)
        lit = f"{w}'sd{v}" if v >= 0 else f"-{w}'sd{-v}"
        seq.append(f"      r_{n} <= {lit};")
    seq.append("    end else begin")
    for n in nxt:
        seq.append(f"      r_{n} <= n_{n};")
    seq += ["    end", "  end"]
    return head + "\n".join(body + lines + seq) + "\nendmodule\n"


def _has_sin(op) -> bool:
    if not isinstance(op, Op):
        return False
    return op.kind == "sin" or _has_sin(op.a) or _has_sin(op.b)


def mul_count(d: Design) -> int:
    n = [0]

    def walk(op):
        if not isinstance(op, Op):
            return
        if op.kind in ("mul", "sin"):
            n[0] += 1
        walk(op.a)
        walk(op.b)

    for _, op in d.wires:
        walk(op)
    for _, op, _ in d.regs:
        walk(op)
    return n[0]


# -------------------------------------------------------------- testbench
def emit_tb(d: Design, trace: dict, stream_vals: dict, steps: int) -> str:
    """owaveform's dialect: no declaration initializers, no `timescale;
    everything starts in one initial block. The same testbench feeds
    Icarus, so the referees never see different stimulus."""
    w, f = d.width, d.frac
    decls, init = [], []
    for s_ in d.streams:
        decls.append(f"  reg signed [{w - 1}:0] m_{s_} [0:{steps - 1}];")
    for n in trace:
        decls.append(f"  reg signed [{w - 1}:0] e_{n} [0:{steps - 1}];")
    for s_ in d.streams:
        for t, x in enumerate(stream_vals[s_]):
            v = _mask(_q(x, f), w)
            init.append(f"    m_{s_}[{t}] = {w}'sd{v};" if v >= 0
                        else f"    m_{s_}[{t}] = -{w}'sd{-v};")
    for n, vals in trace.items():
        for t, v in enumerate(vals):
            init.append(f"    e_{n}[{t}] = {w}'sd{v};" if v >= 0
                        else f"    e_{n}[{t}] = -{w}'sd{-v};")
    feeds = "\n".join(
        f"  wire signed [{w - 1}:0] f_{s_} = m_{s_}[ti];" for s_ in d.streams)
    conns = [".clk(clk)", ".rst(rst)"]
    conns += [f".in_{s_}(f_{s_})" for s_ in d.streams]
    conns += [f".r_{n}(o_{n})" for n in trace]
    checks = "\n".join(
        f'      if (o_{n} !== e_{n}[t]) begin errors = errors + 1; '
        f'if (errors < 5) $display("MISMATCH {n} at step %0d: got %0d want %0d", '
        f't, o_{n}, e_{n}[t]); end' for n in trace)
    step_fmt = "STEP %0d: " + " ".join(f"{n}=%0d" for n in trace)
    step_args = ", ".join(f"o_{n}" for n in trace)
    checks += (f'\n      if ((t & 63) == 0) $display("{step_fmt}", t, {step_args});')
    outs = "\n".join(f"  wire signed [{w - 1}:0] o_{n};" for n in trace)
    return f"""// generated testbench: the RTL vs the integer reference, bit for bit
module tb;
  reg clk;
  reg rst;
  reg signed [31:0] t;
  reg signed [31:0] errors;
{outs}
{chr(10).join(decls)}
  wire signed [31:0] ti = (t > {steps - 1}) ? {steps - 1} : t;
{feeds}
  {d.name} dut({", ".join(conns)});
  always #5 clk = ~clk;
  initial begin
    clk = 0; rst = 1; t = 0; errors = 0;
{chr(10).join(init)}
    #12 rst = 0;
  end
  always @(negedge clk) if (!rst) begin
{checks}
    t = t + 1;
    if (t == {steps}) begin
      if (errors == 0) $display("RTL OK: %0d steps bit-exact", t);
      else $display("RTL FAIL: %0d errors", errors);
      $finish;
    end
  end
endmodule
"""


# ------------------------------------------------------------------ build
def build(sel_path: pathlib.Path, sidecar: dict, out_dir: pathlib.Path,
          data: dict) -> dict:
    """Compile one example. Returns the report dict. `data` maps stream
    names (and any solve-data names) to float lists."""
    src = sel_path.read_text()
    fmt = sidecar["format"]
    w, f = int(fmt["width"]), int(fmt["fraction"])
    name = sidecar["name"]
    consts = dict(sidecar.get("constants", {}))

    solved = {}
    if "solve" in sidecar:                      # ---- post-training mode
        sc = sidecar["solve"]
        p = sel.Program(src, data={k: data[k] for k in sc.get("data", [])})
        wit = p.run(sc["target"])
        if not (wit.converged or wit.converged is None):
            raise Refuse(f"the solve of '{sc['target']}' did not converge; "
                         "refusing to bake its values into hardware")
        for cname, expr in sc["bind"].items():
            base, idx = (expr.split("[")[0],
                         int(expr.split("[")[1].rstrip("]")) if "[" in expr else None)
            v = wit.values[base]
            consts[cname] = float(v if idx is None else v[idx])
            solved[cname] = consts[cname]

    d = read_function(src, sidecar["function"], sidecar["streams"],
                      consts, w, f, name)
    stream_vals = {s: data[s] for s in d.streams}
    steps = len(next(iter(stream_vals.values())))

    # nothing baked in or fed in may overflow the word (F60)
    lim = 1 << (w - 1)
    for cname, cv in d.consts.items():
        if not (abs(_q(cv, f)) < lim):
            raise Refuse(f"constant '{cname}' = {cv} does not fit "
                         f"Q{w - f}.{f}; refusing the build")
    for rname, _, b in d.regs:
        if not (abs(_q(b, f)) < lim):
            raise Refuse(f"the base case of '{rname}' = {b} does not fit "
                         f"Q{w - f}.{f}; refusing the build")
    for sname, vals in stream_vals.items():
        worst = max(abs(float(v)) for v in vals)
        if not (abs(_q(worst, f)) < lim):
            raise Refuse(f"stream '{sname}' reaches {worst}, which does "
                         f"not fit Q{w - f}.{f}; refusing the build")

    trace = reference_run(d, stream_vals)

    # every register must track the float run of the SAME graph: wrap or
    # blow-up in a register the sidecar never names is still a refusal
    bound = float(sidecar["float_check"]["max_error"])
    fl = float_run(d, stream_vals)
    reg_errs = {}
    for rname in trace:
        diffs = [abs(g / (1 << f) - fv)
                 for g, fv in zip(trace[rname], fl[rname])]
        e = max(diffs) if diffs else 0.0
        reg_errs[rname] = e
        if not (e <= bound):
            raise Refuse(f"the fixed-point '{rname}' drifts {e:.3g} from "
                         f"the float run of the same graph (bound {bound}); "
                         "refusing the build")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.v").write_text(emit_verilog(d))
    (out_dir / f"{name}_tb.v").write_text(emit_tb(d, trace, stream_vals, steps))

    # the check that matters: SEL's own float answer over the same stream
    call = sidecar["float_check"]["call"].format(
        **{k: repr(v) for k, v in consts.items()})
    p2 = sel.Program(src, data={k: v for k, v in data.items()})
    import numpy as np

    fv = np.asarray(p2.eval(call), dtype=float).ravel()
    reg0 = sidecar["float_check"]["register"]
    got = np.array(trace[reg0], dtype=float) / (1 << f)
    m = min(len(fv) - 1, len(got))
    err = float(np.max(np.abs(got[:m] - fv[1:m + 1])))
    report = {"name": name, "mode": "post-training" if "solve" in sidecar
              else "pre-training", "width": w, "fraction": f,
              "steps": steps, "multipliers_or_tables": mul_count(d),
              "solved_constants": solved,
              "max_error_vs_sel": err, "error_bound": bound,
              "max_error_vs_float": reg_errs,
              "registers": [n for n, _, _ in d.regs]}
    if not (err <= bound):          # NaN is a refusal, not a pass (F60)
        raise Refuse(f"the RTL's '{reg0}' drifts {err:.3g} from SEL's own "
                     f"answer (bound {bound}); refusing the build")
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=1))
    return report
