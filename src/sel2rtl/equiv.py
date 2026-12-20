"""equiv: the emitted Verilog equals the op graph, for ALL values.

The float-shadow and bit-exact checks hold the emitter on test streams;
this pass closes the remaining gap with a one-step equivalence proof.
Each slice build is one combinational step between registers, so a
single-step check is a COMPLETE proof of the machine:

    yosys reads the emitted Verilog -- its own, independent
    interpretation of the text's semantics -- and exports the
    transition relation to SMT2; this module renders the lowered op
    graph to SMT2 in canonical full-width form; z3 then shows that for
    EVERY register state and EVERY input value (all 2^n of them, no
    declared bounds needed: both sides wrap identically), every
    register's next state agrees.

Planted bugs must be caught for the proof to count: the driver flips
one constant, one reset value, and the clock edge in the Verilog text
and requires each check to fail (F111: the rst=0 proof alone never
looks at the reset branch, and yosys's transition relation abstracts
the edge).

Scope, honestly: builds whose graphs use the sine, exp, or log LUTs are
not yet proved here (the tables would need an exact Array encoding);
they are reported as a named gap, and keep the empirical referees.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile


from sel2rtl import slice as sl  # noqa: E402
from sel2rtl.tools import need  # noqa: E402


def _bv(v: int, w: int) -> str:
    return "#b" + format(v & ((1 << w) - 1), f"0{w}b")


def _reset_eqs(d, top):
    """Under rst=1 every register's next state is its base value: the
    regs take their declared base, the input and register delay lines
    take 0 and the delayed register's base (F111 -- the rst=0 proof
    alone never looks at the reset branch)."""
    w, f = d.width, d.frac
    eqs = []
    for n, _, b in d.regs:
        eqs.append(f"(= (|{top}_n r_{n}| sp) {_bv(sl._mask(sl._q(b, f), w), w)})")
    for p, dd in d.sdelay.items():
        for j in range(1, dd + 1):
            eqs.append(f"(= (|{top}_n d_{p}_{j}| sp) {_bv(0, w)})")
    base_of = {n: b for n, _, b in d.regs}
    for n, dd in d.rdelay.items():
        bl = _bv(sl._mask(sl._q(base_of[n], f), w), w)
        for j in range(1, dd + 1):
            eqs.append(f"(= (|{top}_n dr_{n}_{j}| sp) {bl})")
    return eqs


def _eqs(d, top, rend):
    eqs = []
    for n, op, _ in d.regs:
        eqs.append(f"(= (|{top}_n r_{n}| sp) {rend.ev(op)})")
    for p, dd in d.sdelay.items():
        eqs.append(f"(= (|{top}_n d_{p}_1| sp) (|{top}_n in_{p}| s))")
        for j in range(2, dd + 1):
            eqs.append(f"(= (|{top}_n d_{p}_{j}| sp) "
                       f"(|{top}_n d_{p}_{j - 1}| s))")
    for n, dd in d.rdelay.items():
        eqs.append(f"(= (|{top}_n dr_{n}_1| sp) (|{top}_n r_{n}| s))")
        for j in range(2, dd + 1):
            eqs.append(f"(= (|{top}_n dr_{n}_{j}| sp) "
                       f"(|{top}_n dr_{n}_{j - 1}| s))")
    return eqs


class _Render:
    """Render Ops to SMT2 define-funs over the yosys state datatype.
    Shared subgraphs (the lowering reuses Op objects) become one
    definition each, so the text stays linear in the graph size."""

    def __init__(self, d, top, cuts=None):
        self.cuts = cuts or {}       # id(sqrt op) -> its cut symbol
        self.cut_goals: list[str] = []
        self.d, self.top, self.w, self.f = d, top, d.width, d.frac
        self.defs: list[str] = []
        self.memo: dict[int, str] = {}
        self.n = 0

    def acc(self, name: str) -> str:
        return f"(|{self.top}_n {name}| s)"

    def _def(self, body: str, width: int) -> str:
        self.n += 1
        name = f"|g_{self.n}|"
        self.defs.append(f"(define-fun {name} ((s |{self.top}_s|)) "
                         f"(_ BitVec {width}) {body})")
        return f"({name} s)"

    def _sqrt(self, a: str) -> str:
        # the restoring recurrence at the emitter's widths, rounded to
        # nearest; example_sqrt.py holds it to math.isqrt on every
        # non-negative Q6.10 word
        w, f = self.w, self.f
        k = (w + f + 1) // 2
        x = self._def(f"(ite (bvslt {a} {_bv(0, w)}) {_bv(0, 2 * k)} (bvshl "
                      f"((_ zero_extend {2 * k - w}) {a}) {_bv(f, 2 * k)}))",
                      2 * k)
        rem, root = _bv(0, k + 2), _bv(0, k)
        for i in range(k - 1, -1, -1):
            m = self._def(f"(concat ((_ extract {k - 1} 0) {rem}) "
                          f"((_ extract {2 * i + 1} {2 * i}) {x}))", k + 2)
            t = self._def(f"(concat {root} {_bv(1, 2)})", k + 2)
            ge = f"(bvuge {m} {t})"
            rem = self._def(f"(ite {ge} (bvsub {m} {t}) {m})", k + 2)
            root = self._def(f"(concat ((_ extract {k - 2} 0) {root}) "
                             f"(ite {ge} {_bv(1, 1)} {_bv(0, 1)}))", k)
        up = f"(bvugt {rem} ((_ zero_extend 2) {root}))"
        return (f"(bvadd ((_ zero_extend {w - k}) {root}) "
                f"(ite {up} {_bv(1, w)} {_bv(0, w)}))")

    def ev(self, op) -> str:
        if id(op) in self.memo:
            return self.memo[id(op)]
        w, f = self.w, self.f
        k = op.kind
        if k == "const":
            e = _bv(sl._mask(sl._q(op.a, f), w), w)
        elif k == "in":
            e = self.acc(f"in_{op.a}") if not op.b else self.acc(f"d_{op.a}_{op.b}")
        elif k == "reg":
            e = self.acc(f"r_{op.a}") if not op.b else self.acc(f"dr_{op.a}_{op.b}")
        elif k == "add":
            e = f"(bvadd {self.ev(op.a)} {self.ev(op.b)})"
        elif k == "sub":
            e = f"(bvsub {self.ev(op.a)} {self.ev(op.b)})"
        elif k == "neg":
            e = f"(bvneg {self.ev(op.a)})"
        elif k == "relu":
            a = self.ev(op.a)
            e = f"(ite (bvslt {a} {_bv(0, w)}) {_bv(0, w)} {a})"
        elif k == "zgate":
            c, x = self.ev(op.a), self.ev(op.b)
            e = f"(ite (= {c} {_bv(0, w)}) {_bv(0, w)} {x})"
        elif k == "floor":
            a = self.ev(op.a)
            e = a if f == 0 else f"(bvand {a} {_bv(~((1 << f) - 1), w)})"
        elif k == "mul":
            # canonical full width: exact 2w-bit product, round to
            # nearest, arithmetic shift, take the low word -- precisely
            # the reference's _mask((a*b + half) >> f, w)
            a = f"((_ sign_extend {w}) {self.ev(op.a)})"
            b = f"((_ sign_extend {w}) {self.ev(op.b)})"
            e = (f"((_ extract {w - 1} 0) (bvashr (bvadd (bvmul {a} {b}) "
                 f"{_bv(1 << (f - 1), 2 * w)}) {_bv(f, 2 * w)}))")
        elif k == "step":
            a = self.ev(op.a)
            e = (f"(ite (bvsgt {a} {_bv(0, w)}) "
                 f"{_bv(1 << f, w)} {_bv(0, w)})")
        elif k == "div":
            # (a << F) / b as the emitter writes it: bvsdiv truncates
            # toward zero exactly as Verilog's signed '/', and the
            # zero-divisor mux makes the divider's own b = 0 value
            # irrelevant on both sides
            wf = w + f
            a = f"((_ sign_extend {f}) {self.ev(op.a)})"
            num = f"(bvshl {a} {_bv(f, wf)})"
            b = f"((_ sign_extend {f}) {self.ev(op.b)})"
            e = (f"((_ extract {w - 1} 0) (ite (= {self.ev(op.b)} "
                 f"{_bv(0, w)}) {_bv(0, wf)} (bvsdiv {num} {b})))")
        elif k == "sqrt":
            e = self._sqrt(self.ev(op.a))
            sym = self.cuts.get(id(op))
            if sym is not None:
                self.cut_goals.append(f"(= (|{sym}_def| s) {e})")
                e = f"(|{sym}| s)"
        else:
            raise sl.Refuse(f"equiv cannot yet render '{k}' (the sine, "
                            "exp and log LUTs need an exact Array encoding)")
        self.memo[id(op)] = self._def(e, w)
        return self.memo[id(op)]


def _cut(smt2: str, top: str, wires: dict) -> tuple[str, dict]:
    """Make each named wire's value an uninterpreted function of the
    state, keeping its definition as |sym_def|. A multiplier or divider
    fed by a square root is then proved equal for EVERY value of the
    root, and the root's own definition is proved against the op graph
    as a separate goal; by induction along the graph the two give the
    original claim. An uninterpreted symbol only adds behaviours, so a
    cut can cost a proof but never grant one."""
    cuts = {}
    for key, wire in wires.items():
        m = re.search(rf"\(define-fun \|{top}_n {wire}\| \(\(state "
                      rf"\|{top}_s\|\)\) (\(_ BitVec \d+\)) "
                      rf"\(\|({top}#\d+)\| state\)\)", smt2)
        if m is None:
            continue
        sort, sym = m.groups()
        head = f"(define-fun |{sym}| ((state |{top}_s|)) {sort}"
        assert smt2.count(head) == 1, head
        smt2 = smt2.replace(
            head, f"(declare-fun |{sym}| (|{top}_s|) {sort})\n"
                  f"(define-fun |{sym}_def| ((state |{top}_s|)) {sort}")
        cuts[key] = sym
    return smt2, cuts


def _z3_bin() -> str:
    # pip's z3-solver ships a z3 CLI next to the running interpreter
    cand = pathlib.Path(sys.executable).parent / "z3"
    if cand.exists():
        return str(cand)
    found = shutil.which("z3")
    if found:
        return found
    raise RuntimeError("no z3 binary (pip install z3-solver provides one)")


def prove_emitter(name: str, verilog: str, d) -> dict:
    """Prove next-state equality between the emitted Verilog (as yosys
    reads it) and the lowered op graph, for all register states and all
    input values -- once with rst=0 against the op graph, once with
    rst=1 against every register's base value (F111). Returns a report
    dict with status 'proved' | 'FAILED' | 'skipped' | 'gap'."""
    top = name
    # yosys's transition relation abstracts the clock edge (it relates
    # states per clock event, whichever edge is active), so the active
    # edge is held on the text: the emitter's contract is posedge clk
    # in every always block, and a negedge edit must not prove (F111)
    edges = re.findall(r"always\s*@\s*\(\s*(\w+)\s+clk\s*\)", verilog)
    if not edges or any(e != "posedge" for e in edges):
        return {"name": name, "status": "FAILED",
                "verdict": "clock edge: every always block must be "
                           "@(posedge clk); yosys's transition relation "
                           "abstracts the edge, so it is checked on the text"}
    if need("yosys", f"{name}: emitted Verilog == op graph") is None:
        return {"name": name, "status": "skipped", "why": "yosys not installed"}
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        (tdp / "m.v").write_text(verilog)
        smt2 = tdp / "m.smt2"
        r = subprocess.run(
            ["yosys", "-q", "-p",
             # proc only, no optimizer: width-narrowing (wreduce)
             # reshapes multipliers, and proving two differently-shaped
             # multipliers equal is the classic bit-blast cliff. The
             # claim checked is yosys's INTERPRETATION of the text
             # (frontend + process semantics), not its optimizer.
             f"read_verilog m.v; hierarchy -top {top}; proc; "
             f"write_smt2 -wires {smt2.name}"],
            cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"yosys failed on {name}:\n{r.stderr[-2000:]}")

        wires: dict = {}
        sl.emit_verilog(d, wires)
        smt2_text, cuts = _cut(smt2.read_text(), top, wires)
        try:
            rend = _Render(d, top, cuts)
            eqs = _eqs(d, top, rend) + rend.cut_goals
        except sl.Refuse as e:
            return {"name": name, "status": "gap", "why": str(e)}

        def check(rst_lit: str, body_eqs: list[str], defs: list[str]) -> str:
            harness = "\n".join([
                smt2_text,
                *defs,
                f"(declare-const s |{top}_s|)",
                f"(declare-const sp |{top}_s|)",
                f"(assert (|{top}_t| s sp))",
                f"(assert {rst_lit})",
                "(assert (not (and " + " ".join(body_eqs) + ")))",
                "(check-sat)",
            ])
            hpath = tdp / "h.smt2"
            hpath.write_text(harness)
            z = subprocess.run([_z3_bin(), "-T:300", "-smt2", hpath.name], cwd=td,
                               capture_output=True, text=True)
            return (z.stdout.strip().splitlines()[-1] if z.stdout.strip()
                    else z.stderr[:200])

        verdict = check(f"(not (|{top}_n rst| s))", eqs, rend.defs)
        if verdict == "unsat":
            rverdict = check(f"(|{top}_n rst| s)", _reset_eqs(d, top), [])
            if rverdict != "unsat":
                verdict = rverdict if rverdict != "sat" else "sat"
                if rverdict == "sat":
                    verdict = "sat (reset: some register does not take "\
                              "its base value under rst=1)"
    n_regs = len(d.regs) + sum(d.sdelay.values()) + sum(d.rdelay.values())
    if verdict == "unsat":
        return {"name": name, "status": "proved", "registers": n_regs,
                "claim": "for every register state and every input "
                         "value, the emitted Verilog (as yosys reads "
                         "it) and the op graph compute the same next "
                         "state; under rst=1 every register takes its "
                         "base value; the active edge (posedge clk) is "
                         "held on the text"}
    return {"name": name, "status": "FAILED", "verdict": verdict}
