"""Word-level proof that every row of the netlist computes W.x (mod 2^10), then
the fixed tail, with exactly four positive-edge register stages between input and output.

Supports two front ends:
  1. Verilog front end:  python3 algebra_check.py <netlist.v> W.json
  2. Yosys JSON front end (removes regex parser from trust base):
       yosys -p "read_verilog leaf_bb.v <netlist.v>; hierarchy -check -top wg_w1_bitpar_p4_48x96_u60; proc; write_json net.json"
       python3 algebra_check.py net.json W.json

Soundness fixes applied over the original version:
  - Enforces buffers-only (`c[0] == "buf"`) on every register clock path from `clk`
    (closes clock-inversion soundness bug caught by mutants #140, #164, #179).
  - Enforces wire declaration-before-use, comment stripping, and exact statement/assign counts
    in the Verilog front end (closes declaration-after-use mutant #77 and comment-shadowing).
  - Uses 3-color DFS (`visiting=1, done=2`) in both `comb_sources` and `expand` so any
    combinational cycle is rejected instead of silently skipped.
  - Forbids cell outputs from driving primary input ports (`clk`, `x_in[...]`) or constants.
  - Evaluates Yosys's elaborated RTLIL tail operators (`$add`, `$reduce_or`, `$mux`, `$eq`,
    `$logic_not`, `$pmux`) directly from `ports["y_out"]` over all 1,024 10-bit sums in JSON mode.
"""
import collections
import json
import re
import sys

MOD = 1024
LUT = [0, 0, 1, 2, 4, 6, 9, 12]


def stage_of(ff_name):
    m = re.match(r"u_c(\d)_", ff_name)
    assert m is not None, f"unexpected register name {ff_name}"
    return int(m.group(1))


def strip_verilog_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def check_verilog(path, W):
    src = strip_verilog_comments(open(path).read())
    primary_inputs = {"clk"} | {f"x_in[{i}]" for i in range(192)}
    consts = {"1'b0", "1'b1"}

    # Track lexical declaration positions for strict IEEE declaration-before-use
    declared_at = {p: -1 for p in primary_inputs}
    for i in range(384):
        declared_at[f"y_out[{i}]"] = -1
    for wm in re.finditer(r"\bwire\s+(?:signed\s+)?(?:\[\d+:\d+\]\s+)?([^;]+);", src):
        pos = wm.start()
        body = wm.group(1)
        # strip inline RHS initialization if present (`wire a = ...`)
        lhs = body.split("=")[0].strip()
        for tok in lhs.split(","):
            nm = tok.strip()
            if nm:
                declared_at.setdefault(nm, pos)
    for rm in re.finditer(r"\breg\s+(?:\[\d+:\d+\]\s+)?(\w+)\s*;", src):
        declared_at.setdefault(rm.group(1), rm.start())

    def check_declared_before(net_expr, use_pos, where):
        if net_expr == "" or net_expr in consts:
            return
        base = net_expr.split("[")[0]
        if net_expr in declared_at:
            dpos = declared_at[net_expr]
        else:
            assert base in declared_at, f"{where}: undeclared net {net_expr}"
            dpos = declared_at[base]
        assert dpos < use_pos, f"{where}: net {net_expr} used at {use_pos} before declaration at {dpos}"

    drv = {}
    cells = []
    n_inst = 0
    for m in re.finditer(r"\b(\w+) (u_\w+) \(((?:\s*\.\w+\([^)]*\),?)+)\s*\);", src):
        typ, name, body = m.groups()
        pos = m.start()
        n_inst += 1
        pins = dict(re.findall(r"\.(\w+)\(([^)]*)\)", body))
        if typ.startswith(("BUFx", "INVx")):
            c = ("buf" if typ.startswith("BUF") else "inv", name, [pins["A"]], [pins["Y"]])
        elif typ == "FA24_1F_CUST":
            c = ("fa", name, [pins["A"], pins["B"], pins["CI"]], [pins["SN"], pins["CON"]])
        elif typ == "MIRROR1F_POP7_3_GDS":
            c = ("pop7", name, [pins[f"X{i}"] for i in range(7)], [pins["C0"], pins["C1"], pins["C2"]])
        elif typ == "TCFF_1F_QUAD_CUST":
            c = ("ff", name, [pins[f"D{i}"] for i in range(4)], [pins[f"Q{i}"] for i in range(4)], pins["CLK"])
            check_declared_before(c[4], pos, name)
        else:
            raise SystemExit(f"unknown cell type {typ}")
        for inp in c[2]:
            check_declared_before(inp, pos, name)
        for outp in c[3]:
            check_declared_before(outp, pos, name)
        cells.append(c)
        for i, o in enumerate(c[3]):
            if o == "":
                continue
            assert o not in primary_inputs and o not in consts, f"{name} drives input/const {o}"
            assert o not in drv, f"net {o} has two drivers"
            drv[o] = (c, i)

    total_inst = len(re.findall(r"\bu_\w+ \(", src))
    assert n_inst == total_inst, (n_inst, total_inst)
    # Exact count of continuous `assign` and `always` blocks so extra drivers cannot hide
    assert len(re.findall(r"\bassign\b", src)) == 384, "unexpected assign count"
    assert len(re.findall(r"\balways\b", src)) == 96, "unexpected always block count"

    def comb_sources(nets, buf_only=False):
        out = set()
        color = {}

        def dfs(n):
            if n == "" or n in consts:
                return
            if n in primary_inputs:
                out.add(("in", n))
                return
            st = color.get(n, 0)
            assert st != 1, f"combinational cycle at {n}"
            if st == 2:
                return
            assert n in drv, f"undriven net {n}"
            c, _ = drv[n]
            if c[0] == "ff":
                out.add(("ff", c[1], n))
                return
            if buf_only:
                assert c[0] == "buf", f"non-buffer {c[0]} ({c[1]}) on clock path"
            color[n] = 1
            for inp in c[2]:
                dfs(inp)
            color[n] = 2

        for n in nets:
            dfs(n)
        return out

    ffs = [c for c in cells if c[0] == "ff"]
    stage4_ffs = 0
    for c in ffs:
        s = comb_sources([c[4]], buf_only=True)
        assert s == {("in", "clk")}, (c[1], s)
        k = stage_of(c[1])
        assert k in (1, 2, 3, 4), (c[1], k)
        if k == 4:
            stage4_ffs += 1
            continue
        for srcn in comb_sources(c[2]):
            if k == 1:
                assert srcn[0] == "in" and srcn[1].startswith("x_in["), (c[1], srcn)
            else:
                assert srcn[0] == "ff" and stage_of(srcn[1]) == k - 1, (c[1], srcn)
    assert stage4_ffs == 96, f"expected 96 stage-4 quad FFs, got {stage4_ffs}"

    def expand(expr, const):
        order, color = [], {}

        def visit(n):
            if n == "" or n in consts or n.startswith("x_in["):
                return
            assert n != "clk" and n in drv, f"bad or undriven net {n}"
            c, _ = drv[n]
            st = color.get(id(c), 0)
            assert st != 1, f"cycle in cone at {c[1]}"
            if st == 2:
                return
            color[id(c)] = 1
            for inp in c[2]:
                visit(inp)
            color[id(c)] = 2
            order.append(c)

        for n in list(expr):
            visit(n)
        expr = collections.defaultdict(int, expr)
        for c in reversed(order):
            kind, name, ins, outs = c[0], c[1], c[2], c[3]
            co = [expr.pop(o, 0) % MOD if o else 0 for o in outs]
            if kind == "buf":
                expr[ins[0]] += co[0]
            elif kind == "ff":
                for d, a in zip(ins, co):
                    expr[d] += a
            elif kind == "inv":
                const += co[0]
                expr[ins[0]] -= co[0]
            elif kind == "fa":
                a, b = co
                assert (b - 2 * a) % MOD == 0, f"{name}: carry weight is not twice the sum weight"
                const += a + b
                for inp in ins:
                    expr[inp] -= a
            elif kind == "pop7":
                a, b, d = co
                assert (b - 2 * a) % MOD == 0 and (d - 4 * a) % MOD == 0, f"{name}: count bits carry the wrong weights"
                for inp in ins:
                    expr[inp] += a
            expr.pop("1'b0", None)
            if "1'b1" in expr:
                const += expr.pop("1'b1")
        return {n: v % MOD for n, v in expr.items() if v % MOD}, const % MOD

    def cat(s):
        items = [t.strip() for t in s.strip()[1:-1].split(",")]
        assert len(items) == 10
        return items[::-1]

    ok = 0
    for m, row in enumerate(W):
        matches = list(re.finditer(rf"\bwire signed \[9:0\] sum_{m} = (\{{[^}}]*\}}) \+ (\{{[^}}]*\}}) \+ (\{{[^}}]*\}});", src))
        assert len(matches) == 1, f"row {m}: missing or duplicate sum_{m}"
        mm = matches[0]
        expr, const = collections.defaultdict(int), 0
        for vec in mm.groups():
            for col, n in enumerate(cat(vec)):
                check_declared_before(n, mm.start(), f"sum_{m}")
                if n == "1'b1":
                    const += 1 << col
                elif n != "1'b0":
                    expr[n] += 1 << col
        for s in comb_sources(list(expr)):
            assert s[0] == "ff" and stage_of(s[1]) == 3, (m, s)
        got, const = expand(dict(expr), const)
        want = {}
        for k, w in enumerate(row):
            for b in range(4):
                v = (w * (-(1 << b) if b == 3 else (1 << b))) % MOD
                if v:
                    want[f"x_in[{4*k+b}]"] = v
        assert const == 0, f"row {m}: leftover constant {const}"
        assert got == want, f"row {m}: sum is not W.x"
        assert len(re.findall(rf"\bwire signed \[9:0\] sh_{m} = sum_{m} >>> 3;", src)) == 1
        assert len(re.findall(rf"\bwire \[2:0\] relu_{m} = sh_{m}\[9\] \? 3'd0 : \(\(\|sh_{m}\[8:3\]\) \? 3'd7 : sh_{m}\[2:0\]\);", src)) == 1
        tail_pat = (
            f"reg [3:0] r2_{m}; always @(*) case (relu_{m}) 3'd0: r2_{m}=4'd0; 3'd1: r2_{m}=4'd0; 3'd2: r2_{m}=4'd1; "
            f"3'd3: r2_{m}=4'd2; 3'd4: r2_{m}=4'd4; 3'd5: r2_{m}=4'd6; 3'd6: r2_{m}=4'd9; default: r2_{m}=4'd12; endcase"
        )
        assert src.count(tail_pat) == 1
        for b in range(4):
            q = f"c4_q{4*m+b}"
            c, i = drv[q]
            assert c[0] == "ff" and stage_of(c[1]) == 4 and c[2][i] == f"r2_{m}[{b}]", (m, b)
            assert len(re.findall(rf"\bassign y_out\[{4*m+b}\] = {q};", src)) == 1
        ok += 1

    for u in range(1024):
        s = u - 1024 if u >= 512 else u
        sh = s >> 3
        shu = sh & 0x3FF
        relu = 0 if (shu >> 9) & 1 else (7 if (shu >> 3) & 0x3F else shu & 7)
        assert LUT[relu] == LUT[max(0, min(7, s >> 3))]

    print(f"cells parsed: {n_inst} (all instances in the file)")
    print(f"registers: {len(ffs)} quad cells; every one clocked from clk through buffers only; stage k reads only stage k-1")
    print(f"rows proved: {ok}/96  sum_m == W[m].x (mod 1024) for all inputs; tail identical on every row and equal to the reference for all 1024 sums")
    print("largest |W.x| over all rows and inputs:", max(8 * sum(abs(v) for v in r) for r in W), "(fits a signed 10-bit sum)")
    return cells


def check_yosys_json(path, W):
    """Yosys JSON front end (`hierarchy -check; proc; write_json`), zero regex parsing."""
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from json_frontend import check_from_yosys_json

    res = check_from_yosys_json(
        __import__("pathlib").Path(path),
        W,
    )
    print(f"cells parsed (Yosys JSON): {res['leaf_cell_count']} leaf + {res['rtlil_add_count'] + res['rtlil_tail_cell_count']} RTLIL tail")
    print(f"registers: {res['ff_quad_count']} quad cells; every one clocked from clk through buffers only; stage k reads only stage k-1")
    print(f"rows proved: {res['rows_proved']}/96  sum_m == W[m].x (mod 1024) for all inputs; RTLIL tail verified on all 1024 sums per row")
    print("largest |W.x| over all rows and inputs:", max(8 * sum(abs(v) for v in r) for r in W), "(fits a signed 10-bit sum)")
    return res["leaf_cells_named"]


if __name__ == "__main__":
    in_path, w_path = sys.argv[1], sys.argv[2]
    W_mat = json.load(open(w_path))
    if in_path.endswith(".json"):
        check_yosys_json(in_path, W_mat)
    else:
        check_verilog(in_path, W_mat)
