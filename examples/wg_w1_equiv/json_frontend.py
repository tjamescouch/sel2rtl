"""Portable Yosys write_json front end for algebra_check.py (zero hardcoded paths)."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

MOD = 1024
LUT = [0, 0, 1, 2, 4, 6, 9, 12]


def _fmt_bit_key(b):
    if isinstance(b, str):
        assert b in ("0", "1"), f"Unexpected constant bit {b!r}"
        return f"1'b{b}"
    assert isinstance(b, int), f"Unexpected bit {b!r}"
    return b


def build_bit_to_canonical_name(mod: dict) -> dict[int, str]:
    b2n: dict[int, str] = {}
    for nm, info in mod.get("netnames", {}).items():
        if nm.startswith("$") or nm == "y_out":
            continue
        bits = info["bits"]
        if len(bits) == 1:
            b = bits[0]
            if isinstance(b, int):
                b2n[b] = nm
        else:
            for idx, b in enumerate(bits):
                if isinstance(b, int) and b not in b2n:
                    b2n[b] = f"{nm}[{idx}]"
    clk_bits = mod["ports"]["clk"]["bits"]
    b2n[clk_bits[0]] = "clk"
    for idx, b in enumerate(mod["ports"]["x_in"]["bits"]):
        b2n[b] = f"x_in[{idx}]"
    return b2n


def eval_rtlil_tail_cone(rtlil_drv: dict[int, dict], target_bits: list[int], sum_bits: list[int], u_val: int) -> int:
    memo: dict[int, int] = {b: (u_val >> col) & 1 for col, b in enumerate(sum_bits)}

    def get_bit(b) -> int:
        if b == "0":
            return 0
        if b == "1":
            return 1
        assert isinstance(b, int)
        if b in memo:
            return memo[b]
        c = rtlil_drv[b]
        ctype, conn = c["type"], c["connections"]
        if ctype == "$reduce_or":
            memo[conn["Y"][0]] = 1 if any(get_bit(x) for x in conn["A"]) else 0
        elif ctype == "$logic_not":
            memo[conn["Y"][0]] = 0 if any(get_bit(x) for x in conn["A"]) else 1
        elif ctype == "$eq":
            a_bits = [get_bit(x) for x in conn["A"]]
            b_bits = [get_bit(x) for x in conn["B"]]
            w = max(len(a_bits), len(b_bits))
            a_bits += [0] * (w - len(a_bits))
            b_bits += [0] * (w - len(b_bits))
            memo[conn["Y"][0]] = 1 if a_bits == b_bits else 0
        elif ctype == "$mux":
            chosen = conn["B"] if get_bit(conn["S"][0]) == 1 else conn["A"]
            for yb, cb in zip(conn["Y"], chosen):
                memo[yb] = get_bit(cb)
        elif ctype == "$pmux":
            width = len(conn["Y"])
            active = [idx for idx, x in enumerate(conn["S"]) if get_bit(x) == 1]
            assert len(active) <= 1
            chosen = conn["A"] if not active else conn["B"][active[0] * width : (active[0] + 1) * width]
            for yb, cb in zip(conn["Y"], chosen):
                memo[yb] = get_bit(cb)
        else:
            raise RuntimeError(f"Unsupported RTLIL operator {ctype}")
        return memo[b]

    out = 0
    for bit_pos, tb in enumerate(target_bits):
        out |= (get_bit(tb) << bit_pos)
    return out


def check_from_yosys_json(json_path: Path, W: list[list[int]]) -> dict:
    data = json.loads(Path(json_path).read_text())
    mod = data["modules"]["wg_w1_bitpar_p4_48x96_u60"]
    ports = mod["ports"]
    assert ports["clk"]["direction"] == "input" and len(ports["clk"]["bits"]) == 1
    assert ports["x_in"]["direction"] == "input" and len(ports["x_in"]["bits"]) == 192
    assert ports["y_out"]["direction"] == "output" and len(ports["y_out"]["bits"]) == 384

    clk_bit = ports["clk"]["bits"][0]
    xin_bits = ports["x_in"]["bits"]
    xin_index = {b: idx for idx, b in enumerate(xin_bits)}
    yout_bits = ports["y_out"]["bits"]
    primary_inputs = {clk_bit} | set(xin_bits)
    b2n = build_bit_to_canonical_name(mod)

    def pin_bit(conn: dict, pname: str):
        arr = conn.get(pname, [])
        if not arr:
            return ""
        assert len(arr) == 1
        return _fmt_bit_key(arr[0])

    def bit_to_name(bk) -> str:
        if bk == "" or (isinstance(bk, str) and bk.startswith("1'b")):
            return bk
        return b2n[bk]

    leaf_cells_id, leaf_cells_named = [], []
    drv: dict[int, tuple[tuple, int]] = {}
    rtlil_adds: dict[int, dict] = {}
    rtlil_tail_drv: dict[int, dict] = {}

    for cname, cinfo in mod["cells"].items():
        typ, conn = cinfo["type"], cinfo["connections"]
        if typ.startswith("$"):
            if typ == "$add":
                assert len(conn["A"]) == 10 and len(conn["B"]) == 10 and len(conn["Y"]) == 10
                for yb in conn["Y"]:
                    assert isinstance(yb, int) and yb not in primary_inputs and yb not in drv and yb not in rtlil_adds
                    rtlil_adds[yb] = cinfo
            elif typ in ("$reduce_or", "$logic_not", "$eq", "$mux", "$pmux"):
                for yb in conn["Y"]:
                    assert isinstance(yb, int) and yb not in primary_inputs and yb not in drv and yb not in rtlil_tail_drv
                    rtlil_tail_drv[yb] = cinfo
            else:
                raise RuntimeError(f"Unexpected RTLIL cell {typ}")
            continue
        if typ.startswith(("BUFx", "INVx")):
            kind = "buf" if typ.startswith("BUF") else "inv"
            ins, outs = [pin_bit(conn, "A")], [pin_bit(conn, "Y")]
            cid = (kind, cname, ins, outs)
            cnm = (kind, cname, [bit_to_name(x) for x in ins], [bit_to_name(x) for x in outs])
        elif typ == "FA24_1F_CUST":
            ins = [pin_bit(conn, "A"), pin_bit(conn, "B"), pin_bit(conn, "CI")]
            outs = [pin_bit(conn, "SN"), pin_bit(conn, "CON")]
            cid = ("fa", cname, ins, outs)
            cnm = ("fa", cname, [bit_to_name(x) for x in ins], [bit_to_name(x) for x in outs])
        elif typ == "MIRROR1F_POP7_3_GDS":
            ins = [pin_bit(conn, f"X{i}") for i in range(7)]
            outs = [pin_bit(conn, "C0"), pin_bit(conn, "C1"), pin_bit(conn, "C2")]
            cid = ("pop7", cname, ins, outs)
            cnm = ("pop7", cname, [bit_to_name(x) for x in ins], [bit_to_name(x) for x in outs])
        elif typ == "TCFF_1F_QUAD_CUST":
            ins = [pin_bit(conn, f"D{i}") for i in range(4)]
            outs = [pin_bit(conn, f"Q{i}") for i in range(4)]
            ck = pin_bit(conn, "CLK")
            cid = ("ff", cname, ins, outs, ck)
            cnm = ("ff", cname, [bit_to_name(x) for x in ins], [bit_to_name(x) for x in outs], bit_to_name(ck))
        else:
            raise RuntimeError(f"Unknown cell {typ}")
        leaf_cells_id.append(cid)
        leaf_cells_named.append(cnm)
        for i, o in enumerate(cid[3]):
            if o == "":
                continue
            assert isinstance(o, int) and o not in primary_inputs
            assert o not in drv and o not in rtlil_adds and o not in rtlil_tail_drv
            drv[o] = (cid, i)

    def stage_of(ff_name: str) -> int:
        m = re.match(r"u_c(\d)_", ff_name)
        assert m is not None
        return int(m.group(1))

    def comb_sources_leaf(bit_keys, allow_buf_only: bool = False):
        out, color = set(), {}

        def dfs(bk):
            if bk in ("", "1'b0", "1'b1"):
                return
            assert isinstance(bk, int)
            if bk == clk_bit:
                out.add(("clk", bk))
                return
            if bk in xin_index:
                out.add(("xin", xin_index[bk]))
                return
            st = color.get(bk, 0)
            assert st != 1, f"Combinational cycle at bit {bk}"
            if st == 2:
                return
            assert bk in drv
            c, _ = drv[bk]
            if c[0] == "ff":
                out.add(("ff", c[1], bk))
                return
            if allow_buf_only:
                assert c[0] == "buf", f"Non-buffer {c[0]} ({c[1]}) on clock tree"
            color[bk] = 1
            for inp in c[2]:
                dfs(inp)
            color[bk] = 2

        for bk in bit_keys:
            dfs(bk)
        return out

    ffs = [c for c in leaf_cells_id if c[0] == "ff"]
    stage4_ffs = 0
    for c in ffs:
        assert comb_sources_leaf([c[4]], allow_buf_only=True) == {("clk", clk_bit)}
        k = stage_of(c[1])
        assert k in (1, 2, 3, 4)
        if k == 4:
            stage4_ffs += 1
            continue
        for srcn in comb_sources_leaf(c[2]):
            if k == 1:
                assert srcn[0] == "xin"
            else:
                assert srcn[0] == "ff" and stage_of(srcn[1]) == k - 1
    assert stage4_ffs == 96

    def expand_bits(init_expr: dict[int, int], init_const: int):
        order, color = [], {}

        def visit_bit(bk):
            if bk in ("", "1'b0", "1'b1") or bk in xin_index:
                return
            assert isinstance(bk, int) and bk != clk_bit
            if bk in rtlil_adds:
                node, nid = ("add", rtlil_adds[bk]), id(rtlil_adds[bk])
                ins = [_fmt_bit_key(x) for x in rtlil_adds[bk]["connections"]["A"] + rtlil_adds[bk]["connections"]["B"]]
            else:
                c, _ = drv[bk]
                node, nid, ins = ("leaf", c), id(c), c[2]
            st = color.get(nid, 0)
            assert st != 1
            if st == 2:
                return
            color[nid] = 1
            for inp in ins:
                visit_bit(inp)
            color[nid] = 2
            order.append(node)

        for bk in list(init_expr):
            visit_bit(bk)
        expr = collections.defaultdict(int, init_expr)
        const = init_const
        for ntype, obj in reversed(order):
            if ntype == "add":
                conn = obj["connections"]
                co = [expr.pop(_fmt_bit_key(x), 0) % MOD for x in conn["Y"]]
                c0 = co[0]
                for j in range(10):
                    assert (co[j] - c0 * (1 << j)) % MOD == 0
                for j, ab in enumerate(conn["A"]):
                    expr[_fmt_bit_key(ab)] += c0 * (1 << j)
                for j, bb in enumerate(conn["B"]):
                    expr[_fmt_bit_key(bb)] += c0 * (1 << j)
            else:
                kind, name, ins, outs = obj[0], obj[1], obj[2], obj[3]
                co = [expr.pop(o, 0) % MOD if o != "" else 0 for o in outs]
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
                    assert (b - 2 * a) % MOD == 0
                    const += (a + 2 * a) % MOD
                    for inp in ins:
                        expr[inp] -= a
                elif kind == "pop7":
                    a, b, d = co
                    assert (b - 2 * a) % MOD == 0 and (d - 4 * a) % MOD == 0
                    for inp in ins:
                        expr[inp] += a
            expr.pop("1'b0", None)
            if "1'b1" in expr:
                const += expr.pop("1'b1")
        got_xin = {}
        for bk, val in expr.items():
            v = val % MOD
            if v:
                assert bk in xin_index
                got_xin[xin_index[bk]] = v
        return got_xin, const % MOD

    rows_proved = 0
    for m, row in enumerate(W):
        d_tail_bits = []
        for b in range(4):
            yb = _fmt_bit_key(yout_bits[4 * m + b])
            c, lane = drv[yb]
            assert c[0] == "ff" and stage_of(c[1]) == 4
            d_tail_bits.append(c[2][lane])
        add_boundary_cells, tail_color = set(), {}

        def trace_tail(bk):
            if bk in ("1'b0", "1'b1", "0", "1"):
                return
            if bk in rtlil_adds:
                add_boundary_cells.add(id(rtlil_adds[bk]))
                return
            st = tail_color.get(bk, 0)
            assert st != 1
            if st == 2:
                return
            tail_color[bk] = 1
            for pname, pbits in rtlil_tail_drv[bk]["connections"].items():
                if pname != "Y":
                    for pb in pbits:
                        trace_tail(pb)
            tail_color[bk] = 2

        for db in d_tail_bits:
            trace_tail(db)
        assert len(add_boundary_cells) == 1
        top_add = next(c for c in rtlil_adds.values() if id(c) in add_boundary_cells)
        sum_bits = [int(x) for x in top_add["connections"]["Y"]]
        for u in range(1024):
            s_signed = u - 1024 if u >= 512 else u
            assert eval_rtlil_tail_cone(rtlil_tail_drv, d_tail_bits, sum_bits, u) == LUT[max(0, min(7, s_signed >> 3))]

        add_leaf_inputs, add_stack, seen_adds = [], [top_add], set()
        while add_stack:
            ac = add_stack.pop()
            if id(ac) in seen_adds:
                continue
            seen_adds.add(id(ac))
            for ab in ac["connections"]["A"] + ac["connections"]["B"]:
                ak = _fmt_bit_key(ab)
                if isinstance(ak, int) and ak in rtlil_adds:
                    add_stack.append(rtlil_adds[ak])
                else:
                    add_leaf_inputs.append(ak)
        for s in comb_sources_leaf(add_leaf_inputs):
            assert s[0] == "ff" and stage_of(s[1]) == 3

        got_xin, rem_const = expand_bits({sb: (1 << col) for col, sb in enumerate(sum_bits)}, 0)
        want_xin = {
            4 * k + b: (w * (-(1 << b) if b == 3 else (1 << b))) % MOD
            for k, w in enumerate(row)
            if w != 0
            for b in range(4)
        }
        assert rem_const == 0 and got_xin == want_xin
        rows_proved += 1

    return {
        "rows_proved": rows_proved,
        "leaf_cell_count": len(leaf_cells_named),
        "ff_quad_count": len(ffs),
        "rtlil_add_count": len(rtlil_adds),
        "rtlil_tail_cell_count": len(rtlil_tail_drv),
        "leaf_cells_named": leaf_cells_named,
    }
