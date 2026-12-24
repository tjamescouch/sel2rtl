#!/usr/bin/env python3
"""Portable bit-level equivalence proof for wg_w1_bitpar_p4_48x96_u60.v across all 96 rows.

Usage:
    python3 prove_bit_level.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> [--workers 6]

Requires `yosys`, `yosys-abc` (or `abc`), and `cadical` on PATH.
Proves all 96 rows (288 bit-level UNSAT miters) against `ref.v` using Stage-1 `c1_q`
bit-plane cut points, and verifies that combinational planted bugs (input polarity,
sum/carry swap, constant bit) fail with SAT (rc=10).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_bin(*names: str) -> str:
    for nm in names:
        p = shutil.which(nm)
        if p:
            return p
    raise SystemExit(f"Required tool not found on PATH: {names}")


def export_yosys_json(yosys_bin: str, nl_path: Path, out_json: Path) -> None:
    bb = out_json.parent / "leaf_bb.v"
    bb.write_text(
        "(* blackbox *) module BUFx8_ASAP7_75t_SL (input wire A, output wire Y); endmodule\n"
        "(* blackbox *) module BUFx4_ASAP7_75t_SL (input wire A, output wire Y); endmodule\n"
        "(* blackbox *) module INVx8_ASAP7_75t_SL (input wire A, output wire Y); endmodule\n"
        "(* blackbox *) module INVx1_ASAP7_75t_SL (input wire A, output wire Y); endmodule\n"
        "(* blackbox *) module FA24_1F_CUST (input wire A, input wire B, input wire CI, output wire SN, output wire CON); endmodule\n"
        "(* blackbox *) module MIRROR1F_POP7_3_GDS (input wire X0, input wire X1, input wire X2, input wire X3, input wire X4, input wire X5, input wire X6, output wire C0, output wire C1, output wire C2); endmodule\n"
        "(* blackbox *) module TCFF_1F_QUAD_CUST (input wire CLK, input wire D0, input wire D1, input wire D2, input wire D3, output wire Q0, output wire Q1, output wire Q2, output wire Q3); endmodule\n"
    )
    subprocess.run(
        [yosys_bin, "-q", "-p", f"read_verilog {bb} {nl_path}; hierarchy -check -top wg_w1_bitpar_p4_48x96_u60; proc; write_json {out_json}"],
        check=True,
        capture_output=True,
    )


def extract_row_c1_cuts(json_path: Path) -> list[dict[int, list[tuple[str, int]]]]:
    data = json.loads(json_path.read_text())
    mod = data["modules"]["wg_w1_bitpar_p4_48x96_u60"]
    xin_plane = {b: (idx % 4) for idx, b in enumerate(mod["ports"]["x_in"]["bits"])}
    yout_bits = mod["ports"]["y_out"]["bits"]
    c1_bit_to_name = {
        info["bits"][0]: nm
        for nm, info in mod["netnames"].items()
        if re.match(r"^c1_q\d+$", nm) and len(info["bits"]) == 1
    }
    drv = {}
    out_pins = {
        "BUFx4_ASAP7_75t_SL": ("Y",), "BUFx8_ASAP7_75t_SL": ("Y",),
        "INVx1_ASAP7_75t_SL": ("Y",), "INVx8_ASAP7_75t_SL": ("Y",),
        "FA24_1F_CUST": ("SN", "CON"), "MIRROR1F_POP7_3_GDS": ("C0", "C1", "C2"),
    }
    for cname, c in mod["cells"].items():
        typ, conn = c["type"], c["connections"]
        if typ == "TCFF_1F_QUAD_CUST":
            for lane in range(4):
                arr = conn.get(f"Q{lane}", [])
                if arr and isinstance(arr[0], int):
                    d_arr = conn.get(f"D{lane}", [])
                    drv[arr[0]] = (typ, cname, f"Q{lane}", [d_arr[0]] if (d_arr and isinstance(d_arr[0], int)) else [])
            continue
        opins = ("Y",) if typ.startswith("$") else out_pins[typ]
        ins = [b for p, arr in conn.items() if p not in opins for b in arr if isinstance(b, int)]
        for op in opins:
            for b in conn.get(op, []):
                if isinstance(b, int):
                    drv[b] = (typ, cname, op, ins)

    rows_cuts = []
    for m in range(96):
        stack, seen, c1_hits = [yout_bits[4 * m + j] for j in range(4)], set(), []
        while stack:
            b = stack.pop()
            if b in seen:
                continue
            seen.add(b)
            if b in c1_bit_to_name:
                c1_hits.append(b)
            elif b in drv:
                stack.extend(drv[b][3])
        planes: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: [], 3: []}
        for qb in sorted(c1_hits, key=lambda x: int(c1_bit_to_name[x].split("_q")[1])):
            qname = c1_bit_to_name[qb]
            db = drv[qb][3][0]
            d_typ, _, d_opin, s1_ins = drv[db]
            if d_typ == "MIRROR1F_POP7_3_GDS":
                off = {"C0": 0, "C1": 1, "C2": 2}[d_opin]
            elif d_typ == "INVx1_ASAP7_75t_SL":
                off = 0 if drv[s1_ins[0]][2] == "SN" else 1
            else:
                off = 0
            p_set, st2, sn2 = set(), [db], set()
            while st2:
                nb = st2.pop()
                if nb in sn2:
                    continue
                sn2.add(nb)
                if nb in xin_plane:
                    p_set.add(xin_plane[nb])
                elif nb in drv:
                    st2.extend(drv[nb][3])
            assert len(p_set) == 1
            planes[next(iter(p_set))].append((qname, off))
        rows_cuts.append(planes)
    return rows_cuts


def build_wrappers(nl_src: str, out_dir: Path) -> tuple[Path, Path, int]:
    n_c1 = len(set(re.findall(r"\bc1_q(\d+)\b", nl_src)))
    obs = "\n".join(f"  assign c1_obs[{i}] = c1_q{i};" for i in range(n_c1))
    p_obs = out_dir / "nl_c1_obs.v"
    p_obs.write_text(
        nl_src.replace("  output wire [383:0] y_out\n);", f"  output wire [383:0] y_out,\n  output wire [{n_c1-1}:0] c1_obs\n);").replace(
            "endmodule", obs + "\nendmodule"
        )
    )
    cut_lines = []
    for ln in nl_src.splitlines():
        if "TCFF_1F_QUAD_CUST u_c1_" in ln:
            for qm in re.finditer(r"\.Q[0-3]\((c1_q(\d+))\)", ln):
                cut_lines.append(f"  assign {qm.group(1)} = c1_free[{int(qm.group(2))}];")
        else:
            cut_lines.append(ln)
    p_cut = out_dir / "nl_c1_cut.v"
    p_cut.write_text(
        "\n".join(cut_lines).replace(
            "  output wire [383:0] y_out\n);", f"  input  wire [{n_c1-1}:0] c1_free,\n  output wire [383:0] y_out\n);"
        )
    )
    return p_obs, p_cut, n_c1


def emit_row_miters(m: int, row: list[int], planes: dict[int, list[tuple[str, int]]], n_c1: int) -> str:
    c_signed = -7 * sum(v == -1 for v in row) - 8 * sum(v == 1 for v in row)
    v = [f"""
module f_mid_{m} (input wire [4:0] p0, input wire [4:0] p1, input wire [4:0] p2, input wire [4:0] p3, output wire [3:0] y_mid);
  wire signed [11:0] s_mid = $signed({{7'b0, p0}}) + ($signed({{7'b0, p1}}) <<< 1) + ($signed({{7'b0, p2}}) <<< 2) + ($signed({{7'b0, p3}}) <<< 3) - 12'sd{abs(c_signed)};
  wire signed [11:0] h_mid = s_mid >>> 3;
  wire [2:0] c_mid = (h_mid < 0) ? 3'd0 : (h_mid > 7) ? 3'd7 : h_mid[2:0];
  assign y_mid = (c_mid==3'd2) ? 4'd1 : (c_mid==3'd3) ? 4'd2 : (c_mid==3'd4) ? 4'd4 : (c_mid==3'd5) ? 4'd6 : (c_mid==3'd6) ? 4'd9 : (c_mid==3'd7) ? 4'd12 : 4'd0;
endmodule
module miter_plane_{m} (input wire [191:0] x_in, output wire diff);
  wire [383:0] unused_y; wire [{n_c1-1}:0] c1_obs;
  wg_w1_bitpar_p4_48x96_u60 dut (.clk(1'b0), .x_in(x_in), .y_out(unused_y), .c1_obs(c1_obs));
"""]
    diffs_p = []
    for b in range(4):
        g_t = ["5'd0"] + [f"+ ({{4'b0, c1_obs[{int(q.split('_q')[1])}]}} << {off})" for q, off in planes[b]]
        r_t = ["5'd0"] + [
            f"+ {{4'b0, {'(~x_in[' + str(4*k+b) + '])' if ((w == 1) if b == 3 else (w == -1)) else 'x_in[' + str(4*k+b) + ']'}}}"
            for k, w in enumerate(row) if w != 0
        ]
        v.append(f"  wire [4:0] g_cnt_{b} = {' '.join(g_t)};\n  wire [4:0] r_cnt_{b} = {' '.join(r_t)};")
        diffs_p.append(f"(g_cnt_{b} != r_cnt_{b})")
    v.append(f"  assign diff = {' | '.join(diffs_p)};\nendmodule\n")
    v.append(f"module miter_tree_{m} (input wire [{n_c1-1}:0] c1_free, output wire diff);\n  wire [383:0] yg;\n  wg_w1_bitpar_p4_48x96_u60 dut (.clk(1'b0), .x_in(192'd0), .c1_free(c1_free), .y_out(yg));")
    for b in range(4):
        g_t = ["5'd0"] + [f"+ ({{4'b0, c1_free[{int(q.split('_q')[1])}]}} << {off})" for q, off in planes[b]]
        v.append(f"  wire [4:0] p_{b} = {' '.join(g_t)};")
    v.append(f"  wire [3:0] ym; f_mid_{m} u_fm (.p0(p_0), .p1(p_1), .p2(p_2), .p3(p_3), .y_mid(ym));\n  assign diff = (yg[{4*m+3}:{4*m}] != ym);\nendmodule\n")

    nz = [(k, w) for k, w in enumerate(row) if w != 0]
    rl = len(nz)
    v.append(f"module miter_compose_{m} (input wire [191:0] x_in, input wire [{12*rl-1}:0] free_a_bus, input wire [{20*rl-1}:0] free_p_bus, output wire diff);")
    step_bad, c_run = [], 0
    for j, (k, w) in enumerate(nz):
        c_prev = c_run
        c_run += (-8 if w == 1 else -7)
        v.append(f"  wire signed [11:0] a_prev_{j} = $signed(free_a_bus[{12*j+11}:{12*j}]);")
        for b in range(4):
            v.append(f"  wire [4:0] p{b}_prev_{j} = free_p_bus[{20*j+5*b+4}:{20*j+5*b}];")
        v.append(f"  wire inv_prev_{j} = (a_prev_{j} == ($signed({{7'b0, p0_prev_{j}}}) + ($signed({{7'b0, p1_prev_{j}}}) <<< 1) + ($signed({{7'b0, p2_prev_{j}}}) <<< 2) + ($signed({{7'b0, p3_prev_{j}}}) <<< 3) - 12'sd{abs(c_prev)}));")
        v.append(f"  wire signed [11:0] a_next_{j} = a_prev_{j} {'+' if w == 1 else '-'} $signed(x_in[{4*k+3}:{4*k}]);")
        for b in range(4):
            be = f"(~x_in[{4*k+b}])" if ((w == 1) if b == 3 else (w == -1)) else f"x_in[{4*k+b}]"
            v.append(f"  wire [4:0] p{b}_next_{j} = p{b}_prev_{j} + {{4'b0, {be}}};")
        v.append(f"  wire inv_next_{j} = (a_next_{j} == ($signed({{7'b0, p0_next_{j}}}) + ($signed({{7'b0, p1_next_{j}}}) <<< 1) + ($signed({{7'b0, p2_next_{j}}}) <<< 2) + ($signed({{7'b0, p3_next_{j}}}) <<< 3) - 12'sd{abs(c_run)}));")
        v.append(f"  wire b_p_{j} = (p0_prev_{j}<=5'd{j})&&(p1_prev_{j}<=5'd{j})&&(p2_prev_{j}<=5'd{j})&&(p3_prev_{j}<=5'd{j});")
        v.append(f"  wire b_n_{j} = (p0_next_{j}<=5'd{j+1})&&(p1_next_{j}<=5'd{j+1})&&(p2_next_{j}<=5'd{j+1})&&(p3_next_{j}<=5'd{j+1});")
        v.append(f"  wire bad_step_{j} = (inv_prev_{j} && b_p_{j}) && !(inv_next_{j} && b_n_{j});")
        step_bad.append(f"bad_step_{j}")
    v.append("  wire signed [11:0] a_conc = 12'sd0 " + " ".join(f"{'+' if w == 1 else '-'} $signed(x_in[{4*k+3}:{4*k}])" for k, w in nz) + ";")
    for b in range(4):
        rt = ["5'd0"] + [f"+ {{4'b0, {'(~x_in[' + str(4*k+b) + '])' if ((w == 1) if b == 3 else (w == -1)) else 'x_in[' + str(4*k+b) + ']'}}}" for k, w in nz]
        v.append(f"  wire [4:0] r_cnt_{b} = {' '.join(rt)};")
    v.append(f"  wire inv_final = (a_conc == ($signed({{7'b0, r_cnt_0}}) + ($signed({{7'b0, r_cnt_1}}) <<< 1) + ($signed({{7'b0, r_cnt_2}}) <<< 2) + ($signed({{7'b0, r_cnt_3}}) <<< 3) - 12'sd{abs(c_signed)}));")
    v.append(f"  wire [3:0] ym; f_mid_{m} u_fm (.p0(r_cnt_0), .p1(r_cnt_1), .p2(r_cnt_2), .p3(r_cnt_3), .y_mid(ym));")
    v.append("  wire [383:0] yr; ref_comb u_ref (.x_in(x_in), .y_out(yr));")
    v.append(f"  wire bad_term = inv_final && (ym != yr[{4*m+3}:{4*m}]);")
    step_bad.append("bad_term")
    v.append(f"  assign diff = {' | '.join(step_bad)};\nendmodule\n")
    return "\n".join(v)


def solve_miter(yosys_b: str, abc_b: str, cadical_b: str, v_files: list[Path], top: str, tdir: Path) -> int:
    aig, cnf = tdir / f"{top}.aig", tdir / f"{top}.cnf"
    v_str = " ".join(str(p) for p in v_files)
    subprocess.run(
        [yosys_b, "-q", "-p", f"read_verilog {v_str}; hierarchy -check -top {top}; proc; flatten; opt -full; techmap; opt -fast; aigmap; opt_clean -purge; write_aiger {aig}"],
        check=True, capture_output=True,
    )
    subprocess.run([abc_b, "-c", f"read_aiger {aig}; fraig; write_cnf {cnf}"], check=True, capture_output=True)
    return subprocess.run([cadical_b, "-q", str(cnf)], capture_output=True, text=True, timeout=60).returncode


def prove_row_worker(args) -> tuple[int, bool]:
    m, row, planes, n_c1, p_obs, p_cut, yosys_b, abc_b, cadical_b = args
    with tempfile.TemporaryDirectory(prefix=f"r{m:02d}_") as td:
        tdir = Path(td)
        rm_v = tdir / f"row_{m}.v"
        rm_v.write_text(emit_row_miters(m, row, planes, n_c1))
        rc1 = solve_miter(yosys_b, abc_b, cadical_b, [HERE / "cells_comb.v", p_obs, rm_v], f"miter_plane_{m}", tdir)
        rc2 = solve_miter(yosys_b, abc_b, cadical_b, [HERE / "cells_comb.v", p_cut, rm_v], f"miter_tree_{m}", tdir)
        rc3 = solve_miter(yosys_b, abc_b, cadical_b, [HERE / "ref.v", rm_v], f"miter_compose_{m}", tdir)
        return m, (rc1 == 20 and rc2 == 20 and rc3 == 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("netlist", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check-bugs", action="store_true", help="Also verify 3 combinational planted bugs fail (SAT).")
    args = ap.parse_args()

    yosys_b = find_bin("yosys")
    abc_b = find_bin("yosys-abc", "abc")
    cadical_b = find_bin("cadical")
    W = json.loads((HERE / "W.json").read_text())
    nl_src = args.netlist.read_text()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="w1_proof_") as td:
        tdir = Path(td)
        yj = tdir / "net.json"
        export_yosys_json(yosys_b, args.netlist, yj)
        cuts = extract_row_c1_cuts(yj)
        p_obs, p_cut, n_c1 = build_wrappers(nl_src, tdir)
        tasks = [(m, W[m], cuts[m], n_c1, p_obs, p_cut, yosys_b, abc_b, cadical_b) for m in range(96)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, (m, ok) in enumerate(ex.map(prove_row_worker, tasks), 1):
                assert ok, f"Row {m} failed!"
                if idx % 16 == 0 or idx == 96:
                    print(f"  proved {idx}/96 rows ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"ALL 96/96 ROWS PROVED BIT-EXACT (288/288 UNSAT) in {time.perf_counter()-t0:.2f}s.")

        if args.check_bugs:
            b1 = nl_src.replace(
                "BUFx8_ASAP7_75t_SL u_xpb_1_0_0 (.A(x_in[4]), .Y(xp_1_0_b0));",
                "INVx8_ASAP7_75t_SL u_xpb_1_0_0 (.A(x_in[4]), .Y(xp_1_0_b0));", 1,
            )
            m_fa = re.search(
                r"FA24_1F_CUST u_s2_r0_f0_fa1 \(\.A\(([^)]+)\), \.B\(([^)]+)\), \.CI\(([^)]+)\), \.SN\(([^)]+)\), \.CON\(([^)]+)\)\);",
                nl_src,
            )
            assert m_fa is not None
            b2 = nl_src.replace(
                m_fa.group(0),
                f"FA24_1F_CUST u_s2_r0_f0_fa1 (.A({m_fa.group(1)}), .B({m_fa.group(2)}), .CI({m_fa.group(3)}), .SN({m_fa.group(5)}), .CON({m_fa.group(4)}));",
                1,
            )
            b3 = nl_src.replace("wire signed [9:0] sum_0 = {1'b1,", "wire signed [9:0] sum_0 = {1'b0,", 1)
            for bname, top, bsrc in (
                ("bug1_input_polarity", "miter_plane_0", b1),
                ("bug2_sum_carry_swap", "miter_tree_0", b2),
                ("bug3_constant_bit", "miter_tree_0", b3),
            ):
                bdir = tdir / bname
                bdir.mkdir()
                bo, bc, nc = build_wrappers(bsrc, bdir)
                rm = bdir / "row0.v"
                rm.write_text(emit_row_miters(0, W[0], cuts[0], nc))
                vf = [HERE / "cells_comb.v", bo if top == "miter_plane_0" else bc, rm]
                rc = solve_miter(yosys_b, abc_b, cadical_b, vf, top, bdir)
                assert rc == 10, f"{bname} expected SAT (10), got {rc}"
                print(f"  planted {bname} REJECTED (SAT, rc=10)", flush=True)


if __name__ == "__main__":
    main()
