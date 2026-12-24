#!/usr/bin/env python3
"""Portable SymbiYosys sequential bounded proof with real TCFF_1F_QUAD_CUST registers.

Usage:
    python3 prove_sequential.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> <path/to/v5_custom_cells_behav.v>

Requires `sby`, `yosys`, `yosys-smtbmc`, and `bitwuzla` on PATH.
Proves across all 96 rows (all 384 y_out bits) with unconstrained initial state across all
1,628 quad flip-flops (6,512 bits) at depth 7 (>= 5 rising edges) that y_out equals the
combinational unrolling delayed by four rising clock edges, and confirms a register-bypass
bug fails with a counterexample trace.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def find_bin(*names: str) -> str:
    for nm in names:
        p = shutil.which(nm)
        if p:
            return p
    raise SystemExit(f"Required tool not found on PATH: {names}")


STDCELLS_V = """`timescale 1ps/1ps
module BUFx4_ASAP7_75t_SL (output Y, input A); buf (Y, A); endmodule
module BUFx8_ASAP7_75t_SL (output Y, input A); buf (Y, A); endmodule
module INVx1_ASAP7_75t_SL (output Y, input A); not (Y, A); endmodule
module INVx8_ASAP7_75t_SL (output Y, input A); not (Y, A); endmodule
"""

MITER_SV = """
module seq_miter_sync (input wire clk, input wire [191:0] x_in);
  wire [383:0] y_seq;
  wg_w1_bitpar_p4_48x96_u60 u_seq (.clk(clk), .x_in(x_in), .y_out(y_seq));
  reg [191:0] x_d1, x_d2, x_d3, x_d4;
  reg [2:0] edges = 3'd0;
  always @(posedge clk) begin
    x_d1 <= x_in; x_d2 <= x_d1; x_d3 <= x_d2; x_d4 <= x_d3;
    if (edges < 3'd7) edges <= edges + 3'd1;
  end
  wire [383:0] y_comb_d4;
  wg_w1_comb_unrolled u_comb (.clk(1'b0), .x_in(x_d4), .y_out(y_comb_d4));
  always @(*) if (edges >= 3'd4) assert (y_seq == y_comb_d4);
endmodule
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("netlist", type=Path)
    ap.add_argument("custom_cells", type=Path)
    args = ap.parse_args()

    sby_b = find_bin("sby")
    find_bin("yosys")
    find_bin("yosys-smtbmc")
    find_bin("bitwuzla")

    nl_src = args.netlist.read_text()
    with tempfile.TemporaryDirectory(prefix="w1_sby_") as td:
        tdir = Path(td)
        std_v = tdir / "stdcells.v"
        std_v.write_text(STDCELLS_V)
        comb_v = tdir / "comb_unrolled.v"
        comb_v.write_text(
            "module TCFF_1F_QUAD_COMB_REF (input wire CLK, input wire D0, input wire D1, input wire D2, input wire D3, "
            "output wire Q0, output wire Q1, output wire Q2, output wire Q3);\n"
            "  assign Q0=D0; assign Q1=D1; assign Q2=D2; assign Q3=D3;\nendmodule\n\n"
            + nl_src.replace("module wg_w1_bitpar_p4_48x96_u60 (", "module wg_w1_comb_unrolled (", 1).replace(
                "TCFF_1F_QUAD_CUST ", "TCFF_1F_QUAD_COMB_REF "
            )
        )
        miter_sv = tdir / "miter.sv"
        miter_sv.write_text(MITER_SV)
        sby_f = tdir / "proof.sby"
        sby_f.write_text(
            f"[options]\nmode bmc\ndepth 7\n\n[engines]\nsmtbmc bitwuzla\n\n[script]\n"
            f"read -formal {args.custom_cells.resolve()}\nread -formal {std_v}\nread -formal {args.netlist.resolve()}\n"
            f"read -formal {comb_v}\nread -formal {miter_sv}\nprep -top seq_miter_sync -flatten\n\n[files]\n"
        )
        t0 = time.perf_counter()
        r = subprocess.run([sby_b, "-f", str(sby_f)], cwd=str(tdir), capture_output=True, text=True)
        assert r.returncode == 0 and "DONE (PASS" in r.stdout, r.stdout + r.stderr
        print(f"SymbiYosys depth-7 sequential proof PASSED in {time.perf_counter()-t0:.2f}s.")

        # Planted Bug 4: register bypass on u_c2_0.Q0
        m_ff = re.search(r"TCFF_1F_QUAD_CUST u_c2_0 \(\.CLK\([^)]+\), \.D0\(([^)]+)\),", nl_src)
        assert m_ff is not None
        bug_v = tdir / "bug4.v"
        bug_v.write_text(nl_src.replace(".Q0(c2_q0),", ".Q0(),", 1).replace("endmodule", f"  assign c2_q0 = {m_ff.group(1)};\nendmodule"))
        bug_sby = tdir / "bug4.sby"
        bug_sby.write_text(sby_f.read_text().replace(str(args.netlist.resolve()), str(bug_v)))
        t1 = time.perf_counter()
        rb = subprocess.run([sby_b, "-f", str(bug_sby)], cwd=str(tdir), capture_output=True, text=True)
        assert rb.returncode != 0 and "DONE (FAIL" in rb.stdout
        print(f"Planted register-bypass bug REJECTED (FAIL) in {time.perf_counter()-t1:.2f}s.")


if __name__ == "__main__":
    main()
