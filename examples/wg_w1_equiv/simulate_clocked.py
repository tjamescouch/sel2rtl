#!/usr/bin/env python3
"""Portable clocked simulation cross-check for wg_w1_bitpar_p4_48x96_u60.v.

Usage:
    python3 simulate_clocked.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> <path/to/v5_custom_cells_behav.v> [--random 100000]

Runs the real sequential `TCFF_1F_QUAD_CUST` register model from `mjtomei/compression`
(by Matthew Tomei, @mjtomei) in Icarus Verilog 13.0 and (if installed) Verilator across:
  - Matthew's 32 `verify_macro` (`seed 505`) vectors
  - 4-state uninitialized-register (`1'bx`) power-up flush check (confirming 4-edge latency)
  - 2,405 corner / per-row sign-pattern / threshold vectors + 100,000 back-to-back random vectors
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LUT = np.array([0, 0, 1, 2, 4, 6, 9, 12], dtype=np.uint64)

STDCELLS_V = """`timescale 1ps/1ps
module BUFx4_ASAP7_75t_SL (output Y, input A); buf (Y, A); endmodule
module BUFx8_ASAP7_75t_SL (output Y, input A); buf (Y, A); endmodule
module INVx1_ASAP7_75t_SL (output Y, input A); not (Y, A); endmodule
module INVx8_ASAP7_75t_SL (output Y, input A); not (Y, A); endmodule
"""


def ref_batch(x_mat: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
    dots = x_mat.astype(np.int32) @ w_mat.T.astype(np.int32)
    return LUT[np.clip(dots >> 3, 0, 7)].astype(np.uint8)


def pack_hex(mat: np.ndarray) -> list[str]:
    nibbles = (mat & 0xF).astype(np.uint8)
    hc = np.array(list("0123456789abcdef"))
    return ["".join(r) for r in hc[nibbles[:, ::-1]]]


def build_vectors(w_mat: np.ndarray, n_random: int) -> tuple[np.ndarray, np.ndarray]:
    rng505 = random.Random(505)
    K = 48
    s505 = np.array([[0] * K, [7] * K, [-8] * K] + [[rng505.randint(-8, 7) for _ in range(K)] for _ in range(29)], dtype=np.int32)

    corners: list[list[int]] = [
        [0] * K, [7] * K, [-8] * K,
        [7 if k % 2 == 0 else -8 for k in range(K)],
        [-8 if k % 2 == 0 else 7 for k in range(K)],
    ]
    for k in range(K):
        vp, vn = [0] * K, [0] * K
        vp[k], vn[k] = 7, -8
        corners.extend([vp, vn])
    for m in range(w_mat.shape[0]):
        row = w_mat[m]
        corners.append([7 if row[k] == 1 else (-8 if row[k] == -1 else 0) for k in range(K)])
        corners.append([-8 if row[k] == 1 else (7 if row[k] == -1 else 0) for k in range(K)])
        corners.append([7 if row[k] == 1 else (-8 if row[k] == -1 else -8) for k in range(K)])
        corners.append([7 if row[k] == 1 else (-8 if row[k] == -1 else 7) for k in range(K)])
        nz_cols = [k for k in range(K) if row[k] != 0]
        for active in range(1, min(len(nz_cols) + 1, 11)):
            vs, vb = [0] * K, [0] * K
            for idx_c, k in enumerate(nz_cols[:active]):
                vs[k] = 7 if row[k] == 1 else -7
                mag = 8 if (idx_c == 0 and row[k] == -1) else (7 if idx_c % 2 == 0 else 1)
                vb[k] = mag if row[k] == 1 else -mag
            corners.extend([vs, vb])

    rand_arr = np.random.default_rng(20261223).integers(-8, 8, size=(n_random, K), dtype=np.int32)
    full = np.vstack([np.array(corners, dtype=np.int32), rand_arr])
    return s505, full


def run_iverilog(iv_bin: str, vvp_bin: str, nl: Path, cells: Path, std_v: Path, x_mat: np.ndarray, y_mat: np.ndarray, tdir: Path, tag: str, x_check: bool = False) -> None:
    n = x_mat.shape[0]
    in_h, exp_h = tdir / f"{tag}_in.hex", tdir / f"{tag}_exp.hex"
    in_h.write_text("\n".join(pack_hex(x_mat)) + "\n")
    exp_h.write_text("\n".join(pack_hex(y_mat)) + "\n")
    x_blk = "if (t < 3 && (^y_out) === 1'bx) pre4_x = pre4_x + 1;" if x_check else ""
    tb = tdir / f"{tag}_tb.v"
    tb.write_text(f"""`timescale 1ps/1ps
module tb;
  localparam integer N = {n};
  reg clk = 0; reg [191:0] x_in = 0; wire [383:0] y_out;
  reg [191:0] mem_in [0:N-1]; reg [383:0] mem_exp [0:N-1];
  integer t, ci, errs = 0, pre4_x = 0;
  wg_w1_bitpar_p4_48x96_u60 dut (.clk(clk), .x_in(x_in), .y_out(y_out));
  initial begin
    $readmemh("{in_h}", mem_in); $readmemh("{exp_h}", mem_exp);
    x_in = mem_in[0];
    for (t = 0; t < N + 4; t = t + 1) begin
      #500; clk = 1; #1;
      {x_blk}
      ci = t - 3;
      if (ci >= 0 && ci < N && y_out !== mem_exp[ci]) errs = errs + 1;
      if (t + 1 < N) x_in = mem_in[t + 1]; else x_in = 0;
      #499; clk = 0;
    end
    $display("DONE errs=%0d pre4_x=%0d", errs, pre4_x); $finish;
  end
endmodule
""")
    sb = tdir / f"{tag}.vvp"
    t0 = time.perf_counter()
    subprocess.run([iv_bin, "-g2012", "-o", str(sb), str(cells), str(std_v), str(nl), str(tb)], check=True, capture_output=True)
    r = subprocess.run([vvp_bin, str(sb)], check=True, capture_output=True, text=True)
    m = re.search(r"DONE errs=(\d+) pre4_x=(\d+)", r.stdout)
    assert m and int(m.group(1)) == 0, r.stdout
    if x_check:
        assert int(m.group(2)) == 3, r.stdout
    print(f"[iverilog {tag}] n={n} errs=0 ({time.perf_counter()-t0:.2f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("netlist", type=Path)
    ap.add_argument("custom_cells", type=Path)
    ap.add_argument("--random", type=int, default=100_000)
    args = ap.parse_args()

    w_mat = np.array(json.loads((HERE / "W.json").read_text()), dtype=np.int32)
    s505_x, full_x = build_vectors(w_mat, args.random)
    s505_y, full_y = ref_batch(s505_x, w_mat), ref_batch(full_x, w_mat)

    iv_bin = shutil.which("iverilog")
    vvp_bin = shutil.which("vvp")
    vl_bin = shutil.which("verilator")

    with tempfile.TemporaryDirectory(prefix="w1_sim_") as td:
        tdir = Path(td)
        std_v = tdir / "stdcells.v"
        std_v.write_text(STDCELLS_V)

        if iv_bin and vvp_bin:
            run_iverilog(iv_bin, vvp_bin, args.netlist, args.custom_cells, std_v, s505_x, s505_y, tdir, "seed505")
            uninit = tdir / "cells_uninit.v"
            uninit.write_text(
                re.sub(
                    r"`ifndef SYNTHESIS\s*initial begin Q0 = 1'b0; Q1 = 1'b0; Q2 = 1'b0; Q3 = 1'b0; end\s*`endif",
                    "// uninitialized",
                    args.custom_cells.read_text(),
                )
            )
            run_iverilog(iv_bin, vvp_bin, args.netlist, uninit, std_v, s505_x, s505_y, tdir, "xflush", x_check=True)
            if not vl_bin or args.random <= 5000:
                run_iverilog(iv_bin, vvp_bin, args.netlist, args.custom_cells, std_v, full_x, full_y, tdir, "full")

        if vl_bin:
            in_h, exp_h = tdir / "vl_in.hex", tdir / "vl_exp.hex"
            in_h.write_text("\n".join(pack_hex(full_x)) + "\n")
            exp_h.write_text("\n".join(pack_hex(full_y)) + "\n")
            cpp = tdir / "main.cpp"
            cpp.write_text(r"""
#include "Vwg_w1_bitpar_p4_48x96_u60.h"
#include "verilated.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
static uint32_t hn(char c){return (c>='0'&&c<='9')?c-'0':(c>='a'&&c<='f')?c-'a'+10:c-'A'+10;}
static void ph(const std::string& s, uint32_t* w, int nw){
  for(int i=0;i<nw;++i)w[i]=0;
  int L=int(s.size());
  for(int b=0;b<nw*8&&b<L;++b) w[b/8]|=(hn(s[L-1-b])<<((b%8)*4));
}
int main(int argc, char** argv){
  std::ifstream fi(argv[1]), fe(argv[2]);
  std::vector<std::string> vi, ve; std::string l;
  while(std::getline(fi,l)) if(!l.empty()) vi.push_back(l);
  while(std::getline(fe,l)) if(!l.empty()) ve.push_back(l);
  auto* d = new Vwg_w1_bitpar_p4_48x96_u60;
  size_t N=vi.size(), errs=0; uint32_t ew[12];
  for(size_t t=0;t<N+4;++t){
    if(t<N) ph(vi[t], d->x_in.data(), 6); else for(int i=0;i<6;++i)d->x_in[i]=0;
    d->clk=0; d->eval(); d->clk=1; d->eval();
    if(t>=3 && t-3<N){
      ph(ve[t-3], ew, 12);
      for(int w=0;w<12;++w) if(d->y_out[w]!=ew[w]){++errs; break;}
    }
    d->clk=0; d->eval();
  }
  delete d; std::cout<<"VL_DONE n="<<N<<" errs="<<errs<<"\n";
  return errs==0?0:1;
}
""")
            t0 = time.perf_counter()
            subprocess.run(
                [vl_bin, "--cc", "--exe", "--build", "-j", "4", "-O2", "-Wno-fatal", "--top-module", "wg_w1_bitpar_p4_48x96_u60",
                 "--Mdir", str(tdir / "obj"), str(args.custom_cells), str(std_v), str(args.netlist), str(cpp)],
                check=True, capture_output=True,
            )
            r = subprocess.run([str(tdir / "obj/Vwg_w1_bitpar_p4_48x96_u60"), str(in_h), str(exp_h)], check=True, capture_output=True, text=True)
            assert "errs=0" in r.stdout, r.stdout
            print(f"[verilator full] n={full_x.shape[0]} errs=0 ({time.perf_counter()-t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
