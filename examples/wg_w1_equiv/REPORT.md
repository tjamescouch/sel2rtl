# Independent Cross-Check & Bit-Level Formal Proof Report: `wg_w1_bitpar_p4_48x96_u60.v`

**Target Netlist:** `fc_signoff/hbm_pareto_gls/pass1_rtl/wg_w1_bitpar_p4_48x96_u60.v`  
**Design Author & Repository:** **Matthew Tomei** ([`@mjtomei`](https://github.com/mjtomei)), [`mjtomei/compression`](https://github.com/mjtomei/compression) @ `cf26527a345a3acccd3e9e58cf15a5d8121a3e9b`  
**Verified SHA-256:** `1a3f164a9830bf19e155ddea73aa289a0ba5739606cd34c31cfd5bc295b53107`

> **Credit:** The `wg_w1_bitpar_p4_48x96_u60.v` 7 nm ASAP7 netlist, custom 1-fin cell designs and behavioral models (`fc_signoff/cells/v5_custom_cells_behav.v`), `hbm_phy_v2_pass1.py` generator, and trained `U0_K2_1L_ExactNorm_1p5KB_FT_sp65` ternary weights (`W.json`, `ref.v`, `sel/w1.sel`) are by Matthew Tomei (`@mjtomei`) and are referenced/included here with his permission.

---

## 1. Verdict

**Confirmed:** For every 192-bit input vector $x \in [-8, 7]^{48}$ and every unconstrained initial state $s_0 \in \{0, 1\}^{6512}$ of its 1,628 quad flip-flops, `wg_w1_bitpar_p4_48x96_u60` computes $y[m] = \text{lut}[\text{clamp}((W[m] \cdot x) \gg 3,\, 0,\, 7)]$ with $\text{lut} = [0, 0, 1, 2, 4, 6, 9, 12]$ across all 96 rows at an exact latency of four rising `clk` edges, against the $96 \times 48$ ternary matrix `W.json` wired into Stage 1.

---

## 2. Complete Table of Checks, Tools, Commands, Results, and Wall-Clock Times

All runs were executed on Apple M3 Ultra (macOS arm64). Every check that was attempted—including every monolithic SAT/SMT/ABC timeout in Part 2.1–2.4—is recorded below.

| Step | Check | Tool & Version | Command | Result | Wall-Clock Time |
|---|---|---|---|---|---|
| **1.0** | Netlist SHA-256 & commit pin | `git`, `shasum` | `git checkout --detach cf26527a... && shasum -a 256 .../wg_w1_bitpar_p4_48x96_u60.v` | **Matched** (`1a3f164a...`) | `0.02s` |
| **1.1a** | Reproduce `extract_w.py` unchanged | `Python 3.11.9` | `python3 bundle/extract_w.py <netlist.v>` | **Passed** (`96×48`, `1,630` nz, identical to `bundle/W.json`) | `0.144s` |
| **1.1b** | Reproduce `algebra_check.py` unchanged | `Python 3.11.9` | `python3 bundle/algebra_check_orig.py <netlist.v> W.json` | **Passed** (`96/96` rows, `7,589` cells, `1,628` quad FFs) | `0.400s` |
| **1.2a** | Clocked sim: Matthew's 32 `verify_macro` (`seed 505`) vectors | `Icarus Verilog 13.0` | `python3 scripts/run_part1_sim.py` (`iverilog_seed505`) | **Passed** (`0` mismatches, 4-edge latency) | `0.928s` (`0.47s` build + `0.46s` sim) |
| **1.2b** | Clocked 4-state uninitialized-FF (`1'bx`) power-up flush | `Icarus Verilog 13.0` | `python3 scripts/run_part1_sim.py` (`seed505_uninit_xflush`) | **Passed** (`X` on edges 1–3; `0` `X`s & `0` errors from edge 4 on) | `0.903s` |
| **1.2c** | Clocked sim: `102,405` back-to-back vectors (`2,405` corners + `100,000` random, 1/clk) | `Icarus Verilog 13.0` | `python3 scripts/run_part1_sim.py` (`full_100k_plus_corners`) | **Passed** (`0` mismatches across `102,405` vectors) | `330.114s` (`0.46s` build + `329.66s` sim) |
| **1.2d** | Clocked `posedge`-synchronous sim (`1,130` diagnostic vectors) | `Icarus Verilog 13.0` | `tb_sync.v` (launch after `posedge`, sample on 4th `posedge`) | **Passed** (`0` mismatches) | `0.91s` |
| **1.2e** | Clocked sim: 32 `seed 505` + `102,405` back-to-back vectors | `Verilator 5.054` | `python3 scripts/run_part1_sim.py` (`verilator_harness`) | **Passed** (`0` mismatches on `32` and `102,405` vectors) | `9.043s` (`7.73s` C++ build + `0.20s` + `1.12s` sim) |
| **1.2f** | Black-box recovery of `W` solely from clocked `y_out` + `gen_matvec_u0` round-trip | `Verilator 5.054`, `Python 3.11.9` | `blackbox_recover_w_via_verilator` + `gen_matvec_u0` | **Passed** (`4,608/4,608` entries match `W.json`; byte-exact SHA-256 round-trip) | `0.431s` |
| **1.3** | Remove regex parser via unoptimized Yosys JSON front end | `Yosys 0.72+post`, `Python 3.11.9` | `python3 scripts/run_part1_json_frontend.py` & `python3 bundle/algebra_check.py wg_w1_hier_proc.json W.json` | **Passed** (`7,589/7,589` exact cell-list match; `96/96` rows + RTLIL tails proved) | `2.168s` (`0.63s` Yosys JSON + `1.54s` proof) |
| **1.4a** | 600-mutant single-point campaign vs. **original** `algebra_check.py` | `Python 3.11.9`, `Icarus Verilog 13.0` | `python3 scripts/run_part1_mutations.py` (`1,130` vectors/mutant + `posedge` audit) | **Exposed 4 soundness-bug mutants** (`#77`, `#140`, `#164`, `#179`; details in §4–§5) | `177.80s` (6 workers) |
| **1.4b** | Re-verification of **fixed** dual-frontend `algebra_check.py` on all bugs & 36 FP mutants | `Python 3.11.9` | `python3 bundle/algebra_check.py ...` | **Passed** (`0` sim-only escapes; all `4` mutant bugs + `2` audit reproducers rejected; all `36` true FP mutants accepted) | `16.4s` |
| **2.0** | Native leaf-cell & output-tail lemmas (`lem_pop7`, `lem_fa`, `lem_tail`) | `Yosys 0.72+post` (`sat`) | `yosys -q -p "read_verilog cells_comb.v lemmas.v; proc; flatten; opt_clean; sat -verify -prove ok 1 ..."` | **Proved** (`3/3` UNSAT) | `0.026s` |
| **2.1a** | Native monolithic `yosys sat` on Row 0 (`y_out[3:0]`) | `Yosys 0.72+post` | `sat -verify -prove diff 0 miter_row0_full` | **Timed out** (single row $>35\text{s} \Rightarrow >56\text{m}$ for 96 rows) | `35.01s` (timeout) |
| **2.1b** | Native `z3` on Yosys state-sort `write_smt2` of Row 0 | `Z3 5.5.0` | `z3 part2/row0_query.smt2` | **Timed out** | `35.01s` (timeout) |
| **2.1c** | Native `equiv_make` + `equiv_simple` | `Yosys 0.72+post` | `equiv_make gate ref_comb equiv; ... equiv_simple; equiv_status -assert` | **Timed out** | `35.01s` (timeout) |
| **2.2** | Native `yosys sat` cut at Row 0 10-bit sum (`sum_0 == s0[9:0]`) | `Yosys 0.72+post` | `python3 scripts/test_part2_22_23.py` (`miter_sum0`) | **Timed out** | `35.01s` (timeout) |
| **2.3a** | Native ABC `cec` on Row 0 (`y_out[3:0]`) and full 96-row AIGER (`y_out[383:0]`) | `yosys-abc` (`Yosys 0.72+post`) | `yosys-abc -c "cec gate_r0.aig ref_r0.aig"` / `cec gate_full.aig ref_full.aig` | **Timed out** (`9.78s` export + timeout) | `35.01s` / `60.01s` (timeout) |
| **2.3b** | Native ABC `cec` & `&cec` cut at Row 0 10-bit sum (`sum_0[9:0]`) | `yosys-abc` (`Yosys 0.72+post`) | `yosys-abc -c "cec gate_sum0.aig ref_sum0.aig"` / `&cec` | **Timed out** | `35.01s` / `35.00s` (timeout) |
| **2.4a** | Flat `QF_BV` SMT-LIB2 miter (Row 0 full & `sum_0` cut) | `Bitwuzla 0.11.1`, `Z3 5.5.0` | `bitwuzla r0_full_qfbv.smt2`, `bitwuzla s0_cut_qfbv.smt2`, `z3 s0_cut_qfbv.smt2` | **Timed out** (bug sanity check `SAT` in `0.016s`) | `30.00s` each (timeout) |
| **2.4b** | DIMACS CNF miter (Row 0 full & `sum_0` cut) | `CaDiCaL 3.1.1`, `Kissat 4.0.5` | `cadical -q r0_full.cnf`, `cadical -q s0_cut.cnf`, `kissat -q r0_full.cnf`, `kissat -q s0_cut.cnf` | **Timed out** (bug sanity check `SAT` in `0.148s`) | `30.00s` each (timeout) |
| **2.5** | **Cut-point bit-level formal proof across ALL 96 rows (`288` miters)** | `Yosys 0.72+post`, `yosys-abc`, `CaDiCaL 3.1.1` | `python3 scripts/prove_all96_cutpoints.py` | **PROVED (`96/96` rows, `288/288` UNSAT `rc=20`)** | **`137.424s`** (6 workers; `321.99s` total ABC+SAT CPU) |
| **2.5-bugs** | Planted Bugs 1–3 (`input polarity`, `sum/carry swap`, `constant bit`) | `Yosys 0.72+post`, `yosys-abc`, `CaDiCaL 3.1.1` | `python3 scripts/prove_all96_cutpoints.py` | **All 3 Rejected (`SAT`, `rc=10`)** | `1.687s`, `1.518s`, `1.531s` |
| **2.6a** | **Sequential BMC proof with real `TCFF_1F_QUAD_CUST` (`depth 7 >= 5`, unconstrained $2^{6512}$ init state)** | `SymbiYosys` (`sby`), `yosys-smtbmc`, `Bitwuzla 0.11.1` | `python3 scripts/run_part2_sby_seq.py` (`seq_sync_d7.sby`) | **PROVED (`PASS`, `rc=0` across all 384 `y_out` bits)** | **`25.746s`** |
| **2.6b** | **Sequential explicit-edge `multiclock` BMC (`depth 13` = 6 full clock cycles, `clk -> BUFx4 -> BUFx8`)** | `SymbiYosys` (`sby`), `yosys-smtbmc`, `Bitwuzla 0.11.1` | `python3 scripts/run_part2_sby_seq.py` (`seq_multiclock_d13.sby`) | **PROVED (`PASS`, `rc=0`; also rejects clock-inv `#140` in `61.57s`)** | **`42.011s`** |
| **2.6-bug4** | Planted Bug 4 (`register bypass` on `u_c2_0.Q0`) | `SymbiYosys` (`sby`), `yosys-smtbmc`, `Bitwuzla 0.11.1` | `python3 scripts/run_part2_sby_seq.py` (`seq_bug4_bypass.sby`) | **Rejected (`FAIL`, `rc=2` at step 4 with `trace.vcd`)** | `37.230s` |

---

## 3. Winning Part 2 Method, Completeness Argument, and Reproduction Scripts

### Why Monolithic Methods (2.1–2.4) Timed Out and Method 2.5 + 2.6 Succeeded

Each row sums up to $17$ signed 4-bit inputs ($68$ input bits). The netlist computes that sum **bit-plane first** (Stage-1 `POP7_3` and `FA24` compressors count active bits within each bit plane $b \in \{0, 1, 2, 3\}$ into Stage-1 registers `c1_q`, and Stages 2–4 reduce those four counts plus the two's-complement constant $c_u$), whereas `ref.v` sums **operand-by-operand** (`0 +- x_{k_1} +- ... +- x_{k_{17}}`). Because the two associative-commutative trees share zero internal AIG cut equivalences across a 68-bit input cone, monolithic CDCL SAT (`yosys sat`, `CaDiCaL`, `Kissat`), SAT sweeping (`ABC cec`/`&cec`), and bit-vector SMT (`Z3`, `Bitwuzla`) all blow up even on a single row.

**Method 2.5 (Stage-1 `c1_q` Cut Points, `scripts/prove_all96_cutpoints.py`)** splits each row $m \in \{0, \dots, 95\}$ at the physical Stage-1 register boundary `c1_q` into three bit-level UNSAT miters (zero trust in the Python helper that identifies `c1_q` wires—any wrong wire or weight falsifies Link 1 or Link 2):

1. **Link 1 (`miter_plane_{m}`, $\le 17$ active input bits per plane):** Proves on the unmodified Stage-1 netlist (`wg_w1_bitpar_p4_48x96_u60.v` + `cells_comb.v`) that for all `x_in[191:0]` and all $b \in \{0, 1, 2, 3\}$, the weighted Stage-1 compressor outputs equal the 5-bit unsigned popcount $P_{b,r}(x)$ of row $m$'s polarized plane-$b$ inputs.
2. **Link 2 (`miter_tree_{m}`, $\le 32$ free Boolean `c1_free` inputs total):** Cuts `u_c1_*` outputs into universally quantified primary Boolean inputs `c1_free` and proves on the unmodified Stage 2–4 netlist (including `sum_m`, `>>> 3`, clamp, and the `r2_m` LUT) that for **all** Boolean assignments to `c1_free`, `dut_s234(c1_free).y_out[4m+3:4m] == F_mid_m(gate_cnt_{m,0..3}(c1_free))`.
3. **Link 3 (`miter_compose_{m}`, 1-operand-at-a-time prefix induction + terminal miter against unmodified `bundle/ref.v`):** Proves step-by-step for $j = 1 \dots r$ ($r \le 17$, 36 bits per inductive step) that adding operand $x_{k_j}$ to the 12-bit word partial sum equals adding its four polarized bits and per-tap offset ($-8$ or $-7$) to the weighted bit-plane counts, and proves in the same miter that the terminal expression equals `ref_comb(x_in).y_out[4m+3:4m]` from unmodified `bundle/ref.v`.

Instantiating `c1_free := dut.c1_q(x_in)` in Link 2 and chaining Links 1, 2, and 3 by transitivity of `==` proves `gate(x_in).y_out == ref_comb(x_in).y_out` across all 384 bits for all $2^{192}$ inputs in **`137.424s`** wall clock.

### Completeness of the Depth-7 Sequential SymbiYosys Proof (Method 2.6, `scripts/run_part2_sby_seq.py`)

Structural verification (`algebra_check.py` on Yosys JSON) and explicit-edge `multiclock` BMC (`depth 13` = 6 full clock cycles) establish that `wg_w1_bitpar_p4_48x96_u60` is a **purely feed-forward 4-stage pipeline**: every flip-flop in `TCFF_1F_QUAD_CUST` (`1,628` quad cells = `6,512` state bits) is clocked on `posedge clk` via two levels of `BUFx4`/`BUFx8` buffers, Stage 1 reads only `x_in`, Stage $k \in \{2, 3, 4\}$ reads only Stage $k-1$, and `y_out` reads only Stage 4. In any time-homogeneous feed-forward pipeline of register depth $d = 4$, the state of Stage $k$ after $k$ rising clock edges is a deterministic function of $x(t - k)$ alone and is completely independent of the initial register state $s_0 \in \{0, 1\}^{6512}$ and of inputs older than 4 edges. Therefore, proving `y_seq(s_0; x(0..t)) == y_gate_comb(x(t - 4))` with **unconstrained initial state** at bounded depth $\ge 5$ (proved at depth `7`, checking rising edges `4`, `5`, and `6` in `25.75s`, and in explicit-edge `multiclock` mode at depth `13` in `42.01s`) is **mathematically complete for all $t \ge 4$ and all infinite input streams**. Combined with Part 2.5 (`y_gate_comb == y_ref_comb`), this completes the sequential bit-level proof.

### Reproduction Commands

```bash
cd examples/wg_w1_equiv

# 1. Complete 96-row combinational bit-level proof (288 miters) + Planted Bugs 1, 2, 3 (~2m 22s)
python3 prove_bit_level.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> --check-bugs

# 2. Complete sequential SymbiYosys proof (depth 7, unconstrained 6,512-FF init state) + Planted Bug 4 (~1m)
python3 prove_sequential.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> <path/to/v5_custom_cells_behav.v>

# 3. Clocked simulation (32 seed-505 + 4-state X-flush + 102,405 back-to-back vectors in Icarus 13.0 & Verilator)
python3 simulate_clocked.py <path/to/wg_w1_bitpar_p4_48x96_u60.v> <path/to/v5_custom_cells_behav.v>
```

---

## 4. Mutation Campaign Results (600 Single-Point Mutants)

`scripts/run_part1_mutations.py` generated **600 random single-point mutations** (`120` each across `swap_two_pins`, `flip_polarity`, `change_constant_bit`, `redirect_register_input`, and `drop_cell`, seed `20261224`) and tested every mutant against both `algebra_check.py` and clocked 4-state Icarus Verilog 13.0 simulation (`1,130` diagnostic vectors + `posedge`-synchronous audit):

| Verdict Pair | Against **Original** `algebra_check.py` | Against **Fixed** `algebra_check.py` | Meaning |
|---|---:|---:|---|
| **Rejected by both** | `559` | `563` | Faulty circuits caught by both algebraic proof and simulation |
| **Rejected by simulation only (SOUNDNESS BUG)** | **`4`** (`1` in half-cycle `step` + `3` in `posedge`-sync sim) | **`0`** | `#77` (declaration-after-use) and `#140`, `#164`, `#179` (`BUFx -> INVx` on clock tree) |
| **Rejected by algebraic check only** | `1` | `1` | `#124`: flips `S[0]` of `sum_62` where `C[0]=T[0]=0` (changes `sum_62` by $\pm 1$ without carry into bit 1, shifted out by `>>> 3`) |
| **Accepted by both** | `36` *(after moving `#140,#164,#179` above)* | **`36`** | Genuinely 100% function-preserving hardware symmetries |

### Ten Sampled Function-Preserving Mutants (`Accepted by both`) and Why Each Preserves Function

1. **`#0` (`u_s2_r78_f0_fa6`, `FA24_1F_CUST`, `B(c1_q2501) <-> CI(c1_q2498)`):** `FA24` computes $\text{SN} = \neg(A \oplus B \oplus \text{CI})$ and $\text{CON} = \neg\text{maj}(A, B, \text{CI})$, both symmetric under any permutation of $(A, B, \text{CI})$.
2. **`#9` (`u_p7_739`, `MIRROR1F_POP7_3_GDS`, `X2(xp_3_1_b0) <-> X4(xp_5_1_b0)`):** 7:3 population counter outputs the binary count $\sum_{i=0}^{6} X_i$, invariant under permuting any two $X_i$ inputs.
3. **`#26` (`u_p7_386`, `MIRROR1F_POP7_3_GDS`, `X1(xn_14_0_b0) <-> X5(xp_25_0_b0)`):** Swaps a negative-weight tap and positive-weight tap entering the same plane-0 `POP7_3` of the same row; addition in $\sum X_i$ is commutative.
4. **`#33` (`u_c3_264`, `TCFF_1F_QUAD_CUST`, `Q3(c3_q1059) <-> Q2(c3_q1058)`):** Both `c3_q1058` and `c3_q1059` sit at bit position 4 ($2^4 = 16$) of row 80's Stage-4 adder (`S[4]` and `C[4]` in `sum_80 = S + C + T`), so swapping them commutes two equal-weight addend bits clocked by the same leaf clock `ck3_l4`.
5. **`#55` (`u_s2_r58_f1_fa6`, `FA24_1F_CUST`, `CI(s2_r58_f0_c5) <-> B(s2_r58_f0_c6)`):** Permutes two level-0 active-low carry wires entering the same level-1 `FA24` in row 58.
6. **`#66` (`u_c2_430`, `TCFF_1F_QUAD_CUST`, `D1(s2_r92_f1_s2) <-> D2(s2_r92_f1_s3)`):** Swaps two Stage-2 `FA24.SN` wires of equal positional column weight in row 92 across two lanes of the same quad register `u_c2_430`, whose `Q1` and `Q2` outputs feed symmetric same-column Stage-3 compressor inputs.
7. **`#70` (`u_s3_r56_l1_fa1`, `FA24_1F_CUST`, `A(s3_r56_l1_mn0) <-> B(s3_r56_l0_s1)`):** Permutes two active-low operands at the same column of row 56's Stage-3 `FA24`.
8. **`#75` (`u_c1_564`, `TCFF_1F_QUAD_CUST`, `Q3(c1_q2259) <-> Q0(c1_q2256)`):** Row 70 has two Stage-1 `POP7_3` compressors (`p7_564` and `p7_565`) on the same bit plane; `c1_q2256` and `c1_q2259` register their respective `C0` (LSB) outputs and feed same-column Stage-2 `FA24` inputs in row 70.
9. **`#110` (`u_s1fa_212`, `FA24_1F_CUST`, `CI(xp_43_3_b0) <-> A(xn_29_3_b0)`):** Permutes two plane-3 taps entering a Stage-1 3:2 compressor.
10. **`#112` (`u_s1fa_330`, `FA24_1F_CUST`, `A(xn_38_1_b0) <-> CI(xn_45_1_b1)`):** Permutes two plane-1 taps entering a Stage-1 3:2 compressor.

*(Across all 36 accepted mutants: 21 are `FA24` input swaps, 12 are `POP7_3` input swaps, and 3 are equal-column-weight `TCFF_1F_QUAD_CUST` lane swaps.)*

---

## 5. Issues Found in the Original Checker / Bundle and What Was Changed

1. **Clock-tree inverter soundness bug (Mutants `#140`, `#164`, `#179`):** Original `algebra_check.py` claimed *"every register: clocked from `clk` through buffers only"*, but `comb_sources([c[4]])` never checked `c[0] == "buf"`, allowing `INVx*` (or `FA24`/`POP7`) cells on clock trees (`negedge` clocking). Fixed in `bundle/algebra_check.py` (`buf_only=True` enforcing `c[0] == "buf"` on every clock cone) and verified via SymbiYosys `multiclock` BMC. *(Note: Matthew's `verify_macro` `step` task also pulsed `clk` `0 -> 1 -> 0` while holding `x_in` constant before sampling `y_out`, masking `negedge`-clocked registers in functional sim unless `x_in` is launched and `y_out` is sampled on `posedge clk`.)*
2. **Regex declaration-order & comment-shadowing holes (Mutant `#77` & audit):** Original `algebra_check.py` ignored `wire` declaration order (accepting `#77`, where `ck4_m0` was used 5,853 lines before `wire ck4_m0;`, which `iverilog -g2012` rejects), did not strip `//` or `/* */` comments before `in src` substring checks (allowing `// assign y_out[0] = c4_q0;\n assign y_out[0] = 1'b0;` to pass!), and did not forbid cell outputs from driving primary inputs `x_in[...]`/`clk`. Fixed in `bundle/algebra_check.py` (backup kept at `bundle/algebra_check_orig.py`) and completely eliminated by adding the Yosys `write_json` front end (`python3 bundle/algebra_check.py net.json W.json`).
3. **Combinational cycle detection:** Replaced 1-state `state[id(c)] = 1` DFS in `expand()` with 3-color DFS (`visiting=1, done=2`) so any combinational loop raises an assertion failure instead of silently skipping back-edges.
4. **Soundness write-up:** Added the one-page soundness argument (stage stratification, exact mod-1024 elimination under arbitrary fan-out, top-column dropped carries, unconnected outputs, and $[-136, 136] \subset [-512, 511]$ integer lifting) to `bundle/README.md`.

---

## 6. Open Items, Carry-Over to `wg_head_bitpar_p4_96x52_u60`, and `sel2rtl` Issues

### Open Items
- **Independent offline weights (`U0_K2_1L_ExactNorm_1p5KB_FT_sp65.npz`):** Not present in `mjtomei/compression` (only an older `U0_K2_1L_gpu_sp65` testbench is committed under `fc_signoff/hbm_pareto_test`) and not yet shared by Matthew. While `extract_w.py`, black-box Verilator output probing (`4,608/4,608`), and byte-exact `gen_matvec_u0` regeneration prove `W.json` is the exact matrix compiled into `wg_w1_bitpar_p4_48x96_u60.v`, entry-by-entry comparison against the offline `.npz` checkpoint remains **open**.

### Carry-Over to `wg_head_bitpar_p4_96x52_u60.v`
Inspection of `fc_signoff/hbm_pareto_gls/pass1_rtl/wg_head_bitpar_p4_96x52_u60.v` (`gen_matvec_u0(..., in_bits=3, out_bits=6, is_w1=False)`) confirms it uses the exact same 7 leaf cell types (`BUFx4`, `BUFx8`, `INVx1`, `INVx8`, `MIRROR1F_POP7_3_GDS`, `FA24_1F_CUST`, `TCFF_1F_QUAD_CUST`) and 4-stage pipeline architecture. The Yosys JSON front end, reverse-topological mod-1024 engine, Stage-1 `c1_q` cut-point SAT decomposition, and SymbiYosys depth-7 sequential proof carry over directly with four parameter updates:
1. **Input encoding:** $K = 96$ **unsigned** 3-bit inputs (`x_in[287:0]`, values in $[0, 7]$; plane 2 has positive weight $+4$ rather than $-8$, `neg = (pol == "n")` across all 3 planes, and two's-complement row offset $c_u = (-7 n_{\text{neg}}) \bmod 1024$).
2. **Range bound check:** Confirm per row that $\max(7 n_{\text{pos}}, 7 n_{\text{neg}}) < 512$ (at $\sim 35\%$ density, $\sim 34 \times 7 = 238 < 512$) so mod-1024 congruence lifts uniquely to `signed [9:0]`. *(Note: with up to $\sim 35$ taps per plane instead of $17$, column-9 `FA24` carry drops can actively occur and are already handled soundly mod 1024.)*
3. **Output tail:** Replace `>>> 3` + 3-bit clamp + ReLU² LUT with `sh_m = sum_m >>> 2` and 6-bit signed saturation `clamp(sh_m, -32, 31)` (`y_out[311:0]`, 52 rows $\times$ 6 bits, packed 1.5 quad FFs per row in `u_c4_*`).
4. **Cut-point counter width:** Use 3 bit planes (`b in 0..2`) with 7-bit unsigned plane popcounts (`[6:0]`, holding counts up to $96$) instead of 5-bit `[4:0]`.

### `sel2rtl` Compiler Gaps Highlighted by This Comparison
1. **`"fraction": 0` crashes with `ValueError: negative shift count` in `slice.py`:** Fixed-point rounding terms compute `1 << (f - 1)` (and `1 << (2 * f - 1)`) unconditionally in `src/sel2rtl/slice.py`, crashing whenever integer-only format `"fraction": 0` is used (`sel/w1.json` uses `"fraction": 1` as a workaround).
2. **Ternary weights (`-1, 0, +1`) emitted as full constant multiplies with rounding adds, including `0`:** Constant multiplication does not strength-reduce `0 -> skip`, `+1 -> add`, `-1 -> sub`, inflating generic-synthesis gate count on sparse ternary matvecs.
3. **Single uniform word width across all wires:** Every wire uses the global `format.width` instead of per-wire interval/bit-width inference, widening narrow 4-bit inputs and small partial sums to full accumulator width.
