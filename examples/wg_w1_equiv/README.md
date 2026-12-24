# Equivalence check: `wg_w1_bitpar_p4_48x96_u60`

## Attribution & Credit

The hardware design under test (`fc_signoff/hbm_pareto_gls/pass1_rtl/wg_w1_bitpar_p4_48x96_u60.v`),
its 7 nm ASAP7 custom 1-fin cell architectures and behavioral models
(`fc_signoff/cells/v5_custom_cells_behav.v`: `MIRROR1F_POP7_3_GDS`, `FA24_1F_CUST`,
`TCFF_1F_QUAD_CUST`), the netlist generator (`hbm_phy_v2_pass1.py`), and the trained
`U0_K2_1L_ExactNorm_1p5KB_FT_sp65` ternary weight matrix recovered here (`W.json`,
`ref.v`, `sel/w1.sel`) are the work of **Matthew Tomei** ([`@mjtomei`](https://github.com/mjtomei),
[`mjtomei/compression`](https://github.com/mjtomei/compression)). The recovered weight
files are included here with his permission.

---

Checks the netlist `fc_signoff/hbm_pareto_gls/pass1_rtl/wg_w1_bitpar_p4_48x96_u60.v`
from [`mjtomei/compression`](https://github.com/mjtomei/compression) (commit `cf26527a345a3acccd3e9e58cf15a5d8121a3e9b`,
file SHA-256 `1a3f164a9830bf19e155ddea73aa289a0ba5739606cd34c31cfd5bc295b53107`)
against this function, for every input:

    y[m] = lut[clamp((W[m] . x) >> 3, 0, 7)]     lut = 0, 0, 1, 2, 4, 6, 9, 12

with `x` 48 signed 4-bit values (`x_in[191:0]`), `W` a 96 x 48 ternary matrix (`1,630`
nonzeros, at most 17 per row), `y` 96 unsigned 4-bit values (`y_out[383:0]`), and four
rising-edge register stages between input and output. This is the same function as `py()`
in `verify_macro` of `hbm_phy_v2_pass1.py`. See [`REPORT.md`](REPORT.md) for the full
verification report, timings, and mutation-campaign results.

## Run

Point `<netlist.v>` at `fc_signoff/hbm_pareto_gls/pass1_rtl/wg_w1_bitpar_p4_48x96_u60.v`
and `<cells.v>` at `fc_signoff/cells/v5_custom_cells_behav.v` in a checkout of
`mjtomei/compression` at commit `cf26527a345a3acccd3e9e58cf15a5d8121a3e9b`:

    # 1. Recover W.json from Stage-1 wiring (all 4 bit planes per row must agree)
    python3 extract_w.py <netlist.v>

    # 2. One-line check against the offline trained NPZ (when available locally)
    python3 -c "import json, numpy as np; assert np.array_equal(np.load('U0_K2_1L_ExactNorm_1p5KB_FT_sp65.npz')['w1'], json.load(open('W.json'))); print('EXACT 96x48 MATCH')"

    # 3. Word-level mod-1024 algebraic + pipeline-stage + clock-tree proof (Verilog or Yosys JSON)
    python3 algebra_check.py <netlist.v> W.json

    # 4. Complete 96-row bit-level formal proof (288 UNSAT miters via Yosys + ABC + CaDiCaL, ~2 min)
    python3 prove_bit_level.py <netlist.v> --check-bugs

    # 5. Sequential depth-7 proof with real TCFF_1F_QUAD_CUST & unconstrained 6,512-FF initial state (SymbiYosys + Bitwuzla)
    python3 prove_sequential.py <netlist.v> <cells.v>

    # 6. Clocked RTL simulation (32 seed-505 vectors + 4-state X-flush + 102,405 back-to-back vectors in Icarus 13.0 / Verilator)
    python3 simulate_clocked.py <netlist.v> <cells.v>

To remove the Verilog regex parser from the trust base in step 3, export unoptimized Yosys JSON
(`read_verilog leaf_bb.v <netlist.v>; hierarchy -check -top wg_w1_bitpar_p4_48x96_u60; proc; write_json net.json`)
and pass `net.json` directly to `python3 algebra_check.py net.json W.json`.

`algebra_check.py` replaces each cell by the integer identity it satisfies and
substitutes from each row's final sum back to the inputs, mod 1024. It also
checks that every register is clocked from `clk` through buffers only, that the
combinational cone is acyclic, and that stage k reads only stage k-1.

## Soundness argument (reverse-topological substitution mod 1024)

1. **Stage-stratified synchronous unfolding.** Every register cell `TCFF_1F_QUAD_CUST`
   has clock input driven solely by `clk` through `BUFx*` buffers (`Y = A`), so all
   flip-flops sample on the same rising edge `posedge clk`. Partitioning registers by
   stage tag $k \in \{1, 2, 3, 4\}$ (`u_c{k}_*`), every stage-1 `D` cone reads only
   `x_in`, every stage-$k$ `D` cone ($k \in \{2, 3, 4\}$) reads only stage-$(k-1)$ `Q`
   nets, and `y_out` is wired directly to stage-4 `Q` nets. Each combinational stage is
   verified acyclic via 3-color DFS. Consequently, for every cycle $t \ge 4$,
   `y_out` at cycle $t$ is a pure function of `x_in` at cycle $t - 4$ obtained by
   identifying $Q_i = D_i$ across the four feed-forward register cuts.
2. **Exact cell identities over $\{0,1\}$ and reverse-topological elimination.**
   For any Boolean assignment $v: V \to \{0,1\}$ to the unrolled DAG $G = (V, E)$,
   every leaf cell satisfies an exact integer equation over $\mathbb{Z}$ (proved
   exhaustively over $\{0,1\}^d$ in `lemmas.v`):
   - `BUF` / unrolled `FF`: $Y = A$ ($Q_j = D_j$).
   - `INV`: $Y = 1 - A$.
   - `MIRROR1F_POP7_3_GDS`: $C_0 + 2 C_1 + 4 C_2 = \sum_{i=0}^{6} X_i$.
   - `FA24_1F_CUST`: $(1 - \text{SN}) + 2(1 - \text{CON}) = A + B + \text{CI}$, equivalently $\text{SN} + 2\,\text{CON} = 3 - (A + B + \text{CI})$.
   - 10-bit `$add` (`sum_m = S + C + T`): $\sum_{j=0}^{9} 2^j Y_j \equiv \sum_{j=0}^{9} 2^j (S_j + C_j + T_j) \pmod{1024}$.

   Starting from $E_0(v) = \sum_{j=0}^{9} 2^j\,\text{sum}_{m,j}(v)$, `expand()` maintains
   $E_0(v) \equiv C + \sum_{n \in V} \alpha_n v(n) \pmod{1024}$. Processing cells in
   **reverse topological order** (every downstream consumer of cell $c$'s outputs is
   eliminated before $c$) guarantees that when $c$ is popped, $\alpha_o$ already holds
   the complete sum of coefficients across **all fan-out branches** of output $o$, and
   no later substitution can re-introduce $o$. For multi-output compressors, checking
   $\alpha_{C_1} \equiv 2\alpha_{C_0},\; \alpha_{C_2} \equiv 4\alpha_{C_0} \pmod{1024}$ (`POP7`)
   and $\alpha_{\text{CON}} \equiv 2\alpha_{\text{SN}} \pmod{1024}$ (`FA24`, noting
   $\alpha_{\text{SN}} + \alpha_{\text{CON}} \equiv 3\alpha_{\text{SN}} \pmod{1024}$) ensures
   the weighted sum of $c$'s outputs collapses identically to an affine linear form in
   $c$'s inputs modulo $1024$.
3. **Fan-out $> 1$, dropped carries, and unconnected outputs.**
   - *Fan-out $> 1$:* In `wg_w1_bitpar_p4_48x96_u60.v`, primary inputs `x_in[i]` (fan-out $\le 4$)
     and stage-1 `BUFx8`/`INVx8` tap buffers `xp_*`/`xn_*` (fan-out $6\text{--}16$) drive
     multiple rows/planes, while all $2{,}547$ `FA24` and $768$ `POP7` compressor nets
     have fan-out $1$ inside a single row. Even when any internal net has fan-out $> 1$,
     reverse-topological order accumulates all branch weights into $\alpha_o \pmod{1024}$
     before $o$'s driver is substituted, keeping linearity exact.
   - *Dropped carries at the top column:* Any carry out of bit column $9$ ($2^9 = 512$)
     carries weight $2^{10} = 1024 \equiv 0 \pmod{1024}$. If an `FA24` sits at column $9$
     with $\alpha_{\text{SN}} = 512$ and dropped carry ($\alpha_{\text{CON}} = 0$), the
     ratio check $0 - 2\cdot 512 = -1024 \equiv 0 \pmod{1024}$ holds and
     $512\,\text{SN} = 512(1 - ((A+B+\text{CI}) \bmod 2)) \equiv 512 - 512(A+B+\text{CI}) \pmod{1024}$,
     matching `const += a + b` ($512 + 0 = 512$). (In this $48\times 96$ netlist, max row
     nonzeros is $17$, so all $2{,}547$ `FA24.CON` nets lie in columns $\le 9$ with
     fan-out $1$, and column-10 carries are dropped only in the 10-bit `sum_m` adder.)
   - *Unconnected / zero-sink outputs:* Five unused `TCFF_1F_QUAD_CUST` lanes (`.Q1()` once,
     `.Q2()` twice, `.Q3()` twice) and $288$ `sum_m[2:0]` bits shifted out by `>>> 3` have
     zero weight ($\alpha_o = 0$) in `expr`. Any unused single-output dead gate is never
     visited; if one output of an active `FA24`/`POP7` were left unconnected at column
     $< 9$ ($\alpha_{\text{SN}} \in \{1,2,\dots,256\}$, $\alpha_{\text{CON}} = 0$), the
     weight check $(0 - 2\alpha_{\text{SN}}) \bmod 1024 \ne 0$ immediately rejects it.
4. **Lifting $\bmod\;1024$ to $\mathbb{Z}$ and the output tail.**
   When `expand()` terminates at `x_in` with `const == 0` and coefficients matching
   $\sum_{k=0}^{47} W[m][k]\,x_k \pmod{1024}$, observe that each row has $\le 17$ nonzeros
   and $x_k \in [-8, 7]$, so $|W[m]\cdot x| \le 17 \times 8 = 136 < 512$. Since `sum_m` is
   `signed [9:0]` in $[-512, 511]$, congruence modulo $1024$ implies exact integer equality
   $\text{sum}_m = W[m]\cdot x$. Finally, the combinational tail from `sum_m[9:0]` to
   stage-4 `D` inputs (`r2_m[3:0]`) is verified exhaustively across all $1{,}024$ 10-bit
   values against `lut[clamp(s >> 3, 0, 7)]`.
5. **Checker holes found by mutation & audit, and fixes applied to `algebra_check.py`:**
   - *Clock-tree polarity hole (mutants `#140`, `#164`, `#179`):* `comb_sources([c[4]])`
     previously checked only that the leaf source was `clk`, allowing `INVx*` cells on
     clock trees (`negedge` clocking). Fixed by enforcing `c[0] == "buf"` along every clock cone.
   - *Declaration-order & comment-shadowing holes (mutant `#77` & audit):* Added comment
     stripping, IEEE declaration-before-use checks, exact `assign`/`always` counts,
     primary-input multi-driver rejection, 3-color cycle detection, and the Yosys `.json` front end.

## What was run (yosys 0.72 via yowasp, z3 5.5)

| Check | Result |
|---|---|
| All 96 rows: sum == W.x mod 1024, for all inputs | passed |
| Output stage equals the reference for all 1024 sums | passed |
| Four planted bugs (input polarity, sum/carry swap, constant bit, register bypass) | all rejected |
| Cell identities and output stage, proved by yosys from the repo's behavioural models (`lemmas.v`) | 3 of 3 proved |
| Netlist read by yosys and evaluated on 68 vectors against the reference | 0 mismatches |
| Bit-level SAT on one row (yosys sat, z3 on the SMT2 export) | did not finish in about 3 minutes |

## Limits

- W is recovered from the netlist's first-stage wiring. It was not compared with
  the trained weights, which are not in the repository.
- The algebraic proof depends on this script's own parsing of the netlist. The
  yosys evaluation is the cross-check that the parsing is right.
- BUF and INV standard cells are modelled as buffer and inverter, matching the
  repo's own gate-level library. Timing, hold and physical checks are out of scope.
- `cells_comb.v` makes the registers transparent. It is used only for the yosys
  evaluation, not for the register-stage check.

## SEL

`sel/w1.sel` is the linear part as a SEL program. `sel2rtl build w1.sel --prove`
(sel2rtl 0.5.3) builds it in about 17 s with both proofs passing and zero error
against SEL on 64 vectors. In generic gates (yosys `synth; abc -g AND`) it is
about 78,000 AND gates for the linear part alone in one clock, against about
45,000 for the whole four-stage netlist including the output stage.
