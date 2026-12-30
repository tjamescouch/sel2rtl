# The grid examples: locational prices, in hardware

Electricity markets price every bus of the network separately: the
locational marginal price is the cost of serving one more megawatt at
that bus, and when a line congests, the prices split. This family
builds that computation — DC power flow in shift-factor form, economic
dispatch with quadratic costs, dual-ascent LMPs — down to fixed-point
Verilog, held to the same bar as every other build in this repo: an
independent reference, a bit-exact integer shadow, and named refusals
where a proof cannot be had.

## The problem

Given generator outputs $`g`$, total load $`D`$, shift-factor line flows
$`H g + f_0`$, and line limits $`f`$:

```math
\min_g \; \sum_i \left(a_i g_i^2 + b_i g_i\right) \quad \text{s.t.} \quad \mathbf{1}^\top g = D, \;\; |H g + f_0| \le f, \;\; 0 \le g \le g^{\max}
```

With dual multiplier $`\lambda`$ on power balance $`\mathbf{1}^\top g = D`$
and non-negative tolls $`\mu^+, \mu^-`$ on the upper and lower line limits
$`\pm(H g + f_0) \le f`$, the locational marginal price vector across all
buses is $`\text{LMP} = \lambda \mathbf{1} - \text{PTDF}^\top (\mu^+ - \mu^-)`$.

Scope boundaries (what is not claimed):
- **DC approximation only** — lossless real-power flow; no voltages or
  reactive power.
- **Modified congested test cases** — the unmodified linear-cost `pjm5`
  case pins the published MATPOWER dispatch and LMPs; the dual-ascent
  hardware builds use `pjm5q` (`pjm5` with `0.01 USD/MW²h` quadratic cost
  added to every generator) and `ieee14c` (`ieee14` with an imposed
  `80 MW` limit on line 1–2, since the archive CDF has no line limits).

## Milestone 0 — the trusted prices (done)

Every later check compares against a reference, so the reference comes
first and must earn trust on its own:

- **`cases.py`** — the PJM 5-bus system (Li & Bo 2010, via MATPOWER's
  `case5.m`, "distributed with permission") and the IEEE 14-bus test
  case (1962, UW archive, via `case14.m`), entered from the published
  tables in per-unit form, with PTDF (shift-factor) matrices computed
  from the line reactances. The IEEE 14-bus source data carries **no
  line limits** (the CDF file gives none), so its base case is
  uncongested; any congested 14-bus variant in later milestones imposes
  a limit and says so.
- **`reference.py`** — an independent DC-OPF solver. Linear-cost cases
  go through scipy's HiGHS LP and its exact duals; quadratic-cost cases
  through an exact active-set KKT loop. Every answer must pass a
  certificate before anything is written: energy balance, line limits,
  generator bounds, stationarity (each interior generator's marginal
  cost equals the LMP at its bus), the sign conditions at the bounds
  (a generator at its ceiling is cheap for its bus, one at zero too
  dear), a price decomposition at **every** bus (LMP minus the line
  terms must be one constant energy price), complementary slackness,
  and 200 random feasible perturbations — feasible ones, drawn until
  200 are accepted — none of which lowers the cost. `--selftest` also
  tampers one price at a time, at every bus of pjm5 and the congested
  ieee14, and the certificate must refuse each.

What is checked, beyond the certificate:

- **pjm5 lands the published answer.** Dispatch comes out
  40 / 170 / 323.49 / 0 / 466.51 MW — the Pg column MATPOWER stores in
  `case5.m` — with line 4–5 binding at its famous 240 MW and LMPs
  16.98 / 26.38 / 30.00 / 39.94 / 10.00 USD/MWh. Both assertions —
  dispatch and LMPs — are in `reference.py`, not just this caption.
- **ieee14 is uncongested**: one price, 39.0162 USD/MWh at all 14 buses.
- **`--selftest` exercises the congested quadratic path** (no stock
  case has both quadratic costs and a binding line): ieee14 with line
  1–2 capped at 80 MW; the active-set answer matches an independent
  trust-constr solve of the same QP to the stated tolerance, the cap
  binds, and congestion separates the prices.

```sh
python3 examples/grid/reference.py             # both cases + JSON
python3 examples/grid/reference.py --selftest  # congested QP path
```

The committed `*_reference.json` files are the reference prices later
milestones compare against; CI re-runs the solver and fails if they
drift. Two more cases join as the ladder needs them: **pjm5q** (pjm5
with 0.01 USD/MW²h on every generator, since dual ascent needs strictly
convex costs) and **ieee14c** (ieee14 with an **imposed** 80 MW cap on
line 1-2 — the source data has no limits, and cases.py says so), both
certified by the same solver.

## Milestone 1 — the iteration, in SEL (done)

Dual ascent is the loop the hardware runs, written once as SEL
recurrences and never mirrored: `gen_dual.py` renders `dual5.sel` from
the case data (**pjm5q** — pjm5 with 0.01 USD/MW²h on every generator),
and `run_dual.py` evaluates it with sel itself. Generator outputs and
price updates are computed in the **same tick** (no stale `g[t−1]`
register), so projected dual ascent is standard unit-step projected
gradient ascent in the $`A^{-1/2}`$-scaled norm, guaranteed to settle
globally whenever

```math
L = \lambda_{\max}\!\left(A^{1/2} M Q^{-1} M^\top A^{1/2}\right) < 2.
```

```math
\begin{aligned}
g^*(y)&=p_{\max}-\mathrm{relu}\Big(p_{\max}-\mathrm{relu}\big(\mathrm{c2inv}\odot(\mathrm{lmp\_at\_gen}(y)-c_1)\big)\Big) \\
\mathrm{lam}_t&=\mathrm{clip}\Big(\mathrm{lam}_{t-1}+\alpha\,\big(D-\textstyle\sum g^*(y_{t-1})\big),\ 0,\ \mathrm{cap}\Big) \\
\mathrm{mu}^{\pm}_t&=\mathrm{clip}\Big(\mathrm{mu}^{\pm}_{t-1}\pm\beta\,\big(\mathrm{flow}(g^*(y_{t-1}))\mp f_{\max}\big),\ 0,\ \mathrm{cap}\Big) \\
\mathrm{lmp}_t&=\mathrm{lam}_t\,\mathbf 1-\mathrm{PTDF}^\top\big(\mathrm{mu}^+_t-\mathrm{mu}^-_t\big)
\end{aligned}
```

```
g*(y)  = pmax − relu(pmax − relu(c2inv ⊙ (lmp_at_gen(y) − c1)))
lam[t] = clip(lam[t−1] + α (D − Σ g*(y[t−1])), 0, cap)
mu±[t] = clip(mu±[t−1] ± β (flow(g*(y[t−1])) ∓ fmax), 0, cap)
lmp[t] = lam[t]·1 − PTDFᵀ(mu⁺[t] − mu⁻[t])
```

What is checked: $`L = 1.772 \lt 2`$ is asserted; final prices sit within
1e-5 USD/MWh of the milestone-0 reference (measured 4.5e-7); the
congestion spread across buses matches; and convergence **speed** is
pinned both ways — inside 1e-3 USD/MWh by t = 160 (measured t = 79 at
retuned $`\alpha = 25, \beta = 325`$ in per-unit, i.e. $`0.25, 3.25`$ in
USD/MWh), and *not* converged by t = 40.

```sh
python3 examples/grid/run_dual.py
```

## Milestone 2 — DC flow in RTL (done)

`flow5.sel` is the shift-factor product as hardware: the whole 6×5
PTDF matrix baked into Q8.16 constants, one multiply-add row per line,
one flow vector per clock. slice holds the build to its usual referees
— the exact integer reference in the generated testbench, Icarus
(65 steps bit-exact), and SEL's own float answer (max drift 5.6e-05,
bound 1e-3). On top of that, `run_flow.py` drives the stream to the
operating point the market actually solved to (milestone-0 dispatch
minus load) and reads the flows off the RTL trace: all six lines within
0.005 MW of `pjm5_reference.json`, the binding line carrying −240.00 MW
on its 240 MW limit — congestion you can watch in a waveform.

```sh
python3 examples/grid/run_flow.py
```

## Milestone 3 — the price is a register (done)

`dispatch14.sel` compiles the no-delay uncongested dual ascent for the
IEEE 14-bus case: one unclamped Q8.16 register holding the price in
USD/MWh, five generators bidding their marginal curves in the same tick,
the balance residual driving the update ($`\alpha = 1.125`$, $`L = 1.841 \lt 2`$).
The input stream is the **load deviation**, so a zero stream is the
market at rest and a step is a tracking problem. Checked, after slice's
own referees (integer reference, Icarus 256 steps bit-exact, SEL float
within 8.4e-5):

- $`L \lt 2`$ asserted, **proved overflow-free** on $`[0, 44]`$ USD/MWh
  across all $`\pm 100`$ MW load streams (without a clamp), and
  **40 random starts** in $`[0, 100]`$ USD/MWh all settle on the
  compiled fixed-point circuit within `5.5e-5 USD/MWh`;
- at rest the register reads `39.0161 USD/MWh` against the milestone-0
  reference 39.0162 USD/MWh (uniform across all 14 buses), with recovered
  dispatch within 0.01 MW of the reference;
- **+30 MW at step 128, no reset**: the price walks to 40.1015 USD/MWh
  against a fresh certified reference solve of the stepped case,
  40.1015 — off by 6.2e-5.

```sh
python3 examples/grid/run_dispatch.py
```

## Milestone 4 — congested LMPs in hardware (done)

`lmp5.sel` / `lmp14.sel` run the full same-tick projected dual ascent:
the energy price and both line-multiplier vectors as Q9.15 registers
(24-bit, $`[-256, +256)`$) clamped to $`[0, 100]`$ USD/MWh (strictly
above every optimal dual across $`\pm 100`$ MW), 35 (resp. 26)
multiplier sites (`slice`'s DAG common-subexpression interning shares
$`g^*(y_{t-1})`$ and $`H g^*(y_{t-1})`$ across all dual updates). Icarus
runs 2000 (resp. 1001) steps bit-exact. The runner asserts $`L \lt 2`$,
verifies **40 random dual starts** across $`[0, 100]`$ USD/MWh per
case on the compiled fixed-point circuit, and holds the market registers
to the certified references:

- **pjm5q** ($`\alpha = 0.25, \beta = 3.25`$, $`L = 1.772 \lt 2`$): five bus
  prices within 3.9e-4 USD/MWh at rest (40 random starts within 4.0e-4);
  line 4–5's *lower* limit charged at 44.52 USD/MWh with line 1–2's
  registers empty and reconstructed flow on 240 MW; +50 MW at step 1200
  with no reset walks all five prices to a fresh certified reference
  within 2.6e-4 USD/MWh.
- **ieee14c** ($`\alpha = 0.5625, \beta = 0.6875`$, $`L = 1.856 \lt 2`$):
  fourteen bus prices within 2.0e-3 USD/MWh (40 random starts within
  2.0e-3); the imposed 80 MW cap priced at 14.10 USD/MWh on line 1–2's
  upper side, every other register empty.

The binding-side check is generic: the runner asserts that *exactly*
the reference's binding lines carry charge, on the certified side, at
the certified price.

```sh
python3 examples/grid/run_lmp.py
```

## Formal range & no-overflow guarantees (done)

All four grid builds (`dcflow5`, `dispatch14`, `lmp5`, `lmp14`) carry
machine-checked `z3` inductive no-overflow proofs in `example_formal.py`
and `examples/grid/check_formal.py` on the exact integer semantics of
the compiled `Design` op graph (1-tick and 2-tick induction). Falsifiability
is asserted alongside the proofs: too-tight invariant boxes, planted
step-size bugs, and a `Q4.20` word under `dcflow5`'s line flows are each
rejected with a concrete run from reset that breaks the contract. A `z3`
timeout is reported as unknown and fails the check. `Q8.16` is also proved
overflow-free for `lmp5` and `lmp14` (2-tick induction), so their shipped
`Q9.15` word carries a spare range bit. `check_formal.py` also verifies the 100 USD/MWh
cap never binds on feasible optimal duals.

```sh
python3 examples/grid/check_formal.py
```

## Derived updates (done)

All three dual-ascent grid builds (`dispatch14`, `lmp5`, `lmp14`) are
derived directly from the stated primal DC-OPF selection
(`@[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, g . onesg = D0 + dload[, abs((Hm g) + ...) <= fmax]`
with `via dual_ascent(alpha[, beta]) [cap 100.0]`) by `sel2rtl.derive`,
with no `c2inv` or transposed `Ht` supplied: `check_derived.py` asserts
in CI that the derived Verilog and integer traces are bit-identical to
the hand-rendered builds, that wrong step sizes fail, and that
out-of-scope primal problems (such as linear-cost `pjm5` or coupled
Hessians) refuse by name.

```sh
python3 examples/grid/check_derived.py
```

## Emitter equivalence & ECP5 clock floors (done)

All four grid builds (`dcflow5`, `dispatch14`, `lmp5`, `lmp14`) are
proved equivalent to their compiled op graphs across all register states
and inputs via `yosys` + `z3` in `src/example_equiv.py`, and placed and
routed across three seeds on ECP5 (`LFE5U-25F-6` / `LFE5U-85F-8`) with
committed MHz floors enforced in CI by `src/example_fmax.py`:
`dispatch14` fits `25F-6` (`25.28 MHz` median, `19 MHz` floor, 6
`MULT18X18D`), while DSP-mapped 24-bit `dcflow5` (`67.82 MHz`, `50 MHz`
floor), `lmp5` (`17.31 MHz`, `13 MHz` floor), and `lmp14` (`16.32 MHz`,
`12 MHz` floor) hold their floors on `85F-8`.

With multipliers built from logic cells (`synth_ecp5 -nodsp`) all three price
builds fit the `25F-6`, and `example_fmax.py` holds that too. That is the form
[`boards/icesugar-pro/prices/`](../../boards/icesugar-pro/prices/README.md)
puts behind a serial port.
