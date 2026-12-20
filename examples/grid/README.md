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

Given generator outputs $g$, total load $D$, shift-factor line flows
$H g + f_0$, and line limits $f$:

$$\min_g \; \sum_i \left(a_i g_i^2 + b_i g_i\right) \quad \text{s.t.} \quad \mathbf{1}^\top g = D, \;\; |H g + f_0| \le f, \;\; 0 \le g \le g^{\max}$$

With dual multiplier $\lambda$ on power balance $\mathbf{1}^\top g = D$
and non-negative tolls $\mu^+, \mu^-$ on the upper and lower line limits
$\pm(H g + f_0) \le f$, the locational marginal price vector across all
buses is $\text{LMP} = \lambda \mathbf{1} - \text{PTDF}^\top (\mu^+ - \mu^-)$.

Scope boundaries (what is not claimed):
- **DC approximation only** — lossless real-power flow; no voltages or
  reactive power.
- **Modified congested test cases** — the unmodified linear-cost `pjm5`
  case pins the published MATPOWER dispatch and LMPs; the dual-ascent
  hardware builds use `pjm5q` (`pjm5` with `0.01 $/MW²h` quadratic cost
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
  16.98 / 26.38 / 30.00 / 39.94 / 10.00 $/MWh. Both assertions —
  dispatch and LMPs — are in `reference.py`, not just this caption.
- **ieee14 is uncongested**: one price, 39.0162 $/MWh at all 14 buses.
- **`--selftest` exercises the congested quadratic path** (no stock
  case has both quadratic costs and a binding line): ieee14 with line
  1–2 capped at 80 MW; the active-set answer matches an independent
  trust-constr solve of the same QP to the stated tolerance, the cap
  binds, and congestion separates the prices.

```sh
python3 sel2rtl/examples/grid/reference.py             # both cases + JSON
python3 sel2rtl/examples/grid/reference.py --selftest  # congested QP path
```

The committed `*_reference.json` files are the reference prices later
milestones compare against; CI re-runs the solver and fails if they
drift. Two more cases join as the ladder needs them: **pjm5q** (pjm5
with 0.01 $/MW²h on every generator, since dual ascent needs strictly
convex costs) and **ieee14c** (ieee14 with an **imposed** 80 MW cap on
line 1-2 — the source data has no limits, and cases.py says so), both
certified by the same solver.

## Milestone 1 — the iteration, in SEL (done)

Dual ascent is the loop the hardware will eventually run, so it is
written once, as SEL recurrences, and never mirrored: `gen_dual.py`
renders `dual5.sel` from the case data (prices need strictly convex
costs, so the case is **pjm5q** — pjm5 with 0.01 $/MW²h on every
generator, reference solved by the same certified solver), and
`run_dual.py` evaluates it with sel itself. Every right-hand side reads
t−1, both projections are `relu`, and the returned series is the LMP
vector:

```
g[t]   = pmax − relu(pmax − relu(c2inv ⊙ (lmp_at_gen[t−1] − c1)))
lam[t] = lam[t−1] + α (D − Σ g[t−1])
mu±[t] = relu(mu±[t−1] ± β (flow[t−1] ∓ fmax))
lmp[t] = lam[t]·1 − PTDFᵀ(mu⁺[t] − mu⁻[t])
```

What is checked: the final prices sit within 1e-5 $/MWh of the
milestone-0 reference (measured 4.5e-7, the reference JSON's own
rounding floor); the congestion spread across buses matches; and the
convergence **speed** is pinned both ways — inside 1e-3 $/MWh by
t = 400 (measured t = 174 of 1200 at α = 60, β = 120), and *not*
converged by t = 100, so the pin catches a silently easier problem as
well as a slower one. That measured rate is the plan's named risk
(first-order methods crawl); on the 5-bus it is a non-issue.

```sh
python3 sel2rtl/examples/grid/run_dual.py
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
python3 sel2rtl/examples/grid/run_flow.py
```

## Milestone 3 — the price is a register (done)

`dispatch14.sel` compiles the uncongested dual ascent for the IEEE
14-bus case: one Q8.16 register holding the price in $/MWh, five
generators bidding their marginal curves back, the balance residual
driving the update. The input stream is the **load deviation**, so a
zero stream is the market at rest and a step is a tracking problem.
Checked, after slice's own referees (integer reference, Icarus 256
steps bit-exact, SEL float within 5.1e-5):

- at rest the register reads 39.0126 $/MWh against the milestone-0
  reference 39.0162 (bar 0.01: the flat region of the bid stack —
  dual slope 0.136 — is where first-order ascent crawls, exactly the
  plan's named risk, measured here); since the case is uncongested that
  one register is the price at all 14 buses (the reference LMP vector
  is asserted uniform, not assumed);
- dispatch at rest within 0.05 MW of the reference, generator by
  generator;
- **+30 MW at step 128, no reset**: the price walks to 40.1014 $/MWh
  against a fresh certified reference solve of the stepped case,
  40.1015 — off by 1.4e-5. Above the 40 $/MWh kink three more units
  turn marginal and the dual slope is 1.64; the Jacobi delay makes the
  loop second order, so stability needs √(α·slope) < 1 — α = 0.5, and
  the stated reason sits as a comment on the constant.

```sh
python3 sel2rtl/examples/grid/run_dispatch.py
```

## Milestone 4 — congested LMPs in hardware (done)

`lmp5.sel` / `lmp14.sel` run the full projected dual ascent: the energy
price and both line-multiplier vectors as Q8.16 registers, every
projection a relu, 56 (resp. 37) multiplier sites. Icarus runs 2000
(resp. 1001) steps bit-exact. The runner reads the market off the
registers and holds it to the certified references:

- **pjm5q**: five bus prices within 7.8e-5 $/MWh at rest; the mu
  register for line 4–5's *lower* limit charged at 44.52 $/MWh with
  line 1–2's registers empty — congestion located, not just present —
  and the reconstructed flow on 240 MW; then +50 MW of load at step
  1200 with no reset walks all five prices to a fresh certified
  reference of the stepped case within 1.1e-4 $/MWh.
- **ieee14c**: fourteen bus prices within 5.6e-4 $/MWh; the imposed
  80 MW cap priced at 14.10 $/MWh on line 1–2's upper side, every other
  register empty.

The binding-side check is generic: the runner asserts that *exactly*
the reference's binding lines carry charge, on the certified side, at
the certified price.

```sh
python3 sel2rtl/examples/grid/run_lmp.py
```

## The ladder ahead

5. **Tracking dispatch** — load steps without reset, on the ECP5 board
   path (the no-reset half is done: see milestones 3 and 4).
6. **Release** — README hero, measured cost, the refused proofs named.
7. *(stretch)* AC corrections.

Expected refusals, stated up front: the dual integrators accumulate
without a hard bound, so the no-overflow proof will likely refuse them
— the float shadow is the guarantee there, and the report must name
the register, as `example_formal.py` already does for its cases.
