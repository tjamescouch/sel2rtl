# Silicon Optimization Plan: LFE5U-25F (`iCESugar-Pro`)

Four hardware optimization directions for `sel2rtl` on the physical Muse Lab iCESugar-Pro (`Lattice ECP5 LFE5U-25F-6BG256C`: `24,288` LUT4s, `28` `MULT18X18D` `18x18` multipliers, `56` `DP16KD` `18-Kb` block RAMs, `32 MB` SDRAM, `25 MHz` reference clock / ECP5 `EHXPLLL` up to `75-100 MHz`).

The guiding hardware constraint from `boards/icesugar-pro/README.md` is the wire ratio: `block4_s` finishes a scheduled transformer pass in `632` clocks (`25 us` at `25 MHz`), while `64` bytes over `115200` UART takes `5,500 us`. Where the ECP5 beats a CPU or GPU is not giant dense GEMMs, but **zero-launch-latency iterative `@` (`argmin`) solvers, wire-speed on-chip gradient updates, bit-parallel combinatorial spin flips, and primal-dual equilibrium dynamics** whose inner loops stay entirely on-chip for hundreds or thousands of ticks per packet.

Every build below is gated on the standard five-referee stack (`slice.build` float64/KKT bound, 3-way bit-exact Python == Icarus == `owaveform`, `yosys + z3` equivalence, `z3` inductive no-overflow within `formal.bounds`, and physical ECP5 verification via UART + `owaveform` WebHID `JTAGG` `ER1` waveform capture).

---

## 1. Sub-Microsecond Constrained QP / Model Predictive Control (`boxqp` & Cerebellar Motor Reflexes)

### Goal
Move `boxqp4` (`src/example_mpc.py`) and multi-step horizon MPC onto physical ECP5 silicon as a self-contained $K$-step solver core (`start` -> $K$ unrolled-in-time `pgd` ticks on-chip -> `done`), driving either physical breakout actuators or Kindera's 3D VRM joint targets (`motor0.Wm`) as a real-time "cerebellar" smoothing co-processor.

### SEL Formulation & Hardware Mapping
- **Objective:**

  ```math
  \arg\min_{u}\ 0.5\,(u\cdot Q\,u)+c\cdot u\quad\text{s.t.}\quad u\ge u_{\min},\ \ u\le u_{\max}
  ```

  ```sel
  @[u] 0.5 (u . Q u) + c . u  st  u >= u_min, u <= u_max
  via pgd(alpha)
  ```
- **Multi-tick on-chip wrapper (`solve_k`):** Hold problem vector `c` (target tracking error / joint residual) from the host, step the `z3`-proved `Q4.14` projected-gradient datapath for $K \in \{32, 64, 128\}$ internal clocks at `50-75 MHz` (`0.4-1.7 us` total solve time, `< 8` of `28` `MULT18X18D` blocks), and emit converged `u*` plus active-set saturation flags (`u == u_min`, `u == u_max`).
- **Two concrete demos:**
  1. **Kindera Cerebellar Co-Processor:** Host sends raw cortical joint impulses from Lily's transformer premotor head (`motor0.Wm`) over USB CDC (or 1-2 Mbaud UART); ECP5 enforces joint-angle, velocity, and jerk box constraints in `< 2 us` before rendering on the VRM rig.
  2. **Physical Plant / Grid Step Tracking:** Pair with `boards/icesugar-pro/prices/` (`lmp5` / `pjm5q`) to step live disturbance profiles while streaming `JTAGG` `ER1` active-set transitions into `owaveform` (`Capture Hardware Trace` -> silicon vs. simulated VCD overlay).

### Verification Gates
- `z3` 1-tick inductive no-overflow across all `c` in `formal.bounds`.
- KKT complementary slackness residual `< 2e-4` against float64 `sel.Program`.
- `200 / 200` physical ECP5 packets bit-exact with `verify_slice.mjs`.

---

## 2. Wire-Speed On-Chip Continual Learning (`sel2rtl.derive` `sgd` / `pgd` in Zero-Wait BRAM)

### Goal
Put gradient descent itself on silicon (`gd_learner_d`, `lms4_d`, `mlp3`) so weights update on **every sample clock** inside registers and `DP16KD` SRAM — millions of `@` gradient steps per second with zero host round-trip.

### SEL Formulation & Hardware Mapping
- **Objective:** Streamed supervised or system-identification loss differentiated symbolically by `sel2rtl.derive`:

  ```math
  \begin{aligned}
  \arg\min_{W_1,\,b_1,\,W_2,\,b_2}\ &\mathbb E_{(x,y)\sim\mathrm{Stream}}\ 0.5\,\lVert W_2\,\mathrm{relu}(W_1x+b_1)+b_2-y\rVert^2 \\
  \text{s.t.}\quad&W_1\ge-B,\quad W_1\le B,\quad W_2\ge-B,\quad W_2\le B
  \end{aligned}
  ```

  ```sel
  @[W1, b1, W2, b2] E[(x, y) ~ Stream] 0.5 ||W2 relu(W1 x + b1) + b2 - y||^2
  via pgd(eta)  st  W1 >= -B, W1 <= B, W2 >= -B, W2 <= B
  ```
- **Why `pgd` unlocks formal safety for hardware learners:** Today in `example_formal.py`, unconstrained on-chip learners are rightly refused by named register because unbounded `sgd` weights can overflow under adversarial streams. Adding symmetric weight box bounds (`[-B, B]`) turns the derived learner into a `pgd` recurrence whose weight registers have a **closed `z3` inductive no-overflow invariant**!
- **Target application:** Real-time acoustic echo / active noise cancellation (ANC) or non-stationary plant tracking where the target function flips mid-stream (`16-48 kHz` audio I2S/PDM or high-rate synthetic disturbance generator on-chip, streaming live weight norms and prediction error $e_t = \hat{y}_t - y_t$ to `owaveform`).

### Verification Gates
- `z3` inductive no-overflow proof passes on box-projected learner registers (`W1`, `b1`, `W2`, `b2`, activations, and gradients).
- Mid-stream target-flip recovery verified bit-for-bit across Python integer ref, Icarus, `owaveform`, and ECP5 silicon.

---

## 3. Bit-Parallel Ising / QUBO Combinatorial Annealer (`anealer_math` on `24,288` LUT4s)

### Goal
Exploit the `24,288` 4-input LUTs and `56` `DP16KD` BRAMs on the LFE5U-25F for discrete combinatorial optimization (`s_i \in \{-1, +1\}` or `x_i \in \{0, 1\}`), where single-bit XNOR-popcount spin couplings and parallel hardware LFSRs evaluate hundreds of millions of spin flips per second at `< 1 W` — bridging `anealer_math` directly into `sel2rtl`.

### Formulation & Hardware Mapping
- **Ising / Max-Cut / QUBO Objective:**
  $$H(s) = -\frac{1}{2} \sum_{i, j} J_{ij} s_i s_j - \sum_i h_i s_i, \qquad s_i \in \{-1, +1\}$$
- **Two hardware architectures on LFE5U-25F:**
  1. **Bipartite / Checkerboard Chromatic Gibbs & Simulated Annealing (`LUT4` + `LFSR` array):** Partition spins into independent color classes so `64-256` non-adjacent spins compute local fields $\Delta H_i = 2 s_i (\sum_j J_{ij} s_j + h_i)$ and flip simultaneously in **1 clock cycle** (`50 MHz` $\times$ `128` parallel spins = **`6.4 billion` candidate spin evaluations/sec**), using integer fixed-point inverse temperature $\beta_t$ schedule and per-site `xoshiro` / maximal-length LFSR comparators (zero DSP multipliers required for $\pm 1$ / small-integer $J_{ij}$!).
  2. **Continuous Relaxed Simulated Bifurcation (`MULT18X18D` scheduled pipeline):** Compile symplectic Euler simulated-bifurcation recurrences directly through `slice.py` using scheduled `Q4.14` multipliers (`docs/schedules.md`) for dense weighted QUBOs up to `64-128` variables stored in `DP16KD` (`J` matrix in BRAM, avoiding `RSTA` reset gating per PR #83 bringup note).

### Verification Gates
- Deterministic LFSR seed gives bit-exact spin trajectories across Python reference, Icarus, `owaveform`, and physical ECP5.
- Certifies ground-state energy on planted Max-Cut / 3-SAT / Sherrington-Kirkpatrick benchmark instances from `anealer_math`.

---

## 4. Primal-Dual Nash Equilibrium & Saddle-Point Game Solver (`minimax` via `dual_ascent`)

### Goal
Extend `sel2rtl.derive`'s existing `via dual_ascent(alpha, beta)` pass (currently powering `lmp5` and `lmp14` power-grid congestion pricing) to two-player zero-sum and general-sum matrix / polymatrix games — giving Kindera and `emergent-inference` a deterministic hardware equilibrium referee and viewable convergence dynamics in `owaveform`.

### SEL Formulation & Hardware Mapping
- **Bilinear Saddle-Point / Regularized Matrix Game ($\Delta_m \times \Delta_n$ simplex projection or entropy-regularized replicator / optimistic gradient descent-ascent):**
  $$\min_{x \in \Delta_m} \max_{y \in \Delta_n} \; x^\top A y + \frac{\tau}{2}\|x\|^2 - \frac{\tau}{2}\|y\|^2$$
- **Hardware Datapath:**
  - Payoff matrix $A \in \mathbb{Q}^{m \times n}$ (`m, n <= 16`) loads over UART/WebHID into `DP16KD` or registers.
  - Optimistic Projected Gradient Descent-Ascent (`OGDA`, which converges at $O(1/T)$ in bilinear games where naive GDA orbits!) projects onto the probability simplex $\Delta_m$ via fixed-point sorting/thresholding or box-capped dual variables (`[cap C]`).
  - Exposes live mixed-strategy probabilities $(x_t, y_t)$ and exploitability gap $\max_j (A^\top x_t)_j - \min_i (A y_t)_i$ to `owaveform`'s `owave_jtag_la` `JTAGG` ring buffer so students and researchers can watch cyclic GDA orbits vs. damped OGDA convergence on real silicon waveforms.

### Verification Gates
- `z3` inductive simplex/box bound invariant (`0 <= x_i <= 1`, no fixed-point wrap).
- Exploitability gap `< 1e-3` against exact LP / Lemke-Howson float64 witness on Rock-Paper-Scissors, Matching Pennies, Stag Hunt, and random $8 \times 8$ payoff matrices.

---

## Execution Order

1. **Rung A — Multi-tick On-Chip `boxqp4_k` + `owaveform` WebHID JTAGG Trace Demo:** Smallest delta from today's working board (`src/example_mpc.py` + `boards/icesugar-pro/top.v` + `owave_jtag_la` BRAM trace buffer).
2. **Rung B — Box-Bounded `z3`-Proved On-Chip `mlp3_pgd` Learner:** Closes the formal no-overflow gap on hardware learners by pairing `sel2rtl.derive` with weight box projection.
3. **Rung C — Primal-Dual / OGDA Matrix-Game Equilibrium Core:** Connects `sel2rtl`'s `dual_ascent` directly to Kindera's Game Theory payoff matrices.
4. **Rung D — Bit-Parallel Ising / QUBO Annealer Core:** New combinatorial RTL family linking `anealer_math` and `sel2rtl`.
