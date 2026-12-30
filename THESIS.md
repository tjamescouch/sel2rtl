# THESIS.md — what "done" means

Status as of 18 Dec 2026, against sel2rtl 6e12ba6. Written from an
outside read of sel, sellab and sel2rtl. Thresholds marked (proposed)
are suggestions to argue about, not measurements.

## The thesis

SEL is a closed, analyzable language in which a model and its training
step are stated from primitives, and one compiler lowers both to
verified hardware, with no per-architecture code.

The claim is about analyzability, not line count. Attention in
jax.numpy is also ~20 lines; what it cannot offer is a complete syntax
tree a tool can read, refuse, prove things about, and lower whole.

## How to read this file

Each criterion has an ID, a check a machine can run, and today's
status. A criterion is met only when its check runs in CI. "It worked
on my machine once" is not met.

- Core (T1–T4): the thesis itself. All four must hold to claim it.
- Practical (T5–T6): the thesis is useful, not only true.
- Hardware (T7–T9): the thesis survives contact with a board and a
  cell library.

## Core

### T1. Attention compiles from source

`attn` in sel/examples/files/transformer/transformer.sel goes through
slice with a sidecar and nothing else.

- [x] docs/slice_survey.md shows transformer/transformer.sel | attn as
  compiles. Today: refused (same-step helper).
  Status 2026-12-19: the row reads "compiles (map): 48 register(s),
  8400 multiplier/table site(s)" -- and example_map.py asserts it, so
  the survey row is a test, not just a table.
- [x] slice lowers exp, division by a signal, and a map over positions
  (indexed families). Today: all three refused by name.
  Status 2026-12-19: exp and division by a signal lower (two of
  three). exp is a 4097-entry table over [-16, 0] (2049 over [-8, 0]
  until 2026-12-20), nearest entry,
  clamped at both ends; '/' is (a << F) / b truncated toward zero in
  one clock, 0 on a zero divisor. Both carry the T4 battery in
  example_softmax.py: Icarus bit-exact, SEL float check, planted
  one-LSB bugs caught; out-of-domain scores and zero-crossing
  divisors refuse on the data. The divider is PROVED by the
  yosys/z3 equivalence (bvsdiv truncates the same way, 17 builds);
  since 2026-12-29 so is the exp table, beside the sine's. No-overflow
  refuses division by name; exp propagates its table's range.
  ratio runs at 8.2 MHz and softmax2 (the two-way gate
  exp(a)/(exp(a)+exp(b))) at 17.2 MHz on the 25F -- the honest
  price of a one-clock divider, floored in CI. Maps remain.
  sqrt of a signal (branch opus/O1) is exact to the last bit and
  rounded to nearest, with no table: example_sqrt.py holds it to
  math.isqrt on every non-negative Q6.10 word in Icarus, and root and
  rms4 = x / sqrt(mean(x^2) + 1e-6) are both proved by yosys/z3. The
  proof cuts at each root; a root taken OF a signal quotient is the
  one shape tried that z3 does not finish (it reports a timeout, not a
  pass). A negative argument on the data is refused by register.
- [x] The slice-built block agrees with SEL's float answer within its
  sidecar bound, and with the hand-written block4 within the same
  bound.
  Status 2026-12-20: examples/slice/block4.sel composes attention,
  layer norm, relu MLP and readout with no model-specific code in
  slice. At Q7.13, on the 200 sequences block4 is judged on with the
  weights trained for it: 0.0010 from SEL and 0.0071 from block4,
  bound 0.02 for both. Icarus and owaveform are bit-exact; the
  equivalence proof covers the exp table. example_block_sel.py. The
  unrolled build has 1056 multiply or table sites, so it is not for
  the board; a scheduled build (`block4_s`) uses the square root unit
  and fits on the board (see T6 below).
- [ ] The survey headline moves off 0 of 19 compiling as spelled.
  Target: at least the attention and router families (proposed).
  Status 2026-12-20: 7 of 20 compile -- transformer attn, stories
  multi-head attn, modern, rosetta's head, and the router's dense, pool
  and route, with no model-specific code in slice. (The corpus check,
  src/check_sel_examples.py, is a different count: 96 files, one build
  each: 11 compile a definition from the file, 64 a streamed expression
  written in the checker, and 21 an expression with no input.) Compiling now means built:
  example_map.py, example_router.py and the survey build each from its
  own file, the learned matrices given to the hardware and to SEL alike
  (before F144 they only lowered). Stories' 2-index q[h, i] family and
  3D Wq[h] v weights now lower directly. The box stays open until the
  checks run in CI on main.

Not met by: adding a new hand-written emitter. That is the new
`Transformer()` approach this thesis argues against.

### T2. The training step is derived, not written

Given an objective and a solver line, the compiler produces the update
recurrence. Nobody types `w[t] = w[t-1] - lr * ...`.

- [x] Derived LMS from `@[w] E (w . x - y)^2` + a gradient-step solver
  is bit-identical to today's hand-written learnvec.sel build.
  Status 2026-12-19: sel2rtl.derive takes the objective through SEL's
  own parser, differentiates the syntax tree, and folds the square's
  factor into the step exactly (sgd(0.025) -> the hand-written 0.05).
  src/example_derived.py (in CI) asserts the derived build's Verilog
  equals the hand-written lms4.v and gd_learner.v text (module name
  aside) and the integer traces are identical over 601 steps; a wrong
  step size must NOT match, and a cube or a self-product is refused by
  name.
- [x] A network with one hidden ReLU layer learns on-stream from a
  derived update, and re-learns a mid-stream target change (the same
  test the linear learners pass today).
  Status 2026-12-19: sel2rtl.derive is reverse-mode on SEL's parse
  now -- the chain rule through relu is the gate (u > 0), a
  comparator; a matrix unknown's adjoint is the outer product,
  spelled reshape(g, n, 1) * reshape(x, 1, m); slice carries the
  matrix whole and flattens it to registers. The derived four-update
  program builds (SEL referees it to 3.3e-4 at Q8.16 over 1201 steps,
  flip included), Icarus holds it bit-exact over the same steps, the
  emitter is proved equal to the op graph, and the exact integer trace learns 0.35 -> 0.097,
  breaks to 0.76 at the teacher flip, re-learns to 0.097
  (src/example_mlp.py, in CI). What the deriver cannot invert it
  refuses by name: a transposed adjoint, a quadratic self-product,
  a power past 2. No per-model hints: the objective and init are the
  only inputs (init is data -- a ReLU layer started at zero has a
  zero gradient and never moves).
- [x] The tool emits the derived recurrence as a .sel file, so SEL
  itself runs it as the float referee. Status 2026-12-19: the derived
  out/<name>_d.sel is the build input; the float check runs SEL on it.

Today: every learner's update is written by hand in the source.

### T3. The language is closed

Every hardware build is a .sel file plus a sidecar. No example driver
emits Verilog.

- [x] A CI check fails if any file other than src/sel2rtl/slice.py, in
  any language, writes design Verilog (testbench generators such as
  boards/icesugar-pro/gen_tb.py are exempt).
  Status 2026-12-20: src/check_closed.py runs in CI and its list of
  remaining emitters is empty. There were seven; NOTES.md says what
  became of each.
- [x] Each hand-written emitter is either deleted or kept only as an
  independent cross-check of the slice build.
  Status 2026-12-20: all seven are gone. What some drivers keep is an
  integer model (ln_int, int_forward, int_block), which writes no
  Verilog and shares no code with slice.
- [ ] Every refusal has a name and a test. Today: true for slice; keep
  it true as the subset grows.

### T4. The checks scale with the subset

Each new construct arrives with all of the existing referees, not a
subset of them.

- [ ] Integer reference, Icarus, and SEL float check on every build.
- [ ] yosys + z3 next-state equivalence on every build, or a named
  gap. Today no build is a gap: the sine, exp and log tables are
  proved entry by entry, and at every index they are read with.
- [ ] No-overflow: proved, or refused by register with the reason.
- [ ] A planted one-LSB bug in each new primitive is caught. No
  planted bug, no credit for the check.

## Practical

### T5. No tax for being declarative

- [x] The SEL transformer and a hand-written jax.numpy equivalent,
  same task, same seed policy: held-out loss matches within noise, and
  wall-clock training time is within 1.5x (proposed).
  Status 2026-12-20: met, on one cold run each (sel
  examples/files/transformer/tax.py, three rounds, Apple M3 Ultra, JAX
  0.10.2). Held-out loss: SEL 0.4369 inside the twin's [0.4308, 0.4374]
  seed spread. Wall-clock at the example's own 500 steps: 1.29x, 1.30x
  and 1.33x (2.5s against 1.9s). The margin is thin enough to say how it
  was reached. Until this date the script read 1.91x (2.4s against
  1.2s), because the twin's clock started after JAX was imported and
  SEL's before; each clock now covers its side's imports, building and
  training, and reading the data is charged to SEL alone. With the old
  clocks the box would still be open: what is left of SEL's fixed cost
  is the compile and the witness's full-data measurement, which the twin
  does not make. A step costs SEL 1.21x to 1.28x the twin's. Not the
  bar, but measured beside it: with SEL keeping compiled code on disk
  (SEL_CACHE) a later run takes 0.83x to 0.88x of the twin's time.
  Earlier figures here (2.5x, 2.1x, 1.83x) came from the uneven clocks,
  and before F145 from a twin that called its compiled step from a
  Python loop.
- [x] The comparison script lives in the sel repo and runs in CI.
  Status 2026-12-19: tests/test_transformer.py::
  test_no_tax_for_being_declarative pins loss-in-band. The
  timings are printed, not asserted: CI machines vary too much to hold
  1.5x there. A guard fails only when a step costs over 2.5x the twin's.

### T6. "How" is separate from "what"

Pick one real execution technique. Cached decoding is the suggested
one.

- [x] It is expressed in a schedule or sidecar, with the .sel model
  unchanged.
  Status 2026-12-20: the technique is sharing units, not cached
  decoding. `"schedule": {"multipliers": 2, "dividers": 2}` in the
  sidecar builds the untouched attn4.sel on two multiplier blocks in
  397 clocks a step. Same integers as the one-clock build in Icarus
  and owaveform; equivalence proved clock by clock, the exp
  table's contents included; placed on the 25F at 65.8 MHz.
  docs/schedules.md, example_map.py.
  The transformer block was the test of that design: block4.sel on a
  schedule needed a square root unit and no other scheduler change.
  It is the board's core (example_block_sel.py, boards/icesugar-pro).
  Status 2026-12-19: OPEN; this box was ticked too early. decode.py
  re-implements the block by hand in numpy: it shows the cache is
  correct for this model, not that a schedule can express it.
  sel examples/files/transformer/decode.py decodes
  a growing context with a k/v cache replayed from the witness's
  qualified module parameters; transformer.sel is untouched and
  REFEREES every step (the causal mask makes a padded window exact at
  real positions; cached logits match net() to 4e-16). 12 positions
  evaluated against the model's 84 for the same six tokens. Pinned in
  tests/test_transformer.py. The technique's boundary is stated and
  is the model's, not the schedule's: the cache holds while the
  context GROWS; a sliding window re-positions every token under
  learned absolute positions, so there it is semantically void.
- [x] The number of compiler changes it needed is written down. Zero
  is a pass. More than zero is a finding: it means the schedule layer
  needs designing before more techniques are added.
  Status 2026-12-20: four, so a finding. There was no schedule layer:
  it needed a pass (schedule.py), an emitter, a start/done testbench
  and a proof. The design is docs/schedules.md. Two hundred random
  programs found two mistakes in that code and needed nothing added
  to it. Its real test is block4
  (C2.4): the count for that program is still to come.
  Status 2026-12-19: not yet known. The numpy replay never goes
  through a compiler, so its zero is vacuous. Having no schedule
  form that can say "cache k and v" is itself the finding.

Today: the `via ...` line and the sidecar are a partial split. Not
tested against a real technique.

## Hardware

### T7. A learner runs on the physical board

- [ ] The transformer block returns reference logits over UART from
  the iCESugar-Pro. Today: placed and routed, never run on hardware.
- [ ] A learner (retimed or interleaved) runs from a PLL clock at its
  measured rate, and its on-chip checksum equals the integer
  reference's.

### T8. The same design passes an open ASIC flow

Fabrication is optional. A clean layout is the evidence.

- [ ] One learner goes through LibreLane on an open PDK to a layout
  with clean DRC and LVS.
- [ ] Gate-level simulation of that netlist is bit-exact against the
  integer reference.
- [ ] Tables are ROM or logic and memories are macros; nothing relies
  on FPGA-style inferred arrays.

### T9. An honest baseline

- [ ] The same small model through one existing neural-network
  hardware flow. Area, clock rate and verification coverage are
  reported side by side, win or lose.

## What would falsify the thesis

Write these down now so they cannot be explained away later.

- Each new architecture needs slice changes beyond adding a primitive.
- Derived updates (T2) need per-model hints to come out right.
- The equivalence or float checks have to be weakened to admit exp,
  division or maps.
- T5 shows a large slowdown that only per-model tuning removes.

Any one of these means the claim shrinks to "a verified compiler for
clocked recurrences, plus generators". That is still a real result; it
is a different one.

## What is not being claimed

- That SEL is shorter than Python in a way that matters.
- That an FPGA or small ASIC learner competes with GPUs on large
  models.
- That learners get no-overflow proofs. They are refused today, for a
  sound reason.
- Any market interface, venue or latency figure.

## Suggested order

1. T3's CI check (cheap; makes the gap visible on every push).
2. T2's first box (derived LMS, bit-identical to the hand-written one).
3. T1 primitives: exp, then division, then maps.
4. T7 first box (logits off the board).
5. T5, T6.
6. T2's ReLU learner, then T7's learner, T8, T9.
