# The slice examples

Every build in this folder is a `.sel` program plus a JSON sidecar and
nothing else -- `slice.py` reads the program's own syntax tree, solves
the selection when the sidecar names one, and emits fixed-point Verilog
that is held to three referees: an exact integer reference baked into
the generated testbench, two simulators (Icarus Verilog and owaveform),
and SEL's own float answer. Where a no-overflow contract can be proved, z3 proves
it by induction for every in-range stream of any length; where it
cannot, the report names the register and says why
(`src/example_formal.py` pins the exact split in CI).

Run them:

```sh
python3 src/example_slice.py      # control + learning rungs
python3 src/example_finance.py    # the finance rungs
python3 src/example_formal.py     # the proved/refused boundary
```

`src/verify_slice.mjs` then runs every build through both simulators, after
all the drivers CI lists have written theirs:

```sh
../owaveform/tools/bench/node_modules/.bin/tsx src/verify_slice.mjs
```

## Control and learning

| build | program | mode | the claim its checks pin |
|---|---|---|---|
| `pll_loop` | [`pll.sel`](pll.sel) | constants | a phase-locked loop with sine LUT; 401 steps bit-exact against the integer reference in both simulators |
| `fir8` | [`fir.sel`](fir.sel) | post-training | 8 solved taps recovered to 3.9e-9, delay line from `x[t-1-i]`, loud-tail streams refused; no-overflow **proved** (4 bits headroom) |
| `gd_learner` | [`learn.sel`](learn.sel) | pre-training | the gradient step is a recurrence, so the weights are registers: the chip learns on-stream, 601 steps bit-exact |
| `lms4` | [`learnvec.sel`](learnvec.sel) | pre-training | the vector LMS: `w[t-1]` carries a `[4]` whole, dot product and broadcast lower to per-element registers; re-learns a mid-stream target flip |
| `ss2` | [`ss.sel`](ss.sel) | post-training | an identified state-space plant: `Am x[t-1] + Bm u[t-1]` with the solved matrices baked in, A recovered to 1.7e-10 |
| `pend` | [`pend.sel`](pend.sel) | post-training | an inverted pendulum, controller and nonlinear plant both on the chip; the gain comes from a Riccati selection (P to 1e-9 of scipy); shoved until the actuator pins, it recovers; 385 steps bit-exact in both simulators; a 16-bit word cannot hold the shove, and that build is refused (`src/example_pendulum.py`) |

## Finance: the arithmetic of a trading decision, at one tick per clock

These compile sel's stochastic-finance idiom (see sel's
`examples/files/wiener/`) into datapaths. The framing is honest: a
bet-sizer, a signal filter and an adaptive hedge ratio -- no market
interface, no venue, no latency claim.

| build | program | mode | the claim its checks pin |
|---|---|---|---|
| `kelly` | [`kelly.sel`](kelly.sel) | post-training | the selection maximises E log wealth over sampled GBM paths and lands on Merton's closed form f* = (mu-rf)/sig^2 (gap 0.010); the chip compounds the book with the solved fraction, 65 ticks bit-exact; `sqrt(dt)` folds at compile time |
| `ewma` | [`ewma.sel`](ewma.sel) | post-training | the smoothing constant is solved, beats every grid neighbour, and sits by the steady-state Kalman gain (0.165 vs 0.181); the contraction is why its no-overflow contract **proves** where the learners' cannot |
| `bhedge` | [`bhedge.sel`](bhedge.sel) | pre-training | the hedge ratio is a register: it re-tracks a mid-stream correlation flip (+0.70 -> -0.38 against a true -0.4) and cuts the hedged book's variance 4.5x against the first regime's static OLS beta |

## Attention's inner arithmetic: exp and division by a signal

`softmax.sel` is a two-way softmax gate, `exp(a)/(exp(a)+exp(b))` in
one clock; `ratio.sel` is division alone, `x/y`. exp lowers to a
4097-entry table over [-16, 0] (nearest entry, clamped -- a score
below -16 saturates at exp(-16) ~ 1.1e-7, one above 0 at 1.0, and a
test stream that truly leaves the domain drifts past the sidecar
bound and refuses the build). Division is `(x << F) / y` truncated
toward zero exactly as Verilog's signed `/`, 0 on a zero divisor;
the yosys/z3 next-state proof covers it (bvsdiv truncates the same
way), and the exp table: each of its entries, and the index it is read at.
`example_softmax.py` carries the battery: Icarus bit-exact on both,
planted one-LSB bugs in each primitive caught, out-of-domain data
refused. No overflow is proved for `ratio`, whose sidecar keeps the
divisor in [0.5, 2]; for `softmax2` it is not, by name, because the sum
of two table values reaches zero in Q6.10. The one-clock
divider is slow and the number is published, not hidden: ratio 8.2
MHz, softmax2 17.2 MHz on the 25F, both floored in CI.

## The square root of a signal, and unit RMS

`root.sel` is `sqrt(x)`; `rms4.sel` is `x / sqrt(mean(x^2) + 1e-6)`, the
router's normalizer. The root is the restoring digit recurrence on
`x << F`, rounded to nearest: no table, exact to the last bit.
`example_sqrt.py` streams every non-negative Q6.10 word through Icarus
against `math.isqrt`, and both builds are proved by yosys/z3.

`1e-6` rounds to zero in Q6.10, and the build report lists it under
`constants_below_lsb`. An all-zero input still gives exactly 0, as in
SEL. Inputs of a few LSBs lose their energy to rounding, so a stream that
has them drifts past the bound and is refused; so is a negative argument.

## A register that stops short

A fixed-point learner stops when its update falls below one LSB, and the
float run of the same graph does not. With a loose `max_error` the build
passes and the hardware sits short of the answer. The build now says so: a
register that stopped changing while the float run went on to travel two
LSBs or more is listed in the report under `stalled`, with the clock of its
last change, and a `note:` line names it. Rosenbrock by gradient descent at
step 0.008 freezes at clock 1786 of 4000 in Q8.16 and at 3545 in Q8.24
(`check_compiler.py`, `stalls`). It is a note, not a refusal: the bound is
still what decides the build.

## An error that is still growing

`max_error_vs_float` is one number for the whole run, and a gap that widens
with every clock looks the same in it as one that is bounded. The report
also carries `error_trend`: the largest gap between each register and the
float run of the same graph in each quarter of the run, and under `growing`
the registers whose gap never shrinks from one quarter to the next and ends
more than twice where it began and more than four LSBs. Those get a `note:`
line: the error reported holds for a run of that length. The shipped
learners `lms4` and `kelly` are named, at 5 and 28 LSBs. An integrator of a constant that
is not a fixed-point number is the plain case (`check_compiler.py`,
`trends`): its four numbers are in the ratio 1 : 2 : 3 : 4.

## Attention compiles from source: a map over positions

`attn4.sel` is causal attention -- `y[i] = xs[i] + E[j ~ %[j; sqrt(dk)]
(M[i,j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])` -- spelled exactly as
`transformer.sel`'s attn and `router.sel`'s dense spell it, and the
real transformer attn is asserted to lower too (the survey row
"compiles (map)" is a test in `example_map.py`). The sidecar's `"map"`
key unrolls positions at compile time: the whole sequence (4 positions
x 4 dims) arrives each clock as 16 parallel words and the 16 outputs
land one clock later. `E[j ~ %[j; tau] score] value` lowers to the exp
table, one divider per output element and a relu min-tree (min(a,b) =
a - relu(a-b)): the weights are softmax(-(score-min)/tau), exactly
SEL's softmin draw. The referee is SEL itself per clock -- the same
source, weights and mask as data, every output register compared --
plus Icarus bit for bit. Shared subgraphs are one wire each (a value
read by all positions is computed once). What it costs is also a
number: at 16 bits the one-clock datapath wants 316 MULT18X18D
blocks, measured through yosys/nextpnr -- past the 25F's 28 and the
85F's 156 -- so `attn4` is not in `example_fmax.py`'s table; it is a
correctness artifact. `attn4_s` is the same program on a schedule
(docs/schedules.md), and fits the 25F with 2 multiplier blocks.

`block4.sel` is a whole transformer block: attention, residual, layer
norm, relu MLP, residual, readout. Its weights are not in `block4.json`:
`example_block_sel.py` passes the ones `example_block.py` trained, so the
build can be held to the hand-written `block4`.

`head.sel` (one query), `pairs.sel` (self-attention with a readout) and
`xor.sel` (a small ReLU network) work the same way: `example_attention.py`,
`example_pairs.py` and `example_xor.py` train them and pass the weights.

## The router: helpers, a second index set, and real masks

`pool8.sel` and `route8.sel` are `router.sel`'s pool and route on 8
positions, masks, `rms` and where-blocks word for word; `example_router.py` asserts that,
and asserts that the real functions lower. A helper of one expression is
inlined with lexical scope. The length of a bare index comes from the
arrays it reads, as in SEL, so blocks `b` and positions `i` mix freely.
A shifted read narrows it by SEL's rule: `K[i+3]` on twelve knots lets `i`
run to 9, so `K[i]` and `K[i+3]` may stand beside a nine-long `a[i]`. A read
at `i-1` would start the range at 1, which slice does not build; it is
refused by name (`check_compiler.py`, `shifted_indices`).

The masks are `1e9`, which no word here holds, and they are compiled
exactly. A softmin does not change when every score shifts together, so
the smallest mask constant cancels. An index left more than
`2*lim + 32*tau` above it weighs under `exp(-32)` for any scores that fit
the word, and is dropped. This also halves the transformer's attention
(8400 sites to 4572).

`linspace` is folded with sel's own function because its rounding
matters: `linspace(1, 7, 4)[2]` is 4.999999999999999, which flips a mask
at the boundary.

## Retimed for clock rate: one multiply per register

slice emits one combinational step per clock, so a learner that
predicts, forms its gradient and scales by the step size in one
update pays for three multiplies in series every clock (~27-35 MHz at
24 bits on an ECP5). The retimed forms split the update into three
registers with ONE multiply each -- no compiler change, plain `.sel`
-- so the weights step on a gradient two ticks old: the delayed-LMS
algorithm, same fixed point. `src/example_retimed.py` holds the
quality side, `src/example_fmax.py` the clock side.

| build | program | the claim its checks pin |
|---|---|---|
| `bhedge_p` | [`bhedge_p.sel`](bhedge_p.sel) | the retimed hedge: same sidecar bound (7.7e-5 vs SEL), re-tracks the flip, hedged-book variance within 10% of `bhedge`'s on the same stream (+2% measured); 92 vs 35 MHz on the 85F speed 8 (>= 2x asserted); a step size that makes the delayed loop diverge (lr=20) is refused by the float check |
| `lms4_p` | [`learnvec_p.sel`](learnvec_p.sel) | the retimed vector LMS: 9 registers, re-learns the mid-stream target flip to the same tolerances; 69 vs 27 MHz on the 85F speed 8 (>= 2x asserted) |
| `bhedge_i2` / `bhedge_i4` | [`bhedge.sel`](bhedge.sel) + [`bhedge_i2.json`](bhedge_i2.json) | `"interleave": C` C-slows the recurrence: C registers in series at the multiply boundaries, C INDEPENDENT books round-robin on one datapath -- EXACT, not an algorithm change: de-interleaved, each phase is bit-for-bit the original recurrence on its own stream, asserted in integers; SEL referees each phase; measured 28 -> 41 -> 70 MHz on the 25F-6 as C cuts deeper (C=2 leaves 2 of the loop's 3 multiplies in series, reported with the loop named; C=4 cuts all three) |
| `fir8_p` | [`fir.sel`](fir.sel) + [`fir_p.json`](fir_p.json) | the same cut done FOR you on feed-forward logic: `"pipeline": {"stages": 2}` in the sidecar registers every feed-forward multiply as a rewrite of the recurrence -- slice renders the retimed program back to SEL (`out/fir8_p_retimed.sel`) and SEL referees THAT program; latency x->y stated as 2 clocks in the report; 105 vs 62 MHz on the 25F speed 6; a cut inside a feedback loop is refused naming the register that closes it |

The idiom, for writing your own:

  - **one multiply per register**: each `where` line holding a
    multiply gets its own `name[t: 0..N] = ...` with a base case, so
    the critical path between registers holds a single multiply;
  - **streams read through matching lags**: a value formed at `t-1`
    from `x[t-1]` must meet `x[t-2]` (not `x[t-1]`) one line later,
    so the gradient compares a prediction with the tick it predicted;
  - **the silent tail**: a stream read `k` steps back needs its last
    `k-1` samples zero -- SEL indexes streams cyclically while the
    hardware's pre-history is zeros, and slice refuses the build
    otherwise, naming the samples;
  - **the delay is an algorithm change**: delayed LMS has the same
    fixed point but a smaller stable step-size range; measure the
    learning when you pick `lr`. The float check compares the fixed-point
    run with a float run of the same loop, so it refuses one whose values
    outgrow the word or whose rounding error grows; a loop that diverges
    slowly diverges in both alike, and passes.

Two things about naming and counting, when you check a build yourself:

  - **registers of an array are flattened.** A vector `w: [4]` is `w__0`
    to `w__3`; a matrix `B: [3, 3]` is `B__0` to `B__8`, row by row, so
    `B[r][c]` is `B__{3r + c}`. `float_check.register` takes one of those
    names, and a name the build does not have is refused with the ones it
    has.
  - **a trace starts one clock in.** `reference_run` (and `float_run`)
    return, at index `t`, each register after clock `t`: that is
    `u[t+1]` of the recurrence, with `u[0]` the base case and not in the
    trace. The float check lines the two up that way.
To check a build of your own the way the shipped ones are checked, hand
its folder and name to the same script: `node src/verify_slice.mjs build
DIR NAME` runs `DIR/NAME.v` with `DIR/NAME_tb.v` in owaveform and in
Icarus and holds both to the integer reference baked into the testbench
(`npm install` first, or run it with the tsx of an owaveform checkout
beside this one).

For purely feed-forward logic (a filter's taps, a plant's input
matrix) the sidecar does the cut mechanically: `"pipeline":
{"stages": 2}` registers each feed-forward multiply. It takes scalar
streams only, and every register must come out as the original one clock
later: a constant added outside a multiply would arrive a clock early, so
it is refused. A feedback
loop cannot be pipelined this way -- the update needs its own result
one tick later -- so a cut that falls inside one is refused naming
the register that closes it, and there are two honest answers:

  - **retime the recurrence** (above): the update steps on an older
    gradient -- a different algorithm with the same fixed point,
    whose cost the driver measures;
  - **interleave streams** (`"interleave": C` in the sidecar): C
    registers in series at the multiply boundaries, C independent
    streams round-robin. Exact, with the trade stated plainly: each
    stream updates at clock/C, so interleaving buys TOTAL throughput
    (C books at once, at a higher clock) and never lowers one
    stream's latency. Stream j rides clocks `t = j mod C`; its
    outputs land on `t = j-1 mod C`. A loop holding more multiplies
    in series than C-1 keeps the excess on the critical path --
    allowed, but reported with the loop named. Cut registers reset
    to the value their expression holds through the zero
    pre-history, so startup composes exactly.

## The proved/refused boundary

Five builds in this folder — `fir8`, `ewma`, `root`, `ss2`, and
`boxqp4` (alongside the four grid builds in `examples/grid/`) — carry
machine-checked no-overflow certificates for every in-range stream,
forever, by 1- and 2-tick z3 induction (interval propagation guesses
the invariant; when intervals or a single tick lose contraction,
2-tick exact z3 certifies the coupled state-space and projected-QP
boxes). Unconstrained learners (`gd_learner`, `lms4`, `bhedge`), the
PLL's integrator (`pll_loop`), and the `kelly` wealth product can
truly drift under an adversarial in-range stream, and `softmax2` /
`rms4` hit division or LUT bounds — those builds refuse by named
register or primitive and keep the per-build float-shadow check as
their guarantee. Separately, the emitter itself is proved on every
LUT-free build: yosys reads the emitted Verilog and z3 shows
next-state equality with the op graph for ALL register states and
input values (`src/example_equiv.py`). Both sides of every boundary
are asserted in CI.
