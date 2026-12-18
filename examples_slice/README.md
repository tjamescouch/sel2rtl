# The slice examples

Every build in this folder is a `.sel` program plus a JSON sidecar and
nothing else -- `slice.py` reads the program's own syntax tree, solves
the selection when the sidecar names one, and emits fixed-point Verilog
that is held to three referees: an exact integer reference baked into
the generated testbench, Icarus Verilog, and SEL's own float answer
(plus owaveform for the 16-bit builds, making the agreement three
simulators wide). Where a no-overflow contract can be proved, z3 proves
it by induction for every in-range stream of any length; where it
cannot, the report names the register and says why
(`src/example_formal.py` pins the exact split in CI).

Run them:

```sh
python3 sel2rtl/src/example_slice.py      # control + learning rungs
python3 sel2rtl/src/example_finance.py    # the finance rungs
python3 sel2rtl/src/example_formal.py     # the proved/refused boundary
```

## Control and learning

| build | program | mode | the claim its checks pin |
|---|---|---|---|
| `pll_loop` | [`pll.sel`](pll.sel) | constants | a phase-locked loop with sine LUT; 401 steps bit-exact against the integer reference in Icarus (24-bit: owaveform joins at 16) |
| `fir8` | [`fir.sel`](fir.sel) | post-training | 8 solved taps recovered to 3.9e-9, delay line from `x[t-1-i]`, loud-tail streams refused; no-overflow **proved** (4 bits headroom) |
| `gd_learner` / `gd_learner16` | [`learn.sel`](learn.sel) | pre-training | the gradient step is a recurrence, so the weights are registers: the chip learns on-stream, 601 steps bit-exact |
| `lms4` / `lms416` | [`learnvec.sel`](learnvec.sel) | pre-training | the vector LMS: `w[t-1]` carries a `[4]` whole, dot product and broadcast lower to per-element registers; re-learns a mid-stream target flip |
| `ss2` | [`ss.sel`](ss.sel) | post-training | an identified state-space plant: `Am x[t-1] + Bm u[t-1]` with the solved matrices baked in, A recovered to 1.7e-10 |

## Finance: the arithmetic of a trading decision, at one tick per clock

These compile sel's stochastic-finance idiom (see sel's
`examples/files/wiener/`) into datapaths. The framing is honest: a
bet-sizer, a signal filter and an adaptive hedge ratio -- no market
interface, no venue, no latency claim.

| build | program | mode | the claim its checks pin |
|---|---|---|---|
| `kelly` | [`kelly.sel`](kelly.sel) | post-training | the selection maximises E log wealth over sampled GBM paths and lands on Merton's closed form f* = (mu-rf)/sig^2 (gap 0.010); the chip compounds the book with the solved fraction, 65 ticks bit-exact; `sqrt(dt)` folds at compile time |
| `ewma` / `ewma16` | [`ewma.sel`](ewma.sel) | post-training | the smoothing constant is solved, beats every grid neighbour, and sits by the steady-state Kalman gain (0.165 vs 0.181); the contraction is why its no-overflow contract **proves** where the learners' cannot |
| `bhedge` | [`bhedge.sel`](bhedge.sel) | pre-training | the hedge ratio is a register: it re-tracks a mid-stream correlation flip (+0.70 -> -0.38 against a true -0.4) and cuts the hedged book's variance 4.5x against the first regime's static OLS beta |

## The proved/refused boundary

`fir8` and `ewma` carry machine-checked no-overflow certificates --
for every in-range stream, forever, by z3 induction (interval
propagation guesses the invariant; when intervals lose dependencies,
exact z3 checks candidate boxes). The learners' weights, the PLL's
integrator and the kelly wealth product can truly drift under an
adversarial in-range stream, and the state-space plant is stable only
through correlations a box cannot carry -- those builds refuse by
named register and keep the per-build float-shadow check as their
guarantee. Separately, the emitter itself is proved on every sin-free
build: yosys reads the emitted Verilog and z3 shows next-state
equality with the op graph for ALL register states and input values
(`src/example_equiv.py`). Both sides of every boundary are asserted
in CI.
