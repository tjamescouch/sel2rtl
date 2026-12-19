# sel2rtl notes: the example ladder, in depth

The README carries the claims; this file carries the stories -- how each
pipeline earned its row, the design decisions, and the training lessons
written down where they were learned. Every number here is asserted by
the example that states it, re-proven by CI on every push.

## Controller demo: the Riccati equation is a selection

![Phase portrait of the fixed-point closed loop beside the simulated RTL traces](docs/pendulum.png)

`example_pendulum.py` solves the continuous-time LQR Riccati equation **in SEL** — the residual is a selection objective, `P = LL^T` makes positive-definiteness structural (the stabilizing solution is the unique PSD root), and starting large exploits the classical fact that the stabilizing solution is the maximal one. The solved P matches `scipy.linalg.solve_continuous_are` to 1e-9. `slice` folds the gain into [`pend.sel`](examples/slice/pend.sel), which holds the controller **and the nonlinear plant** (sine table, Euler step) as registers, so the whole closed loop is hardware. Released at 0.6 rad it stays within 0.02 rad of the unquantized ODE and settles upright. Then it is shoved until the actuator pins at its limit, and recovers. Every step of (theta, omega, u) is bit-exact in Icarus at 24 bits, and at 16 bits in owaveform too; the 16-bit word cannot hold the hard shove, and the build is refused. This was a hand-written emitter until 2026-12-19.

```sh
python3 sel2rtl/src/example_pendulum.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/src/verify_pendulum.mjs
python3 sel2rtl/src/render_pendulum.py      # optional: regenerate docs/pendulum.png
```

The sine LUT exercises signed memories, which owaveform mis-handled until this bridge caught it (element reads dropped signedness in all three evaluators; fixed upstream Icarus-matched, with a differential test).

## Attention head: softmax and division in the datapath

`example_attention.py` trains a single-query attention head **in SEL** on a retrieval task (predict the value of the token with the largest key). SEL trains the weights; the datapath below is written by hand -- slice compiles recurrences (scalar and, since stage 2, value-level vectors and matrices) but still refuses `exp`, division by a signal and indexed families, so the hand-written emitters stand until it reaches the transformer stage. It compiles to Q5.11 Verilog with the two primitives a transformer datapath needs beyond MACs: an exp-LUT softmax (max-subtract, 1024-entry table over [-16, 0)) and a 32-cycle restoring divider (truncating, sign-split, mirrored exactly by the Python reference). Fixed point tracks float to 1.7e-3; 8 retrievals verify bit-for-bit in owaveform.

The deep bit is **hardware-aware training in one line**: the score hinge in the SEL objective *is* the fixed-point budget. Unconstrained, the head drifts to |score| ~ 9000, which no 32-bit Q-format carries; with `relu(score - cap)^2` at `cap = 12`, training lands at |score| <= 13.4 inside Q5.11's +/-16, and quantization costs almost nothing. Two training lessons are documented in the source: explicit selection unknowns start at zero, and `(q, Wk) = 0` pins a product saddle (supply random starts); and a plain quadratic score penalty finds the uniform-attention trap, while the hinge leaves useful scores free.

```sh
python3 sel2rtl/src/example_attention.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/src/verify_attention.mjs
```

## Self-attention: runtime QK^T

`example_pairs.py` is the step the single-query head deferred: a full S x S attention head whose score matrix is sixteen **runtime-by-runtime** dot products -- no weight folding possible. SEL trains it on a pairing task chosen because dot-product attention solves it *exactly*: tokens come in +/-p pairs, and with features (p, p^2, 1) the score can realize -(p_i + p_j)^2, maximal precisely at the partner. Training starts at that algebraic solution and polishes under two selection-expressed budgets (the Q5.11 score hinge and an anchor to the known structure). On holdout: 86.5% partner identification, mean attention weight 0.69 on the true partner, and **every miss is a near-tie** (winner-vs-runner-up score gap below 0.6 -- the head is never confidently wrong; misses live at the task's decision boundary). In the RTL, four row softmaxes share one exp LUT and a single time-multiplexed restoring divider; 24 outputs verify bit-for-bit.

```sh
python3 sel2rtl/src/example_pairs.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/src/verify_pairs.mjs
```

## Layernorm: the rsqrt primitive

`primitives_layernorm.py` is the one file with no SEL training in it -- layernorm alone has nothing to learn; it is the last datapath primitive the coming transformer block needs, held to the trained examples' standard: exact integer mirror, bit-for-bit RTL verification (including the zero-spread epsilon path), and a *measured* accuracy envelope. The design earned its shape empirically: integer-mean centering biases near-constant vectors (fixed by exact `4x - sum` centering, no division), and Q22 variance truncates small spreads into garbage (fixed by exact Q26 variance), leaving max error 1.4e-3 over 2500 vectors spanning scales 0.005..0.8. The rsqrt is a base-4 range reduction (`var = m * 4^k`, m in [1,4)) feeding a 1024-entry LUT plus one fixed-point Newton step.

```sh
python3 sel2rtl/src/primitives_layernorm.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/src/verify_layernorm.mjs
```

## A transformer block, end to end

![One transformer block in Q5.11 RTL: the measured error budget, the attention matrix with partners boxed, and 24 bit-exact outputs against the task](docs/block.png)

`example_block.py` assembles every primitive this repo built into one Q5.11 module: attention (runtime QK^T, 4-channel values, all 16 divisions through one shared divider) -> residual -> layernorm (on `z >> 2`; layernorm is scale-invariant, and the pre-shift is what makes the variance accumulation provably fit 32 bits) -> relu MLP -> residual -> readout. The task composes retrieval with computation -- each token outputs (partner value)^2 - 1/2 -- and training is staged: the attention head first (anchored to the exact algebraic solution, hinge-capped to Q5.11), then the value path, MLP and readout through layernorm and both residuals, every weight hinge-capped.

The README's favorite table, every row asserted in the example:

| predictor | holdout rmse |
|---|---|
| predict the mean | 0.298 |
| soft-retrieve the value, then square it | 0.218 |
| **the trained block** | **0.191** |
| same architecture, oracle one-hot attention | 0.009 |

The MLP is near-exact (0.014); essentially all remaining error is attention softness -- the sharpness the Q5.11 score cap bought. That is the fixed-point/accuracy trade measured end to end, not argued. The fixed-point datapath tracks the float block to 0.0063, every accumulator carries an emit-time interval proof (worst headroom 2.8x), and all 24 outputs verify bit-for-bit in owaveform.

```sh
python3 sel2rtl/src/example_block.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/src/verify_block.mjs
```

## The block on a board

[`boards/icesugar-pro/`](boards/icesugar-pro/) wraps the transformer
block behind a UART on an iCESugar-Pro (Lattice ECP5, 25 MHz): 64 bytes
in -- sixteen Q5.11 inputs, little-endian -- and 16 bytes of logits back,
with the RGB LED walking receive/compute/sent. The testbench is
generated from the solve's own artifacts (stimulus from the emitted
testbench, expected logits from the float reference), never hardcoded,
because the trained weights are not bit-identical across platforms.
`make sim` gates on Icarus and the owaveform kernel printing the same
logits as the reference, and CI re-runs the whole chain -- solve,
emit, both simulators -- on every push. `make bit` runs yosys,
nextpnr-ecp5 and ecppack and completes: the unrolled block4 could
never be placed (256 hardware multipliers against the LFE5U-25F's 28),
so the build targets the sequential micro-op engine (`block_seq.py`),
which runs the same computation through one shared multiplier -- 3
MULT18X18D, 14% logic -- and closed timing at 47 MHz on the first real
attempt. The numbers and the engine's story live in the
[board README](boards/icesugar-pro/README.md). No logits have come off
a physical board yet; until they do, two agreeing simulators plus a
placed-and-routed bitstream is the honest ceiling.

## The hand-written emitters, one by one

THESIS.md T3 wants one compiler. Seven files wrote their own Verilog;
`src/check_closed.py` lets that list only shrink. What each would take, from
feeding its arithmetic to slice (2026-12-19), easiest first:

| file | lines | slice today | what is missing |
|---|---|---|---|
| `example_pendulum.py` | 192 | **done** | now `pend.sel`; two of its checks became stricter and none was dropped |
| `primitives_layernorm.py` | 195 | compiles, centering and root together | a wide word. The hand unit renormalizes, so it holds 2e-3 down to a spread of 0.005; slice needs about 40 bits there (4.5e-6), and 32 bits give 9.8e-3. `example_block.py` and `example_sqrt.py` import its integer model, which can stay as a cross-check |
| `sel2rtl/mlp.py` | 402 | `W2 relu(W1 x + b1) + b2` compiles | a decision: it is the published package API and the README's first example. Its sequential form, one multiplier shared by all weights, has no slice equivalent |
| `example_pairs.py` | 312 | the attention core compiles (`attn4`) | a readout after the map, and scores to -16 where slice's exp table stops at -8 |
| `example_attention.py` | 248 | the same core | one query over many positions: a map whose answer is a single row; the same exp range |
| `example_block.py` | 547 | its parts, separately | composing attention, layernorm and MLP in one map; it also inherits the two rows above |
| `sel2rtl/block_seq.py` | 531 | no | a schedule. One multiplier run by a micro-program is THESIS.md T6, not a datapath slice can describe. The board build depends on it |

The middle rows are read off the code and slice's own refusals; only the first
three were built or lowered here. Line counts are from before the change.

## Notes

- **Overflow is proven away, not spot-checked**: `prove_no_overflow` runs interval arithmetic over the quantized weights and shows no input in the declared range can overflow the 32-bit datapath, for any ordering of the combinational sum (current net: 780x headroom). `q_ref_forward` additionally raises `OverflowError` at runtime rather than matching values the RTL would wrap — the belt under the proof's suspenders. Widen the datapath or shrink `frac` if either fires.
- **owaveform `$display` signedness**: older owaveform kernels printed signed operands as their unsigned bit pattern (`4294943139` where Icarus prints `-24157`); this repo's bridge caught that, and it is now fixed in owaveform (`%0d` of a signed operand prints signed, Icarus-matched, with a differential test). `verify.mjs` keeps a `| 0` reinterpretation so it verifies correctly against both old and fixed kernels.
- **The fit carries a logit penalty** (`lam * mean((net x)^2)`): separable-data cross-entropy has no finite minimum (scaling logits up always lowers the loss), and the penalty both removes that plateau and bounds the logit dynamic range — shrinking the worst-case logit 18.5x, which is precisely what Q8.8 wants. The witness may still note a saddle: the ReLU rescaling symmetry (`relu(a z) / a` is invariant) leaves flat directions that only weight decay on the module params could break, and module params aren't addressable in a SEL objective today. Accuracy is exact and the quantized network is what ships.
