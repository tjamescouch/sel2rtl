# sel2rtl notes: compiler internals and the example ladder

The README carries the overview; this file carries the technical depth —
how `slice`, `derive`, and the `z3`/`yosys` provers draw their boundaries,
how each pipeline earned its row, and the training and fixed-point lessons
written down where they were learned. Every number here is asserted in CI.

## Compiler internals: slice, derive, and the formal boundary

- **Combinational vs. sequential engines**: `emit_verilog` unrolls a net or recurrence into combinational datapaths (one clock per step; fastest to simulate and lowest latency), whereas a `schedule` in the sidecar runs the same graph on a few shared units over many clocks ([docs/schedules.md](docs/schedules.md)). The board's transformer block is built that way. Both share exact rounding and shift semantics.
- **Lowering recurrences and maps in `slice.py`**:
  - A SEL recurrence `ph[t] = ph[t-1] + ...` lowers directly to registers (`ph[t-1]`) and combinational logic between clock edges.
  - Value-level vectors (`w[t-1]` as `[4]`) and whole-matrix state (`W1[t-1]`) flatten to per-element registers at compile time; 1D/2D/3D constant weight tensors (`constv`, `constm`, `const3`), dot products, broadcasts, balanced `+[i: lo..hi]` adder trees, `relu`, `(u > 0)` step gates, `clip`/`min`/`max`/`abs` (via exact `relu` algebra), `sqrt` (restoring bit-exact rounded-to-nearest), signal division `(a << F) / b` (0-guarded), `mean`, `norm` (LayerNorm), `sin` (1024-entry LUT), and `exp` (4097-entry LUT over `[-16, 0]`) lower through one shared op graph.
  - **Tables**: a constant table applied to `onehot(c, k)` lowers to one table read (`rom`), not `k` multiplies; `onehot` truncates its index toward zero, and an index off the table reads zero. A table with more entries than the word's index reaches is refused. `top(v)` lowers to a compare-and-select chain; under a schedule it runs on a pick unit. State that is a table, updated one column at a time through `onehot`, can be kept in a memory (`"tables": [name]` in the schedule) and is otherwise one register per entry ([docs/tables.md](docs/tables.md)).
  - **A map's answer** is one of its per-position definitions (`y[i] = ...`, every position built), or an expression that reads some of them (`y = Wo ln(o[L-1])`), in which case only what that expression reads is built.
  - **A map inside a recurrence**: a helper with per-position definitions (`h[i] = ...`), called from a recurrence, is lowered as a map over the vector it is handed, so `E[j ~ %[j; tau] ...]` is allowed there. That is how a window of letters slides: `tok[t] = top(talk(win[t-1]) + g[t-1])`.
  - **Deep stream lags vs. deep state lags**: stream history `x[t-1-k]` compiles to delay-line registers initialized to zero. Because SEL indexes streams cyclically while hardware starts from zero pre-history, deep-lag builds require the final `max_lag` stream samples to be silent so SEL and RTL agree on *every* step rather than carving out a warmup window. Deep *state* lags (`a[t-2]`) are refused with the exact workaround named (`p[t] = a[t-1]`): SEL's extra base cases `a[1]..a[k-1]` are arbitrary inputs rather than recurrence outputs, so no stepping RTL could match arbitrary multi-step base cases on every clock.
  - **Retiming and C-slow interleaving**: `pipeline_rewrite` (`stages: 2`) registers feed-forward multiplies outside feedback loops and renders the retimed `.sel` program back to SEL so the float referee checks the retimed machine itself. `interleave_rewrite(d, C)` inserts `C - 1` registers along feedback loops so one datapath carries `C` independent streams round-robin, bit-identical per phase to `C` separate runs (`check_compiler.py` fuzzes 300 random programs each).
- **Symbolic derivation (`sel2rtl.derive`)**:
  - Reads `@[...] E (...)` selections on SEL's own AST in reverse mode: chain rule through `relu` becomes the comparator gate `(u > 0)`, matrix unknowns differentiate to outer products `reshape(g, n, 1) * reshape(x, 1, m)`, symmetric quadratic forms `u . (P u)` verify $P = P^\top$ against the sidecar constants before emitting $P u$, and numeric factors (`2 * 0.025 = 0.05`, `0.5 * 2 = 1`) fold into the step size in exact binary.
  - Cross-entropy over a matrix unknown, `xent(B x, y)`, differentiates to `softmax(B x) - onehot(y, k)`; a label that depends on an unknown is refused. `name via exact` emits the closed form in place of a gradient step. It has one today: a table read by `onehot` under cross-entropy, whose argmin is `log` of the transition counts, so the chip keeps the counts. Anything else is refused by name.
  - The derived function returns its first unknown, or with `output=(name, expression)` a number worked out each step from the state of the step before, such as `top(B onehot(c, 65))`. Under `exact` that is the one output accepted, because the counts equal `log B` only up to a constant per column.
  - Under `via pgd(step)`, closed box constraints `st u >= lo, u <= hi` lower to `clip(..., lo, hi)` / `relu(...)` projections and verify initial iterates start inside the box; empty boxes, coupled inequalities, asymmetric Hessians, powers above 2, and self-products refuse by name.
- **Formal no-overflow (`formal.py`) and emitter equivalence (`equiv.py`)**:
  - `formal.py` propagates integer intervals (falling back to candidate `z3` boxes when interval arithmetic loses variable correlations) and proves inductively in 64-bit `z3` bitvectors that *every* intermediate wire and next-state register stays inside the `Q`-format word for all infinite-length streams in `formal.bounds`. Feed-forward filters (`fir8`), contractions (`ewma`), bounded roots (`root`), and box-projected controllers (`boxqp4` — where `hi - relu(hi - (lo + relu(x - lo)))` references `x` once so interval bounds close in two steps) prove universally. Unconstrained learners (`lms4`, `gd_learner`), integrators (`pll_loop`), and signal dividers refuse honestly by named register and rely on the per-register float-shadow check (`F60`). Ill-posed contracts (bounds, constants, or base cases outside the word, or reversed empty ranges) refuse outright (`F106`, `F116`).
  - `equiv.py` runs `yosys` (`read_verilog` $\to$ `write_smt2`) and proves in `z3` that the synthesized transition relation matches the op graph bit-for-bit across *all* register states and input words (wrapping identically, plus `rst = 1` base-value checks and `posedge clk` text verification), falsified in CI by three planted bugs (1-LSB constant, 1-LSB reset, and `negedge clk`).
- **Corpus survey (`docs/slice_survey.md`)**: 7 of 20 top-level recurrence/map functions in `sel/examples/files` build as written (`transformer.sel | attn`, `stories.sel | attn`, `modern.sel | modern`, `rosetta.sel | head`, and `router.sel`'s `route`, `pool`, `dense`). The corpus check, `src/check_sel_examples.py`, is a different count: 96 files, one build each: 11 compile a definition from the file, 64 a streamed expression written in the checker, and 21 an expression with no input. Most remaining corpus recurrences sit inline inside `@[...]` selection binders (`lqr`, `kelly`, `turing`) or scalar RL loss helpers rather than standalone top-level stepping functions.

## Controller demo: the Riccati equation is a selection

![Phase portrait of the fixed-point closed loop beside the simulated RTL traces](docs/pendulum.png)

`example_pendulum.py` solves the continuous-time LQR Riccati equation **in SEL** — the residual is a selection objective, `P = LL^T` makes positive-definiteness structural (the stabilizing solution is the unique PSD root), and starting large exploits the classical fact that the stabilizing solution is the maximal one. The solved P matches `scipy.linalg.solve_continuous_are` to 1e-9. `slice` folds the gain into [`pend.sel`](examples/slice/pend.sel), which holds the controller **and the nonlinear plant** (sine table, Euler step) as registers, so the whole closed loop is hardware. Released at 0.6 rad it stays within 0.02 rad of the unquantized ODE and settles upright. Then it is shoved until the actuator pins at its limit, and recovers. Every step of (theta, omega, u) is bit-exact at 24 bits in Icarus and in owaveform; a 16-bit word cannot hold the hard shove, and that build is refused. This was a hand-written emitter until 2026-12-19.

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

![One transformer block compiled to RTL: the measured error budget, the attention matrix with partners boxed, and 24 bit-exact outputs against the task](docs/block.png)

`example_block.py` trains the block in SEL, and `example_block_sel.py` compiles it from `examples/slice/block4.sel`: attention -> residual -> layernorm -> relu MLP -> residual -> readout, in Q7.13. The task composes retrieval with computation -- each token outputs (partner value)^2 - 1/2 -- and training is staged: the attention head first (anchored to the exact algebraic solution, hinge-capped to Q5.11), then the value path, MLP and readout through layernorm and both residuals, every weight hinge-capped.

The README's favorite table, every row asserted in the example:

| predictor | holdout rmse |
|---|---|
| predict the mean | 0.298 |
| soft-retrieve the value, then square it | 0.218 |
| **the trained block** | **0.191** |
| same architecture, oracle one-hot attention | 0.009 |

The MLP is near-exact (0.014); essentially all remaining error is attention softness -- the sharpness the score cap bought. That is the fixed-point/accuracy trade measured end to end, not argued. The compiled block stays within 0.001 of SEL on 206 sequences and within 0.0071 of `int_block`, an integer model written by hand that shares no code with slice. The build is proved equal to its op graph, the exp table's contents included. What is not proved is that nothing overflows: the prover refuses a division by a signal, and `example_block_sel.py` prints that refusal. (`int_block`'s own sums are proved to fit in 32 bits.)

```sh
python3 sel2rtl/src/example_block.py
python3 sel2rtl/src/example_block_sel.py
```

## The block on a board

[`boards/icesugar-pro/`](boards/icesugar-pro/) wraps the transformer
block behind a UART on an iCESugar-Pro (Lattice ECP5, 25 MHz): 64 bytes
in -- sixteen Q7.13 inputs, little-endian -- and 16 bytes of logits back,
with the RGB LED walking receive/compute/sent. The testbench is
generated from the solve's own artifacts (stimulus and expected logits
from `out/block4_s_ref.json`, the integer reference), never hardcoded,
because the trained weights are not bit-identical across platforms.
`make sim` gates on Icarus and the owaveform kernel printing the same
logits as the reference, and CI re-runs the whole chain -- solve,
emit, both simulators -- on every push. `make bit` runs yosys,
nextpnr-ecp5 and ecppack: `block4.sel` on a schedule of two multipliers
and two dividers takes 6 MULT18X18D and 7% of the logic, and closes at
56 MHz. CI builds that bitstream too, from the Verilog the simulators
ran. The numbers live in the
[board README](boards/icesugar-pro/README.md). No logits have come off
a physical board yet; until they do, two agreeing simulators plus a
placed-and-routed bitstream is the honest ceiling.

## The hand-written emitters, one by one

THESIS.md T3 wants one compiler. Seven files wrote their own Verilog. Since
2026-12-20 none does, and `src/check_closed.py` fails on a new one. What became
of each:

| file | lines | status | what replaced it |
|---|---|---|---|
| `example_pendulum.py` | 192 | **done** | now `pend.sel`; two of its checks became stricter and none was dropped |
| `primitives_layernorm.py` | 195 | **done** | now `examples/slice/ln4.sel` (`norm(x[t-1])`) in Q14.26 (40-bit), max error `3.34e-4` vs SEL across 2500 vectors + 6 degenerates, 2506 steps bit-exact. `ln_int` stays as an independent cross-check for `example_sqrt.py` |
| `sel2rtl/mlp.py` | 402 | **deleted** | now `xor.sel`, at one clock an answer and, with a schedule, on one shared multiplier. The overflow proof is `formal.prove` on the build |
| `example_pairs.py` | 312 | **done** | now `pairs.sel` on one multiplier and one divider. `int_forward` stays as an independent cross-check |
| `example_attention.py` | 248 | **done** | now `head.sel` on one multiplier and one divider. `int_forward` stays as an independent cross-check |
| `example_block.py` | 547 | **done** | now `block4.sel` (`example_block_sel.py`). It still trains the weights, and `int_block` stays as an independent cross-check |
| `sel2rtl/block_seq.py` | 531 | **deleted** | now `block4.sel` on a schedule of two multipliers and two dividers, which is what the board runs |

Line counts are from before each change.

## Notes

- **Overflow is proven away, not spot-checked**: `formal.prove` shows that no value in the XOR network leaves its 18-bit word for any input in `[-1, 1]^2`, the range in `xor.json`. `example_xor.py` also asks for a 14-bit word and requires that it is not proved.
- **owaveform `$display` signedness**: older owaveform kernels printed signed operands as their unsigned bit pattern (`4294943139` where Icarus prints `-24157`); this repo's bridge caught that, and it is now fixed in owaveform (`%0d` of a signed operand prints signed, Icarus-matched, with a differential test). The scripts now compare the printed numbers as they are.
- **The fit carries a logit penalty** (`lam * mean((net x)^2)`): separable-data cross-entropy has no finite minimum (scaling logits up always lowers the loss), and the penalty both removes that plateau and bounds the logit dynamic range — shrinking the worst-case logit 18.5x, which is what fixed point wants. The witness may still note a saddle: the ReLU rescaling symmetry (`relu(a z) / a` is invariant) leaves flat directions that only weight decay on the module params could break, and module params aren't addressable in a SEL objective today. Accuracy is exact and the quantized network is what ships.
