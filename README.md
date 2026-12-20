# sel2rtl

Compile [Selection Calculus (SEL)](https://github.com/tjamescouch/sel) recurrences, constrained controllers, on-chip learners, and attention maps into Q-format fixed-point Verilog — verified bit-for-bit across Python, Icarus Verilog, [`owaveform`](https://github.com/tjamescouch/owaveform), `yosys`, and `z3`.

**[Open the shipped XOR net in your browser](https://tjamescouch.github.io/owaveform/waveform.html#src=PTAEEEFcBcHsFoDmBTAdsgTgQ2sgJqAEYCeoAzsgDYBMG0loAFAGYCWAHvvAA6yurRQARXjNYGALY5QAJWQAZAKqgAsvIAKASgBQIUADEOXXv0HNsAY2itYqLA0KtoZAFygAHNomw8kSslB2cQB9dGhGbVBQfm4YUAtKAGsAGkjo1FjBDDJoVKiYuIA3e1Y8YP489MzyVkR0AgBtAGYARhcABgBdQPbKgsEyWvrQZrauwJbK2BhqjGREGrr8EdaO7uJetOnoWfnF4dG10GJJrZm4uYXD8e45vCnzrL3iylLg7e1NAG40y-3l67dABe7WC7R+UQA7qw5v9GqtxgALUHg357QZLeFjYGgloQ0DQ2EYg4I7rI4J4tELYkA0mgEHBaj4wkBGlYo7kplUuErbH00FNZkw1lDWl88mC7ls3lHIEtMFComi9lI+WoqJ-aWA+nyylQ4U87WI3X4vTyLDETCgdpMV6odqaNzUUDwAB8oAALMlQHNKJAALwAFQwkGQaXskItZFAAAFGAAqTT8sGgf1MRjwJrUADkZDwLRtAB5ix4kwBqJiZnN5loATlroHjPXLTCzubwAFYAOwtRsTTRJ11Djz4rBkYmgck2tOMBk291tvMO0AAfmTNrci7w6tAEajsYTSYZvZnjC37g9oGLhdLoArZ+reHcADZnU32Mv71X29RqF2++wLQDqAQ7uu4o7jkMk64qmTDHiBoBbsua7wZuj47nuxDRnGibJs6p7fjWRYlu4LYZlu1DtB2AGfq2j4drWNrvkBg7DuB4aQXU0GMrBs6gs6C7oUmKH8aAaHthhlCRlhB64QyTS8eRj5NM+V4kWRW4du4b7NnedHth2z7uABLEgWxEEThKvHyQhSHCcmCniUuppgOaloYKAvaMHaQFuJebqgNQ3q+gG+j2BQ4ZSfuOFHmqilbs+tb-tet5flutbuP+TZTmRhF4EZxnZbiuWaX2nIaY+7hNFl3FNMBoEjhxllxWmcoKpF0nYYeOoUopeWJcl6l6Q+7a1tQ1FFWCFXtgVZXFcNCWXpN1AlZVTSFbV9XmU1UHGr1rUmmkLLRGQwSEMgOQpjOe3zpOurfEdBqsKd52XSeTB7b2rppjdD36rC2qvdA5R4OwvHPWdF3A72a5tvmYmITm24PR10WMLwFB4Cg8RJEm52IPwaT5MwTDZNAePzITUTU8cRZpkh+I0ycV70+hjPU7cyyFqz2bbuzUQvG82ws552aEDuURoAQVAUEQlOoET1OC2Uwvc6AyvlKg-PRCTjAa-wFMEwrNNM3Td3tSb1PM2rn3a1EnMEGrQMg+w2tS4r7uS6geDaFL3i+P42heD4fgBNAhD4n8CQpD6OTevrWtSsqMrjB+kfosn2qAYqIqYin6w7sdWp0icOf56ADtlxr2w-GkQQYKEyCCL44SKwAdNHjDR5o3pt2TjBkz3oBtwneslGUBuVFEbcfowH49+3gFz0BU-DxsjAbAvNNtycG8r+3Dvo3cQ8j+P7wwGPrwqzAOhRCjUSYdGADEvbR7BAB+0e1-kqBOKw9hyyNorN+aZwSx0EGmPE6sz78FghLHosEGaK0Aogtmisn7OjJnAr40Cr6a1gnqamH5UHtjrEyCYJCaxjXZhg0AAASPAz1uCUAtIwAARAAZXACodQ8gACi1o3AO39AAUnaAQDYojxHHBaFIvAbDvQO29BsZRQF2bELTHlMhOCUGaK3No9BzoGFMJYcQdhXCeH8M8kIu4cjaZ2JOHIhRFc7jKN6DIv6RDpyI1IdQihejHwGJprQ4xZBmGsM4dw3hAjqA2PwA49oDjZFiPkYo1xtNVGeKiBol0+i-G6J8VQrkwSjGMLCaY8xUSrFNDiXgBJSSnFpPwG4zJ6jvH6PaOQgp+iOwehoaUkxESLHRM9LU+pKSZGNJcc0jJHi2mwS0dQcC-jCl4EYv0+hZTwlmMiZYgRHYxkTMkUc5J4jnFKNmScLJuC3iwNARsuhbBf5kERPid2fsQ6ByAA)** — the emitted design and testbench travel in the URL fragment; press **RUN** in hosted `owaveform` to inspect the waveforms.

[![verify](https://github.com/tjamescouch/sel2rtl/actions/workflows/verify.yml/badge.svg)](https://github.com/tjamescouch/sel2rtl/actions/workflows/verify.yml)

![Transformer-block proof card: no-overflow verified, 24 outputs bit-exact across Python, owaveform, and Icarus Verilog](docs/proof.png)

![Quantized XOR decision regions (computed via integer forward pass) alongside owaveform's simulated RTL bus transactions](docs/hero.png)

## Quickstart

Install from PyPI (`selection-calculus` and `z3-solver` come with it):

```sh
pip install sel2rtl
```

To run the full verification pipelines from a checkout (Node 18+ and Icarus Verilog):

```sh
pip install -e .
git clone https://github.com/tjamescouch/owaveform ../owaveform
(cd ../owaveform && pnpm install)

python3 src/example_slice.py
python3 src/example_mpc.py
../owaveform/tools/bench/node_modules/.bin/tsx src/verify_slice.mjs
```

Without a sibling `owaveform` checkout, run `npm install` and plain `node src/verify.mjs` (`OWAVEFORM=npm` or `OWAVEFORM=checkout` selects explicitly).

## What `slice` Compiles

`src/sel2rtl/slice.py` is the single closed compiler ([`THESIS.md`](THESIS.md) T3, enforced in CI by `src/check_closed.py`). It reads a `.sel` syntax tree plus a JSON sidecar (word width, stream shapes, optional formal bounds) and lowers directly to fixed-point RTL:

- **Post-training hardware** (`pll`, `fir8`, `ss2`, `ewma`, `kelly`): SEL solves the optimization problem in software; witness scalars, vectors, or matrices bake into hardware constants and delay lines.
- **Derived on-chip learning & constrained control** (`lms4_d`, `gd_learner_d`, `mlp3`, `boxqp4`, `dispatch14`, `lmp5`, `lmp14`): `sel2rtl.derive` differentiates `@[...] E (...)` objectives symbolically on SEL's AST and emits the update recurrence `.sel` file automatically — supporting unconstrained `via sgd(step)` (including hidden ReLU layers), box-constrained `via pgd(step)` (`st u >= lo, u <= hi`), and affine-constrained `via dual_ascent(alpha[, beta]) [cap C]` (balance equality and two-sided line limits).
- **Parallel positional maps & complete SEL datapaths** (`attn4`, `mhattn4`, `route8`, `pool8`, `src/check_sel_examples.py`): compiles single-head, multi-head pre-norm, RoPE/GQA (`modern.sel`), and routed attention maps (`router.sel`, `slowrl.sel`), `Module` pipelines (`>>`, `**`, `&`, `par`), 1D–3D Clenshaw Chebyshev differential/variational witnesses (`u'`, `dx`, `dy`, `lap`), N-D tensors and prelude definitions, and exact reverse-mode `Op`-DAG automatic differentiation (`'[x]`). `src/check_sel_examples.py` makes one build from every `.sel` file in `sel/examples/files` and checks it against `sel.Program`, Icarus Verilog, and `owaveform`. That is not the same as compiling every file whole: 90 files, one build each: 11 compile a definition from the file, 59 a streamed expression written in the checker, and 20 an expression with no input, so a constant output. `diffusion/ddpm.sel` and `hello/shakespeare_mlp.sel` are checked with a smaller network than their own `net`. Taken as written, 7 of 19 functions with a recurrence or map in those files compile ([survey](docs/slice_survey.md)).

Unsupported constructs are refused by name, each pinned by a test in `src/check_compiler.py`. Compiler internals and design trade-offs live in [`NOTES.md`](NOTES.md).

## Verification Stack

A missing tool never passes silently (`SEL2RTL_REQUIRE_TOOLS=1` in CI, verified by `src/check_tools.py`). Every new primitive and build runs through five independent referees:

| Referee | Script | What It Proves |
|---|---|---|
| **SEL float & KKT** | `slice.build`, `example_mpc.py` | Every hardware register tracks SEL's float64 evaluation within its sidecar error bound; constrained QPs satisfy KKT complementary slackness. |
| **3-way bit-exact RTL** | `verify_slice.mjs` | Python integer reference == Icarus Verilog == `owaveform` across all 38 slice and grid builds at production bit width. |
| **Emitter equivalence** | `example_equiv.py` | `yosys` parses the emitted `.v` to SMT2 and `z3` proves next-state + reset equality against the op graph for **all** register states and inputs (21 builds proved; sine/exp LUTs are named gaps). A scheduled build is proved clock by clock (`equiv.prove_scheduled`, run by `example_map.py`). |
| **Infinite-horizon no-overflow** | `example_formal.py` | 1- and 2-tick `z3` inductive invariant proof over all streams within `formal.bounds`: 9 builds (`fir8`, `ewma`, `root`, `ss2`, `boxqp4`, `dcflow5`, `dispatch14`, `lmp5`, `lmp14`) prove overflow-free; unconstrained learners refuse by named register. |
| **Planted-bug falsifiability** | `tools.planted` | Nudging a constant, LUT entry, reset literal, or clock edge by 1 LSB must turn the check red. |

## Example Ladder

Stories, architecture notes, and training lessons for every rung live in [`NOTES.md`](NOTES.md):

| Rung | Highlights |
|---|---|
| **Constrained Box-QP / MPC** (`src/example_mpc.py`) | 4-actuator coupled SPD QP derived via `pgd(0.1875)` in 18-bit `Q4.14` (1 ECP5 DSP/mul), tracking 3 active-set disturbance regimes within `1.25e-4` of KKT, `z3`-proved overflow-free. |
| **Power-Grid LMP Solvers** ([`examples/grid/`](examples/grid/README.md)) | Hardware DC power flow, economic dispatch, and congested locational marginal pricing (`pjm5` reference matches published MATPOWER `10.00–39.94 $/MWh` LMPs; quadratic `pjm5q` prices line 4–5 congestion at `44.52 $/MWh` and tracks a `+50 MW` load step; derived `via dual_ascent`, $L < 2$ settling, `z3` no-overflow, and `yosys+z3` equivalence proved). |
| **Derived On-Chip Learners** (`example_derived.py`, `example_mlp.py`) | Linear LMS and a 2-layer ReLU MLP derived from `@[...] E (...)`, learning and re-learning a mid-stream target flip in fixed-point integer hardware. |
| **Attention & Router Maps** (`example_map.py`, `example_router.py`) | Single-head (`transformer.sel`), 2-head pre-norm (`stories.sel`, `mhattn4`), and top-$k$ router maps (`router.sel`) compiled from untouched `.sel` source. `block4.sel` is a whole transformer block (`example_block_sel.py`), held to the hand-written `block4`. `attn4_s` is `attn4` with a `schedule` in its sidecar: 2 multipliers, 436 clocks a step ([docs/schedules.md](docs/schedules.md)). |
| **Signal, Control & Finance** ([`examples/slice/`](examples/slice/README.md)) | Continuous-time LQR [pendulum](NOTES.md#controller-demo-the-riccati-equation-is-a-selection) (`pend.sel`), PLL, 8-tap FIR, state-space plant, Kelly bet-sizer, Kalman-matched EWMA, and pipelined/C-slow interleaved adaptive hedge. |
| **Sequential Block & ECP5 Board** ([`boards/icesugar-pro/`](boards/icesugar-pro/README.md)) | End-to-end [transformer block](NOTES.md#a-transformer-block-end-to-end) (`Q5.11`) and micro-coded sequential engine (`3` `MULT18X18D`, `47 MHz` placed-and-routed on Lattice LFE5U-25F behind UART). |

## Repository Guides

- [`NOTES.md`](NOTES.md) — compiler internals, stage history, formal boundary details, and per-rung deep dives.
- [`THESIS.md`](THESIS.md) — machine-checked completion criteria (`T1`–`T9`) and falsification conditions.
- [`docs/slice_survey.md`](docs/slice_survey.md) — generated function-by-function report across `sel`'s 90-file examples corpus.

## License

[MIT](LICENSE).
