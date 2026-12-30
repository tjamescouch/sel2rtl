# constraints

stack, closed-compiler boundary, refusal honesty, verification, and fixed-point arithmetic rules for `sel2rtl`.

## stack

- Python 3.10+ (`selection-calculus>=1.4`, `z3-solver`, `numpy`)
- Node.js 18+ (`@owaveform/grammar`, `@owaveform/kernel` for independent second-simulator RTL verification)
- external EDA and formal tools: Icarus Verilog (`iverilog`, `vvp`), `yosys`, `z3` CLI, and Lattice ECP5 synthesis tools (`nextpnr-ecp5`, `ecppack`, or `yowasp-*` wheels)

## closed compiler

> Only `src/sel2rtl/slice.py` may emit design Verilog modules; `src/check_closed.py` must pass with an empty `BURN_DOWN` set, allowing Verilog module text elsewhere only in the testbench, fmax, formal-miter, and board pin/UART harnesses that `HARNESSES` lists by path.

- express every hardware architecture as a `.sel` program plus a JSON sidecar, never as a per-model Verilog generator
- add only composable language primitives to `slice.py`, never model-specific special cases

## refusal and honesty

- refuse every unsupported `.sel` construct, out-of-word constant, empty or out-of-word formal bound, and exceeded float64 error bound via `slice.Refuse` naming the construct or register
- never drop an unknown-bearing term during symbolic differentiation in `derive.py`
- never report a skipped check or solver `unknown` timeout as `passed` or `proved`
- fail immediately when a required tool (`iverilog`, `vvp`, `yosys`) is absent under `CI=true` or `SEL2RTL_REQUIRE_TOOLS=1` [partial: the check scripts do; the `sel2rtl` command records `not checked` and exits `0` without `--strict`]
- pin every `conformance/suite.json` build-versus-refusal outcome in `src/conformance_expected.json` so any regression from `builds` to `refused` fails `src/check_conformance.py`

## verification and falsifiability

- hold every primitive and shipped build to five independent referees: `sel.Program` float64 drift bound, 3-way bit-exact agreement (Python integer reference == Icarus Verilog == `owaveform`, except block-RAM state tables which run Icarus), `yosys + z3` transition equivalence (or an explicit named LUT gap), `z3` inductive no-overflow (or named register refusal), and planted-bug falsifiability
- prove falsifiability for every primitive and prover pass by injecting a 1-LSB constant, LUT, reset, address, or `negedge clk` mutation and asserting verification fails (`tools.planted`)

## verilog and arithmetic rules

- emit synthesizable IEEE 1364-2005 Verilog with synchronous active-high `rst` on `@(posedge clk)` in every sequential block
- represent values as signed two's-complement `Qm.f` words (`width = m + f`), with half-up rounded products `(a * b + 2^(f-1)) >> f` and zero-guarded toward-zero truncating division `(a << f) / b`
