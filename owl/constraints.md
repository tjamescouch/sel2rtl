# constraints

global stack, compiler-closure, verification, and arithmetic rules for sel2rtl.

## stack

- python 3.10+ (`selection-calculus>=1.4`, `z3-solver`, `numpy`)
- node.js 18+ (`@owaveform/grammar`, `@owaveform/kernel` for independent second-simulator RTL verification)
- external EDA and formal tools: Icarus Verilog (`iverilog`, `vvp`), `yosys`, `z3` CLI, and ECP5 synthesis tools (`nextpnr-ecp5`, `ecppack`)

## closed compiler

> only `src/sel2rtl/slice.py` may emit design verilog modules; `src/check_closed.py` must pass with an empty `BURN_DOWN` set, allowing verilog modules elsewhere only in declared testbench, fmax, and board pin/UART harnesses.

- express every new hardware model or architecture as a `.sel` program plus a JSON sidecar, never as a per-model verilog generator
- never embed per-architecture special cases in `slice.py`; add only general language primitives that compose across models

## refusal and honesty

- refuse every unsupported sel construct, out-of-word constant, empty or out-of-word formal bound, and exceeded float error bound explicitly via `slice.Refuse` naming the offending construct or register
- never drop an unknown-bearing term during symbolic differentiation in `derive.py`
- never report a skipped check or solver `unknown` timeout as `passed` or `proved`
- fail immediately when a required external tool (`iverilog`, `vvp`, `yosys`) is missing under `CI=true` or `SEL2RTL_REQUIRE_TOOLS=1`
- record every conformance-suite build vs. refusal outcome in `src/conformance_expected.json` so any regression from `builds` to `refused` fails `src/check_conformance.py`

## verification and falsifiability

- hold every new primitive and shipped build to all five referees: `sel.Program` float64 bound, 3-way bit-exact agreement (Python integer reference == Icarus Verilog == `owaveform`, except block-ram state tables which currently run Icarus only), `yosys + z3` transition equivalence (or an explicit named LUT gap), `z3` inductive no-overflow (or named register refusal), and planted-bug falsifiability
- verify falsifiability for every new primitive or prover pass by planting a 1-LSB constant, LUT, reset, address, or `negedge clk` mutation and asserting the check fails (`tools.planted`)

## verilog and arithmetic rules

- emit synthesizable Verilog-2005 with synchronous active-high `rst` on `@(posedge clk)` in every sequential block
- use signed two's-complement `Qm.f` words of `width = m + f` bits throughout, with half-up rounded products `(a * b + 2^(f-1)) >> f` and zero-guarded toward-zero truncating division `(a << f) / b`
