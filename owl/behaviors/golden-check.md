# golden-check

holds an external hand-written verilog module against a `.sel` program acting as the golden reference specification.

## flow

1. [cli](../components/cli.md) verifies `--dut` Verilog files exist, `--tolerance` and `--latency` are non-negative, and the sidecar uses neither `"schedule"` nor a function-space witness.
2. [cli](../components/cli.md) runs [slice](../components/slice.md) on the `.sel` program, sidecar, and sample streams to verify the Q-format integer reference stays within `float_check.max_error` of `sel.Program`.
3. [cli](../components/cli.md) binds `.sel` stream and checked register names to the external DUT's ports (`--port`, `--clk`, `--rst`, `--en`, `--rst-active-low`).
4. [slice](../components/slice.md) emits `<name>_golden_tb.v` plus two's-complement `<name>_in_<stream>.hex` and `<name>_want_<reg>.hex` vector files across `steps - latency` compared clocks, refusing a latency that leaves none.
5. when `iverilog` and `vvp` are available, [cli](../components/cli.md) simulates `--dut` against `<name>_golden_tb.v`, asserting every output word stays within `--tolerance` LSB (toggling `--en` low on roughly half the clocks when `--en` is mapped).
6. [cli](../components/cli.md) writes `<name>_golden.json` with port bindings, float64 reference error, simulation status, and worst LSB deviation (plus an `owaveform` `#src=` link under `--link`).

## failure modes

- `.sel` golden reference is refused or exceeds `float_check.max_error`: exits `1` before simulating `--dut`.
- scheduled or function-witness sidecar supplied: exits `1` because `golden` checks one-step-per-clock modules.
- Icarus Verilog rejects `--dut` (port mismatch, width mismatch, or syntax error): records `state: "failed"` in `<name>_golden.json` and exits `1`.
- DUT output exceeds `--tolerance` LSB or emits `x`/`z` bits: prints `MISMATCH` and `GOLDEN FAIL`, records `worst_lsb`, and exits `1`.
- Icarus Verilog absent locally: writes `.hex` vectors and `<name>_golden_tb.v`, records `state: "not checked"`, and exits `0` (`3` under `--strict`).
