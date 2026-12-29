# golden-check

verifying an external hand-written verilog module against a sel program acting as the golden specification.

## flow

1. [cli](../components/cli.md) validates that all `--dut` verilog files exist, `--tolerance` and `--latency` are non-negative, and the sidecar uses neither `"schedule"` nor a solved function constant.
2. [cli](../components/cli.md) runs [slice](../components/slice.md) on the `.sel` program, sidecar, and sample data to verify the fixed-point integer reference tracks `sel.Program`'s float64 evaluation within `float_check.max_error`.
3. [cli](../components/cli.md) maps sel stream names and checked register names (`--check` or `float_check.register`) to the external module's port names (`--port`, `--clk`, `--rst`, `--en`, `--rst-active-low`).
4. [slice](../components/slice.md) emits `<name>_golden_tb.v` alongside two's-complement `<name>_in_<stream>.hex` and `<name>_want_<reg>.hex` vector files for `steps - latency` compared clocks.
5. if `iverilog` and `vvp` are installed, [cli](../components/cli.md) compiles and simulates the external `--dut` files with `<name>_golden_tb.v`, checking every output word against the integer reference within `--tolerance` LSB (and lowering `--en` on roughly half the clocks when `--en` is supplied).
6. [cli](../components/cli.md) writes `<name>_golden.json` recording port mappings, reference float error, simulation verdict, and worst LSB difference (and prints an `owaveform` `#src=` link when `--link` is passed).

## failure modes

- **reference build refused**: if the `.sel` specification itself fails compilation or exceeds `float_check.max_error`, [cli](../components/cli.md) prints `REFUSED` and exits `1` without testing the external module.
- **scheduled or function-witness sidecar**: [cli](../components/cli.md) exits with an error because `golden` checks one-step-per-clock modules replayed from numeric constants.
- **port or compilation error in `iverilog`**: Icarus rejects `--dut` against the generated testbench (port mismatch, width mismatch, or syntax error); [cli](../components/cli.md) records `state: "failed"` in `<name>_golden.json` and exits `1`.
- **output exceeds tolerance or has unknown (`x`/`z`) bits**: `<name>_golden_tb.v` prints `MISMATCH` lines and `GOLDEN FAIL` (treating any unknown bit as a failure at any tolerance, catching unreset registers); [cli](../components/cli.md) records `worst_lsb` and exits `1`.
- **Icarus Verilog absent**: `.hex` files and `<name>_golden_tb.v` are still written for external simulators, `state` is recorded as `not checked`, and [cli](../components/cli.md) exits `0` (or `3` with `--strict`).
