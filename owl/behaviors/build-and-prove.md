# build-and-prove

end-to-end compilation, float refereeing, bit-exact simulation, and formal verification of a sel program and its JSON sidecar.

## flow

1. [cli](../components/cli.md) or a Python driver loads the `.sel` program, JSON sidecar, and sample data file (`.json` or `.npz`), verifying every declared stream is present in the data.
2. if the sidecar contains a `solve` block, [slice](../components/slice.md) runs `sel.Program` on the named optimization target(s) and binds the converged witness values into the build's constant map.
3. [slice](../components/slice.md) parses and lowers the target recurrence, map, or expression into a Q-format `Design` op graph, applying optional `pipeline` retiming or `interleave` C-slow rewriting.
4. [slice](../components/slice.md) verifies that every constant, base case, table entry, and input sample fits strictly inside the signed `width`-bit Q-format word, and that deep-lag stream tails end in zeros.
5. if the sidecar contains a `schedule` block, [schedule](../components/schedule.md) assigns operations across shared arithmetic units and memories, packs the per-clock microcode ROM, and runs `schedule.check` to verify symbolic algebraic equivalence with the op graph.
6. [slice](../components/slice.md) runs both the exact integer `reference_run` and unquantized `float_run` over the input streams, evaluates `float_check.call` in `sel.Program`, and verifies every register's drift stays within `float_check.max_error`.
7. [slice](../components/slice.md) writes `<name>.v`, `<name>_tb.v`, `<name>_report.json`, and `<name>_traces.npz` to the output directory.
8. [cli](../components/cli.md) (and `verify_slice.mjs` in CI) simulates `<name>.v` + `<name>_tb.v` in Icarus Verilog and `@owaveform/kernel`, checking bit-for-bit equality against the integer reference on every step (`owaveform` covers unrolled and scheduled map/slice builds; block-ram state table builds are simulated in Icarus only).
9. when `--prove` is requested, [formal](../components/formal.md) attempts an inductive infinite-horizon `z3` no-overflow proof over `formal.bounds`, and [equiv](../components/equiv.md) parses `<name>.v` via `yosys` to SMT2 and proves bit-exact next-state and reset equivalence in `z3`.
10. [cli](../components/cli.md) updates `<name>_report.json` with the `checks` dictionary and exits with `0`, `1`, or (under `--strict`) `3`.

## failure modes

- **unsupported syntax or contract violation**: [slice](../components/slice.md) or [schedule](../components/schedule.md) raises `slice.Refuse` naming the rejected construct, out-of-range constant, or non-converged software solve; no `.v` file is written and [cli](../components/cli.md) exits `1`.
- **fixed-point drift exceeds `max_error`**: [slice](../components/slice.md) raises `slice.Refuse` reporting the offending register, measured worst-case drift, and allowed bound before writing any verilog.
- **simulator mismatch**: Icarus Verilog or `owaveform` prints `MISMATCH` / `RTL FAIL`; [cli](../components/cli.md) reports the diverging step and exits `1`.
- **unbounded or non-inductive overflow check**: [formal](../components/formal.md) reports `not proved`, `refused` (e.g., zero-crossing signal division or ill-posed bounds), or `unknown` (solver timeout), including any concrete from-reset overflow trace found; the build artifacts stand, and `--strict` exits `3`.
- **lookup-table equivalence gap**: [equiv](../components/equiv.md) encounters `sin`, `exp`, `expf`, or `log` LUTs in an unrolled build and records `not checked` (`gap`) rather than claiming a proof; `--strict` exits `3`.
- **missing external tool**: when `iverilog` or `yosys` is not installed, `tools.need` logs `not checked` locally (exiting `3` under `--strict`), or aborts immediately with an error when `CI=true` or `SEL2RTL_REQUIRE_TOOLS=1`.
