# build-and-prove

end-to-end lowering, float64 refereeing, dual-simulator bit-exact verification, and `z3` formal proofs for a `.sel` program and JSON sidecar.

## flow

1. [cli](../components/cli.md) or a driver loads the `.sel` source, JSON sidecar, and stream archive (`.json` or `.npz`), confirming every declared stream exists.
2. if the sidecar declares `solve`, [slice](../components/slice.md) runs `sel.Program` on the named selections and binds converged witness values as constants.
3. [slice](../components/slice.md) lowers the target recurrence, positional map, or expression into a Q-format `Design` op graph, applying optional `pipeline` retiming, `interleave` C-slowing, 1-bit register narrowing, and narrow-wire value reduction.
4. [slice](../components/slice.md) verifies all constants, base cases, LUT entries, and stream samples fit strictly inside signed `width`-bit words and deep-lag stream tails end in zeros.
5. if the sidecar declares `schedule`, [schedule](../components/schedule.md) assigns operations to shared MACs, dividers, and memories, builds the microcode ROM, and runs `schedule.check` for symbolic algebraic equivalence.
6. [slice](../components/slice.md) runs integer `reference_run` and unquantized `float_run`, evaluates `float_check.call` in `sel.Program`, and checks worst-case drift from both against `float_check.max_error`.
7. [slice](../components/slice.md) writes `<name>.v`, `<name>_tb.v`, `<name>_report.json`, and `<name>_traces.npz`.
8. Icarus Verilog and `@owaveform/kernel` simulate `<name>.v` + `<name>_tb.v` and verify bit-exact agreement with `reference_run` on every step (`owaveform` covers unrolled and scheduled map/slice builds; block-RAM state tables run in Icarus).
9. under `--prove`, [formal](../components/formal.md) runs 1- and 2-tick `z3` inductive no-overflow proofs over `formal.bounds`, and [equiv](../components/equiv.md) synthesizes `<name>.v` via `yosys` to SMT2 and proves exhaustive next-state, reset, and enable equivalence in `z3`.
10. [cli](../components/cli.md) records `checks` in `<name>_report.json` and exits `0`, `1`, or (under `--strict`) `3`.

## failure modes

- unsupported construct or out-of-range constant/sample: raises `slice.Refuse`, writes no `.v` file, and exits `1`.
- fixed-point register drift exceeds `float_check.max_error`: raises `slice.Refuse` naming the register, measured drift, and bound before writing `.v` [partial: drift from `sel.Program` is refused after `.v` and `_tb.v` are written].
- simulator mismatch: Icarus or `owaveform` reports `MISMATCH` / `RTL FAIL` and exits `1`.
- non-inductive or unbounded overflow contract: [formal](../components/formal.md) records `unprovable`, `refused`, or `unknown` (with any concrete from-reset overflow trace); `--strict` exits `3`.
- solver time limit in the equivalence check, or an operation it cannot render: [equiv](../components/equiv.md) records `unknown` or `gap` (`not checked`) rather than claiming `proved`; `--strict` exits `3`.
- missing `iverilog` or `yosys`: logs `not checked` locally (`3` under `--strict`) or fails immediately when `CI=true` or `SEL2RTL_REQUIRE_TOOLS=1` [partial: the check scripts fail; the `sel2rtl` command still logs `not checked`].
