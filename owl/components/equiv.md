# equiv

formal equivalence prover verifying via `yosys` and `z3` that emitted verilog implements the exact next-state, reset, and clock-enable transition relation of the lowered op graph across all bitvector states and inputs.

## state

- SMT2 transition system synthesized from emitted Verilog by `yosys`
- canonical full-width SMT2 encoding of the unrolled `Design` (or per-clock symbolic obligations of a scheduled `Plan`)

## capabilities

- verify textually that every sequential block in emitted Verilog triggers exclusively on `@(posedge clk)`
- prove one-step next-state equality (`rst = 0`), synchronous reset equality (`rst = 1`), and clock-enable hold equality (`en = 0` when `"enable": true`) over all `2^N` register and input bitvectors, including narrowed 1-bit spin/state registers and narrowed combinational wires
- decompose bit-level miter proofs across `sqrt` cuts, narrowed value-set wires, OR-joined `select` trees, and external gate-level/ECP5 netlists (including Yosys vs. `owaveform` ECP5 cell mappings on `annealer4`) so proofs finish without bit-blast timeouts [partial: unrolled builds containing `sin`, `exp`, `expf`, or `log` lookup tables do not encode LUT arrays in SMT2 and return `status: "gap"`]
- prove scheduled multi-clock Verilog clock-by-clock against `schedule.clock`, including inductive bit-step proofs for restoring division (`prove_divider`), restoring square root (`prove_root`), ROMs, and block-RAM state tables [partial: scheduled `exp` LUT contents and input changes while busy between `start` and `done` lie outside the proof, and flat per-clock obligations above ~100,000 clocks require counted-loop factoring]

## interfaces

exposes:
- `equiv.prove_emitter(name, verilog, design)` -> report with `status` in `{"proved", "FAILED", "gap", "skipped", "unknown"}`
- `equiv.prove_scheduled(name, verilog, plan)` -> clock-by-clock proof report
- `equiv.prove_divider(width, frac)` / `equiv.prove_root(width, frac)`

depends on:
- [slice](slice.md) and [schedule](schedule.md)
- external `yosys` and `z3` binaries

## invariants

- a `proved` unrolled verdict holds across every reachable and unreachable register bit pattern and every input word, wraparound included
- missing `yosys` outside strict/CI mode returns `skipped` (`not checked`) and never reports `proved`
