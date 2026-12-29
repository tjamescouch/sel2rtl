# equiv

formal equivalence prover verifying that emitted verilog implements the exact next-state and reset transition relation of the lowered op graph across all bitvector states and inputs.

## state

- synthesized SMT2 transition relation exported from the emitted `.v` file
- canonical full-width SMT2 encoding of the lowered `Design` (or per-clock symbolic obligations of a scheduled `Plan`)

## capabilities

- verify textually that every sequential block in the emitted verilog triggers on `@(posedge clk)`
- prove one-step next-state equality (`rst = 0`), synchronous reset base-value equality (`rst = 1`), and clock-enable hold equality (`en = 0` when `"enable": true`) between unrolled verilog and the op graph over all `2^N` register and input bit patterns
- cut compositional subgraphs at `sqrt` nodes, narrow wires, and OR-joined `select` nodes so multiplier/divider consumers and root definitions prove without bit-blast timeouts [partial: unrolled builds using `sin`, `exp`, `expf`, or `log` lookup tables are not encoded as SMT2 arrays and return `status: "gap"`]
- prove scheduled multi-clock verilog designs clock by clock against `schedule.clock`, including inductive bit-step proofs for the restoring divider (`prove_divider`), restoring square-root unit (`prove_root`), weight ROM, constant-table ROM, and block-ram state table port [partial: scheduled `exp` table contents and input mutations between `start` and `done` are outside the proof; at >100,000 clocks per step, per-clock proof obligations do not scale without loop-shape factoring (`docs/storyteller.md` step 4c)]

## interfaces

exposes:
- `equiv.prove_emitter(name, verilog, design)` - prove unrolled verilog against `design`, returning `status` in `{"proved", "FAILED", "gap", "skipped", "unknown"}`
- `equiv.prove_scheduled(name, verilog, plan)` - prove scheduled verilog clock by clock against `plan`
- `equiv.prove_divider(width, frac)` / `equiv.prove_root(width, frac)` - prove restoring arithmetic units by bit-step induction

depends on:
- [slice](slice.md) and [schedule](schedule.md)
- external `yosys` and `z3` binaries resolved via `sel2rtl.tools`

## invariants

- a `proved` unrolled equivalence check covers every possible register state (including unreachable states and narrowed 1-bit registers) and every input word, wrap included
- when `yosys` is absent outside strict/CI mode, equivalence returns `skipped` (`not checked`) and never reports `proved`
