# equiv

formal equivalence prover verifying via `yosys` and `z3` that emitted verilog implements the exact next-state, reset, and clock-enable transition relation of the lowered op graph across all bitvector states and inputs.

## state

- SMT2 transition system synthesized from emitted Verilog by `yosys`
- canonical full-width SMT2 encoding of the unrolled `Design` (or per-clock symbolic obligations of a scheduled `Plan`)

## capabilities

- verify textually that every sequential block in emitted Verilog triggers exclusively on `@(posedge clk)`
- prove one-step next-state equality (`rst = 0`), synchronous reset equality (`rst = 1`), and clock-enable hold equality (`en = 0` when `"enable": true`) over all `2^N` register and input bitvectors, including narrowed 1-bit spin/state registers and narrowed combinational wires
- decompose bit-level miter proofs across `sqrt` cuts, narrowed value-set wires, OR-joined `select` trees, and external gate-level/ECP5 netlists (including Yosys vs. `owaveform` ECP5 cell mappings on `annealer4`) so proofs finish without bit-blast timeouts
- prove a `sin`, `exp`, `expf`, or `log` lookup table for every word its argument can take, in unrolled and scheduled builds: every entry the memory starts with is the integer reference's, no clock writes it, every index read is the reference's and inside the table [partial: one question about `expf` in a word of 32 bits or more takes about the 300 s the solver is given, so a slower machine reports `unknown`]
- prove scheduled multi-clock Verilog clock-by-clock against `schedule.clock`, including inductive bit-step proofs for restoring division (`prove_divider`), restoring square root (`prove_root`), ROMs, and block-RAM state tables [partial: input changes while busy between `start` and `done` lie outside the proof, and flat per-clock obligations above ~100,000 clocks require counted-loop factoring]
- hold an external gate-level netlist to a stated function for every input: `wg_w1_bitpar_p4_48x96_u60` equals `lut[clamp((W[m] . x) >> 3, 0, 7)]` on all 96 rows, four clock edges after its input, from any register state (`examples/wg_w1_equiv`) [partial: the scripts of the 600-mutant campaign its `REPORT.md` cites are not checked in]
- keep that external proof as a recorded result: CI does not download the netlist; to rerun it, check out `mjtomei/compression` at commit `cf26527a345a3acccd3e9e58cf15a5d8121a3e9b` and follow the numbered steps in [its README](../../examples/wg_w1_equiv/README.md) (`algebra_check.py`, `prove_bit_level.py --check-bugs`, `prove_sequential.py`, `simulate_clocked.py`)

## interfaces

exposes:
- `equiv.prove_emitter(name, verilog, design)` -> report with `status` in `{"proved", "FAILED", "gap", "skipped", "unknown"}`
- `equiv.prove_scheduled(name, verilog, plan)` -> clock-by-clock proof report
- `equiv.prove_divider(width, frac)` / `equiv.prove_root(width, frac)`

depends on:
- [slice](slice.md) and [schedule](schedule.md)
- external `yosys` and `z3` binaries

## invariants

- the prover never reads the compiler's own value sets: a narrowed wire is proved equal to its full word before it is used as a cut
- apart from the contract a scheduled build states, that its inputs hold from start to done, every fact a question assumes is either proved by a question of its own (what a table holds, a canonical form equal to a second one, the range a divider or root register keeps) or says something of a symbol that `_cut` really made free, whose definition is then a goal; nothing is assumed of a wire the export keeps, because that would drop from the proof the very states in which the Verilog is wrong
- a table whose entry leads to its own index is proved too: each read then has its own copy of the table, and each copy's contents are proved; Verilog with a loop that holds no register is a gap with that name
- one step of the proof is one rising edge of `clk`: text that waits for any other event is `FAILED`
- a table is proved from its first clock on: what it starts with, and that no clock, `rst` included, changes it other than as the op graph says
- a solver timeout is reported as `unknown`, never as `proved` or `FAILED`
- a `proved` unrolled verdict holds across every reachable and unreachable register bit pattern and every input word, wraparound included
- missing `yosys` outside strict/CI mode returns `skipped` (`not checked`) and never reports `proved`
