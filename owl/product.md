# sel2rtl

compiles selection calculus recurrences, constrained controllers, spin-glass annealers, on-chip learners, and attention maps into formally verified fixed-point verilog.

## components

- [slice](components/slice.md) - closed compiler lowering `.sel` syntax trees and sidecars into fixed-point verilog, testbenches, and traces
- [derive](components/derive.md) - symbolic differentiator and kkt inverter emitting `.sel` update recurrences from optimization selections
- [schedule](components/schedule.md) - multi-clock resource scheduler sharing multipliers, dividers, roms, and block-ram state tables
- [formal](components/formal.md) - infinite-horizon `z3` inductive no-overflow prover over exact Q-format integer semantics
- [equiv](components/equiv.md) - exhaustive `yosys + z3` bit-exact transition equivalence prover between emitted verilog and the op graph
- [cli](components/cli.md) - command-line driver for drafting sidecars, building and proving verilog, and checking external golden modules
- [boards](components/boards.md) - fpga board wrappers, serial framing harnesses, place-and-route timing gates, and silicon verification targets

## behaviors

- [build-and-prove](behaviors/build-and-prove.md) - end-to-end compilation, float64 refereeing, dual-simulator checks, and formal verification
- [golden-check](behaviors/golden-check.md) - holding an external hand-written verilog module bit-exact or within lsb tolerance against a `.sel` reference
- [derive-and-compile](behaviors/derive-and-compile.md) - deriving an on-chip learning or constrained-control recurrence from a selection and compiling it to hardware

## constraints

see [constraints.md](constraints.md)
