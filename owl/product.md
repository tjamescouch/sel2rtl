# sel2rtl

compiles selection calculus recurrences, constrained controllers, on-chip learners, and positional maps into verified fixed-point verilog.

## components

- [slice](components/slice.md) - closed compiler lowering sel syntax trees and sidecars into fixed-point verilog, testbenches, and traces
- [derive](components/derive.md) - symbolic differentiator producing sel update recurrences from optimization objectives and solver lines
- [schedule](components/schedule.md) - multi-clock resource scheduler running an op graph over shared arithmetic units and block-ram tables
- [formal](components/formal.md) - infinite-horizon no-overflow prover over exact fixed-point integer semantics
- [equiv](components/equiv.md) - bit-exact equivalence prover comparing emitted verilog against the lowered op graph
- [cli](components/cli.md) - command-line interface for drafting sidecars, building verilog, and checking external golden modules
- [boards](components/boards.md) - board wrappers, serial harnesses, and fpga synthesis targets

## behaviors

- [build-and-prove](behaviors/build-and-prove.md) - end-to-end compilation, float refereeing, simulation, and formal verification of a sel program
- [golden-check](behaviors/golden-check.md) - holding an external hand-written verilog module against a sel program's reference trace
- [derive-and-compile](behaviors/derive-and-compile.md) - deriving an on-chip learning or control recurrence from an objective and compiling it to hardware

## constraints

see [constraints.md](constraints.md)
