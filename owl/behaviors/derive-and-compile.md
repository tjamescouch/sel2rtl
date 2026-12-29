# derive-and-compile

derives an on-chip learning, box-MPC, or locational-marginal-pricing recurrence symbolically from a `.sel` selection and compiles it to verified fixed-point verilog.

## flow

1. caller passes a `.sel` selection (`@[...] E (...) [st ...]` + `<target> via sgd|pgd|exact|dual_ascent`), stream names, step count, function name, and optional initial iterates, constants, or readout expression to [derive](../components/derive.md).
2. [derive](../components/derive.md) parses the selection, validates curvature/symmetry and constraint structure, and derives reverse-mode symbolic gradients or closed-form KKT primal-dual updates.
3. [derive](../components/derive.md) folds exact calculus factors into step sizes and writes a standalone `.sel` recurrence (`<name>_d.sel`) reading state and streams at `[t-1]` from `[0]` base cases.
4. caller passes `<name>_d.sel`, a Q-format sidecar, and sample streams to [build-and-prove](build-and-prove.md).
5. `sel.Program` evaluates `<name>_d.sel` directly in float64 as the independent referee while [slice](../components/slice.md), [schedule](../components/schedule.md), [formal](../components/formal.md), and [equiv](../components/equiv.md) compile and prove the Verilog hardware.

## failure modes

- out-of-subset objective term (power `!= 2`, asymmetric quadratic matrix `P`, unknown inside transposed matrix-vector argument, or unknown-dependent `xent` target): [derive](../components/derive.md) raises `slice.Refuse` naming the term.
- invalid constraints or initial iterate (`lo > hi`, coupled `pgd` bounds, out-of-box initial value, or `dual_ascent` missing strictly positive diagonal curvature or single balance equality): raises `slice.Refuse`.
- unbounded `via sgd` learner under `--prove`: passes float64, dual-simulator, and `yosys + z3` equivalence checks while [formal](../components/formal.md) refuses infinite-horizon no-overflow by naming the unbounded weight register (whereas box-bounded `pgd` and capped `dual_ascent` close induction).
