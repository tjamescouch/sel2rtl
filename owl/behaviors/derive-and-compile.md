# derive-and-compile

deriving an on-chip learning, control, or dual-pricing recurrence symbolically from a sel optimization objective and compiling it to verified fixed-point verilog.

## flow

1. a caller supplies a sel selection string (`@[...] E (...) [st ...]` plus `<target> via sgd|pgd|exact|dual_ascent`), stream names, step count, function name, and optional initial iterates, constants, or custom `output` readout to [derive](../components/derive.md).
2. [derive](../components/derive.md) parses the selection with sel's parser, verifies objective convexity/symmetry and constraint structure (`pgd` boxes, `exact` table cross-entropy, or `dual_ascent` separable QP with balance equality and two-sided line limits), and computes reverse-mode symbolic gradients or closed-form KKT primal/dual updates.
3. [derive](../components/derive.md) folds exact calculus factors into step sizes and emits a self-contained `.sel` recurrence file (`<name>_d.sel`) where unknowns and streams are indexed at `[t-1]` and base cases `[0]` match `init` or zeros.
4. the caller feeds the derived `.sel` file, a Q-format sidecar, and stream data into [build-and-prove](build-and-prove.md).
5. `sel.Program` evaluates the derived `.sel` file directly in float64 as the independent mathematical referee while [slice](../components/slice.md), [schedule](../components/schedule.md), [formal](../components/formal.md), and [equiv](../components/equiv.md) lower and verify the fixed-point hardware.

## failure modes

- **non-differentiable or out-of-subset objective**: [derive](../components/derive.md) encounters a power other than 2, an unknown multiplied by itself outside `u . (P u)`, an asymmetric matrix `P`, an unknown inside a transposed matrix-vector argument, or an unknown-dependent `xent` label, and raises `slice.Refuse` naming the exact term.
- **invalid constraint or initial iterate**: [derive](../components/derive.md) raises `slice.Refuse` when `pgd` bounds couple unknowns or form an empty box (`lo > hi`), when an initial iterate starts outside its box, or when `dual_ascent` lacks strictly positive diagonal curvature or a single balance equality.
- **unbounded learner state in no-overflow proof**: unconstrained `via sgd` learners build and pass float64, simulation, and `yosys+z3` equivalence checks, while [formal](../components/formal.md) refuses the infinite-horizon no-overflow proof by naming the unbounded weight register (whereas box-constrained `pgd` and capped `dual_ascent` controllers close the inductive invariant).
