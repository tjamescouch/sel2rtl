# derive

symbolic differentiator and KKT inverter that transforms sel optimization selections and solver strategies into standalone sel recurrence programs.

## state

- parsed selection AST: objective expression, unknown bindings and shapes, `st` constraint clauses, and `via` solver strategy
- reverse-mode adjoint trees and folded exact binary step multipliers

## capabilities

- differentiate `@[...] E (...)` objectives (or stream-free `@[...] (...)` objectives) in reverse mode over `+`, `-`, `*`, `.`, even squares `(...)^2`, elementwise or scalar quotients `/`, `relu`, `xent(B x, y)`, matrix-vector applications `W x`, and verified symmetric quadratic forms `u . (P u)`
- fold exact calculus numeric factors (`2` from squares, `0.5 * 2`) into the learning rate before emitting sel source
- emit unconstrained stochastic/batch gradient recurrences for scalar, vector, and matrix unknowns under `via sgd(step)`
- emit box-projected gradient recurrences (`clip` and `relu` projections) for scalar and vector unknowns under `via pgd(step)` with closed per-unknown bounds `st u >= lo, u <= hi` [partial: matrix unknowns under `pgd` box bounds and coupled or non-box inequalities are refused by name]
- emit exact running-count table recurrences without a step size under `via exact` for `@[B: [k, m]] E (xent(B onehot(c, m), y))` [partial: `via exact` covers only cross-entropy over a table read by `onehot` with readout `top(B onehot(s, m))`; all other objectives are refused by name]
- emit same-tick projected primal-dual recurrences under `via dual_ascent(alpha[, beta]) [cap C]` for separable strictly convex diagonal quadratic programs with primal box bounds, one scalar affine balance equality `u . w = d`, and optional two-sided affine line limits `abs((Hm u) + offset) <= fmax` [partial: off-diagonal quadratic matrices, multiple equality constraints, and one-sided or non-affine line limits are refused by name; two-player saddle-point/minimax game derivation is not implemented]
- emit a custom per-step readout register when `output=(name, expression)` is supplied (except under `dual_ascent`, which returns dual prices)
- verify initial iterates lie within declared `pgd` box bounds and quadratic form matrices `P` satisfy `P == P^T` within `1e-12`

## interfaces

exposes:
- `derive.derive(selection, stream_names, steps, fn_name, init=None, constants=None, price_floor=None, output=None)` (alias `derive_sgd`) - return a complete `.sel` source string implementing the update recurrence

depends on:
- `sel` parser and ASCII printer
- `slice.Refuse` and constant folding from [slice](slice.md)

## invariants

- derived output is valid `.sel` source that `sel.Program` can evaluate as the float64 referee and [slice](slice.md) can compile without per-model hints
- every objective term mentioning an unknown in an unsupported operator, power other than 2, self-product, transposed matrix-argument adjoint (`W x` where `x` also depends on an unknown), or unknown-dependent `xent` label is refused by name and never silently dropped from the gradient
