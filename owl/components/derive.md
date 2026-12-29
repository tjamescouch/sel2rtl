# derive

symbolic differentiator and KKT inverter that transforms `.sel` optimization selections and `via` solver lines into standalone `.sel` update recurrences.

## state

- parsed selection AST: objective, unknown shapes, `st` constraints, and `via` strategy (`sgd`, `pgd`, `exact`, `dual_ascent`)
- reverse-mode symbolic adjoint expressions and folded binary learning-rate factors

## capabilities

- differentiate `@[...] E (...)` and stream-free `@[...] (...)` objectives in reverse mode across `+`, `-`, `*`, `.`, squares `(...)^2`, quotients `/`, `relu`, `xent(B x, y)`, matrix-vector products `W x`, and symmetric quadratic forms `u . (P u)`
- fold exact calculus constants (`2` from squares) into step multipliers before emitting `.sel` source
- emit unconstrained gradient recurrences for scalar, vector, and matrix unknowns under `via sgd(step)`
- emit box-projected gradient recurrences (`clip` / `relu`) for scalar and vector unknowns under `via pgd(step)` with closed per-unknown bounds `st u >= lo, u <= hi` [partial: matrix unknowns under `pgd` and coupled or non-box inequalities are refused by name]
- emit step-free running-count table recurrences under `via exact` for `@[B: [k, m]] E (xent(B onehot(c, m), y))` [partial: `via exact` applies only to `onehot`-indexed cross-entropy tables with `top(B onehot(s, m))` readout]
- emit single-tick projected primal-dual recurrences under `via dual_ascent(alpha[, beta]) [cap C]` for separable strictly convex diagonal QPs with primal box bounds, one scalar balance equality `u . w = d`, and optional two-sided affine line limits `abs((Hm u) + offset) <= fmax` [partial: off-diagonal Hessians, multiple equalities, one-sided/non-affine line limits, and two-player min-max games are refused by name]
- emit custom per-step readout registers via `output=(name, expression)` (except under `dual_ascent`, which outputs dual prices)
- check initial iterates against `pgd` box bounds and verify quadratic matrices satisfy `P == P^T` within `1e-12`

## interfaces

exposes:
- `derive.derive(selection, stream_names, steps, fn_name, init=None, constants=None, price_floor=None, output=None)` (alias `derive_sgd`) -> standalone `.sel` recurrence source

depends on:
- `sel` parser and ASCII printer
- `slice.Refuse` and constant folding from [slice](slice.md)

## invariants

- emitted `.sel` recurrences evaluate directly in `sel.Program` as the float64 referee and compile through [slice](slice.md) with zero model-specific hints
- any unknown appearing in an unsupported operator, power `!= 2`, non-quadratic self-product, transposed matrix-argument adjoint, or unknown-dependent `xent` label raises `slice.Refuse` naming the term and is never silently omitted
