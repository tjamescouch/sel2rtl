# formal

infinite-horizon no-overflow prover that checks inductively whether any wire or next-state register in a lowered op graph can leave its Q-format word.

## state

- stream input intervals (`formal.bounds`), optional user-supplied register invariant boxes (`formal.invariant`), and optional helper-function range promises (`formal.assume`) quantized to integer ticks
- propagated per-register fixpoint intervals and solver induction obligations

## capabilities

- reject ill-posed contracts up front when any declared bound, invariant, register base case, or graph constant lies outside `[-2^(width-1), 2^(width-1) - 1]` or has `lo > hi`
- propagate exact integer intervals across the op graph (recognizing two-way `select` hulls and non-negative squares `x * x`) to find an inductive per-register invariant box and bit headroom
- prove 1-tick and 2-tick inductive invariance in exact integer arithmetic (encoding rounded fixed-point products `(a * b + 2^(f-1)) >> f` via linear floor-division inequalities when one factor is constant)
- bound `div` quotients when the divisor interval stays strictly on one side of zero, `sqrt` when the argument is proved non-negative, `log` when proved positive, and `expf` when proved within the word's range [partial: signal division whose divisor interval crosses zero, unconstrained `sgd` learner weights, and unbounded integrators cannot be bounded inductively and return `refused` or `not proved` naming the offending register]
- check `formal.assume` helper range promises empirically against every sample of the build's own data before accepting a conditional proof
- replay every solver model in exact Python integers to filter spurious abstractions of `sin`, `exp`, `log`, `sqrt`, and `div`, and search from reset for a concrete overflow trace when induction fails

## interfaces

exposes:
- `formal.prove(sel_path, sidecar, constants=None, data_example=None)` - return a structured proof report with `status` in `{"proved", "not-proved", "refused", "unknown", "no-contract"}` and `headroom_bits` or counterexample details
- `formal.left_assumed(design, bounds_q, iv, stream_vals)` - verify sample streams never violate `formal.assume` ranges

depends on:
- lowered `Design` and Q-format helpers from [slice](slice.md)
- `z3` Python solver API

## invariants

- a `proved` verdict guarantees zero two's-complement wrap on every intermediate wire and register for streams of arbitrary length within `formal.bounds` (subject to any explicitly reported `formal.assume` ranges)
- solver timeouts or unconfirmed abstract counterexamples are reported as `unknown`, never as `proved` and never as confirmed counterexamples
