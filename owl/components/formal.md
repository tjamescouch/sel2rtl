# formal

infinite-horizon `z3` inductive no-overflow prover checking whether any wire or next-state register in a lowered op graph can wrap outside its signed Q-format word.

## state

- quantized stream input intervals (`formal.bounds`), optional user register invariant boxes (`formal.invariant`), and empirically checked helper range assumptions (`formal.assume`)
- propagated per-register fixpoint intervals, bit headroom, and 1-tick / 2-tick SMT induction obligations

## capabilities

- reject ill-posed contracts immediately when any bound, invariant, base value, or constant falls outside `[-2^(width-1), 2^(width-1) - 1]` or has `lo > hi`
- propagate exact integer intervals across the op graph (recognizing two-way `select` hulls and non-negative squares `x * x`) to derive inductive invariant boxes and bit headroom
- try in order and stop at the first answer: intervals to a fixpoint (at most 256 rounds, no solver), 1-tick induction, a 400-step search from reset for an overflow, 2-tick induction
- prove 1-tick and 2-tick inductive invariance in exact integer arithmetic, 10 s per `z3` question, encoding half-up rounded constant products `(a * b + 2^(f-1)) >> f` via exact floor-division inequalities
- bound `div` quotients whose divisor interval stays strictly away from zero, `sqrt` on proved non-negative inputs, `log` on proved positive inputs, and `expf` within word range [partial: zero-crossing signal divisors, unconstrained `sgd` weights, and unbounded integrators cannot be bounded inductively and return `unprovable` naming the wire or register]
- check `formal.assume` range promises against every sample in the build's input streams before accepting a conditional proof
- replay candidate `z3` counterexamples in exact Python integers to discard spurious abstractions and search from reset for a concrete overflow trace when induction fails

## interfaces

exposes:
- `formal.prove(sel_path, sidecar, consts, data_example=None)` -> report with `status` in `{"proved", "unprovable", "refused", "unknown", "no-contract"}`; `refused` means the contract itself is ill-posed or the build's samples break it
- `formal.left_assumed(design, bounds_q, iv, stream_vals)`

depends on:
- lowered `Design` and Q-format arithmetic from [slice](slice.md)
- `z3` Python solver API

## invariants

- a `proved` verdict guarantees zero two's-complement wrap on every wire and register over arbitrary-length streams within `formal.bounds` (conditioned on any explicitly listed `formal.assume` intervals)
- solver timeouts or unconfirmed abstract models return `unknown`, never `proved`
