# schedule

multi-clock planner and symbolic checker that maps a lowered op graph onto a fixed count of shared arithmetic units, ROMs, and block-ram memories.

## state

- `Plan`: shared multiplier-accumulator lane count, restoring divider count, optional square-root unit, optional `top` pick unit, optional constant-table ROM, deduplicated weight ROM, intermediate value memory depth (128 to 4,096 words), optional persistent state table metadata, and per-clock microcode control rows

## capabilities

- schedule `+`, `-`, `*`, `neg`, `relu`, `step`, `floor`, `zgate`, clamped `exp`, `div`, `sqrt`, `rom` constant-table reads, and `top` argmax chains onto `N` multiply-accumulate lanes and `M` 1-bit-per-clock dividers
- evaluate three candidate list-scheduling heuristics with earliest-clock tightening and keep the shortest schedule
- reuse intermediate value memory words after their last reader finishes, placing sequential sum/pick operands in neighboring addresses and deduplicating repeated weight runs into a weight ROM
- keep a single learned matrix recurrence in block-ram memory (`"tables": [name]`) when every write updates one column via `onehot`, every read fetches one column via `onehot`, the table starts at zero, and no table entry is exposed directly as a top-level port [partial: at most one state table per scheduled build; non-zero initial state tables, multi-column writes, and large unscheduled constant tables in block-ram ROM are refused by name]
- replay the emitted microcode ROM over canonical symbolic forms (`schedule.check`) to verify algebraic equality against the unrolled op graph without an external solver
- compress repeated matrix-vector and elementwise microcode rows into hardware counted loops so large models fit in FPGA block RAM [not-implemented: microcode emits one flat ROM row per clock (`docs/storyteller.md` step 4b), limiting scheduled builds to models whose row stream fits block RAM and whose live values stay within 4,096 words]
- express autoregressive k/v cached decoding as a sidecar schedule over an unchanged `.sel` transformer [not-implemented: unit sharing is the only implemented schedule execution technique (`THESIS.md` T6)]

## interfaces

exposes:
- `schedule.plan(design, spec)` - build a multi-clock `Plan` from a lowered `Design` and sidecar `"schedule"` dict
- `schedule.check(plan)` - verify symbolically that executing `plan.rows` reproduces every register and table update of `design`
- `schedule.clock(...)` - step one clock of the scheduled machine over integer or symbolic arithmetic

depends on:
- op graph and Q-format primitives from [slice](slice.md)

## invariants

- schedule timing is fixed at compile time and never depends on runtime input values
- all architectural state registers update simultaneously on `done`, so one `start`-to-`done` transaction equals one unrolled sel step
- every table fetch in a step completes before any table store in that step writes to block RAM
- combining `"schedule"` with `"pipeline"` or `"interleave"`, requesting unit counts below 1, exceeding 4,096 simultaneously live intermediate values, or scheduling `sin`, `log`, `expf`, or `rngstep` ops is refused by name
