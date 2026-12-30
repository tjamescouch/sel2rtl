# schedule

multi-clock resource planner and symbolic checker mapping a lowered op graph onto shared arithmetic units, weight/constant ROMs, and block-ram state tables.

## state

- `Plan`: shared MAC lane count, restoring 1-bit-per-clock divider count, optional restoring `sqrt` unit, optional `top` argmax unit, constant-table ROM, deduplicated weight ROM, intermediate scratch RAM (128 to 4,096 words), optional persistent block-RAM state table, and per-clock microcode rows

## capabilities

- schedule `+`, `-`, `*`, `neg`, `relu`, `step`, `floor`, `zgate`, clamped `exp`, `div`, `sqrt`, `rom` reads, and `top` argmax reductions across `N` MAC lanes and `M` dividers
- evaluate three list-scheduling heuristics with earliest-clock tightening and keep the shortest schedule
- recycle dead intermediate scratch-RAM slots and deduplicate repeated weight runs into a weight ROM
- store a learned matrix recurrence in block RAM (`"tables": [name]`) when zero-initialized, read and written one column per step via `onehot`, and not exposed directly as a top-level port [partial: supports at most one state table per scheduled build; non-zero initial state tables, multi-column writes, and naming a table the recurrence never writes are refused by name]
- replay emitted microcode symbolically (`schedule.check`) to verify algebraic identity with the unrolled op graph without an external solver
- fold repeated matrix-vector and elementwise microcode rows into hardware counted BRAM-streaming loops for `> 30K`-parameter transformers [not-implemented: microcode emits one flat ROM row per clock and caps simultaneously live scratch values at 4,096 words]
- express autoregressive `K`/`V`-cached transformer decoding purely as a sidecar schedule over an unchanged `.sel` model [not-implemented: arithmetic unit sharing is the only implemented schedule transformation (`THESIS.md` T6)]

## interfaces

exposes:
- `schedule.plan(design, spec)` -> `Plan`
- `schedule.check(plan)` - symbolic algebraic equivalence check
- `schedule.clock(...)` - single-clock integer or symbolic step

depends on:
- op graph and Q-format primitives from [slice](slice.md)

## invariants

- schedule cycle count is fixed at compile time and independent of runtime data values: microcode rows plus 2; one division takes `width + frac` clocks and one square root `(width + frac) // 2`
- all architectural state registers commit together on `done`, making one `start`-to-`done` transaction bit-identical to one unrolled `.sel` step
- all block-RAM table reads in a step complete before any table write in that step commits
- combining `"schedule"` with `"pipeline"` or `"interleave"`, unit counts `< 1`, `> 4,096` live scratch words, or scheduling `sin`, `log`, `expf`, or `rngstep` ops is refused by name
