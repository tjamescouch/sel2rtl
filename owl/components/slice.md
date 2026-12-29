# slice

closed compiler that lowers sel syntax trees and sidecar contracts into fixed-point op graphs, integer reference traces, verilog modules, and self-checking testbenches.

## state

- lowered design: word width, fractional bit count, flat input streams, delay-line lengths, compile-time constants, and per-register next-state op graphs with base values
- build artifacts: emitted design verilog (`<name>.v`), self-checking testbench (`<name>_tb.v`), structured build report (`<name>_report.json`), and scaled float/fixed trace archive (`<name>_traces.npz`)

## capabilities

- lower sel scalar, vector, and matrix recurrences (`r[t] = ... r[t-1] ...`) into clocked registers and combinational datapaths
- lower positional maps (`y[i] = ...`), module pipelines (`>>`, `**`, `&`, `par`), single-position map readouts, and maps called inside recurrences
- solve software selection targets named in a sidecar `solve` block and bake solved numeric constants into the hardware datapath
- evaluate arbitrary streamed or constant sel expressions (`eval` mode) into fixed-point hardware outputs
- lower arithmetic, comparisons, `relu`, `clip`/`min`/`max`/`abs`, rounded-to-nearest restoring `sqrt`, zero-guarded truncating signal division, `onehot` constant-table reads (`rom`), `top` argmax chains, `xorshift32` random streams (`rng`, `rngstep`, `rngunit`), `sin` (1024-entry table), `exp` (4097-entry table over `[-16, 0]`), `expf`, and `log` (2048-entry mantissa table)
- compile top-level recurrence and map functions across the 96-file sel examples corpus as written [partial: 7 of 20 functions with a recurrence or map in `sel/examples/files` compile unmodified (`transformer.sel|attn`, `stories.sel|attn`, `modern.sel|modern`, `rosetta.sel|head`, `router.sel|route`, `router.sel|pool`, `router.sel|dense`); the remaining 13 are refused by name for non-constant base cases, same-step helpers, deep state lags, unindexed definitions, or 3-index recurrences]
- compile sel's 107-program conformance suite within fixed-point tolerance [partial: 187 values build and match bit-exact in simulation; 14 valid values outside the hardware subset are refused by name alongside the 18 suite-mandated refusals, pinned in `src/conformance_expected.json`]
- narrow registers proved by induction to hold only 0 or 1 to single-bit storage in unrolled builds while keeping word-wide output ports
- narrow combinational wires with at most 16 reachable values to minimal bit widths and join mutually exclusive `select` branches with bitwise OR
- add a synchronous `en` clock-enable input when `"enable": true` is set, holding all registers and delay lines while `en` is low
- rewrite feed-forward multiplies into multi-stage pipelines (`pipeline`) and emit the retimed `.sel` program for float refereeing [partial: not supported on `eval` builds, random-stream (`rngstep`) builds, `interleave` builds, or `schedule` builds]
- rewrite feedback loops for C-slow round-robin stream interleaving (`interleave`) [partial: not supported on `eval` builds, random-stream (`rngstep`) builds, `pipeline` builds, or `schedule` builds]
- emit multi-clock scheduled verilog with `start`/`done` handshaking when a `schedule` plan is attached
- shadow every hardware register against float64 graph evaluation and sel's own `Program` evaluation, recording stall clocks and per-quarter error trends

## interfaces

exposes:
- `slice.build(sel_path, sidecar, out_dir, data)` - compile a `.sel` file and sidecar dict, run float and reference checks, write artifacts, and return the report dict
- `slice.read_design(src, sidecar)` / `slice.read_function(...)` - lower sel source into a `Design` op graph
- `slice.reference_run(design, stream_vals, steps)` - run exact two's-complement Q-format integer semantics
- `slice.float_run(design, stream_vals, steps)` - run unquantized float64 shadow semantics on the same op graph
- `slice.emit_verilog(design)` / `slice.emit_scheduled(plan)` - render synthesizable verilog-2005 source
- `slice.emit_tb(...)` / `slice.emit_golden_tb(...)` - render self-checking verilog testbenches
- `slice.Refuse` - exception raised with an explicit reason whenever an input construct or numerical contract is rejected

depends on:
- `sel` parser, AST nodes, prelude definitions, and float64 `sel.Program` evaluator
- [schedule](schedule.md) when `"schedule"` is present in the sidecar

## invariants

- `src/sel2rtl/slice.py` is the only file in the repository permitted to emit design verilog modules
- every fixed-point product `(a * b + 2^(f-1)) >> f` rounds half-up before wrapping to the word width
- signal division `(a << f) / b` truncates toward zero and evaluates to 0 when the divisor is 0
- any constant, base case, table entry, or input sample whose quantized magnitude reaches or exceeds `2^(width - 1)` refuses the build before writing verilog
- any register whose worst-case error against float64 evaluation or `sel.Program` exceeds `float_check.max_error` refuses the build before writing verilog
- builds reading stream history `k` steps back require the final `k` samples of that stream to be zero so cyclic sel indexing and zero-initialized hardware delay lines agree on every step
- deep state lags (`r[t-2]` and older) are always refused with the explicit auxiliary-register workaround (`p[t] = r[t-1]`)
