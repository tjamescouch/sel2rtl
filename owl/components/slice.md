# slice

closed compiler that lowers `.sel` syntax trees and sidecar contracts into fixed-point op graphs, exact integer reference traces, synthesizable verilog modules, and self-checking testbenches.

## state

- lowered `Design`: signed word width, fractional bit count, flat input streams, delay-line depths, baked software witnesses, and per-register next-state op graphs with reset values
- emitted artifacts: `<name>.v`, `<name>_tb.v`, `<name>_report.json`, and `<name>_traces.npz`

## capabilities

- lower scalar, vector, and matrix recurrences (`r[t] = ... r[t-1] ...`) into clocked registers and combinational fixed-point datapaths
- lower parallel positional maps (`y[i] = ...`), module pipelines (`>>`, `**`, `&`, `par`), single-position map readouts, and maps invoked inside recurrences
- solve software selections declared in a sidecar `solve` block via `sel.Program` and bake solved parameters into hardware constants
- lower streamed or constant `.sel` expressions (`eval` mode) directly to fixed-point outputs
- lower arithmetic, comparisons, `relu`, `clip`/`min`/`max`/`abs`, rounded-to-nearest restoring `sqrt`, zero-guarded truncating division, `onehot` table reads (`rom`), `top` argmax chains, `xorshift32` deterministic random streams (`rng`, `rngstep`, `rngunit`), `sin` (1024-entry LUT), `exp` (4097-entry LUT over `[-16, 0]`), `expf`, and `log` (2048-entry mantissa LUT)
- stream multi-cycle BRAM-pipelined weights and activations for `> 30K`-parameter `.sel` transformers directly through `slice.py` without flat combinational unrolling or per-clock flat microcode blowup [not-implemented: large weight matrices in `slice.py` unroll combinationally or emit one flat microcode row per clock, leaving downstream >30K-parameter transformers such as `babytalk`'s `gen_lm.py` on its downstream burn-down list]
- compile top-level recurrence and map functions across `sel`'s 96-file examples corpus [partial: 7 of 21 recurrence/map functions compile unmodified (`transformer.sel|attn`, `stories.sel|attn`, `modern.sel|modern`, `rosetta.sel|head`, `router.sel|route`, `router.sel|pool`, `router.sel|dense`); the other 14 refuse by name for non-constant base cases, same-step helpers, deep state lags, unindexed definitions, 3-index recurrences, unknown names, undetermined index ranges, or mismatched base-case shapes]
- compile `sel`'s 108-program conformance suite (language 3) in 48-bit words with 24 fraction bits, within the suite's tolerance or `1e-2`, whichever is looser [partial: 191 of 206 expected values build, match, and run bit-exact in Icarus; the other 15 are valid but outside the subset and are refused by name, beside the 18 refusals the suite asks for, pinned in `src/conformance_expected.json`]
- narrow registers proved inductively to hold only `{0, 1}` (such as Ising spins) to 1-bit flip-flops in unrolled builds whose word can hold `1.0`, keeping word-wide output ports and naming each in the report's `one_bit_registers`
- narrow combinational wires with `<= 16` reachable values to minimal bit widths and join `select` branches with bitwise OR only where exactly one is proved open
- gate all state updates behind a synchronous `en` input when `"enable": true` is set
- retime feed-forward multiply chains into multi-stage pipelines (`pipeline`) and rewrite feedback loops for C-slow stream interleaving (`interleave`) [partial: `pipeline` and `interleave` are mutually exclusive with `eval`, `rngstep`, `schedule`, and each other]
- emit multi-clock scheduled Verilog with `start`/`done` handshaking when a [schedule](schedule.md) plan is attached
- shadow every hardware register against unquantized float64 graph evaluation and `sel.Program`, recording stall clocks and per-quarter drift

## interfaces

exposes:
- `slice.build(sel_path, sidecar, out_dir, data)` -> build report dict
- `slice.read_design(src, sidecar)` / `slice.read_function(...)` -> `Design`
- `slice.reference_run(design, stream_vals, steps)` / `slice.float_run(design, stream_vals, steps)`
- `slice.emit_verilog(design)` / `slice.emit_scheduled(plan)`
- `slice.emit_tb(...)` / `slice.emit_golden_tb(...)`
- `slice.Refuse` - explicit compilation or contract refusal exception

depends on:
- `sel` parser, AST nodes, prelude, and float64 `sel.Program`
- [schedule](schedule.md) when `"schedule"` is configured

## invariants

- `src/sel2rtl/slice.py` is the sole file in the repository permitted to emit design Verilog modules
- fixed-point products `(a * b + 2^(f-1)) >> f` round half-up before wrapping to `width` bits; division `(a << f) / b` truncates toward zero and returns `0` when `b == 0`
- any constant, base case, LUT value, or input sample with quantized magnitude `>= 2^(width - 1)`, or any register exceeding `float_check.max_error`, refuses the build before writing `.v` output [partial: drift from the float64 graph is checked first; drift from `sel.Program` is checked after `<name>.v` and `<name>_tb.v` are written, so that refusal leaves both on disk]
- builds reading `k` steps of stream history require the final `k` stream samples to be zero so cyclic `.sel` indexing agrees with zero-reset hardware delay lines
- state lags deeper than `t-1` are refused with the explicit auxiliary-register rewrite (`p[t] = r[t-1]`)
