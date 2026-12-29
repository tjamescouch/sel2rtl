# cli

command-line interface and URL-fragment linker for drafting sidecars, compiling and proving designs, and verifying external verilog modules against a sel golden reference.

## state

- input `.sel` program file, JSON sidecar file, and `.json` or `.npz` sample stream file
- output directory (`out/` by default) holding generated verilog, testbenches, `.hex` stimulus/expected vectors, `.npz` traces, and JSON reports

## capabilities

- `sel2rtl init`: inspect a `.sel` recurrence function and sample data file, solve any bound scalar/array selection once, search candidate Q-formats within `--width` (default 18 bits) for the finest fraction whose no-overflow proof succeeds (or leave 1 spare bit when unprovable), and write a draft `.json` sidecar [partial: does not draft `"schedule"`, `"pipeline"`, `"interleave"`, `"map"`, or `"eval"` sidecars, functions returning composite expressions rather than a register name, or selections whose unknown is a solved function]
- `sel2rtl build`: compile `.sel` + sidecar via [slice](slice.md), simulate in Icarus Verilog when installed, run [formal](formal.md) and [equiv](equiv.md) proofs when `--prove` is passed (skipping proofs when a solved function is baked in), and optionally print a compressed `#src=` browser waveform URL (`--link`)
- `sel2rtl golden`: compile a `.sel` program as the integer reference, emit a testbench (`<name>_golden_tb.v`) and `$readmemh` `.hex` vectors, and simulate an external hand-written verilog module (`--dut`, `--top`) checking port outputs within `--tolerance` LSB and `--latency` clocks [partial: rejects sidecars with `"schedule"` and builds baking in a solved function]
- compress verilog and testbench sources using UTF-16 `lz-string` URI encoding (`link.py`) into a client-side `#src=` fragment for hosted `owaveform` (refusing URLs longer than 200,000 characters)
- enforce honest external-tool accounting (`tools.py`): record missing tools (`iverilog`, `vvp`, `yosys`) as `not checked` locally, fail immediately when `CI` or `SEL2RTL_REQUIRE_TOOLS` is set, and exit with status `3` under `--strict` if any requested check did not pass or prove

## interfaces

exposes:
- `sel2rtl init <program.sel> --data <file> [--function NAME] [--const K=V] [--width BITS] [--name NAME] [--sidecar FILE] [--force]`
- `sel2rtl build <program.sel> [--sidecar FILE] [--data FILE] [--out DIR] [--prove] [--strict] [--link]`
- `sel2rtl golden <program.sel> --dut FILE... --top MODULE [--port NAME=PORT] [--clk PORT] [--rst PORT] [--en PORT] [--rst-active-low] [--check REGS] [--tolerance LSB] [--latency CLOCKS] [--out DIR] [--strict] [--link]`
- `link.link(sources)` - return hosted `owaveform` URL with compressed sources in the `#src=` fragment

depends on:
- [slice](slice.md), [formal](formal.md), [equiv](equiv.md), and [schedule](schedule.md)
- optional `iverilog`/`vvp` and `yosys` executables on `PATH`

## invariants

- exit code is `0` when the build or golden check succeeds (even if optional external tools are absent without `--strict`), `1` when compilation is refused or any executed check fails, and `3` under `--strict` when any requested simulation or proof was `not checked`, `not proved`, or `unknown`
- `--link` never transmits verilog sources over HTTP; sources live exclusively after `#src=` in the URL fragment
