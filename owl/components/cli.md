# cli

command-line driver and URL-fragment waveform linker for drafting sidecars, compiling and proving verilog, and checking external golden modules.

## state

- input `.sel` source path, JSON sidecar path, and `.json` or `.npz` stream archive
- output directory (`out/` default) containing `<name>.v`, `<name>_tb.v`, `.hex` vectors, `<name>_traces.npz`, and JSON reports

## capabilities

- `sel2rtl init`: inspect a `.sel` recurrence and sample stream file, solve bound scalar/array selections once, try up to six fractions within `--width` (4 to 64 bits, default 18), finest that holds the data first, and keep the first whose no-overflow proof closes (or leave 1 spare bit when none does), set `max_error` to twice the measured error, and write a draft JSON sidecar [partial: does not draft `"schedule"`, `"pipeline"`, `"interleave"`, `"map"`, or `"eval"` sidecars, composite return expressions, or function-space unknowns]
- `sel2rtl build`: compile `.sel` + sidecar via [slice](slice.md), simulate in Icarus Verilog when present, run [formal](formal.md) and [equiv](equiv.md) proofs under `--prove`, and print a client-side `#src=` `owaveform` URL under `--link`
- `sel2rtl golden`: compile a `.sel` program as the integer golden reference, write `<name>_golden_tb.v` and `$readmemh` `.hex` vectors, and simulate external hand-written Verilog (`--dut`, `--top`) checking outputs within `--tolerance` LSB and `--latency` clocks [partial: rejects scheduled sidecars and baked function-space witnesses]
- pack Verilog and testbench text with UTF-16 `lz-string` URI compression into a `#src=` fragment for hosted `owaveform`, refusing URLs over 200,000 characters
- enforce honest external-tool accounting: record absent local tools (`iverilog`, `vvp`, `yosys`) as `not checked`, abort immediately when `CI` or `SEL2RTL_REQUIRE_TOOLS` is set [not-implemented: the command looks tools up itself and records `not checked` there too], and exit `3` under `--strict` whenever any requested check did not pass or prove

## interfaces

exposes:
- `sel2rtl init <program.sel> --data <file> [--function NAME] [--const K=V] [--width BITS] [--name NAME] [--sidecar FILE] [--force]`
- `sel2rtl build <program.sel> [--sidecar FILE] [--data FILE] [--out DIR] [--prove] [--strict] [--link]`
- `sel2rtl golden <program.sel> --dut FILE... --top MODULE [--port NAME=PORT] [--clk PORT] [--rst PORT] [--en PORT] [--rst-active-low] [--check REGS] [--tolerance LSB] [--latency CLOCKS] [--out DIR] [--strict] [--link]`
- `link.link(sources)` -> hosted `owaveform` `#src=` URL

depends on:
- [slice](slice.md), [formal](formal.md), [equiv](equiv.md), and [schedule](schedule.md)
- optional `iverilog`/`vvp` and `yosys` on `PATH`

## invariants

- exit status is `0` on build/golden pass, `1` on compilation refusal or check failure, and `3` under `--strict` when any requested simulation or proof is `not checked` (which includes an equivalence `gap`), `not proved`, `refused`, or `unknown`
- `--link` encodes all Verilog sources strictly after `#src=` in the client-side URL fragment with zero server upload
