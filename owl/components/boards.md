# boards

fpga board wrappers, serial framing harnesses, place-and-route clock-floor checks, and physical silicon verification targets for slice-compiled cores.

## state

- Muse Lab iCESugar-Pro (`LFE5U-25F-6BG256C`) board wrappers (`boards/icesugar-pro/`), pin constraints (`icesugar-pro.lpf`), generated UART testbenches, `.bit` bitstreams, and live silicon VCD captures
- multi-seed `yosys synth_ecp5` + `nextpnr-ecp5` timing and cell-utilization reports (`out/<name>_report.json` under `"fpga"` and `"fpga_logic"`)

## capabilities

- wrap the 4x4 Ising spin-glass annealer (`annealer4` compiled from `examples/annealer/annealer.sel`, zero DSPs, `4,459` `TRELLIS_COMB` = 18%, `424` FFs, `76.87 MHz` placed-and-routed `Fmax`) on physical iCESugar-Pro `LFE5U-25F` silicon with autonomous boot/button cooling (`L14` -> RGB LED blue-to-green at ground state `-22`) and 115200-8N1 UART commands (`'A'`, `'N'`, `'R'`), matching `examples/annealer/model.py` bit-for-bit across all 257 cooling steps (`boards/icesugar-pro/annealer/silicon_capture.vcd`) [partial: area, `Fmax`, and the silicon capture are recorded results; CI checks the core but runs neither `make sim` nor `make bit` for this wrapper]
- wrap the scheduled `block4_s` transformer block (`block4.sel`, `6` `MULT18X18D`, `20` `DP16KD`, `55.44 MHz` placed-and-routed `Fmax` at 25 MHz board clock, 632 clocks/inference) behind a 115200-8N1 UART protocol accepting 64 bytes (16 Q7.13 words) and returning 16 logit bytes [partial: bitstream builds and passes dual-simulator UART checks on every CI push, while live physical board UART round-trip capture for `block4_s` and on-chip continual learners remains open under `THESIS.md` T7]
- wrap the unrolled `dispatch14`, `lmp5`, and `lmp14` power-grid price solvers behind a 10 MHz ECP5 `EHXPLLL` clock (`synth_ecp5 -nodsp`, placed-and-routed `Fmax` 13.90 MHz for `lmp14`, 14.82 for `lmp5`, 28.04 for `dispatch14`; a bitstream under 11.5 MHz is refused) and UART `d0 n0 d1 n1` load-step protocol [partial: placed-and-routed and verified bit-exact in Icarus and `owaveform`; physical board price capture has not been recorded yet]
- measure register-to-register `nextpnr-ecp5` median `Fmax` across 3 placement seeds on both `LFE5U-25F-6` and `LFE5U-85F-8` for 22 slice and grid builds (`src/example_fmax.py`), holding each floor on the 25F or, for the five that do not fit it (`lms4`, `lms4_p`, `dcflow5`, `lmp5`, `lmp14`), on the 85F, failing CI if any build drops below its committed MHz floor or if retimed pipelines fail to reach 2x unpipelined `Fmax` on the 85F
- enforce per-build `nextpnr-ecp5` LUT, flip-flop, `DP16KD` block-RAM, and `MULT18X18D` utilization ceilings alongside `Fmax` floors across board and annealer builds in CI [partial: `src/example_fmax.py` holds both on the 22 core builds, and on the three price builds without multiplier blocks: blocks exactly, LUTs and flip-flops within 10%; `annealer4` and the board wrappers have no ceilings, and `annealer4` has no floor]
- target the Great Scott Gadgets **Cynthion** (`LFE5U` + `480 Mbps` High-Speed USB 2.0 ULPI stream + `64 Mbit` HyperRAM) board for high-throughput host-to-FPGA tensor streaming and external weight/trace buffering [not-implemented: only the 115200-baud UART iCESugar-Pro `LFE5U-25F` board target is implemented]
- run a slice-compiled learner through an open ASIC flow (LibreLane on an open PDK) with clean DRC/LVS, bit-exact gate-level simulation, and macro-backed SRAMs [not-implemented: open roadmap item `THESIS.md` T8]
- benchmark area, `Fmax`, and formal verification coverage head-to-head against an existing neural-network hardware compiler on the same model [not-implemented: open roadmap item `THESIS.md` T9]

## interfaces

exposes:
- `boards/icesugar-pro/Makefile` (`make sim`, `make bit`, `make prog`) and `talk.py`
- `boards/icesugar-pro/prices/Makefile` (`make sim`, `make bit`, `make prog CORE=<name>`) and `talk.py`
- `boards/icesugar-pro/annealer/Makefile` (`make sim`, `make bit`, `make prog`) and `talk.py`
- `python3 src/example_fmax.py [--quick] [--group G]`

depends on:
- compiled cores (`out/block4_s.v`, `out/dispatch14.v`, `out/lmp5.v`, `out/lmp14.v`, `out/annealer/rtl/annealer4.v`) from [slice](slice.md)
- `iverilog`/`vvp`, `@owaveform/kernel`, `yosys`, `nextpnr-ecp5`, and `ecppack`

## invariants

- board wrapper `.v` files implement only pin framing, PLL clocking, VCD capture framing, and transport; they define zero model datapath logic and are explicitly enumerated in `HARNESSES` in `src/check_closed.py`
- board testbenches derive stimulus and expected response bytes directly from the fresh integer reference run of the compiled `.sel` model
