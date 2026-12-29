# boards

fpga board wrappers, UART framing harnesses, synthesis Makefiles, and host talk scripts for running slice-compiled cores on Lattice ECP5 hardware.

## state

- board top-level verilog wrappers (`top.v`, `uart.v`, `prices.v`, `pll.v`), pin constraints (`icesugar-pro.lpf`), generated straight-line serial testbenches, and ECP5 `.bit` bitstreams

## capabilities

- wrap the scheduled `block4_s` transformer block (`6` `MULT18X18D`, `20` `DP16KD`, ~55 MHz fmax, 25 MHz board clock) behind a 115200-8N1 UART state machine accepting 64 input bytes (16 little-endian Q7.13 words) and returning 16 output logit bytes
- wrap the unrolled `dispatch14`, `lmp5`, and `lmp14` power-grid price solvers behind a 10 MHz ECP5 `EHXPLLL` clock and UART command protocol (`d0 n0 d1 n1` in, settled bus prices out)
- verify the full UART serial byte protocol bit-for-bit against the Python integer reference in both Icarus Verilog and the `owaveform` simulation kernel (`make sim`)
- synthesize, place-and-route, and pack LFE5U-25F bitstreams via `yosys`, `nextpnr-ecp5`, and `ecppack` (`make bit`), enforcing register-to-register fmax floors across multiple placement seeds (`src/example_fmax.py`)
- verify round-trip inference, on-chip continual learning checksums, and JTAG trace capture on a physical iCESugar-Pro board [not-implemented: designs are placed-and-routed and verified in two independent simulators, and `talk.py` is written, but no packets or checksums have been run on physical ECP5 hardware yet (`THESIS.md` T7)]
- take a slice-compiled learner through an open ASIC flow (LibreLane on an open PDK) with clean DRC/LVS, gate-level netlist simulation, and macro-backed memories [not-implemented: open roadmap item `THESIS.md` T8]
- benchmark area, fmax, and verification coverage side-by-side against an existing neural-network hardware flow on the same model [not-implemented: open roadmap item `THESIS.md` T9]

## interfaces

exposes:
- `boards/icesugar-pro/Makefile` (`make sim`, `make bit`, `make prog`) and `talk.py`
- `boards/icesugar-pro/prices/Makefile` (`make sim`, `make bit`, `make prog CORE=<name>`) and `talk.py`

depends on:
- compiled verilog cores (`out/block4_s.v`, `out/dispatch14.v`, `out/lmp5.v`, `out/lmp14.v`) from [slice](slice.md)
- `iverilog`/`vvp`, `@owaveform/kernel`, `yosys`, `nextpnr-ecp5`, and `ecppack`

## invariants

- board wrapper `.v` files implement only pin framing, clocking, and UART transport; they define no model datapath and are explicitly enumerated in `HARNESSES` in `src/check_closed.py`
- board testbenches derive their stimulus and expected bytes from the fresh integer reference artifact of the current solve rather than hardcoded weights
