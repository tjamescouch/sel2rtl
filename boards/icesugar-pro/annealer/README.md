# Spin-glass annealer on the iCESugar-Pro

The 4 x 4 Ising spin-glass annealer compiled by `sel2rtl` from
[`examples/annealer/annealer.sel`](../../../examples/annealer/annealer.sel)
(`out/annealer/rtl/annealer4.v`), wrapped behind the iCELink 115200 8N1 UART on
the Muse Lab iCESugar-Pro (ECP5 LFE5U-25F, CABGA256). Zero hand-written annealer
core Verilog: every RNG step, checkerboard heat-bath threshold comparison, and
1-bit spin register comes straight from `annealer.sel`.

![Live ECP5 LFE5U-25F silicon capture cooling from E = +2 to the exact ground state E = -22 across 257 clocks in owaveform](silicon_waveform.png)

**[Open Live Silicon Capture (`silicon_capture.vcd`) in owaveform →](https://tjamescouch.github.io/owaveform/?vcd=https://raw.githubusercontent.com/tjamescouch/sel2rtl/main/boards/icesugar-pro/annealer/silicon_capture.vcd)**

## Autonomous Desk Mode + UART Protocol (115200 8N1)

- **Autonomous boot / button (`L14`)**: Immediately after bitstream load (or
  whenever onboard button `L14` is pressed), the FPGA runs a 257-step cooling
  sweep (`ini=1` at step 0, then 16 temperature levels x 8 sweeps x 2
  checkerboard half-steps) paced visibly over ~0.27 s so the onboard RGB LED
  transitions from **Blue** (annealing hot -> cold) to **Solid Green** (exact
  ground state `-22` reached).
- **Host -> FPGA (1 byte)**:
  - `'A'` (`0x41`): reset `annealer4` to deterministic `seed = 7` and execute
    the exact 257-step cooling sweep from `examples/annealer/check.py rtl`,
    streaming every step back over UART.
  - `'N'` (`0x4E`): continue from the live hardware RNG state for an
    independent 257-step cooling sweep.
  - `'R'` (`0x52`): replay the most recently recorded 257-step trajectory from
    on-chip snapshot memory.
- **FPGA -> Host (771 bytes = 257 steps x 3 bytes)**:
  - `{spins[7:0], spins[15:8], signed_energy[7:0]}` at every step `0..256`
    (~67 ms over 115200 8N1).

## Verify, Build, Flash, and Talk

```sh
make sim                     # bit-exact check in Icarus + owaveform vs model.py
make bit                     # yosys -> nextpnr-ecp5 -> ecppack => annealer.bit
make prog                    # cp annealer.bit /Volumes/iCELink/
python3 talk.py              # live 4x4 spin cooling + writes silicon_capture.vcd
python3 talk.py --next       # fresh RNG run ('N')
```

## Placed-and-routed utilization & silicon verification (ECP5 LFE5U-25F-6BG256C)

| Resource | Used | Available | Share |
|---|---|---|---|
| `TRELLIS_COMB` | 4,459 (2,819 logic + 362 carry + 1,188 dist-RAM) | 24,288 | 18% |
| `TRELLIS_FF` | 424 | 24,288 | 1% |
| `MULT18X18D` | 0 | 28 | 0% |
| `DP16KD` | 0 | 56 | 0% |
| Placed & routed `Fmax` | **76.87 MHz** (board runs at 25.00 MHz, +207% margin) | | |

[`silicon_capture.vcd`](silicon_capture.vcd) is the live 257-step cooling trace captured over
115200 8N1 UART (`/dev/cu.usbmodem8402`) from an iCESugar-Pro (`LFE5U-25F`, iCELink HIC
`97969908`): all 257 steps (every 16-spin bitmask and Ising energy from `+2` down to the exact
ground state `-22`) match `examples/annealer/model.py` bit-for-bit.
