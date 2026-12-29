# A spin-glass annealer

<!-- Origin: written by Claude Opus 5.6, 2026-12-28. -->

Written once in sel and built to Verilog by sel2rtl. No Verilog here is written by hand.

![A 4 x 4 grid cooling, in owaveform: the energy falls from 2 to -22 while sixteen spins settle](waveform.png)

*The 4 x 4 build in [owaveform](https://github.com/tjamescouch/owaveform). `chance` is the
temperature, falling. `energy` goes from 2 to -22, the exact optimum for this problem. The spins
that still flip at the end cost nothing to flip.*

A 16 x 16 grid of spins, each up or down, wrapped at the edges. Every pair of
neighbours either wants to agree (+1) or to differ (-1), and not all of them can
be satisfied. [`annealer.sel`](annealer.sel) looks for the arrangement that
satisfies the most: it starts hot and cools, and the best of many runs is kept.

It should suit an FPGA. Spins of one checkerboard colour do not touch, so half the
grid can update at once, and a spin only counts four neighbours and compares a
16-bit random number with a threshold.

## What is built

| Grid | Word | Checked |
|---|---|---|
| 4 x 4 | 20 bits | every spin at each of 257 clocks, and proved for every state and input |
| 6 x 6 | 24 bits | every spin at each of 65 clocks |
| 16 x 16 | | runs in sel and is checked there; its hardware is not checked here |

One clock updates every spin of one colour. The random numbers are sel's own `rng`,
the same bits in sel, sel2metal and here.

The start, from reset:

![The first clocks: reset, the random words, and the first flips](waveform-start.png)

`check.py view` writes `out/annealer/annealer4.owave.json`. In owaveform, choose Open, then Files,
to get these pictures live.

## Run it

```sh
python3 examples/annealer/check.py          # everything
python3 examples/annealer/check.py rtl      # one part: sel, rtl, synth, view, physics, ground
python3 examples/annealer/check.py exact    # recompute the exact answers
```

| Part | Check |
|---|---|
| `sel` | `annealer.sel` equals `model.py`, an integer model, on every spin at every step, at 4 x 4, 6 x 6 and 16 x 16; four planted bugs are caught |
| `rtl` | sel2rtl's build equals `model.py` on every spin at every clock, and Icarus agrees bit for bit; four bugs planted in the Verilog are caught; z3 proves the 4 x 4 Verilog is the compiled program |
| `synth` | owaveform maps the 4 x 4 grid to ECP5 cells, and Yosys, which shares no code with it, proves that netlist equal to the source; one inverted LUT is caught |
| `view` | the energies in the picture equal the model's at every clock |
| `physics` | the model's mean energies on a 4 x 4 grid match a sum over all 65,536 states, and a slightly wrong temperature is caught |
| `ground` | on 24 random problems, the model's best energy equals the exact optimum in `instances.json` |

`exact.c` finds each optimum by a transfer over all 65,536 states of a row, once
for each starting row. It is a separate method from the annealer, and on 4 x 4 it
is held to a sum over all states.

## What it costs

sel2rtl proves that a spin only ever holds 0 or 1 and keeps it as one bit. It also works out which
values each wire can hold, and builds a vote count (0 to 4) on 3 bits and a yes or no on 1, not on a
20-bit word. The 4 x 4 grid, on ECP5 cells, before place and route, as each was added:

| Mapper | | LUTs | Carry cells | Flops |
|---|---|---|---|---|
| Yosys | whole words | 4,948 | 1,084 | 576 |
| Yosys | one-bit spins | 2,256 | 443 | 272 |
| Yosys | and narrow wires | 1,499 | 160 | 272 |
| owaveform | whole words | 15,821 | | 320 |
| owaveform | one-bit spins | 14,435 | | 272 |
| owaveform | and narrow wires | 10,724 | | 272 |

Of the 272 flops, 256 are the eight random generators and 16 are the spins. owaveform's netlist is
proved equal to its source each time: its count is a gap in its mapping, not a different circuit.

The last step is two changes. Narrow wires alone leave 2,245 LUTs and 320 carry cells. The rest was in
`select`, which added its two branches though only one is ever not 0: where the values prove that,
they are now joined by an OR.

owaveform needed 28,133 LUTs until it learned to [drop registers that never change](https://github.com/tjamescouch/owaveform/pull/69), a gap this example found.

## How large a grid fits a 25F

An estimate from Yosys's counts. Nothing here was placed and routed. A 25F has 24,288 LUTs, and a
carry cell takes the place of two.

| Grid | Word | LUTs | Carry cells | Flops | Share of a 25F |
|---|---|---|---|---|---|
| 4 x 4 | 20 bits | 2,256 to 1,499 | 443 to 160 | 272 | 13% to 7% |
| 6 x 6 | 24 bits | 6,021 to 4,039 | 1,250 to 448 | 612 | 35% to 20% |
| 8 x 8 | 22 bits | 9,076 to 6,715 | 2,126 to 718 | 1,088 | 55% to 34% |
| 10 x 10 | 23 bits | 16,600 to 9,695 | 3,503 to 1,216 | 1,700 | 97% to 50% |
| 12 x 12 | 24 bits | 19,862 to 15,966 | 5,022 to 1,744 | 2,448 | 123% to 80% |
| 14 x 14 | 24 bits | 21,722 | 2,368 | 3,332 | 109% |

Each pair is before and after narrow wires; the flops did not change.

**10 x 10 is the largest that should fit**, at half the part; before, it was 8 x 8. 12 x 12 fits by
count, at 80%, but that leaves little for a way to load a problem and read an answer, and whether it
routes is not known. 14 x 14 does not fit. 16 x 16 needs 29,584 LUTs and 3,359 carry cells, one and a
half times the part.

What is left is mostly real work on whole words: each spin picks its chance from `q2`, `q4` and a
half, which are inputs and may be any word, and compares it with a 16-bit random number. That
comparison is all 160 of the carry cells left at 4 x 4, ten a spin.

The counts are `synth_ecp5` in Yosys 0.72, on the grid alone, with no pins. Only 4 x 4 and 6 x 6 are
simulated here; the larger ones were built to be counted.

## What is not claimed

- **Placed, routed, and run on silicon at 4 x 4** on the iCESugar-Pro (`LFE5U-25F-6BG256C`:
  4,459 `TRELLIS_COMB` = 18%, 424 FFs, 76.87 MHz `Fmax`, all 257 cooling steps bit-exact over
  115200 8N1 UART in [`boards/icesugar-pro/annealer/`](../../boards/icesugar-pro/annealer/README.md) — **[Open Live Silicon Capture (`silicon_capture.vcd`) in owaveform →](https://tjamescouch.github.io/owaveform/?vcd=https://raw.githubusercontent.com/tjamescouch/sel2rtl/main/boards/icesugar-pro/annealer/silicon_capture.vcd)**);
  larger grids above were built to be counted, not placed and routed.
- **Grid problems only**, with couplings of +1 or -1. Max-Cut on a general graph or
  a Sherrington-Kirkpatrick glass needs every spin to see every other.
- **No speed-up over a CPU.** At this size `exact.c` finds and proves the optimum in
  seconds.
