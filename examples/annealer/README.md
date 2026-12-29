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

The 4 x 4 grid, on ECP5 cells, before place and route:

| Mapper | LUTs | Flops |
|---|---|---|
| Yosys | about 5,000, and 1,100 carry cells | 576 |
| owaveform | 15,821 | 320 |

owaveform needed 28,133 LUTs until it learned to [drop registers that never change](https://github.com/tjamescouch/owaveform/pull/69), a gap this example found.

A 25F has about 24,000 LUTs. Most of this is waste: a spin is one bit and sel2rtl gives it a
20-bit word. Until it gives a spin one bit, a large grid does not fit.

## What is not claimed

- **Not run on a board**, and not placed and routed.
- **Grid problems only**, with couplings of +1 or -1. Max-Cut on a general graph or
  a Sherrington-Kirkpatrick glass needs every spin to see every other.
- **No speed-up over a CPU.** At this size `exact.c` finds and proves the optimum in
  seconds.
