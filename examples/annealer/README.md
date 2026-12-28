# A spin-glass annealer

<!-- Origin: written by Claude Opus 5.6, 2026-12-28. -->

**Known failing: sel2rtl does not build this yet.** The program runs in sel and is
checked there. There is no hardware for it.

A 16 x 16 grid of spins, each up or down, wrapped at the edges. Every pair of
neighbours either wants to agree (+1) or to differ (-1), and not all of them can
be satisfied. [`annealer.sel`](annealer.sel) looks for the arrangement that
satisfies the most: it starts hot and cools, and the best of many runs is kept.

It should suit an FPGA. Spins of one checkerboard colour do not touch, so half the
grid can update at once, and a spin only counts four neighbours and compares a
16-bit random number with a threshold.

## What is missing

- **sel** needed a random stream with specified bits: `rng`, `rngstep` and
  `rngunit`, language 3. It is on sel's `feat/rng` branch and not merged.
- **sel2rtl** needs those three, with a 32-bit register per generator beside
  narrower words, and one-bit spins that do not cost a full word each.

## Run it

```sh
python3 examples/annealer/check.py          # everything
python3 examples/annealer/check.py rtl      # one part: sel, rtl, physics, ground
python3 examples/annealer/check.py exact    # recompute the exact answers
```

| Part | Check |
|---|---|
| `sel` | `annealer.sel` equals `model.py`, an integer model, on every spin at every step, at 4 x 4, 6 x 6 and 16 x 16; four planted bugs are caught |
| `rtl` | **known failing**: sel2rtl refuses the program. The day it builds, this part fails until the mark is taken off |
| `physics` | the model's mean energies on a 4 x 4 grid match a sum over all 65,536 states, and a slightly wrong temperature is caught |
| `ground` | on 24 random problems, the model's best energy equals the exact optimum in `instances.json` |

`exact.c` finds each optimum by a transfer over all 65,536 states of a row, once
for each starting row. It is a separate method from the annealer, and on 4 x 4 it
is held to a sum over all states.

## What is not claimed

- **Grid problems only**, with couplings of +1 or -1. Max-Cut on a general graph or
  a Sherrington-Kirkpatrick glass needs every spin to see every other.
- **No speed-up over a CPU.** At this size `exact.c` finds and proves the optimum in
  seconds.
