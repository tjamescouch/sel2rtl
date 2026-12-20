# Grid prices on the iCESugar-Pro

Three programs from [`examples/grid/`](../../../examples/grid/README.md), each
compiled by slice and put behind the board's serial port: `dispatch14` (one
price, IEEE 14-bus), `lmp5` (a price at each of 5 buses, two limited lines) and
`lmp14` (14 buses, one limited line). One clock is one step of the solver. The
`.sel` files are the ones the simulators already check.

**No price has come off a physical board yet.** What has run is the serial
design in two simulators, and place-and-route.

```sh
python3 ../../../examples/grid/run_dispatch.py   # writes out/dispatch14.v
python3 ../../../examples/grid/run_lmp.py        # writes out/lmp5.v, lmp14.v
make sim               # all three, Icarus and owaveform
make bit               # three bitstreams
make prog CORE=lmp5    # copy one to the board
python3 talk.py lmp5   # ask it
```

## What it is asked

The host sends `d0 n0 d1 n1` and the board answers with five registers, all
little-endian 32-bit words. The board resets the solver, holds the load at `d0`
for `n0` steps and at `d1` for `n1` more, then reads the registers. With `n0`
long enough to settle, asking again with a larger `n1` shows the prices moving.
`lmp5`, +50 MW, from `make sim`:

| Steps after the load changed | Bus 1 | Bus 2 | Bus 3 | Bus 4 | Bus 5 |
|---|---|---|---|---|---|
| 0 | 25.026 | 31.746 | 34.328 | 41.431 | 20.042 |
| 1 | 25.151 | 31.933 | 34.540 | 41.709 | 20.120 |
| 10 | 25.236 | 32.078 | 34.707 | 41.939 | 20.161 |
| 600 | 25.229 | 32.075 | 34.707 | 41.943 | 20.151 |

`talk.py` holds every answer to the exact integer reference, and the prices at
rest, before and after the step, to the certified solution within 0.02 $/MWh.
Loads must stay within ±1 p.u. of the base case: that is the range the
no-overflow proofs cover, and the board does not check it.

## The clock

`lmp5` and `lmp14` need more multiplier blocks than the part's 28, so all three
are built without any. They are then slower than the board's 25 MHz clock, and
run from a PLL at 10 MHz. `make bit` writes no bitstream under 11.5 MHz.

| Build | Logic cells, of 24,288 | Multiplier blocks | Placed and routed |
|---|---|---|---|
| `dispatch14` | 2,794 | 0 | 27.97 MHz |
| `lmp5` | 13,461 | 0 | 14.17 MHz |
| `lmp14` | 7,687 | 0 | 13.98 MHz |

Seed 1, yosys 0.72, nextpnr 0.11.1. `src/example_fmax.py` holds the cores by
themselves over three seeds.

## What the simulators do not cover

- The PLL (`pll.v`) is an ECP5 primitive. Simulation replaces it with the clock
  pin, and runs the serial line at 8 clocks per bit, not 87.
- `lmp5`'s `mup__1` and `mum__0` are zero from reset at every constant load
  tried, so a board that swapped those two would not be noticed.
