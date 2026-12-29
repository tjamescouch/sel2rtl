# The transformer on the iCESugar-Pro

The transformer block (attention, layernorm and MLP, solved in SEL) that
slice compiles from [`block4.sel`](../../examples/slice/block4.sel), wrapped for the Muse Lab
iCESugar-Pro (ECP5 LFE5U-25F): UART in, UART out, one inference per
packet, over the same USB-C cable that flashes the board.

The grid price solvers and the 4 x 4 spin-glass annealer go on the same board:
see [`prices/`](prices/README.md) and [`annealer/`](annealer/README.md).

## Protocol (115200 8N1, iCELink CDC serial)

- host -> fpga: 64 bytes, 16 little-endian int32 words, Q7.13
  (`x0_0 x0_1 x0_2 x0_3 x1_0 ... x3_3` -- 4 tokens, d = 4)
- fpga -> host: 16 bytes, 4 little-endian int32 logits, Q7.13
- LEDs (active low): red = waiting for input, blue = computing,
  green = answer sent. The onboard button restarts the state machine.

## Verify before silicon (no FPGA toolchain needed)

```sh
python3 ../../src/example_block.py       # trains weights and writes out/block4_ref.json
python3 ../../src/example_block_sel.py   # writes out/block4_s.v
make sim
```

generates the straight-line testbench (`gen_tb.py`), feeds reference
samples 0 and 1 through the serial protocol bit by bit, and demands the
answer bytes spell the reference logits (for example
`[1563, -640, 1046, -2513]` for sample 0 on the machine this was built on; the solve
re-runs per host and the integers differ) -- in
Icarus and in the owaveform kernel. Two simulators, the Python integer
reference, one answer. This is the gate: the design that ships is the
design that passed.

## Build and flash (OSS CAD Suite, or the yowasp wheels)

```sh
make bit         # yosys -> nextpnr-ecp5 -> ecppack => transformer.bit
make prog        # drag-and-drop: copies onto the iCELink USB volume
```

The core is `out/block4_s.v`. `src/example_block_sel.py` builds it from
`block4.sel` with a schedule of two multipliers and two dividers
([docs/schedules.md](../../docs/schedules.md)). Built for one clock an
answer, a block like this needs far more multipliers than the part has.
Every step of the shared build is proved equal to the program's op graph,
except the contents of the exp table, which simulation checks.

| whole design, LFE5U-25F | used |
|---|---|
| MULT18X18D | 6 of 28 (21%) |
| TRELLIS_COMB | 1,835 of 24,288 (7%) |
| TRELLIS_FF | 1,070 of 24,288 (4%) |
| DP16KD | 20 of 56 (35%) |
| clock | 55 MHz; the board runs at 25 |

An answer takes 632 clocks, 25 us at 25 MHz. The 64-byte UART packet takes
5.5 ms. CI builds the bitstream on every push.

Until 2026-12-20 the core was a hand-written engine, `block4_seq.v`: 3
multiplier blocks, 3,555 logic cells and about 6,000 clocks an answer.

Pins are `icesugar-pro.lpf`, cross-checked against the vendor blink
example and the LiteX board file: clk25 = P6, serial B9/A9, LEDs
B11/A11/A12, button L14.

## Talk to it

```sh
python3 talk.py                 # stdlib only; finds /dev/cu.usbmodem*
```

sends sample 0 and prints the logits. If they read
the reference logits, the integers that left SEL's solver are the
integers coming off the wire.
