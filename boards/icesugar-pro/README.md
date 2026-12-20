# The transformer on the iCESugar-Pro

The sel2rtl transformer block (`out/block4.v` -- attention, layernorm,
MLP, Q5.11 fixed point, solved in SEL) wrapped for the Muse Lab
iCESugar-Pro (ECP5 LFE5U-25F): UART in, UART out, one inference per
packet, over the same USB-C cable that flashes the board.

The grid price solvers go on the same board: see [`prices/`](prices/README.md).

## Protocol (115200 8N1, iCELink CDC serial)

- host -> fpga: 64 bytes, 16 little-endian int32 Q5.11 words
  (`x0_0 x0_1 x0_2 x0_3 x1_0 ... x3_3` -- 4 tokens, d = 4)
- fpga -> host: 16 bytes, 4 little-endian int32 Q5.11 logits
- LEDs (active low): red = waiting for input, blue = computing,
  green = answer sent. The onboard button restarts the state machine.

## Verify before silicon (no FPGA toolchain needed)

```sh
make sim
```

generates the straight-line testbench (`gen_tb.py`), feeds reference
sample 0 through the serial protocol bit by bit, and demands the answer
bytes spell the block4 reference logits (for example
`[-350, -7, -819, -22]` on the machine this was built on; the solve
re-runs per host and the integers differ) -- in
Icarus and in the owaveform kernel. Two simulators, the Python integer
reference, one answer. This is the gate: the design that ships is the
design that passed.

## Build and flash (OSS CAD Suite on PATH)

```sh
make bit         # yosys -> nextpnr-ecp5 -> ecppack => transformer.bit
make prog        # drag-and-drop: copies onto the iCELink USB volume
```

The core is `out/block4_seq.v`, the sequential micro-op engine
(`src/sel2rtl/block_seq.py`): the unrolled block4 synthesized to 256 hardware
multipliers against the LFE5U-25F's 28 and 135% of its logic, and
could never be placed (F26). The engine runs the same computation --
the schedule ROM is transcribed from the `int_block` integer
reference, so the operation order is the reference's -- through one
shared multiplier, and the first real `make bit` closed timing on the
first try:

| | unrolled block4 | sequential engine |
|---|---|---|
| MULT18X18D | 256 / 28 (914%) | 3 (10%) |
| TRELLIS_COMB | 33,028 (135%) | 3,555 (14%) |
| TRELLIS_FF | 17,468 (72%) | 1,096 (4%) |
| DP16KD | 1 | 7 (12%) |
| timing at 25 MHz | unplaceable | 47 MHz (PASS) |

An inference is ~5 cycles per micro-op plus the divider and normalize
iterations -- about 6k cycles, 0.24 ms at 25 MHz, invisible next to
the 5.5 ms the 64-byte UART packet itself takes at 115200.

Pins are `icesugar-pro.lpf`, cross-checked against the vendor blink
example and the LiteX board file: clk25 = P6, serial B9/A9, LEDs
B11/A11/A12, button L14.

## Talk to it

```sh
python3 talk.py                 # stdlib only; finds /dev/tty.usbmodem*
```

sends sample 0 and prints the logits. If they read
the reference logits, the integers that left SEL's solver are the
integers coming off the wire.
