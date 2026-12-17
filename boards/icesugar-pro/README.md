# The transformer on the iCESugar-Pro

The sel2rtl transformer block (`out/block4.v` -- attention, layernorm,
MLP, Q5.11 fixed point, solved in SEL) wrapped for the Muse Lab
iCESugar-Pro (ECP5 LFE5U-25F): UART in, UART out, one inference per
packet, over the same USB-C cable that flashes the board.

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
                 # NOT yet placeable: block4 synthesizes to 259 MULT18X18D
                 # and the LFE5U-25F has 28 -- the datapath needs its
                 # multipliers time-shared before this completes (F26)
make prog        # drag-and-drop: copies onto the iCELink USB volume
```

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
