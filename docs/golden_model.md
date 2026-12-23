# A program as the golden model

When the Verilog is written by hand, the SEL program can still be the
specification. `sel2rtl golden` builds the program as the reference, runs
a module written elsewhere on the same samples, and compares its outputs
with the reference word for word.

```sh
sel2rtl golden examples/first/lowpass.sel \
    --dut my_filter.v --top my_filter \
    --port x=din --port y=dout --tolerance 4
```

```
lowpass: the reference is lowpass.sel in Q4.12, 201 steps; it is within 0.000562 of SEL's own float answer
  wrote out/lowpass_golden_tb.v, out/lowpass_in_x.hex, out/lowpass_want_y.hex
  my_filter must give y within 4 LSB (0.000977), 0 clock(s) late
  Icarus Verilog version 13.0 (v13_0): my_filter agrees on all 201 steps; worst difference 4 LSB (0.000977)
```

Here `my_filter` is the filter of [the first build](first_build.md) as
someone might write it by hand, with a shift that truncates where the
compiler's multiply rounds:

```verilog
  always @(posedge clk) begin
    if (rst) dout <= 16'sd0;
    else     dout <= dout + ((din - dout) >>> 3);
  end
```

At `--tolerance 0` the same module fails, and the first steps that differ
are printed:

```
  Icarus Verilog version 13.0 (v13_0): my_filter does NOT agree. 201 mismatches in 201 steps, worst difference 4 LSB
    MISMATCH y at step 0: got 264 want 265
```

## What the module must look like

One step a clock, a synchronous reset, and every stream and checked output
a signed word in the sidecar's format. The names are the module's own:

| flag | meaning | default |
|---|---|---|
| `--dut FILE ...` | the Verilog files of the module | |
| `--top NAME` | the module to instantiate | |
| `--port NAME=PORT` | its port for a stream or a checked register | `in_NAME` for a stream, `r_NAME` for a register |
| `--clk`, `--rst` | its clock and reset ports | `clk`, `rst` |
| `--en PORT` | its clock-enable port: the bench lowers it on about half the clocks, and steps and latency count enabled clocks | none: a step every clock |
| `--rst-active-low` | the reset is asserted low | high |
| `--check a,b` or `all` | the registers compared | the sidecar's `float_check.register` |
| `--tolerance LSB` | how far an output may be from the reference | 0, bit-exact |
| `--latency CLOCKS` | how many clocks later the module answers | 0 |

An element of a vector stream `x` is named `x__0`, `x__1`, and so on.

## What is claimed

Two distances, kept apart:

- The module is within `--tolerance` LSB of the **integer reference** on
  every compared step of these samples. An output with an unknown bit is a
  mismatch at any tolerance, so a forgotten reset is caught.
- The integer reference is within the printed distance of **SEL's float
  answer**, which the build checked against the sidecar's `max_error`.

So the module is within the sum of the two of the mathematics, on this
data and for a run of this length. Nothing is proved about other streams;
the no-overflow and equivalence proofs of `sel2rtl build --prove` are about
the generated module, and say nothing about one written by hand.

## Without Icarus Verilog, or with another bench

The command writes three kinds of file before it simulates anything:

- `NAME_golden_tb.v`, the testbench it runs, plain Verilog for any
  simulator. It prints `GOLDEN OK` or `GOLDEN FAIL` with the worst
  difference.
- `NAME_in_STREAM.hex`, the samples, one word a line in two's complement,
  ready for `$readmemh`.
- `NAME_want_REGISTER.hex`, the reference's word at every step.

`--link` prints an address that opens the module and the testbench in
owaveform in a browser, for a colleague with no simulator. The module's
source is in that address, after the `#`; a browser does not send that part
to the server, but anyone given the address can read the source.

`NAME_golden.json` records the ports, the tolerance, the verdict and the
worst difference. Exit status: 0 the module agreed, or the comparison
could not run and the line says so; 1 it did not agree or was not
accepted; `--strict` turns "could not run" into 3.

Not supported: a sidecar with a `schedule` (many clocks a step), and a
build with a solved function baked in.
