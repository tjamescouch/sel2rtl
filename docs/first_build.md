# A first build

One program, one sidecar, one data file, one command. The three files are
in [`examples/first`](../examples/first).

```sh
pip install -e .          # from a checkout, which has the example files
sel2rtl build examples/first/lowpass.sel --prove
```

```
lowpass: built from lowpass.sel, Q4.12 in a 16-bit word, 201 steps
  against SEL's own float answer: off by at most 0.000562 (the sidecar allows 0.002)
  multipliers or tables: 1
  wrote out/lowpass.v, out/lowpass_tb.v, out/lowpass_report.json
  Icarus Verilog version 13.0 (v13_0): the Verilog and the integer reference agree on every bit of 201 steps
  no overflow: proved for every stream inside the sidecar's bounds, of any length (headroom 1 bits)
  the Verilog is the compiled graph, for every state and input: proved (yosys and z3)
```

The simulation line needs Icarus Verilog and the last line needs yosys.
Without them the build is still written, and the line says the check did
not run.

## The program

```
T = 200
a = 0.125

lowpass(x) = y
  where y[t: 0..T] = y[t-1] + a * (x[t-1] - y[t-1])
        y[0] = 0
```

A one-pole low-pass filter. A recurrence over `t` with a base case becomes
a register; a parameter read at `t-1` becomes an input port. `T` is how
many steps SEL runs when it checks the build, and the hardware runs for as
long as it is clocked.

## The sidecar

```json
{
 "name": "lowpass",
 "function": "lowpass",
 "streams": ["x"],
 "data": "lowpass_data.json",
 "format": {"width": 16, "fraction": 12},
 "float_check": {"call": "lowpass(x)", "register": "y", "max_error": 0.002},
 "formal": {"bounds": {"x": [-1.0, 1.0]}}
}
```

| key | what it says |
|---|---|
| `name` | the Verilog module, and the names of the files written |
| `function` | the definition in the program to compile |
| `streams` | which of its parameters arrive one sample a clock |
| `data` | a file of samples to check the build on, beside the sidecar; `--data` names another |
| `format` | the word: 16 bits, 12 of them after the point, so values from -8 to just under 8 in steps of 1/4096 |
| `float_check` | the call SEL evaluates in float64, the register compared with it, and how far apart the two may be before the build is refused |
| `formal.bounds` | optional: the range each stream promises to stay in, which is what the no-overflow proof is about |

The data file is a JSON object with a list for every stream, here 201
values of `x`; a NumPy `.npz` with the same names works too. A stream of
vectors is a list of rows, declared as `{"name": "x", "size": 4}`.

## What comes back

`out/lowpass.v` is the module: `clk`, `rst`, an input `in_x` and an output
`r_y`, each a signed 16-bit word. `out/lowpass_tb.v` is a testbench with
the samples and the expected word at every step written into it, so any
Verilog simulator can repeat the check. `out/lowpass_report.json` holds
the numbers printed, and what each check said under `checks`.

The checks are separate claims:

- **Against SEL's float answer.** The integer arithmetic of the build was
  run on the data and stayed within `max_error` of SEL's float64 answer.
  This holds for this data and a run of this length.
- **Simulation.** Icarus Verilog ran the emitted Verilog on the same
  samples and every output word matched the integer arithmetic.
- **No overflow** (`--prove`). For every stream inside `formal.bounds`, of
  any length, no value leaves the word. This one is a proof, and it has
  three answers: proved, not proved (with the register that could not be
  bounded), or unknown. A filter that forgets, like this one, proves. A
  learner's weights or an integrator do not, and the line says so.
- **The Verilog is the compiled graph** (`--prove`). yosys reads the
  emitted file back and z3 proves it computes the same next state as the
  compiler's graph, for every register state and input. Tables for sine,
  exp and log are not covered, and a build that has one says `not checked`.

A build that cannot keep its promises is refused and nothing is written:
set `max_error` to `1e-7` here and the command prints
`lowpass: REFUSED. the fixed-point 'y' drifts 0.000562 ...` and exits 1.

Exit status: 0 when the build was written and every check that ran passed,
1 for a refusal or a failed check. `--strict` adds 3 for a build that
stands while a check did not run or a proof did not prove, which is what a
CI job wants.

## Where to go next

- A value solved in software and baked in: [`examples/slice/fir.sel`](../examples/slice/fir.sel)
  and its sidecar's `solve` block.
- Weights that keep learning on the chip: [`examples/slice/learnvec.sel`](../examples/slice/learnvec.sel).
- Every sidecar in [`examples/slice`](../examples/slice/README.md) and
  [`examples/grid`](../examples/grid/README.md) is built by a script in
  `src/` that makes its data; the command builds any of them given the
  same data in a file.
