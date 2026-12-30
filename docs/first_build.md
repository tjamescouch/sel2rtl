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
  wrote out/lowpass.v, out/lowpass_tb.v, out/lowpass_report.json, out/lowpass_traces.npz
  Icarus Verilog version 13.0 (v13_0): the Verilog and the integer reference agree on every bit of 201 steps
  no overflow: proved for every stream inside the sidecar's bounds, of any length (headroom 1 bits)
  the Verilog is the compiled graph, for every state and input: proved (yosys and z3)
```

The simulation line needs Icarus Verilog and the last line needs yosys.
Without them the build is still written, and the line says the check did
not run.

## The program

```math
\mathrm{lowpass}(x)=y,\qquad y_t=y_{t-1}+a\,(x_{t-1}-y_{t-1}),\qquad y_0=0,\qquad t=0,\dots,T
```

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
| `constants` | optional: a value for a parameter of the function that is not a stream, or for a name the program defines at its top level. A name the program defines needs no entry here; one given here replaces the program's value, and the report lists what was replaced under `replaced_definitions` |
| `data` | a file of samples to check the build on, beside the sidecar; `--data` names another |
| `format` | the word: 16 bits, 12 of them after the point, so values from -8 to just under 8 in steps of 1/4096 |
| `float_check` | the call SEL evaluates in float64, the register compared with it, and how far apart the two may be before the build is refused |
| `enable` | optional: `true` gives the module an `en` input, and a step is taken only on a clock where it is high. This is how a filter sits behind a sample strobe that is slower than the clock ([`lowpass_en.json`](../examples/first/lowpass_en.json)) |
| `formal.bounds` | optional: the range each stream promises to stay in, which is what the no-overflow proof is about |
| `formal.assume` | optional: the range a helper function's value stays in, by the helper's name, for a proof that cannot work it out: `"assume": {"den": [0.75, 3]}`. The proof then reads "proved, given 'den' in [0.75, 3]". Nothing proves the promise; the build's own samples are run against it, and a sample that breaks it refuses the proof |

The data file is a JSON object with a list for every stream, here 201
values of `x`; a NumPy `.npz` with the same names works too. A stream of
vectors is a list of rows, declared as `{"name": "x", "size": 4}`.

## Drafting the sidecar

`sel2rtl init` writes a first sidecar from the program and a data file:

```sh
sel2rtl init lowpass.sel --data lowpass_data.json
```

```
lowpass.json: a sidecar for lowpass, drafted from lowpass_data.json (201 steps)
  streams: x
  format: Q2.16 in 18 bits; values reach 0.7 on this data and in the ranges below
    it is the finest of 2 formats tried whose no-overflow proof goes through for those ranges (headroom 0 bits)
    it is 2.52e-05 from SEL's float answer on this data
  float_check: lowpass(x), register y, max_error 6e-05 (twice what was measured, rounded up)
  formal.bounds: x in [-0.7, 0.7]. This is the range seen in the data, rounded outward; a proof is about streams inside it, so make it the range the stream really keeps and run init again
  next: sel2rtl build lowpass.sel --prove
```

- A parameter with samples in the data file is a stream. One given there
  as a single number, or with `--const NAME=NUMBER`, is a constant.
- The word is `--width` bits, 18 unless you say otherwise. The fraction is
  the finest one whose no-overflow proof goes through for the drafted
  ranges. Where nothing proves, as for a learner's weights, it leaves one
  spare bit over what the data reached and says so.
- Everything in it comes from this data. The ranges are the first thing to
  edit: the data's own range, rounded outward, is rarely the range the
  input is promised to keep.

- A parameter the program solves for needs nothing from you. Where a
  selection with a `via` line passes its unknown to the function, as
  `fir(x, h)` does inside `fit` in [`examples/slice/fir.sel`](../examples/slice/fir.sel),
  the selection is solved once and the sidecar gets a `solve` block that
  bakes the value in. The data file then also holds what the selection
  reads, there `target`.

It does not draft a pipeline or a schedule, and a selection that solves for
a function is not drafted.

## What comes back

`out/lowpass.v` is the module: `clk`, `rst`, an input `in_x` and an output
`r_y`, each a signed 16-bit word. `out/lowpass_tb.v` is a testbench with
the samples and the expected word at every step written into it, so any
Verilog simulator can repeat the check. `out/lowpass_report.json` holds
the numbers printed, and what each check said under `checks`. It also
counts, under `multiplies_in_series`, the most multiplies a signal passes
through in one clock, which is what limits the clock; from three up the
command prints a note that a `schedule` in the sidecar would do one a clock.
`out/lowpass_traces.npz` holds the run itself, for plotting: each register
as real numbers under its name, the float run under `float.<name>`, and a
`_meta` entry that says how the entries line up with SEL. Entry 0 is the
register's initial value and entry i its value after i clocks.

Add `--link` and the command prints an address that opens the module and
its testbench in [owaveform](https://github.com/tjamescouch/owaveform) in a
browser, with nothing to install: press RUN to see the waveforms. The
sources travel in the part of the address after the `#`, which a browser
does not send to the server.

With `"enable": true` the testbench lowers `en` on about half the clocks
and counts any output that moves in a gap as a mismatch, and the
equivalence proof gains a case: while `en` is low every register keeps its
value, the delay lines included.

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
