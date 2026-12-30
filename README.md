# sel2rtl

Compile [Selection Calculus (SEL)](https://github.com/tjamescouch/sel) recurrences, constrained controllers, on-chip learners, and attention maps into Q-format fixed-point Verilog — verified bit-for-bit across Python, Icarus Verilog, [`owaveform`](https://github.com/tjamescouch/owaveform), `yosys`, and `z3`.

**[Open the shipped XOR net in your browser](https://tjamescouch.github.io/owaveform/waveform.html#src=PTAEHMFMDtIJwIYBdIBNQCMCeoDOkAbAJjiQLwIEsBjSUAMzgHsBbUAZQFEAZPJgVzi1QAWhGhUTUNCZJQaSkgBQIUAEUAbADoAjEQDceStABcoHQAYiAFhEwkcHEgQYCkADShjqSAA9QABS+AFQA0gCUAHyRRABioCxM6JY2+ipgfgAOZtYWAJwA7HbQDk4ubqBMAG7woADaIjoanhYAup6wCHCQuEju6aDUBAgsmWiBGIRMAO6iTaBIABZ0AkiZ-HK4yILIPaDI8r6ZAY0a4aAAfua6kCIWBeFpqgDkwM9euIEIADzfseHADALOD8aDUXboJAzLroABe8CYLVA02W0EwoAAvKALE8wLgAI6kD6HBDUORQhbLUDDXqYRSeZignyQqSdbq9JEomD7UDfbFKRKofgVXxMOAAfVgSACSlAXmg6zkQwA1v05cZFaA4BzZfLNbhKOBYOg6joCiY2vLxb5xeKLGq9RsjEbxqbzZbjNbbToHatNd1wM7jfUzRbWlrxVhbfbdX6nQGg67Q5aJVHxT7Yxt-ZBAwaXSbk+HU7aiEpHrrppRuomTQBmACsYdAmXTmMCjQAHM9cKhazoO9ZzsErTa7Wk5ZXq3ng3UG02Wzo4G2F6AANSgWsabuoIgWawd8fIqt0adJ93hhefLELpfRSLmAwV481+pzy0toht-vbvI6aw6UBh09UcdEPScT0NGc3wvcUSGXWC1w3Lce13fcwOfU8C3PZtYKvHC4LvB90KnSCzybfFxVreCdE+dcP1wYiIPzENsIo6w2woqj1xOb8ex0esiHLCcMNIrDyPFes2wCNjeXMLsewsc4AH45O3CxQDMNjGJfWdG3fcUNCkztt34goOzyIdQAo+ttMw189JgjQl2vAzEM3bdUIPJ8SOYt15wMvCWyc0BCL0WzRPs-yCi-eTUB0WszMMoDoC9MdvKYqCHJwgpnOytzkJ3PcvOEnyZ0LbLAvFHKQuiIj0p06CcI7IzeN7DRaw7SzgO9cLfMalsO1ygb8o8orerK7CBsqwaavvML6rsvzLQovJ4IKWimoYhaIqW8MKMsDjxVW9dWvi-9xrI5b0wArFpPTdS+VaxTQBUp6NKs+6LrrLKF0-W7jL4ywLE6wCPp0UDtr6n70zgly9BGlCxshib-L0Sq9FvWr5pKjLLr29MqJcjQNt+racYa6G-xa2LayIDt6y6lLRxxZHXX69NrCGjmEcKtDWbE-S-3RznZrq8nFvZ-iYp-axZdB7r0y+yLBfrLmpfXdzEb58WdvKhd63R1XRexo9SrxsHDLh6wSfTA2ld2sHoqxfbDO4gG4vrWshNN3GBfx-spP26LHti57XtD96g-tyXVv+1qCi90H9uKn2KdRvI1eOpDRu11PFr19M8nRjPjcfHWof83dpZ7PI+0-ZLUpZ8vMsriwuarjWCs8+2C93Srd0xuay7znb2aIG7VJr4H1IbkDo+h8f24Azuc5T8CdN7mj4MX0ue9Y2C-vwiwbfHsmR988qKKIQmPqIT83da+sCgsvfxJsQPYKokO1OUyfUHUzSn956V0kliU6tZcgz1vtYYB+kiBGxcvAnm3d+YsRAf3I2oVh7r3zvvIglscI6CLohD8dtUEOyvk7MGXFb4aFfldOmh0iDRROrFcG-Faz0PDClNM6lnawTXiJCucDY5-z-B2CwVFhzWVgTBIgJdEFZ01rzQRZs-b4WIYoweYtz4t30rWPhYigbNWkddWROEDFcwMcgpGzdzYtgMZVSxu9yGX0ohPD8xC6KUWPuYhxh9TpWGiqY-sfjKKwwsffbOWtVG+zQfoogTiCJY2wUIvRMFaw3x4mwiBFhnqmNSOQ9mmSrE0OUSgux6iHG1icbWbRJscG633hA+CtMbaZLPo0i+zTQEfT7IhTiMDXHNIIZxSSD82Hg09t7LpKNLQ8O9IdTcXC+lUM4oZcQV9Ykb2wuASizVbqcWinNUOv9Wq5DyIZMwT0Vmwj2bWURAR7nNQAIRgNOS9P+Fyrl-ybro82CyEJYjuZRPIh4EAEGmAgLAnwAACARMhMHwKgKAgwCDKnOJMcAxhdTqnoIEbUSBMU5hxXKMlEZeG8neWpQ85Liytm+NShStKyX0s-Iy35LKYDoEIPgTAJLoC4tZZGaMVLpAirSuSuU9KAIcsBRDKVFKSxisBcPOU3LdQau5YKYUkAlADCgLARAKBIQ9CQJMMEiwzBLDoAAJQACq8CqJ8G18oUBQCXN0eg8AYC0E8BgRQDAxR0mUDqio5rDwJhVG2e0WpaRgMPMYd1tQ5BYljfAZg2oY0rKYBKv5szza5rTAq-56ii0lkjTmHZTYWCN3qBYEwHYdCtErbmJpNbUoATqA2ptLbdQJlwU2SAeb62Nuba26tlph3FtHb2idg6p0Ss-N2sdfbKmvh0E2JAlApJyHvE23+Tb3pIBWfQOtWJa3MzqNutdpb4nhjPSBNsl7vTXsoLe0UEopQSA2AELQKoAgqnCJ4LQhKAiEuA6ALQCsLABEfdGSD0Gmbejg52xD9LYPlrtOhiVOgAhYZ0DhtMRB8NLvCN7CFUKYWgAAMSSWjViC4KpE3QEUJQCF-LsWCvJS+u03bwxMt7PcNVCRG6mgE3MGmwmWW8YsHUIgEnWoGIKCJ2Ts4JPu2U6psT1hFNsPainOUan6wadahUslamNB6ZMlYGyQq1MFGsyheBhnRNXo7KZ-TCUZNibyJ57cuRPY+avZYfzfENB-mC9GU0zbq6oEC2C+zYm9BObinkktRnku1jCzuTJ2mQu6bi3kO+UW+P8Ryw8vIiWePJas3F0ynCkshcc22d2lgNDVYs8ljzcXmF7lK3JohOWiH9aa9F3cqXwbWDszVq948KsRYy258bCnWunWm38zLc3su9frL+Ab8nCuCY7BFg78DJuyxm11ubdXBMdVpmdlrgm-z3DOz1u7FgNBDNm+Nvza2pOhLG3xgxqXNzTYO32HL8CiEQ9W3dv8dCgdycyRVsy33rvRYgcN6bBQIcmf+9uDqeRNvLeB7dyThOBy46R7OJ7f8OrMIh+9+nFh6zo625jv7gnx4JwO7kKH9NXNqf-DlwL7PSdyesHDv+8DZZ8521iTThROsc747LSb9MSfC-x4rsz1gCha50+T92+D8F87p21vshur37ih3ua30XrBc7EbLRHP2+P1ktM9z7+Xov1li7rnJBQlvGelyb6wECDueyhw2X3Hujsy7MtT93cn6w64p3xesA4o-k9OpYIXYmn6pfHu1KPzPTodmzzTvboOOpu4x3xjQXv6eBYOxFirA4C9Xo0GHsztm28K4zzuBO9fVdya+xV4rjWU91A0Onszafp8N-H7n2KxPk-L9n3TvXwe2-l9ivIvJbfneW5KzTg3FWzRL7H3UYPxeI8b5vyp4vhQ49yYThVyRXfosFAT0ps6B2BQ8+sU5ko+Eut+q+JktMDufGBQ2+B+c+1+4BZk2OTQgBzuSmeSKu4BEiUOcBSBamva9W18V2quOg-GcWWmpW5BAeQ+VBQO5BveUmKm1B6mlB0mDBdQf+B+023+6YdQwBJkEe4uvG5BkBPYtMbOrBFuZm0OrB++hOn2MB5BGBCBD2nBoWBOfETapBpONBtBZmDyj+ehpo0u5yeSYBohpog+JuaOrBf4qOyyGh6eJuAkyhpoxueuQWGhMhsUuQc+9hzOJuHYfY9hqhhO4Mlhna8mzep0eQTarB82WhqAxWIe0Rd8AuGgURIE8mNhrU8RfBjB3BJk8U7h52yRdMp2nB+CMeDYiRvhJk7UuhVhdMk2tM2BLR4RKEHYjOnBIOlBBiHR0RkOlBnuzRwxZhkyTerBKO7BPRMxxRiMe2MxLhgS+uMxnhUm5kMx8BJk8ice5BHUw2zC2Rr6DyteAkrB-Oox-uVxBhB+HB7u5BUuUOhQpx-BEek2rOBxXBCeJuNgaROR02w2eggJr61gmxexVRTxXBDR2hLBnBtuu2r2iJXRcUcBhRAhsRNMJ2BB0R-uOWIReJORAkC2CRnB0elBuQxJr6bOl+QBrBaeoOcBQxJJkJKEe27hReu28xFJQR-+HWjJaJNgv+rBTeqOkWnB7eyRDyBiYpTBo00xUpg+62T8Ypfxp0aePxc+k28i4xORWRUOAkrJr6GguxEhBQgpUp-JNMGg5JMJHW2O+2nBF+9WkixhVhd+yR-EZuLpkxHkwh0hKpB+-Y7x5Bv+UO+47hQBFWBimJlpXx9pDe4Z5pO4+4YZt+Ch2hMOLpaJtMOZMJuBMpHYcB8htBJumSxh060W2JUBTerm1ZZWk2UySBjZcmCpKEQBopQqbZbBgeAZn2S2vZixaWVWJOvZqxsUdpgO5KvZ4ho5BZZKvZcJcUPRuc6qeadQNpJR-uDZm5J+hh48rZm5mhz2LZXKJ59xQhtMe5vCphzZTRF5d58UzZHCT50WDhyRhQKJs5J5ghgMb5PZJ57JcU8CdRQFz5qZQBZo75ZW25KEm4WRsFg2B5bCEevJv5d5E2RWTa2BvZSRx2PReFm5GR9W55EF42eRIBX+yFh2qW9M3ZmF42k5exECxFWFIF18Fg4MtFzCOWxOSZG5WFWZcUoZ4u+FqFHkZogl8gm5-Rz2EJ65sld5Ix-ZKEZ0t5mO-pgM+BtFsxalO4Pe2xFFwOGpIBNgImvZDYqWAlQ5cl857C3hTFwOqZ4MeQUhJlyO8FolaeYBVlaJegPeuhw5ze4e7lwVm5Iu3pIRCJzlkuHZO48CX2tFnxX5eWKVZlQhns4lkV-5olgFcVXBDl5FhV+ur5TlS5kV3lf44VKVAVeSHUtFnuzZT87FfuV5AFFVQlfu2l+VXVylfuVFJkeQvBTVmVHJ18mlHuLFgMlyllm59YIFJ2HlhV3JZ5neTV1VBuWeTVAVECapnls+oVSm48aBh10pZ5BVlVd5Pe5Vx5N1Q1U8xWtFE+ZFV13VjeeV7C-EL1IFWRz151rlECAR513lzCEJbVjeAVJV11P+x1U5cBflm5XpBleghQ91P+vVegIRSNd5H+3p7UR+h1EZFR7R45yNM1qAA4lxxN85v4u+xNrlNg3mxN3lv+ZktFz8bRZp5Nd5RZl1-VvZRBBlxWVgsF5B8NdZP5sN-B5Zee71A1-BvVzCT8OVxafZMu-hdl6t41o5xlzl5BeV05kNYhw2+QM5Mt4ZGuNgU15BIlUyFtH1Khxe+Z816tp5Q+jlGNstctaFtMuNr6KW3pTQ4FBt1hIJCtjZNBI535VZuGpolNXt4tHhupnsEV7tK50Fcd7tIl18WRAdstAV6F2tr62FItTa2dpdvt24lecpJljBCVSd9duR9FNFzdNghJT83tjBX118TuydNRvWBiJsTt8mqZtlA91VoZbtpdwp0lvNZxktfEilBdhxHVO4GlydtMIJulzd+lMuRltts4I5a5M9-B1lX5wMJd59IFTdYdCUIJ7latZx9t-Ei1W9klfEpuz9HxtZKETuK1ltXB69-YCUZ9zxytSVP9zxwZP46Vzd6u9W02keCDidMNo9EJEdgt8dZVwdkdOD9tAD6d4Jn9aW7pydzVwdrVFD1dnV3dAhjd6DithtsDfEI1O1zddJu2k1FDX1RCPeFD85y10DAhK54MA4q9Ah9t21R9Ne3p+1xD-B4plBp1kjF1ntTDUds+jD+D6t7UNl5tydr1qNmj8dOpeDkpYdhpcW-14DW+w2wN9Ddpxev+VpVjpDd9QDrpgmZpDJzdKNYi8ivO-jjddModXjrDcUPeVWydJN3OZNsTeV1NdjCZX5TQJtt+YjzNld-BKBcW7NR9XN8jWRR9-NGjujr6wtf8otZ9RAFBgmC9sE4mcWjTdTvV3ysFdTkTHTJldTI5rTAhqWPTzldT85AzqZwzMtdTIlkzH1dTaJszitdTHtNyvTMWqWAzQdDTnT4dLTOzn5gmizjZyzeVmz85RzS6boGz+zMz+QBdyzCzdzOzZdnKazBFrzIz8mvVAz18QzTzbz-TzzeVFzxG8m5z-znzfFcWILJY8mIlPzjzlyOz8lHzUzs469MLTT29ezaz+95hSLuLI5mLXTpzyLYzyLqZAzRx0LELaL5xOLnz1xhztLczwDfzBLjL7TLLSzXB3T3Lxzvx7L9zXBpLazmDDLaLuD2zYrtzHLkraJAzlD0rnzBJErrLpJarPLlJzLcr6rRL-LlzTJNLurWr4LJrAra1qL6rsrwrcjyraLyjOrwr6jqznzt1mrAr+jxrzrgLaz5j9rrL1jTrOzZp1zfrNrIbCrOz3jXyBroLAT+Lwrz+Hrlz+NwbazcTsb5rqbwLcbsLqTAbPLcBYbnzeT6bpbUbazZTrraLVTibLKNG8MhK2amq0AqAuolG0KcKAQsAUAKKdAQGXg+KAQLyEGnGpKUqlAw7WG6kbyWIvZSArQxKXG8gcAmaeEGaYoG0oEQ7gQm7WafIDMoAAAJKgJQLgJkMMFgAEAAEQACyAAkuwHewAIL2oADCAAEqAJSgcL0JAJkKAAAKQWCoBmDgCyDAegfIgIAlBQeoA3ueB9CVB5qeALtLuGAaqKpTuBAEagBzvMPXpLvjtoj7sbtrtbuIQ7s4cBBkeyRHunvnuXvQq3uPvPtvtfs-uLJ-soCAcgdgcQCQf8cwdwf8eIcLCeAEZofx2LuPDyBttCp4q4dLr4cYjzuXOyckervrtth0cnSGA0d0eHvnCMcXtXusdPuvsfvfvEb7CbC8fwfgdCfQdQqiegfifIdYZEDSeguyeYcKfYfDsBByAABkoA7U5wan2IJnZ7ZnLHN77A9qnAAACo51x3aBiMJ8Wpl9B8Rjlwh0h5J6hyh8WkV8Rt7HKKmgsFRyyjR6mliD0cuxO+SoZxR1mlF89KZ8x9ezew6rwAAPKhBmDCf-uZCfABpIB2C+CkhIAecVdLkEB8pdfme9eOqgCxAvsPvcDDfQdkfidkfzdyjHv0DGDnuLBcoBfyftvapJC6pKBAA)** — the emitted design and testbench travel in the URL fragment; press **RUN** in hosted `owaveform` to inspect the waveforms.

[![verify](https://github.com/tjamescouch/sel2rtl/actions/workflows/verify.yml/badge.svg)](https://github.com/tjamescouch/sel2rtl/actions/workflows/verify.yml)

![Transformer-block proof card: compiled from SEL, proved equal to its op graph, with the same serial answer from Icarus Verilog and owaveform](docs/proof.png)

![Quantized XOR decision regions (computed via integer forward pass) alongside owaveform's simulated RTL bus transactions](docs/hero.png)

## Quickstart

Install from PyPI (`selection-calculus` and `z3-solver` come with it):

```sh
pip install sel2rtl
```

Build the first example: a program, its sidecar and a data file in, checked Verilog out ([walk-through](docs/first_build.md)).

```sh
sel2rtl build examples/first/lowpass.sel --prove
```

For a program of your own, `sel2rtl init prog.sel --data samples.json` drafts the sidecar: the streams, an 18-bit word whose no-overflow proof goes through where one exists, and the error bound, each from the data; a parameter the program solves for gets a `solve` block.

When the Verilog is written by hand, the program is still the specification: `sel2rtl golden` runs that module on the same samples and compares it with the program's answer, word for word, within a tolerance you name ([guide](docs/golden_model.md)).

```sh
sel2rtl golden examples/first/lowpass.sel --dut my_filter.v --top my_filter --port x=din --port y=dout --tolerance 4
```

To run the full verification pipelines from a checkout (Node 18+ and Icarus Verilog):

```sh
pip install -e .
git clone https://github.com/tjamescouch/owaveform ../owaveform
(cd ../owaveform && pnpm install)

python3 src/example_slice.py
python3 src/example_mpc.py
../owaveform/tools/bench/node_modules/.bin/tsx src/verify_slice.mjs
```

Without a sibling `owaveform` checkout, run `npm install` and plain `node src/verify.mjs` (`OWAVEFORM=npm` or `OWAVEFORM=checkout` selects explicitly).

## What `slice` Compiles

`src/sel2rtl/slice.py` is the single closed compiler ([`THESIS.md`](THESIS.md) T3, enforced in CI by `src/check_closed.py`). It reads a `.sel` syntax tree plus a JSON sidecar (word width, stream shapes, optional formal bounds) and lowers directly to fixed-point RTL:

- **Post-training hardware** (`pll`, `fir8`, `ss2`, `ewma`, `kelly`): SEL solves the optimization problem in software; witness scalars, vectors, or matrices bake into hardware constants and delay lines.
- **Derived on-chip learning & constrained control** (`lms4_d`, `gd_learner_d`, `mlp3`, `boxqp4`, `dispatch14`, `lmp5`, `lmp14`): `sel2rtl.derive` differentiates `@[...] E (...)` objectives symbolically on SEL's AST and emits the update recurrence `.sel` file automatically — supporting unconstrained `via sgd(step)` (including hidden ReLU layers), box-constrained `via pgd(step)` (`st u >= lo, u <= hi`), and affine-constrained `via dual_ascent(alpha[, beta]) [cap C]` (balance equality and two-sided line limits). It also differentiates cross-entropy, `xent(B x, y)`, to `softmax(B x) - onehot(y, k)`, and `via exact` emits the closed form where one exists: for a table read by `onehot`, counting, with no step size.
- **Parallel positional maps & complete SEL datapaths** (`attn4`, `mhattn4`, `route8`, `pool8`, `src/check_sel_examples.py`): compiles single-head, multi-head pre-norm, RoPE/GQA (`modern.sel`), and routed attention maps (`router.sel`, `slowrl.sel`), `Module` pipelines (`>>`, `**`, `&`, `par`), 1D–3D Clenshaw Chebyshev differential/variational witnesses (`u'`, `dx`, `dy`, `lap`), N-D tensors and prelude definitions, and exact reverse-mode `Op`-DAG automatic differentiation (`'[x]`). `src/check_sel_examples.py` makes one build from every `.sel` file in `sel/examples/files` and checks it against `sel.Program`, Icarus Verilog, and `owaveform`. That is not the same as compiling every file whole: 96 files, one build each: 11 compile a definition from the file, 64 a streamed expression written in the checker, and 21 an expression with no input, so a constant output. `diffusion/ddpm.sel` and `hello/shakespeare_mlp.sel` are checked with a smaller network than their own `net`. Taken as written, 7 of 20 functions with a recurrence or map in those files compile ([survey](docs/slice_survey.md)).
- **Tables and memories** ([`docs/tables.md`](docs/tables.md)): a table times `onehot(c, k)` is a table read, with no multiplies, and `top(...)` picks the largest entry. Under a schedule, `top` runs on a pick unit, one comparison a clock, and `"tables": ["n"]` in the schedule keeps a learned table in a block RAM in place of one register per entry: a 65-letter counting learner takes 80 clocks a letter and 362 `LUT4` on ECP5.

A sidecar with `"enable": true` gives the module an `en` input: a step is taken only on a clock where it is high, so a block can sit behind a sample strobe slower than its clock. The testbench lowers `en` on about half the clocks, and the equivalence proof covers the hold.

A register that provably only ever holds 0 or 1 is kept as one bit, and its output port stays a word. The proof is by induction over every input, wrap included, and the build report lists what it found under `one_bit_registers`. A register it cannot prove keeps its word, and so does every register of a scheduled build.

A wire is treated the same way: where the compiler can list every value a sum, product, comparison or `select` can take (up to 16 of them), it is computed on only the bits those values need, and a `select` proved to open one branch at a time joins the two with an OR, not an adder. Where it cannot, the wire is a whole word. Neither claim is trusted: `equiv.prove_emitter` proves the finished Verilog equal to the program without reading them.

Unsupported constructs are refused by name, each pinned by a test in `src/check_compiler.py`. sel's [conformance suite](https://github.com/tjamescouch/sel/tree/main/conformance), 107 small programs with their expected answers, is run by `src/check_conformance.py`: 187 of its values build, match the suite's numbers in fixed point and run bit-exact in Icarus; 32 are refused by name (18 of them because the suite says they must be); and which is which is recorded in `src/conformance_expected.json`, so a build that turns into a refusal is seen. Compiler internals and design trade-offs live in [`NOTES.md`](NOTES.md).

## Verification Stack

A missing tool never passes silently (`SEL2RTL_REQUIRE_TOOLS=1` in CI, verified by `src/check_tools.py`). Every new primitive and build runs through five independent referees:

| Referee | Script | What It Proves |
|---|---|---|
| **SEL float & KKT** | `slice.build`, `example_mpc.py` | Every hardware register tracks SEL's float64 evaluation within its sidecar error bound; constrained QPs satisfy KKT complementary slackness. |
| **3-way bit-exact RTL** | `verify_slice.mjs` | Python integer reference == Icarus Verilog == `owaveform` across all 43 slice and grid builds at production bit width. |
| **Emitter equivalence** | `example_equiv.py` | `yosys` parses the emitted `.v` to SMT2 and `z3` proves next-state + reset equality against the op graph for **all** register states and inputs (23 builds proved, sine and exp tables included: every entry, and every index read). A scheduled build is proved clock by clock (`equiv.prove_scheduled`, run by `example_map.py`). |
| **Infinite-horizon no-overflow** | `example_formal.py` | 1- and 2-tick `z3` inductive invariant proof over all streams within `formal.bounds`: 10 builds (`fir8`, `ewma`, `root`, `ratio`, `ss2`, `boxqp4`, `dcflow5`, `dispatch14`, `lmp5`, `lmp14`) prove overflow-free; unconstrained learners refuse by named register. |
| **Planted-bug falsifiability** | `tools.planted` | Nudging a constant, LUT entry, reset literal, or clock edge by 1 LSB must turn the check red. |

## Example Ladder

Stories, architecture notes, and training lessons for every rung live in [`NOTES.md`](NOTES.md):

| Rung | Highlights |
|---|---|
| **Constrained Box-QP / MPC** (`src/example_mpc.py`) | 4-actuator coupled SPD QP derived via `pgd(0.1875)` in 18-bit `Q4.14` (1 ECP5 DSP/mul), tracking 3 active-set disturbance regimes within `1.25e-4` of KKT, `z3`-proved overflow-free. |
| **Power-Grid LMP Solvers** ([`examples/grid/`](examples/grid/README.md)) | Hardware DC power flow, economic dispatch, and congested locational marginal pricing (`pjm5` reference matches published MATPOWER `10.00–39.94 $/MWh` LMPs; quadratic `pjm5q` prices line 4–5 congestion at `44.52 $/MWh` and tracks a `+50 MW` load step; derived `via dual_ascent`, $L < 2$ settling, `z3` no-overflow, and `yosys+z3` equivalence proved). |
| **Derived On-Chip Learners** (`example_derived.py`, `example_mlp.py`) | Linear LMS and a 2-layer ReLU MLP derived from `@[...] E (...)`, learning and re-learning a mid-stream target flip in fixed-point integer hardware. Downstream, [babytalk](https://github.com/tjamescouch/babytalk)'s letter-predicting parrot is built both ways: its trained table as a constant, and a learner derived `via exact` that keeps its table in a block RAM. |
| **Attention & Router Maps** (`example_map.py`, `example_router.py`) | Single-head (`transformer.sel`), 2-head pre-norm (`stories.sel`, `mhattn4`), and top-$k$ router maps (`router.sel`) compiled from the `.sel` files. The sidecar sets lengths, widths and weights: a constant there replaces the file's definition of the same name, and the build report lists it under `replaced_definitions`. `block4.sel` is a whole transformer block (`example_block_sel.py`), held to the hand-written `block4`. `attn4_s` is `attn4` with a `schedule` in its sidecar: 2 multipliers, 436 clocks a step ([docs/schedules.md](docs/schedules.md)). |
| **Signal, Control & Finance** ([`examples/slice/`](examples/slice/README.md)) | Continuous-time LQR [pendulum](NOTES.md#controller-demo-the-riccati-equation-is-a-selection) (`pend.sel`), PLL, 8-tap FIR, state-space plant, Kelly bet-sizer, Kalman-matched EWMA, and pipelined/C-slow interleaved adaptive hedge. |
| **Transformer on an ECP5 Board** ([`boards/icesugar-pro/`](boards/icesugar-pro/README.md)) | End-to-end [transformer block](NOTES.md#a-transformer-block-end-to-end) compiled from `block4.sel` onto two shared multipliers (`6` `MULT18X18D`, `56 MHz` placed-and-routed on LFE5U-25F). |

## Repository Guides

- [`NOTES.md`](NOTES.md) — compiler internals, stage history, formal boundary details, and per-rung deep dives.
- [`THESIS.md`](THESIS.md) — machine-checked completion criteria (`T1`–`T9`) and falsification conditions.
- [`docs/first_build.md`](docs/first_build.md) — the `sel2rtl build` command on a one-pole filter: the sidecar key by key, and what each check claims.
- [`docs/golden_model.md`](docs/golden_model.md) — the `sel2rtl golden` command: a hand-written module held to the program, and what that does and does not claim.
- [`docs/schedules.md`](docs/schedules.md) — schedules: one op graph on a few shared multipliers, dividers and a pick unit, and how each is proved.
- [`docs/tables.md`](docs/tables.md) — table reads, and a learned table kept in a memory.
- [`docs/slice_survey.md`](docs/slice_survey.md) — generated function-by-function report across `sel`'s 96-file examples corpus.
- [`examples/annealer/`](examples/annealer/README.md) — a spin-glass annealer: the program, what is checked at each grid size, and the waveform of a run.
- [`examples/wg_w1_equiv/`](examples/wg_w1_equiv/README.md) — another author's 7 nm netlist, checked against its stated function for every input ([report](examples/wg_w1_equiv/REPORT.md)).
- [`docs/plan.md`](docs/plan.md) — a plan: four kinds of design to optimise for the iCESugar-Pro's ECP5.
- [`docs/storyteller.md`](docs/storyteller.md) — a design, not yet built: what sel2rtl needs before babytalk's transformer can come from SEL.
- [`owl/product.md`](owl/product.md) — product specification, component contracts, and behavior specs (part of [omnicompile](https://github.com/tjamescouch/omnicompile)).

## License

[MIT](LICENSE).
