# Schedules: one op graph, N shared multipliers

The design (C2.1) and what its first version does (C2.2). The assignment is made
in `src/sel2rtl/schedule.py`, the Verilog in `slice.emit_scheduled`, and the proof
in `equiv.prove_scheduled`. `src/example_map.py` builds attn4 this way as `attn4_s`.

## Why

slice gives every operation its own hardware and finishes a step in one clock.
attn4, four positions of four numbers, needs 336 multiplies and 16 divides that
way. The LFE5U-25F has 28 multiplier blocks.
Its unrolled area is not known: yosys had not finished synthesising it for the ECP5
after 20 minutes. The hand-written block4 is the nearest measured case: 256
multiplier blocks and 135% of the chip's logic.

## What you write

One field in the sidecar. The `.sel` file does not change.

    "schedule": {"multipliers": 2, "dividers": 2}

Without the field, a build is exactly what it is today.

## What the build does

slice lowers the program to the same op graph as now. A new pass then assigns
each operation a unit and a clock, and the emitter writes that machine:

- **N multiply-and-add lanes.** Each takes one term of a sum per clock, rounds
  it as the unrolled build does, and adds it up. Plain additions skip the
  multiplier. Addition wraps, so the order of the terms cannot change the answer.
- **Dividers, one table unit, one compare unit.** A divider takes one clock per
  bit instead of one very long clock.
- **One square root unit**, built only when the program takes a root. It also
  takes one clock per bit of the answer, and rounds to nearest.
- **One pick unit**, built only when the program takes a `top`. It reads one
  value a clock and keeps the best so far and its position, so `top` over k
  values is k clocks. The first of equal values wins, as in the unrolled
  compare chain, and the compare is the chain's own (the wrapped difference
  is positive). Before this unit a `top` ran as that chain on the lanes:
  1,932 clocks for `top(x + e)` over 65 values, 268 with it.
- **A table port**, built only when the sidecar names a table: state that
  changes one column a step lives in a memory of its own. docs/tables.md.
- **A ROM of weights.** The constants the lanes multiply by and add are
  not in the schedule's rows: a row names a weight by its address, in the
  field that otherwise names a word of the memory, and the weight is there
  the next clock. A sum's weights sit side by side in the order it reads
  them, and a run that occurs again is kept once, so a row of a matrix is
  stored once however many positions use it. The proof covers the contents.
- **A constant-table unit**, built only when the program reads a constant
  matrix at a onehot (`Emb onehot(c, 65)`, in a recurrence). The tables sit
  end to end in one ROM; a row of the schedule names where a table row
  starts and how long it is, the unit adds the index, and the entry is there
  two clocks later. A read off its table lands on word 0, which is 0, as in
  SEL. The proof covers the ROM's contents: z3 is asked that the entry at
  that address is the entry SEL's reading gives, for every index.
- **A memory for intermediate values**, in block RAM, copied once per read port, with one
  write per clock. A word is used again once the last operation that reads it has, so
  the memory is as deep as the most values needed at one time, up to 4,096 words,
  and never under 128, so that a small one is still a block RAM and not LUTs.
- **A step counter and a ROM** holding the assignment. Timing never depends on
  the data.

The assignment is made three times and the shortest kept. A pick or a sum reads its
operands one a clock, so it can start before the last of them is written. The
first assignment ignores that, as every build before it did. The second counts
an operand that is read late as less urgent and lets its reader start early.
The third takes the ready operation that comes first in the program, not the
one with the most work behind it; for a chain of matrix products that is the
shortest. Each is then tightened: every operation moves to the earliest clock
its operands and its unit allow, in the same order. No build gets longer; attn4
went from 436 clocks to 435 with the second and to 397 with the third, and the
counting parrot of docs/tables.md from 144 to 80.

The values a sum or a pick reads one after another get neighbouring words of
the memory, in the order they are read, and a sum's weights are neighbours in
their ROM. So the rows of a sum differ only by addresses that go up by one.
Nothing uses that yet (docs/storyteller.md, step 4). It costs words when many
values are alive at once: 1,584 for the 1,100-value test where the lowest free
word took 1,165.

A scheduled build has `start` and `done`. Inputs are held until `done`, and all
registers change together on it, so one `start` is one SEL step and learners work
the same way as attention. block4 already works this way. Builds without a
schedule keep their one-clock interface.

## What it costs

attn4 on two lanes and two dividers, built, then placed on the LFE5U-25F-6 with
three seeds (yosys and nextpnr, `src/example_fmax.py`):

| Multiplier blocks | Block RAMs | LUTs | Median clock | Clocks per step |
|---|---|---|---|---|
| 2 of 28 | 11 of 56 | 1,314 | 65.8 MHz | 397 |

That is 6.0 us a step at 65.8 MHz and 15.9 us at the board's 25 MHz.

The table below is the estimate the choice was made from: clocks per step, from a
scheduling model run on the real op graphs before anything was built. It said 464
for the build that took 435 then and takes 397 now.

| Lanes | Dividers | attn4 | mhattn4 (two heads, with norm) |
|---|---|---|---|
| 1 | 1 | 867 | 1,363 |
| 2 | 1 | 695 | 1,333 |
| **2** | **2** | **464** | **704** |
| 4 | 2 | 422 | 702 |
| 4 | 4 | 308 | 472 |
| 8 | 4 | 311 | 471 |

**Dividers are the limit, not multipliers.** Past two lanes, more lanes buy almost
nothing unless dividers are added too. That is why the field names both.

## How it is checked

1. **Same integers.** Every register matches the existing integer reference at
   each `done`, in Icarus and owaveform. SEL still referees the floats.
2. **The assignment is right.** The compiler replays the ROM on symbols instead of
   numbers and compares the result with the op graph. This is exact and needs no
   solver.
3. **The hardware follows the assignment.** For each clock, z3 gets one small
   question: if memory holds the values the assignment says, does it still after
   this clock? Every stored value is an opaque symbol. A result is tied to its
   operands only in the clock that computes it.

Step 3 was the riskiest part of the design, and it finishes: attn4 is 438 questions
and takes a few seconds. One of them covers the divider for every operand: by
induction over its quotient bits, the result is the truncated quotient. The square
root unit gets the same treatment when there is one. Every
question also checks that its assumptions can hold together.

What the exp table contains is a question of its own: every entry is the integer
reference's when the first clock begins, and no clock writes it.

Not covered by the proof: inputs that change between `start` and `done`.

`src/example_map.py` plants faults in the assignment and in the Verilog, among them
another operand address, a read one clock too early, a dropped term, and a register
that changes before `done`. Each must be caught. `src/check_compiler.py` schedules
200 random programs and compares their integers, and proves ten of them as Verilog.

## Refused by name in the first version

`schedule` together with `pipeline` or `interleave`; a count below one; sine, log
and unclamped exp; more than 4,096 values needed at one time. (Until 2026-12-21
each value kept a word of its own for the whole step, 1,024 in all.) Square root was on
this list until 2026-12-20. With it, the whole transformer block (`block4.sel`) is
632 clocks on two lanes and two dividers, proves, and is the core the board
build uses (`boards/icesugar-pro`).

## What this settles for T6

Sharing units is the execution technique T6 asks for: the sidecar says how, and the
`.sel` model is unchanged. THESIS.md suggests cached decoding but leaves the choice
open. Sharing comes first because it is what puts attention on the board; cached
decoding stays open as a later schedule.

## What this replaces

`block_seq.py`, a hand-written engine for this one model, ran block4 through one
shared multiplier in about 6,000 clocks. It was deleted on 2026-12-20: attention,
layernorm and MLP compose in slice (C2.3), and a schedule produces its replacement.

**The test of this design was that block4 needs no new scheduler code.** It needed
one thing, the square root unit that the first version refused by name.

Not chosen: giving each value its own register and steering wires between them
(with hundreds of operations on a few units, the steering would outgrow the
units).
