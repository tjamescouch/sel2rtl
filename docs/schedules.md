# Schedules: one op graph, N shared multipliers

Design for C2.1. Nothing here is built yet. James approves it before C2.2 starts.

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
- **A block RAM for intermediate values**, copied once per read port, with one
  write per clock.
- **A step counter and a ROM** holding the assignment. Timing never depends on
  the data.

A scheduled build has `start` and `done`. Inputs are held until `done`, and all
registers change together on it, so one `start` is one SEL step and learners work
the same way as attention.

## What it should cost

Clocks per step, from a scheduling model run on the real op graphs. It counts
loading, pipeline delay and the single write port. It is an estimate, not a build.

| Lanes | Dividers | attn4 | mhattn4 (two heads, with norm) |
|---|---|---|---|
| 1 | 1 | 867 | 1,363 |
| 2 | 1 | 695 | 1,333 |
| **2** | **2** | **464** | **704** |
| 4 | 2 | 422 | 702 |
| 4 | 4 | 308 | 472 |
| 8 | 4 | 311 | 471 |

**Dividers are the limit, not multipliers.** Past two lanes, more lanes buy almost
nothing unless dividers are added too. That is why the field names both. attn4
would start at two and two: 464 clocks is 19 us at the board's 25 MHz, if it meets
that clock.

## How it is checked

1. **Same integers.** Every register matches the existing integer reference at
   each `done`, in Icarus and owaveform. SEL still referees the floats.
2. **The assignment is right.** The compiler replays the ROM on symbols instead of
   numbers and compares the result with the op graph. This is exact and needs no
   solver.
3. **The hardware follows the assignment.** For each clock, z3 gets one small
   question: if memory holds the values the assignment says, does it still after
   this clock? Multiply, divide and table results are opaque symbols here, and each
   unit is proved against its definition separately.

The exp table stays the named gap it already is in the unrolled attn4. Step 3 is
the riskiest part of the design. If it does not finish, the build reports unknown
and C2.2 names the gap.

Planted faults that must be caught: a swapped operand address, a read one clock
too early, a dropped term, and a register that changes before `done`.

## Refused by name in the first version

`schedule` together with `pipeline` or `interleave`; a count below one; sine, log,
square root and unclamped exp; values that outgrow the RAM. mhattn4 needs square
root, so it follows attn4.

## What this replaces

`block_seq.py` already runs block4 through one shared multiplier, in about 6,000
clocks. It is written for that one model. Once attention, layernorm and MLP
compose in slice (C2.3), a schedule should produce its replacement, and C2.4 can
delete it. **The test of this design is that block4 then needs no new scheduler
code.** If it does, T6 records that as a finding.

Not chosen: giving each value its own register and steering wires between them
(with hundreds of operations on a few units, the steering would outgrow the
units), and cached decoding (it saves repeated work between steps but does not
make one step fit).

## For James to decide

1. **Does sharing multipliers count as T6's "real execution technique"?** THESIS.md
   suggests cached decoding. I recommend yes: it is what puts attention on the
   board. Cached decoding would stay open as a later schedule.
2. **Is `start`/`done` acceptable for scheduled builds?** The one-clock builds keep
   their interface. I recommend yes; block4 already works this way.
