# Tables: state that lives in a memory

A design, not yet built. It is what babytalk's two parrot chips need before
they can come from SEL source, and what THESIS.md T8 asks for ("tables are ROM
or logic and memories are macros").

## Why

A derived learner over a table changes one column of it per step. sel2rtl
derives both of the parrot's learners from one objective
(`derive`, `via sgd(step)` and `via exact`):

    loss = @[B: [65, 65]] E (xent(B onehot(c, 65), y))

slice gives every table entry its own register and rebuilds all of them every
clock. Measured on the derived programs at 65 letters:

| | registers | multiplies | exp and divide |
|---|---|---|---|
| counting rule (`via exact`) | 4,225 | 4,225 | none |
| gradient step (`via sgd`) | 4,225 | 12,675 | 65 of each |

The hand-written chip (`babytalk/synth/gen_parrot.py`) holds the table in one
memory and spends 66 clocks a letter: one write, then a 65-entry scan for the
best next letter.

Scheduled builds (docs/schedules.md) do not close the gap as they are:

- their memory holds one step's intermediate values at addresses fixed in the
  schedule's ROM. State that lasts between steps is still registers, and no
  address can depend on the data;
- the pick alone is too slow there. `top` over 65 values, scheduled today:
  1,917 clocks and 891 of the 1,024 memory words.

## What you write

One more field in the sidecar's schedule. The `.sel` file does not change.

    "schedule": {"multipliers": 1, "dividers": 1, "tables": ["n"]}

`n` names a matrix recurrence in the program. Without the field a build is
exactly what it is today.

## What qualifies as a table

Checked on the lowered program, and refused by name otherwise:

1. **Every write is to one column.** Entry (i, j) of the next table is the old
   entry plus `A_i * onehot(c, m)[j]`, where `A_i` does not depend on j. Both
   derived updates have this shape: the counting rule with
   `A_i = onehot(y, k)[i]`, the gradient step with
   `A_i = -step * (softmax(...)[i] - onehot(y, k)[i])`.
2. **Every read is of one column:** `n onehot(c', m)`.
3. **The table is not an output.** A chip cannot show 4,225 words. The program
   returns what it computes from a column, such as `top(n onehot(c, m))`.

## What the build does

Two new units beside the lanes, dividers and compare unit:

- **A table port.** One block-RAM memory per table, holding k * m words. A
  *fetch* copies entry (i, c) into the step's own memory; a *store* copies a
  word back to (i, c). The row i comes from the schedule's ROM, as every
  address does today. The column comes from a word of the step's memory that
  holds the index, truncated toward zero as `onehot` does. Fetches read the
  table as it was when the step began; stores land together at `done`, as
  register updates do.
- **A pick unit.** It takes one value per clock and keeps the largest so far
  and its position: the scan the hand-written chip does. `top` over k values
  is k clocks. The first of equal values wins, as in slice's `top`.

A step then runs as: fetch the columns the program reads; compute with the
existing units; pick; store the columns the program writes.

Where `A_i` is itself `v * onehot(y, k)[i]`, as in the counting rule, only
entry (y, c) can change, and the build stores that one word.

## What it should cost

An estimate, to be replaced by measurements when built. For the counting
parrot at 65 letters:

| step | clocks |
|---|---|
| fetch entry (y, c), add one, store it | about 5 |
| fetch the 65 entries of the new letter's column | 65 |
| pick | 65 |

About 140 clocks a letter if fetch and pick do not overlap, and about 70 if
the pick takes each word as it is fetched. The hand-written chip takes 66.
Memory: 4,225 words of 16 bits, four of the LFE5U-25F's 56 block RAMs.

The gradient-step parrot adds a 65-entry softmax per letter (65 table
lookups for exp, one sum, 65 divides at one clock per bit) and 65 stores:
roughly 2,000 to 2,500 clocks a letter on one divider.

## How it is checked

The three existing referees, each extended:

1. **Same integers.** The integer model stays as it is: one register per
   entry. Icarus and owaveform compare the chip's outputs with it at every
   `done`. A testbench also reads the memory back at the end and compares
   every entry.
2. **The assignment is right.** Replaying the ROM on symbols, an entry of the
   table after the step must equal the op graph's value for that entry in
   two cases, which together cover every index: the entry's column is the
   written one (`onehot(c, m)[j]` is 1), and it is not (0, and the entry must
   come out unchanged). Both are exact rewrites, no solver.
3. **The hardware follows the assignment.** One z3 question per clock, as
   today, with the table as an array symbol: a fetch reads the address the
   assignment names, a store writes it, and nothing else changes.

Planted faults that must be caught: a fetch from the next column, a store to
the next row, a store one step early, a pick that keeps the last of equal
values, and a write that also changes a second entry.

## Refused by name in the first version

A table written at two columns in one step; a read that is not a whole
column; a table that is also an output; `tables` without a schedule; more
than one table (talk's network needs several, and comes after the parrot).

## What this does not settle

- **Weights that do not change.** The trained parrot's table is a constant,
  and #25 already builds it as logic. A constant table too large for logic
  wants a ROM in block RAM, read through the same port. Not designed here.
- **Loops and memory reuse** for talk's whole network: the step's memory
  still gives each value its own word, with 1,024 in all.

## The test of this design

Both parrot chips build from `babytalk/src/models/parrot.sel`'s objective and
a sidecar, agree with `gen_parrot.py`'s integer reference on every published
prediction, and `gen_parrot.py` leaves babytalk's `closed.json`.
