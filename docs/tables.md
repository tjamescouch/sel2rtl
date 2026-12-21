# Tables: state that lives in a memory

The design, and what its first version does. The table is recognised and
scheduled in `src/sel2rtl/schedule.py` (`_tables`, `plan`), checked there
(`_check_table`), written out by `slice.emit_scheduled` and proved by
`equiv.prove_scheduled`. `check_compiler.py` `table_port` builds both of the
parrot's derived learners this way. It is what babytalk's two parrot chips
need before they can come from SEL source, and what THESIS.md T8 asks for
("tables are ROM or logic and memories are macros").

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

Checked on the lowered program, and refused by name otherwise. Nothing rests
on this recognition being right: the check below compares what it leads to
with the op graph, entry by entry.

1. **Every write is to one column.** Entry (i, j) of the next table is the old
   entry plus `A_i * onehot(c, m)[j]`, where `A_i` does not depend on j. Both
   derived updates have this shape: the counting rule with
   `A_i = onehot(y, k)[i]`, the gradient step with
   `A_i = -step * (softmax(...)[i] - onehot(y, k)[i])`.
2. **Every read is of one column:** `n onehot(c', m)`.
3. **The table is not an output.** A chip cannot show 4,225 words. The program
   returns what it computes from a column, such as `top(n onehot(c, m))`.
   The entries get no ports, and a float check that names one is refused.
4. **It starts at zero**, in the first version.

A program can read state only from the step before (`n[t-1]`), so every read
is of the table as the step began.

## What the build does

Two new units beside the lanes, dividers and compare unit:

- **A table port.** One block-RAM memory per table, holding k * m words. A
  *fetch* copies entry (i, c) into the step's own memory; a *store* copies a
  word back to (i, c). The row i comes from the schedule's ROM, as every
  address does today. The column comes from a word of the step's memory that
  holds the index, truncated toward zero as `onehot` does. Off the table a
  fetch is 0 and a store does nothing, as `onehot` is all zeros there.
  Fetches read the table as it was when the step began: every store waits
  for the step's last fetch. (The design first said stores land together at
  `done`; nothing outside the chip can tell the two apart, and this needs no
  buffer.) `rst` leaves the memory as it is; it is zero when configured.
- **A pick unit.** It takes one value per clock and keeps the largest so far
  and its position: the scan the hand-written chip does. `top` over k values
  is k clocks. The first of equal values wins, as in slice's `top`.

A step then runs as: fetch the columns the program reads; compute with the
existing units; pick; store the columns the program writes.

Where `A_i` is itself `v * onehot(y, k)[i]`, as in the counting rule, only
entry (y, c) can change, and the build stores that one word: the port takes
its row from a word of the step's memory too.

## What it costs

Measured, on one lane and one divider, for the two learners `derive` writes
from the parrot's objective at 65 letters, each with
`pred = top(table onehot(c, 65))` as its output:

| | clocks a letter | step memory | check |
|---|---|---|---|
| counting rule (`via exact`), 18 bits | 80 | 72 words | 3 s |
| gradient step (`via sgd`), Q8.10 | 3,011 | 849 words | 27 s |

The counting parrot is 65 fetches, 65 compares and one store. The compares
run a few clocks behind the fetches (they ran after them, 144 clocks, until
the scheduler learned to overlap the two); the hand-written chip takes 66
clocks. Icarus agrees with the integer reference on every prediction and on all
4,225 entries of the memory, and the build is proved (82 questions, 12 s).
yosys `synth_ecp5`: 692 cells, of them 362 LUTs, 227 flip-flops, 15 block
RAMs (the table's depth is rounded up to 8,192 words) and 2 multiplier
blocks. As registers the same program is 4,225 words of flip-flops
and a multiply for each.

The gradient-step parrot spends its clocks on 65 divides at one clock a bit.
It has not been simulated or proved at 65 letters; at 5 letters it is 239
clocks and is both.

## How it is checked

The three existing referees, each extended:

1. **Same integers.** The integer model stays as it is: one register per
   entry. The rows are run on integers and compared with it, and Icarus
   compares the chip's outputs with it at every `done`. The testbench also
   reads the memory at the end and compares every entry.
2. **The assignment is right.** An index either truncates to one position of
   its `onehot` or to none, so a step is one of finitely many cases: 66 for
   an index over 65 positions. In each case every `onehot` entry is 1 or 0
   and every fetch is one old entry or 0. Both sides, the rows run on
   symbols and the op graph, are rewritten that way, exactly, and must be
   equal: the outputs, every entry a store reaches, and every entry whose
   equation holds a `onehot` that is 1. The rest are compared in the case
   where no index is on the table. No solver.
   That an index and `onehot`'s compares pick the same position is tried on
   every word of the format, once (`schedule._decoder`); a format where they
   differ, such as 65 positions in Q7.11, is refused.
3. **The hardware follows the assignment.** One z3 question per clock, as
   before, with the memory as an array: the port keeps the address the
   assignment names, a fetch reads it, a store writes it and nothing else,
   and outside a step and under `rst` the memory stays as it is.

Not covered: owaveform has not been run on a table build.

Planted faults, each caught (`check_compiler.py` `table_port`): a fetch from
the next column; a store to the next row; a store that also changes a second
entry; a store off the table that lands; a read off the table that is not 0;
an index rounded down where `onehot` rounds toward zero; a row that is not
checked against the table's height; a store let through under `rst`; a store
one clock early and a row naming another row of the table (both in the
ROM); and one wrong entry in the memory, in simulation. The pick unit's
faults are in `pick_unit`.

## Refused by name in the first version

A table written at two columns in one step; a read that is not a whole
column; a float check on an entry; a table that does not start at zero; a
table that is never written; a table read more than one step back; a format
that cannot index it; more than one table (talk's network needs several, and
comes after the parrot).

## What this does not settle

- **Weights that do not change.** The trained parrot's table is a constant,
  and #25 already builds it as logic. A constant table too large for logic
  wants a ROM in block RAM, read through the same port. Not designed here.
- **Loops** for talk's whole network (docs/storyteller.md). The step's memory
  reuses its words since 2026-12-21 and holds 4,096.

## The test of this design

Not met yet: the builds above are sel2rtl's own. Both parrot chips build from `babytalk/src/models/parrot.sel`'s objective and
a sidecar, agree with `gen_parrot.py`'s integer reference on every published
prediction, and `gen_parrot.py` leaves babytalk's `closed.json`.
