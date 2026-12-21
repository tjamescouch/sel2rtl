# The storyteller: babytalk's whole transformer from SEL

A design, not yet built. babytalk's `synth/gen_lm.py` is the last file
downstream that writes a design as Verilog by hand (its `closed.json`
burn-down list; THESIS.md T3). It emits `talk_lm.v`: the 34,112-weight
transformer of `src/models/talk.sel`, 16 letters of context, 64 features, a
Gumbel-max sampler, and a loop that feeds each sampled letter back in. This
says what sel2rtl needs before that chip can come from SEL, in what order,
and what James has to decide first.

## What already works

The model itself. A small `talk` with every part of the real one (the
embedding as a table read, positions, causal attention, the relu layer with
its biases, layer norm, the readout) compiles today, with no change to
sel2rtl, from this text:

    talk(cs) = y
      where h[i] = Emt onehot(cs[i][0], V) + P[i]
            z[i] = h[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq h[i]) . (Wk h[j]))] (Wv h[j])
            o[i] = z[i] + W2 relu(W1 z[i] + b1) + b2
            y[i] = Wo ln(o[i])

Measured (scratch runs, Q13.11, random weights, sel `9c4a9d3`, Icarus 13.0;
each build passed its Icarus bench bit for bit):

| letters, features, key, hidden, vocabulary | build | clocks a step | values kept | program ROM | worst error against SEL |
|---|---|---|---|---|---|
| 4, 4, 2, 8, 5 | one clock a step | 1 | | | 0.0023 |
| 4, 4, 2, 8, 5 | 1 multiplier, 1 divider | 1,283 | 445 | 115,290 bits | 0.0023 |
| 4, 8, 4, 16, 17 | 1 multiplier, 1 divider | 3,861 | 909 | 374,323 bits | 0.0050 |
| 8, 16, 8, 32, 65 | 1 multiplier, 1 divider | refused: 5,241 values, the memory holds 1,024 | | | |

The mask is 100 where the file has 1e9, which does not fit the word. At
this size it removes a future position just as well: its weight is under
the exponential table's cutoff, so it is exactly zero in the hardware.

## What the full size needs

16 letters, 64 features, 32 key features, 128 hidden, 65 letters of
vocabulary. For the answer at the last position that is 122,624 multiplies
a letter over 34,112 weights; the hand-written chip takes about 126,000
clocks a letter on one multiplier, so the clock count is not the problem.
Four things are, in the order they are hit:

1. **The answer at one position.** A map returns all 16 positions, and
   `y = Wo ln(o[15])` is refused today ("the answer must be one of its
   single-position definitions"). The chip needs only the last, which is a
   quarter of the multiplies of all 16.
2. **The memory.** A schedule keeps every weight and every intermediate
   value in one memory of at most 1,024 words, one block RAM. The model has
   34,112 weights and a few thousand values. The weights need a ROM of
   their own, as deep as it has to be; the values a wider address.
3. **The program.** The schedule's ROM holds one row a clock, 90 to 97 bits
   wide in the builds above. At 122,624 clocks that is about 12 million
   bits; the LFE5U-25F has about 1 million in block RAM. The hand-written
   chip has no such ROM because a matrix times a vector is a counted loop.
   The schedule needs the same: a row that says "repeat this multiply-and-add
   over a row of the weight ROM and a run of values", with counters for the
   two addresses. The row count then follows the number of matrix rows
   (about 2,500), not the number of multiplies.
4. **The proof.** `prove_scheduled` asks z3 one question a clock. At
   122,624 clocks that does not finish. With loops, the question for a loop
   is asked once, for one pass and for the step from one pass to the next,
   as the table port's index decoder is proved once and used at every read.

And two that are about the chip around the model, not the model:

5. **The loop.** The window of 16 letters is state: each sampled letter
   enters and the oldest leaves. That is a recurrence, and a map is not
   allowed to sit inside one today.
6. **The sampler.** The chip adds Gumbel noise to each logit and takes the
   largest (`top`, which exists, with the pick unit). The noise comes from a
   16-bit shift register with feedback and a 256-entry table. SEL has no
   exclusive-or and no bit shift, so that register cannot be written in SEL
   today.

## What is decided

James, 2026-12-20: a different story from the same seed is acceptable, and
the noise comes in on a port.

- **The noise is an input.** The chip takes 65 numbers a letter on a port
  and the testbench drives them from the same shift register `qref.py`
  uses. That closes the burn-down without touching the language, but the
  chip is not self-contained: on a board something has to drive the port.
  When the board work (T7) needs that, a small hand-written shift register
  goes beside the chip, wired to the port and listed in `closed.json` as
  the one exception. Not chosen: exclusive-or and shifts in SEL, a syntax
  change for one use; or a noise source sel2rtl picks for itself, whose
  noise would not be SEL's.
- **The reference changes, and says so.** sel2rtl's integers are not
  `qref.py`'s: a 4,097-entry exponential table against 1,024, a square root
  against a table and one Newton step, no saturation rails. The chip will
  tell a different story from the same seed. The pinned story becomes the
  one sel2rtl's integer model tells, and every build is held to SEL's float
  answer as all builds are. `qref.py` stays as an independent integer model
  of the same network; what is compared with it is how often the two pick
  the same letter without noise, not the text.
- **The word.** `talk_lm.v` is 32 bits throughout with clamps that make
  each product provably fit. sel2rtl refuses a build whose constants do not
  fit and proves no-overflow where it can; for this build the claim would
  be "no overflow on the corpus windows run", stated as that, until the
  interval proof is tried on it.

## Order of work

Each line is one PR with its own test and planted fault.

1. ~~The answer at one position of a map.~~ Done: 673 clocks for one
   position of the small `talk` against 1,261 for all four.
2. ~~A map inside a recurrence, so the window can slide.~~ Done: 24
   letters from a 4-letter window, SEL's letters exactly.
3. ~~A table read on a schedule, and a value memory deeper than 1,024
   words that reuses a word once nothing reads it.~~ Done: the same 24
   letters on a schedule, 541 clocks each, proved; the half-size model
   keeps 1,180 words where it made 6,405 values.
4. The program as loops (below). This is the large one, and it is three
   PRs, not one.
5. The full-size build, its testbench, and babytalk's PR: `gen_lm.py` off
   the burn-down list, `talk_lm.v` from `synth/chips/`.

## What was measured after steps 1 and 2

The small `talk` at three sizes, last position only, one multiplier and one
divider (scratch runs, 2026-12-21, the memory limit lifted to see past it):

| letters, features | clocks a step | values kept | program ROM | runs | row shapes |
|---|---|---|---|---|---|
| 4, 8 | 2,193 | 500 | 0.20 Mbit | 829 | 55 |
| 8, 16 | 16,748 | 2,735 | 1.81 Mbit | 3,789 | 111 |
| 16, 32 | 71,420 | 6,405 | 8.14 Mbit | 11,307 | 124 |

A run is a stretch of rows alike but for their addresses and weights; a row
shape is a row with those left out. Three things follow, and two of them
correct what is written above.

- **The weights are not in the value memory.** A weight is a number in the
  program row that multiplies by it, 24 bits of a 114-bit row. What fills
  the value memory is every intermediate result, each in a word of its own
  that is never used again. So the memory needs reuse, not a second ROM,
  and the weights need a ROM because the program has to stop carrying them.
- **Runs alone are not enough.** A sum is one run, and its first and last
  rows are runs of their own, so there are about two runs a value: 11,307
  at half size, perhaps 25,000 at full size. At 70 bits a run that is 1.75
  million bits, beside 0.55 million for the weights, on a chip with about 1
  million. The saving has to come from the level above: a matrix times a
  vector is the same few runs repeated once a row of the matrix, with every
  address moved on by a fixed amount.
- **There are few row shapes**: 124 at half size, growing slowly. So a
  program row can be a shape number, a count, and the starting addresses.

Step 4 is then:

- **4a. Weights in a ROM, and vectors side by side.** A lane takes its
  constant from a weight ROM at an address in the row. A vector's values
  get neighbouring words, in the order a sum reads them. After this the
  rows of a sum differ only by addresses that go up by one. Nothing is
  compressed yet; the build is the same machine with one more ROM.
  The weights' half is done: the half-size model has 10,583 weights in
  their ROM, its 10,800 or so stored once each, and its rows are 83 bits
  for 114, so its program is 6.0 Mbit for 8.1. The memory's half is done
  too: the values a sum reads are neighbours in the order it reads them.
- **4b. The program as loops.** The row stream is written as a small
  program: play these rows `n` times, adding these steps to these
  addresses each time, nested two deep. A decoder in the chip plays it
  back into the same row stream as before, so everything after the
  decoder is unchanged. That the stored program expands to the planner's
  row stream is checked by expanding it, every row; that the decoder's
  hardware does what the expansion does is one small proof.
- **4c. The proof, once a shape.** The clock-by-clock proof treats stored
  values as symbols already. Two clocks with the same row shape ask the
  same question with different addresses, so it is asked once for each
  shape and each kind of step from one shape to the next.

### 4b as written above does not work (measured 2026-12-22)

With 4a in, the sliding-window model was scheduled at three sizes (scratch
runs; the embedding is a table read here, so the clocks are fewer than in
the table above) and its rows were written as nested loops by a search that
allows any block of rows to repeat with any constant steps:

| letters, features | clocks a letter | rows alike but for steps of 0 or 1 | left after nested loops |
|---|---|---|---|
| 4, 8 | 1,231 | 705 | 471 |
| 8, 16 | 6,174 | 2,307 | 1,592 |
| 16, 32 | 33,990 | 10,346 | 7,196 |

A sum does become one run. But the runs do not repeat: 7,196 of 10,346 are
left at half size, and at about 100 bits each that is 0.7 Mbit there and
several times the chip at full size. Splitting the row into one track a
unit, so that a compare does not break a sum's pattern, leaves 7,257. Two
causes, both in how a flat op graph is scheduled:

- **The order.** The planner takes whichever operation is ready and most
  urgent (or first in the program). For `Wv h[j]` that is one row of the
  matrix against every position, then the next row; each position's vector
  is wherever it was put.
- **The places.** A vector's words are neighbours, but where one vector is
  relative to the next (position j and j+1) follows from when each was
  first written, so the step from one to the next is not constant.

The model itself is regular: about 36 matrix products and a few hundred
vector operations a letter. The schedule would be that short if the
planner scheduled a matrix product as one thing. So 4b becomes:

- **4b-1. A sum is one row.** A row carries a count; the lane repeats it
  that many clocks, its addresses going up by one. This is the run above:
  33,990 rows become 10,346 at half size. Small, and the decoder is a
  counter.
- **4b-2. A matrix product is one operation.** The planner finds the sums
  that read the same vector against neighbouring rows of weights, keeps
  them together in row order, and gives their results neighbouring words.
  The row then carries a second count. This needs the planner to know
  about vectors, which today it does not; it is the large part.
- **4b-3.** The same for the element-by-element operations (a relu over 64
  values), which are most of what is left.

Each step is measured the same way before the next is built, and the table
above is the baseline.

Lowering the half-size model to an op graph took 38 seconds and scheduling
it 1 second, so the planner is not a limit at full size; the proof would
be, without 4c.

## What is not decided

- Whether this is worth doing before T7. It closes babytalk's burn-down
  list; it does not tick a THESIS.md box by itself, since T3's open box is
  about refusals.
