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

Each line is one PR with its own test and planted fault. The first three
are small and useful without the rest.

1. The answer at one position of a map.
2. A map inside a recurrence, so the window can slide. Test: the small
   `talk` above generating 40 letters with the noise as a stream.
3. Weights in a ROM of their own, and a value memory deeper than 1,024.
4. Counted loops in the schedule for a matrix times a vector, with the
   proof asked once a loop. This is the large one, the size of the table
   port.
5. The full-size build, its testbench, and babytalk's PR: `gen_lm.py` off
   the burn-down list, `talk_lm.v` from `synth/chips/`.

## What is not decided

- Whether this is worth doing before T7. It closes babytalk's burn-down
  list; it does not tick a THESIS.md box by itself, since T3's open box is
  about refusals.
