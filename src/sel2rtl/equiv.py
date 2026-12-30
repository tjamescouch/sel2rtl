"""equiv: the emitted Verilog equals the op graph, for ALL values.

The float-shadow and bit-exact checks hold the emitter on test streams;
this pass closes the remaining gap with a one-step equivalence proof.
Each slice build is one combinational step between registers, so a
single-step check is a COMPLETE proof of the machine:

    yosys reads the emitted Verilog -- its own, independent
    interpretation of the text's semantics -- and exports the
    transition relation to SMT2; this module renders the lowered op
    graph to SMT2 in canonical full-width form; z3 then shows that for
    EVERY register state and EVERY input value (all 2^n of them, no
    declared bounds needed: both sides wrap identically), every
    register's next state agrees.

Planted bugs must be caught for the proof to count: the driver flips
one constant, one reset value, and the clock edge in the Verilog text
and requires each check to fail (F111: the rst=0 proof alone never
looks at the reset branch, and yosys's transition relation abstracts
the edge).

A register the emitter keeps as one bit is read here through its port, a
word that is 0 or 1.0 for either value of the bit. "Every register state"
is then every state the hardware has, and a next value that is not 0 or
1.0 has no bit to match it, so a register narrowed wrongly fails.

A lookup table (sine, exp, log) is a memory filled by an initial block.
Three questions cover it. Every entry the memory starts with is the entry
the integer reference computes, and no clock writes it. Every index the op
graph reads with is inside the table. And with one table on both sides,
whatever it holds, the next states agree. A table read is thus proved for
every word its argument can take, not sampled.

What a question assumes narrows the states it speaks of, so an assumption
is made only where it cannot hide a fault of the Verilog: it is proved by a
question of its own, or it says something of a symbol that is free, whose
definition is then a goal. Nothing is ever assumed of a wire.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


from sel2rtl import slice as sl  # noqa: E402
from sel2rtl.tools import need  # noqa: E402


SINB = sl.SINN.bit_length() - 1      # bits of an index into the sine table


def _bv(v: int, w: int) -> str:
    return "#b" + format(v & ((1 << w) - 1), f"0{w}b")


def _reset_eqs(d, top):
    """Under rst=1 every register's next state is its base value: the
    regs take their declared base, the input and register delay lines
    take 0 and the delayed register's base (F111 -- the rst=0 proof
    alone never looks at the reset branch)."""
    w, f = d.width, d.frac
    eqs = []
    for n, _, b in d.regs:
        eqs.append(f"(= (|{top}_n r_{n}| sp) {_bv(sl._mask(sl._q(b, f), w), w)})")
    for p, dd in d.sdelay.items():
        for j in range(1, dd + 1):
            eqs.append(f"(= (|{top}_n d_{p}_{j}| sp) {_bv(0, w)})")
    base_of = {n: b for n, _, b in d.regs}
    for n, dd in d.rdelay.items():
        bl = _bv(sl._mask(sl._q(base_of[n], f), w), w)
        for j in range(1, dd + 1):
            eqs.append(f"(= (|{top}_n dr_{n}_{j}| sp) {bl})")
    return eqs


def _eqs(d, top, rend):
    eqs = []
    for n, op, _ in d.regs:
        eqs.append(f"(= (|{top}_n r_{n}| sp) {rend.ev(op)})")
    for p, dd in d.sdelay.items():
        eqs.append(f"(= (|{top}_n d_{p}_1| sp) (|{top}_n in_{p}| s))")
        for j in range(2, dd + 1):
            eqs.append(f"(= (|{top}_n d_{p}_{j}| sp) "
                       f"(|{top}_n d_{p}_{j - 1}| s))")
    for n, dd in d.rdelay.items():
        eqs.append(f"(= (|{top}_n dr_{n}_1| sp) (|{top}_n r_{n}| s))")
        for j in range(2, dd + 1):
            eqs.append(f"(= (|{top}_n dr_{n}_{j}| sp) "
                       f"(|{top}_n dr_{n}_{j - 1}| s))")
    return eqs


def _tables(d) -> dict:
    """The lookup tables a build of `d` carries, by the name of their memory,
    with the words the integer reference reads from them."""
    w, f = d.width, d.frac
    has = lambda *kinds: any(sl._has_kind(op, k) for _, op, _ in d.regs  # noqa: E731
                             for k in kinds)
    out = {}
    if has("sin"):
        out["slut"] = sl._sin_lut(f)
    if has("exp", "expf"):
        out["elut"] = sl._exp_lut(f)
    if has("log"):
        out["llut"] = sl._log_lut(f)
        out["lscale"] = [sl._mask(v, w) for v in sl._log_scale(w, f)]
    return out


def _table_eqs(name, words, mem, ab, w) -> list[str]:
    """`mem` holds `words`. A word too wide for the memory is a mismatch,
    never its low bits."""
    lim = 1 << (w - 1)
    return [f"(= (select {mem} {_bv(j, ab)}) {_bv(v, w)})"
            if -lim <= v < lim else "false" for j, v in enumerate(words)]


class _Render:
    """Render Ops to SMT2 define-funs over the yosys state datatype.
    Shared subgraphs (the lowering reuses Op objects) become one
    definition each, so the text stays linear in the graph size."""

    def __init__(self, d, top, cuts=None, tables=None):
        self.tables = tables or {}   # memory -> (the reference's words, address bits)
        self.facts: list[str] = []   # what is true of a table whose words are those
        self.cuts = cuts or {}       # id(op) -> (what to prove equal to it, what then stands for it)
        self.cut_goals: list[str] = []
        self.d, self.top, self.w, self.f = d, top, d.width, d.frac
        self.defs: list[str] = []
        self.memo: dict[int, str] = {}
        self.n = 0

    def acc(self, name: str) -> str:
        return f"(|{self.top}_n {name}| s)"

    def _def(self, body: str, width: int) -> str:
        self.n += 1
        name = f"|g_{self.n}|"
        self.defs.append(f"(define-fun {name} ((s |{self.top}_s|)) "
                         f"(_ BitVec {width}) {body})")
        return f"({name} s)"

    def _part(self, op, what: str, body: str, bits: int, fits=None) -> str:
        """A value on the way to op's own, cut where the emitter names a wire
        for it. `fits` says of a value what is true of this one: a goal, asked
        of the definition here. Where the wire was cut to a free symbol the
        rest may rely on it. That hides nothing: take the first wire along
        the Verilog that broke it. All it reads kept to it, so its goal holds,
        and makes it equal to a value that fits. Where the wire was not cut,
        the same assumption would drop the very states in which the Verilog
        is wrong, so it is not made."""
        e = self._def(body, bits)
        if fits:
            self.cut_goals.append(fits(e))
        if (id(op), what) in self.cuts:
            made, e_ = self.cuts[id(op), what]
            self.cut_goals.append(f"(= {made} {e})")
            e = e_
            if fits and e_ != made:
                self.facts.append(fits(e))
        return e

    def _read(self, op, what: str, table: str, i: str, bits: int) -> tuple:
        """The table's entry at an unsigned index of that many bits, and what
        stands for the index, which is inside the table. An entry inside it
        is between the table's least and greatest word: so say the table's
        contents, which are a question of their own."""
        words, ab = self.tables[table]
        last = len(words) - 1
        i = self._part(op, what, i, bits,
                       lambda x: f"(bvule {x} {_bv(last, bits)})")
        at = (i if bits == ab else f"((_ extract {ab - 1} 0) {i})" if bits > ab
              else f"((_ zero_extend {ab - bits}) {i})")
        e = self._def(f"(select |table {table}| {at})", self.w)
        self.facts.append(f"(=> (bvule {i} {_bv(last, bits)}) (and "
                          f"(bvsge {e} {_bv(min(words), self.w)}) "
                          f"(bvsle {e} {_bv(max(words), self.w)})))")
        return e, i

    def _exp_at(self, op, x: str) -> str:
        """The exp table at x, a value of 2w + 32 bits: the nearest entry,
        the first below the table and the last above it."""
        f, ew = self.f, 2 * self.w + 32
        t = self._def(f"(bvsub {x} {_bv(sl._q(sl.EXPLO, f), ew)})", ew)
        i = self._def(f"(bvashr (bvadd (bvmul {t} "
                      f"{_bv(sl._q(sl.EXPN / -sl.EXPLO, f), ew)}) "
                      f"{_bv(1 << (2 * f - 1), ew)}) {_bv(2 * f, ew)})", ew)
        top = _bv(sl.EXPN, ew)
        ix = (f"((_ extract {sl.EXPB - 1} 0) (ite (bvslt {t} {_bv(0, ew)}) "
              f"{_bv(0, ew)} (ite (bvsgt {i} {top}) {top} {i})))")
        return self._read(op, "i", "elut", ix, sl.EXPB)[0]

    def _expf(self, op, a: str) -> str:
        """slice._expf_q: exp(x) = 2^k exp(r), the table read at r and its
        entry shifted, saturated at the top. 2w + 32 bits hold every value
        on the way, so these are the reference's integers."""
        w, f, ew = self.w, self.f, 2 * self.w + 32
        zero = _bv(0, ew)
        ln2 = _bv(sl._q(math.log(2.0), f), ew)
        x = self._def(f"((_ sign_extend {ew - w}) {a})", ew)
        k0 = self._def(f"(bvadd (bvashr (bvmul {x} "
                       f"{_bv(sl._q(1.0 / math.log(2.0), f), ew)}) "
                       f"{_bv(2 * f, ew)}) (ite (bvsgt {x} {zero}) "
                       f"{_bv(1, ew)} {zero}))", ew)
        r0 = self._def(f"(bvsub {x} (bvmul {k0} {ln2}))", ew)
        up = f"(bvsgt {r0} {zero})"
        k = self._part(op, "k", f"(ite {up} (bvadd {k0} {_bv(1, ew)}) {k0})", ew,
                       # so that -k is not k: the shift is by -k
                       lambda x: f"(distinct {x} {_bv(1 << (ew - 1), ew)})")
        r = self._def(f"(ite {up} (bvsub {r0} {ln2}) {r0})", ew)
        base = self._def(f"((_ sign_extend {ew - w}) {self._exp_at(op, r)})", ew)
        most = _bv((1 << (w - 1)) - 1, ew)
        big = self._def(f"(bvshl {base} {k})", ew)
        big = f"(ite (or (bvsge {k} {_bv(w - 1, ew)}) (bvsge {big} {most})) {most} {big})"
        sh = self._def(f"(bvneg {k})", ew)
        small = (f"(ite (bvsge {sh} {_bv(w, ew)}) {zero} (bvashr (bvadd "
                 f"(bvashr {base} (bvsub {sh} {_bv(1, ew)})) {_bv(1, ew)}) "
                 f"{_bv(1, ew)}))")
        return (f"((_ extract {w - 1} 0) (ite (= {k} {zero}) {base} "
                f"(ite (bvsgt {k} {zero}) {big} {small})))")

    def _log(self, op, a: str) -> str:
        """slice._log_q_raw: ln(2^p) + ln(1 + i / LOGN), with p the place of
        the leading one and i the bits below it; 0 for a word that is not
        positive, where the reference has no answer."""
        w, n = self.w, self.w + sl.LOGB
        p = _bv(0, 8)
        for bit in range(1, w - 1):
            p = f"(ite (= ((_ extract {bit} {bit}) {a}) #b1) {_bv(bit, 8)} {p})"
        scale, p = self._read(op, "p", "lscale", p, 8)
        pos = f"(bvsgt {a} {_bv(0, w)})"
        wide = lambda x, m: f"((_ zero_extend {n - m}) {x})" if n > m else x  # noqa: E731
        i = (f"((_ extract {sl.LOGB - 1} 0) (bvlshr (bvshl "
             f"{wide(f'(ite {pos} {a} {_bv(0, w)})', w)} {_bv(sl.LOGB, n)}) "
             f"{wide(p, 8)}))")
        frac, _ = self._read(op, "i", "llut", i, sl.LOGB)
        return f"(ite {pos} (bvadd {scale} {frac}) {_bv(0, w)})"

    def _sqrt(self, a: str) -> str:
        # the restoring recurrence at the emitter's widths, rounded to
        # nearest; example_sqrt.py holds it to math.isqrt on every
        # non-negative Q6.10 word
        w, f = self.w, self.f
        k = (w + f + 1) // 2
        x = self._def(f"(ite (bvslt {a} {_bv(0, w)}) {_bv(0, 2 * k)} (bvshl "
                      f"((_ zero_extend {2 * k - w}) {a}) {_bv(f, 2 * k)}))",
                      2 * k)
        rem, root = _bv(0, k + 2), _bv(0, k)
        for i in range(k - 1, -1, -1):
            m = self._def(f"(concat ((_ extract {k - 1} 0) {rem}) "
                          f"((_ extract {2 * i + 1} {2 * i}) {x}))", k + 2)
            t = self._def(f"(concat {root} {_bv(1, 2)})", k + 2)
            ge = f"(bvuge {m} {t})"
            rem = self._def(f"(ite {ge} (bvsub {m} {t}) {m})", k + 2)
            root = self._def(f"(concat ((_ extract {k - 2} 0) {root}) "
                             f"(ite {ge} {_bv(1, 1)} {_bv(0, 1)}))", k)
        up = f"(bvugt {rem} ((_ zero_extend 2) {root}))"
        return (f"(bvadd ((_ zero_extend {w - k}) {root}) "
                f"(ite {up} {_bv(1, w)} {_bv(0, w)}))")

    def ev(self, op) -> str:
        if id(op) in self.memo:
            return self.memo[id(op)]
        w, f = self.w, self.f
        k = op.kind
        if k == "const":
            e = _bv(sl._mask(sl._q(op.a, f), w), w)
        elif k == "in":
            e = self.acc(f"in_{op.a}") if not op.b else self.acc(f"d_{op.a}_{op.b}")
        elif k == "reg":
            e = self.acc(f"r_{op.a}") if not op.b else self.acc(f"dr_{op.a}_{op.b}")
        elif k == "add":
            e = f"(bvadd {self.ev(op.a)} {self.ev(op.b)})"
        elif k == "sub":
            e = f"(bvsub {self.ev(op.a)} {self.ev(op.b)})"
        elif k == "neg":
            e = f"(bvneg {self.ev(op.a)})"
        elif k == "relu":
            a = self.ev(op.a)
            e = f"(ite (bvslt {a} {_bv(0, w)}) {_bv(0, w)} {a})"
        elif k == "rom":
            # the case statement: entry j when the index truncates to j
            a = self.ev(op.a)
            e = _bv(0, w)
            for j in reversed(range(len(op.b))):
                v = _bv(sl._mask(sl._q(op.b[j], f), w), w)
                lo = (f"(bvsgt {a} {_bv(-(1 << f), w)})" if j == 0
                      else f"(bvsge {a} {_bv(j << f, w)})")
                hi = f"(bvslt {a} {_bv((j + 1) << f, w)})" if ((j + 1) << f) < (1 << (w - 1)) else "true"
                e = self._def(f"(ite (and {lo} {hi}) {v} {e})", w)
        elif k in ("rnghi", "rnglo"):
            # xorshift32 on the state the two halves hold, as SEL defines it
            lo = f - sl.RNG_BITS
            x = self._def("(concat " + " ".join(
                f"((_ extract {f - 1} {lo}) {self.ev(h)})" for h in (op.a, op.b)) + ")", 32)
            for shift, by in (("bvshl", 13), ("bvlshr", 17), ("bvshl", 5)):
                x = self._def(f"(bvxor {x} ({shift} {x} {_bv(by, 32)}))", 32)
            half = f"((_ extract {'31 16' if k == 'rnghi' else '15 0'}) {x})"
            e = f"(bvshl ((_ zero_extend {w - sl.RNG_BITS}) {half}) {_bv(lo, w)})"
        elif k == "zgate":
            c, x = self.ev(op.a), self.ev(op.b)
            e = f"(ite (= {c} {_bv(0, w)}) {_bv(0, w)} {x})"
        elif k == "floor":
            a = self.ev(op.a)
            e = a if f == 0 else f"(bvand {a} {_bv(~((1 << f) - 1), w)})"
        elif k == "mul":
            # canonical full width: exact 2w-bit product, round to
            # nearest, arithmetic shift, take the low word -- precisely
            # the reference's _mask((a*b + half) >> f, w)
            a = f"((_ sign_extend {w}) {self.ev(op.a)})"
            b = f"((_ sign_extend {w}) {self.ev(op.b)})"
            p = self._part(op, "p", f"(bvmul {a} {b})", 2 * w)
            e = (f"((_ extract {w - 1} 0) (bvashr (bvadd {p} "
                 f"{_bv(1 << (f - 1), 2 * w)}) {_bv(f, 2 * w)}))")
        elif k == "step":
            a = self.ev(op.a)
            e = (f"(ite (bvsgt {a} {_bv(0, w)}) "
                 f"{_bv(1 << f, w)} {_bv(0, w)})")
        elif k == "div":
            # (a << F) / b as the emitter writes it: bvsdiv truncates
            # toward zero exactly as Verilog's signed '/', and the
            # zero-divisor mux makes the divider's own b = 0 value
            # irrelevant on both sides
            wf = w + f
            a = f"((_ sign_extend {f}) {self.ev(op.a)})"
            num = f"(bvshl {a} {_bv(f, wf)})"
            b = f"((_ sign_extend {f}) {self.ev(op.b)})"
            q = self._part(op, "q", f"(ite (= {self.ev(op.b)} {_bv(0, w)}) "
                           f"{_bv(0, wf)} (bvsdiv {num} {b}))", wf)
            e = f"((_ extract {w - 1} 0) {q})"
        elif k == "sqrt":
            e = self._sqrt(self.ev(op.a))
        elif k == "sin":
            # the turn's fraction, 1024 to a turn, whole turns dropped
            n = max(w, 2 * f + SINB)
            x = (f"((_ sign_extend {n - w}) {self.ev(op.a)})" if n > w
                 else self.ev(op.a))
            i = (f"((_ extract {2 * f + SINB - 1} {2 * f}) (bvmul {x} "
                 f"{_bv(sl._q(sl.SINN / (2 * math.pi), f), n)}))")
            e = self._read(op, "i", "slut", i, SINB)[0]
        elif k == "exp":
            e = self._exp_at(op, f"((_ sign_extend {w + 32}) {self.ev(op.a)})")
        elif k == "expf":
            e = self._expf(op, self.ev(op.a))
        elif k == "log":
            e = self._log(op, self.ev(op.a))
        else:
            raise sl.Refuse(f"equiv cannot yet render '{k}'")
        if id(op) in self.cuts:
            made, e_ = self.cuts[id(op)]
            self.cut_goals.append(f"(= {made} {e})")
            e = e_
        self.memo[id(op)] = self._def(e, w)
        return self.memo[id(op)]


def _cut(smt2: str, top: str, wires: dict, w: int) -> tuple[str, dict]:
    """Make each named wire's value an uninterpreted function of the
    state, keeping its definition as |sym_def|. A multiplier or divider
    fed by a square root is then proved equal for EVERY value of the
    root, and the root's own definition is proved against the op graph
    as a separate goal; by induction along the graph the two give the
    original claim. A select joined by an OR is cut too, so that what
    reads it need not see that the OR is the sum. An uninterpreted
    symbol only adds behaviours, so a cut can cost a proof but never
    grant one.

    A narrow wire's word is not a value of its own in the export but
    padding around one, and what reads it may rely on that padding. It is
    proved equal to its op just the same, and then the wire itself, not a
    free symbol, stands for the op: a multiplier it feeds is then the same
    multiplier on both sides. Both halves of its pair are then the same
    text, which is how _part knows that nothing may be assumed of it. So
    it is with a wire that is an input or a register, which has no
    definition to keep."""
    cuts, done = {}, {}
    for key, wire in wires.items():
        # the names are the emitter's; the text may be another's, with a wire
        # of that name and another width, which is then no place to cut
        wire, bits = wire if isinstance(wire, tuple) else (wire, w)
        m = re.search(rf"\(define-fun \|{top}_n {wire}\| \(\(state "
                      rf"\|{top}_s\|\)\) (\(_ BitVec {bits}\)) "
                      rf"\(\|({top}#\d+)\| state\)\)", smt2)
        if m and m[2] in done:               # a second name for one wire
            cuts[key] = done[m[2]]
            continue
        if m is None or f"(define-fun |{m[2]}| " not in smt2:
            if f"(define-fun |{top}_n {wire}| ((state |{top}_s|)) (_ BitVec {bits}) " in smt2:
                cuts[key] = (f"(|{top}_n {wire}| s)",) * 2
            continue
        sort, sym = m.groups()
        head = f"(define-fun |{sym}| ((state |{top}_s|)) {sort}"
        assert smt2.count(head) == 1, head
        smt2 = smt2.replace(
            head, f"(declare-fun |{sym}| (|{top}_s|) {sort})\n"
                  f"(define-fun |{sym}_def| ((state |{top}_s|)) {sort}")
        cuts[key] = done[sym] = (f"(|{sym}_def| s)", f"(|{sym}| s)")
    return smt2, cuts


def _z3_bin() -> str:
    # pip's z3-solver ships a z3 CLI next to the running interpreter
    cand = pathlib.Path(sys.executable).parent / "z3"
    if cand.exists():
        return str(cand)
    found = shutil.which("z3")
    if found:
        return found
    raise RuntimeError("no z3 binary (pip install z3-solver provides one)")


def _one_edge(verilog: str) -> bool:
    """Every event the text waits for is the rising edge of clk. yosys's
    transition relation has one step for all of them, whatever they are."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", verilog, flags=re.S)
    events = ["".join(x.strip("()").split()) for x in
              re.findall(r"@\s*(\([^)]*\)|\*|[\w.]+)", text)]
    clocked = [x for x in events if x != "*"]
    return bool(clocked) and all(x == "posedgeclk" for x in clocked)


def _split(netlist: dict, top: str, mems) -> dict:
    """Give every read of these memories a copy of its own, with the same
    first contents and the same writes, so that it holds the same words on
    every clock. Returns the copies by the memory they stand for."""
    module = netlist["modules"][top]
    cells, held = module["cells"], module["memories"]
    copies = {m: [m] for m in mems}
    for mem in copies:
        mine = {n: c for n, c in cells.items() if c["type"].startswith("$mem")
                and c["parameters"]["MEMID"].lstrip("\\") == mem}
        reads = [n for n, c in mine.items() if c["type"].startswith("$memrd")]
        for k, read in enumerate(reads[1:], 2):
            copy = f"{mem}__read{k}"
            assert copy not in held and copy not in module["netnames"], copy
            copies[mem].append(copy)
            held[copy] = held[mem]
            for n, c in mine.items():
                if n not in reads:
                    cells[f"{n}__read{k}"] = {**c, "parameters": {
                        **c["parameters"], "MEMID": "\\" + copy}}
            cells[read]["parameters"]["MEMID"] = "\\" + copy
    return copies


def _export(verilog: str, top: str, td: str, mems) -> tuple | None:
    """yosys's transition relation, and the names each of `mems` has in it.
    All reads of a memory are one cell there, which a table whose entry leads
    to its own index would feed itself: then each read gets a copy. None when
    a loop is left, which is the Verilog's own."""
    at = pathlib.Path(td)
    (at / "m.v").write_text(verilog)

    def yosys(script):
        return subprocess.run(["yosys", "-q", "-p", script], cwd=td,
                              capture_output=True, text=True)
    # proc only, no optimizer: width-narrowing (wreduce) reshapes
    # multipliers, and proving two differently-shaped multipliers equal is
    # the classic bit-blast cliff. The claim checked is yosys's
    # INTERPRETATION of the text (frontend + process semantics), not its
    # optimizer. -norom: proc_rom would turn a table's case statement into a
    # memory whose contents write_smt2 does not carry, so the proof would see
    # a free table; the mux tree is the text
    read = (f"read_verilog m.v; hierarchy -top {top}; proc -norom; memory_collect; ")
    write = "write_smt2 -wires m.smt2"
    loop = "Found logic loop"
    copies = {m: [m] for m in mems}
    r = yosys(read + write)
    if r.returncode and loop in r.stderr:
        r = yosys(read + "memory_unpack; write_json m.json")
        if r.returncode == 0:
            netlist = json.loads((at / "m.json").read_text())
            copies = _split(netlist, top, mems)
            (at / "m.json").write_text(json.dumps(netlist))
            r = yosys("read_json m.json; memory_collect; " + write)
            if r.returncode and loop in r.stderr:
                return None
    if r.returncode:
        raise RuntimeError(f"yosys failed on {top}:\n{r.stderr[-2000:]}")
    return (at / "m.smt2").read_text(), copies


def prove_emitter(name: str, verilog: str, d) -> dict:
    """Prove next-state equality between the emitted Verilog (as yosys
    reads it) and the lowered op graph, for all register states and all
    input values -- once with rst=0 against the op graph, once with
    rst=1 against every register's base value (F111). Returns a report
    dict with status 'proved' | 'FAILED' | 'unknown' | 'skipped' |
    'gap'."""
    top = name
    # yosys's transition relation abstracts the clock edge (it relates
    # states per clock event, whichever edge is active), so the active
    # edge is held on the text: the emitter's contract is posedge clk
    # in every always block, and a negedge edit must not prove (F111)
    if not _one_edge(verilog):
        return {"name": name, "status": "FAILED",
                "verdict": "clock edge: every always block must be "
                           "@(posedge clk); yosys's transition relation "
                           "abstracts the edge, so it is checked on the text"}
    if need("yosys", f"{name}: emitted Verilog == op graph") is None:
        return {"name": name, "status": "skipped", "why": "yosys not installed"}
    with tempfile.TemporaryDirectory() as td:
        exported = _export(verilog, top, td, _tables(d))
        if exported is None:
            return {"name": name, "status": "gap", "why":
                    "yosys finds a loop with no register in it, and so gives "
                    "no transition relation to prove"}
        model, copies = exported

        wires: dict = {}
        sl.emit_verilog(d, wires)
        smt2_text, cuts = _cut(model, top, wires, d.width)
        tables, held = {}, []
        for mem, words in _tables(d).items():
            for copy in copies[mem]:
                m = re.search(rf"\(define-fun \|{top}_m {copy}\| \(\(state \|{top}_s\|\)\) "
                              r"\(Array \(_ BitVec (\d+)\) \(_ BitVec (\d+)\)\)", smt2_text)
                if m is None or int(m[2]) != d.width:
                    return {"name": name, "status": "FAILED", "verdict":
                            f"the Verilog has no table {mem} of {d.width}-bit words"}
                tables[mem] = (words, int(m[1]))
                held.append(f"(= (|{top}_m {copy}| s) |table {mem}|)")
        try:
            rend = _Render(d, top, cuts, tables)
            eqs = _eqs(d, top, rend) + rend.cut_goals
        except sl.Refuse as e:
            return {"name": name, "status": "gap", "why": str(e)}

        # only the tables' own question looks at what the memories start with
        init = re.search(rf"^\(define-fun \|{top}_i\| .*?^\)\)", smt2_text, re.S | re.M)
        settled = smt2_text.replace(init[0], "") if tables and init else smt2_text

        def check(rst_lit: str, body_eqs: list[str], defs: list[str],
                  facts: list[str] = [], model: str = settled,
                  few: int = 32) -> str:
            """unsat when every equation holds. They are asked a few dozen at
            a time, and one at a time where that has no quick answer: the
            claim is the same, and z3 sees few operations at once."""
            def ask(eqs, seconds):
                return _answer(_z3("\n".join([
                    model,
                    *[f"(declare-const |table {mem}| (Array (_ BitVec {ab}) "
                      f"(_ BitVec {d.width})))" for mem, (_, ab) in tables.items()],
                    *defs,
                    f"(declare-const s |{top}_s|)",
                    f"(declare-const sp |{top}_s|)",
                    f"(assert (|{top}_t| s sp))",
                    f"(assert {rst_lit})",
                    *[f"(assert {x})" for x in facts],
                    "(assert (not (and " + " ".join(eqs) + ")))",
                    "(check-sat)",
                ]), seconds))

            bad: list[str] = []

            def some(eqs):
                if bad:                      # one that fails settles it
                    return
                got = ask(eqs, 60 if len(eqs) > 1 else 300)
                if got == "timeout" and len(eqs) > 1:
                    for eq in eqs:
                        some([eq])
                elif got != "unsat":
                    bad.append(got)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(some, [body_eqs[i:i + few] for i in
                                     range(0, len(body_eqs), few)]))
            return ("sat" if "sat" in bad else bad[0]) if bad else "unsat"

        run = f"(not (|{top}_n rst| s))"
        if d.enable:
            # a step when en is high; with en low every register keeps its
            # value, the delay lines included
            still = [f"(= (|{top}_n {r}| sp) (|{top}_n {r}| s))" for r in
                     [f"r_{n}" for n, _, _ in d.regs]
                     + [f"d_{p_}_{j}" for p_, dd in d.sdelay.items()
                        for j in range(1, dd + 1)]
                     + [f"dr_{n}_{j}" for n, dd in d.rdelay.items()
                        for j in range(1, dd + 1)]]
            asked = [("enable: some register does not keep its value while "
                      "en is low",
                      (f"(and {run} (not (|{top}_n en| s)))", still, []))]
            run = f"(and {run} (|{top}_n en| s))"
        else:
            asked = []
        asked += [("", (run, eqs, rend.defs, held + rend.facts)),
                  ("reset: some register does not take its base value under "
                   "rst=1", (f"(|{top}_n rst| s)", _reset_eqs(d, top), []))]
        for mem, copy in ((m, c) for m in tables for c in copies[m]):
            words, ab = tables[mem]
            asked.append((
                f"table {mem}: an entry is not the reference's, or a clock "
                "writes it",
                ("true", _table_eqs(mem, words, f"(|{top}_m {copy}| s0)", ab, d.width)
                 + [f"(= (|{top}_m {copy}| s) (|{top}_m {copy}| sp))"],
                 [f"(declare-const s0 |{top}_s|)"], [f"(|{top}_i| s0)"],
                 smt2_text, len(words) + 1)))
        for what, question in asked:
            verdict = check(*question)
            if verdict != "unsat":
                return {"name": name, "status": "FAILED" if verdict == "sat"
                        else "unknown",
                        "verdict": f"{verdict} ({what})" if what else verdict}
    n_regs = len(d.regs) + sum(d.sdelay.values()) + sum(d.rdelay.values())
    out = {"name": name, "status": "proved", "registers": n_regs,
           "claim": "for every register state and every input "
                    "value, the emitted Verilog (as yosys reads "
                    "it) and the op graph compute the same next "
                    "state; under rst=1 every register takes its "
                    "base value; the active edge (posedge clk) is "
                    "held on the text"}
    if tables:
        out["tables"] = {mem: len(words) for mem, (words, _) in tables.items()}
        out["claim"] += ("; every table entry is the reference's from the "
                         "start and is never written")
    return out


# ------------------------------------------------------- scheduled builds
class _Step:
    """yosys's transition relation as plain expressions. In the export every
    register is a function of an abstract state; here each is a constant, or
    the value the question says it holds, and its next value is the
    expression `_t` equates with it. The meaning is yosys's; only the
    plumbing that hides it from z3's simplifier is gone."""

    def __init__(self, smt2: str, top: str, ab: int):
        self.top, self.ab = top, ab
        relation = re.search(rf"^\(define-fun \|{top}_t\| .*?^\)\)",
                             smt2, re.S | re.M).group(0)
        self.next = {}
        for node_id, const_val, reg in re.findall(
            rf"^  \(= (?:(?:\(\|({top}#[\d#]+)\| state\))|(#b[01]+|true|false)) "
            rf"\(\|({top}#[\d#]+)\| next_state\)\)", relation, re.M):
            self.next[reg] = (True, node_id) if node_id else (False, const_val)
        assert len(self.next) == relation.count("next_state)"), \
            "a line of yosys's transition relation was not understood"
        self.model, self.sort, self.reg = [], {}, {}
        for line in smt2[:smt2.index(relation)].splitlines():
            m = re.match(rf"\(declare-fun \|({top}#[\d#]+)\| \(\|{top}_s\|\)"
                         r" (.*)\) ; ", line)
            if m:
                self.sort[m[1]] = m[2]
                line = (f"(define-fun |{m[1]}| ((state |{top}_s|)) {m[2]} "
                        f"|now {m[1]}|)")
            # a wire that is a declared value, or a slice of one: yosys may
            # export several inputs or flags as a single word
            m = re.match(rf"\(define-fun \|{top}_[nm] (\w+)\| \(\(state "
                         rf"\|{top}_s\|\)\) (?:Bool|\(.*?\)) (?:\(= )?"
                         rf"(?:\(\(_ extract (\d+) (\d+)\) )?"
                         rf"\(\|({top}#[\d#]+)\| state\)\)?(?: #b1\))?\)$",
                         line)
            if m and m[4] in self.sort:
                self.reg[m[1]] = (m[4], m[2] and (int(m[2]), int(m[3])))
            self.model.append(line)
        self.sorts = [x for x in self.model if x.startswith("(declare-sort")]
        self.model = [x for x in self.model if not x.startswith(
            ("(declare-sort", ";"))]

    def _as(self, sort, val):
        """A one-bit value where yosys kept a Bool."""
        if sort != "Bool":
            return val
        return {"#b1": "true", "#b0": "false"}.get(val, f"(= {val} #b1)")

    def question(self, symbols, given, facts, want) -> str:
        """Two answers. sat: the registers in `given` can hold their values
        while the definitions in `facts` are true, so the second answer is
        about something. unsat: then every register in `want` gets its
        value."""
        now, words, slices = {}, [], {}
        for reg, val in given:
            if isinstance(reg, tuple):
                words.append((reg[0], val))
                continue
            at, part = self.reg[reg]
            if part:
                slices.setdefault(at, {})[part] = val
                continue
            assert at not in now, reg
            now[at] = self._as(self.sort[at], val)
        out = list(self.sorts) + [f"(declare-const {n} {sort})"
                                  for n, sort in symbols.items()]
        for at, parts in slices.items():
            top = int(re.match(r"\(_ BitVec (\d+)\)", self.sort[at])[1]) - 1
            word = []
            for (hi, lo), val in sorted(parts.items(), reverse=True):
                assert hi <= top, "two wires share a bit"
                if hi < top:
                    out.append(f"(declare-const |rest {at} {top}| "
                               f"(_ BitVec {top - hi}))")
                    word.append(f"|rest {at} {top}|")
                word.append(val)
                top = lo - 1
            if top >= 0:
                out.append(f"(declare-const |rest {at} {top}| "
                           f"(_ BitVec {top + 1}))")
                word.append(f"|rest {at} {top}|")
            assert at not in now
            now[at] = word[0] if len(word) == 1 else f"(concat {' '.join(word)})"
        if words:
            at = self.reg["mem"][0]
            out.append(f"(declare-const before {self.sort[at]})")
            now[at] = "before"
            for a, val in words:
                now[at] = f"(store {now[at]} {_bv(a, self.ab)} {val})"
        for at, sort in self.sort.items():
            out.append(f"(define-fun |now {at}| () {sort} {now[at]})"
                       if at in now else f"(declare-const |now {at}| {sort})")
        out += self.model + [f"(declare-const s |{self.top}_s|)"]
        goals = []
        for reg, val in want:
            at, part = self.reg["mem" if isinstance(reg, tuple) else reg]
            nxt_is_state, nxt_val = self.next[at]
            after = f"(|{nxt_val}| s)" if nxt_is_state else nxt_val
            if isinstance(reg, tuple):
                after = f"(select {after} {_bv(reg[0], self.ab)})"
            if part:
                after = "((_ extract {} {}) {})".format(*part, after)
            else:
                val = self._as(self.sort[at], val)
            goals.append(f"(= {after} {val})")
        return "\n".join(out + [f"(assert {x})" for x in facts] + [
            "(check-sat)",
            "(assert (not (and true " + " ".join(goals) + ")))",
            "(check-sat)"])


class _Clock:
    """One clock of a scheduled build as a question for z3: where the
    datapath holds what schedule.clock says before the edge, does it after?

    Every value is a constant of its own, v<form>. What a unit makes during
    this clock is tied to its operands by the operation's definition; every
    other value stays opaque. A definition may be used in any clock because
    one form has one meaning, so no clock has to look back at another."""

    def __init__(self, p, top):
        self.p, self.top = p, top
        self.w, self.f = p.d.width, p.d.frac
        self.names: dict[str, str] = {}

    def sym(self, name, sort_bits):
        self.names[name] = f"(_ BitVec {sort_bits})"
        return name

    def v(self, A, i):
        c = A.value(i)
        return _bv(c, self.w) if c is not None else self.sym(f"v{i}", self.w)

    def prod(self, A, ab):
        return self.sym("p{}_{}".format(*ab), 2 * self.w)

    def index(self, i):
        return self.sym(f"ix{i}", sl.EXPB)

    def div(self, A, a, b, j):
        """The divider's registers j bits into a / b."""
        w, n = self.w, self.p.div_clocks()
        va, vb = self.v(A, a), self.v(A, b)
        mag = lambda x: f"(ite (bvslt {x} {_bv(0, w)}) (bvneg {x}) {x})"  # noqa: E731
        bit = f"((_ extract {w - 1} {w - 1}) (bvxor {va} {vb}))"
        zero = f"(ite (= {vb} {_bv(0, w)}) #b1 #b0)"
        return {"nq": self.sym(f"nq{a}_{b}_{j}", n),
                "rem": self.sym(f"rem{a}_{b}_{j}", w),
                "den": mag(vb), "neg": bit, "zero": zero,
                "cnt": _bv(n - j, n.bit_length())}, mag(va)

    def root(self, A, a, j):
        """The root unit's registers j bits into the root of a."""
        B = self.p.root_clocks()
        return {"rn": self.sym(f"rn{a}_{j}", 2 * B),
                "rq": self.sym(f"rq{a}_{j}", B),
                "rr": self.sym(f"rr{a}_{j}", B + 1),
                "rc": _bv(B - j, B.bit_length())}

    def state(self, A, s) -> list[tuple]:
        """The datapath registers that hold something, with their values. A
        memory word is ((address,), value)."""
        out, p = [], self.p
        for k in range(p.lanes):
            for reg, key in (("x", "x"), ("y", "y"), ("z", "y2"),
                             ("acc", "acc")):
                if s[key][k] is not None:
                    out.append((f"{reg}{k}", self.v(A, s[key][k])))
            if s["p"][k] is not None:
                out.append((f"p{k}", self.prod(A, s["p"][k])))
            if s["kq"][k] is not None and p.weights:
                out.append((f"wq{k}", _bv(sl._mask(s["kq"][k], self.w),
                                          self.w)))
        for reg, key in (("g", "P"), ("h", "Q"), ("cmp", "cmp"),
                         ("tab", "tab")):
            if s[key] is not None and (key != "tab" or self.table):
                out.append((reg, self.v(A, s[key])))
        if s["ix"] is not None and self.table:
            out.append(("ix", self.index(s["ix"])))
        if p.rom and s["ri"] is not None:
            out.append(("ri", self.rom_at(A, *s["ri"])))
        if p.rom and s["rv"] is not None:
            out.append(("rov", self.v(A, s["rv"])))
        for i in range(p.dividers):
            if s["div"][i]:
                out += [(f"{reg}{i}", val) for reg, val in
                        self.div(A, *s["div"][i])[0].items()]
        if s["root"]:
            out += list(self.root(A, *s["root"]).items())
        if s["pv"] is not None:
            out.append(("pv", self.v(A, s["pv"])))
        if s["pk"]:
            out += [("kbest", self.v(A, s["pk"][0])),
                    ("kidx", self.v(A, s["pk"][1]))]
        if p.table:
            flag = lambda ok: f"(ite {ok} #b1 #b0)"  # noqa: E731
            if s["ta"] is not None:
                a, ok = self.at(A, s["ta"])
                out += [("ta", a), ("tv", flag(ok))]
            if s["tq"] is not None:
                a, ok = self.at(A, s["tq"])
                out += [("tq", f"(select T0 {a})"), ("tv2", flag(ok))]
            out.append(("tbl", self.tbl(A, s["tb"])))
        out += [((a,), self.v(A, i)) for a, i in s["mem"].items()]
        out += [(f"o{o}", self.v(A, i)) for o, i in s["o"].items()]
        return out

    def whole(self, v):
        """A word's whole part, toward zero, as onehot truncates an index."""
        w, f = self.w, self.f
        return (f"(bvashr (ite (bvslt {v} {_bv(0, w)}) (bvadd {v} "
                f"{_bv((1 << f) - 1, w)}) {v}) {_bv(f, w)})")

    def at(self, A, where):
        """(address, on the table?) of the table port at (row, column)."""
        w, tb = self.w, self.p.table
        row, col = where
        inside = lambda x, n: (f"(bvsge {x} {_bv(0, w)}) "  # noqa: E731
                               f"(bvslt {x} {_bv(n, w)})")
        c = self.whole(self.v(A, col))
        ok = inside(c, tb["m"])
        if isinstance(row, tuple):
            r = self.whole(self.v(A, row[1]))
            ok += " " + inside(r, tb["k"])
        else:
            r = _bv(row, w)
        return (f"((_ extract {self.p.tbits() - 1} 0) (bvadd (bvmul {r} "
                f"{_bv(tb['m'], w)}) {c}))", f"(and {ok})")

    def tbl(self, A, stores):
        """The memory after these stores, from T0 as the step began."""
        out = "T0"
        for where, v in stores:
            a, ok = self.at(A, where)
            out = f"(ite {ok} (store {out} {a} {self.v(A, v)}) {out})"
        return out

    def rom_at(self, A, a, row, base=None) -> str:
        """The address register for entry trunc(a) of the table `row`: where
        that entry is in the ROM, or 0, which holds 0, off the table."""
        w, f, p = self.w, self.f, self.p
        ra = dict(p.layout)["rb"]
        if base is None:
            base = next(b for b in range(1, len(p.rom))
                        if p.rom[b:b + len(row)] == row)
        va = self.v(A, a)
        i = (f"(bvashr (ite (bvslt {va} {_bv(0, w)}) (bvadd {va} "
             f"{_bv((1 << f) - 1, w)}) {va}) {_bv(f, w)})")
        ok = (f"(and (bvsge {i} {_bv(0, w)}) (bvslt {i} "
              f"{_bv(len(row), w)}))")
        return (f"(ite {ok} (bvadd {_bv(base, ra)} ((_ extract {ra - 1} 0) "
                f"{i})) {_bv(0, ra)})")

    def meaning(self, A, op, args, res) -> str | None:
        """One operation as its definition, in the op graph's own terms."""
        w, f, p = self.w, self.f, self.p
        zero = _bv(0, w)
        if op == "tfetch":
            a, ok = self.at(A, args[1])
            return (f"(= {self.v(A, res)} (ite {ok} (select T0 {a}) "
                    f"{zero}))")
        a = self.v(A, args[0]) if args else None
        if op in ("add", "sub"):
            e = f"(bv{op} {a} {self.v(A, args[1])})"
        elif op == "mul":
            # also for a product of constants, whose value is a number here
            # while the register holds the unrounded product
            e = (f"((_ extract {w - 1} 0) (bvashr (bvadd "
                 f"{self.prod(A, args)} {_bv(1 << (f - 1), 2 * w)}) "
                 f"{_bv(f, 2 * w)}))")
        elif op == "relu":
            e = f"(ite (bvslt {a} {zero}) {zero} {a})"
        elif op == "step":
            e = f"(ite (bvsgt {a} {zero}) {_bv(1 << f, w)} {zero})"
        elif op == "floor":
            e = f"(bvand {a} {_bv(~((1 << f) - 1), w)})"
        elif op == "zgate":
            e = f"(ite (= {a} {zero}) {zero} {self.v(A, args[1])})"
        elif op == "exp":
            if not self.table:       # the model's table unit, not built here
                return None
            e = f"(select elut {self.index(args[0])})"
        elif op == "rom":
            # the op graph's own reading (Equiv.ev): entry j when the index
            # truncates to j, 0 off the table
            e = zero
            for j in reversed(range(len(args[1]))):
                lo = (f"(bvsgt {a} {_bv(-(1 << f), w)})" if j == 0
                      else f"(bvsge {a} {_bv(j << f, w)})")
                hi = (f"(bvslt {a} {_bv((j + 1) << f, w)})"
                      if ((j + 1) << f) < (1 << (w - 1)) else "true")
                e = f"(ite (and {lo} {hi}) {_bv(args[1][j], w)} {e})"
        elif op == "sqrt":
            B = p.root_clocks()
            r = self.root(A, args[0], B)
            up = f"(bvugt {r['rr']} (concat #b0 {r['rq']}))"
            q = f"((_ zero_extend {w - B}) {r['rq']})" if w > B else r["rq"]
            e = f"(bvadd {q} (ite {up} {_bv(1, w)} {zero}))"
        elif op == "div":
            r, _ = self.div(A, *args, p.div_clocks())
            q = f"((_ extract {w - 1} 0) {r['nq']})"
            e = (f"(ite (= {r['zero']} #b1) {zero} (ite (= {r['neg']} #b1) "
                 f"(bvneg {q}) {q}))")
        else:
            raise AssertionError(op)
        return f"(= {self.v(A, res)} {e})"

    def owed(self, A, log) -> list[str]:
        """The facts of `log` that are not the one definition of a value no
        other fact defines: a sum, a constant, a product by 1.0. schedule.Syms
        says they are true; here each is a claim about its operands."""
        out = []
        for op, args, res in log:
            form = A.table[res]
            if form == (("tget", args[1]) if op == "tfetch" else (op, *args)):
                continue
            if op == "mul" and form == (op, *args[::-1]):      # one product, two orders
                out.append(f"(= {self.prod(A, args)} {self.prod(A, args[::-1])})")
            else:
                out.append(self.meaning(A, op, args, res))
        return [x for x in out if x]

    def prove_owed(self, A, owed: list[str]) -> str:
        """Those claims, for every value of what is free in them: a sum is
        written out in its terms, a product as the product. z3's word."""
        w, out, seen = self.w, [], set()

        def name(i) -> str:
            v = self.v(A, i)
            if v in seen or not v.startswith("v"):
                return v
            seen.add(v)
            form = A.table[i]
            if form[0] == "sum":
                e = _bv(form[2], w)
                for a, c in form[1]:
                    e = f"(bvadd {e} (bvmul {_bv(c, w)} {name(a)}))"
                out.append(f"(define-fun {v} () (_ BitVec {w}) {e})")
            else:
                out.append(f"(declare-const {v} (_ BitVec {w}))")
            return v

        for i in sorted({int(x) for f in owed for x in re.findall(r"\bv(\d+)\b", f)}):
            name(i)
        for a, b in sorted({x for f in owed for x in re.findall(r"\bp(\d+)_(\d+)\b", f)}):
            x, y = (f"((_ sign_extend {w}) {name(int(i))})" for i in (a, b))
            out.append(f"(define-fun p{a}_{b} () (_ BitVec {2 * w}) (bvmul {x} {y}))")
        for i in range(0, len(owed), 200):
            got = _answer(_z3("\n".join(out + [
                "(assert (not (and true " + " ".join(owed[i:i + 200]) + ")))",
                "(check-sat)"]), 60))
            if got != "unsat":
                return got
        return "unsat"

    def made(self, A, s, n) -> list[str]:
        """What the edge makes that is not a value yet: products, table
        indices and quotient bits, each from the registers before it."""
        w, f, out, p = self.w, self.f, [], self.p
        for k in range(p.lanes):
            if n["p"][k] is not None:
                a, b = (f"((_ sign_extend {w}) {self.v(A, i)})"
                        for i in n["p"][k])
                out.append(f"(= {self.prod(A, n['p'][k])} (bvmul {a} {b}))")
        if n["ix"] is not None and self.table:
            ew = 2 * w + 32
            t = (f"(bvsub ((_ sign_extend {ew - w}) {self.v(A, n['ix'])}) "
                 f"{_bv(sl._q(sl.EXPLO, f), ew)})")
            i = (f"(bvashr (bvadd (bvmul {t} "
                 f"{_bv(sl._q(sl.EXPN / -sl.EXPLO, f), ew)}) "
                 f"{_bv(1 << (2 * f - 1), ew)}) {_bv(2 * f, ew)})")
            top = _bv(sl.EXPN, ew)
            out.append(f"(= {self.index(n['ix'])} (ite (bvslt {t} "
                       f"{_bv(0, ew)}) {_bv(0, sl.EXPB)} "
                       f"((_ extract {sl.EXPB - 1} 0) "
                       f"(ite (bvsgt {i} {top}) {top} {i}))))")
        nb = p.div_clocks()
        for d in n["div"]:
            if d is None or d in s["div"]:
                continue
            a, b, j = d
            r, mag = self.div(A, a, b, j)
            if j == 0:
                num = f"(concat {mag} {_bv(0, f)})" if f else mag
                out += [f"(= {r['nq']} {num})", f"(= {r['rem']} {_bv(0, w)})"]
            else:
                q, _ = self.div(A, a, b, j - 1)
                out += _quotient_bit(q["nq"], q["rem"], r["den"],
                                     r["nq"], r["rem"], nb, w)
        if n["root"] and n["root"] != s["root"]:
            a, j = n["root"]
            B, r, va = p.root_clocks(), self.root(A, a, j), self.v(A, a)
            if j == 0:
                num = (f"((_ zero_extend {2 * B - w}) (ite (bvsgt {va} "
                       f"{_bv(0, w)}) {va} {_bv(0, w)}))")
                out += [f"(= {r['rn']} (bvshl {num} {_bv(f, 2 * B)}))",
                        f"(= {r['rq']} {_bv(0, B)})",
                        f"(= {r['rr']} {_bv(0, B + 1)})"]
            else:
                q = self.root(A, a, j - 1)
                out += _root_bit(q["rn"], q["rq"], q["rr"],
                                 r["rn"], r["rq"], r["rr"], B)
        return out


def _quotient_bit(nq, rem, den, nq2, rem2, nb, w):
    """Bring down one bit of the dividend and try the divisor."""
    m = f"(concat {rem} ((_ extract {nb - 1} {nb - 1}) {nq}))"
    d = f"(concat #b0 {den})"
    ge = f"(bvuge {m} {d})"
    return [f"(= {rem2} ((_ extract {w - 1} 0) (ite {ge} (bvsub {m} {d}) "
            f"{m})))",
            f"(= {nq2} (concat ((_ extract {nb - 2} 0) {nq}) "
            f"(ite {ge} #b1 #b0)))"]


def _root_bit(rn, rq, rr, rn2, rq2, rr2, B):
    """Bring down two bits and try the next bit of the root."""
    m = f"(concat {rr} ((_ extract {2 * B - 1} {2 * B - 2}) {rn}))"
    t = f"(concat #b0 {rq} #b01)"
    ge = f"(bvuge {m} {t})"
    return [f"(= {rn2} (concat ((_ extract {2 * B - 3} 0) {rn}) #b00))",
            f"(= {rq2} (concat ((_ extract {B - 2} 0) {rq}) "
            f"(ite {ge} #b1 #b0)))",
            f"(= {rr2} ((_ extract {B} 0) (ite {ge} (bvsub {m} {t}) {m})))"]


def _answer(lines: list[str]) -> str:
    """z3's word on one question: sat, unsat, or what came instead. An error
    anywhere is not an answer, whatever follows it: z3 drops the line it
    could not read and goes on."""
    wrong = [x for x in lines if x.startswith("(error")]
    return (wrong or lines[-1:] or ["no answer"])[0][:200]


def _z3(text: str, seconds: int = 300) -> list[str]:
    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "q.smt2"
        path.write_text(text)
        r = subprocess.run([_z3_bin(), f"-T:{seconds}", "-smt2", str(path)],
                           capture_output=True, text=True)
    return r.stdout.split("\n")[:-1] or [r.stderr[:200] or "no answer"]


def prove_divider(w: int, f: int) -> str:
    """w + f quotient bits are |a| << f over |b|, for every a and every
    b != 0. By induction over the bits taken so far, N of them:
    N = q * b + r with 0 <= r < b. One bit keeps that true over the
    integers, the registers hold those integers without loss, and such a
    q is the quotient. Returns z3's word: unsat proves it."""
    nb = w + f
    whole = """(declare-const N Int)(declare-const qb Int)(declare-const r Int)
(declare-const b Int)(declare-const bit Int)
(assert (and (= N (+ qb r)) (<= 0 r) (< r b) (<= 0 bit) (<= bit 1)))
(define-fun m () Int (+ (* 2 r) bit))
(define-fun r2 () Int (ite (>= m b) (- m b) m))
(define-fun qb2 () Int (+ (* 2 qb) (ite (>= m b) b 0)))
(assert (not (and (= (+ (* 2 N) bit) (+ qb2 r2)) (<= 0 r2) (< r2 b))))
(check-sat)
"""
    eqs = " ".join(_quotient_bit("nq", "rem", "den", "nq2", "rem2", nb, w))
    ext = lambda x: f"((_ zero_extend 2) {x})"  # noqa: E731
    top = f"((_ zero_extend {w + 1}) ((_ extract {nb - 1} {nb - 1}) nq))"
    m = f"(bvadd (bvshl {ext('rem')} {_bv(1, w + 2)}) {top})"
    regs = f"""(declare-const nq (_ BitVec {nb}))(declare-const nq2 (_ BitVec {nb}))
(declare-const rem (_ BitVec {w}))(declare-const rem2 (_ BitVec {w}))
(declare-const den (_ BitVec {w}))
(assert (and {eqs} (bvult rem den) (bvule den {_bv(1 << (w - 1), w)})))
(assert (not (and (bvult rem2 den)
  (= {ext('rem2')} (ite (bvuge {m} {ext('den')}) (bvsub {m} {ext('den')}) {m}))
  (= ((_ extract 0 0) nq2) (ite (bvuge {m} {ext('den')}) #b1 #b0))
  (= ((_ extract {nb - 1} 1) nq2) ((_ extract {nb - 2} 0) nq)))))
(check-sat)
"""
    # what the first bit starts from: the divisor is a magnitude, so it is in
    # that range, and above the remainder 0
    start = f"""(declare-const b (_ BitVec {w}))
(define-fun den () (_ BitVec {w}) (ite (bvslt b {_bv(0, w)}) (bvneg b) b))
(assert (not (and (bvule den {_bv(1 << (w - 1), w)})
  (=> (distinct b {_bv(0, w)}) (bvult {_bv(0, w)} den)))))
(check-sat)
"""
    got = [_z3(q, 60)[-1] for q in (whole, regs, start)]
    return "unsat" if set(got) == {"unsat"} else " / ".join(got)


def prove_root(w: int, f: int) -> str:
    """The root unit's q is the whole part of sqrt(n), for every n it can
    hold, and r = n - q * q. By induction over the bits taken so far, N of
    them: N = q * q + r with 0 <= r <= 2q, which is what makes q that root.
    Q stands for q * q, so the step is linear. Returns z3's word."""
    B = (w + f) // 2
    whole = """(declare-const N Int)(declare-const q Int)(declare-const Q Int)
(declare-const r Int)(declare-const two Int)
(assert (and (= N (+ Q r)) (<= 0 q) (<= 0 r) (<= r (* 2 q))))
(assert (and (<= 0 two) (<= two 3)))
(define-fun m () Int (+ (* 4 r) two))
(define-fun t () Int (+ (* 4 q) 1))
(define-fun q2 () Int (+ (* 2 q) (ite (>= m t) 1 0)))
(define-fun Q2 () Int (+ (* 4 Q) (ite (>= m t) t 0)))
(define-fun r2 () Int (ite (>= m t) (- m t) m))
(assert (not (and (= (+ (* 4 N) two) (+ Q2 r2)) (<= 0 r2) (<= r2 (* 2 q2)))))
(check-sat)
"""
    # the registers hold those integers: a q that still has room for its next
    # bit, and no bit of the remainder lost
    eqs = " ".join(_root_bit("rn", "rq", "rr", "rn2", "rq2", "rr2", B))
    k = B + 4
    up = lambda x, n: f"((_ zero_extend {k - n}) {x})"  # noqa: E731
    two = up(f"((_ extract {2 * B - 1} {2 * B - 2}) rn)", 2)
    q, r = up("rq", B), up("rr", B + 1)
    m = f"(bvadd (bvshl {r} {_bv(2, k)}) {two})"
    t = f"(bvadd (bvshl {q} {_bv(2, k)}) {_bv(1, k)})"
    regs = f"""(declare-const rn (_ BitVec {2 * B}))(declare-const rn2 (_ BitVec {2 * B}))
(declare-const rq (_ BitVec {B}))(declare-const rq2 (_ BitVec {B}))
(declare-const rr (_ BitVec {B + 1}))(declare-const rr2 (_ BitVec {B + 1}))
(assert (and {eqs} (bvule {r} (bvshl {q} {_bv(1, k)}))
  (= ((_ extract {B - 1} {B - 1}) rq) #b0)))
(assert (not (and
  (= {up('rr2', B + 1)} (ite (bvuge {m} {t}) (bvsub {m} {t}) {m}))
  (= {up('rq2', B)} (bvadd (bvshl {q} {_bv(1, k)})
     (ite (bvuge {m} {t}) {_bv(1, k)} {_bv(0, k)})))
  (= ((_ extract {2 * B - 1} 2) rn2) ((_ extract {2 * B - 3} 0) rn)))))
(check-sat)
"""
    # and there is room: j bits in, q is under 2^j, from q = 0 at j = 0
    one, j2 = _bv(1, k), f"(bvadd j {_bv(1, k)})"
    room = f"""(declare-const j (_ BitVec {k}))
(declare-const rn (_ BitVec {2 * B}))(declare-const rn2 (_ BitVec {2 * B}))
(declare-const rq (_ BitVec {B}))(declare-const rq2 (_ BitVec {B}))
(declare-const rr (_ BitVec {B + 1}))(declare-const rr2 (_ BitVec {B + 1}))
(assert (and {eqs} (bvult j {_bv(B, k)}) (bvult {q} (bvshl {one} j))))
(assert (not (and (= ((_ extract {B - 1} {B - 1}) rq) #b0)
  (bvult {up('rq2', B)} (bvshl {one} {j2})))))
(check-sat)
"""
    got = [_z3(x, 60)[-1] for x in (whole, regs, room)]
    return "unsat" if set(got) == {"unsat"} else " / ".join(got)


def prove_scheduled(name: str, verilog: str, p, jobs: int = 4) -> dict:
    """Prove that the emitted Verilog of a scheduled build (as yosys reads
    it) takes the registers from one program step to the next exactly as the
    op graph does, for every register state and every input.

    The rows are compared with the graph first (schedule.check, exact, no
    solver). Then one z3 question per clock: the datapath follows the rows.
    Status 'proved', 'FAILED', 'unknown' or 'skipped'. The inputs are assumed
    to hold from start to done."""
    from sel2rtl import schedule

    if not _one_edge(verilog):
        return {"name": name, "status": "FAILED",
                "verdict": "clock edge: every clocked block must be "
                           "@(posedge clk)"}
    try:
        schedule.check(p)
    except AssertionError as e:
        return {"name": name, "status": "FAILED", "verdict": str(e)}
    if need("yosys", f"{name}: scheduled Verilog == op graph") is None:
        return {"name": name, "status": "skipped", "why": "yosys not installed"}
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "m.v").write_text(verilog)
        r = subprocess.run(
            ["yosys", "-q", "-p", f"read_verilog m.v; hierarchy -top {name}; "
             "proc -norom; memory_collect; write_smt2 -wires m.smt2"],
            cwd=td, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"yosys failed on {name}:\n{r.stderr[-2000:]}")
        model = (pathlib.Path(td) / "m.smt2").read_text()

    class Logged(schedule.Syms):
        """Canonical forms that remember which operations made them."""
        log: list = []

    def logged(op):
        plain = getattr(schedule.Syms, op)

        def go(self, *args):
            res = plain(self, *args)
            self.log.append((op, args, res))
            return res
        return go

    for op in ("add", "sub", "mul", "relu", "step", "floor", "zgate", "exp",
               "div", "sqrt", "tfetch", "rom"):
        setattr(Logged, op, logged(op))

    d, w, f = p.d, p.d.width, p.d.frac
    A, q, hw = Logged(d), _Clock(p, name), _Step(model, name, p.ab)
    q.table = any(sl._has_exp(op) for _, op, _ in d.regs)
    lost = [m for m in [*_tables(d), *(["tbl"] if p.table else [])] if m not in hw.reg]
    if lost:
        return {"name": name, "status": "FAILED", "verdict":
                f"the Verilog has no memory {' or '.join(lost)}"}
    if q.table:
        q.names["elut"] = hw.sort[hw.reg["elut"][0]]
    rb, pb = sum(b for _, b in p.layout), max(1, (len(p.rows) - 1).bit_length())
    R = len(p.rows)
    wire = {}
    for s, dd in {**{s: 0 for s in d.streams}, **d.sdelay}.items():
        for j in range(dd + 1):
            wire[("in", s, j)] = f"d_{s}_{j}" if j else f"in_{s}"
    for n, _, _ in p.plain():
        for j in range(d.rdelay.get(n, 0) + 1):
            wire[("reg", n, j)] = f"dr_{n}_{j}" if j else f"r_{n}"
    if p.table:                  # the memory as the step begins
        q.names["T0"] = hw.sort[hw.reg["tbl"][0]]
    val = {s: q.v(A, A.src(s)) for s in wire}
    held = [s for s in wire if s[0] == "reg" or s[2]]     # registers
    tab = [("elut", "elut")] if q.table else []
    same = [("tbl", "T0")] if p.table else []     # outside a step it stays
    flag = lambda b: "#b1" if b else "#b0"  # noqa: E731

    def control(busy, pc, row):
        return [("busy", flag(busy)), ("pc", _bv(pc, pb)), ("u", _bv(row, rb))]

    ready = [("rst", "#b0")] + [(wire[s], val[s]) for s in wire] + tab
    kept = [(wire[s], val[s]) for s in held] + tab
    quiet = [("done", "#b0")]
    base_of = {n: _bv(sl._mask(sl._q(b, f), w), w) for n, _, b in d.regs}
    stopped, begun = control(False, 0, 0), control(True, 0, 0)
    run = [
        ("reset", [("rst", "#b1")] + same + tab, [], stopped + quiet + same + tab + [
            (wire[s], base_of[s[1]] if s[0] == "reg" else _bv(0, w))
            for s in held]),
        ("waiting", ready + same + stopped + [("start", "#b0")], [],
         stopped + quiet + kept + same),
        ("start", ready + same + stopped + [("start", "#b1")], [],
         begun + quiet + kept + same),
        ("first", ready + same + begun, [],
         control(R > 1, 1 % R, p.rows[0]) + quiet + kept + same)]
    q.sym("go", 1)
    owed: dict = {}
    s = schedule.idle(p)
    for t, row in enumerate(p.rows):
        A.log = []
        n = schedule.clock(p, s, p.decode(row), A)
        facts = q.made(A, s, n) + [
            x for x in (q.meaning(A, *e) for e in A.log) if x]
        owed.update(dict.fromkeys(q.owed(A, A.log)))
        # row t acts while pc already points at row t + 1
        ahead = lambda i: control(i < R, i % R, p.rows[i - 1])  # noqa: E731
        given = ready + ahead(t + 1) + q.state(A, s) + [("start", "go")]
        want = q.state(A, n) + tab
        if t + 1 < R:
            want += ahead(t + 2) + quiet + kept
        else:
            # the step is over: every register takes its new value at once
            want += [("done", "#b1"), ("busy", "go"), ("pc", _bv(0, pb)),
                     ("u", _bv(0, rb))]
            regs = [n_ for n_, _, _ in p.plain()]
            want += [(wire[x], val[(x[0], x[1], x[2] - 1)] if x[2]
                      else q.v(A, n["o"][regs.index(x[1])])) for x in held]
        run.append((f"row {t}", given, facts, want))
        s = n

    bad = []

    def ask(c):
        """One wrong clock settles it, and so do three that z3 cannot
        decide; the questions still waiting are then not asked."""
        if "sat" in bad or len(bad) >= 3:
            return c[0], "not asked"
        got = _z3(hw.question(q.names, *c[1:]), 30)
        if got[0] == "unsat":
            got = "its assumptions contradict each other"
        elif got[0] != "sat" or len(got) != 2:
            got = "no answer: " + " ".join(got)[:120]
        else:
            got = got[1]
        if got != "unsat":
            bad.append(got)
        return c[0], got

    with ThreadPoolExecutor(jobs) as pool:
        answers = list(pool.map(ask, run))
    if owed:
        answers.append(("a value has two forms that differ", q.prove_owed(A, list(owed))))
    tables = _tables(d)
    first = [(m, x, "an entry is not the reference's") for m, x in tables.items()]
    if p.table:
        first.append(("tbl", [0] * (1 << p.tbits()), "an entry does not start at zero"))
    for mem, words, what in first:
        # every clock above keeps the table it is given, or says what it
        # stores; this is what the memory holds before the first of them
        at = f"(|{name}_m {mem}| s)"
        ab = int(re.match(r"\(Array \(_ BitVec (\d+)\)", hw.sort[hw.reg[mem][0]])[1])
        answers.append((f"table {mem}: {what}", _answer(
            _z3("\n".join([model, f"(declare-const s |{name}_s|)",
                           f"(assert (|{name}_i| s))", "(assert (not (and "
                           + " ".join(_table_eqs(mem, words, at, ab, w))
                           + ")))", "(check-sat)"])))))
    if p.dividers:
        answers.append(("the divider", prove_divider(w, f)))
    if p.roots:
        answers.append(("the root unit", prove_root(w, f)))
    out = {"name": name, "clocks": p.clocks, "questions": len(answers)}
    wrong = [f"{c}: {a}" for c, a in answers if a == "sat"]
    open_ = [f"{c}: {a}" for c, a in answers
             if a not in ("sat", "unsat", "not asked")]
    if wrong:
        return {**out, "status": "FAILED", "verdict": "; ".join(wrong[:3])}
    if open_:
        return {**out, "status": "unknown", "verdict": "; ".join(open_[:3])}
    if tables:
        out["tables"] = {mem: len(words) for mem, words in tables.items()}
    return {**out, "status": "proved",
            "claim": "for every register state and every input held from "
                     "start to done, the emitted Verilog (as yosys reads it) "
                     "gives every register the op graph's next value, all on "
                     "the clock that raises done"
                     + ("; every table entry is the reference's from the "
                        "start and is never written" if tables else "")}


def prove_build(sel_path, sidecar: dict, out_dir) -> dict:
    """Prove out/<name>.v against the program and sidecar it came from, as
    the kind of build it is."""
    from sel2rtl import schedule

    d = sl.read_design(pathlib.Path(sel_path).read_text(), sidecar)
    verilog = (pathlib.Path(out_dir) / f"{d.name}.v").read_text()
    if "schedule" in sidecar:
        return prove_scheduled(d.name, verilog,
                               schedule.plan(d, sidecar["schedule"]))
    return prove_emitter(d.name, verilog, d)
