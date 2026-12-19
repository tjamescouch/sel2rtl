"""formal: machine-checked no-overflow contracts for slice builds.

The float-shadow check (F60) is empirical: it tracks ONE test stream.
This pass proves, or honestly refuses to prove, the universal claim:

    for EVERY stream within the declared input bounds, at EVERY step,
    no intermediate of the lowered op graph exceeds the Q-format word
    -- so the mask in the reference and the truncation in the RTL
    never change a value.

Method: interval propagation guesses a per-register invariant; z3
verifies it INDUCTIVELY on the symbolic op graph -- base case inside
the invariant, and one symbolic step (registers anywhere in their
invariant, stream samples anywhere in their declared bounds, every sin
LUT read anywhere in the table's actual range) keeps every
intermediate inside the word and every next-state inside the
invariant. Induction, not bounded unrolling: a proof holds for all
stream lengths.

What cannot be proved is REPORTED, not papered over: a gradient
learner's weights or a PLL's frequency integrator can drift without
bound under an adversarial in-range stream, so their intervals never
close and the honest guarantee remains the per-build float-shadow
check on the build's own stream. The report names the register that
diverges.

Soundness notes:
  - ops are evaluated in a bitvector wide enough that the true value
    never wraps (word products need 2w bits; sums add ceil(log2(n))
    bits); "fits" is checked against the w-bit two's-complement range;
  - sin reads are abstracted by a fresh symbol bounded by the LUT's
    min/max -- any refinement only shrinks the reachable set;
  - stream bounds are part of the sidecar ("formal": {"bounds":
    {"x": [-1, 1]}}): the contract is declared next to the format it
    protects, and a build without bounds is not attempted.
"""
from __future__ import annotations


import z3



from sel2rtl import slice as sl  # noqa: E402

WIDE = 64        # evaluation width: wide enough that 24-bit words never wrap


# ------------------------------------------------------------- intervals
def _ival_ev(d, bounds_q, iv, clamp_sqrt=False):
    """An evaluator: op -> its integer interval, for registers in iv."""
    w, f = d.width, d.frac
    lut = sl._sin_lut(f)
    smin, smax = min(lut), max(lut)
    elut = sl._exp_lut(f)
    emin, emax = min(elut), max(elut)
    memo: dict = {}

    def ev(op):
        if id(op) not in memo:
            memo[id(op)] = _ev(op)
        return memo[id(op)]

    def _ev(op):
        if op.kind == "const":
            v = sl._mask(sl._q(op.a, f), w)
            return (v, v)
        if op.kind == "in":
            lo, hi = bounds_q[op.a]
            if op.b:                     # history starts at silence: 0 joins
                return (min(lo, 0), max(hi, 0))
            return (lo, hi)
        if op.kind == "reg":
            return iv[op.a]
        if op.kind == "add":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            return (a + c, b + e)
        if op.kind == "sub":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            return (a - e, b - c)
        if op.kind == "mul":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            ps = [a * c, a * e, b * c, b * e]
            if op.a is op.b:             # a square is never negative
                ps = [a * a, b * b] + ([0] if a <= 0 <= b else [])
            # round to nearest, matching reference and RTL
            h = 1 << (f - 1)
            return ((min(ps) + h) >> f, (max(ps) + h) >> f)
        if op.kind == "neg":
            (a, b) = ev(op.a)
            return (-b, -a)
        if op.kind == "relu":
            (a, b) = ev(op.a)
            return (max(a, 0), max(b, 0))
        if op.kind == "step":
            ev(op.a)
            return (0, sl._q(1.0, f))
        if op.kind == "sin":
            ev(op.a)                       # the argument must still be walked
            return (smin, smax)
        if op.kind == "exp":
            ev(op.a)
            return (emin, emax)            # the table's own range
        if op.kind == "div":
            raise sl.Refuse(
                "no-overflow for a division by a signal is not proved: "
                "the quotient's range needs the divisor proved away from "
                "zero, which intervals cannot carry -- the float shadow "
                "stays the guarantee")
        if op.kind == "sqrt":
            a, b = ev(op.a)
            if a < 0 and not clamp_sqrt:
                raise sl.Refuse(
                    "a sqrt's argument is not proved non-negative: its "
                    f"interval reaches {a / (1 << f):.6g}")
            return (sl._sqrt_q(a, f), sl._sqrt_q(b, f))    # monotone
        raise AssertionError(op.kind)

    return ev


def _ival_prop(d, bounds_q, max_iters=256):
    """Propagate per-register integer intervals through the op graph to a
    fixpoint. Returns {reg: (lo, hi)} or None when a register diverges
    (its interval leaves the word before the iteration closes)."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    iv = {n: (sl._mask(sl._q(b, f), w),) * 2 for n, _, b in d.regs}

    for _ in range(max_iters):
        nxt = {}
        ev = _ival_ev(d, bounds_q, iv)
        for n, op, _ in d.regs:
            lo, hi = ev(op)
            if lo < -lim or hi >= lim:
                return None, n             # diverged: name the register
            plo, phi = iv[n]
            nxt[n] = (min(lo, plo), max(hi, phi))
        if nxt == iv:
            return iv, None
        iv = nxt
    widest = max(iv, key=lambda n: iv[n][1] - iv[n][0])
    return None, widest


# ------------------------------------------------------------- fit checks
def _graph_consts(d):
    """Every const op value in the lowered graph, in Q ticks, with the
    source value -- shared DAG nodes visited once."""
    w, f = d.width, d.frac
    seen, out = set(), []

    def walk(op):
        if id(op) in seen:
            return
        seen.add(id(op))
        if op.kind == "const":
            out.append((op.a, sl._q(op.a, f)))
            return
        for ch in (op.a, op.b):
            if hasattr(ch, "kind"):
                walk(ch)

    for _, op, _ in d.regs:
        walk(op)
    return out


def _ill_posed(d, bounds_q):
    """A contract about values the word cannot hold proves nothing about
    the program (F106): the proof would silently cover the WRAPPED
    constants and bounds, not the ones in the equations. Name the first
    offender, or return None."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    for nm, (lo, hi) in bounds_q.items():
        if lo > hi:
            # an empty input range makes every obligation vacuously true:
            # the proof would hold for ANY program (F116)
            return (f"the declared bound of '{nm}' is empty: its lower "
                    f"bound exceeds its upper bound")
        if lo < -lim or hi >= lim:
            return (f"the declared bound of '{nm}' does not fit "
                    f"Q{w - f}.{f}: the word holds [{-lim / (1 << f)}, "
                    f"{(lim - 1) / (1 << f)}]")
    for n, _, b in d.regs:
        q = sl._q(b, f)
        if q < -lim or q >= lim:
            return (f"the base case of '{n}' = {b} does not fit "
                    f"Q{w - f}.{f}")
    for v, q in _graph_consts(d):
        if q < -lim or q >= lim:
            return (f"the constant {v} in the equations does not fit "
                    f"Q{w - f}.{f}")
    return None


# ------------------------------------------------------------- z3 check
def _z3_system(d, bounds_q, iv):
    """The one-symbolic-step system: registers anywhere in iv, streams
    anywhere in bounds. Returns (solver, obligations, nxt) -- every
    obligation value must fit the word, every next-state must stay
    inside iv."""
    w, f = d.width, d.frac
    lut = sl._sin_lut(f)
    smin, smax = min(lut), max(lut)
    elut = sl._exp_lut(f)
    emin, emax = min(elut), max(elut)
    s = z3.Solver()
    regs = {n: z3.BitVec(f"r_{n}", WIDE) for n, _, _ in d.regs}
    for n, (lo, hi) in iv.items():
        s.add(regs[n] >= lo, regs[n] <= hi)
    ins = {p: z3.BitVec(f"in_{p}", WIDE) for p in d.streams}
    for p, (lo, hi) in bounds_q.items():
        s.add(ins[p] >= lo, ins[p] <= hi)
    # histories hold past in-range values: same bounds, fresh symbols
    for p, dd in d.sdelay.items():
        for j in range(1, dd + 1):
            v = z3.BitVec(f"d_{p}_{j}", WIDE)
            lo, hi = bounds_q[p]
            s.add(v >= min(lo, 0), v <= max(hi, 0))   # history starts at 0
            ins[(p, j)] = v
    rhist = {}
    for n, dd in d.rdelay.items():
        for j in range(1, dd + 1):
            v = z3.BitVec(f"dr_{n}_{j}", WIDE)
            lo, hi = iv[n]
            s.add(v >= lo, v <= hi)
            rhist[(n, j)] = v

    obligations = []     # (label, value) -- each must fit the word
    fresh = [0]

    zmemo: dict = {}
    ival = _ival_ev(d, bounds_q, iv, clamp_sqrt=True)

    def ev(op):
        key = id(op)
        if key in zmemo:
            return zmemo[key]
        zmemo[key] = v = _ev(op)
        return v

    def _ev(op):
        if op.kind == "const":
            return z3.BitVecVal(sl._mask(sl._q(op.a, f), w), WIDE)
        if op.kind == "in":
            return ins[op.a] if not op.b else ins[(op.a, op.b)]
        if op.kind == "reg":
            return regs[op.a] if not op.b else rhist[(op.a, op.b)]
        if op.kind == "div":
            raise sl.Refuse(
                "no-overflow for a division by a signal is not proved")
        if op.kind == "step":
            a = ev(op.a)
            v = z3.If(a > 0, z3.BitVecVal(sl._q(1.0, f), WIDE),
                      z3.BitVecVal(0, WIDE))
            obligations.append((op.kind, v))
            return v
        if op.kind == "sqrt":
            a = ev(op.a)
            # a negative argument counts as a violation of the word
            obligations.append(("sqrt argument", z3.If(
                a < 0, z3.BitVecVal(1 << (w - 1), WIDE),
                z3.BitVecVal(0, WIDE))))
            lo, hi = ival(op)
            fresh[0] += 1
            v = z3.BitVec(f"sqrt_{fresh[0]}", WIDE)
            s.add(v >= lo, v <= hi)
            obligations.append((op.kind, v))
            return v
        if op.kind in ("add", "sub", "mul", "neg", "relu", "sin", "exp"):
            if op.kind == "add":
                v = ev(op.a) + ev(op.b)
            elif op.kind == "sub":
                v = ev(op.a) - ev(op.b)
            elif op.kind == "mul":
                v = (ev(op.a) * ev(op.b)
                     + z3.BitVecVal(1 << (f - 1), WIDE)) >> f
            elif op.kind == "neg":
                v = -ev(op.a)
            elif op.kind == "relu":
                a = ev(op.a)
                v = z3.If(a > 0, a, z3.BitVecVal(0, WIDE))
            elif op.kind == "sin":          # LUT output, bounded
                ev(op.a)                    # argument indexes mod table size
                fresh[0] += 1
                v = z3.BitVec(f"sin_{fresh[0]}", WIDE)
                s.add(v >= smin, v <= smax)
            else:                           # exp: LUT output, bounded
                ev(op.a)
                fresh[0] += 1
                v = z3.BitVec(f"exp_{fresh[0]}", WIDE)
                s.add(v >= emin, v <= emax)
            obligations.append((op.kind, v))
            return v
        raise AssertionError(op.kind)

    nxt = {n: ev(op) for n, op, _ in d.regs}
    return s, obligations, nxt


def _z3_step(d, bounds_q, iv):
    """One symbolic step. Returns (ok, where) -- ok=True means z3 PROVED
    that every intermediate fits the word and every next-state stays
    inside iv."""
    lim = 1 << (d.width - 1)
    s, obligations, nxt = _z3_system(d, bounds_q, iv)
    bad = []
    for label, v in obligations:
        bad.append(z3.Or(v < -lim, v >= lim))
    for n, v in nxt.items():
        lo, hi = iv[n]
        bad.append(z3.Or(v < lo, v > hi))
    s.add(z3.Or(*bad))
    r = s.check()
    if r == z3.unsat:
        return True, None
    return False, s.model() if r == z3.sat else "(unknown)"


def _z3_max_abs(d, bounds_q, iv):
    """The exact reachable max |value| over EVERY intermediate and
    next-state in one step from the invariant (F106: headroom taken
    over the registers alone overstated it -- a product can graze the
    word while every register sits low). Binary search on a bound B:
    'can any value reach B?' is one z3 query."""
    lim = 1 << (d.width - 1)
    s, obligations, nxt = _z3_system(d, bounds_q, iv)
    vals = [v for _, v in obligations] + list(nxt.values())
    vals += [z3.BitVecVal(max(abs(lo), abs(hi)), WIDE)
             for lo, hi in iv.values()]

    def reachable(b):          # some |value| >= b?
        s.push()
        s.add(z3.Or(*[z3.Or(v >= b, v <= -b) for v in vals]))
        r = s.check()
        s.pop()
        return r == z3.sat

    lo, hi = 0, lim            # invariant: max abs in [lo, hi)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if reachable(mid):
            lo = mid           # some value reaches mid: max >= mid
        else:
            hi = mid           # nothing reaches mid: max < mid
    return lo


def prove(sel_path, sidecar, consts, data_example=None):
    """Prove the no-overflow contract for one sidecar build. Returns a
    report dict with status 'proved' | 'unprovable' | 'no-contract'."""
    fb = sidecar.get("formal")
    name = sidecar["name"]
    if not fb or "bounds" not in fb:
        return {"name": name, "status": "no-contract",
                "why": "the sidecar declares no formal.bounds"}
    src = sel_path.read_text()
    fmt = sidecar["format"]
    w, f = int(fmt["width"]), int(fmt["fraction"])
    if "map" in sidecar:
        d = sl.read_map_function(src, sidecar["function"], sidecar["map"],
                                 consts, w, f, name)
    else:
        d = sl.read_function(src, sidecar["function"], sidecar["streams"],
                             consts, w, f, name)
    bounds_q = {}
    for sdecl in sidecar["streams"]:
        nm, size = sl._stream_decl(sdecl)
        lo, hi = fb["bounds"][nm]
        qb = (sl._q(float(lo), f), sl._q(float(hi), f))
        if size is None:
            bounds_q[nm] = qb
        else:
            for e in range(size):
                bounds_q[sl._elem(nm, e)] = qb

    bad = _ill_posed(d, bounds_q)
    if bad is not None:
        return {"name": name, "status": "refused",
                "why": bad + " -- the proof would cover the wrapped "
                       "values, not the program (F106)"}

    try:
        iv, diverged = _ival_prop(d, bounds_q)
    except sl.Refuse as e:
        return {"name": name, "status": "unprovable", "why": str(e)}
    if iv is None:
        # interval arithmetic loses dependencies (m + a*(p - m) reads m
        # twice and the width grows by 1+a per pass even though the true
        # map is a contraction). z3 reasons exactly, so try candidate
        # boxes and let it check inductiveness directly: hull of the
        # base cases, 0 and the stream bounds, doubled k times.
        M = max(max(abs(lo), abs(hi)) for lo, hi in bounds_q.values())
        bases = {n: sl._mask(sl._q(b, f), w) for n, _, b in d.regs}
        lim = 1 << (w - 1)
        for k in range(7):
            m = M << k
            if m >= lim:
                break
            cand = {n: (min(bases[n], -m), max(bases[n], m))
                    for n in bases}
            ok, _ = _z3_step(d, bounds_q, cand)
            if ok:
                iv = cand
                break
    if iv is None:
        return {"name": name, "status": "unprovable",
                "why": f"the interval of '{diverged}' never closes under "
                       "abs-sum (interval) reasoning -- either the "
                       "register can truly drift under an adversarial "
                       "in-range stream (a learner's weights, an "
                       "integrator), or bounding it needs an invariant "
                       "that carries correlations between registers, "
                       "which intervals cannot; either way the honest "
                       "guarantee stays the float-shadow check on the "
                       "build's own stream"}
    ok, cex = _z3_step(d, bounds_q, iv)
    if not ok:
        return {"name": name, "status": "unprovable",
                "why": f"z3 found a one-step counterexample to the "
                       f"interval invariant: {cex}"}
    # headroom over EVERY reachable intermediate, not the registers
    # alone (F106): z3 binary-searches the exact one-step maximum
    head = _z3_max_abs(d, bounds_q, iv)
    return {"name": name, "status": "proved",
            "claim": "for every stream within the declared bounds, at "
                     "every step, no intermediate exceeds the word: the "
                     "mask never changes a value",
            "invariant": {n: [lo, hi] for n, (lo, hi) in iv.items()},
            "headroom_bits": (w - 1) - (head.bit_length() if head else 0)}
