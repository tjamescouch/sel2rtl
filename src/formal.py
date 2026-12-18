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

import pathlib
import sys

import z3

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import slice as sl  # noqa: E402

WIDE = 64        # evaluation width: wide enough that 24-bit words never wrap


# ------------------------------------------------------------- intervals
def _ival_prop(d, bounds_q, max_iters=256):
    """Propagate per-register integer intervals through the op graph to a
    fixpoint. Returns {reg: (lo, hi)} or None when a register diverges
    (its interval leaves the word before the iteration closes)."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    lut = sl._sin_lut(f)
    smin, smax = min(lut), max(lut)
    iv = {n: (sl._mask(sl._q(b, f), w),) * 2 for n, _, b in d.regs}

    def ev(op):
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
            # round to nearest, matching reference and RTL
            h = 1 << (f - 1)
            return ((min(ps) + h) >> f, (max(ps) + h) >> f)
        if op.kind == "neg":
            (a, b) = ev(op.a)
            return (-b, -a)
        if op.kind == "relu":
            (a, b) = ev(op.a)
            return (max(a, 0), max(b, 0))
        if op.kind == "sin":
            ev(op.a)                       # the argument must still be walked
            return (smin, smax)
        raise AssertionError(op.kind)

    for _ in range(max_iters):
        nxt = {}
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


# ------------------------------------------------------------- z3 check
def _z3_step(d, bounds_q, iv):
    """One symbolic step: registers anywhere in iv, streams anywhere in
    bounds. Returns (ok, where) -- ok=True means z3 PROVED that every
    intermediate fits the word and every next-state stays inside iv."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    lut = sl._sin_lut(f)
    smin, smax = min(lut), max(lut)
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

    def ev(op):
        if op.kind == "const":
            return z3.BitVecVal(sl._mask(sl._q(op.a, f), w), WIDE)
        if op.kind == "in":
            return ins[op.a] if not op.b else ins[(op.a, op.b)]
        if op.kind == "reg":
            return regs[op.a] if not op.b else rhist[(op.a, op.b)]
        if op.kind in ("add", "sub", "mul", "neg", "relu", "sin"):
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
            else:                           # sin: LUT output, bounded
                ev(op.a)                    # argument indexes mod table size
                fresh[0] += 1
                v = z3.BitVec(f"sin_{fresh[0]}", WIDE)
                s.add(v >= smin, v <= smax)
            obligations.append((op.kind, v))
            return v
        raise AssertionError(op.kind)

    nxt = {n: ev(op) for n, op, _ in d.regs}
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

    iv, diverged = _ival_prop(d, bounds_q)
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
    lim = 1 << (w - 1)
    head = max(max(abs(lo), abs(hi)) for lo, hi in iv.values())
    return {"name": name, "status": "proved",
            "claim": "for every stream within the declared bounds, at "
                     "every step, no intermediate exceeds the word: the "
                     "mask never changes a value",
            "invariant": {n: [lo, hi] for n, (lo, hi) in iv.items()},
            "headroom_bits": (w - 1) - (head.bit_length() if head else 0)}
