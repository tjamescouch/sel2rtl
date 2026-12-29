"""formal: machine-checked no-overflow contracts for slice builds.

The float-shadow check (F60) is empirical: it tracks ONE test stream.
This pass proves, or honestly refuses to prove, the universal claim:

    for EVERY stream within the declared input bounds, at EVERY step,
    no intermediate of the lowered op graph exceeds the Q-format word
    -- so the mask in the reference and the truncation in the RTL
    never change a value.

Method:
  1. Interval propagation guesses a per-register invariant box (or uses
     an explicit `formal.invariant` box declared in the sidecar, falling
     back to candidate symmetric `[-m, m]` and non-negative `[0, m]`
     boxes when interval arithmetic loses register self-cancellation).
  2. z3 verifies the invariant INDUCTIVELY on the exact integer semantics
     of the lowered op graph -- trying 1-tick induction first, and
     2-tick induction when 1-tick induction loses cross-register coupling
     (e.g. a delayed feedback loop where step t+1 ties generation back to
     step t's price). Induction, not bounded unrolling: a proof holds for
     all stream lengths.

The solver has three answers, kept apart: proved, a counterexample, or
unknown (z3 gave up, usually at its time limit). Unknown says nothing about
the circuit and is never read as a rejection. Every z3 model is replayed in
plain integers before it counts as a counterexample, and then a run from
reset that really breaks the contract is looked for: a failed induction step
alone may start from a state the circuit never reaches.

Exact integer encoding (QF_LIA when multiplies have at least one constant):
  - Every rounded fixed-point product `(a * b + 2^(f-1)) >> f` is encoded
    by the exact floor-division linear inequalities
        2^f * y <= a * b + 2^(f-1) <= 2^f * y + (2^f - 1),
    which pin `y` to the unique two's-complement arithmetic-shift integer
    for all positive, zero, and negative operands without 64-bit SAT
    multiplier bit-blasting.
"""
from __future__ import annotations

import math
import z3

from sel2rtl import slice as sl  # noqa: E402

# 1-tick questions are answered in about a second or, depending on z3's
# random choices, not at all; waiting longer does not help, and 2-tick
# induction then settles most of them in up to a minute. So a caller may
# raise the limit for 2-tick induction alone.
Z3_TIMEOUT_MS = 10000
ONE_TICK_MAX_MS = 10000

PROVED, REFUTED, UNKNOWN = "proved", "refuted", "unknown"
# z3 answered, but only about the encoding: its model uses a value for a sin,
# exp, log or sqrt that the real one does not take. No proof, and no
# counterexample either.
ABSTRACT = "abstract"


# ------------------------------------------------------------- intervals
def _is_select(op) -> bool:
    """Whether an add is _lang.select_scalar's two-way select,
    zgate(c, a) + zgate(1 - [c != 0], b): exactly one gate is open, so the
    sum is a or b and its interval is their hull, not their sum. Without it
    a chain of selects (top over 65 logits) doubles its bound at each link."""
    ga, gb = op.a, op.b
    if ga.kind != "zgate" or gb.kind != "zgate":
        return False
    z = gb.a
    if not (z.kind == "sub" and z.a.kind == "const" and z.a.a == 1.0):
        return False
    nz, c = z.b, ga.a
    return (nz.kind == "add" and nz.a.kind == "step" and nz.b.kind == "step"
            and nz.a.a is c and nz.b.a.kind == "neg" and nz.b.a.a is c)


def _tdiv(num: int, den: int) -> int:
    """num / den truncated toward zero, as Verilog's signed `/` and the
    integer reference have it."""
    q = abs(num) // abs(den)
    return q if (num >= 0) == (den >= 0) else -q


def _divisor_side(c: int, e: int):
    """The part of a divisor's interval a quotient's bound is worked out
    on: the interval itself when zero is outside it, else its positive
    part, else its negative one. None for the interval [0, 0]."""
    if c > 0 or e < 0:
        return (c, e)
    if e > 0:
        return (1, e)
    if c < 0:
        return (c, -1)
    return None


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
            got = _ev(op)
            promised = d.assumed.get(id(op))
            if promised is not None:
                lo, hi, hname = promised
                got = (max(got[0], lo), min(got[1], hi))
                if got[0] > got[1]:
                    raise sl.Refuse(
                        f"formal.assume gives '{hname}' the range "
                        f"[{lo / (1 << f):g}, {hi / (1 << f):g}], which "
                        "holds no value the stream bounds allow it")
            memo[id(op)] = got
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
            if _is_select(op):           # one branch passes, never both
                (a, b), (c, e) = ev(op.a.b), ev(op.b.b)
                return (min(a, c), max(b, e))
            return (a + c, b + e)
        if op.kind == "sub":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            return (a - e, b - c)
        if op.kind == "mul":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            ps = [a * c, a * e, b * c, b * e]
            if op.a is op.b:             # a square is never negative
                ps = [a * a, b * b] + ([0] if a <= 0 <= b else [])
            h = 1 << (f - 1)
            return ((min(ps) + h) >> f, (max(ps) + h) >> f)
        if op.kind == "neg":
            (a, b) = ev(op.a)
            return (-b, -a)
        if op.kind == "relu":
            (a, b) = ev(op.a)
            return (max(a, 0), max(b, 0))
        if op.kind == "zgate":
            ev(op.a)
            lo, hi = ev(op.b)
            return (min(lo, 0), max(hi, 0))
        if op.kind in ("rnghi", "rnglo"):     # 16 bits, read as a fraction
            ev(op.a)
            ev(op.b)
            return (0, sl._q(65535 / 65536, f))
        if op.kind == "rom":            # an entry, or 0 off the table
            ev(op.a)
            qs = [sl._mask(sl._q(x, f), w) for x in op.b] + [0]
            return (min(qs), max(qs))
        if op.kind == "floor":
            alo, ahi = ev(op.a)
            return ((alo >> f) << f, (ahi >> f) << f)
        if op.kind == "step":
            ev(op.a)
            return (0, sl._q(1.0, f))
        if op.kind == "sin":
            ev(op.a)
            return (smin, smax)
        if op.kind == "exp":
            ev(op.a)
            return (emin, emax)
        if op.kind == "expf":
            alo, ahi = ev(op.a)
            max_arg = sl._q((w - 1 - f) * math.log(2.0), f) - 2
            if ahi > max_arg and not clamp_sqrt:
                raise sl.Refuse(
                    "exp's argument is not proved within the word's "
                    f"range: its interval reaches {ahi / (1 << f):.6g}")
            hi0 = sl._expf_q_unmasked(min(max(alo, ahi), max_arg), f)
            return (0, hi0 + 1)
        if op.kind == "log":
            alo, ahi = ev(op.a)
            if alo <= 0 and not clamp_sqrt:
                raise sl.Refuse(
                    "a log's argument is not proved positive: its "
                    f"interval reaches {alo / (1 << f):.6g}")
            lo0 = sl._log_q_raw(max(alo, 1), w, f)
            hi0 = sl._log_q_raw(max(ahi, 1), w, f)
            return (min(lo0, hi0) - 1, max(lo0, hi0) + 1)
        if op.kind == "div":
            (a, b), (c, e) = ev(op.a), ev(op.b)
            side = _divisor_side(c, e)
            if (c <= 0 <= e and not clamp_sqrt) or side is None:
                raise sl.Refuse(
                    "no-overflow for a division by a signal is not proved: "
                    "the quotient's range needs the divisor away from zero, "
                    "and its interval is "
                    f"[{c / (1 << f):.6g}, {e / (1 << f):.6g}] -- the float "
                    "shadow stays the guarantee")
            # truncation is monotone, and the exact quotient takes its
            # extremes at the corners
            qs = [_tdiv(x << f, y) for x in (a, b) for y in side]
            return (min(qs), max(qs))
        if op.kind == "sqrt":
            a, b = ev(op.a)
            if a < 0 and not clamp_sqrt:
                raise sl.Refuse(
                    "a sqrt's argument is not proved non-negative: its "
                    f"interval reaches {a / (1 << f):.6g}")
            return (sl._sqrt_q(max(a, 0), f), sl._sqrt_q(max(b, 0), f))
        raise AssertionError(op.kind)

    return ev


def _ival_max_abs(d, bounds_q, iv) -> int:
    """Conservative upper bound on max |value| across all ops and iv."""
    ev = _ival_ev(d, bounds_q, iv, clamp_sqrt=True)
    seen: set = set()
    hi_abs = max((max(abs(lo), abs(hi)) for lo, hi in iv.values()), default=0)

    def walk(op):
        nonlocal hi_abs
        if not isinstance(op, sl.Op) or id(op) in seen:
            return
        seen.add(id(op))
        lo, hi = ev(op)
        hi_abs = max(hi_abs, abs(lo), abs(hi))
        walk(op.a)
        walk(op.b)

    for _, op, _ in d.regs:
        walk(op)
    return hi_abs


def _ival_fits(d, bounds_q, iv) -> bool:
    """Whether every wire's interval, registers' next values included, fits
    the word. Then no step wraps, so the unwrapped intervals are the
    machine's, and iv (a fixpoint of _ival_prop) is inductive."""
    lim = 1 << (d.width - 1)
    try:
        ev = _ival_ev(d, bounds_q, iv)
        seen: set = set()

        def walk(op):
            if not isinstance(op, sl.Op) or id(op) in seen:
                return True
            seen.add(id(op))
            lo, hi = ev(op)
            return -lim <= lo and hi < lim and walk(op.a) and walk(op.b)

        return all(walk(op) for _, op, _ in d.regs)
    except (sl.Refuse, AssertionError):  # a domain or an op intervals don't bound:
        return False                      # z3 decides


def _ival_prop(d, bounds_q, max_iters=256):
    """Propagate per-register integer intervals through the op graph to a
    fixpoint. Returns ({reg: (lo, hi)}, None) or (None, offender_reg)."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    iv = {n: (sl._mask(sl._q(b, f), w),) * 2 for n, _, b in d.regs}

    for _ in range(max_iters):
        nxt = {}
        ev = _ival_ev(d, bounds_q, iv)
        for n, op, _ in d.regs:
            lo, hi = ev(op)
            if lo < -lim or hi >= lim:
                return None, n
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
    f = d.frac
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


def _ill_posed(d, bounds_q, inv_q=None):
    """A contract about values the word cannot hold proves nothing about
    the program (F106/F116). Name the first offender, or return None."""
    w, f = d.width, d.frac
    lim = 1 << (w - 1)
    for nm, (lo, hi) in bounds_q.items():
        if lo > hi:
            return (f"the declared bound of '{nm}' is empty: its lower "
                    f"bound exceeds its upper bound")
        if lo < -lim or hi >= lim:
            return (f"the declared bound of '{nm}' does not fit "
                    f"Q{w - f}.{f}: the word holds [{-lim / (1 << f)}, "
                    f"{(lim - 1) / (1 << f)}]")
    if inv_q is not None:
        for nm, (lo, hi) in inv_q.items():
            if lo > hi:
                return (f"the declared invariant of '{nm}' is empty: "
                        f"its lower bound exceeds its upper bound")
            if lo < -lim or hi >= lim:
                return (f"the declared invariant of '{nm}' does not fit "
                        f"Q{w - f}.{f}")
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


def _parse_invariant(d, inv_decl: dict) -> dict[str, tuple[int, int]]:
    """Expand sidecar formal.invariant ({reg_or_vec: [lo, hi]}) to flat regs."""
    f = d.frac
    reg_names = [n for n, _, _ in d.regs]
    iv: dict[str, tuple[int, int]] = {}
    for key, pair in inv_decl.items():
        lo_q, hi_q = sl._q(float(pair[0]), f), sl._q(float(pair[1]), f)
        if key in reg_names:
            iv[key] = (lo_q, hi_q)
        else:
            matched = [r for r in reg_names if r.startswith(f"{key}__")]
            if not matched:
                raise sl.Refuse(f"formal.invariant names '{key}', which is "
                                f"not a register of '{d.name}'")
            for r in matched:
                iv[r] = (lo_q, hi_q)
    missing = [r for r in reg_names if r not in iv]
    if missing:
        raise sl.Refuse(f"formal.invariant omits register(s): {missing}")
    return iv


# ------------------------------------------------------------- z3 check
class _Outside(Exception):
    """A concrete step took a helper's value outside its formal.assume
    range: the run is one the promise excludes."""

    def __init__(self, hname, value):
        super().__init__(hname)
        self.hname, self.value = hname, value


def _eval_step_int(s, d, regs_sym, rhist_sym, ins_sym, iv_for_sqrt,
                   bounds_q, tag: str):
    """Encode one exact integer step of Design `d` into solver `s`.
    Returns (obligations, nxt) where obligations are [(label, int|ArithRef)]
    and nxt maps each flat register name to int|ArithRef."""
    w, f = d.width, d.frac
    M, H = 1 << f, 1 << (f - 1)
    lut = sl._sin_lut(f)
    smin, smax = min(lut), max(lut)
    elut = sl._exp_lut(f)
    emin, emax = min(elut), max(elut)
    ival = _ival_ev(d, bounds_q, iv_for_sqrt, clamp_sqrt=True)

    obligations = []
    zmemo: dict = {}
    fresh = [0]

    def ev(op):
        key = id(op)
        if key in zmemo:
            return zmemo[key]
        zmemo[key] = v = _ev(op)
        promised = d.assumed.get(key)
        if promised is not None:
            lo, hi, hname = promised
            if isinstance(v, int):
                if not lo <= v <= hi:
                    raise _Outside(hname, v)
            else:
                s.add(v >= lo, v <= hi)
        return v

    def _ev(op):
        if op.kind == "const":
            return sl._mask(sl._q(op.a, f), w)
        if op.kind == "in":
            return ins_sym[op.a] if not op.b else ins_sym[(op.a, op.b)]
        if op.kind == "reg":
            return regs_sym[op.a] if not op.b else rhist_sym[(op.a, op.b)]
        fresh[0] += 1
        k = fresh[0]
        if op.kind in ("rnghi", "rnglo"):    # any 16 bits: only the range is used
            ev(op.a)
            ev(op.b)
            v = z3.Int(f"rng_{tag}_{k}")
            s.add(v >= 0, v <= sl._q(65535 / 65536, f))
            return v
        if op.kind == "div":
            a, b = ev(op.a), ev(op.b)
            side = _divisor_side(*ival(op.b))
            if side is None:
                raise sl.Refuse(
                    "no-overflow for a division by a signal is not proved: "
                    "the divisor is always zero")
            lo_d, hi_d = side
            big = 1 << (w - 1)
            if isinstance(a, int) and isinstance(b, int):
                obligations.append(("divisor", 0 if lo_d <= b <= hi_d else big))
                v = _tdiv(a << f, b) if b else 0
            else:
                # the divisor must stay on the side of zero the quotient's
                # bound was worked out on; the quotient itself is only
                # bounded here, as sin, exp, log and sqrt are
                obligations.append(("divisor", z3.If(
                    z3.And(b >= lo_d, b <= hi_d), z3.IntVal(0), z3.IntVal(big))))
                lo, hi = ival(op)
                v = z3.Int(f"dv_{tag}_{k}")
                s.add(v >= lo, v <= hi)
            obligations.append((op.kind, v))
            return v
        if op.kind == "step":
            a = ev(op.a)
            one = sl._q(1.0, f)
            if isinstance(a, int):
                v = one if a > 0 else 0
            else:
                v = z3.Int(f"st_{tag}_{k}")
                s.add(v == z3.If(a > 0, one, 0))
            obligations.append((op.kind, v))
            return v
        if op.kind == "rom":
            a = ev(op.a)
            qs = [sl._mask(sl._q(x, f), w) for x in op.b]
            if isinstance(a, int):
                j = sl._trunc_q(a, f)
                return qs[j] if 0 <= j < len(qs) else 0
            v = 0                       # entry j when a truncates to j
            for j in reversed(range(len(qs))):
                lo = a > -(1 << f) if j == 0 else a >= (j << f)
                v = z3.If(z3.And(lo, a < ((j + 1) << f)), qs[j], v)
            r = z3.Int(f"rom_{tag}_{k}")
            s.add(r == v)
            return r
        if op.kind == "zgate":
            c, x = ev(op.a), ev(op.b)
            if isinstance(c, int):
                v = 0 if c == 0 else x
            else:
                v = z3.Int(f"zg_{tag}_{k}")
                s.add(v == z3.If(c == 0, 0, x))
            obligations.append((op.kind, v))
            return v
        if op.kind == "floor":
            a = ev(op.a)
            if isinstance(a, int):
                v = (a >> f) << f
            else:
                q = z3.Int(f"fl_{tag}_{k}")
                s.add(M * q <= a, a <= M * q + (M - 1))
                v = M * q
            obligations.append((op.kind, v))
            return v
        if op.kind == "sqrt":
            a = ev(op.a)
            if isinstance(a, int):
                obligations.append(("sqrt argument",
                                    (1 << (w - 1)) if a < 0 else 0))
                v = sl._sqrt_q(max(a, 0), f)
            else:
                obligations.append(("sqrt argument", z3.If(
                    a < 0, z3.IntVal(1 << (w - 1)), z3.IntVal(0))))
                lo, hi = ival(op)
                v = z3.Int(f"sq_{tag}_{k}")
                s.add(v >= lo, v <= hi)
            obligations.append((op.kind, v))
            return v
        if op.kind == "log":
            a = ev(op.a)
            if isinstance(a, int):
                obligations.append(("log argument",
                                    (1 << (w - 1)) if a <= 0 else 0))
                v = sl._log_q_raw(max(a, 1), w, f) if a > 0 else 0
            else:
                obligations.append(("log argument", z3.If(
                    a <= 0, z3.IntVal(1 << (w - 1)), z3.IntVal(0))))
                lo, hi = ival(op)
                v = z3.Int(f"ln_{tag}_{k}")
                s.add(v >= lo, v <= hi)
            obligations.append((op.kind, v))
            return v
        if op.kind == "expf":
            a = ev(op.a)
            max_arg = sl._q((w - 1 - f) * math.log(2.0), f) - 2
            if isinstance(a, int):
                obligations.append(("exp argument",
                                    (1 << (w - 1)) if a > max_arg else 0))
                v = sl._expf_q_unmasked(a, f)
            else:
                obligations.append(("exp argument", z3.If(
                    a > max_arg, z3.IntVal(1 << (w - 1)), z3.IntVal(0))))
                lo, hi = ival(op)
                v = z3.Int(f"ef_{tag}_{k}")
                s.add(v >= lo, v <= hi)
            obligations.append((op.kind, v))
            return v
        if op.kind == "add":
            v = ev(op.a) + ev(op.b)
        elif op.kind == "sub":
            v = ev(op.a) - ev(op.b)
        elif op.kind == "neg":
            v = -ev(op.a)
        elif op.kind == "mul":
            a, b = ev(op.a), ev(op.b)
            if isinstance(a, int) and isinstance(b, int):
                v = (a * b + H) >> f
            else:
                y = z3.Int(f"m_{tag}_{k}")
                num = a * b + H
                s.add(M * y <= num, num <= M * y + (M - 1))
                v = y
        elif op.kind == "relu":
            a = ev(op.a)
            if isinstance(a, int):
                v = a if a > 0 else 0
            else:
                y = z3.Int(f"rl_{tag}_{k}")
                s.add(y == z3.If(a > 0, a, 0))
                v = y
        elif op.kind == "sin" and isinstance(ev(op.a), int):
            K = sl._q(sl.SINN / (2 * math.pi), f)
            v = lut[((ev(op.a) * K) >> (2 * f)) & (sl.SINN - 1)]
        elif op.kind == "exp" and isinstance(ev(op.a), int):
            t_ = ev(op.a) - sl._q(sl.EXPLO, f)
            v = elut[0 if t_ < 0 else sl._exp_idx(t_, f)]
        elif op.kind == "sin":
            ev(op.a)
            y = z3.Int(f"sn_{tag}_{k}")
            s.add(y >= smin, y <= smax)
            v = y
        elif op.kind == "exp":
            ev(op.a)
            y = z3.Int(f"ex_{tag}_{k}")
            s.add(y >= emin, y <= emax)
            v = y
        else:
            raise AssertionError(op.kind)
        obligations.append((op.kind, v))
        return v

    nxt = {n: ev(op) for n, op, _ in d.regs}
    return obligations, nxt


def _z3_system(d, bounds_q, iv):
    """One symbolic step from `iv` under `bounds_q`. Returns the solver, the
    step's obligations and next state, and the variables it starts from."""
    s = z3.Solver()
    s.set("timeout", min(Z3_TIMEOUT_MS, ONE_TICK_MAX_MS))
    regs = {n: z3.Int(f"r_{n}") for n, _, _ in d.regs}
    for n, (lo, hi) in iv.items():
        s.add(regs[n] >= lo, regs[n] <= hi)
    ins = {p: z3.Int(f"in_{p}") for p in d.streams}
    for p, (lo, hi) in bounds_q.items():
        s.add(ins[p] >= lo, ins[p] <= hi)
    for p, dd in d.sdelay.items():
        lo, hi = bounds_q[p]
        for j in range(1, dd + 1):
            v = z3.Int(f"d_{p}_{j}")
            s.add(v >= min(lo, 0), v <= max(hi, 0))
            ins[(p, j)] = v
    rhist = {}
    for n, dd in d.rdelay.items():
        lo, hi = iv[n]
        for j in range(1, dd + 1):
            v = z3.Int(f"dr_{n}_{j}")
            s.add(v >= lo, v <= hi)
            rhist[(n, j)] = v
    obligations, nxt = _eval_step_int(s, d, regs, rhist, ins, iv, bounds_q, "s0")
    return s, obligations, nxt, (regs, rhist, [ins])


def _bad_clauses(lim: int, obligations, nxt, iv):
    """Return (immediate_fail: bool, z3_clauses: list)."""
    clauses = []
    for _, v in obligations:
        if isinstance(v, int):
            if v < -lim or v >= lim:
                return True, []
        else:
            clauses.append(z3.Or(v < -lim, v >= lim))
    for n, v in nxt.items():
        lo, hi = iv[n]
        if isinstance(v, int):
            if v < lo or v > hi:
                return True, []
        else:
            clauses.append(z3.Or(v < lo, v > hi))
    return False, clauses


def _breach(d, obligations, nxt, iv):
    """What an integer step breaks, in words, or None."""
    lim, one = 1 << (d.width - 1), 1 << d.frac
    for label, v in obligations:
        if v < -lim or v >= lim:
            if label.endswith("argument"):
                return f"the {label} is out of its domain"
            return (f"a '{label}' is {v / one:.6g}, outside the word's "
                    f"[{-lim / one:g}, {lim / one:g})")
    for n, v in nxt.items():
        lo, hi = iv[n]
        if v < lo or v > hi:
            return (f"{n} becomes {v / one:.6g}, outside "
                    f"[{lo / one:g}, {hi / one:g}]")
    return None


def _replay(d, bounds_q, iv, regs, rhist, ticks):
    """Run integer ticks from a state. Returns (tick, breach) at the first
    broken obligation, or None."""
    regs, rhist = dict(regs), dict(rhist)
    for t, ins in enumerate(ticks):
        try:
            obs, nxt = _eval_step_int(None, d, regs, rhist, ins, iv,
                                      bounds_q, "")
        except _Outside:
            return None         # a run the sidecar's formal.assume excludes
        why = _breach(d, obs, nxt, iv)
        if why:
            return t, why
        for n, dd in d.rdelay.items():
            for j in range(dd, 1, -1):
                rhist[(n, j)] = rhist[(n, j - 1)]
            rhist[(n, 1)] = regs[n]
        regs = nxt
    return None


def _parse_assume(d, decl) -> dict:
    """formal.assume as {id(Op): (lo, hi, helper name)} in Q ticks."""
    if not isinstance(decl, dict) or not decl:
        raise sl.Refuse("formal.assume is an object: the name of a helper "
                        "function, and the [low, high] its value stays in")
    f, out, wanted = d.frac, {}, {}
    table, memo = {}, {}

    def shape_of(top):
        """A number that two nodes share exactly when they are the same
        expression. Iterative: a graph can be deeper than the stack."""
        stack = [top]
        while stack:
            op = stack[-1]
            if id(op) in memo:
                stack.pop()
                continue
            todo = [k for k in (op.a, op.b)
                    if isinstance(k, sl.Op) and id(k) not in memo]
            if todo:
                stack += todo
                continue
            key = (op.kind,) + tuple(
                ("op", memo[id(k)]) if isinstance(k, sl.Op) else ("v", k)
                for k in (op.a, op.b))
            memo[id(op)] = table.setdefault(key, len(table))
            stack.pop()
        return memo[id(top)]

    for hname, rng in decl.items():
        if hname not in d.named:
            called = ", ".join(sorted(d.named)) or "none"
            raise sl.Refuse(
                f"formal.assume names '{hname}', which is not a helper "
                f"function this build calls for a single number; those "
                f"it calls: {called}")
        if (not isinstance(rng, (list, tuple)) or len(rng) != 2
                or not all(isinstance(v, (int, float))
                           and not isinstance(v, bool) for v in rng)
                or not rng[0] <= rng[1]):
            raise sl.Refuse(f"formal.assume['{hname}'] is [low, high], two "
                            "numbers in order")
        # inward: the promise is never made wider than it was written
        lo, hi = math.ceil(rng[0] * (1 << f) - 1e-9), \
            math.floor(rng[1] * (1 << f) + 1e-9)
        if lo > hi:
            raise sl.Refuse(f"formal.assume['{hname}'] holds no value of "
                            f"the format's step, 1/{1 << f}")
        for op in d.named[hname]:
            wanted[shape_of(op)] = (lo, hi, hname)
    # the graph a design keeps is rebuilt after it is read, so a call is
    # found by what it computes: every node that is the same expression
    stack = [op for _, op, _ in d.regs]
    seen = set()
    while stack:
        op = stack.pop()
        if not isinstance(op, sl.Op) or id(op) in seen:
            continue
        seen.add(id(op))
        hit = wanted.get(shape_of(op))
        if hit is not None:
            out[id(op)] = hit
        stack += [op.a, op.b]
    return out


def left_assumed(d, bounds_q, iv, stream_vals):
    """Run the build's own samples in exact integers from reset. Returns
    (helper name, sample number, value) where a helper's value first leaves
    its formal.assume range, or None when none does."""
    if not d.assumed:
        return None
    w, f = d.width, d.frac
    cols = {p: [sl._mask(sl._q(float(v), f), w) for v in vals]
            for p, vals in stream_vals.items()}
    steps = len(next(iter(cols.values()))) if cols else 1
    regs, rhist = _reset(d)
    for t in range(steps):
        ins = {p: c[t] for p, c in cols.items()}
        for p, dd in d.sdelay.items():
            for j in range(1, dd + 1):
                ins[(p, j)] = cols[p][t - j] if t >= j else 0
        try:
            _, nxt = _eval_step_int(None, d, regs, rhist, ins, iv,
                                    bounds_q, "")
        except _Outside as e:
            return e.hname, t, e.value / (1 << f)
        for n, dd in d.rdelay.items():
            for j in range(dd, 1, -1):
                rhist[(n, j)] = rhist[(n, j - 1)]
            rhist[(n, 1)] = regs[n]
        regs = {n: sl._mask(v, w) for n, v in nxt.items()}
    return None


def _reset(d):
    regs = {n: sl._mask(sl._q(b, d.frac), d.width) for n, _, b in d.regs}
    return regs, {(n, j): regs[n]
                  for n, dd in d.rdelay.items() for j in range(1, dd + 1)}


def _confirm(d, bounds_q, iv, model, start):
    """A z3 model as a concrete, replayed counterexample -- or None when the
    integers do not break where z3 said (it abstracts sin, exp, log, sqrt)."""
    def val(v):
        return v if isinstance(v, int) else \
            model.eval(v, model_completion=True).as_long()
    regs, rhist, ticks = start
    regs = {k: val(v) for k, v in regs.items()}
    rhist = {k: val(v) for k, v in rhist.items()}
    ticks = [{k: val(v) for k, v in ins.items()} for ins in ticks]
    hit = _replay(d, bounds_q, iv, regs, rhist, ticks)
    if hit is None:
        return None
    one = 1 << d.frac
    return {"state": {n: v / one for n, v in regs.items()},
            "inputs": [{k: v / one for k, v in ins.items()
                        if not isinstance(k, tuple)} for ins in ticks],
            "breaks": hit[1]}


def _from_reset(d, bounds_q, iv, cex, steps=400):
    """Look for a run from reset that breaks the contract: the
    counterexample's own inputs held, if there is one, then square waves
    between the bounds.
    Finding none proves nothing. Returns a dict or None."""
    one = 1 << d.frac
    lo = {p: b[0] for p, b in bounds_q.items()}
    hi = {p: b[1] for p, b in bounds_q.items()}
    tries = []
    if isinstance(cex, dict):
        last = {p: round(v * one) for p, v in cex["inputs"][-1].items()}
        tries = [("the counterexample's input, held", last, last, 1)]
    tries += [("every input at its upper bound", hi, hi, 1),
              ("every input at its lower bound", lo, lo, 1)]
    tries += [(f"inputs switching between their bounds every {h} step(s)",
               hi, lo, h) for h in (1, 3, 10, 40)]
    for said, a, b, hold in tries:
        shown = [a if (t // hold) % 2 == 0 else b for t in range(steps)]
        ticks = [{**u, **{(p, j): shown[t - j][p] if t >= j else 0
                          for p, dd in d.sdelay.items()
                          for j in range(1, dd + 1)}}
                 for t, u in enumerate(shown)]
        hit = _replay(d, bounds_q, iv, *_reset(d), ticks)
        if hit:
            return {"stream": said, "step": hit[0] + 1, "breaks": hit[1],
                    "input": {p: v / one for p, v in shown[hit[0]].items()}}
    return None


def _answer(solver, bad, d, bounds_q, iv, start):
    """Ask for a broken obligation: (PROVED | REFUTED | UNKNOWN |
    ABSTRACT, evidence)."""
    solver.add(z3.Or(*bad))
    r = solver.check()
    if r == z3.unsat:
        return PROVED, None
    if r != z3.sat:
        return UNKNOWN, f"z3 gave no answer ({solver.reason_unknown()})"
    cex = _confirm(d, bounds_q, iv, solver.model(), start)
    if cex is None:
        return ABSTRACT, ("z3's model does not break in exact integers: it "
                          "uses a value the encoding only bounds")
    return REFUTED, cex


def _base_in_iv(d, iv) -> bool:
    w, f = d.width, d.frac
    for n, _, b in d.regs:
        q = sl._mask(sl._q(b, f), w)
        lo, hi = iv[n]
        if not (lo <= q <= hi):
            return False
    return True


def _z3_step(d, bounds_q, iv):
    """1-tick induction: base in iv, and x_t in iv => wires fit & x_{t+1} in iv.
    Returns (PROVED | REFUTED | UNKNOWN, evidence)."""
    if not _base_in_iv(d, iv):
        return REFUTED, "base case outside invariant"
    lim = 1 << (d.width - 1)
    s, obligations, nxt, start = _z3_system(d, bounds_q, iv)
    imm, bad = _bad_clauses(lim, obligations, nxt, iv)
    if imm:
        return REFUTED, "constant overflow or out-of-invariant next state"
    if not bad:
        return PROVED, None
    return _answer(s, bad, d, bounds_q, iv, start)


def _z3_two_step(d, bounds_q, iv):
    """2-tick induction on the lowered op graph:
      (1) Base cases: reset state x_0 in iv, and for all u_0 in bounds,
          step 0 fits the word and x_1 = F(x_0, u_0) in iv.
      (2) Inductive step: for all x_t in iv and u_t, u_{t+1} in bounds,
          if step t fits the word and x_{t+1} = F(x_t, u_t) in iv, then
          step t+1 fits the word and x_{t+2} = F(x_{t+1}, u_{t+1}) in iv.
    By induction on t >= 0, every reachable state stays in iv and no
    intermediate wire overflows at any tick of any infinite stream.
    Returns (PROVED | REFUTED | UNKNOWN, evidence).
    """
    if not _base_in_iv(d, iv):
        return REFUTED, "base case outside invariant"
    w, f = d.width, d.frac
    lim = 1 << (w - 1)

    # (1) Base transition t = 0 from exact reset state and silent pre-history
    sb = z3.Solver()
    sb.set("timeout", Z3_TIMEOUT_MS)
    r_reset = {n: sl._mask(sl._q(b, f), w) for n, _, b in d.regs}
    rh_reset = {(n, j): r_reset[n]
                for n, dd in d.rdelay.items() for j in range(1, dd + 1)}
    ins_b0 = {p: z3.Int(f"ub0_{p}") for p in d.streams}
    for p, (lo, hi) in bounds_q.items():
        sb.add(ins_b0[p] >= lo, ins_b0[p] <= hi)
    for p, dd in d.sdelay.items():
        for j in range(1, dd + 1):
            ins_b0[(p, j)] = 0
    obs_b, r_b1 = _eval_step_int(
        sb, d, r_reset, rh_reset, ins_b0, iv, bounds_q, "b0"
    )
    imm_b, bad_b = _bad_clauses(lim, obs_b, r_b1, iv)
    if imm_b:
        return REFUTED, "base step overflow"
    if bad_b:
        verdict, why = _answer(sb, bad_b, d, bounds_q, iv,
                               (r_reset, rh_reset, [ins_b0]))
        if verdict != PROVED:
            return verdict, why

    # (2) 2-tick inductive transition: t -> t+1 -> t+2
    si = z3.Solver()
    si.set("timeout", Z3_TIMEOUT_MS)
    r0 = {n: z3.Int(f"r0_{n}") for n, _, _ in d.regs}
    for n, (lo, hi) in iv.items():
        si.add(r0[n] >= lo, r0[n] <= hi)
    rh0 = {}
    for n, dd in d.rdelay.items():
        lo, hi = iv[n]
        for j in range(1, dd + 1):
            v = z3.Int(f"dr0_{n}_{j}")
            si.add(v >= lo, v <= hi)
            rh0[(n, j)] = v
    ins0 = {p: z3.Int(f"u0_{p}") for p in d.streams}
    ins1 = {p: z3.Int(f"u1_{p}") for p in d.streams}
    for p, (lo, hi) in bounds_q.items():
        si.add(ins0[p] >= lo, ins0[p] <= hi)
        si.add(ins1[p] >= lo, ins1[p] <= hi)
    for p, dd in d.sdelay.items():
        lo, hi = bounds_q[p]
        for j in range(1, dd + 1):
            v = z3.Int(f"du0_{p}_{j}")
            si.add(v >= min(lo, 0), v <= max(hi, 0))
            ins0[(p, j)] = v
        ins1[(p, 1)] = ins0[p]
        for j in range(2, dd + 1):
            ins1[(p, j)] = ins0[(p, j - 1)]

    obs0, r1 = _eval_step_int(si, d, r0, rh0, ins0, iv, bounds_q, "t0")
    for _, v in obs0:
        if isinstance(v, int):
            if v < -lim or v >= lim:
                return REFUTED, "step t constant overflow"
        else:
            si.add(v >= -lim, v < lim)
    for n, v in r1.items():
        lo, hi = iv[n]
        if isinstance(v, int):
            if v < lo or v > hi:
                return REFUTED, f"step t constant leaves {n}"
        else:
            si.add(v >= lo, v <= hi)

    rh1 = {}
    for n, dd in d.rdelay.items():
        rh1[(n, 1)] = r0[n]
        for j in range(2, dd + 1):
            rh1[(n, j)] = rh0[(n, j - 1)]

    # Use tightened interval bounds of r1 where available for sqrt monotonicity
    obs1, r2 = _eval_step_int(si, d, r1, rh1, ins1, iv, bounds_q, "t1")
    imm1, bad1 = _bad_clauses(lim, obs1, r2, iv)
    if imm1:
        return REFUTED, "step t+1 constant overflow"
    if not bad1:
        return PROVED, None
    return _answer(si, bad1, d, bounds_q, iv, (r0, rh0, [ins0, ins1]))


def _z3_headroom_bits(d, bounds_q, iv) -> int:
    """Exact headroom bits `(w - 1) - max_abs.bit_length()` across all
    intermediates and next-states in one step from `iv`. Tests bit
    thresholds `2^(k-1)` downward from the interval upper bound, requiring
    only 1-3 solver queries instead of a full w-bit binary search."""
    w = d.width
    lim = 1 << (w - 1)
    upper = min(lim - 1, _ival_max_abs(d, bounds_q, iv))
    if upper == 0:
        return w - 1
    s, obligations, nxt, _ = _z3_system(d, bounds_q, iv)
    const_max = max(
        [max(abs(lo), abs(hi)) for lo, hi in iv.values()]
        + [abs(v) for _, v in obligations if isinstance(v, int)]
        + [abs(v) for v in nxt.values() if isinstance(v, int)],
        default=0,
    )
    sym_vals = [v for _, v in obligations if not isinstance(v, int)] + [
        v for v in nxt.values() if not isinstance(v, int)
    ]

    def reachable(thresh: int) -> bool:
        if const_max >= thresh:
            return True
        if not sym_vals:
            return False
        s.push()
        s.add(z3.Or(*[z3.Or(v >= thresh, v <= -thresh) for v in sym_vals]))
        r = s.check()
        s.pop()
        return r != z3.unsat    # conservative if timeout/unknown

    for k in range(upper.bit_length(), 0, -1):
        if reachable(1 << (k - 1)):
            return (w - 1) - k
    return w - 1


def prove(sel_path, sidecar, consts, data_example=None):
    """Prove the no-overflow contract for one sidecar build. Returns a
    report dict with status 'proved' | 'unprovable' | 'unknown' | 'refused' |
    'no-contract'. 'unknown' is z3 giving no answer, or one that
    leans on a sin, exp, log or sqrt value that cannot occur: neither a
    proof nor a rejection. An 'unprovable' that z3 decided carries its
    'counterexample' to induction, and 'from_reset', a run that breaks the
    contract from the reset state, when one was found."""
    fb = sidecar.get("formal")
    name = sidecar["name"]
    if not fb or "bounds" not in fb:
        return {"name": name, "status": "no-contract",
                "why": "the sidecar declares no formal.bounds"}
    src = sel_path.read_text()
    fmt = sidecar["format"]
    w, f = int(fmt["width"]), int(fmt["fraction"])
    d = sl.read_design(src, {**sidecar, "constants": consts})
    bounds_q = {}
    for sdecl in sidecar["streams"]:
        nm, size = sl._stream_decl(sdecl)
        lo, hi = fb["bounds"][nm]
        qb = (sl._q(float(lo), f), sl._q(float(hi), f))
        if size is None:
            bounds_q[nm] = qb
        else:
            for e in range(math.prod(size) if isinstance(size, (list, tuple))
                           else size):
                bounds_q[sl._elem(nm, e)] = qb

    if "assume" in fb:
        try:
            d.assumed = _parse_assume(d, fb["assume"])
        except sl.Refuse as e:
            return {"name": name, "status": "refused", "why": str(e)}

    def given(report):
        """A proof that leans on formal.assume says so, and is checked
        against the build's samples when they are at hand."""
        if not d.assumed or report["status"] != "proved":
            return report
        ranges = {h: [lo / (1 << f), hi / (1 << f)]
                  for lo, hi, h in d.assumed.values()}
        said = ", ".join(f"'{h}' in [{a:g}, {b:g}]"
                         for h, (a, b) in sorted(ranges.items()))
        report["assumed"] = ranges
        report["claim"] = (f"given {said}, which the sidecar promises and "
                           f"nothing here proves: " + report["claim"])
        if data_example is not None:
            iv_q = {n: (lo, hi) for n, (lo, hi) in report["invariant"].items()}
            out = left_assumed(d, bounds_q, iv_q,
                               sl._flatten_streams(sidecar["streams"],
                                                   data_example))
            if out is not None:
                hname, t, v = out
                a, b = ranges[hname]
                return {"name": name, "status": "refused",
                        "why": f"the build's own samples break "
                               f"formal.assume: '{hname}' is {v:g} at "
                               f"sample {t}, outside [{a:g}, {b:g}]"}
            report["assumed_checked_on"] = "the build's samples"
        return report

    inv_q = None
    if "invariant" in fb:
        try:
            inv_q = _parse_invariant(d, fb["invariant"])
        except sl.Refuse as e:
            return {"name": name, "status": "refused", "why": str(e)}

    bad = _ill_posed(d, bounds_q, inv_q)
    if bad is not None:
        return {"name": name, "status": "refused",
                "why": bad + " -- the proof would cover the wrapped "
                       "values, not the program (F106)"}

    # Ensure div/sqrt/log static refusals trigger consistently even with explicit invariant
    try:
        if inv_q is not None:
            _ev0 = _ival_ev(d, bounds_q, inv_q)
            for _, op, _ in d.regs:
                _ev0(op)
            iv, diverged = inv_q, None
        else:
            iv, diverged = _ival_prop(d, bounds_q)
    except sl.Refuse as e:
        return {"name": name, "status": "unprovable", "why": str(e)}

    induction_ticks = 1
    if iv is not None and inv_q is None and _ival_fits(d, bounds_q, iv):
        # every wire's interval fits the word, so none wraps and the
        # intervals are the machine's own: no solver is needed
        return given({"name": name, "status": "proved", "induction_ticks": 1,
                      "claim": "for every stream within the declared bounds, "
                               "at every step, no intermediate exceeds the "
                               "word: the mask never changes a value "
                               "(interval bounds, no solver needed)",
                      "invariant": {n: [lo, hi] for n, (lo, hi) in iv.items()},
                      "headroom_bits": (d.width - 1)
                      - _ival_max_abs(d, bounds_q, iv).bit_length()})
    if iv is not None:
        one, cex = _z3_step(d, bounds_q, iv)
        if one != PROVED:
            # a run from reset that breaks the contract settles it: no
            # induction can succeed, so z3 is not asked again
            run = _from_reset(d, bounds_q, iv, cex)
            if run is None:
                two, cex2 = _z3_two_step(d, bounds_q, iv)
                if two == PROVED:
                    induction_ticks = 2
                elif two in (UNKNOWN, ABSTRACT):    # neither proved nor broken
                    return {"name": name, "status": "unknown",
                            "why": f"2-tick induction: {cex2}"}
                else:
                    cex = cex2
                    run = _from_reset(d, bounds_q, iv, cex)
            if induction_ticks == 1:
                why = (run or cex)["breaks"] if run or isinstance(cex, dict) \
                    else cex
                cex = cex if isinstance(cex, dict) else None
                return {"name": name, "status": "unprovable",
                        "why": f"the invariant is not inductive: {why}",
                        "counterexample": cex, "from_reset": run}
    else:
        seen_mul: set = set()

        def _var_mul(op) -> bool:
            if not isinstance(op, sl.Op) or id(op) in seen_mul:
                return False
            seen_mul.add(id(op))
            if (op.kind == "mul"
                    and getattr(op.a, "kind", None) != "const"
                    and getattr(op.b, "kind", None) != "const"):
                return True
            return _var_mul(op.a) or _var_mul(op.b)

        has_var_mul = any(_var_mul(op) for _, op, _ in d.regs)
        # Candidate boxes when interval arithmetic loses dependencies:
        # try both non-negative [0, m] (prices, magnitudes) and symmetric
        # [-m, m] boxes under 1-tick, then 2-tick QF_LIA induction.
        M = max(max(abs(lo), abs(hi), 1 << f) for lo, hi in bounds_q.values())
        bases = {n: sl._mask(sl._q(b, f), w) for n, _, b in d.regs}
        lim = 1 << (w - 1)
        undecided = None
        for k in range(0 if has_var_mul else 8):
            m = M << k
            if m >= lim:
                break
            cands = [
                {n: (min(bases[n], 0), max(bases[n], m)) for n in bases},
                {n: (min(bases[n], -m), max(bases[n], m)) for n in bases},
            ]
            for cand in cands:
                one, _ = _z3_step(d, bounds_q, cand)
                if one == PROVED:
                    iv, induction_ticks = cand, 1
                    break
                two, why2 = _z3_two_step(d, bounds_q, cand)
                if two == PROVED:
                    iv, induction_ticks = cand, 2
                    break
                if two == UNKNOWN:
                    undecided = why2
            if iv is not None:
                break

    if iv is None:
        why = (f"the interval of '{diverged}' never closes under "
               "abs-sum (interval) reasoning -- either the "
               "register can truly drift under an adversarial "
               "in-range stream (a learner's weights, an "
               "integrator), or bounding it needs an invariant "
               "that carries correlations between registers, "
               "which intervals cannot; either way the honest "
               "guarantee stays the float-shadow check on the "
               "build's own stream")
        if undecided:
            return {"name": name, "status": "unknown",
                    "why": f"{why}. z3 did not decide a candidate "
                           f"invariant: {undecided}"}
        return {"name": name, "status": "unprovable", "why": why}

    hbits = _z3_headroom_bits(d, bounds_q, iv)
    return given({"name": name, "status": "proved",
                  "induction_ticks": induction_ticks,
                  "claim": "for every stream within the declared bounds, at "
                           "every step, no intermediate exceeds the word: the "
                           f"mask never changes a value ({induction_ticks}-tick "
                           "z3 induction)",
                  "invariant": {n: [lo, hi] for n, (lo, hi) in iv.items()},
                  "headroom_bits": hbits})
