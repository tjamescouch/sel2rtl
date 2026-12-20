"""slice: compile a SEL recurrence into fixed-point Verilog -- stage 2.

A SEL recurrence is already a register update: in

    ph[t] = ph[t-1] + om[t-1] + kp * sin(y[t-1] - ph[t-1])

`ph` is a register, `y` is an input sampled on the clock edge, and the
right-hand side is the logic between them. slice reads the .sel file's
own syntax tree (no per-model code), lowers the named function to a
fixed-point op graph, and emits the integer reference and the Verilog
from that one lowering. Two modes:

  post-training  the sidecar names a selection to SOLVE; the witness's
                 values become hardware constants (gains, weights,
                 filter taps -- scalars or whole vectors).
  pre-training   no solve: the learning step is itself a recurrence in
                 the program, so the weights become registers and the
                 chip keeps updating them, one step per clock.

Stage 2 (18 Dec 2026) widens what one lowering covers:
  - VECTOR STATE: w[i: 0..K, t: 0..N] unrolls to per-element registers
    at lowering time, so every backend still sees scalars;
  - SUMS: +[i: lo..hi] unrolls to an adder chain (masked two's-
    complement addition is associative, so the chain's shape cannot
    split the referees);
  - DEEP LAGS: x[t-1-k] and a[t-2] become delay-line registers, reset
    to zero for streams and to the base case for state;
  - VECTOR STREAMS: a stream may carry a vector per step (declared
    with a size in the sidecar), one input port per element;
  - relu, literal powers (x^2), and division by a CONSTANT, lowered to
    a multiply by the reciprocal -- the same graph runs in the
    reference, the float shadow and the RTL, and the check against
    SEL's own float answer judges the approximation.

Honesty rules (the compiler-for-SEL note, 17 Dec 2026):
  - it reads the program: change the equation, the hardware changes;
  - it refuses what it cannot compile, naming the construct and the
    definition it sits in (sel's nodes carry no line numbers yet);
  - the integer reference and the RTL come from the SAME lowering, so
    bit-exactness alone cannot catch a lowering bug -- every build is
    also checked against SEL's own float answer, and that check is the
    one that matters;
  - EVERY register must track a float run of the same graph (F60): wrap
    or blow-up in a register the sidecar never names is a refusal, a
    non-finite error is a refusal, and a constant, base case or stream
    sample that does not fit the word is refused before anything runs;
  - sin is a 1024-entry table indexed by (x * K) >> 2F mod 1024 with
    K = round(1024/(2*pi) * 2^F): bit-exact between reference and RTL
    by construction, and only approximately 2*pi-periodic for large
    arguments -- stated here, not hidden;
  - SEL indexes a stream cyclically, the hardware's pre-history is
    zeros: they agree on every step exactly when the stream's last
    max-lag samples are zero, so a deep-lag build whose streams do not
    end in silence is refused rather than checked on a subset.

Still refused, each with a test: two space indexes on one definition,
a lag that does not fold to a constant, same-step helpers (SEL refuses
them too).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import sys

_dev_sel = pathlib.Path(__file__).resolve().parent.parent.parent.parent / "sel" / "src"
if _dev_sel.is_dir():  # sibling dev checkout; installed sel wins otherwise
    sys.path.insert(0, str(_dev_sel))

import sel  # noqa: E402
import sel.nodes as N  # noqa: E402
from sel.builtins import FUNCTIONS as _SEL_BUILTINS  # noqa: E402
from sel.parser import parse  # noqa: E402
from sel.printer import to_ascii  # noqa: E402

SINN = 1024
EXPN = 2048                      # exp table: EXPN+1 entries over [-8, 0]
EXPLO = -8.0


class Refuse(Exception):
    """slice never guesses: unsupported input is named and refused."""


# ---------------------------------------------------------------- op graph
@dataclasses.dataclass(frozen=True)
class Op:
    # const | in | reg | add | sub | mul | neg | sin | relu | step | exp
    # | div | sqrt
    kind: str
    a: object = None
    b: object = None          # for in/reg: the extra delay (int, 0 = none)


def _elem(name: str, e: int) -> str:
    return f"{name}__{e}"


# ------------------------------------------------------------- small folds
def _own(fn, ctx):
    """Does the program itself give `fn` a meaning? Then it is not the
    builtin of that name, whatever it looks like (F146)."""
    return fn in ctx.get("__own__", ()) or ctx.get(fn) is not None


def _own_names(mod, fn=None):
    names = {d.name for d in mod if getattr(d, "name", None) is not None}
    if fn is not None:
        names |= set(fn.params or ())
        names |= {d.name for d in fn.where}
        names |= {d.name for d in getattr(fn, "decls", ())}
    return frozenset(names)


def _fold(expr, ctx, ienv, modc):
    """Evaluate expr to a float using space binders (ienv), module
    constants (modc) and sidecar scalars; None when it does not fold."""
    if isinstance(expr, N.Num):
        return float(expr.text)
    if isinstance(expr, N.Name):
        if expr.id in ienv:
            return float(ienv[expr.id])
        k = ctx.get(expr.id)
        if k is not None and k[0] == "val":    # a helper's argument
            return None
        if expr.id in modc and not isinstance(modc[expr.id], list):
            return float(modc[expr.id])
        k = ctx.get(expr.id)
        if k is not None and k[0] == "const":
            return float(k[1])
        return None
    if isinstance(expr, N.Index) and isinstance(expr.base, N.Name):
        # a constant vector or matrix read at folded positions (the
        # causal mask M[i, j] and its pos[] inside an unrolled map)
        nm = expr.base.id
        idx = [_fold(a, ctx, ienv, modc) for a in expr.args]
        if any(v is None or v != int(v) for v in idx):
            return None
        idx = [int(v) for v in idx]
        k = ctx.get(nm)
        if k is not None and k[0] == "val":
            return None
        if k is not None and k[0] == "mapdef" and len(k[2]) == len(idx):
            # a positional definition that is constant at this position
            # (a mask). The result, None included, is remembered: a
            # definition holding signals is asked only once.
            _, d, names, scope = k
            memo, key = scope["__folds__"], (nm, *idx)
            if key not in memo:
                memo[key] = None
                memo[key] = _fold(d.body, scope, dict(zip(names, idx)), modc)
            return memo[key]
        vec = modc.get(nm)
        if not isinstance(vec, list):
            k = ctx.get(nm)
            if k is not None and k[0] == "constv" and len(idx) == 1:
                vec = k[1]
            elif k is not None and k[0] == "constm" and len(idx) == 2:
                r_, c_ = idx
                rows = k[1]
                if 0 <= r_ < len(rows) and 0 <= c_ < len(rows[0]):
                    return float(rows[r_][c_])
                return None
            elif k is not None and k[0] == "const3" and len(idx) == 3:
                b_, r_, c_ = idx
                mats = k[1]
                if (0 <= b_ < len(mats) and 0 <= r_ < len(mats[0])
                        and 0 <= c_ < len(mats[0][0])):
                    return float(mats[b_][r_][c_])
                return None
            else:
                return None
        if vec and isinstance(vec[0], list):
            if len(idx) != 2 or not (0 <= idx[0] < len(vec)
                                     and 0 <= idx[1] < len(vec[0])):
                return None
            return float(vec[idx[0]][idx[1]])
        if len(idx) != 1 or not (0 <= idx[0] < len(vec)):
            return None
        return float(vec[idx[0]])
    if isinstance(expr, N.BinOp) and expr.op in (">", ">=", "<", "<="):
        a = _fold(expr.left, ctx, ienv, modc)
        b = _fold(expr.right, ctx, ienv, modc)
        if a is None or b is None:
            return None
        return float({">": a > b, ">=": a >= b,
                      "<": a < b, "<=": a <= b}[expr.op])
    if isinstance(expr, N.App):
        a = _fold(expr.fn, ctx, ienv, modc)
        b = _fold(expr.arg, ctx, ienv, modc)
        if a is None or b is None:
            return None
        return a * b                       # juxtaposition of scalars
    if isinstance(expr, N.Neg):
        v = _fold(expr.expr, ctx, ienv, modc)
        return None if v is None else -v
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name) \
            and expr.fn.id == "sqrt" and len(expr.args) == 1 \
            and not _own("sqrt", ctx):
        v = _fold(expr.args[0], ctx, ienv, modc)
        return None if v is None or v < 0 else math.sqrt(v)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name) \
            and expr.fn.id == "exp" and len(expr.args) == 1 \
            and not _own("exp", ctx):
        v = _fold(expr.args[0], ctx, ienv, modc)
        return None if v is None or v > 700 else math.exp(v)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name) \
            and expr.fn.id in ("relu", "abs") and len(expr.args) == 1 \
            and not _own(expr.fn.id, ctx):
        v = _fold(expr.args[0], ctx, ienv, modc)
        if v is None:
            return None
        return max(0.0, v) if expr.fn.id == "relu" else abs(v)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name) \
            and expr.fn.id in ("min", "max") and len(expr.args) == 2 \
            and not _own(expr.fn.id, ctx):
        va = _fold(expr.args[0], ctx, ienv, modc)
        vb = _fold(expr.args[1], ctx, ienv, modc)
        if va is None or vb is None:
            return None
        return min(va, vb) if expr.fn.id == "min" else max(va, vb)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name) \
            and expr.fn.id == "clip" and len(expr.args) == 3 \
            and not _own("clip", ctx):
        vx = _fold(expr.args[0], ctx, ienv, modc)
        vlo = _fold(expr.args[1], ctx, ienv, modc)
        vhi = _fold(expr.args[2], ctx, ienv, modc)
        if vx is None or vlo is None or vhi is None or vlo > vhi:
            return None
        return min(max(vx, vlo), vhi)
    if isinstance(expr, N.BinOp) and expr.op in ("+", "-", "*", "/", "^"):
        a = _fold(expr.left, ctx, ienv, modc)
        b = _fold(expr.right, ctx, ienv, modc)
        if a is None or b is None:
            return None
        if expr.op == "+":
            return a + b
        if expr.op == "-":
            return a - b
        if expr.op == "*":
            return a * b
        if expr.op == "/":
            return a / b if b != 0 else None
        return a ** b
    return None


def _fold_int(expr, ctx, ienv, modc):
    v = _fold(expr, ctx, ienv, modc)
    if v is None or not float(v).is_integer():
        return None
    return int(v)


def _lag_of(idx, tname, ctx, ienv, modc):
    """idx == tname - k for a constant k >= 0 -> k; else None.
    Handles t, t-1, t-1-i and t-(1+i) with i a bound space index."""
    if isinstance(idx, N.Name) and idx.id == tname:
        return 0
    if isinstance(idx, N.BinOp) and idx.op == "-":
        inner = _lag_of(idx.left, tname, ctx, ienv, modc)
        if inner is not None:
            k = _fold_int(idx.right, ctx, ienv, modc)
            if k is not None:
                return inner + k
    return None


def _domain(bind, ctx, ienv, modc, where_of):
    d = bind.domain
    if not (isinstance(d, N.BinOp) and d.op == ".."):
        raise Refuse(f"the index '{bind.name}' (in '{where_of}') needs a "
                     "lo..hi range to compile")
    lo = _fold_int(d.left, ctx, ienv, modc)
    hi = _fold_int(d.right, ctx, ienv, modc)
    if lo is None or hi is None or hi < lo:
        raise Refuse(f"the range of '{bind.name}' (in '{where_of}') does not "
                     "fold to constants")
    return lo, hi


# ----------------------------------------------------------------- lowering
# A lowered value is a scalar Op or, for SEL's value-level vectors
# (w[t] a [4], x[t-1] a row), a LIST of Ops -- one per element. The
# unrolling happens here, so every backend still sees scalars.

def _shape(v):
    return len(v) if isinstance(v, list) else None


def _vshape(v):
    """None (a scalar), (n,) or (n, m) of a lowered value."""
    if not isinstance(v, list):
        return None
    if v and isinstance(v[0], list):
        return (len(v), len(v[0]))
    return (len(v),)


def _emap(f, v):
    if isinstance(v, list):
        return [_emap(f, x) for x in v]
    return f(v)


def _zip2(a, b, f, where_of, what):
    sa, sb = _vshape(a), _vshape(b)
    if sa is None and sb is None:
        return f(a, b)
    if sa is None:
        return _emap(lambda y: f(a, y), b)
    if sb is None:
        return _emap(lambda x: f(x, b), a)
    if len(sa) == 1 and len(sb) == 1:
        if sa != sb:
            raise Refuse(f"shape mismatch in {what} (in the definition of "
                         f"'{where_of}'): [{sa[0]}] against [{sb[0]}]")
        return [f(x, y) for x, y in zip(a, b)]
    # at least one side is a matrix: numpy broadcasting over size-1
    # axes, so reshape(u, n, 1) * reshape(v, 1, m) is the outer product
    na = (1,) + sa if len(sa) == 1 else sa
    nb = (1,) + sb if len(sb) == 1 else sb
    rows = max(na[0], nb[0])
    cols = max(na[1], nb[1])
    for d in (0, 1):
        if na[d] not in (1, (rows, cols)[d]) or nb[d] not in (1, (rows, cols)[d]):
            raise Refuse(f"shape mismatch in {what} (in the definition of "
                         f"'{where_of}'): {sa} against {sb}")
    ma = a if len(sa) == 2 else [a]
    mb = b if len(sb) == 2 else [b]
    return [[f(ma[i if na[0] > 1 else 0][j if na[1] > 1 else 0],
               mb[i if nb[0] > 1 else 0][j if nb[1] > 1 else 0])
             for j in range(cols)] for i in range(rows)]


def _sumtree(terms):
    """Balanced tree of adds: depth ceil(log2(n)) instead of n-1, so an
    8-tap FIR adds in 3 levels, not 7. Fixed-point addition that wraps
    at the word is associative, so every register value is bit-identical
    to the chain's and the integer reference does not change."""
    while len(terms) > 1:
        terms = [Op("add", terms[i], terms[i + 1])
                 if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    return terms[0]


def _is_const(op, v):
    return isinstance(op, Op) and op.kind == "const" and op.a == v


def _map_op(kind, x, y):
    """An op in a map, where masks make many operands a constant 0 or 1.
    0*y, 1*y and 0+y are exact in fixed point, so they cost nothing."""
    if kind == "mul":
        if _is_const(x, 0.0) or _is_const(y, 0.0):
            return Op("const", 0.0)
        if _is_const(x, 1.0):
            return y
        if _is_const(y, 1.0):
            return x
    if kind == "add" and _is_const(x, 0.0):
        return y
    if kind in ("add", "sub") and _is_const(y, 0.0):
        return x
    return Op(kind, x, y)


def _split_const(op):
    """op as (c, rest) with op = c + rest, rest None when op is constant;
    looks through sums only."""
    if op.kind == "const":
        return op.a, None
    if op.kind in ("add", "sub"):
        (ca, ra), (cb, rb) = _split_const(op.a), _split_const(op.b)
        if op.kind == "sub":
            cb = -cb
            rb = None if rb is None else Op("neg", rb)
        if ra is None or rb is None:
            return ca + cb, rb if ra is None else ra
        if (ca, cb) == (0.0, 0.0):
            return 0.0, op
        return ca + cb, Op("add", ra, rb)
    return 0.0, op


def _drop_masked(scores, lim, tau):
    """Softmin scores with a mask constant the word cannot hold (the
    corpus writes 1e9) -> (kept indexes, their scores).

    Two exact steps and one bounded one. A softmin does not change when
    every score moves by the same amount, so the smallest constant part
    is subtracted: a row that is masked everywhere becomes the unmasked
    softmin SEL computes. Every remaining score must fit the word, so
    two of them differ by less than 2*lim; an index whose constant is
    2*lim + 32*tau above the smallest therefore weighs less than
    exp(-32), about 1e-14, and is dropped."""
    parts = [_split_const(s_) for s_ in scores]
    if all(abs(c) < lim for c, _ in parts):
        return list(range(len(scores))), scores
    low = min(c for c, _ in parts)
    keep, out = [], []
    for i, (c, rest) in enumerate(parts):
        if c - low > 2 * lim + 32 * tau:
            continue
        keep.append(i)
        if rest is None:
            out.append(Op("const", c - low))
        else:
            out.append(rest if c == low
                       else Op("add", Op("const", c - low), rest))
    return keep, out


def _extents(var, expr, ctx, modc, seen=None):
    """Every length the index `var` is given by the arrays it reads in
    expr -- SEL's own rule for a bare index. {length: the array}."""
    seen = set() if seen is None else seen
    found = {}

    def walk(e):
        if isinstance(e, (list, tuple)):
            for x in e:
                walk(x)
            return
        if not hasattr(e, "__dataclass_fields__"):
            return
        if isinstance(e, N.Binder) and any(
                getattr(b, "name", None) == var
                or var in getattr(b, "names", ()) for b in e.binds):
            return                       # an inner binder of that name
        if isinstance(e, N.Index) and isinstance(e.base, N.Name):
            for pos, a in enumerate(e.args):
                if isinstance(a, N.Name) and a.id == var:
                    known(e.base.id, pos)
        for f in e.__dataclass_fields__:
            walk(getattr(e, f))

    def known(nm, pos):
        k = ctx.get(nm)
        if k is None:
            if isinstance(modc.get(nm), list):
                found.setdefault(len(modc[nm]), nm)
        elif k[0] == "seq":
            found.setdefault(k[1], nm)
        elif k[0] == "constv":
            found.setdefault(len(k[1]), nm)
        elif k[0] == "constm" and pos < 2:
            found.setdefault(len(k[1]) if pos == 0 else len(k[1][0]), nm)
        elif k[0] == "const3" and pos < 3:
            found.setdefault(
                len(k[1]) if pos == 0 else
                len(k[1][0]) if pos == 1 else len(k[1][0][0]), nm)
        elif k[0] == "mapdef" and pos < len(k[2]):
            _, d, names, scope = k
            if (id(d), pos) not in seen:
                seen.add((id(d), pos))
                for n, who in _extents(names[pos], d.body, scope, modc,
                                       seen).items():
                    found.setdefault(n, who)

    walk(expr)
    return found


def _extent(var, expr, ctx, modc, where_of):
    found = _extents(var, expr, ctx, modc)
    if len(found) != 1:
        what = ("no array gives it a length" if not found else
                "its arrays disagree: " + ", ".join(
                    f"{n} from '{who}'" for n, who in sorted(found.items())))
        raise Refuse(f"the range of the index '{var}' (in the definition "
                     f"of '{where_of}') is not determined: {what}")
    return next(iter(found))


def _inline(d, args, scope, ctx, where_of, ienv, modc):
    """A call to a helper defined in the program: its body is lowered
    with the arguments in place. Scope is lexical -- the body sees its
    parameters and its own surroundings, never the caller's indexes."""
    if d.where:
        raise Refuse(f"the helper '{d.name}' has a where-block; only a "
                     f"one-expression helper is inlined (in the "
                     f"definition of '{where_of}')")
    if len(args) != len(d.params):
        raise Refuse(f"'{d.name}' takes {len(d.params)} argument(s), got "
                     f"{len(args)} (in the definition of '{where_of}')")
    active = ctx.get("__calls__", ())
    if d.name in active:
        raise Refuse(f"the helper '{d.name}' calls itself")
    inner, at = dict(scope), {}
    inner["__calls__"] = active + (d.name,)
    inner["__own__"] = frozenset(inner.get("__own__", ())) | set(d.params)
    for p, a in zip(d.params, args):
        v = _fold(a, ctx, ienv, modc)
        if v is not None:
            at[p] = v
        else:
            inner[p] = ("val", lower(a, ctx, where_of, ienv, modc))
    return lower(d.body, inner, d.name, at, modc)


def lower(expr, ctx, where_of: str, ienv, modc):
    """SEL expression -> op tree (or a list of them, for a vector).
    ctx: name -> ('const', v) | ('constv', [v...]) | ('constm', [[v]])
    | ('stream', size|None) | ('reg', size|None); ienv binds sum
    indexes to ints; where_of names the definition for refusals."""
    if isinstance(expr, N.Num):
        return Op("const", float(expr.text))
    fv = _fold(expr, ctx, ienv, modc)
    if fv is not None:
        return Op("const", fv)
    if isinstance(expr, N.Vec):
        return [lower(it, ctx, where_of, ienv, modc) for it in expr.items]
    if isinstance(expr, N.Name):
        if expr.id in ienv:
            return Op("const", float(ienv[expr.id]))
        k = ctx.get(expr.id)
        if k is not None and k[0] == "val":
            return k[1]
        if expr.id in modc and not isinstance(modc[expr.id], list):
            return Op("const", float(modc[expr.id]))
        if k is None:
            raise Refuse(f"unknown name '{expr.id}' in the definition of '{where_of}'")
        if k[0] == "const":
            return Op("const", k[1])
        if k[0] == "constv":
            return [Op("const", float(x)) for x in k[1]]
        raise Refuse(f"'{expr.id}' used without an index in the definition of "
                     f"'{where_of}' -- streams and state are sampled as x[t-1]")
    if isinstance(expr, N.Index):
        return _lower_index(expr, ctx, where_of, ienv, modc)
    if isinstance(expr, N.BinOp):
        if expr.op in ("+", "-", "*"):
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            kind = {"+": "add", "-": "sub", "*": "mul"}[expr.op]
            mk = _map_op if "__L__" in ctx else Op
            return _zip2(a, b, lambda x, y: mk(kind, x, y), where_of,
                         f"'{expr.op}'")
        if expr.op == ".":
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            if _shape(a) is None or _shape(a) != _shape(b):
                raise Refuse(f"'.' needs two vectors of one length (in the "
                             f"definition of '{where_of}')")
            return _sumtree([Op("mul", x, y) for x, y in zip(a, b)])
        if expr.op == "/":
            c = _fold(expr.right, ctx, ienv, modc)
            if c is not None:
                if c == 0.0:
                    raise Refuse(f"division by zero in the definition of '{where_of}'")
                a = lower(expr.left, ctx, where_of, ienv, modc)
                r = Op("const", 1.0 / c)
                return _zip2(a, r, lambda x, y: Op("mul", x, y), where_of, "'/'")
            # division by a SIGNAL (THESIS.md T1): the quotient
            # (a << F) / b, truncated toward zero exactly as Verilog's
            # signed '/' truncates, and 0 when the divisor is 0 (stated,
            # not hidden: a mux guards the divider). SEL's float answer
            # stays the referee, so a stream that brings the divisor
            # near zero drifts past the sidecar bound and refuses the
            # build on the data.
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            if _shape(b) is not None:
                raise Refuse(f"cannot compile division by a vector (in "
                             f"the definition of '{where_of}')")
            return _emap(lambda x: Op("div", x, b), a)
        if expr.op == "^":
            n = _fold_int(expr.right, ctx, ienv, modc)
            if n is None or n < 1 or n > 8:
                raise Refuse(f"cannot compile '^' (in the definition of "
                             f"'{where_of}'): only literal integer powers "
                             "1..8 compile, as repeated multiplies")
            a = lower(expr.left, ctx, where_of, ienv, modc)

            def pw(x):
                out = x
                for _ in range(n - 1):
                    out = Op("mul", out, x)
                return out
            return _emap(pw, a)
        if expr.op == ">":
            z = _fold(expr.right, ctx, ienv, modc)
            if z != 0.0:
                raise Refuse(f"only '(u > 0)' compiles as a signal "
                             f"comparison (in the definition of "
                             f"'{where_of}'): relu's own gate")
            a = lower(expr.left, ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("step", x), a)
        raise Refuse(f"cannot compile '{expr.op}' (in the definition of "
                     f"'{where_of}'): supported operators are + - * / ^ .")
    if isinstance(expr, N.Neg):
        a = lower(expr.expr, ctx, where_of, ienv, modc)
        return _emap(lambda x: Op("neg", x), a)
    if isinstance(expr, N.App):
        # juxtaposition: a constant MATRIX applied to a vector
        if isinstance(expr.fn, N.Name):
            k = ctx.get(expr.fn.id)
            if k is not None and k[0] == "constm":
                v = lower(expr.arg, ctx, where_of, ienv, modc)
                rows = k[1]
                if _shape(v) != len(rows[0]):
                    raise Refuse(f"'{expr.fn.id}' is a {len(rows)}x"
                                 f"{len(rows[0])} matrix applied to a "
                                 f"[{_shape(v)}] vector (in the definition "
                                 f"of '{where_of}')")
                return [_sumtree([Op("mul", Op("const", float(c)), x)
                                  for c, x in zip(row, v)]) for row in rows]
        # a RUNTIME matrix -- a register carried whole, W1[t-1] x[t-1]
        # (a learner's weights) -- applies as rows of dot products; a
        # scalar juxtaposition is a multiply
        mv = lower(expr.fn, ctx, where_of, ienv, modc)
        sh = _vshape(mv)
        if sh is not None and len(sh) == 2:
            v = lower(expr.arg, ctx, where_of, ienv, modc)
            if _shape(v) != sh[1]:
                raise Refuse(f"a {sh[0]}x{sh[1]} matrix applied to a "
                             f"[{_shape(v)}] vector (in the definition "
                             f"of '{where_of}')")
            return [_sumtree([Op("mul", mv[i][j], v[j])
                              for j in range(sh[1])])
                    for i in range(sh[0])]
        if sh is None:
            v = lower(expr.arg, ctx, where_of, ienv, modc)
            mk = _map_op if "__L__" in ctx else Op
            return _emap(lambda x: mk("mul", mv, x), v)
        raise Refuse(f"cannot compile the application of "
                     f"'{getattr(expr.fn, 'id', '?')}' (in the definition of "
                     f"'{where_of}'): only a matrix or a scalar applies")
    if isinstance(expr, N.Call):
        fn = expr.fn.id if isinstance(expr.fn, N.Name) else None
        k = ctx.get(fn)
        if k is not None and k[0] == "helper":
            return _inline(k[1], expr.args, k[2], ctx, where_of, ienv, modc)
        if fn is not None and _own(fn, ctx):
            raise Refuse(f"cannot compile the call to '{fn}' (in the "
                         f"definition of '{where_of}'): the program defines "
                         f"'{fn}' itself, and only a one-expression helper "
                         "of a map is inlined")
        if fn == "mean" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(a)
            if sh is None or len(sh) != 1:
                raise Refuse(f"mean takes one vector (in the definition "
                             f"of '{where_of}')")
            return Op("mul", _sumtree(list(a)), Op("const", 1.0 / sh[0]))
        if fn == "norm" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(a)
            if sh is None:
                raise Refuse(f"norm takes a vector (in the definition "
                             f"of '{where_of}')")

            def _norm_vec(vec):
                inv_n = Op("const", 1.0 / len(vec))
                mu = Op("mul", _sumtree(list(vec)), inv_n)
                centered = [Op("sub", x, mu) for x in vec]
                var = Op("mul", _sumtree([Op("mul", d_, d_)
                                          for d_ in centered]), inv_n)
                std = Op("sqrt", Op("add", var, Op("const", 1e-5)))
                return [Op("div", d_, std) for d_ in centered]

            return _norm_vec(a) if len(sh) == 1 else [_norm_vec(r_) for r_ in a]
        if fn == "sqrt" and len(expr.args) == 1:
            c = _fold(expr.args[0], ctx, ienv, modc)
            if c is not None:
                if c < 0:
                    raise Refuse(f"sqrt of the negative constant {c} (in "
                                 f"the definition of '{where_of}')")
                return Op("const", math.sqrt(c))
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("sqrt", x), a)
        if fn in ("sin", "relu", "exp") and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op(fn, x), a)
        if fn == "abs" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("add", Op("relu", x),
                                      Op("relu", Op("neg", x))), a)
        if fn in ("min", "max") and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(a)
            if sh is None or len(sh) != 1:
                raise Refuse(f"{fn} over one argument takes a 1D vector "
                             f"(in the definition of '{where_of}')")
            acc = a[0]
            for x in a[1:]:
                acc = (Op("sub", acc, Op("relu", Op("sub", acc, x)))
                       if fn == "min"
                       else Op("add", acc, Op("relu", Op("sub", x, acc))))
            return acc
        if fn in ("min", "max") and len(expr.args) == 2:
            la = lower(expr.args[0], ctx, where_of, ienv, modc)
            lb = lower(expr.args[1], ctx, where_of, ienv, modc)
            pair = ((lambda x, y: Op("sub", x, Op("relu", Op("sub", x, y))))
                    if fn == "min"
                    else (lambda x, y: Op("add", x, Op("relu", Op("sub", y, x)))))
            return _zip2(la, lb, pair, where_of, f"'{fn}'")
        if fn == "clip" and len(expr.args) == 3:
            lx = lower(expr.args[0], ctx, where_of, ienv, modc)
            llo = lower(expr.args[1], ctx, where_of, ienv, modc)
            lhi = lower(expr.args[2], ctx, where_of, ienv, modc)

            def _cvals(v):
                if isinstance(v, Op) and v.kind == "const":
                    return [v.a]
                if isinstance(v, list) and v and all(
                        isinstance(it, Op) and it.kind == "const" for it in v):
                    return [it.a for it in v]
                return None

            clo, chi = _cvals(llo), _cvals(lhi)
            if clo is not None and chi is not None:
                n_ = max(len(clo), len(chi))
                if len(clo) in (1, n_) and len(chi) in (1, n_):
                    for i_ in range(n_):
                        if clo[i_ if len(clo) > 1 else 0] > chi[i_ if len(chi) > 1 else 0]:
                            raise Refuse(
                                f"clip's lower bound exceeds its upper bound "
                                f"(in the definition of '{where_of}')")
            # hi - relu(hi - (lo + relu(x - lo))) references x ONCE, so
            # interval arithmetic in formal.py keeps exact [lo, hi] bounds.
            clamped_lo = _zip2(
                lx, llo,
                lambda x, lo_: Op("add", lo_, Op("relu", Op("sub", x, lo_))),
                where_of, "'clip'")
            return _zip2(
                clamped_lo, lhi,
                lambda u_, hi_: Op("sub", hi_, Op("relu", Op("sub", hi_, u_))),
                where_of, "'clip'")
        if fn == "reshape" and len(expr.args) >= 2:
            dims = [_fold_int(d, ctx, ienv, modc) for d in expr.args[1:]]
            if any(d is None or d < 1 for d in dims) or len(dims) > 2:
                raise Refuse(f"reshape needs one or two constant positive "
                             f"dims (in the definition of '{where_of}')")
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = []
            _emap(flat.append, a)
            want = dims[0] * (dims[1] if len(dims) == 2 else 1)
            if len(flat) != want:
                raise Refuse(f"reshape to {tuple(dims)} needs {want} "
                             f"elements, got {len(flat)} (in the "
                             f"definition of '{where_of}')")
            if len(dims) == 1:
                return flat
            m = dims[1]
            return [flat[i * m:(i + 1) * m] for i in range(dims[0])]
        raise Refuse(f"cannot compile the call to '{fn}' (in the definition of "
                     f"'{where_of}'): sin, relu, exp, sqrt, mean, norm, abs, "
                     "min, max, clip and reshape are the supported functions")
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "sum":
        binds = expr.binds
        if len(binds) == 1 and isinstance(binds[0], N.BindVar) \
                and ctx.get("__L__") is not None:
            # a bare +[j] in a map runs over the arrays it indexes
            bname = binds[0].name
            lo, hi = 0, _extent(bname, expr.body, ctx, modc, where_of) - 1
        elif len(binds) == 1 and isinstance(binds[0], N.BindIn):
            b = binds[0]
            lo, hi = _domain(b, ctx, ienv, modc, where_of)
            bname = b.name
        else:
            raise Refuse(f"only a sum over one i: lo..hi index compiles "
                         f"(in the definition of '{where_of}')")
        terms = []
        for e in range(lo, hi + 1):
            ienv2 = dict(ienv)
            ienv2[bname] = e
            t_ = lower(expr.body, ctx, where_of, ienv2, modc)
            if _shape(t_) is not None and "__L__" not in ctx:
                raise Refuse(f"a sum's body must be scalar (in the "
                             f"definition of '{where_of}')")
            terms.append(t_)
        if "__L__" not in ctx:
            return _sumtree(terms)
        shapes = {_vshape(t_) for t_ in terms}
        if len(shapes) != 1:
            raise Refuse(f"a sum's body must keep one shape (in the "
                         f"definition of '{where_of}')")

        def total(ops):
            live = [o for o in ops if not _is_const(o, 0.0)]
            return _sumtree(live) if live else Op("const", 0.0)
        sh = next(iter(shapes))
        if sh is None:
            return total(terms)
        if len(sh) != 1:
            raise Refuse(f"a sum's body must be a scalar or a vector (in "
                         f"the definition of '{where_of}')")
        return [total([t_[e] for t_ in terms]) for e in range(sh[0])]
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "E":
        # E[j ~ %[j; tau] score] value: the softmin expectation over
        # positions -- attention's weighted sum (THESIS.md T1). SEL's
        # weights are softmax(-score/tau); the datapath computes
        # e_j = exp((min_k score_k - score_j)/tau) through the exp
        # table (arguments <= 0, inside its domain while the scores
        # stay within 8*tau of their minimum -- beyond that a weight
        # saturates at exp(-8), the table's stated edge) and divides
        # ONCE per output element: sum(e_j * v_j) / sum(e_j), the
        # same real number as sum(softmax_j * v_j). min comes from
        # relu: min(a, b) = a - relu(a - b), no new primitive.
        L_ = ctx.get("__L__")
        if L_ is None:
            raise Refuse(f"E[...] compiles only inside a map over "
                         f"positions (in the definition of '{where_of}')")
        if len(expr.binds) != 1 or not isinstance(expr.binds[0], N.BindDraw):
            raise Refuse(f"E takes one draw, j ~ %[j; tau] score (in "
                         f"the definition of '{where_of}')")
        bd = expr.binds[0]
        dist = bd.dist
        if not (isinstance(dist, N.Binder)
                and getattr(dist, "kind", None) == "soft"):
            raise Refuse(f"only a draw from a softmin %[j; tau] score "
                         f"compiles (in the definition of '{where_of}')")
        if len(bd.names) != 1 or len(dist.binds) != 1 \
                or not isinstance(dist.binds[0], N.BindVar):
            raise Refuse(f"the draw must bind the softmin's own single "
                         f"index (in the definition of '{where_of}')")
        j = bd.names[0]
        if j != dist.binds[0].name:
            raise Refuse(f"the draw '{j}' must be the softmin's own "
                         f"index '{dist.binds[0].name}' (in the "
                         f"definition of '{where_of}')")
        tau = 1.0 if dist.temp is None else _fold(dist.temp, ctx, ienv, modc)
        if tau is None or tau <= 0:
            raise Refuse(f"the softmin temperature must fold to a "
                         f"positive constant (in the definition of "
                         f"'{where_of}')")
        scores, vals = [], []
        for e in range(_extent(j, (dist.body, expr.body), ctx, modc,
                               where_of)):
            ienv2 = dict(ienv)
            ienv2[j] = e
            s_ = lower(dist.body, ctx, where_of, ienv2, modc)
            if _shape(s_) is not None:
                raise Refuse(f"the softmin needs a scalar score per "
                             f"position (in the definition of "
                             f"'{where_of}')")
            scores.append(s_)
        keep, scores = _drop_masked(scores, ctx["__lim__"], tau)
        for e in keep:
            ienv2 = dict(ienv)
            ienv2[j] = e
            vals.append(lower(expr.body, ctx, where_of, ienv2, modc))
        m = scores[0]
        for s_ in scores[1:]:
            m = Op("sub", m, Op("relu", Op("sub", m, s_)))
        inv = Op("const", 1.0 / tau)
        es = [Op("exp", Op("mul", inv, Op("sub", m, s_))) for s_ in scores]
        den = _sumtree(es)
        sh = _shape(vals[0])
        if any(_shape(v) != sh for v in vals):
            raise Refuse(f"E's value must keep one shape across "
                         f"positions (in the definition of '{where_of}')")
        if sh is None:
            return Op("div",
                      _sumtree([Op("mul", e_, v)
                                for e_, v in zip(es, vals)]), den)
        return [Op("div",
                   _sumtree([Op("mul", e_, v[d])
                             for e_, v in zip(es, vals)]), den)
                for d in range(sh)]
    raise Refuse(f"cannot compile a {type(expr).__name__} node "
                 f"(in the definition of '{where_of}')")


def _lower_index(expr, ctx, where_of, ienv, modc):
    if not isinstance(expr.base, N.Name):
        raise Refuse(f"only simple name[...] indexing compiles "
                     f"(in the definition of '{where_of}')")
    name, tname = expr.base.id, ctx["__t__"][1]
    k = ctx.get(name)
    if k is None:
        raise Refuse(f"unknown name '{name}' in the definition of '{where_of}'")
    if k[0] == "const3" and 1 <= len(expr.args) <= 3:
        idxs = [_fold_int(a, ctx, ienv, modc) for a in expr.args]
        if any(v is None for v in idxs):
            raise Refuse(f"the indexes of '{name}' (in the definition of "
                         f"'{where_of}') do not fold to constants")
        mats = k[1]
        dims3 = (len(mats), len(mats[0]), len(mats[0][0]))
        if any(not (0 <= idxs[m] < dims3[m]) for m in range(len(idxs))):
            raise Refuse(f"'{name}{idxs}' is out of range (in the "
                         f"definition of '{where_of}')")
        if len(idxs) == 1:
            return [[Op("const", float(c)) for c in row]
                    for row in mats[idxs[0]]]
        if len(idxs) == 2:
            return [Op("const", float(c)) for c in mats[idxs[0]][idxs[1]]]
        return Op("const", float(mats[idxs[0]][idxs[1]][idxs[2]]))
    if k[0] == "constm" and len(expr.args) == 2:
        # a constant matrix read at two folded positions (a mask M[i, j]
        # inside an unrolled map)
        r_ = _fold_int(expr.args[0], ctx, ienv, modc)
        c_ = _fold_int(expr.args[1], ctx, ienv, modc)
        if r_ is None or c_ is None:
            raise Refuse(f"the indexes of '{name}' (in the definition of "
                         f"'{where_of}') do not fold to constants")
        rows = k[1]
        if not (0 <= r_ < len(rows) and 0 <= c_ < len(rows[0])):
            raise Refuse(f"'{name}[{r_}, {c_}]' is out of range (in the "
                         f"definition of '{where_of}')")
        return Op("const", float(rows[r_][c_]))
    if k[0] == "mapdef" and len(expr.args) == len(k[2]):
        pos = []
        for a in expr.args:
            v = _fold_int(a, ctx, ienv, modc)
            if v is None:
                raise Refuse(f"the position index of '{name}' (in the "
                             f"definition of '{where_of}') does not fold "
                             "to a constant inside the unrolled map")
            pos.append(v)
        return _map_read(name, tuple(pos), ctx, modc)
    if len(expr.args) != 1:
        raise Refuse(f"'{name}' takes one index (in the definition of "
                     f"'{where_of}'): a vector is carried whole, w[t-1], "
                     "not element by element")
    if k[0] == "seq":
        # the sequence input of a map: position p's vector is dm of the
        # L*dm parallel input words, position-major
        _, L_, dm_, snm = k
        p_ = _fold_int(expr.args[0], ctx, ienv, modc)
        if p_ is None:
            raise Refuse(f"the position index of '{name}' (in the "
                         f"definition of '{where_of}') does not fold to "
                         "a constant inside the unrolled map")
        if not (0 <= p_ < L_):
            raise Refuse(f"'{name}[{p_}]' is outside the sequence "
                         f"(length {L_}, in the definition of "
                         f"'{where_of}')")
        if dm_ is None:
            return Op("in", _elem(snm, p_), 0)
        return [Op("in", _elem(snm, p_ * dm_ + e), 0) for e in range(dm_)]

    if k[0] == "constv":
        e = _fold_int(expr.args[0], ctx, ienv, modc)
        if e is None:
            raise Refuse(f"the index of '{name}' (in the definition of "
                         f"'{where_of}') does not fold to a constant")
        if not (0 <= e < len(k[1])):
            raise Refuse(f"'{name}[{e}]' is out of range (in the definition "
                         f"of '{where_of}'): '{name}' has {len(k[1])} entries")
        return Op("const", float(k[1][e]))
    if k[0] == "const":
        raise Refuse(f"'{name}' is a scalar constant and cannot be indexed "
                     f"(in the definition of '{where_of}')")
    if k[0] == "constm":
        raise Refuse(f"'{name}' is a constant matrix: apply it to a vector, "
                     f"{name} v (in the definition of '{where_of}')")

    g = _lag_of(expr.args[0], tname, ctx, ienv, modc)
    if g is None:
        raise Refuse(f"cannot compile the lag in '{name}[...]' (in the "
                     f"definition of '{where_of}'): the time index must "
                     f"be {tname} minus a constant")
    size = k[1]
    if k[0] == "stream":
        if g < 1:
            raise Refuse(f"'{name}[{tname}]' samples the input being applied "
                         f"this step (in the definition of '{where_of}'): "
                         f"streams are sampled at {tname}-1 or earlier")
        if size is None:
            return Op("in", name, g - 1)
        return [Op("in", _elem(name, e), g - 1) for e in range(size)]
    if k[0] == "reg":
        if g < 1:
            raise Refuse(f"'{name}[{tname}]' refers to the value being computed "
                         f"this step; state is sampled at {tname}-1 or earlier "
                         f"(in the definition of '{where_of}')")
        if size is None:
            return Op("reg", name, g - 1)
        if isinstance(size, tuple):
            n_, m_ = size
            return [[Op("reg", _elem(name, i * m_ + j), g - 1)
                     for j in range(m_)] for i in range(n_)]
        return [Op("reg", _elem(name, e), g - 1) for e in range(size)]
    raise AssertionError(k[0])


# ------------------------------------------------------------------ front
@dataclasses.dataclass
class Design:
    name: str
    width: int
    frac: int
    streams: list              # flattened port names, in port order
    consts: dict               # name -> float | [float...]
    regs: list                 # (flat name, Op, base_float)
    sdelay: dict               # flat stream name -> extra delays needed
    rdelay: dict               # flat reg name -> extra delays needed
    src: str


def _holds_one(d: Design) -> Design:
    """(u > 0), exp and sin all answer 1.0 somewhere. A word with no
    integer bit (Q1.15) holds less than 1.0: the RTL would wrap to -1
    where the reference says +1, so the format is refused (F143)."""
    if d.frac < d.width - 1:
        return d
    for kind, spelled in (("step", "(u > 0)"), ("exp", "exp"),
                          ("sin", "sin")):
        for n, op, _ in d.regs:
            if _has_kind(op, kind):
                raise Refuse(
                    f"{spelled} in the definition of '{n}' answers 1.0, "
                    f"which does not fit Q{d.width - d.frac}.{d.frac}; "
                    "give the format one more integer bit")
    return d


def _module_consts(mod, overrides=None):
    """Top-level constant definitions (scalars, vectors, matrices)."""
    out = {}
    scope = {"__own__": _own_names(mod)}
    for d in mod:
        if (getattr(d, "params", None) is None
                and getattr(d, "index", None) is None
                and getattr(d, "name", None) is not None
                and getattr(d, "body", None) is not None):
            if (overrides and d.name in overrides
                    and not isinstance(overrides[d.name], (list, tuple))):
                out[d.name] = float(overrides[d.name])
                continue
            v = _fold(d.body, scope, {}, out)
            if v is not None:
                out[d.name] = v
                continue
            b = d.body
            if isinstance(b, N.Vec):
                if b.items and isinstance(b.items[0], N.Vec):
                    rows = []
                    ok = True
                    w0 = len(b.items[0].items)
                    for rv in b.items:
                        if not isinstance(rv, N.Vec) or len(rv.items) != w0:
                            ok = False
                            break
                        row = [_fold(it, scope, {}, out) for it in rv.items]
                        if any(x is None for x in row):
                            ok = False
                            break
                        rows.append([float(x) for x in row])
                    if ok and w0 > 0:
                        out[d.name] = rows
                        continue
                else:
                    vals = [_fold(it, scope, {}, out) for it in b.items]
                    if vals and all(x is not None for x in vals):
                        out[d.name] = [float(x) for x in vals]
                        continue
            if (isinstance(b, N.Call) and isinstance(b.fn, N.Name)
                    and b.fn.id == "linspace" and len(b.args) == 3
                    and not _own("linspace", scope)):
                a0 = _fold(b.args[0], scope, {}, out)
                a1 = _fold(b.args[1], scope, {}, out)
                n_ = _fold(b.args[2], scope, {}, out)
                if None not in (a0, a1, n_) and n_ == int(n_) and n_ >= 1:
                    n_ = int(n_)
                    # sel's own grid, rounding included: its points can
                    # miss an integer by one ulp, which flips a mask's
                    # comparison, and SEL's answer is the meaning
                    out[d.name] = [float(x) for x in
                                   _SEL_BUILTINS["linspace"](a0, a1, n_)]
    return out


def _stream_decl(s):
    """A sidecar stream entry: 'x' (scalar) or {'name': 'x', 'size': 4}."""
    if isinstance(s, str):
        return s, None
    return s["name"], int(s["size"])


def _rescan_delays(regs):
    sdelay: dict = {}
    rdelay: dict = {}

    def scan(op):
        if op.kind == "in" and (op.b or 0) > 0:
            sdelay[op.a] = max(sdelay.get(op.a, 0), op.b)
        if op.kind == "reg" and (op.b or 0) > 0:
            rdelay[op.a] = max(rdelay.get(op.a, 0), op.b)
        for ch in (op.a, op.b):
            if hasattr(ch, "kind"):
                scan(ch)

    for _, op, _ in regs:
        scan(op)
    return sdelay, rdelay


def _has_reg(op, memo=None):
    if memo is None:
        memo = {}
    if id(op) in memo:
        return memo[id(op)]
    if op.kind == "reg":
        r = True
    else:
        r = any(_has_reg(ch, memo) for ch in (op.a, op.b)
                if hasattr(ch, "kind"))
    memo[id(op)] = r
    return r


def _has_mul(op):
    if op.kind == "mul":
        return True
    return any(_has_mul(ch) for ch in (op.a, op.b) if hasattr(ch, "kind"))


def pipeline_rewrite(d: Design, stages: int):
    """Insert registers on paths OUTSIDE every feedback loop: each
    feed-forward multiply (no register anywhere under it) becomes its
    own register, and every other feed-forward stream read gains one
    tick of delay, so the whole feed-forward contribution arrives
    exactly one clock later and the loop arithmetic is untouched. A
    rewrite of the recurrence, not of the Verilog: the retimed graph
    is ordinary state, so the reference run, the emitted RTL, the
    yosys/z3 proof and SEL's own float answer (over the rendered
    retimed program) all apply unchanged. Returns (new Design,
    latency dict: register -> stream -> clocks)."""
    if stages != 2:
        raise Refuse(f"pipeline stages: {stages} is not supported -- the "
                     "one supported cut is stages: 2, a register at every "
                     "feed-forward multiply; a deeper feedback loop wants "
                     "the recurrence retimed instead (one multiply per "
                     "register) or streams interleaved")
    memo = {}
    new_regs: list = []
    counter = [0]

    def ff(op):
        # op is pure feed-forward (no reg beneath): delay it one tick
        if op.kind == "const":
            return op
        if op.kind == "in":
            return Op("in", op.a, (op.b or 0) + 1)
        if op.kind == "mul":
            for ch in (op.a, op.b):
                if hasattr(ch, "kind") and _has_mul(ch):
                    raise Refuse(
                        "a feed-forward multiply sits under another "
                        "multiply: the stages: 2 cut registers each "
                        "multiply once and cannot balance a deeper "
                        "chain -- retime the recurrence instead")
            if id(op) in memo:
                return memo[id(op)]
            counter[0] += 1
            rname = f"ff_{counter[0]}"
            new_regs.append((rname, op, 0.0))
            out = Op("reg", rname, 0)
            memo[id(op)] = out
            return out
        return Op(op.kind,
                  ff(op.a) if hasattr(op.a, "kind") else op.a,
                  ff(op.b) if hasattr(op.b, "kind") else op.b)

    def spine(op):
        # the loop part: keep timing, treat reg-free children as FF
        if not _has_reg(op):
            return ff(op)
        if op.kind == "reg":
            return op
        return Op(op.kind,
                  spine(op.a) if hasattr(op.a, "kind") else op.a,
                  spine(op.b) if hasattr(op.b, "kind") else op.b)

    regs = [(n, spine(op) if _has_reg(op) else ff(op), b)
            for n, op, b in d.regs]
    if not new_regs:
        closer = d.regs[0][0] if d.regs else "?"
        raise Refuse(
            f"the requested pipeline cut falls inside the feedback loop "
            f"closed by '{closer}': every multiply sits on a path through "
            f"a register, so there is no feed-forward logic to cut -- "
            f"retime the recurrence itself (one multiply per register, "
            f"see examples/slice/bhedge_p.sel) or interleave streams")
    regs += new_regs
    sdelay, rdelay = _rescan_delays(regs)
    nd = Design(name=d.name, width=d.width, frac=d.frac,
                streams=d.streams, consts=d.consts, regs=regs,
                sdelay=sdelay, rdelay=rdelay, src=d.src)

    # The promise is every register's own sequence, one clock late. The
    # first tick reads only the silent pre-history, so it is the same for
    # all data; if it leaves every register on its base case, each later
    # tick repeats the original's previous one, by induction. A constant
    # or an input-free register arrives a tick early and breaks it (F134).
    first = reference_run(nd, {s: [0.0] for s in nd.streams})
    for n, _, b in d.regs:
        if first[n][0] != _mask(_q(b, d.frac), d.width):
            raise Refuse(
                f"the pipelined '{n}' would not be the original one clock "
                f"later: it leaves its base case {b} on the first clock, "
                "before any input arrives, because its update holds a "
                "constant or a register that no input delays -- retime "
                "the recurrence itself")
    latency = _latency(nd)
    return nd, {n: latency[n] for n, _, _ in d.regs}


def _latency(d: Design) -> dict:
    """register -> {stream: clocks}: the shortest path from a sample on
    the input pins to the register, through whatever registers lie
    between. A stream that never reaches a register is not listed."""
    reads = {}
    for n, op, _ in d.regs:
        found: dict = {}
        seen: set = set()
        todo = [op]
        while todo:
            o = todo.pop()
            if not isinstance(o, Op) or id(o) in seen:
                continue
            seen.add(id(o))
            if o.kind in ("in", "reg"):
                key = (o.kind, o.a)
                found[key] = min(found.get(key, o.b or 0), o.b or 0)
            else:
                todo += [o.a, o.b]
        reads[n] = found
    out: dict = {n: {} for n in reads}
    changed = True
    while changed:
        changed = False
        for n, found in reads.items():
            for (kind, a), back in found.items():
                src = {a.split("__")[0]: 0} if kind == "in" else out[a]
                for s_, c in list(src.items()):
                    if c + back + 1 < out[n].get(s_, math.inf):
                        out[n][s_] = c + back + 1
                        changed = True
    return out


def interleave_rewrite(d: Design, C: int):
    """C-slow the design: every register-to-register path gains C-1
    registers, placed at the multiply boundaries from the innermost
    out, so the feedback distance becomes C clocks and the datapath
    carries C INDEPENDENT streams round-robin. This is exact, not an
    algorithm change: de-interleaved, each phase is bit-for-bit the
    original recurrence on its own stream (the driver asserts it).
    Stream j's samples ride clocks t = j mod C; its outputs land on
    t = j-1 mod C (every stream but the one on phase C-1 sees one
    silent logical tick first, from the zero pre-history). A multiply
    chain deeper than C-1 keeps its excess multiplies combinational:
    allowed, but reported with the closing register named. Cut
    registers reset to the value their expression holds through the
    zero pre-history, so startup composes exactly."""
    if not isinstance(C, int) or isinstance(C, bool) or C < 2:
        raise Refuse(f"interleave: {C!r} is not an integer >= 2")
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    K = _q(SINN / (2 * math.pi), f)
    base_int = {n: _mask(_q(b, f), w) for n, _, b in d.regs}

    def pre(op):
        # the value an op holds through the zero pre-history: streams
        # at 0, every register at its base -- constant in virtual time,
        # so it IS a fixed point of the delayed reads
        if op.kind == "const":
            return _mask(_q(op.a, f), w)
        if op.kind == "in":
            return 0
        if op.kind == "reg":
            return base_int[op.a]
        if op.kind == "add":
            return _mask(pre(op.a) + pre(op.b), w)
        if op.kind == "sub":
            return _mask(pre(op.a) - pre(op.b), w)
        if op.kind == "mul":
            return _mask((pre(op.a) * pre(op.b)
                          + (1 << (f - 1))) >> f, w)
        if op.kind == "neg":
            return _mask(-pre(op.a), w)
        if op.kind == "relu":
            v = pre(op.a)
            return v if v > 0 else 0
        if op.kind == "step":
            return (1 << f) if pre(op.a) > 0 else 0
        if op.kind == "sin":
            x = pre(op.a)
            return lut[((x * K) >> (2 * f)) & (SINN - 1)]
        if op.kind == "exp":
            t_ = pre(op.a) - _q(EXPLO, f)
            return _exp_lut(f)[0 if t_ < 0 else _exp_idx(t_, f)]
        if op.kind == "div":
            av, bv = pre(op.a), pre(op.b)
            if bv == 0:
                return 0
            num = av << f
            q = abs(num) // abs(bv)
            return _mask(q if (num >= 0) == (bv >= 0) else -q, w)
        if op.kind == "sqrt":
            return _mask(_sqrt_q(pre(op.a), f), w)
        raise AssertionError(op.kind)

    def lift(op, k):
        # one tick of delay distributes over pure ops: delaying reads
        # is the delay-line registers the emitter already builds
        if k == 0 or op.kind == "const":
            return op
        if op.kind in ("in", "reg"):
            return Op(op.kind, op.a, (op.b or 0) + k)
        return Op(op.kind,
                  lift(op.a, k) if hasattr(op.a, "kind") else op.a,
                  lift(op.b, k) if hasattr(op.b, "kind") else op.b)

    new_regs: list = []
    counter = [0]
    memo: dict = {}
    leftover = [0]

    def walk(op):
        # returns (new op, level): level = registers added on every
        # path beneath, kept equal across children by lifting
        if op.kind in ("in", "reg") and op.b:
            # b steps further back in one stream's own time is b*C
            # clocks back in the interleaved machine (F135)
            return Op(op.kind, op.a, op.b * C), 0
        if op.kind in ("const", "in", "reg"):
            return op, 0
        if id(op) in memo:
            return memo[id(op)]
        na, la = walk(op.a) if hasattr(op.a, "kind") else (op.a, 0)
        nb, lb = walk(op.b) if hasattr(op.b, "kind") else (op.b, 0)
        L = max(la, lb)
        if hasattr(na, "kind"):
            na = lift(na, L - la)
        if hasattr(nb, "kind"):
            nb = lift(nb, L - lb)
        node = Op(op.kind, na, nb)
        if op.kind == "mul":
            if L < C - 1:
                counter[0] += 1
                rname = f"il_{counter[0]}"
                b = pre(op)
                base_int[rname] = b
                new_regs.append((rname, node, b / (1 << f)))
                out = (Op("reg", rname, 0), L + 1)
            else:
                leftover[0] += 1
                out = (node, L)
        else:
            out = (node, L)
        memo[id(op)] = out
        return out

    regs = []
    deep = {}
    for n, op, b in d.regs:
        before = leftover[0]
        nop, L = walk(op)
        nop = lift(nop, (C - 1) - L)
        regs.append((n, nop, b))
        if leftover[0] > before:
            deep[n] = leftover[0] - before
    regs += new_regs
    sdelay, rdelay = _rescan_delays(regs)
    nd = Design(name=d.name, width=d.width, frac=d.frac,
                streams=d.streams, consts=d.consts, regs=regs,
                sdelay=sdelay, rdelay=rdelay, src=d.src)
    info = {"C": C,
            "cut_registers": len(new_regs),
            "phase": "stream j rides clocks t = j mod C; its outputs "
                     "land on t = j-1 mod C"}
    if deep:
        info["multiplies_left_in_series"] = deep
        info["note"] = ("a loop named here holds more multiplies in "
                        "series than C-1: the excess stays on the "
                        "critical path -- a larger C cuts deeper")
    return nd, info


def render_retimed_sel(d: Design, fn_name: str, params: list,
                       steps: int, out_reg: str) -> str:
    """The retimed recurrence as SEL source, so SEL itself referees the
    pipelined build: the float check runs THIS program, not the
    original, and the stated latency is in the program's own text."""
    def r(op):
        if op.kind == "const":
            return repr(float(op.a))
        if op.kind == "in":
            return f"{op.a.split('__')[0]}"                    f"{'[' + _ix(op.a) + ']' if '__' in op.a else ''}"                    f"[t-{1 + (op.b or 0)}]" if False else                    _stream_ref(op)
        if op.kind == "reg":
            return f"{_nm(op.a)}[t-{1 + (op.b or 0)}]"
        if op.kind == "add":
            return f"({r(op.a)} + {r(op.b)})"
        if op.kind == "sub":
            return f"({r(op.a)} - {r(op.b)})"
        if op.kind == "mul":
            return f"({r(op.a)} * {r(op.b)})"
        if op.kind == "neg":
            return f"(0.0 - {r(op.a)})"
        if op.kind == "relu":
            return f"relu({r(op.a)})"
        if op.kind == "step":
            return f"(({r(op.a)}) > 0)"
        if op.kind == "sin":
            return f"sin({r(op.a)})"
        if op.kind == "exp":
            return f"exp({r(op.a)})"
        if op.kind == "div":
            return f"({r(op.a)} / {r(op.b)})"
        if op.kind == "sqrt":
            return f"sqrt({r(op.a)})"
        raise Refuse(f"cannot render '{op.kind}' back to SEL")

    def _stream_ref(op):
        if "__" in op.a:
            raise Refuse("a vector stream read cannot yet be rendered "
                         "back to SEL; pipelining covers scalar-stream "
                         "builds today")
        return f"{op.a}[t-{1 + (op.b or 0)}]"

    def _nm(n):
        return n.replace("__", "_")

    lines = [f"-- retimed by slice (pipeline stages: 2): the feed-forward",
             f"-- multiplies are registers, so their contribution arrives",
             f"-- one clock later; SEL runs THIS program as the referee.",
             f"N = {steps - 1}", "",
             f"{fn_name}({', '.join(params)}) = {_nm(out_reg)}"]
    def _reads_self(op, n):
        if op.kind == "reg" and op.a == n:
            return True
        return any(_reads_self(ch, n) for ch in (op.a, op.b)
                   if hasattr(ch, "kind"))

    kw = "where"
    for n, op, _ in d.regs:
        # SEL's price of admission: a definition that reads none of its
        # own past is a map, not a recurrence (see fir.sel) -- the new
        # feed-forward registers pay it with an explicit 0.0 * self
        body = r(op)
        if not _reads_self(op, n):
            body = f"0.0 * {_nm(n)}[t-1] + {body}"
        lines.append(f"  {kw} {_nm(n)}[t: 0..N] = {body}")
        kw = "     "
    for n, _, b in d.regs:
        lines.append(f"        {_nm(n)}[0] = {repr(float(b))}")
    return "\n".join(lines) + "\n"


def _map_read(name: str, pos: tuple, ctx, modc):
    """Inline a positional definition at folded positions, memoized so
    a value shared across positions is one subgraph, and cycles at one
    position refuse by name (reads across positions are a DAG and
    unroll -- a positional recurrence y[i] = f(y[i-1]) compiles as a
    combinational chain)."""
    memo = ctx[name][3]["__memo__"]
    key = (name,) + pos
    if key in memo:
        if memo[key] is None:
            raise Refuse(f"'{name}{list(pos)}' depends on itself at the "
                         "same position")
        return memo[key]
    memo[key] = None
    _, d, idxnames, scope = ctx[name]
    memo[key] = lower(d.body, scope, name,
                      dict(zip(idxnames, pos)), modc)
    return memo[key]


def _literal(v):
    if isinstance(v, (list, tuple)):
        return N.Vec(tuple(_literal(x) for x in v))
    v = float(v)
    return N.Num(repr(v)) if v >= 0 else N.Neg(N.Num(repr(-v)))


def _weighted(src: str, fn_name: str, consts: dict) -> str:
    """The program with the module `fn_name` as a plain function, its
    sizes and learned matrices bound where the module declares them to
    the values the hardware gets. SEL would draw its own otherwise, and
    the two answers would be about different networks (F144)."""
    mod = parse(src)
    out = []
    for d in mod:
        if (isinstance(d, N.Def) and d.params is None and d.index is None
                and d.name in consts
                and not isinstance(consts[d.name], (list, tuple))):
            d = N.Def(d.name, None, None, _literal(consts[d.name]), d.where)
        elif isinstance(d, N.Module) and d.name == fn_name \
                and isinstance(d.body, N.Lambda):
            bound = tuple(
                N.Def(nm, None, None, _literal(consts[nm]))
                for nm in (*d.params, *(t.name for t in d.decls)))
            d = N.Def(d.name, d.body.params, None, d.body.body,
                      d.where + bound)
        out.append(d)
    return to_ascii(out)


def read_map_function(src: str, fn_name: str, seq: dict, consts: dict,
                      width: int, frac: int, name: str) -> Design:
    """A pure map over positions (THESIS.md T1): the function takes a
    sequence (a lambda parameter, or a plain parameter named by the
    sidecar), its where-block holds positional definitions y[i] = ...,
    and nothing carries state across sequences. Positions unroll at
    compile time: the whole sequence arrives each clock as L*dim
    parallel input words (position-major), and the outputs land in
    registers one clock later. seq = {"input": name, "length": L,
    "dim": d}; a module's size parameters and learned '?' matrices
    must come from the sidecar's constants."""
    mod = parse(src)
    modc = _module_consts(mod, consts)
    cands = [d for d in mod if getattr(d, "name", None) == fn_name]
    if not cands:
        raise Refuse(f"no function named '{fn_name}' in the program")
    fn = cands[0]
    L = int(seq["length"])
    dm = seq.get("dim")
    dm = int(dm) if dm is not None else None
    if L < 1 or (dm is not None and dm < 1):
        raise Refuse("a map needs a sequence length (and dim) of at "
                     "least 1")

    if isinstance(fn, N.Module):
        if not isinstance(fn.body, N.Lambda) or len(fn.body.params) != 1:
            raise Refuse(f"'{fn_name}' is a module but not a map: a map "
                         "is \\xs. y over one sequence")
        seq_name = fn.body.params[0]
        out = fn.body.body
        wdefs = fn.where
        sizes = list(fn.params)
        learned = [getattr(t, "name", None) for t in fn.decls]
    else:
        if fn.params is None or len(fn.params) != 1:
            raise Refuse(f"'{fn_name}' must take the sequence as its one "
                         "parameter")
        seq_name = fn.params[0]
        out = fn.body
        wdefs = fn.where
        sizes, learned = [], []
    want = seq.get("input", seq_name)
    if want != seq_name:
        raise Refuse(f"the sidecar maps '{want}' but '{fn_name}' takes "
                     f"'{seq_name}'")

    # two scopes: the program's, for masks and helpers defined beside
    # the function, and the function's own, which extends it
    outer = {"__t__": ("map", None), "__L__": L, "__memo__": {},
             "__folds__": {}, "__lim__": float(1 << (width - frac - 1)),
             "__own__": _own_names(mod)}
    ctx = {}
    for c, v in consts.items():
        if (isinstance(v, (list, tuple)) and v
                and isinstance(v[0], (list, tuple)) and v[0]
                and isinstance(v[0][0], (list, tuple))):
            ctx[c] = ("const3", [[[float(x) for x in row] for row in mat]
                                 for mat in v])
        elif isinstance(v, (list, tuple)) and v \
                and isinstance(v[0], (list, tuple)):
            ctx[c] = ("constm", [[float(x) for x in row] for row in v])
        elif isinstance(v, (list, tuple)):
            ctx[c] = ("constv", [float(x) for x in v])
        else:
            ctx[c] = ("const", float(v))
    own = set(sizes) | set(learned)
    outer.update({c: k for c, k in ctx.items() if c not in own})

    # program-level positional definitions (a causal mask M[i, j] and
    # the like) and one-expression helpers are readable from inside the
    # map; a mask's body folds, or refuses by name
    for d in mod:
        nm = getattr(d, "name", None)
        if nm is None or nm in outer or isinstance(d, N.Module) or d is fn:
            continue
        index, params = getattr(d, "index", None), getattr(d, "params", None)
        if (params is None and index is not None and 1 <= len(index) <= 2
                and all(isinstance(ix, N.Name) for ix in index)):
            outer[nm] = ("mapdef", d, tuple(ix.id for ix in index), outer)
        elif params and index is None and all(
                isinstance(p, str) for p in params):
            outer[nm] = ("helper", d, outer)
    ctx = {**outer, **ctx, "__memo__": {}, "__folds__": {},
           "__own__": _own_names(mod, fn)}

    for nm in sizes:
        if _fold(N.Name(nm), ctx, {}, modc) is None:
            raise Refuse(f"the size parameter '{nm}' of '{fn_name}' "
                         "must be a sidecar constant")
    for nm in learned:
        if nm and ctx.get(nm, ("",))[0] not in ("const3", "constm", "constv"):
            raise Refuse(f"the learned parameter '{nm}' of '{fn_name}' "
                         "must be a constant tensor, matrix or vector in the "
                         "sidecar (trained weights are data here)")
    ctx[seq_name] = ("seq", L, dm, seq_name)

    for d in wdefs:
        if d.params is not None:
            ctx[d.name] = ("helper", d, ctx)
        elif d.index is None:
            v = _fold(d.body, ctx, {}, modc)
            if v is None:
                raise Refuse(f"'{d.name}' (in '{fn_name}') has no index "
                             "and does not fold to a constant")
            ctx[d.name] = ("const", v)
        elif 1 <= len(d.index) <= 3 and all(isinstance(ix, N.Name) for ix in d.index):
            ctx[d.name] = ("mapdef", d, tuple(ix.id for ix in d.index), ctx)
        else:
            raise Refuse(f"'{d.name}' (in '{fn_name}') must be indexed "
                         "by one to three positions")

    if not (isinstance(out, N.Name)
            and ctx.get(out.id, ("",))[0] == "mapdef"
            and len(ctx[out.id][2]) == 1):
        raise Refuse(f"the answer of '{fn_name}' must be one of its "
                     "single-position definitions")

    reg_ops, odim = [], None
    _, od, (oi,), _ = ctx[out.id]
    for i in range(_extent(oi, od.body, ctx, modc, out.id)):
        v = _map_read(out.id, (i,), ctx, modc)
        sh = _shape(v)
        if odim is None:
            odim = sh
        elif sh != odim:
            raise Refuse(f"'{out.id}' must keep one shape across "
                         "positions")
        if sh is None:
            reg_ops.append((_elem(out.id, i), v, 0.0))
        else:
            for e in range(sh):
                reg_ops.append((_elem(out.id, i * sh + e), v[e], 0.0))

    if dm is None:
        ports = [_elem(seq_name, i) for i in range(L)]
    else:
        ports = [_elem(seq_name, k) for k in range(L * dm)]
    return _holds_one(Design(
        name=name, width=width, frac=frac, streams=ports,
        consts=dict(consts), regs=reg_ops, sdelay={}, rdelay={}, src=src))


def read_function(src: str, fn_name: str, streams: list, consts: dict,
                  width: int, frac: int, name: str) -> Design:
    mod = parse(src)
    modc = _module_consts(mod)
    fns = [d for d in mod if getattr(d, "name", None) == fn_name
           and getattr(d, "params", None) is not None]
    if not fns:
        raise Refuse(f"no function named '{fn_name}' in the program")
    fn = fns[0]
    # SEL resolves a function's own parameters and where-names before
    # the module's constants; a module constant of the same name must
    # not shadow them here either (F108)
    for p in fn.params:
        modc.pop(p, None)
    for d in fn.where:
        modc.pop(d.name, None)
    snames = [_stream_decl(s)[0] for s in streams]
    for p in fn.params:
        if p not in snames and p not in consts:
            raise Refuse(f"parameter '{p}' of '{fn_name}' is neither a stream "
                         "nor a constant in the sidecar")

    # classify the where-block: one time index per recurrence. A vector
    # is carried WHOLE (w[t-1] is a [4]) -- that is SEL's own idiom;
    # SEL refuses the indexed-family spelling w[i: .., t: ..] too.
    bodies, bases, order = {}, {}, []
    tname = None
    for d in fn.where:
        if d.params is not None or d.index is None:
            raise Refuse(f"only indexed definitions compile; '{d.name}' "
                         f"(in '{fn_name}') is not one")
        idx = list(d.index)
        if len(idx) != 1:
            raise Refuse(f"'{d.name}' (in '{fn_name}') has {len(idx)} "
                         "indexes; a recurrence carries one time index -- "
                         "for vector state carry the vector whole: "
                         f"{d.name}[t] = ... with {d.name}[0] = [...], as "
                         "SEL itself requires")
        # the time index may carry a domain (x[t: 0..T]) or not (x[t]
        # with the range inferred): the hardware runs as long as the
        # stream does either way
        tn = (idx[0].name if isinstance(idx[0], N.BindIn)
              else idx[0].id if isinstance(idx[0], N.Name) else None)
        if tn is not None:
            if tname is None:
                tname = tn
            elif tn != tname:
                raise Refuse(f"all recurrences must share one time index; "
                             f"'{d.name}' uses '{tn}', others use '{tname}'")
            bodies[d.name] = d.body
            order.append(d.name)
        elif isinstance(idx[0], N.Num) and idx[0].text.isdigit():
            # a register read k steps back needs base cases [0]..[k],
            # exactly as SEL requires (F107)
            bases.setdefault(d.name, {})[int(idx[0].text)] = d.body
        else:
            raise Refuse(f"the base case of '{d.name}' must be "
                         "[k] = value for a whole number k")
    if tname is None:
        raise Refuse(f"'{fn_name}' has no recurrence to compile")

    # every recurrence is a register (a same-step helper is refused
    # because SEL itself refuses to evaluate it -- and a build SEL
    # cannot evaluate cannot be checked against SEL's own answer)
    for n in order:
        if n not in bases:
            raise Refuse(f"'{n}' (in '{fn_name}') has no base case: same-step "
                         "helpers cannot be checked against SEL's own answer "
                         "(SEL refuses them too) -- inline the expression")

    ctx = {"__t__": ("t", tname), "__own__": _own_names(mod, fn)}
    for mc_name, mc_val in modc.items():
        if isinstance(mc_val, list) and mc_val and isinstance(mc_val[0], list):
            ctx[mc_name] = ("constm", mc_val)
        elif isinstance(mc_val, list):
            ctx[mc_name] = ("constv", mc_val)
        else:
            ctx[mc_name] = ("const", float(mc_val))
    for s in streams:
        nm, size = _stream_decl(s)
        ctx[nm] = ("stream", size)
    for c, v in consts.items():
        if (isinstance(v, (list, tuple)) and v
                and isinstance(v[0], (list, tuple)) and v[0]
                and isinstance(v[0][0], (list, tuple))):
            ctx[c] = ("const3", [[[float(x) for x in row] for row in mat]
                                 for mat in v])
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
            ctx[c] = ("constm", [[float(x) for x in row] for row in v])
        elif isinstance(v, (list, tuple)):
            ctx[c] = ("constv", [float(x) for x in v])
        else:
            ctx[c] = ("const", float(v))

    # a register's shape comes from its base case: a number is a
    # scalar, a [..] literal a vector of that length. Several base
    # cases ([0], [1], ...) must share one shape (F107).
    base_vals = {}
    for n in order:
        if 0 not in bases[n]:
            raise Refuse(f"'{n}' (in '{fn_name}') has no base case "
                         f"{n}[0]")
        folded, vec_len = {}, None
        for k in sorted(bases[n]):
            b = bases[n][k]
            if isinstance(b, N.Vec) and b.items \
                    and isinstance(b.items[0], N.Vec):
                rows = []
                for rv in b.items:
                    if not isinstance(rv, N.Vec):
                        raise Refuse(f"the base case of '{n}' mixes rows "
                                     "and scalars")
                    row = [_fold(it, ctx, {}, modc) for it in rv.items]
                    if any(v is None for v in row):
                        raise Refuse(f"the base case of '{n}' must fold "
                                     "to constants")
                    rows.append(row)
                shape = (len(rows), len(rows[0]))
                if any(len(r) != shape[1] for r in rows):
                    raise Refuse(f"the base case of '{n}' is ragged")
                if k == 0:
                    vec_len = shape
                if vec_len != shape:
                    raise Refuse(f"the base cases of '{n}' must share "
                                 "one shape")
                folded[k] = rows
            elif isinstance(b, N.Vec):
                vals = []
                for it in b.items:
                    v = _fold(it, ctx, {}, modc)
                    if v is None:
                        raise Refuse(f"the base case of '{n}' must fold "
                                     "to constants")
                    vals.append(v)
                if k == 0:
                    vec_len = len(vals)
                if vec_len is None or len(vals) != vec_len:
                    raise Refuse(f"the base cases of '{n}' must share "
                                 "one shape")
                folded[k] = vals
            else:
                v = _fold(b, ctx, {}, modc)
                if v is None:
                    raise Refuse(f"the base case of '{n}' must be a "
                                 "constant")
                if vec_len is not None:
                    raise Refuse(f"the base cases of '{n}' must share "
                                 "one shape")
                folded[k] = v
        base_vals[n] = folded
        ctx[n] = ("reg", vec_len)

    # lower each body; a vector register becomes one register per element
    reg_items = []       # (original name, flat name, Op, {k: base})
    for n in order:
        op = lower(bodies[n], ctx, n, {}, modc)
        size = ctx[n][1]
        if size is None:
            if _shape(op) is not None:
                raise Refuse(f"'{n}' (in '{fn_name}') has a scalar base case "
                             f"but its step is a [{_shape(op)}] vector")
            reg_items.append((n, n, op, base_vals[n]))
        elif isinstance(size, tuple):
            if _vshape(op) != size:
                raise Refuse(f"'{n}' (in '{fn_name}') has a "
                             f"{size[0]}x{size[1]} base case but its step "
                             f"is {_vshape(op) or 'a scalar'}")
            n_, m_ = size
            for i in range(n_):
                for j in range(m_):
                    reg_items.append((n, _elem(n, i * m_ + j), op[i][j],
                                      {k: base_vals[n][k][i][j]
                                       for k in base_vals[n]}))
        else:
            if _shape(op) != size:
                got = _shape(op) if _shape(op) is not None else "a scalar"
                raise Refuse(f"'{n}' (in '{fn_name}') has a [{size}] base "
                             f"case but its step is {got}")
            for e in range(size):
                reg_items.append((n, _elem(n, e), op[e],
                                  {k: base_vals[n][k][e]
                                   for k in base_vals[n]}))

    # flatten stream ports in declaration order
    ports = []
    for s in streams:
        nm, size = _stream_decl(s)
        if size is None:
            ports.append(nm)
        else:
            ports += [_elem(nm, e) for e in range(size)]

    # how much history each port and register must keep
    sdelay, rdelay = {}, {}
    seen: set = set()

    def walk(op):
        if not isinstance(op, Op) or id(op) in seen:
            return
        seen.add(id(op))
        if op.kind == "in" and op.b:
            sdelay[op.a] = max(sdelay.get(op.a, 0), op.b)
        if op.kind == "reg" and op.b:
            rdelay[op.a] = max(rdelay.get(op.a, 0), op.b)
        walk(op.a)
        walk(op.b)

    for _, _, op, _ in reg_items:
        walk(op)

    # SEL requires one base case per step of lookback (F107): a
    # register read k steps back needs [0]..[k], no more, no fewer.
    # The newest ([k]) loads the register; the older ones load the
    # delay line, oldest last.
    need = {}
    for orig, flat, _, _ in reg_items:
        need[orig] = max(need.get(orig, 1), 1 + rdelay.get(flat, 0))
    reg_ops = []
    for orig, flat, op, bd in reg_items:
        lk = need[orig]
        if lk > 1:
            # SEL gives orig[1]..orig[lk-1] as base cases, but a base
            # case is GIVEN, not generated by the recurrence -- an RTL
            # that computes every step from the recurrence can never
            # reproduce it, so no build can agree with SEL on every
            # step (F107). The hardware form of a deep lag is explicit:
            raise Refuse(
                f"'{orig}' (in '{fn_name}') is read {lk} step(s) "
                f"back; SEL's base cases {orig}[1] .. {orig}[{lk - 1}] "
                "are given, not generated by the recurrence, so no RTL "
                "that steps the recurrence can agree with SEL on every "
                "step -- carry the older value in its own register "
                f"instead: p[t] = {orig}[t-1] with base p[0]")
        if set(bd) != {0}:
            extra = ", ".join(f"{orig}[{k}]" for k in sorted(bd) if k)
            raise Refuse(f"'{orig}' (in '{fn_name}') has base cases "
                         f"({extra}) that nothing reads {len(bd) - 1} "
                         "step(s) back -- SEL refuses them too")
        reg_ops.append((flat, op, bd[0]))

    cse_table: dict = {}

    def _cse(op):
        if not isinstance(op, Op):
            return op
        ca = _cse(op.a)
        cb = _cse(op.b)
        key = (op.kind,
               ("op", id(ca)) if isinstance(ca, Op) else (type(ca), ca),
               ("op", id(cb)) if isinstance(cb, Op) else (type(cb), cb))
        hit = cse_table.get(key)
        if hit is not None:
            return hit
        node = Op(op.kind, ca, cb) if (ca is not op.a or cb is not op.b) else op
        cse_table[key] = node
        return node

    reg_ops = [(flat, _cse(op), b0) for flat, op, b0 in reg_ops]

    return _holds_one(Design(
        name=name, width=width, frac=frac, streams=ports,
        consts=dict(consts), regs=reg_ops, sdelay=sdelay, rdelay=rdelay,
        src=src))


# -------------------------------------------------------- integer reference
def _mask(v, w):
    m = (1 << w) - 1
    v &= m
    return v - (1 << w) if v >> (w - 1) else v


def _q(x, f):
    return int(round(x * (1 << f)))


def _sin_lut(f):
    return [_q(math.sin(2 * math.pi * i / SINN), f) for i in range(SINN)]


def _sqrt_q(x, f):
    """sqrt of a fixed-point word, rounded to nearest (no ties exist:
    an integer is never (r + 1/2)^2). 0 for a negative word -- the
    hardware's total definition; a build whose data gets there refuses."""
    if x <= 0:
        return 0
    n = x << f
    r = math.isqrt(n)
    return r + (n - r * r > r)


def _exp_lut(f):
    # EXPN+1 entries so x = 0 lands exactly on exp(0) = 1.0; the index
    # rounds to nearest, so the step error is at most exp'(0)/(2*256)
    return [_q(math.exp(EXPLO + (-EXPLO) * i / EXPN), f)
            for i in range(EXPN + 1)]


def _exp_idx(t, f):
    # t = x - EXPLO in fixed point, already >= 0 after the clamp;
    # nearest entry of a table with EXPN/(-EXPLO) entries per unit
    ke = _q(EXPN / -EXPLO, f)
    i = (t * ke + (1 << (2 * f - 1))) >> (2 * f)
    return EXPN if i > EXPN else int(i)


class _NegativeSqrt(Exception):
    pass


class _ZeroDivisor(Exception):
    pass


def _named(reg, t, thunk):
    try:
        return thunk()
    except _ZeroDivisor:
        raise Refuse(f"'/' in the definition of '{reg}' divides by zero at "
                     f"step {t} of this data, where SEL has no finite "
                     "answer; refusing the build") from None
    except _NegativeSqrt as e:
        raise Refuse(f"sqrt in the definition of '{reg}' takes a negative "
                     f"argument, {e.args[0]:.6g}, at step {t} of this "
                     "data; refusing the build") from None


def reference_run(d: Design, stream_vals: dict) -> dict:
    """Run the lowered graph in exact integers, masked to the hardware
    width after every op -- the program the RTL must match bit for bit."""
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    elut = _exp_lut(f)
    xlo = _q(EXPLO, f)
    K = _q(SINN / (2 * math.pi), f)
    steps = len(next(iter(stream_vals.values())))
    state = {n: _mask(_q(b, f), w) for n, _, b in d.regs}
    shist = {s: [0] * dd for s, dd in d.sdelay.items()}  # most recent first
    rhist = {n: [state[n]] * dd for n, dd in d.rdelay.items()}
    trace = {n: [] for n, _, _ in d.regs}

    def ev(op, ins, memo):
        key = id(op)
        if key in memo:
            return memo[key]
        memo[key] = v = _ev(op, ins, memo)
        return v

    def _ev(op, ins, memo):
        def ev(o, i=ins, m=memo):
            k2 = id(o)
            if k2 in m:
                return m[k2]
            m[k2] = v2 = _ev(o, i, m)
            return v2
        if op.kind == "const":
            return _mask(_q(op.a, f), w)
        if op.kind == "in":
            return ins[op.a] if not op.b else shist[op.a][op.b - 1]
        if op.kind == "reg":
            return state[op.a] if not op.b else rhist[op.a][op.b - 1]
        if op.kind == "add":
            return _mask(ev(op.a, ins) + ev(op.b, ins), w)
        if op.kind == "sub":
            return _mask(ev(op.a, ins) - ev(op.b, ins), w)
        if op.kind == "mul":
            # round to nearest (half toward +inf): flooring alone biases
            # every product -half an LSB, which accumulates in learners
            return _mask((ev(op.a, ins) * ev(op.b, ins)
                          + (1 << (f - 1))) >> f, w)
        if op.kind == "neg":
            return _mask(-ev(op.a, ins), w)
        if op.kind == "relu":
            v = ev(op.a, ins)
            return v if v > 0 else 0
        if op.kind == "step":              # relu's gate: (u > 0) as 0/1
            return (1 << f) if ev(op.a, ins) > 0 else 0
        if op.kind == "sin":
            x = ev(op.a, ins)
            return lut[((x * K) >> (2 * f)) & (SINN - 1)]
        if op.kind == "exp":
            x = ev(op.a, ins)
            t_ = x - xlo
            return elut[0 if t_ < 0 else _exp_idx(t_, f)]
        if op.kind == "div":
            av, bv = ev(op.a, ins), ev(op.b, ins)
            if bv == 0:
                return 0
            num = av << f
            q = abs(num) // abs(bv)        # Verilog '/' truncates to zero
            return _mask(q if (num >= 0) == (bv >= 0) else -q, w)
        if op.kind == "sqrt":
            v = ev(op.a, ins)
            if v < 0:
                raise _NegativeSqrt(v / (1 << f))
            return _mask(_sqrt_q(v, f), w)
        raise AssertionError(op.kind)

    for t in range(steps):
        ins = {s: _mask(_q(stream_vals[s][t], f), w) for s in d.streams}
        memo: dict = {}                 # one memo per step: a value
        nxt = {}                        # shared across positions is
        for n, op, _ in d.regs:         # computed once, as in hardware
            nxt[n] = _named(n, t, lambda: ev(op, ins, memo))
        for s in shist:
            shist[s] = [ins[s]] + shist[s][:-1]
        for n in rhist:
            rhist[n] = [state[n]] + rhist[n][:-1]
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


def float_run(d: Design, stream_vals: dict) -> dict:
    """The same lowered graph in float64, nothing masked: what the fixed
    datapath approximates. Comparing EVERY register's fixed trace with
    this catches wrap or drift in registers that the sidecar's
    float_check never names (F60)."""
    steps = len(next(iter(stream_vals.values())))
    state = {n: float(b) for n, _, b in d.regs}
    shist = {s: [0.0] * dd for s, dd in d.sdelay.items()}
    rhist = {n: [state[n]] * dd for n, dd in d.rdelay.items()}
    trace = {n: [] for n, _, _ in d.regs}

    def ev(op, ins, memo):
        key = id(op)
        if key in memo:
            return memo[key]
        memo[key] = v = _ev(op, ins, memo)
        return v

    def _ev(op, ins, memo):
        def ev(o, i=ins, m=memo):
            k2 = id(o)
            if k2 in m:
                return m[k2]
            m[k2] = v2 = _ev(o, i, m)
            return v2
        if op.kind == "const":
            return float(op.a)
        if op.kind == "in":
            return ins[op.a] if not op.b else shist[op.a][op.b - 1]
        if op.kind == "reg":
            return state[op.a] if not op.b else rhist[op.a][op.b - 1]
        if op.kind == "add":
            return ev(op.a, ins) + ev(op.b, ins)
        if op.kind == "sub":
            return ev(op.a, ins) - ev(op.b, ins)
        if op.kind == "mul":
            return ev(op.a, ins) * ev(op.b, ins)
        if op.kind == "neg":
            return -ev(op.a, ins)
        if op.kind == "relu":
            v = ev(op.a, ins)
            return v if v > 0.0 else 0.0
        if op.kind == "step":
            return 1.0 if ev(op.a, ins) > 0.0 else 0.0
        if op.kind == "sin":
            return math.sin(ev(op.a, ins))
        if op.kind == "exp":
            return math.exp(ev(op.a, ins))
        if op.kind == "div":
            bv = ev(op.b, ins)
            if bv == 0.0:           # the RTL answers 0; SEL does not
                raise _ZeroDivisor
            return ev(op.a, ins) / bv
        if op.kind == "sqrt":
            v = ev(op.a, ins)
            if v < 0.0:
                raise _NegativeSqrt(v)
            return math.sqrt(v)
        raise AssertionError(op.kind)

    for ti in range(steps):
        ins = {s: float(stream_vals[s][ti]) for s in d.streams}
        memo: dict = {}
        nxt = {}
        for n, op, _ in d.regs:
            nxt[n] = _named(n, ti, lambda: ev(op, ins, memo))
        for s in shist:
            shist[s] = [ins[s]] + shist[s][:-1]
        for n in rhist:
            rhist[n] = [state[n]] + rhist[n][:-1]
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


# ------------------------------------------------------------------ verilog
def emit_verilog(d: Design, sqrt_wires: dict | None = None) -> str:
    """The design as Verilog. sqrt_wires, if given, is filled with
    id(op) -> wire name for every square root (the prover cuts there)."""
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    elut = _exp_lut(f)
    K = _q(SINN / (2 * math.pi), f)
    KE = _q(EXPN / -EXPLO, f)
    tmp, lines = [0], []
    ememo: dict = {}

    def lit(v):
        # parenthesized when negative: the neg op prefixes '-' to its
        # operand's text, and --16'sd128 is a Verilog syntax error (F77)
        return f"{w}'sd{v}" if v >= 0 else f"(-{w}'sd{-v})"

    def ev(op) -> str:
        # one wire per shared subgraph: a value several outputs read
        # (a map's attention weights, say) is computed once
        key = id(op)
        if key in ememo:
            return ememo[key]
        ememo[key] = v = _ev(op)
        return v

    def _ev(op) -> str:
        if op.kind == "const":
            return lit(_mask(_q(op.a, f), w))
        if op.kind == "in":
            return f"in_{op.a}" if not op.b else f"d_{op.a}_{op.b}"
        if op.kind == "reg":
            return f"r_{op.a}" if not op.b else f"dr_{op.a}_{op.b}"
        if op.kind in ("add", "sub"):
            # own wire of the word width: written inline inside a wider
            # product or the sine index, the carry survives in Verilog
            # where the reference has already masked it away (F61)
            sym = "+" if op.kind == "add" else "-"
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = {a} {sym} {b};")
            return n
        if op.kind == "neg":
            a = ev(op.a)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = -{a};")
            return n
        if op.kind == "relu":
            a = ev(op.a)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = "
                         f"({a} < {w}'sd0) ? {w}'sd0 : {a};")
            return n
        if op.kind == "step":
            # relu's gate: 1.0 when the signal is positive, else 0 --
            # a comparator and a mux, exactly the integer reference
            a = ev(op.a)
            tmp[0] += 1
            n = f"g_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = "
                         f"({a} > {w}'sd0) ? {lit(1 << f)} : {w}'sd0;")
            return n
        if op.kind == "mul":
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"p_{tmp[0]}"
            lines.append(f"  wire signed [{2 * w - 1}:0] {n} = {a} * {b};")
            lines.append(f"  wire signed [{2 * w - 1}:0] {n}r = {n} + {2 * w}'sd{1 << (f - 1)};")
            lines.append(f"  wire signed [{w - 1}:0] {n}s = {n}r >>> {f};")
            return f"{n}s"
        if op.kind == "sin":
            x = ev(op.a)
            tmp[0] += 1
            n = f"s_{tmp[0]}"
            # (x*K)>>2F mod 1024 is bits 2F+9..2F of the product, which
            # depend on nothing above them: keep no more
            lines.append(f"  wire [{2 * f + 9}:0] {n}a = {x} * "
                         f"{f + 9}'sd{K};")
            lines.append(f"  wire [9:0] {n}i = {n}a[{2 * f + 9}:{2 * f}];")
            lines.append(f"  wire signed [{w - 1}:0] {n} = slut[{n}i];")
            return n
        if op.kind == "exp":
            # nearest table entry over [EXPLO, 0], clamped at both ends:
            # below the table the output saturates at exp(EXPLO) (an
            # absolute deviation of at most that value, stated in the
            # header); above it at exp(0) -- SEL's float answer judges
            # the whole, so an argument that truly leaves the domain on
            # the test stream drifts past the sidecar bound and refuses
            x = ev(op.a)
            tmp[0] += 1
            n = f"e_{tmp[0]}"
            lines.append(f"  wire signed [{2 * w + 31}:0] {n}a = "
                         f"({x} - EXPXLO) * EXPK + EXPH;")
            lines.append(f"  wire signed [{2 * w + 31}:0] {n}s = "
                         f"{n}a >>> {2 * f};")
            lines.append(f"  wire [11:0] {n}i = ({n}s < 0) ? 12'd0 : "
                         f"(({n}s > {EXPN}) ? 12'd{EXPN} : {n}s[11:0]);")
            lines.append(f"  wire signed [{w - 1}:0] {n} = elut[{n}i];")
            return n
        if op.kind == "div":
            # (a << F) / b, Verilog's signed '/' truncating toward zero
            # exactly as the integer reference does; a zero divisor
            # gives 0 through the mux, so the divider's undefined case
            # never reaches the register
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"v_{tmp[0]}"
            lines.append(f"  wire signed [{w + f - 1}:0] {n}n = "
                         f"{a} <<< {f};")
            lines.append(f"  wire signed [{w + f - 1}:0] {n}q = "
                         f"({b} == {w}'sd0) ? {w + f}'sd0 : {n}n / {b};")
            lines.append(f"  wire signed [{w - 1}:0] {n} = {n}q[{w - 1}:0];")
            return n
        if op.kind == "sqrt":
            # restoring square root of (a << F), two radicand bits and
            # one result bit per stage, then round to nearest: the
            # remainder exceeds the root exactly when the fraction
            # exceeds one half. A negative word gives 0.
            a = ev(op.a)
            tmp[0] += 1
            n = f"t_{tmp[0]}"
            k = (w + f + 1) // 2            # result bits, one per stage
            lines.append(f"  wire [{2 * k - 1}:0] {n}x = "
                         f"({a} < {w}'sd0) ? {2 * k}'d0 : ({a} << {f});")
            for i in range(k - 1, -1, -1):
                # before stage i the remainder fits k bits and the root
                # k - 1, so both shifts are wiring
                top = i == k - 1
                rem = f"{k}'d0" if top else f"{n}r{i + 1}[{k - 1}:0]"
                root = f"{k}'d0" if top else f"{n}q{i + 1}"
                low = f"{k - 1}'d0" if top else f"{n}q{i + 1}[{k - 2}:0]"
                lines.append(f"  wire [{k + 1}:0] {n}m{i} = {{{rem}, "
                             f"{n}x[{2 * i + 1}:{2 * i}]}};")
                lines.append(f"  wire [{k + 1}:0] {n}d{i} = "
                             f"{{{root}, 2'd1}};")
                lines.append(f"  wire {n}b{i} = {n}m{i} >= {n}d{i};")
                lines.append(f"  wire [{k + 1}:0] {n}r{i} = {n}b{i} ? "
                             f"({n}m{i} - {n}d{i}) : {n}m{i};")
                lines.append(f"  wire [{k - 1}:0] {n}q{i} = "
                             f"{{{low}, {n}b{i}}};")
            rem, root = f"{n}r0", f"{n}q0"
            lines.append(f"  wire {n}u = {rem} > {root};")
            lines.append(f"  wire signed [{w - 1}:0] {n} = {root} + {n}u;")
            if sqrt_wires is not None:
                sqrt_wires[id(op)] = n
            return n
        raise AssertionError(op.kind)

    ports = ["  input clk", "  input rst"]
    ports += [f"  input signed [{w - 1}:0] in_{s}" for s in d.streams]
    ports += [f"  output reg signed [{w - 1}:0] r_{n}" for n, _, _ in d.regs]
    head = (f"// generated by sel2rtl slice from SEL source -- do not edit\n"
            f"// Q{w - f}.{f}; sin: {SINN}-entry table, index (x*K)>>2F mod {SINN};\n"
            f"// exp: {EXPN + 1}-entry table over [{EXPLO:g}, 0], nearest,\n"
            f"// clamped (below {EXPLO:g} the output saturates at "
            f"exp({EXPLO:g}) ~ {math.exp(EXPLO):.1e});\n"
            f"// '/' is (a<<F)/b truncated toward zero, 0 when b = 0;\n"
            f"// sqrt is exact to the last bit, rounded to nearest, 0 when "
            f"a < 0\n"
            f"module {d.name}(\n" + ",\n".join(ports) + "\n);\n")
    body = []
    if any(_has_sin(op) for _, op, _ in d.regs):
        body.append(f"  reg signed [{w - 1}:0] slut [0:{SINN - 1}];")
        body.append("  integer gi;")
        body.append("  initial begin")
        for i in range(0, SINN, 8):
            vals = " ".join(f"slut[{i + j}]={lut[i + j]};" for j in range(8))
            body.append(f"    {vals}")
        body.append("  end")
    if any(_has_exp(op) for _, op, _ in d.regs):
        # as wide as the sum that reads them: 256 * 2^F passes 32 bits
        # from F = 23 on (F140)
        ew = 2 * w + 32
        for cname, v in (("EXPK", KE), ("EXPXLO", _q(EXPLO, f)),
                         ("EXPH", 1 << (2 * f - 1))):
            num = f"{ew}'sd{v}" if v >= 0 else f"-{ew}'sd{-v}"
            body.append(f"  localparam signed [{ew - 1}:0] {cname} = {num};")
        body.append(f"  reg signed [{w - 1}:0] elut [0:{EXPN}];")
        body.append("  initial begin")
        for i in range(0, EXPN + 1, 8):
            row = [f"elut[{i + j}]={elut[i + j]};"
                   for j in range(8) if i + j <= EXPN]
            body.append("    " + " ".join(row))
        body.append("  end")

    # delay lines: a stream's history starts silent, a register's at
    # its base case -- the same pre-history the reference assumes
    for s, dd in sorted(d.sdelay.items()):
        for j in range(1, dd + 1):
            body.append(f"  reg signed [{w - 1}:0] d_{s}_{j};")
    base_of = {n: b for n, _, b in d.regs}
    for n, dd in sorted(d.rdelay.items()):
        for j in range(1, dd + 1):
            body.append(f"  reg signed [{w - 1}:0] dr_{n}_{j};")

    nxt = []
    for n, op, _ in d.regs:
        rhs = ev(op)
        lines.append(f"  wire signed [{w - 1}:0] n_{n} = {rhs};")
        nxt.append(n)

    seq = ["  always @(posedge clk) begin", "    if (rst) begin"]
    for n, _, b in d.regs:
        seq.append(f"      r_{n} <= {lit(_mask(_q(b, d.frac), w))};")
    for s, dd in sorted(d.sdelay.items()):
        for j in range(1, dd + 1):
            seq.append(f"      d_{s}_{j} <= {lit(0)};")
    for n, dd in sorted(d.rdelay.items()):
        bl = lit(_mask(_q(base_of[n], d.frac), w))
        for j in range(1, dd + 1):
            seq.append(f"      dr_{n}_{j} <= {bl};")
    seq.append("    end else begin")
    for n in nxt:
        seq.append(f"      r_{n} <= n_{n};")
    for s, dd in sorted(d.sdelay.items()):
        seq.append(f"      d_{s}_1 <= in_{s};")
        for j in range(2, dd + 1):
            seq.append(f"      d_{s}_{j} <= d_{s}_{j - 1};")
    for n, dd in sorted(d.rdelay.items()):
        seq.append(f"      dr_{n}_1 <= r_{n};")
        for j in range(2, dd + 1):
            seq.append(f"      dr_{n}_{j} <= dr_{n}_{j - 1};")
    seq += ["    end", "  end"]
    return head + "\n".join(body + lines + seq) + "\nendmodule\n"


def _has_kind(op, kind, seen=None) -> bool:
    if seen is None:
        seen = set()
    if not isinstance(op, Op) or id(op) in seen:
        return False
    seen.add(id(op))
    return (op.kind == kind or _has_kind(op.a, kind, seen)
            or _has_kind(op.b, kind, seen))


def _has_sin(op) -> bool:
    return _has_kind(op, "sin")


def _has_exp(op) -> bool:
    return _has_kind(op, "exp")


def mul_count(d: Design) -> int:
    # counts SITES in the shared graph: a subgraph two outputs read is
    # one site, exactly as the emitter writes one wire for it
    n, seen = [0], set()

    def walk(op):
        if not isinstance(op, Op) or id(op) in seen:
            return
        seen.add(id(op))
        if op.kind in ("mul", "sin", "exp", "div", "sqrt"):
            n[0] += 1
        walk(op.a)
        walk(op.b)

    for _, op, _ in d.regs:
        walk(op)
    return n[0]


# -------------------------------------------------------------- testbench
def emit_tb(d: Design, trace: dict, stream_vals: dict, steps: int) -> str:
    """One testbench for every referee, so Icarus and owaveform never see
    different stimulus."""
    w, f = d.width, d.frac
    decls, init = [], []
    for s_ in d.streams:
        decls.append(f"  reg signed [{w - 1}:0] m_{s_} [0:{steps - 1}];")
    for n in trace:
        decls.append(f"  reg signed [{w - 1}:0] e_{n} [0:{steps - 1}];")
    for s_ in d.streams:
        for t, x in enumerate(stream_vals[s_]):
            v = _mask(_q(x, f), w)
            init.append(f"    m_{s_}[{t}] = {w}'sd{v};" if v >= 0
                        else f"    m_{s_}[{t}] = -{w}'sd{-v};")
    for n, vals in trace.items():
        for t, v in enumerate(vals):
            init.append(f"    e_{n}[{t}] = {w}'sd{v};" if v >= 0
                        else f"    e_{n}[{t}] = -{w}'sd{-v};")
    feeds = "\n".join(
        f"  wire signed [{w - 1}:0] f_{s_} = m_{s_}[ti];" for s_ in d.streams)
    conns = [".clk(clk)", ".rst(rst)"]
    conns += [f".in_{s_}(f_{s_})" for s_ in d.streams]
    conns += [f".r_{n}(o_{n})" for n in trace]
    checks = "\n".join(
        f'      if (o_{n} !== e_{n}[t]) begin errors = errors + 1; '
        f'if (errors < 5) $display("MISMATCH {n} at step %0d: got %0d want %0d", '
        f't, o_{n}, e_{n}[t]); end' for n in trace)
    shown = list(trace)[:6]
    step_fmt = "STEP %0d: " + " ".join(f"{n}=%0d" for n in shown)
    step_args = ", ".join(f"o_{n}" for n in shown)
    checks += (f'\n      if ((t & 63) == 0) $display("{step_fmt}", t, {step_args});')
    outs = "\n".join(f"  wire signed [{w - 1}:0] o_{n};" for n in trace)
    return f"""// generated testbench: the RTL vs the integer reference, bit for bit
module tb;
  reg clk = 0, rst = 1;
  integer t = 0, errors = 0;
{outs}
{chr(10).join(decls)}
  wire signed [31:0] ti = (t > {steps - 1}) ? {steps - 1} : t;
{feeds}
  {d.name} dut({", ".join(conns)});
  always #5 clk = ~clk;
  initial begin
{chr(10).join(init)}
    #12 rst = 0;
  end
  always @(negedge clk) if (!rst) begin
{checks}
    t = t + 1;
    if (t == {steps}) begin
      if (errors == 0) $display("RTL OK: %0d steps bit-exact", t);
      else $display("RTL FAIL: %0d errors", errors);
      $finish;
    end
  end
endmodule
"""


# ------------------------------------------------------------------ build
def _flatten_streams(streams, data):
    """Sidecar stream declarations + data -> per-port sample lists."""
    vals = {}
    for s in streams:
        nm, size = _stream_decl(s)
        if size is None:
            vals[nm] = [float(x) for x in data[nm]]
        else:
            rows = data[nm]
            for row in rows:
                if len(row) != size:
                    raise Refuse(f"stream '{nm}' declares size {size} but a "
                                 f"step carries {len(row)} values")
            for e in range(size):
                vals[_elem(nm, e)] = [float(row[e]) for row in rows]
    return vals


def build(sel_path: pathlib.Path, sidecar: dict, out_dir: pathlib.Path,
          data: dict) -> dict:
    """Compile one example. Returns the report dict. `data` maps stream
    names (and any solve-data names) to float lists (lists of rows for
    a vector stream)."""
    src = sel_path.read_text()
    fmt = sidecar["format"]
    w, f = int(fmt["width"]), int(fmt["fraction"])
    name = sidecar["name"]
    consts = dict(sidecar.get("constants", {}))

    solved = {}
    if "solve" in sidecar:                      # ---- post-training mode
        import numpy as np
        sc = sidecar["solve"]
        p = sel.Program(src, data={k: data[k] for k in sc.get("data", [])})
        wit = p.run(sc["target"])
        if not (wit.converged or wit.converged is None):
            raise Refuse(f"the solve of '{sc['target']}' did not converge; "
                         "refusing to bake its values into hardware")
        for cname, expr in sc["bind"].items():
            base, idx = (expr.split("[")[0],
                         int(expr.split("[")[1].rstrip("]")) if "[" in expr else None)
            v = np.asarray(wit.values[base], dtype=float)
            if idx is not None:
                consts[cname] = float(v.ravel()[idx])
            elif v.ndim == 0:
                consts[cname] = float(v)
            elif v.ndim == 1:
                consts[cname] = [float(x) for x in v]
            else:               # a matrix witness stays a matrix
                consts[cname] = [[float(x) for x in row] for row in v]
            solved[cname] = consts[cname]

    if "map" in sidecar:
        if "pipeline" in sidecar or "interleave" in sidecar:
            raise Refuse("a map build cannot yet be pipelined or "
                         "interleaved: its positions are already "
                         "parallel in space")
        d = read_map_function(src, sidecar["function"], sidecar["map"],
                              consts, w, f, name)
    else:
        d = read_function(src, sidecar["function"], sidecar["streams"],
                          consts, w, f, name)
    stream_vals = _flatten_streams(sidecar["streams"], data)
    steps = len(next(iter(stream_vals.values())))

    # pipeline: registers on the feed-forward paths, as a rewrite of
    # the RECURRENCE -- the retimed program is rendered back to SEL and
    # SEL referees that program, so every downstream check (reference,
    # RTL, proofs, float answer) sees the same machine
    latency = None
    il_info = None
    if "interleave" in sidecar:
        if "pipeline" in sidecar:
            raise Refuse("pipeline and interleave cannot be combined: "
                         "interleaving already places the registers")
        d, il_info = interleave_rewrite(d, sidecar["interleave"])
    if "pipeline" in sidecar:
        before = reference_run(d, stream_vals)
        d, latency = pipeline_rewrite(
            d, int(sidecar["pipeline"].get("stages", 2)))
        after = reference_run(d, stream_vals)
        for n, vals in before.items():
            if after[n][1:] != vals[:-1]:
                raise Refuse(f"the pipelined '{n}' is not the original one "
                             "clock later on this data; refusing the build")
        import re as _re
        call_t = sidecar["float_check"]["call"]
        params = [a.strip().strip("{}") for a in
                  call_t[call_t.index("(") + 1:call_t.rindex(")")]
                  .split(",")]
        src = render_retimed_sel(d, sidecar["function"], params, steps,
                                 sidecar["float_check"]["register"])
        (out_dir / f"{name}_retimed.sel").write_text(src)

    # nothing baked in or fed in may overflow the word (F60)
    lim = 1 << (w - 1)
    def _flat(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                yield from _flat(x)
        else:
            yield v

    for cname, cv in d.consts.items():
        for x in _flat(cv):
            if not (abs(_q(x, f)) < lim):
                raise Refuse(f"constant '{cname}' = {x} does not fit "
                             f"Q{w - f}.{f}; refusing the build")
    for rname, _, b in d.regs:
        if not (abs(_q(b, f)) < lim):
            raise Refuse(f"the base case of '{rname}' = {b} does not fit "
                         f"Q{w - f}.{f}; refusing the build")
    # a number written in the equation is a const node of the graph, not
    # a sidecar constant -- it must fit the word too (F76)
    seen = set()
    below_lsb = set()

    def _gconsts(op):
        if id(op) in seen:
            return
        seen.add(id(op))
        if op.kind == "const":
            if not (abs(_q(op.a, f)) < lim):
                raise Refuse(f"the constant {op.a} in the equations does "
                             f"not fit Q{w - f}.{f}; refusing the build")
            if op.a != 0 and _q(op.a, f) == 0:
                below_lsb.add(float(op.a))
            return
        for ch in (op.a, op.b):
            if hasattr(ch, "kind"):
                _gconsts(ch)

    for _, op, _ in d.regs:
        _gconsts(op)
    if below_lsb:
        print(f"note: {name}: {sorted(below_lsb)} round(s) to zero in "
              f"Q{w - f}.{f}; the float checks judge the result")
    for sname, vals in stream_vals.items():
        worst = max(abs(float(v)) for v in vals)
        if not (abs(_q(worst, f)) < lim):
            raise Refuse(f"stream '{sname}' reaches {worst}, which does "
                         f"not fit Q{w - f}.{f}; refusing the build")

    # SEL indexes a stream cyclically; the hardware's pre-history is
    # zeros. A build that reads x[t-1-k] agrees with SEL on EVERY step
    # exactly when the stream's last k samples are zero -- so that is
    # required, not worked around with a warmup carve-out.
    for sname, dd in d.sdelay.items():
        tail = stream_vals[sname][-dd:]
        if any(abs(float(x)) > 0.0 for x in tail):
            raise Refuse(
                f"'{name}' reads '{sname}' up to {dd + 1} steps back, and "
                f"SEL indexes a stream cyclically where the hardware's "
                f"pre-history is zeros: the last {dd} samples of "
                f"'{sname}' must be zero for the two answers to agree "
                "on every step")

    trace = reference_run(d, stream_vals)

    # every register must track the float run of the SAME graph: wrap or
    # blow-up in a register the sidecar never names is still a refusal
    bound = float(sidecar["float_check"]["max_error"])
    fl = float_run(d, stream_vals)
    reg_errs = {}
    for rname in trace:
        diffs = [abs(g / (1 << f) - fv)
                 for g, fv in zip(trace[rname], fl[rname])]
        # max() skips a nan that is not first; a nan is a refusal
        e = (math.nan if any(x != x for x in diffs)
             else max(diffs, default=0.0))
        reg_errs[rname] = e
        if not (e <= bound):
            raise Refuse(f"the fixed-point '{rname}' drifts {e:.3g} from "
                         f"the float run of the same graph (bound {bound}); "
                         "refusing the build")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.v").write_text(emit_verilog(d))
    (out_dir / f"{name}_tb.v").write_text(emit_tb(d, trace, stream_vals, steps))

    # the check that matters: SEL's own float answer over the same stream
    call = sidecar["float_check"]["call"].format(
        **{k: repr(v) for k, v in consts.items()})
    import numpy as np

    if "map" in sidecar:
        # per clock: SEL evaluates the same source on that clock's
        # sequence (the trained weights are data to both sides), and
        # EVERY output register is compared -- there is no single
        # named register in a map, the whole answer is the answer
        mp = sidecar["map"]
        L_, dm_ = int(mp["length"]), mp.get("dim")
        dm_ = int(dm_) if dm_ is not None else None
        seqn = mp.get("input", d.streams[0].split("__")[0])
        err = 0.0
        mdata = {k: v for k, v in consts.items()
                 if isinstance(v, (list, tuple))}
        if any(isinstance(m, N.Module) and m.name == sidecar["function"]
               for m in parse(src)):
            src, mdata = _weighted(src, sidecar["function"], consts), {}
        for t in range(steps):
            if dm_ is None:
                xs_t = [stream_vals[_elem(seqn, i)][t] for i in range(L_)]
            else:
                xs_t = [[stream_vals[_elem(seqn, i * dm_ + e)][t]
                         for e in range(dm_)] for i in range(L_)]
            p2 = sel.Program(src, data={**mdata, seqn: xs_t})
            fv = np.asarray(p2.eval(call), dtype=float)
            flat = fv.ravel()
            for k, (rname, _, _) in enumerate(d.regs):
                got = trace[rname][t] / (1 << f)
                err = max(err, abs(got - float(flat[k])))
        if not (err <= bound):
            raise Refuse(f"'{name}' drifts {err:.3g} from SEL's own answer "
                         f"(bound {bound}); refusing the build")
        report = {"name": name, "mode": "map", "width": w, "fraction": f,
                  "steps": steps, "sequence": {"length": L_, "dim": dm_},
                  "multipliers_or_tables": mul_count(d),
                  "mult18_per_multiply_site": (-(-w // 18)) ** 2,
                  "registers": sorted({r.split("__")[0]
                                       for r, _, _ in d.regs}),
                  "register_words": len(d.regs),
                  "max_error_vs_sel": err, "error_bound": bound,
                  "max_error_vs_float_by_register":
                      {k: float(v) for k, v in reg_errs.items()},
                  "constants_below_lsb": sorted(below_lsb),
                  "solved_constants": solved}
        (out_dir / f"{name}_report.json").write_text(
            json.dumps(report, indent=1))
        return report

    reg0 = sidecar["float_check"]["register"]
    if "__" in reg0 and reg0 not in trace:
        raise Refuse(f"float_check register '{reg0}' is not a register of "
                     "the build")

    def _sel_answer(run_data):
        p2 = sel.Program(src, data={k: v for k, v in run_data.items()})
        fv = np.asarray(p2.eval(call), dtype=float)
        if fv.ndim == 2:        # a vector register's series is t-major:
            # w[t] is a [n], so SEL's answer is (steps, n)
            col = int(reg0.split("__")[1]) if "__" in reg0 else 0
            fv = fv[:, col]
        elif fv.ndim == 3:      # a matrix carried whole: (steps, n, m);
            # registers are flattened row-major, W1__{i*m+j}
            col = int(reg0.split("__")[1]) if "__" in reg0 else 0
            fv = fv.reshape(fv.shape[0], -1)[:, col]
        return fv.ravel()

    if il_info is None:
        fv = _sel_answer(data)
        got = np.array(trace[reg0], dtype=float) / (1 << f)
        m = min(len(fv) - 1, len(got))
        err = float(np.max(np.abs(got[:m] - fv[1:m + 1])))
    else:
        # per phase: SEL referees each logical stream on its own --
        # phase c's outputs are stream (c+1) mod C's answers, every
        # stream but the last phase's one silent tick late (the zero
        # pre-history), so its comparison stream is zero-prepended
        C_il = il_info["C"]
        err = 0.0
        il_errs = []
        for c in range(C_il):
            j = (c + 1) % C_il
            pdata = {}
            for k, v in data.items():
                ph = list(v[j::C_il])
                if c != C_il - 1:
                    zero = [0.0] * len(ph[0]) \
                        if isinstance(ph[0], (list, tuple)) else 0.0
                    ph = [zero] + ph[:-1]
                pdata[k] = ph
            fv = _sel_answer(pdata)
            got = np.array(trace[reg0][c::C_il], dtype=float) / (1 << f)
            m = min(len(fv) - 1, len(got))
            e = float(np.max(np.abs(got[:m] - fv[1:m + 1])))
            il_errs.append(e)
            err = max(err, e)
        il_info["max_error_vs_sel_per_phase"] = il_errs
    # the price of the word width, named: an 18x18 block multiplies up
    # to 18 bits; past that the tool composes blocks, quadratically
    blocks = (-(-w // 18)) ** 2
    report = {"name": name, "mode": "post-training" if "solve" in sidecar
              else "pre-training", "width": w, "fraction": f,
              "steps": steps, "multipliers_or_tables": mul_count(d),
              "mult18_per_multiply_site": blocks,
              "solved_constants": solved,
              "constants_below_lsb": sorted(below_lsb),
              "max_error_vs_sel": err, "error_bound": bound,
              "max_error_vs_float": reg_errs,
              "registers": [n for n, _, _ in d.regs]}
    if il_info is not None:
        report["interleave"] = il_info
    if latency is not None:
        report["pipeline"] = {
            "stages": int(sidecar["pipeline"].get("stages", 2)),
            "retimed_sel": f"{name}_retimed.sel",
            "latency_clocks": latency,
            "note": "latency in clocks from each stream to each "
                    "original register; the float check ran SEL on "
                    "the rendered retimed program"}
    if w > 18:
        report["width_warning"] = (
            f"a {w}-bit multiply costs {blocks} 18x18 blocks on ECP5 "
            f"(plus adders); 18 bits or fewer costs one -- a narrower "
            f"word helps wherever the float check still passes its bound")
        print(f"note: {name}: {report['width_warning']}")
    if not (err <= bound):          # NaN is a refusal, not a pass (F60)
        raise Refuse(f"the RTL's '{reg0}' drifts {err:.3g} from SEL's own "
                     f"answer (bound {bound}); refusing the build")
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=1))
    return report
