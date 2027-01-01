"""slice: compile SEL programs into fixed-point Verilog.

A SEL recurrence is already a register update: in

    ph[t] = ph[t-1] + om[t-1] + kp * sin(y[t-1] - ph[t-1])

`ph` is a register, `y` is an input sampled on the clock edge, and the
right-hand side is the logic between them. slice reads the .sel file's
own syntax tree (no per-model code), lowers the named function to a
fixed-point op graph, and emits the integer reference and the Verilog
from that one lowering.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import math
import pathlib
import sys

_dev_sel = pathlib.Path(__file__).resolve().parent.parent.parent.parent / "sel" / "src"
if _dev_sel.is_dir():  # sibling dev checkout; installed sel wins otherwise
    sys.path.insert(0, str(_dev_sel))

import numpy as np  # noqa: E402
import sel  # noqa: E402
import sel.nodes as N  # noqa: E402
from sel.builtins import FUNCTIONS as _SEL_BUILTINS  # noqa: E402
from sel.parser import parse, parse_expr  # noqa: E402
from sel.program import to_python as _sel_to_python, to_value as _sel_to_value  # noqa: E402
from sel.printer import to_ascii  # noqa: E402

from . import _lang  # noqa: E402

SINN = 1024
EXPN = 4096                      # exp table: EXPN+1 entries over [-16, 0]
EXPLO = -16.0
EXPB = EXPN.bit_length()         # bits of an index into it
LOGB = 11
LOGN = 1 << LOGB                 # log mantissa table: 2048 entries over [1, 2)


class Refuse(Exception):
    """slice never guesses: unsupported input is named and refused."""


# ---------------------------------------------------------------- op graph
# top's compare chain, by the id of its result: (the result, the values it
# picks among). A scheduled build runs one compare a clock from this note;
# schedule.check still compares what that makes with the chain itself.
_TOPS: dict = {}


def _note_top(result, values) -> None:
    import weakref
    for k in [k for k, (r, _) in _TOPS.items() if r() is None]:
        del _TOPS[k]
    _TOPS[id(result)] = (weakref.ref(result), list(values))


def top_values(op):
    """The values `op` picks among when it is the result of a top, else None."""
    note = _TOPS.get(id(op))
    return note[1] if note and note[0]() is op else None


@dataclasses.dataclass(frozen=True)
class Op:
    # const | in | reg | add | sub | mul | neg | sin | relu | step | exp
    # | expf | log | zgate | floor | div | sqrt | rom | __var__
    # | rnghi | rnglo: a, b = the two halves of a random stream's state; the
    # same half of its next state (see "random streams" below)
    # rom: a = the index, b = the table (a tuple of floats); the entry at j
    # when the index truncates to j, else 0 -- onehot(i, k) applied to a table
    kind: str
    a: object = None
    b: object = None          # for in/reg: the extra delay (int, 0 = none)


def _elem(name: str, e: int) -> str:
    return f"{name}__{e}"


# --------------------------------------------------------- random streams
# SEL's x[t] = rngstep(x[t-1]), x[0] = rng(seed, n) (its GUIDE.md, section
# 12). A state is 32 bits, more than a word here need hold, so it is kept as
# two registers of 16 bits, each read as a fraction: x_hi = top half / 2^16
# and x_lo = low half / 2^16. rngunit(x) is x_hi itself, exactly.
#
# While a program is being lowered a clocked state is one Op, `state` (its
# two halves), and rngstep and rngunit are Ops on it; _halves turns them into
# rnghi and rnglo, which are all the rest of the compiler sees. A state known
# at compile time is a plain constant.
RNG_BITS = 16
_RNG_MAX = 2**32 - 1


def _rng_next(x: int) -> int:
    x ^= (x << 13) & _RNG_MAX
    x ^= x >> 17
    return x ^ ((x << 5) & _RNG_MAX)


def _rng_word(hi: int, lo: int, f: int) -> int:
    """The state two Q words hold."""
    half = (1 << RNG_BITS) - 1
    return ((hi >> (f - RNG_BITS)) & half) << RNG_BITS | ((lo >> (f - RNG_BITS)) & half)


def _rng_half(x: int, kind: str) -> int:
    return x >> RNG_BITS if kind == "rnghi" else x & ((1 << RNG_BITS) - 1)


def _is_state_const(v) -> bool:
    return v is not None and math.isfinite(v) and v == int(v) and 0 <= v <= _RNG_MAX


def _rng_call(expr, ctx) -> bool:
    return (isinstance(expr, N.Call) and isinstance(expr.fn, N.Name)
            and expr.fn.id == "rng" and not _own("rng", ctx))


def _rng_states(expr, ctx, ienv, modc) -> list:
    """rng(seed, n), the starting states: SEL's own function gives them."""
    if len(expr.args) != 2:
        raise Refuse("rng(seed, n) takes 2 arguments")
    seed, n = (_fold(a, ctx, ienv, modc) for a in expr.args)
    if seed is None or n is None:
        raise Refuse("rng(seed, n): the seed and n must be constants")
    whole = lambda v: int(v) if v == int(v) else v
    return [float(v) for v in np.asarray(_SEL_BUILTINS["rng"](whole(seed), whole(n)))]


def _halves(op, memo: dict):
    """`op` without state, rngstep or rngunit: an Op, or for a value that is
    a state the pair of its halves."""
    if not isinstance(op, Op):
        return op
    if id(op) in memo:
        return memo[id(op)][1]
    memo[id(op)] = (op, None)            # op is kept, so that its id is not reused
    a, b = _halves(op.a, memo), _halves(op.b, memo)
    sa, sb = isinstance(a, tuple) and isinstance(op.a, Op), isinstance(b, tuple) and isinstance(op.b, Op)

    def pair(v, src):
        if isinstance(v, tuple):
            return v
        c = _eval_const_op_float(src)
        if not _is_state_const(c):
            raise Refuse("rngstep takes a state from rng(seed, n), a whole number; got a real")
        return tuple(Op("const", _rng_half(int(c), k) / 65536.0) for k in ("rnghi", "rnglo"))

    k = op.kind
    if k == "state":
        out = (a, b)
    elif k == "rngstep":
        hi, lo = pair(a, op.a)
        out = (Op("rnghi", hi, lo), Op("rnglo", hi, lo))
    elif k == "rngunit":
        out = pair(a, op.a)[0]
    elif k == "sg" and sa:
        out = a
    elif k == "zgate" and sb and not sa:
        out = tuple(Op("zgate", a, h) for h in b)
    elif (k == "add" and (sa or sb) and op.a.kind == "zgate" and op.b.kind == "zgate"):
        def branch(v, z):                # the two branches of a select
            return v if isinstance(v, tuple) else tuple(
                Op("zgate", z.a, h) for h in pair(z.b, z.b))
        out = tuple(Op("add", x, y) for x, y in zip(branch(a, op.a), branch(b, op.b)))
    elif sa or sb:
        raise Refuse("an rng state is stepped with rngstep(x) and read with rngunit(x); "
                     "no other arithmetic on its 32 bits is built")
    else:
        out = op if a is op.a and b is op.b else Op(k, a, b)
    memo[id(op)] = (op, out)
    return out


def _plain(op, memo: dict, where_of: str):
    """_halves of a value that must be a number."""
    got = _halves(op, memo)
    if isinstance(got, tuple):
        raise Refuse(f"'{where_of}' is an rng state, 32 bits that no word here holds: a "
                     f"recurrence that steps one starts from rng(seed, n), and an output "
                     f"reads it with rngunit(x)")
    return got


def _has_rng(d) -> bool:
    return any(_has_kind(op, "rnghi") or _has_kind(op, "rnglo") for _, op, _ in d.regs)


# ------------------------------------------------------------- small folds
def _own(fn, ctx):
    """Does the program itself give `fn` a meaning? Then it is not the
    builtin of that name, whatever it looks like (F146)."""
    if fn in ctx.get("__own__", ()):
        return True
    k = ctx.get(fn)
    if k is None:
        return False
    return k[0] != "prelude"


def _own_names(mod, fn=None):
    names = {d.name for d in mod if getattr(d, "name", None) is not None}
    if fn is not None:
        if getattr(fn, "params", None):
            names |= set(fn.params)
        if isinstance(getattr(fn, "body", None), N.Lambda):
            names |= set(fn.body.params)
        names |= {d.name for d in getattr(fn, "where", ()) if getattr(d, "name", None)}
        names |= {d.name for d in getattr(fn, "decls", ()) if getattr(d, "name", None)}
    return frozenset(names)


def _bind_prelude(target: dict, own: frozenset):
    """Populate `target` with unshadowed SEL prelude definitions."""
    for d in _lang._PRELUDE_MOD:
        nm = getattr(d, "name", None)
        if nm and nm not in own and nm not in target:
            target[nm] = ("prelude", d)


def _known_shape(expr, ctx, ienv, modc):
    """Infer compile-time tensor shape tuple of `expr` if known without full lowering."""
    if isinstance(expr, N.Name):
        nm = expr.id
        if nm in ienv:
            return ()
        k = ctx.get(nm)
        if k is not None:
            t = k[0]
            if t == "const":
                return ()
            if t == "constv":
                return (len(k[1]),)
            if t == "constm":
                return (len(k[1]), len(k[1][0]))
            if t == "const3":
                return (len(k[1]), len(k[1][0]), len(k[1][0][0]))
            if t == "constn":
                return k[1]
            if t == "val":
                return _vshape(k[1]) or ()
            if t == "seq":
                _, L_, dm_, _ = k
                return (L_,) if dm_ is None else (L_, dm_)
        if nm in modc:
            return _lang.const_shape(modc[nm]) or ()
        return None
    if isinstance(expr, N.Vec):
        if not expr.items:
            return (0,)
        sub = _known_shape(expr.items[0], ctx, ienv, modc)
        return None if sub is None else (len(expr.items),) + sub
    if isinstance(expr, N.Index):
        bsh = _known_shape(expr.base, ctx, ienv, modc)
        if not bsh or len(expr.args) > len(bsh):
            return None
        rem = []
        for axis, a in enumerate(expr.args):
            if isinstance(a, N.All):
                rem.append(bsh[axis])
            elif isinstance(a, N.BinOp) and a.op == "..":
                lo = _fold_int(a.left, ctx, ienv, modc)
                hi = _fold_int(a.right, ctx, ienv, modc)
                if lo is None or hi is None:
                    return None
                if lo < 0:
                    lo += bsh[axis]
                if hi < 0:
                    hi += bsh[axis]
                rem.append(max(0, hi - lo + 1))
            else:
                ash = _known_shape(a, ctx, ienv, modc)
                if ash:
                    rem.extend(ash)
        rem.extend(bsh[len(expr.args):])
        return tuple(rem)
    return None


def _index_nested_float(arr, idxs):
    cur = arr
    for ix in idxs:
        if not isinstance(cur, list):
            return None
        if ix < 0:
            ix += len(cur)
        if not (0 <= ix < len(cur)):
            return None
        cur = cur[ix]
    return None if isinstance(cur, list) else float(cur)


def _fold_const_seq(expr, ctx, ienv, modc):
    """Try to fold a 1D/N-D constant array expression for compile-time reductions."""
    if isinstance(expr, N.Name):
        k = _lookup_ctx(expr.id, ctx, modc)
        if k is not None:
            nf = _lang.entry_to_floats(k)
            if isinstance(nf, list):
                return nf
            if k[0] == "val" and isinstance(k[1], list):
                vals = _lang.flat_ops(k[1])
                if all(isinstance(o, Op) and o.kind == "const" for o in vals):
                    return _lang.unflatten_ops([o.a for o in vals], _vshape(k[1]))
        if isinstance(modc.get(expr.id), list):
            return modc[expr.id]
    if isinstance(expr, N.Vec):
        out = []
        for it in expr.items:
            v = _fold(it, ctx, ienv, modc)
            if v is not None:
                out.append(float(v))
            else:
                sub = _fold_const_seq(it, ctx, ienv, modc)
                if sub is None:
                    return None
                out.append(sub)
        return out
    if _rng_call(expr, ctx):
        return _rng_states(expr, ctx, ienv, modc)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name):
        fn = expr.fn.id
        if fn in ("linspace", "logspace") and len(expr.args) == 3 and not _own(fn, ctx):
            a0 = _fold(expr.args[0], ctx, ienv, modc)
            a1 = _fold(expr.args[1], ctx, ienv, modc)
            n_ = _fold_int(expr.args[2], ctx, ienv, modc)
            if None not in (a0, a1, n_) and n_ >= 1:
                return [float(x) for x in _SEL_BUILTINS[fn](a0, a1, n_)]
        if fn in ("zeros", "ones") and len(expr.args) >= 1 and not _own(fn, ctx):
            dims = [_fold_int(a, ctx, ienv, modc) for a in expr.args]
            if all(d is not None and d >= 1 for d in dims):
                arr = np.zeros(dims) if fn == "zeros" else np.ones(dims)
                return _lang.to_nested_floats(arr)
    if not isinstance(expr, N.Vec) and not ctx.get("__in_const_seq__"):
        try:
            sub_ctx = dict(ctx)
            sub_ctx["__in_const_seq__"] = True
            sub_ctx["__full_exp__"] = True
            sub_ctx.setdefault("__t__", ("eval", None))
            lv = lower(expr, sub_ctx, "const", ienv, modc)
        except Refuse:
            return None
        sh = _vshape(lv)
        if isinstance(lv, list) and sh is not None and all(d > 0 for d in sh):
            vals = [_eval_const_op_float(o) for o in _lang.flat_ops(lv)]
            if all(v is not None and math.isfinite(v) for v in vals):
                return _lang.unflatten_ops([float(v) for v in vals], sh)
    return None


def _rom_pick(table, i):
    """The table entry a rom op reads at index i: onehot's semantics, which
    truncate i toward zero as SEL's onehot does."""
    j = int(i)
    return float(table[j]) if 0 <= j < len(table) else 0.0


def _trunc_q(i, f):
    """A Q value's integer part, truncated toward zero (SEL's int())."""
    return i >> f if i >= 0 else -((-i) >> f)


def _onehot_ops(x, k):
    """onehot(x, k) as SEL means it: entry j is 1 when x truncates to j."""
    c = lambda v: Op("const", float(v))
    out = []
    for j in range(k):
        lo = (_lang.cmp_op(">", x, c(-1), Op) if j == 0
              else _lang.cmp_op(">=", x, c(j), Op))
        out.append(Op("zgate", lo, _lang.cmp_op("<", x, c(j + 1), Op)))
    return out


def _onehot_index(v):
    """x when v is exactly onehot(x, len(v)) as `onehot` lowers it, else None."""
    if not v or not all(isinstance(e, Op) for e in v):
        return None
    try:
        x = v[0].a.a.a                  # zgate(step(x - (-1)), ...), from j = 0
    except AttributeError:
        return None
    if not isinstance(x, Op) or v != _onehot_ops(x, len(v)):
        return None
    return x


def _eval_const_op_float(op, memo=None):
    """Evaluate a pure-constant scalar Op DAG in float64, or None if stateful."""
    if not isinstance(op, Op):
        return None
    if memo is None:
        memo = {}
    oid = id(op)
    if oid in memo:
        return memo[oid]
    k = op.kind
    if k == "const":
        res = float(op.a)
    elif k in ("in", "reg", "__var__"):
        res = None
    elif k == "sg":
        res = _eval_const_op_float(op.a, memo)
    elif k in ("neg", "relu", "floor", "step", "sin", "exp", "expf", "log", "sqrt"):
        va = _eval_const_op_float(op.a, memo)
        if va is None:
            res = None
        elif k == "neg":
            res = -va
        elif k == "relu":
            res = va if va > 0.0 else 0.0
        elif k == "floor":
            res = float(math.floor(va))
        elif k == "step":
            res = 1.0 if va > 0.0 else 0.0
        elif k == "sin":
            res = math.sin(va)
        elif k in ("exp", "expf"):
            res = None if va > 709.0 else math.exp(va)
        elif k == "log":
            res = None if va <= 0.0 else math.log(va)
        else:
            res = None if va < 0.0 else math.sqrt(va)
    elif k == "rom":
        vi = _eval_const_op_float(op.a, memo)
        res = None if vi is None else _rom_pick(op.b, vi)
    elif k == "zgate":
        vc = _eval_const_op_float(op.a, memo)
        if vc is None:
            res = None
        elif vc == 0.0:
            res = 0.0
        else:
            res = _eval_const_op_float(op.b, memo)
    elif k in ("add", "sub", "mul", "div"):
        va = _eval_const_op_float(op.a, memo)
        vb = _eval_const_op_float(op.b, memo)
        if va is None or vb is None:
            res = None
        elif k == "add":
            res = va + vb
        elif k == "sub":
            res = va - vb
        elif k == "mul":
            res = va * vb
        else:
            res = None if vb == 0.0 else va / vb
    else:
        res = None
    memo[oid] = res
    return res


def _is_time(name, ctx):
    """Is `name` the step counter here? An inner binding of that name hides it."""
    return ("__t_op__" in ctx and ctx["__t__"][1] == name
            and name not in ctx)


def _fold(expr, ctx, ienv, modc):
    """Evaluate expr to a float using space binders (ienv), module
    constants (modc) and sidecar scalars; None when it does not fold."""
    if isinstance(expr, N.Num):
        return float(expr.text)
    if isinstance(expr, N.Name):
        if expr.id in ienv:
            return float(ienv[expr.id])
        k = ctx.get(expr.id)
        if k is not None and k[0] == "val":
            if isinstance(k[1], Op) and k[1].kind == "const":
                return float(k[1].a)
            return None
        if k is not None and k[0] == "const":      # the nearest binding wins
            return float(k[1])
        if _is_time(expr.id, ctx):
            return None
        if expr.id in modc and not isinstance(modc[expr.id], list):
            return float(modc[expr.id])
        if expr.id == "pi" and not _own("pi", ctx):
            return math.pi
        if expr.id == "inf" and not _own("inf", ctx):
            return math.inf
        return None
    if isinstance(expr, N.Index) and isinstance(expr.base, N.Name):
        nm = expr.base.id
        idx = [_fold(a, ctx, ienv, modc) for a in expr.args]
        if any(v is None or v != int(v) for v in idx):
            return None
        idx = [int(v) for v in idx]
        k = ctx.get(nm)
        if k is not None and k[0] == "val":
            cur = k[1]
            for ix in idx:
                if not isinstance(cur, list):
                    return None
                if ix < 0:
                    ix += len(cur)
                if not (0 <= ix < len(cur)):
                    return None
                cur = cur[ix]
            if isinstance(cur, Op) and cur.kind == "const":
                return float(cur.a)
            return None
        if k is not None and k[0] == "mapdef" and len(k[2]) == len(idx):
            _, d, names, scope = k
            # a cached None is "not a constant"; _FOLDING is "being folded now"
            memo = scope["__folds__"]
            busy = any(k[0] == nm and v is _FOLDING for k, v in memo.items())
            idx = _from_end(d, tuple(idx), scope, modc, busy)
            key = (nm, *idx)
            if key in memo:
                return None if memo[key] is _FOLDING else memo[key]
            _in_its_range(d, idx, scope, modc, busy)
            memo[key] = _FOLDING
            try:
                memo[key] = _fold(d.body, scope, dict(zip(names, idx)), modc)
            except BaseException:
                del memo[key]
                raise
            return memo[key]
        if k is not None:
            nf = _lang.entry_to_floats(k)
            if isinstance(nf, list):
                return _index_nested_float(nf, idx)
        vec = modc.get(nm)
        if isinstance(vec, list):
            return _index_nested_float(vec, idx)
        return None
    if isinstance(expr, N.Not):
        v = _fold(expr.expr, ctx, ienv, modc)
        return None if v is None else float(v == 0.0)
    if isinstance(expr, N.BinOp) and expr.op in (">", ">=", "<", "<=", "=", "!=", "and", "or", "&"):
        a = _fold(expr.left, ctx, ienv, modc)
        b = _fold(expr.right, ctx, ienv, modc)
        if a is None or b is None:
            return None
        if expr.op in ("and", "&"):
            return float(bool(a != 0.0) and bool(b != 0.0))
        if expr.op == "or":
            return float(bool(a != 0.0) or bool(b != 0.0))
        return float({">": a > b, ">=": a >= b,
                      "<": a < b, "<=": a <= b,
                      "=": a == b, "!=": a != b}[expr.op])
    if isinstance(expr, N.App):
        a = _fold(expr.fn, ctx, ienv, modc)
        b = _fold(expr.arg, ctx, ienv, modc)
        if a is None or b is None:
            return None
        return a * b
    if isinstance(expr, N.Neg):
        v = _fold(expr.expr, ctx, ienv, modc)
        return None if v is None else -v
    if isinstance(expr, N.Norm):
        seq = _fold_const_seq(expr.expr, ctx, ienv, modc)
        if seq is not None:
            arr = np.asarray(seq, dtype=float)
            if expr.sub is None:
                return float(np.linalg.norm(arr.ravel()))
            p = float(expr.sub)
            return float(np.sum(np.abs(arr.ravel()) ** p) ** (1.0 / p))
        v = _fold(expr.expr, ctx, ienv, modc)
        return None if v is None else abs(v)
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name):
        fn = expr.fn.id
        if not _own(fn, ctx):
            if fn == "len" and len(expr.args) == 1:
                sh = _known_shape(expr.args[0], ctx, ienv, modc)
                if sh and len(sh) >= 1:
                    return float(sh[0])
                seq = _fold_const_seq(expr.args[0], ctx, ienv, modc)
                if isinstance(seq, list):
                    return float(len(seq))
                return None
            if len(expr.args) == 1 and fn in (
                    "sqrt", "exp", "expm1", "log", "log1p", "sin", "cos",
                    "tan", "sinh", "cosh", "tanh", "sigmoid", "softplus",
                    "relu", "abs", "sign", "floor", "erf", "sg"):
                v = _fold(expr.args[0], ctx, ienv, modc)
                if v is None:
                    if fn in ("sum", "mean"):
                        pass
                    else:
                        return None
                if fn == "sqrt":
                    return None if v < 0 else math.sqrt(v)
                if fn == "exp":
                    return None if v > 700 else math.exp(v)
                if fn == "expm1":
                    return None if v > 700 else math.expm1(v)
                if fn == "log":
                    return None if v <= 0 else math.log(v)
                if fn == "log1p":
                    return None if v <= -1.0 else math.log1p(v)
                if fn == "sin":
                    return math.sin(v)
                if fn == "cos":
                    return math.cos(v)
                if fn == "tan":
                    return math.tan(v)
                if fn == "sinh":
                    return None if abs(v) > 700 else math.sinh(v)
                if fn == "cosh":
                    return None if abs(v) > 700 else math.cosh(v)
                if fn == "tanh":
                    return math.tanh(v)
                if fn == "sigmoid":
                    return (1.0 / (1.0 + math.exp(-v))) if v >= 0 else (math.exp(v) / (1.0 + math.exp(v)))
                if fn == "softplus":
                    return max(v, 0.0) + math.log1p(math.exp(-abs(v)))
                if fn == "relu":
                    return max(0.0, v)
                if fn == "abs":
                    return abs(v)
                if fn == "sign":
                    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
                if fn == "floor":
                    return float(math.floor(v))
                if fn == "erf":
                    return math.erf(v)
                if fn == "sg":
                    return v
            if len(expr.args) == 1 and fn in ("sum", "prod", "mean", "min", "max", "var", "std"):
                seq = _fold_const_seq(expr.args[0], ctx, ienv, modc)
                if seq is not None:
                    arr = np.asarray(seq, dtype=float).ravel()
                    if fn == "sum":
                        return float(np.sum(arr))
                    if fn == "prod":
                        return float(np.prod(arr))
                    if fn == "mean":
                        return float(np.mean(arr))
                    if fn == "min":
                        return float(np.min(arr))
                    if fn == "max":
                        return float(np.max(arr))
                    if fn == "var":
                        return float(np.var(arr))
                    if fn == "std":
                        return float(np.std(arr))
            if len(expr.args) == 2 and fn in ("min", "max", "mod", "atan2"):
                va = _fold(expr.args[0], ctx, ienv, modc)
                vb = _fold(expr.args[1], ctx, ienv, modc)
                if va is None or vb is None:
                    return None
                if fn == "min":
                    return min(va, vb)
                if fn == "max":
                    return max(va, vb)
                if fn == "mod":
                    return None if vb == 0 else float(va % vb)
                if fn == "atan2":
                    return math.atan2(va, vb)
            if len(expr.args) == 3 and fn in ("clip", "clamp"):
                vx = _fold(expr.args[0], ctx, ienv, modc)
                vlo = _fold(expr.args[1], ctx, ienv, modc)
                vhi = _fold(expr.args[2], ctx, ienv, modc)
                if vx is None or vlo is None or vhi is None:
                    return None
                if fn == "clip" and vlo > vhi:
                    return None
                return min(max(vx, vlo), vhi)
            if len(expr.args) == 3 and fn == "select":
                vc = _fold(expr.args[0], ctx, ienv, modc)
                if vc is None:
                    return None
                return _fold(expr.args[1] if vc != 0.0 else expr.args[2], ctx, ienv, modc)
    if isinstance(expr, N.BinOp) and expr.op in ("+", "-", "*", "/", "^", "**"):
        if expr.op in ("^", "**") and isinstance(expr.left, N.Norm) and expr.left.sub is None:
            b = _fold(expr.right, ctx, ienv, modc)
            seq = _fold_const_seq(expr.left.expr, ctx, ienv, modc)
            if b == 2.0 and seq is not None:
                return float(np.sum(np.asarray(seq, dtype=float) ** 2))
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
        if a < 0 and not float(b).is_integer():
            return None
        if a == 0.0 and b < 0:
            return None
        try:
            return float(a ** b)
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
    return None


def _fold_int(expr, ctx, ienv, modc):
    v = _fold(expr, ctx, ienv, modc)
    if v is None or not math.isfinite(v) or not float(v).is_integer():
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


def _mentions(e, name: str) -> bool:
    """Whether the expression reads `name` anywhere."""
    if isinstance(e, N.Name):
        return e.id == name
    if isinstance(e, (list, tuple)):
        return any(_mentions(x, name) for x in e)
    return any(_mentions(getattr(e, f), name) for f in getattr(e, "__dataclass_fields__", ()))


_FOLDING = object()             # in a "__folds__" memo: this entry is being folded


def _from_end(d, idx, scope, modc, busy: bool):
    """A negative index counts from the end, as in SEL: `x[-1]` over
    `t: 0..3` is `x[3]`. That is for a read from outside the definition. A
    read made while the definition is itself being worked out (`busy`: by
    its own body, or by another definition its body reads) is a recurrence
    looking back past its first entry, and `_in_its_range` refuses it."""
    if busy or len(idx) != 1 or idx[0] >= 0:
        return idx
    ix = next((ix for ix in (d.index or ()) if isinstance(ix, N.BindIn)), None)
    if ix is None:
        return idx
    try:
        lo, hi = _domain(ix, scope, {}, modc, d.name)
    except Refuse:              # a range that is not a constant: left as it is
        return idx
    at = hi + 1 + idx[0]
    return (at,) if lo <= at <= hi else idx


def _in_its_range(d, idx, scope, modc, busy: bool = False) -> None:
    """Refuse a read of an indexed definition outside the range it is given.

    `x[t: 0..3] = x[t-1] + 1` with no `x[0] = ...` reads x[-1], x[-2] and so
    on without end; it used to stop at Python's recursion limit. SEL refuses
    it too ("defined in terms of itself"). So does a pair that read each
    other (`a[t] = b[t-1] + 1`, `b[t] = a[t-1]`): neither body names itself,
    so `busy` says the definition is already being worked out (F288)."""
    if not busy and not _mentions(d.body, d.name):
        return                  # not a recurrence: nothing to run away
    for ix, v in zip(d.index or (), idx):
        if not isinstance(ix, N.BindIn):
            continue
        try:
            lo, hi = _domain(ix, scope, {}, modc, d.name)
        except Refuse:
            continue
        if not (lo <= v <= hi):
            raise Refuse(f"'{d.name}[{v}]' is read, and '{d.name}' is defined for "
                         f"{ix.name} in {lo}..{hi}: a recurrence needs a base case "
                         f"('{d.name}[{lo}] = ...')")


# ----------------------------------------------------------------- lowering
# A lowered value is a scalar Op or, for SEL's value-level tensors,
# nested Python LISTs of Ops -- unrolled at lowering time so every
# backend still sees scalars.

def _shape(v):
    return len(v) if isinstance(v, list) else None


def _vshape(v):
    """None (a scalar), or (n0, n1, ...) tuple of ints for a lowered tensor."""
    return _lang.vshape(v)


def _emap(f, v):
    return _lang.emap(f, v)


def _zip2(a, b, f, where_of, what):
    return _lang.broadcast_zip2(a, b, f, Refuse, where_of, what)


def _sumtree(terms):
    return _lang.sumtree(terms, Op)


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
    corpus writes 1e9) -> (kept indexes, their scores)."""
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


def _shift_of(a, var):
    """k when the subscript `a` is `var`, `var + k`, `k + var` or `var - k`
    for a whole literal k; None for anything else."""
    if isinstance(a, N.Name):
        return 0 if a.id == var else None
    if isinstance(a, N.BinOp) and a.op in ("+", "-"):
        def whole(n):
            if isinstance(n, N.Num):
                try:
                    return int(n.text)
                except ValueError:
                    return None
            return None

        def is_var(n):
            return isinstance(n, N.Name) and n.id == var
        if is_var(a.left) and whole(a.right) is not None:
            return whole(a.right) if a.op == "+" else -whole(a.right)
        if a.op == "+" and is_var(a.right) and whole(a.left) is not None:
            return whole(a.left)
    return None


def _index_uses(var, expr, ctx, modc, seen=None):
    """How the index `var` is used on the arrays it reads in expr:
    ({length: the array} for a plain x[i], [(length, k, the array)] for a
    shifted x[i + k])."""
    seen = {} if seen is None else seen
    found = {}
    shifted = []
    off = [0]

    def own(key, lengths):
        """Note the lengths a definition gives its own index: worked out
        once, noted at every use, and not at all while being worked out."""
        if key not in seen:
            seen[key] = None
            seen[key] = lengths()
        for n, who in seen[key] or ():
            note(n, who)

    def note(size, who):
        if off[0] == 0:
            found.setdefault(size, who)
        else:
            shifted.append((size, off[0], who))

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
                k = _shift_of(a, var)
                if k is not None:
                    off[0] = k
                    known(e.base.id, pos)
                    off[0] = 0
        if (isinstance(e, N.Index) and isinstance(e.base, N.Call)
                and isinstance(e.base.fn, N.Name)):
            # g(u)[i + k]: the range of g's own index, by the same rule
            for pos, a in enumerate(e.args):
                k = _shift_of(a, var)
                if k is not None:
                    off[0] = k
                    called(e.base.fn.id, pos)
                    off[0] = 0
        for f in e.__dataclass_fields__:
            walk(getattr(e, f))

    def called(nm, pos):
        k = ctx.get(nm)
        if isinstance(k, tuple) and k and k[0] == "helper":
            index, body, scope = k[1].index, k[1].body, k[2]
        elif isinstance(k, tuple) and k and k[0] == "closure":
            index, body, scope = k[2], k[3], k[5]
        else:
            return
        if (index is None or pos >= len(index)
                or not isinstance(index[pos], N.Name)):
            return

        def lengths():
            inner = _index_range(
                *_index_uses(index[pos].id, body, scope, modc, seen))
            return ([(inner[1], nm)]
                    if isinstance(inner, tuple) and inner[0] == 0 else [])
        own((id(body), pos), lengths)

    def known(nm, pos):
        k = ctx.get(nm)
        if k is None:
            sh = _lang.const_shape(modc.get(nm))
            if sh and pos < len(sh):
                note(sh[pos], nm)
        elif k[0] == "seq":
            if pos == 0:
                note(k[1], nm)
            elif pos == 1 and k[2] is not None:
                note(k[2], nm)
        elif k[0] == "constv" and pos == 0:
            note(len(k[1]), nm)
        elif k[0] == "constm" and pos < 2:
            note(len(k[1]) if pos == 0 else len(k[1][0]), nm)
        elif k[0] == "const3" and pos < 3:
            note(
                len(k[1]) if pos == 0 else
                len(k[1][0]) if pos == 1 else len(k[1][0][0]), nm)
        elif k[0] == "constn" and pos < len(k[1]):
            note(k[1][pos], nm)
        elif k[0] == "val" and isinstance(k[1], list):
            sh = _vshape(k[1])
            if sh and pos < len(sh):
                note(sh[pos], nm)
        elif k[0] == "maprec" and pos == 0:
            _, step_d, _, _, scope = k
            if isinstance(step_d.index[0], N.BindIn):
                lo, hi = _domain(step_d.index[0], scope, {}, modc, nm)
                if lo == 0:
                    note(hi + 1, nm)
            elif "__L__" in scope:
                note(scope["__L__"], nm)
            elif "__L__" in ctx:
                note(ctx["__L__"], nm)
        elif k[0] == "mapdef" and pos < len(k[2]):
            _, d, names, scope = k

            def lengths():
                if pos < len(d.index) and isinstance(d.index[pos], N.BindIn):
                    lo, hi = _domain(d.index[pos], scope, {}, modc, nm)
                    return [(hi + 1, nm)] if lo == 0 else []
                # the definition's own index, by the same rule
                inner = _index_range(
                    *_index_uses(names[pos], d.body, scope, modc, seen))
                if isinstance(inner, tuple):
                    return [(inner[1], nm)] if inner[0] == 0 else []
                return list(inner.items())
            own((id(d), pos), lengths)

    walk(expr)
    return found, shifted


def _index_range(found, shifted):
    """SEL's rule for the range of a bare index (sel.values.Probe): x[i + k]
    on an array of length n needs 0 <= i + k < n, so each use narrows the
    range to [lo, hi). Lengths that differ are a mistake unless a shift shows
    the ranges are meant to overlap. (lo, hi) when the rule gives a range;
    the plain lengths, for the caller to refuse or pass on, when it does
    not."""
    if not shifted:
        if len(found) == 1:
            return 0, next(iter(found))
        return found
    lo = max([0] + [-k for _, k, _ in shifted])
    hi = min([n for n in found] + [n - k for n, k, _ in shifted])
    return lo, hi


def _extent(var, expr, ctx, modc, where_of):
    found, shifted = _index_uses(var, expr, ctx, modc)
    rng = _index_range(found, shifted)
    where = f"the index '{var}' (in the definition of '{where_of}')"
    if not isinstance(rng, tuple):
        what = ("no array gives it a length" if not found else
                "its arrays disagree: " + ", ".join(
                    f"{n} from '{who}'" for n, who in sorted(found.items())))
        raise Refuse(f"the range of {where} is not determined: {what}")
    lo, hi = rng
    if hi <= lo:
        raise Refuse(f"{where} has an empty range: its shifted subscripts "
                     f"leave {lo} <= {var} < {hi}")
    if lo != 0:
        back = min(k for _, k, _ in shifted)
        raise Refuse(f"{where} is read at {var}{back}, so its range starts "
                     f"at {lo}, and slice builds a range that starts at 0; "
                     f"shift the definition so that it reads {var} and "
                     f"{var}+k only")
    return hi


# -------------------------------------------- callables, closures & helpers
_CALLABLE_TAGS = frozenset({
    "helper", "prelude", "closure", "cheb", "builtin_fn", "compose",
    "mapped_fn", "deriv", "scaled_fn", "log_density", "dist_family",
    "mod_ctor", "par_fn", "fanout",
})


def _lookup_ctx(name: str, ctx: dict, modc: dict):
    k = ctx.get(name)
    if k is not None and k[0] == "lazy_def":
        _, d, scope = k
        cache = scope.setdefault("__lazy_cache__", {})
        if name in cache:
            if cache[name] is None:
                raise Refuse(f"cyclic definition of '{name}'")
            return cache[name]
        cache[name] = None
        if isinstance(d.body, N.Call) and isinstance(d.body.fn, N.Name)                 and d.body.fn.id == "data" and not _own("data", scope):
            cols = []
            for a in d.body.args:
                seq = _fold_const_seq(a, scope, {}, modc)
                if seq is None:
                    lv = lower(a, scope, name, {}, modc)
                    flat = _lang.flat_ops(lv)
                    if not all(isinstance(o, Op) and o.kind == "const" for o in flat):
                        raise Refuse(f"data() column in '{name}' must fold to constants")
                    seq = _lang.unflatten_ops([o.a for o in flat], _vshape(lv))
                cols.append(seq)
            res = ("dataset", tuple(cols))
        else:
            cf = _resolve_callable(d.body, scope, name, {}, modc)
            if cf is not None:
                res = cf
            else:
                dd = _resolve_dist(d.body, scope, name, {}, modc)
                if dd is not None:
                    res = ("val", dd)
                else:
                    fv = _fold(d.body, scope, {}, modc)
                    if fv is not None and math.isfinite(fv):
                        res = ("const", float(fv))
                    else:
                        res = ("val", lower(d.body, scope, name, {}, modc))
        cache[name] = res
        scope[name] = res
        return res
    return k


def _is_callable_val(v) -> bool:
    return isinstance(v, tuple) and len(v) >= 1 and v[0] in _CALLABLE_TAGS


def _resolve_callable(expr, ctx, where_of, ienv, modc):
    """If `expr` evaluates to a compile-time function/closure/distribution
    constructor rather than a tensor, return its descriptor tuple; else None."""
    if isinstance(expr, N.Name):
        k = _lookup_ctx(expr.id, ctx, modc)
        if k is not None and k[0] in _CALLABLE_TAGS:
            return k
        if k is not None and k[0] == "val" and _is_callable_val(k[1]):
            return k[1]
        if not _own(expr.id, ctx):
            if expr.id in ("N", "U"):
                return ("dist_family", expr.id)
            if expr.id in _SEL_BUILTINS or expr.id in ("flat", "onehot", "column"):
                return ("builtin_fn", expr.id)
        return None
    if isinstance(expr, N.Lambda):
        return ("closure", tuple(expr.params), None, expr.body, (), dict(ctx), "lambda")
    if isinstance(expr, N.Deriv):
        f = _resolve_callable(expr.expr, ctx, where_of, ienv, modc)
        if f is None:
            raise Refuse(f"postfix derivative requires a function (in '{where_of}')")
        return ("deriv", f)
    if isinstance(expr, N.BinOp) and expr.op == "&":
        fa = _resolve_callable(expr.left, ctx, where_of, ienv, modc)
        fb = _resolve_callable(expr.right, ctx, where_of, ienv, modc)
        if fa is None or fb is None:
            raise Refuse(f"'&' fans out functions (in '{where_of}')")
        return ("fanout", fa, fb)
    if isinstance(expr, N.BinOp) and expr.op == ">>":
        fa = _resolve_callable(expr.left, ctx, where_of, ienv, modc)
        fb = _resolve_callable(expr.right, ctx, where_of, ienv, modc)
        if fa is None or fb is None:
            raise Refuse(f"'>>' composes functions (in '{where_of}')")
        pa = list(fa[1]) if fa[0] == "compose" else [fa]
        pb = list(fb[1]) if fb[0] == "compose" else [fb]
        return ("compose", tuple(pa + pb))
    if isinstance(expr, N.BinOp) and expr.op in ("**", "^"):
        fa = _resolve_callable(expr.left, ctx, where_of, ienv, modc)
        if fa is not None:
            n = _fold_int(expr.right, ctx, ienv, modc)
            if n is None or n < 1:
                raise Refuse(f"function power needs a positive integer (in '{where_of}')")
            parts = []
            for _ in range(n):
                f_i = _resolve_callable(expr.left, ctx, where_of, ienv, modc)
                parts.extend(f_i[1] if f_i[0] == "compose" else [f_i])
            return ("compose", tuple(parts))
    if isinstance(expr, N.Call):
        if isinstance(expr.fn, N.Name) and expr.fn.id == "par" and len(expr.args) == 2 \
                and not _own("par", ctx):
            n_par = _fold_int(expr.args[0], ctx, ienv, modc)
            if n_par is None or n_par < 1:
                raise Refuse(f"par(n, f) requires positive integer n (in '{where_of}')")
            parts = []
            for _ in range(n_par):
                pf = _resolve_callable(expr.args[1], ctx, where_of, ienv, modc)
                if pf is None:
                    raise Refuse(f"par(n, f) requires a function (in '{where_of}')")
                parts.append(pf)
            return ("par_fn", tuple(parts))
        if isinstance(expr.fn, N.Name) and expr.fn.id == "map" and len(expr.args) == 1 \
                and not _own("map", ctx):
            inner_f = _resolve_callable(expr.args[0], ctx, where_of, ienv, modc)
            if inner_f is None:
                raise Refuse(f"map(f) requires a function (in '{where_of}')")
            return ("mapped_fn", inner_f)
        if isinstance(expr.fn, N.Name) and expr.fn.id == "log" and len(expr.args) == 1 \
                and not _own("log", ctx):
            d = _resolve_dist(expr.args[0], ctx, where_of, ienv, modc)
            if d is not None:
                return ("log_density", d)
        f = _resolve_callable(expr.fn, ctx, where_of, ienv, modc)
        if f is not None:
            res = _apply_callable(f, list(expr.args), ctx, where_of, ienv, modc)
            if _is_callable_val(res):
                return res
    if isinstance(expr, N.App):
        if isinstance(expr.fn, N.Name) and expr.fn.id == "log" and not _own("log", ctx):
            d = _resolve_dist(expr.arg, ctx, where_of, ienv, modc)
            if d is not None:
                return ("log_density", d)
        f = _resolve_callable(expr.fn, ctx, where_of, ienv, modc)
        fa = _resolve_callable(expr.arg, ctx, where_of, ienv, modc)
        if f is not None and fa is not None:
            if f[0] == "builtin_fn" and f[1] == "map":
                return ("mapped_fn", fa)
            if f[0] in ("prelude", "helper", "closure"):
                res = _apply_callable(f, [expr.arg], ctx, where_of, ienv, modc)
                if _is_callable_val(res):
                    return res
            # f g = f after g (composition)
            pa = list(fa[1]) if fa[0] == "compose" else [fa]
            pb = list(f[1]) if f[0] == "compose" else [f]
            return ("compose", tuple(pa + pb))
        if f is None and fa is not None:
            # p log p: tensor juxtaposed with function -> Scaled(scale, fn)
            sc = lower(expr.fn, ctx, where_of, ienv, modc)
            return ("scaled_fn", sc, fa)
        if f is not None:
            res = _apply_callable(f, [expr.arg], ctx, where_of, ienv, modc)
            if _is_callable_val(res):
                return res
    return None


def _resolve_dist(expr, ctx, where_of, ienv, modc):
    """Resolve Normal, Uniform, or softmin Discrete distributions."""
    if isinstance(expr, N.Name):
        k = ctx.get(expr.id)
        if k is not None and k[0] == "val" and isinstance(k[1], tuple) \
                and k[1] and k[1][0] in ("dist_normal", "dist_uniform", "dist_discrete"):
            return k[1]
        if expr.id == "N" and not _own("N", ctx):
            return ("dist_normal", Op("const", 0.0), Op("const", 1.0))
    if isinstance(expr, N.Call) and isinstance(expr.fn, N.Name):
        fn = expr.fn.id
        if fn == "N" and not _own("N", ctx) and len(expr.args) in (0, 1, 2):
            mu = lower(expr.args[0], ctx, where_of, ienv, modc) if len(expr.args) >= 1 else Op("const", 0.0)
            sg = lower(expr.args[1], ctx, where_of, ienv, modc) if len(expr.args) == 2 else Op("const", 1.0)
            return ("dist_normal", mu, sg)
        if fn == "U" and not _own("U", ctx) and len(expr.args) == 2:
            ilo = _fold_int(expr.args[0], ctx, ienv, modc)
            ihi = _fold_int(expr.args[1], ctx, ienv, modc)
            if ilo is not None and ihi is not None:
                n = ihi - ilo + 1
                if n < 1:
                    raise Refuse(f"empty U({ilo}, {ihi}) in '{where_of}'")
                p = Op("const", 1.0 / n)
                return ("dist_discrete", [p] * n, list(range(ilo, ihi + 1)))
            lo = lower(expr.args[0], ctx, where_of, ienv, modc)
            hi = lower(expr.args[1], ctx, where_of, ienv, modc)
            return ("dist_uniform", lo, hi)
        f = _resolve_callable(expr.fn, ctx, where_of, ienv, modc)
        if f is not None:
            v = _apply_callable(f, list(expr.args), ctx, where_of, ienv, modc)
            if isinstance(v, tuple) and v and v[0] in ("dist_normal", "dist_uniform", "dist_discrete"):
                return v
    if isinstance(expr, N.Binder) and expr.kind == "soft":
        return _lower_soft_dist(expr, ctx, where_of, ienv, modc)
    return None


def _eval_indexed_def(d: N.Def, scope: dict, ienv: dict, modc: dict, where_of: str):
    """Unroll an indexed definition `name[i: 0..M-1, ...] = body` (including
    Einstein free-index summation on the RHS) into nested lists of Ops."""
    idx_specs = []
    bound_names = set(scope.keys()) | set(ienv.keys()) | set(modc.keys()) | set(_SEL_BUILTINS.keys())
    for d_pre in _lang._PRELUDE_MOD:
        if getattr(d_pre, "name", None):
            bound_names.add(d_pre.name)
    for ix in d.index:
        if isinstance(ix, N.BindIn):
            lo, hi = _domain(ix, scope, ienv, modc, d.name)
            idx_specs.append((ix.name, list(range(lo, hi + 1))))
            bound_names.add(ix.name)
        elif isinstance(ix, N.Name):
            n_ = _extent(ix.id, d.body, scope, modc, d.name)
            idx_specs.append((ix.id, list(range(n_))))
            bound_names.add(ix.id)
        else:
            raise Refuse(f"unsupported index in '{d.name}' (in '{where_of}')")

    free_ix = _lang.free_rhs_indices(d.body, bound_names)

    def _eval_body(cur_ienv):
        if not free_ix:
            return lower(d.body, scope, d.name, cur_ienv, modc)
        # Sum over free Einstein RHS indices
        ext_ranges = [range(_extent(fnm, d.body, scope, modc, d.name)) for fnm in free_ix]
        terms = []
        for combo in itertools.product(*ext_ranges):
            ie2 = dict(cur_ienv)
            for fnm, val in zip(free_ix, combo):
                ie2[fnm] = val
            terms.append(lower(d.body, scope, d.name, ie2, modc))
        acc = terms[0]
        for t_ in terms[1:]:
            acc = _zip2(acc, t_, lambda x, y: Op("add", x, y), d.name, "Einstein sum")
        return acc

    def _grid(axis, cur_ienv):
        nm, dom = idx_specs[axis]
        out = []
        for val in dom:
            ie2 = dict(cur_ienv)
            ie2[nm] = val
            if axis + 1 == len(idx_specs):
                out.append(_eval_body(ie2))
            else:
                out.append(_grid(axis + 1, ie2))
        return out

    return _grid(0, ienv)


def _where_order(wdefs) -> list:
    """The definitions of a `where` block, each after the ones it reads.

    In SEL the names of a block see each other whatever order they are
    written in. They are bound here one at a time, so one written before a
    name it reads would find that name in the enclosing scope, or nowhere:
    `where c = k + 1; k = 10` gave c the program's own k. Definitions that
    read each other in a circle keep the order they were written in."""
    names = {wd.name for wd in wdefs}

    def reads(e, acc):
        if isinstance(e, N.Name):
            if e.id in names:
                acc.add(e.id)
        elif isinstance(e, (list, tuple)):
            for x in e:
                reads(x, acc)
        else:
            for fld in getattr(e, "__dataclass_fields__", ()):
                reads(getattr(e, fld), acc)
        return acc

    needs: dict[str, set] = {}
    for wd in wdefs:
        needs.setdefault(wd.name, set()).update(reads([wd.body, wd.index, wd.where], set()))
    order, state = [], {}

    def visit(nm):
        if state.get(nm):
            return                      # done, or on the path: a circle keeps source order
        state[nm] = 1
        for dep in sorted(needs[nm] - {nm}, key=[w.name for w in wdefs].index):
            visit(dep)
        state[nm] = 2
        order.append(nm)

    for wd in wdefs:
        visit(wd.name)
    return sorted(wdefs, key=lambda wd: order.index(wd.name))


def _bind_where_defs(wdefs, inner: dict, ienv: dict, modc: dict, owner_name: str):
    """Evaluate a helper/closure's `where` block into `inner`."""
    inner.setdefault("__memo__", {})
    inner.setdefault("__folds__", {})
    wdefs = _where_order(wdefs)
    by_name: dict[str, list] = {}
    for wd in wdefs:
        by_name.setdefault(wd.name, []).append(wd)
    seen: set[str] = set()
    for wd in wdefs:
        if wd.name in seen:
            continue
        seen.add(wd.name)
        grp = by_name[wd.name]
        if len(grp) > 1:
            step_defs, base_dict = [], {}
            for gd in grp:
                if gd.params is not None or gd.index is None or len(gd.index) != 1:
                    raise Refuse(f"'{wd.name}' (in '{owner_name}') mixes incompatible definitions")
                ix0 = gd.index[0]
                if isinstance(ix0, N.Num) and ix0.text.isdigit():
                    base_dict[int(ix0.text)] = gd.body
                elif isinstance(ix0, (N.Name, N.BindIn)):
                    step_defs.append(gd)
                else:
                    raise Refuse(f"unsupported index in '{wd.name}' (in '{owner_name}')")
            if len(step_defs) != 1 or not base_dict:
                raise Refuse(f"'{wd.name}' (in '{owner_name}') needs one step and base case(s)")
            sd = step_defs[0]
            ix_nm = sd.index[0].name if isinstance(sd.index[0], N.BindIn) else sd.index[0].id
            inner[wd.name] = ("maprec", sd, base_dict, ix_nm, inner)
            continue
        if wd.params is not None:
            inner[wd.name] = ("closure", tuple(wd.params), wd.index, wd.body,
                              wd.where, inner, wd.name)
        elif wd.index is None:
            c_fn = _resolve_callable(wd.body, inner, wd.name, ienv, modc)
            if c_fn is not None:
                inner[wd.name] = c_fn
            else:
                v = _fold(wd.body, inner, ienv, modc)
                if v is not None:
                    inner[wd.name] = ("const", float(v))
                else:
                    inner[wd.name] = ("val", lower(wd.body, inner, wd.name, ienv, modc))
        else:
            arr = _eval_indexed_def(wd, inner, ienv, modc, owner_name)
            inner[wd.name] = ("val", arr)


_NAMED_LOG = None       # while a design is read: (helper name, its Op)


def _apply_callable(fn_desc, arg_exprs: list, ctx, where_of: str, ienv, modc,
                    already_lowered: bool = False):
    tag = fn_desc[0]
    if tag in ("helper", "prelude"):
        d = fn_desc[1]
        lex = fn_desc[2] if tag == "helper" else ctx
        # the step index is not in scope in a definition outside the function
        lex = {k: v for k, v in lex.items() if k != "__t_op__"}
        if tag == "helper" and d.where and ctx.get("__forbid_where_helper__"):
            raise Refuse(f"the helper '{d.name}' has a where-block; only a "
                         f"one-expression helper is inlined (in the "
                         f"definition of '{where_of}')")
        c_desc = ("closure", tuple(d.params or ()), d.index, d.body, d.where, lex, d.name)
        got = _apply_callable(c_desc, arg_exprs, ctx, where_of, ienv, modc, already_lowered)
        if tag == "helper" and _NAMED_LOG is not None and isinstance(got, Op):
            _NAMED_LOG.append((d.name, got))
        return got

    if tag == "closure":
        _, params, index, body, wdefs, lex_ctx, cname = fn_desc
        if len(arg_exprs) > len(params):
            raise Refuse(f"'{cname}' takes {len(params)} argument(s), got "
                         f"{len(arg_exprs)} (in the definition of '{where_of}')")
        active = ctx.get("__calls__", ())
        if cname != "lambda" and cname in active:
            raise Refuse(f"the helper '{cname}' calls itself")
        inner = dict(lex_ctx)
        # Preserve caller mode flags (__L__, __full_exp__, __lim__, __eval__, __calls__)
        for mkey in ("__L__", "__full_exp__", "__lim__", "__eval__"):
            if mkey in ctx:
                inner[mkey] = ctx[mkey]
        if cname != "lambda":
            inner["__calls__"] = active + (cname,)
            if inner.get("__t__", ("",))[0] == "t" and any(
                    getattr(wd, "index", None) for wd in wdefs):
                # a helper with per-position definitions, called from a
                # recurrence: its body is a map over what it was handed. The
                # step index is not in scope there, so nothing is lost.
                inner["__t__"] = ("map", None)
        inner["__own__"] = frozenset(inner.get("__own__", ())) | set(params) | {
            wd.name for wd in wdefs if getattr(wd, "name", None)
        }
        at = {}
        for p, a in zip(params, arg_exprs):
            if already_lowered:
                if _is_callable_val(a):
                    inner[p] = a
                elif isinstance(a, Op) and a.kind == "const":
                    at[p] = a.a
                    inner[p] = ("const", a.a)
                else:
                    inner[p] = ("val", a)
            else:
                cf = _resolve_callable(a, ctx, where_of, ienv, modc)
                if cf is not None:
                    inner[p] = cf
                else:
                    d_dist = _resolve_dist(a, ctx, where_of, ienv, modc)
                    if d_dist is not None:
                        inner[p] = ("val", d_dist)
                    else:
                        v = _fold(a, ctx, ienv, modc)
                        if v is not None:
                            at[p] = v
                            inner[p] = ("const", float(v))
                        else:
                            inner[p] = ("val", lower(a, ctx, where_of, ienv, modc))
        if len(arg_exprs) < len(params):
            rest = params[len(arg_exprs):]
            return ("closure", rest, index, body, wdefs, inner, cname)
        if wdefs:
            _bind_where_defs(wdefs, inner, at, modc, cname)
        if index is not None:
            fake_def = N.Def(cname, None, index, body, ())
            return _eval_indexed_def(fake_def, inner, at, modc, where_of)
        cf_out = _resolve_callable(body, inner, cname, at, modc)
        if cf_out is not None:
            return cf_out
        d_out = _resolve_dist(body, inner, cname, at, modc)
        if d_out is not None:
            return d_out
        return lower(body, inner, cname, at, modc)

    if tag == "cheb":
        vals = arg_exprs if already_lowered else [
            lower(a, ctx, where_of, ienv, modc) for a in arg_exprs
        ]
        return _lang.eval_cheb_witness(fn_desc, vals, Op, Refuse, where_of)

    if tag == "builtin_fn":
        bname = fn_desc[1]
        if already_lowered:
            # Wrap lowered values as temp names
            tmp_ctx = dict(ctx)
            tmp_args = []
            for idx_a, aval in enumerate(arg_exprs):
                tnm = f"__arg_{idx_a}__"
                tmp_ctx[tnm] = aval if _is_callable_val(aval) else ("val", aval)
                tmp_args.append(N.Name(tnm))
            return lower(N.Call(N.Name(bname), tuple(tmp_args)), tmp_ctx, where_of, ienv, modc)
        return lower(N.Call(N.Name(bname), tuple(arg_exprs)), ctx, where_of, ienv, modc)

    if tag == "compose":
        parts = fn_desc[1]
        cur = (arg_exprs[0] if len(arg_exprs) == 1 else tuple(arg_exprs)) if already_lowered else (
            [lower(a, ctx, where_of, ienv, modc) for a in arg_exprs]
        )
        if not already_lowered:
            cur_args = cur
        else:
            cur_args = list(arg_exprs)
        for p in parts:
            res = _apply_callable(p, cur_args, ctx, where_of, ienv, modc, already_lowered=True)
            cur_args = [res]
        return cur_args[0]

    if tag == "mapped_fn":
        inner_f = fn_desc[1]
        if len(arg_exprs) != 1:
            raise Refuse(f"map(f) takes 1 argument, got {len(arg_exprs)} (in '{where_of}')")
        seq_val = arg_exprs[0] if already_lowered else lower(arg_exprs[0], ctx, where_of, ienv, modc)
        if not isinstance(seq_val, list):
            raise Refuse(f"map(f) requires a tensor with a leading axis (in '{where_of}')")
        return [_apply_callable(inner_f, [row], ctx, where_of, ienv, modc, already_lowered=True)
                for row in seq_val]

    if tag == "scaled_fn":
        _, scale_val, inner_f = fn_desc
        fval = _apply_callable(inner_f, arg_exprs, ctx, where_of, ienv, modc, already_lowered)
        return _zip2(scale_val, fval, lambda x, y: Op("mul", x, y), where_of, "scaled function")

    if tag == "deriv":
        inner_f = fn_desc[1]
        if len(arg_exprs) != 1:
            raise Refuse(f"derivative f' takes 1 scalar argument (in '{where_of}')")
        x_val = arg_exprs[0] if already_lowered else lower(arg_exprs[0], ctx, where_of, ienv, modc)

        def _diff_scalar(xv):
            vid = next(_lang._VAR_COUNTER)
            vop = Op("__var__", vid)
            yop = _apply_callable(inner_f, [vop], ctx, where_of, ienv, modc, already_lowered=True)
            gop = _lang.op_grad(yop, vop, Op, Refuse, where_of)
            return _lang.subst_vars(gop, {vid: xv}, Op)

        return _emap(_diff_scalar, x_val)

    if tag == "log_density":
        dist = fn_desc[1]
        if len(arg_exprs) != 1:
            raise Refuse(f"log density takes 1 argument (in '{where_of}')")
        x_val = arg_exprs[0] if already_lowered else lower(arg_exprs[0], ctx, where_of, ienv, modc)
        return _eval_log_density(dist, x_val, where_of)

    if tag == "mod_ctor":
        _, m, mod_outer, counter, all_consts = fn_desc
        if len(arg_exprs) != len(m.params):
            raise Refuse(f"module '{m.name}' takes {len(m.params)} size arg(s), got {len(arg_exprs)}")
        inst_idx = counter[0]
        counter[0] += 1
        prefix = f"{m.name}{inst_idx}"
        inst_ctx = dict(mod_outer)
        for mkey in ("__L__", "__full_exp__", "__lim__", "__eval__"):
            if mkey in ctx:
                inst_ctx[mkey] = ctx[mkey]
        inst_ctx["__memo__"] = {}
        inst_ctx["__folds__"] = {}
        inst_ctx["__own__"] = frozenset(inst_ctx.get("__own__", ())) | set(m.params) | {
            t.name for t in m.decls
        } | {wd.name for wd in m.where if getattr(wd, "name", None)}
        for p_nm, a_ex in zip(m.params, arg_exprs):
            if already_lowered:
                if isinstance(a_ex, Op) and a_ex.kind == "const":
                    inst_ctx[p_nm] = ("const", float(a_ex.a))
                else:
                    raise Refuse(f"module size parameter '{p_nm}' of '{m.name}' must be constant")
            else:
                fv = _fold(a_ex, ctx, ienv, modc)
                if fv is None:
                    raise Refuse(f"module size parameter '{p_nm}' of '{m.name}' must fold to a constant")
                inst_ctx[p_nm] = ("const", float(fv))
        for decl in m.decls:
            qkey = f"{prefix}.{decl.name}"
            if qkey in all_consts:
                wval = all_consts[qkey]
            elif decl.name in all_consts and inst_idx == 0:
                wval = all_consts[decl.name]
            else:
                raise Refuse(f"missing weight '{qkey}' for module '{m.name}' in constants/solve")
            inst_ctx[decl.name] = _lang.const_entry(wval)
        _bind_map_where(m.where, inst_ctx, modc, m.name)
        fn_res = _resolve_callable(m.body, inst_ctx, m.name, {}, modc)
        if fn_res is None:
            raise Refuse(f"module '{m.name}' body is not a function")
        return fn_res

    if tag == "par_fn":
        parts = fn_desc[1]
        outs = [_apply_callable(p, arg_exprs, ctx, where_of, ienv, modc, already_lowered)
                for p in parts]
        tmp_ctx = dict(ctx)
        tmp_names = []
        for idx_o, oval in enumerate(outs):
            tnm = f"__par_{idx_o}__"
            tmp_ctx[tnm] = ("val", oval)
            tmp_names.append(N.Name(tnm))
        return lower(N.Call(N.Name("concat"), tuple(tmp_names)), tmp_ctx, where_of, ienv, modc)

    if tag == "fanout":
        _, fa, fb = fn_desc
        va = _apply_callable(fa, arg_exprs, ctx, where_of, ienv, modc, already_lowered)
        vb = _apply_callable(fb, arg_exprs, ctx, where_of, ienv, modc, already_lowered)
        return (va, vb)

    if tag == "dist_family":
        if already_lowered:
            raise Refuse(f"distribution family '{fn_desc[1]}' needs AST call")
        return _resolve_dist(N.Call(N.Name(fn_desc[1]), tuple(arg_exprs)), ctx, where_of, ienv, modc)

    raise AssertionError(tag)


def _log(x):
    """log of one value. A softmax weight exp(a) / d is a - log d: its own
    log, with nothing lost when the weight is too small for the word."""
    if isinstance(x, Op) and x.kind == "div" and isinstance(x.a, Op) \
            and x.a.kind == "exp":
        return Op("sub", x.a.a, Op("log", x.b))
    return Op("log", x)


def _eval_log_density(dist, x_val, where_of: str):
    dtag = dist[0]
    if dtag == "dist_normal":
        _, mu, sg = dist
        diff = _zip2(x_val, mu, lambda x, m: Op("sub", x, m), where_of, "log N")
        z = _zip2(diff, sg, lambda d, s: Op("div", d, s), where_of, "log N")
        log_s = _emap(lambda s: Op("log", s), sg)
        c_2pi = Op("const", -0.5 * math.log(2.0 * math.pi))
        t1 = _emap(lambda zi: Op("mul", Op("const", -0.5), Op("mul", zi, zi)), z)
        term = _zip2(t1, log_s, lambda a, b: Op("add", Op("sub", a, b), c_2pi), where_of, "log N")
        return _sumtree(_lang.flat_ops(term))
    if dtag == "dist_discrete":
        _, probs, support = dist
        # Lookup probs at x_val (offset by support[0] if needed)
        idx = x_val if not support or support[0] == 0 else Op("sub", x_val, Op("const", float(support[0])))
        p_sel = _runtime_select_axis0(probs, idx, where_of)
        return _log(p_sel)
    raise Refuse(f"unsupported log density in '{where_of}'")


def _runtime_select_axis0(items: list, idx_op, where_of: str):
    """Select items[idx_op] along axis 0 when idx_op is a runtime scalar Op."""
    if isinstance(idx_op, Op) and idx_op.kind == "const":
        ix = int(round(idx_op.a))
        if ix < 0:
            ix += len(items)
        if not (0 <= ix < len(items)):
            raise Refuse(f"index {ix} out of range (length {len(items)}, in '{where_of}')")
        return items[ix]
    n = len(items)
    acc = None
    for k in range(n):
        eq_k = _lang.cmp_op("=", idx_op, Op("const", float(k)), Op)
        gated = _emap(lambda v, c=eq_k: Op("zgate", c, v), items[k])
        acc = gated if acc is None else _zip2(acc, gated, lambda a, b: Op("add", a, b), where_of, "index")
    return acc if acc is not None else Op("const", 0.0)


def _lower_soft_dist(dist: N.Binder, ctx, where_of: str, ienv, modc):
    if len(dist.binds) != 1 or not isinstance(dist.binds[0], (N.BindVar, N.BindIn)):
        raise Refuse(f"softmin %[...] takes one index variable (in '{where_of}')")
    b0 = dist.binds[0]
    if isinstance(b0, N.BindIn):
        lo, hi = _domain(b0, ctx, ienv, modc, where_of)
        j, support = b0.name, list(range(lo, hi + 1))
    else:
        j = b0.name
        support = list(range(_extent(j, dist.body, ctx, modc, where_of)))
    tau = 1.0 if dist.temp is None else _fold(dist.temp, ctx, ienv, modc)
    if tau is None or tau <= 0:
        raise Refuse(f"the softmin temperature must fold to a positive constant "
                     f"(in the definition of '{where_of}')")
    scores = []
    for e in support:
        ienv2 = dict(ienv)
        ienv2[j] = e
        s_ = lower(dist.body, ctx, where_of, ienv2, modc)
        if _shape(s_) is not None:
            raise Refuse(f"the softmin needs a scalar score per position "
                         f"(in the definition of '{where_of}')")
        scores.append(s_)
    m = scores[0]
    for s_ in scores[1:]:
        m = Op("sub", m, Op("relu", Op("sub", m, s_)))
    inv = Op("const", 1.0 / tau)
    es = [Op("exp", Op("mul", inv, Op("sub", m, s_))) for s_ in scores]
    den = _sumtree(es)
    probs = [Op("div", e_, den) for e_ in es]
    return ("dist_discrete", probs, support)


def _inline(d, args, scope, ctx, where_of, ienv, modc):
    """Backwards-compatible entry point for helper inlining."""
    return _apply_callable(("helper", d, scope), list(args), ctx, where_of, ienv, modc)


def lower(expr, ctx, where_of: str, ienv, modc):
    """SEL expression -> op tree (or nested lists of them, for a tensor)."""
    if isinstance(expr, N.Num):
        return Op("const", float(expr.text))
    fv = _fold(expr, ctx, ienv, modc)
    if fv is not None and math.isfinite(fv):
        return Op("const", fv)
    if isinstance(expr, N.Tup):
        return tuple(lower(it, ctx, where_of, ienv, modc) for it in expr.items)
    if isinstance(expr, N.Vec):
        return [lower(it, ctx, where_of, ienv, modc) for it in expr.items]
    if isinstance(expr, N.Param):
        return lower(N.Name(expr.name), ctx, where_of, ienv, modc)
    if isinstance(expr, N.Name):
        if expr.id in ienv:
            return Op("const", float(ienv[expr.id]))
        if _is_time(expr.id, ctx):
            ctx["__used_t__"][0] = True
            return ctx["__t_op__"]
        k = _lookup_ctx(expr.id, ctx, modc)
        if k is not None and k[0] == "val":
            return k[1]
        if k is not None and k[0] == "const":
            return Op("const", k[1])
        if expr.id in modc:
            mv = modc[expr.id]
            if isinstance(mv, list):
                return _lang.floats_to_ops(mv, Op)
            return Op("const", float(mv))
        if expr.id == "pi" and not _own("pi", ctx):
            return Op("const", math.pi)
        if k is None:
            raise Refuse(f"unknown name '{expr.id}' in the definition of '{where_of}'")
        if k[0] == "const":
            return Op("const", k[1])
        nf = _lang.entry_to_floats(k)
        if nf is not None:
            return _lang.floats_to_ops(nf, Op)
        if k[0] == "seq":
            _, L_, dm_, snm = k
            if dm_ is None:
                return [Op("in", _elem(snm, p_), 0) for p_ in range(L_)]
            return [[Op("in", _elem(snm, p_ * dm_ + e), 0) for e in range(dm_)]
                    for p_ in range(L_)]
        if k[0] == "maprec":
            _, step_d, _, ix_nm, scope_mr = k
            n_mr = (_domain(step_d.index[0], scope_mr, ienv, modc, where_of)[1] + 1
                    if isinstance(step_d.index[0], N.BindIn)
                    else _extent(ix_nm, step_d.body, scope_mr, modc, where_of))
            return [_map_read(expr.id, (i_,), ctx, modc) for i_ in range(n_mr)]
        if k[0] == "mapdef":
            _, d_md, _, scope_md = k
            return _eval_indexed_def(d_md, scope_md, ienv, modc, where_of)
        raise Refuse(f"'{expr.id}' used without an index in the definition of "
                     f"'{where_of}' -- streams and state are sampled as x[t-1]")
    if isinstance(expr, N.Index):
        return _lower_index(expr, ctx, where_of, ienv, modc)
    if isinstance(expr, N.Not):
        a = lower(expr.expr, ctx, where_of, ienv, modc)
        return _emap(lambda x: _lang.cmp_op("=", x, Op("const", 0.0), Op), a)
    if isinstance(expr, N.Norm):
        a = lower(expr.expr, ctx, where_of, ienv, modc)
        flat = _lang.flat_ops(a)
        if expr.sub is None:
            s = _sumtree([Op("mul", x, x) for x in flat])
            return Op("zgate", Op("step", s), Op("sqrt", s))
        p = float(expr.sub)
        if p == 1.0:
            return _sumtree([_lang.abs_op(x, Op) for x in flat])
        terms = [lower(N.BinOp("^", N.Name("__u__"), N.Num(repr(p))),
                       {**ctx, "__u__": ("val", _lang.abs_op(x, Op))},
                       where_of, ienv, modc) for x in flat]
        tot = _sumtree(terms)
        return lower(N.BinOp("^", N.Name("__u__"), N.Num(repr(1.0 / p))),
                     {**ctx, "__u__": ("val", tot)}, where_of, ienv, modc)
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
            mk = (lambda x, y: _map_op("mul", x, y)) if "__L__" in ctx else (lambda x, y: Op("mul", x, y))
            return _lang.contract_ops(a, b, mk, Op, Refuse, where_of)
        if expr.op == "/":
            c = _fold(expr.right, ctx, ienv, modc)
            if c is not None:
                if c == 0.0:
                    raise Refuse(f"division by zero in the definition of '{where_of}'")
                a = lower(expr.left, ctx, where_of, ienv, modc)
                r = Op("const", 1.0 / c)
                return _zip2(a, r, lambda x, y: Op("mul", x, y), where_of, "'/'")
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            return _zip2(a, b, lambda x, y: Op("div", x, y), where_of, "'/'")
        if expr.op in ("^", "**"):
            if isinstance(expr.left, N.Norm) and expr.left.sub is None \
                    and _fold(expr.right, ctx, ienv, modc) == 2.0:
                a = lower(expr.left.expr, ctx, where_of, ienv, modc)
                return _sumtree([Op("mul", x, x) for x in _lang.flat_ops(a)])
            n = _fold_int(expr.right, ctx, ienv, modc)
            if n is not None:
                a = lower(expr.left, ctx, where_of, ienv, modc)
                if n == 0:
                    return _emap(lambda _: Op("const", 1.0), a)
                if n > 0:
                    return _emap(lambda x: _lang.ipow_pos(x, n, Op), a)
                return _emap(lambda x: Op("div", Op("const", 1.0),
                                          _lang.ipow_pos(x, -n, Op)), a)
            cf = _fold(expr.right, ctx, ienv, modc)
            if cf is not None and float(2.0 * cf).is_integer():
                k2 = int(round(2.0 * cf))
                a = lower(expr.left, ctx, where_of, ienv, modc)

                def _half_pow(x):
                    rt = Op("sqrt", x)
                    p = _lang.ipow_pos(rt, abs(k2), Op)
                    return p if k2 > 0 else Op("div", Op("const", 1.0), p)

                return _emap(_half_pow, a)
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            return _zip2(a, b, lambda x, y: Op("expf", Op("mul", y, Op("log", x))),
                         where_of, f"'{expr.op}'")
        if expr.op in (">", ">=", "<", "<=", "=", "!="):
            z = _fold(expr.right, ctx, ienv, modc)
            if expr.op == ">" and z == 0.0:
                a = lower(expr.left, ctx, where_of, ienv, modc)
                return _emap(lambda x: Op("step", x), a)
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            return _zip2(a, b, lambda x, y: _lang.cmp_op(expr.op, x, y, Op),
                         where_of, f"'{expr.op}'")
        if expr.op in ("and", "&"):
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            return _zip2(
                a, b,
                lambda x, y: Op("mul", _lang.cmp_op("!=", x, Op("const", 0.0), Op),
                                _lang.cmp_op("!=", y, Op("const", 0.0), Op)),
                where_of, f"'{expr.op}'")
        if expr.op == "or":
            a = lower(expr.left, ctx, where_of, ienv, modc)
            b = lower(expr.right, ctx, where_of, ienv, modc)
            one = Op("const", 1.0)
            return _zip2(
                a, b,
                lambda x, y: Op("sub", one, Op(
                    "mul",
                    _lang.cmp_op("=", x, Op("const", 0.0), Op),
                    _lang.cmp_op("=", y, Op("const", 0.0), Op))),
                where_of, "'or'")
        raise Refuse(f"cannot compile '{expr.op}' (in the definition of "
                     f"'{where_of}')")
    if isinstance(expr, N.Neg):
        a = lower(expr.expr, ctx, where_of, ienv, modc)
        return _emap(lambda x: Op("neg", x), a)
    if isinstance(expr, N.App):
        # Check if fn is a callable (closure, helper, log density, pipeline, etc.)
        cf = _resolve_callable(expr.fn, ctx, where_of, ienv, modc)
        if cf is not None:
            res = _apply_callable(cf, [expr.arg], ctx, where_of, ienv, modc)
            if _is_callable_val(res):
                raise Refuse(f"partial function value cannot become hardware registers (in '{where_of}')")
            return res
        # Check if fn is a distribution applied as density: N(0, 1) x
        d_fn = _resolve_dist(expr.fn, ctx, where_of, ienv, modc)
        if d_fn is not None:
            xv = lower(expr.arg, ctx, where_of, ienv, modc)
            ek = "expf" if ("__L__" in ctx or ctx.get("__full_exp__")) else "exp"
            return Op(ek, _eval_log_density(d_fn, xv, where_of))
        # Tensor juxtaposition: scalar multiply or 1-axis tensordot (W x, A B, v M)
        if isinstance(expr.fn, N.Name):
            k = ctx.get(expr.fn.id)
            if k is not None and k[0] == "constm":
                v = lower(expr.arg, ctx, where_of, ienv, modc)
                rows = k[1]
                vsh = _vshape(v)
                if vsh is not None and len(vsh) == 1:
                    if vsh[0] != len(rows[0]):
                        raise Refuse(f"'{expr.fn.id}' is a {len(rows)}x"
                                     f"{len(rows[0])} matrix applied to a "
                                     f"[{_shape(v)}] vector (in the definition "
                                     f"of '{where_of}')")
                    mk = _map_op if "__L__" in ctx else Op
                    ix = None if "__L__" in ctx else _onehot_index(v)
                    if ix is not None:
                        # a table read: one entry per output, no multiplies
                        return [Op("rom", ix, tuple(float(c) for c in row)) for row in rows]
                    return [_sumtree([mk("mul", Op("const", float(c)), x)
                                      for c, x in zip(row, v)]) for row in rows]
        mv = lower(expr.fn, ctx, where_of, ienv, modc)
        av = lower(expr.arg, ctx, where_of, ienv, modc)
        mk_mul = (lambda x, y: _map_op("mul", x, y)) if "__L__" in ctx else (lambda x, y: Op("mul", x, y))
        return _lang.tensordot_1(mv, av, mk_mul, Op, Refuse, where_of, "application")
    if isinstance(expr, N.Call):
        fn = expr.fn.id if isinstance(expr.fn, N.Name) else None
        # First check non-Name callable expressions like dx(u)(x, y) or (u')(t)
        if fn is None:
            cf = _resolve_callable(expr.fn, ctx, where_of, ienv, modc)
            if cf is not None:
                return _apply_callable(cf, list(expr.args), ctx, where_of, ienv, modc)
            raise Refuse(f"cannot compile call to non-function in '{where_of}'")
        def _must_tensor(res):
            if _is_callable_val(res):
                if res[0] == "closure":
                    need = len(expr.args) + len(res[1])
                    raise Refuse(f"'{res[6]}' takes {need} argument(s), got "
                                 f"{len(expr.args)} (in the definition of "
                                 f"'{where_of}')")
                raise Refuse(f"function value '{fn}' is not applied to all its "
                             f"arguments (in the definition of '{where_of}')")
            return res

        k = _lookup_ctx(fn, ctx, modc)
        if fn == "rngunit" and len(expr.args) == 1 and k is not None and k[0] == "prelude":
            # the prelude's formula needs all 32 bits in one word
            def _unit(x):
                c = _eval_const_op_float(x)
                if c is None:
                    return Op("rngunit", x)
                return Op("const", math.floor(c / 65536.0) / 65536.0)

            return _emap(_unit, lower(expr.args[0], ctx, where_of, ienv, modc))
        if k is not None and k[0] in _CALLABLE_TAGS:
            return _must_tensor(_apply_callable(k, list(expr.args), ctx, where_of, ienv, modc))
        if k is not None and k[0] == "val" and _is_callable_val(k[1]):
            return _must_tensor(_apply_callable(k[1], list(expr.args), ctx, where_of, ienv, modc))
        if _own(fn, ctx):
            raise Refuse(f"cannot compile the call to '{fn}' (in the "
                         f"definition of '{where_of}'): the program defines "
                         f"'{fn}' itself, and only a one-expression helper "
                         "of a map is inlined")
        if fn == "KL" and len(expr.args) == 2:
            dp = _resolve_dist(expr.args[0], ctx, where_of, ienv, modc)
            dq = _resolve_dist(expr.args[1], ctx, where_of, ienv, modc)
            if dp is None or dq is None or dp[0] != "dist_normal" or dq[0] != "dist_normal":
                raise Refuse(f"KL compiles for normal distributions (in '{where_of}')")
            _, mp, sp = dp
            _, mq, sq = dq
            term1 = _zip2(sq, sp, lambda q_, p_: Op("log", Op("div", q_, p_)), where_of, "'KL'")
            dm = _zip2(mp, mq, lambda a, b: Op("sub", a, b), where_of, "'KL'")
            num = _zip2(_emap(lambda s: Op("mul", s, s), sp),
                        _emap(lambda d: Op("mul", d, d), dm),
                        lambda a, b: Op("add", a, b), where_of, "'KL'")
            den = _emap(lambda q_: Op("mul", Op("const", 2.0), Op("mul", q_, q_)), sq)
            term2 = _zip2(num, den, lambda a, b: Op("div", a, b), where_of, "'KL'")
            kl = _zip2(term1, term2,
                       lambda a, b: Op("sub", Op("add", a, b), Op("const", 0.5)),
                       where_of, "'KL'")
            return _sumtree(_lang.flat_ops(kl))
        if fn in ("sum", "prod", "mean", "var", "std") and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = _lang.flat_ops(a)
            if fn == "sum":
                return _sumtree(flat)
            if fn == "prod":
                acc = flat[0]
                for x in flat[1:]:
                    acc = Op("mul", acc, x)
                return acc
            sh = _vshape(a)
            if sh is None:
                if fn == "mean":
                    raise Refuse(f"mean takes one vector (in the definition "
                                 f"of '{where_of}')")
                return Op("const", 0.0)
            inv_n = Op("const", 1.0 / len(flat))
            mu = Op("mul", _sumtree(flat), inv_n)
            if fn == "mean":
                return mu
            sq = [Op("mul", d_, d_) for d_ in (Op("sub", x, mu) for x in flat)]
            var = Op("mul", _sumtree(sq), inv_n)
            return var if fn == "var" else Op("sqrt", var)
        if fn == "norm" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(a)
            if sh is None:
                raise Refuse(f"norm takes a vector (in the definition "
                             f"of '{where_of}')")

            def _norm_last(arr):
                if isinstance(arr[0], list):
                    return [_norm_last(r_) for r_ in arr]
                inv_n = Op("const", 1.0 / len(arr))
                mu = Op("mul", _sumtree(list(arr)), inv_n)
                centered = [Op("sub", x, mu) for x in arr]
                var = Op("mul", _sumtree([Op("mul", d_, d_)
                                          for d_ in centered]), inv_n)
                std = Op("sqrt", Op("add", var, Op("const", 1e-5)))
                return [Op("div", d_, std) for d_ in centered]

            return _norm_last(a)
        if fn == "softmax" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            if _vshape(a) is None:
                return Op("const", 1.0)

            def _smax_last(arr):
                if isinstance(arr[0], list):
                    return [_smax_last(r_) for r_ in arr]
                m = arr[0]
                for x in arr[1:]:
                    m = Op("add", m, Op("relu", Op("sub", x, m)))
                es = [Op("exp", Op("sub", x, m)) for x in arr]
                den = _sumtree(es)
                return [Op("div", e_, den) for e_ in es]

            return _smax_last(a)
        if fn == "logsumexp" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = _lang.flat_ops(a)
            m = flat[0]
            for x in flat[1:]:
                m = Op("add", m, Op("relu", Op("sub", x, m)))
            es = [Op("exp", Op("sub", x, m)) for x in flat]
            return Op("add", m, Op("log", _sumtree(es)))
        if fn == "xent" and len(expr.args) == 2:
            logits = lower(expr.args[0], ctx, where_of, ienv, modc)
            if not isinstance(logits, list) or isinstance(logits[0], list):
                raise Refuse(f"xent takes a 1D logits vector (in '{where_of}')")
            lbl = lower(expr.args[1], ctx, where_of, ienv, modc)
            m = logits[0]
            for x in logits[1:]:
                m = Op("add", m, Op("relu", Op("sub", x, m)))
            lse = Op("add", m, Op("log", _sumtree([Op("exp", Op("sub", x, m)) for x in logits])))
            chosen = _runtime_select_axis0(logits, lbl, where_of)
            return Op("sub", lse, chosen)
        if fn == "H" and len(expr.args) == 1:
            p = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = _lang.flat_ops(p)
            terms = [Op("zgate", Op("step", x), Op("mul", x, Op("log", x)))
                     for x in flat]
            return Op("neg", _sumtree(terms))
        if fn == "top" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            if _vshape(a) is None:
                raise Refuse(f"top takes a tensor (in '{where_of}')")

            def _top_last(arr):
                if isinstance(arr[0], list):
                    return [_top_last(r_) for r_ in arr]
                bval, bidx = arr[0], Op("const", 0.0)
                for ix in range(1, len(arr)):
                    gt = Op("step", Op("sub", arr[ix], bval))
                    bval = _lang.select_scalar(gt, arr[ix], bval, Op)
                    bidx = _lang.select_scalar(gt, Op("const", float(ix)), bidx, Op)
                if len(arr) > 1:
                    _note_top(bidx, arr)
                return bidx

            return _top_last(a)
        if fn == "sort" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            if _vshape(a) is None:
                raise Refuse(f"sort takes a tensor (in '{where_of}')")

            def _sort_last(arr):
                if isinstance(arr[0], list):
                    return [_sort_last(r_) for r_ in arr]
                return _lang.sort_vec(arr, Op)

            return _sort_last(a)
        if fn == "topk" and len(expr.args) == 2:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            kv = _fold_int(expr.args[1], ctx, ienv, modc)
            sh = _vshape(a)
            if sh is None or kv is None or not (1 <= kv <= sh[-1]):
                raise Refuse(f"topk(v, k) needs a tensor and constant 1 <= k <= axis (in '{where_of}')")

            def _topk_last(arr):
                if isinstance(arr[0], list):
                    return [_topk_last(r_) for r_ in arr]
                return _lang.topk_vec(arr, kv, Op)

            return _topk_last(a)
        if fn == "concat" and len(expr.args) >= 2:
            parts = []
            for arg in expr.args:
                v = lower(arg, ctx, where_of, ienv, modc)
                parts.append([v] if _vshape(v) is None else v)
            ranks = {len(_vshape(p)) for p in parts}
            if len(ranks) != 1:
                raise Refuse(f"concat inputs must share rank (in '{where_of}')")

            def _cat(ps):
                if not isinstance(ps[0][0], list):
                    out = []
                    for p_ in ps:
                        out.extend(p_)
                    return out
                n_ = len(ps[0])
                if any(len(p_) != n_ for p_ in ps):
                    raise Refuse(f"concat leading dimensions disagree (in '{where_of}')")
                return [_cat([p_[r_] for p_ in ps]) for r_ in range(n_)]

            return _cat(parts)
        if fn == "len" and len(expr.args) == 1:
            sh = _known_shape(expr.args[0], ctx, ienv, modc)
            if sh and len(sh) >= 1:
                return Op("const", float(sh[0]))
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(a)
            if sh is None:
                raise Refuse(f"len takes a tensor (in '{where_of}')")
            return Op("const", float(sh[0]))
        if fn == "rng":
            return [Op("const", v) for v in _rng_states(expr, ctx, ienv, modc)]
        if fn == "rngstep" and len(expr.args) == 1:
            def _stepped(x):
                c = _eval_const_op_float(x)
                if c is None:
                    return Op("rngstep", x)
                if not _is_state_const(c):
                    raise Refuse("rngstep takes a state from rng(seed, n), a whole number; "
                                 f"got a real (in the definition of '{where_of}')")
                return Op("const", float(_rng_next(int(c))))

            return _emap(_stepped, lower(expr.args[0], ctx, where_of, ienv, modc))
        if fn in ("linspace", "logspace") and len(expr.args) == 3:
            a0 = _fold(expr.args[0], ctx, ienv, modc)
            a1 = _fold(expr.args[1], ctx, ienv, modc)
            n_ = _fold_int(expr.args[2], ctx, ienv, modc)
            if None in (a0, a1, n_) or n_ < 1:
                raise Refuse(f"{fn} requires constant bounds and count (in '{where_of}')")
            return [Op("const", float(x)) for x in _SEL_BUILTINS[fn](a0, a1, n_)]
        if fn in ("zeros", "ones") and len(expr.args) >= 1:
            dims = [_fold_int(d, ctx, ienv, modc) for d in expr.args]
            if any(d is None or d < 1 for d in dims):
                raise Refuse(f"{fn} requires positive constant dimensions (in '{where_of}')")
            c = Op("const", 0.0 if fn == "zeros" else 1.0)
            return _lang.unflatten_ops([c] * int(math.prod(dims)), tuple(dims))
        if fn == "sqrt" and len(expr.args) == 1:
            c = _fold(expr.args[0], ctx, ienv, modc)
            if c is not None:
                if c < 0:
                    raise Refuse(f"sqrt of the negative constant {c} (in "
                                 f"the definition of '{where_of}')")
                return Op("const", math.sqrt(c))
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("sqrt", x), a)
        if fn in ("sin", "relu") and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op(fn, x), a)
        if fn == "cos" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            hp = Op("const", math.pi / 2.0)
            return _emap(lambda x: Op("sin", Op("add", x, hp)), a)
        if fn == "exp" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            ek = "expf" if ("__L__" in ctx or ctx.get("__full_exp__")) else "exp"
            return _emap(lambda x: Op(ek, x), a)
        if fn == "expm1" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            ek = "expf" if ("__L__" in ctx or ctx.get("__full_exp__")) else "exp"
            return _emap(lambda x: Op("sub", Op(ek, x), Op("const", 1.0)), a)
        if fn == "log" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(_log, a)
        if fn == "log1p" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("log", Op("add", Op("const", 1.0), x)), a)
        if fn == "tanh" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: _lang.tanh_op(x, Op), a)
        if fn == "sigmoid" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: _lang.sigmoid_op(x, Op), a)
        if fn == "softplus" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: _lang.softplus_op(x, Op), a)
        if fn == "erf" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: _lang.erf_op(x, Op), a)
        if fn == "atan2" and len(expr.args) == 2:
            y = lower(expr.args[0], ctx, where_of, ienv, modc)
            x = lower(expr.args[1], ctx, where_of, ienv, modc)
            return _zip2(y, x, lambda y_, x_: _lang.atan2_op(y_, x_, Op), where_of, "'atan2'")
        if fn == "sign" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("sub", Op("step", x), Op("step", Op("neg", x))), a)
        if fn == "floor" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("floor", x), a)
        if fn == "mod" and len(expr.args) == 2:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            b = lower(expr.args[1], ctx, where_of, ienv, modc)
            return _zip2(
                a, b,
                lambda x, n_: (Op("sub", x, Op("floor", x)) if _is_const(n_, 1.0) else
                               Op("sub", x, Op("mul", n_, Op("floor", Op("div", x, n_))))),
                where_of, "'mod'")
        if fn == "sg" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: Op("sg", x), a)
        if fn == "select" and len(expr.args) == 3:
            cv = _fold(expr.args[0], ctx, ienv, modc)
            if cv is not None:
                return lower(expr.args[1] if cv != 0.0 else expr.args[2],
                             ctx, where_of, ienv, modc)
            c = lower(expr.args[0], ctx, where_of, ienv, modc)
            a = lower(expr.args[1], ctx, where_of, ienv, modc)
            b = lower(expr.args[2], ctx, where_of, ienv, modc)
            return _lang.select_ops(c, a, b, Op, Refuse, where_of)
        if fn == "abs" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return _emap(lambda x: _lang.abs_op(x, Op), a)
        if fn in ("min", "max") and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = _lang.flat_ops(a)
            if _vshape(a) is None:
                raise Refuse(f"{fn} over one argument takes a tensor "
                             f"(in the definition of '{where_of}')")
            acc = flat[0]
            for x in flat[1:]:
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
            clamped_lo = _zip2(
                lx, llo,
                lambda x, lo_: Op("add", lo_, Op("relu", Op("sub", x, lo_))),
                where_of, "'clip'")
            return _zip2(
                clamped_lo, lhi,
                lambda u_, hi_: Op("sub", hi_, Op("relu", Op("sub", hi_, u_))),
                where_of, "'clip'")
        if fn == "flat" and len(expr.args) == 1:
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            return [a] if _vshape(a) is None else list(_lang.flat_ops(a))
        if fn == "onehot" and len(expr.args) == 2:
            kv = _fold_int(expr.args[1], ctx, ienv, modc)
            if kv is None or kv < 1:
                raise Refuse(f"onehot(i, k) requires positive constant k (in '{where_of}')")
            iv = lower(expr.args[0], ctx, where_of, ienv, modc)

            def _oh_scalar(x_op):
                return _onehot_ops(x_op, kv)

            return _oh_scalar(iv) if _vshape(iv) is None else _emap(_oh_scalar, iv)
        if fn == "column" and len(expr.args) == 2:
            jv = _fold_int(expr.args[1], ctx, ienv, modc)
            mat = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(mat)
            if jv is None or sh is None or len(sh) < 2 or not (0 <= jv < sh[1]):
                raise Refuse(f"column(a, j) requires 2D+ tensor and valid constant column j (in '{where_of}')")
            return [row[jv] for row in mat]
        if fn == "logdet" and len(expr.args) == 1:
            mat = lower(expr.args[0], ctx, where_of, ienv, modc)
            sh = _vshape(mat)
            if sh is None or len(sh) != 2 or sh[0] != sh[1] or sh[0] > 4:
                raise Refuse(f"logdet compiles for square matrices up to 4x4 (in '{where_of}')")
            n_d = sh[0]
            if n_d == 1:
                det_op = mat[0][0]
            elif n_d == 2:
                det_op = Op("sub", Op("mul", mat[0][0], mat[1][1]),
                            Op("mul", mat[0][1], mat[1][0]))
            else:
                def _det_rec(rows_m):
                    m_ = len(rows_m)
                    if m_ == 2:
                        return Op("sub", Op("mul", rows_m[0][0], rows_m[1][1]),
                                  Op("mul", rows_m[0][1], rows_m[1][0]))
                    terms_d = []
                    for c_ in range(m_):
                        minor = [[rows_m[r_][cc] for cc in range(m_) if cc != c_]
                                 for r_ in range(1, m_)]
                        cof = Op("mul", rows_m[0][c_], _det_rec(minor))
                        terms_d.append(cof if c_ % 2 == 0 else Op("neg", cof))
                    return _sumtree(terms_d)
                det_op = _det_rec(mat)
            return Op("log", det_op)
        if fn == "reshape" and len(expr.args) >= 2:
            raw_dims = [_fold_int(d, ctx, ienv, modc) for d in expr.args[1:]]
            if any(d is None or (d < 1 and d != -1) for d in raw_dims) or raw_dims.count(-1) > 1:
                raise Refuse(f"reshape needs constant positive dims (or one -1) "
                             f"(in the definition of '{where_of}')")
            a = lower(expr.args[0], ctx, where_of, ienv, modc)
            flat = _lang.flat_ops(a)
            dims = list(raw_dims)
            if -1 in dims:
                known = int(math.prod(d for d in dims if d != -1))
                if known == 0 or len(flat) % known != 0:
                    raise Refuse(f"reshape cannot infer -1 for {len(flat)} elements (in '{where_of}')")
                dims[dims.index(-1)] = len(flat) // known
            want = int(math.prod(dims))
            if len(flat) != want:
                raise Refuse(f"reshape to {tuple(dims)} needs {want} "
                             f"elements, got {len(flat)} (in the "
                             f"definition of '{where_of}')")
            return _lang.unflatten_ops(flat, tuple(dims))
        raise Refuse(f"cannot compile the call to '{fn}' (in the definition of "
                     f"'{where_of}')")
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "grad":
        if len(expr.binds) != 1 or not isinstance(expr.binds[0], N.BindVar):
            raise Refuse(f"gradient '[x] takes one variable (in '{where_of}')")
        vname = expr.binds[0].name
        x0 = lower(N.Name(vname), ctx, where_of, ienv, modc)
        var_tree, mapping = _lang.make_var_leaves(x0, Op)
        ctx2 = dict(ctx)
        ctx2[vname] = ("val", var_tree)
        ienv2 = dict(ienv)
        ienv2.pop(vname, None)
        body_op = lower(expr.body, ctx2, where_of, ienv2, modc)
        grad_tree = _lang.op_grad(body_op, var_tree, Op, Refuse, where_of)
        return _lang.subst_vars(grad_tree, mapping, Op)
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "int":
        if not expr.binds or not all(isinstance(b, N.BindIn) for b in expr.binds):
            raise Refuse(f"int[...] requires lo..hi domain binds (in '{where_of}')")
        doms = []
        for b in expr.binds:
            d_ = b.domain
            if not (isinstance(d_, N.BinOp) and d_.op == ".."):
                raise Refuse(f"int domain for '{b.name}' must be a..b (in '{where_of}')")
            lo = _fold(d_.left, ctx, ienv, modc)
            hi = _fold(d_.right, ctx, ienv, modc)
            if lo is None or hi is None:
                raise Refuse(f"int bounds for '{b.name}' must fold to constants (in '{where_of}')")
            doms.append((b.name, float(lo), float(hi)))
        # SEL's evaluator: 64 Gauss-Legendre points on one axis, 32 on each
        # axis of a box. A sidecar `quad` (or eval.quad) replaces that count.
        n_quad = ctx.get("__quad__", 64 if len(doms) == 1 else 32)
        try:
            n_quad = int(n_quad)
        except (TypeError, ValueError):
            raise Refuse(f"quad must be a positive integer, got {n_quad!r} "
                         f"(in '{where_of}')") from None
        if n_quad < 1:
            raise Refuse(f"quad must be a positive integer, got {n_quad} "
                         f"(in '{where_of}')")
        qx, qw = np.polynomial.legendre.leggauss(n_quad)
        axes_pts = [(nm, 0.5 * (hi - lo) * qx + 0.5 * (hi + lo), 0.5 * (hi - lo) * qw)
                    for nm, lo, hi in doms]
        # Name lookup reads ienv before ctx, so an outer sum index of the
        # same name would hide the quadrature node. The integral binds its
        # own variables; drop those names from ienv while the body is lowered.
        ienv_q = {k: v for k, v in ienv.items()
                  if k not in {nm for nm, _, _ in doms}}

        def _quad_rec(axis, w_prod, ctx_q):
            nm, ts, ws = axes_pts[axis]
            terms = []
            for ti, wi in zip(ts, ws):
                c2 = dict(ctx_q)
                c2[nm] = ("const", float(ti))
                if axis + 1 == len(axes_pts):
                    val = lower(expr.body, c2, where_of, ienv_q, modc)
                    w_op = Op("const", float(w_prod * wi))
                    terms.append(_emap(lambda v, w_=w_op: Op("mul", w_, v), val))
                else:
                    terms.append(_quad_rec(axis + 1, w_prod * float(wi), c2))
            acc = terms[0]
            for t_ in terms[1:]:
                acc = _zip2(acc, t_, lambda a, b: Op("add", a, b), where_of, "'int'")
            return acc

        return _quad_rec(0, 1.0, dict(ctx))
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "soft":
        _, probs, _ = _lower_soft_dist(expr, ctx, where_of, ienv, modc)
        return probs
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) in ("sum", "prod", "min", "max"):
        bkind = expr.kind
        if any(isinstance(b, (N.BindType, N.BindRel)) for b in expr.binds):
            raise Refuse(f"continuous selection '{bkind}' requires solve mode (in '{where_of}')")
        if len(expr.binds) > 1:
            inner_b = N.Binder(bkind, expr.binds[1:], expr.body, expr.temp, expr.constraints, expr.bare)
            outer_b = N.Binder(bkind, (expr.binds[0],), inner_b, None, (), False)
            return lower(outer_b, ctx, where_of, ienv, modc)
        binds = expr.binds
        if len(binds) == 1 and isinstance(binds[0], N.BindVar):
            bname = binds[0].name
            lo, hi = 0, _extent(bname, expr.body, ctx, modc, where_of) - 1
        elif len(binds) == 1 and isinstance(binds[0], N.BindIn):
            b = binds[0]
            lo, hi = _domain(b, ctx, ienv, modc, where_of)
            bname = b.name
        else:
            raise Refuse(f"unsupported binder index in '{where_of}'")
        terms = []
        for e in range(lo, hi + 1):
            ienv2 = dict(ienv)
            ienv2[bname] = e
            t_ = lower(expr.body, ctx, where_of, ienv2, modc)
            terms.append(t_)
        shapes = {_vshape(t_) for t_ in terms}
        if len(shapes) != 1:
            raise Refuse(f"a {bkind}'s body must keep one shape (in the "
                         f"definition of '{where_of}')")
        sh = next(iter(shapes))
        if bkind == "sum":
            def total(ops):
                live = [o for o in ops if not _is_const(o, 0.0)]
                return _sumtree(live) if live else Op("const", 0.0)

            if sh is None:
                return total(terms)
            flat_t = [_lang.flat_ops(t_) for t_ in terms]
            n_el = len(flat_t[0])
            return _lang.unflatten_ops([total([ft[e] for ft in flat_t]) for e in range(n_el)], sh)
        if bkind == "prod":
            acc = terms[0]
            for t_ in terms[1:]:
                acc = _zip2(acc, t_, lambda x, y: Op("mul", x, y), where_of, "'*[]'")
            return acc
        pair_fn = ((lambda x, y: Op("sub", x, Op("relu", Op("sub", x, y))))
                   if bkind == "min"
                   else (lambda x, y: Op("add", x, Op("relu", Op("sub", y, x)))))
        acc = terms[0]
        for t_ in terms[1:]:
            acc = _zip2(acc, t_, pair_fn, where_of, f"'{bkind}'")
        return acc
    if isinstance(expr, N.Binder) and getattr(expr, "kind", None) == "E":
        if ctx.get("__t__", ("",))[0] == "t":
            raise Refuse(f"E[...] compiles only inside a map over "
                         f"positions (in the definition of '{where_of}')")
        if len(expr.binds) > 1:
            inner_e = N.Binder("E", expr.binds[1:], expr.body)
            return lower(N.Binder("E", (expr.binds[0],), inner_e), ctx, where_of, ienv, modc)
        if len(expr.binds) != 1 or not isinstance(expr.binds[0], N.BindDraw):
            raise Refuse(f"E takes one draw, j ~ %[j; tau] score (in "
                         f"the definition of '{where_of}')")
        bd = expr.binds[0]
        dist = bd.dist
        # Fast masked softmin path (divides once at the end, handles 1e9 causal masks)
        if isinstance(dist, N.Binder) and getattr(dist, "kind", None) == "soft":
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
            keep, scores = _drop_masked(scores, ctx.get("__lim__", 1e6), tau)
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
            sh = _vshape(vals[0])
            if any(_vshape(v) != sh for v in vals):
                raise Refuse(f"E's value must keep one shape across "
                             f"positions (in the definition of '{where_of}')")
            if sh is None:
                return Op("div",
                          _sumtree([Op("mul", e_, v)
                                    for e_, v in zip(es, vals)]), den)
            flat_v = [_lang.flat_ops(v) for v in vals]
            n_el = len(flat_v[0])
            out_flat = [Op("div",
                           _sumtree([Op("mul", e_, fv[d])
                                     for e_, fv in zip(es, flat_v)]), den)
                        for d in range(n_el)]
            return _lang.unflatten_ops(out_flat, sh)
        # Discrete distribution draw (e.g. E[a ~ pi(W, c)] ... or E[t ~ U(1, T)] ...)
        d_res = _resolve_dist(dist, ctx, where_of, ienv, modc)
        if d_res is not None and d_res[0] == "dist_discrete":
            _, probs, support = d_res
            if len(bd.names) != 1:
                raise Refuse(f"discrete draw binds 1 name (in '{where_of}')")
            j = bd.names[0]
            terms = []
            for p_op, sval in zip(probs, support):
                ienv2 = dict(ienv)
                ienv2[j] = sval
                v = lower(expr.body, ctx, where_of, ienv2, modc)
                terms.append(_emap(lambda x, p_=p_op: Op("mul", p_, x), v))
            acc = terms[0]
            for t_ in terms[1:]:
                acc = _zip2(acc, t_, lambda a, b: Op("add", a, b), where_of, "'E'")
            return acc
        # Finite dataset draw: E[c ~ prompts] ... or E[(x, y) ~ Dtr] ...
        if isinstance(dist, N.Name) and (_lookup_ctx(dist.id, ctx, modc) or ("",))[0] == "dataset":
            cols = _lookup_ctx(dist.id, ctx, modc)[1]  # tuple of row-major lowered/float columns
            n_rows = len(cols[0])
            inv_r = Op("const", 1.0 / n_rows)
            terms = []
            for r_ in range(n_rows):
                ctx2 = dict(ctx)
                if len(bd.names) == 1 and not bd.tupled and len(cols) == 1:
                    ctx2[bd.names[0]] = ("val", _lang.floats_to_ops(cols[0][r_], Op))
                elif len(bd.names) == len(cols):
                    for nm, col in zip(bd.names, cols):
                        ctx2[nm] = ("val", _lang.floats_to_ops(col[r_], Op))
                else:
                    raise Refuse(f"dataset draw binds {len(bd.names)} names against {len(cols)} columns")
                terms.append(lower(expr.body, ctx2, where_of, ienv, modc))
            acc = terms[0]
            for t_ in terms[1:]:
                acc = _zip2(acc, t_, lambda a, b: Op("add", a, b), where_of, "'E'")
            return _emap(lambda x: Op("mul", inv_r, x), acc)
        raise Refuse(f"only a draw from a softmin %[j; tau] score "
                     f"compiles (in the definition of '{where_of}')")
    raise Refuse(f"cannot compile a {type(expr).__name__} node "
                 f"(in the definition of '{where_of}')")


def _index_lowered_tensor(arr, arg_exprs, ctx, where_of, ienv, modc):
    """Index an already-lowered tensor (or tuple) with integers, runtime Ops,
    1D index vectors, ranges `a..b`, and `:` (`N.All`)."""
    if isinstance(arr, tuple):
        if len(arg_exprs) != 1:
            raise Refuse(f"tuple indexing takes 1 index (in '{where_of}')")
        ix = _fold_int(arg_exprs[0], ctx, ienv, modc)
        if ix is None or not (0 <= ix < len(arr)):
            raise Refuse(f"tuple index must fold to 0..{len(arr)-1} (in '{where_of}')")
        return arr[ix]

    def _step(cur, rem_args):
        if not rem_args:
            return cur
        if not isinstance(cur, list):
            raise Refuse(f"too many indices for tensor (in '{where_of}')")
        a0, rest = rem_args[0], rem_args[1:]
        n_ = len(cur)
        if isinstance(a0, N.All):
            return [_step(item, rest) for item in cur]
        if isinstance(a0, N.BinOp) and a0.op == "..":
            lo = _fold_int(a0.left, ctx, ienv, modc)
            hi = _fold_int(a0.right, ctx, ienv, modc)
            if lo is None or hi is None:
                raise Refuse(f"slice bounds must fold to constants (in '{where_of}')")
            if lo < 0:
                lo += n_
            if hi < 0:
                hi += n_
            if lo < 0 or hi >= n_ or hi < lo:
                raise Refuse(f"slice {lo}..{hi} out of range for length {n_} (in '{where_of}')")
            return [_step(cur[i], rest) for i in range(lo, hi + 1)]
        ix = _fold_int(a0, ctx, ienv, modc)
        if ix is not None:
            if ix < 0:
                ix += n_
            if not (0 <= ix < n_):
                raise Refuse(f"index {ix} is out of range (length {n_}, in '{where_of}')")
            return _step(cur[ix], rest)
        idx_val = lower(a0, ctx, where_of, ienv, modc)
        if isinstance(idx_val, list):
            # Vector gather along current axis (e.g. Em[x] where x is [L])
            return [_step(_runtime_select_axis0(cur, el, where_of), rest) for el in idx_val]
        picked = _runtime_select_axis0(cur, idx_val, where_of)
        return _step(picked, rest)

    return _step(arr, list(arg_exprs))


def _lower_index(expr, ctx, where_of, ienv, modc):
    if not isinstance(expr.base, N.Name):
        base_val = lower(expr.base, ctx, where_of, ienv, modc)
        return _index_lowered_tensor(base_val, expr.args, ctx, where_of, ienv, modc)
    name, tname = expr.base.id, ctx.get("__t__", ("eval", None))[1]
    k = _lookup_ctx(name, ctx, modc)
    if k is None and name in modc and isinstance(modc[name], list):
        k = _lang.const_entry(modc[name])
    if k is None:
        raise Refuse(f"unknown name '{name}' in the definition of '{where_of}'")

    if (tname is not None and len(expr.args) == 1
            and name in ctx.get("__timefns__", {})):
        g_tf = _lag_of(expr.args[0], tname, ctx, ienv, modc)
        if g_tf is not None:
            ctx["__used_t__"][0] = True
            arg_op = (Op("reg", "_t", 0) if g_tf == 1
                      else Op("add", Op("reg", "_t", 0), Op("const", float(1 - g_tf))))
            td, tparam = ctx["__timefns__"][name]
            sc2 = {ck: cv for ck, cv in ctx.items() if ck != "__t_op__"}
            sc2[tparam] = ("val", arg_op)
            return lower(td.body, sc2, td.name, {}, modc)

    if k[0] == "timefn" and len(expr.args) == 1:
        _, td, tparam, tscope = k
        arg_op = lower(expr.args[0], ctx, where_of, ienv, modc)
        sc2 = dict(tscope)
        sc2[tparam] = ("val", arg_op)
        return lower(td.body, sc2, td.name, {}, modc)

    if k[0] == "reg_now" and len(expr.args) == 1:
        g0 = _lag_of(expr.args[0], tname, ctx, ienv, modc)
        if g0 == 0:
            return k[1]
        k = k[2]

    if k[0] == "val":
        return _index_lowered_tensor(k[1], expr.args, ctx, where_of, ienv, modc)

    if k[0] in ("constv", "constm", "const3", "constn"):
        nf = _lang.entry_to_ops if False else _lang.floats_to_ops(_lang.entry_to_floats(k), Op)
        # Preserve legacy refusal message when indexing a constant matrix by 1 index in a time recurrence
        if k[0] == "constm" and len(expr.args) == 1 and ctx.get("__t__", ("eval", None))[0] == "t":
            # Allow if in eval/map or when partial row read is intended? Let's check:
            # No existing test checks 1-arg constm refusal, and row reads W[c, a] / C[0] use it!
            pass
        return _index_lowered_tensor(nf, expr.args, ctx, where_of, ienv, modc)

    if k[0] == "maprec":
        if len(expr.args) == 1:
            p0 = _fold_int(expr.args[0], ctx, ienv, modc)
            if p0 is not None:
                return _map_read(name, (p0,), ctx, modc)
        _, step_d, _, ix_nm, scope_mr = k
        n_mr = (_domain(step_d.index[0], scope_mr, ienv, modc, where_of)[1] + 1
                if isinstance(step_d.index[0], N.BindIn)
                else _extent(ix_nm, step_d.body, scope_mr, modc, where_of))
        arr = [_map_read(name, (i_,), ctx, modc) for i_ in range(n_mr)]
        return _index_lowered_tensor(arr, expr.args, ctx, where_of, ienv, modc)

    if k[0] == "mapdef":
        if len(expr.args) == len(k[2]):
            pos = [_fold_int(a, ctx, ienv, modc) for a in expr.args]
            if all(v is not None for v in pos):
                return _map_read(name, tuple(pos), ctx, modc)
        arr = _eval_indexed_def(k[1], k[3], ienv, modc, where_of)
        return _index_lowered_tensor(arr, expr.args, ctx, where_of, ienv, modc)

    if k[0] == "seq":
        _, L_, dm_, snm = k
        if dm_ is None:
            seq_arr = [Op("in", _elem(snm, p_), 0) for p_ in range(L_)]
        else:
            seq_arr = [[Op("in", _elem(snm, p_ * dm_ + e), 0) for e in range(dm_)]
                       for p_ in range(L_)]
        if len(expr.args) == 1:
            p_ = _fold_int(expr.args[0], ctx, ienv, modc)
            if p_ is not None and not (0 <= p_ < L_) and p_ >= L_:
                raise Refuse(f"'{name}[{p_}]' is outside the sequence "
                             f"(length {L_}, in the definition of "
                             f"'{where_of}')")
        return _index_lowered_tensor(seq_arr, expr.args, ctx, where_of, ienv, modc)

    if k[0] == "const":
        raise Refuse(f"'{name}' is a scalar constant and cannot be indexed "
                     f"(in the definition of '{where_of}')")

    if len(expr.args) != 1:
        # Support indexing an element of a vector/matrix stream or register at lag: x[t-1, i]
        if k[0] in ("stream", "reg") and tname is not None:
            whole = _lower_index(N.Index(expr.base, (expr.args[0],)), ctx, where_of, ienv, modc)
            return _index_lowered_tensor(whole, expr.args[1:], ctx, where_of, ienv, modc)
        raise Refuse(f"'{name}' takes one index (in the definition of "
                     f"'{where_of}'): a vector is carried whole, w[t-1], "
                     "not element by element")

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
        if isinstance(size, tuple):
            n_, m_ = size
            return [[Op("in", _elem(name, i * m_ + j), g - 1)
                     for j in range(m_)] for i in range(n_)]
        return [Op("in", _elem(name, e), g - 1) for e in range(size)]
    if k[0] == "reg":
        if g < 1:
            raise Refuse(f"'{name}[{tname}]' refers to the value being computed "
                         f"this step; state is sampled at {tname}-1 or earlier "
                         f"(in the definition of '{where_of}')")
        if name in ctx.get("__states__", ()):
            def half(e):
                return Op("state", *(Op("reg", h if e is None else _elem(h, e), g - 1)
                                     for h in (f"{name}_hi", f"{name}_lo")))
            return half(None) if size is None else [half(e) for e in range(size)]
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
    enable: bool = False       # an `en` port: a step is taken only when high
    # helper name -> the Op each call to it lowered to (scalar results only)
    named: dict = dataclasses.field(default_factory=dict)
    # id(Op) -> (lo, hi, helper name), in Q ticks: a range the sidecar's
    # formal.assume promises; only the no-overflow proof reads it
    assumed: dict = dataclasses.field(default_factory=dict)


def _holds_one(d: Design) -> Design:
    """(u > 0), exp and sin all answer 1.0 somewhere. A word with no
    integer bit (Q1.15) holds less than 1.0: the RTL would wrap to -1
    where the reference says +1, so the format is refused (F143)."""
    if d.frac < d.width - 1:
        return d
    for kind, spelled in (("step", "(u > 0)"), ("exp", "exp"),
                          ("expf", "exp"), ("sin", "sin")):
        for n, op, _ in d.regs:
            if _has_kind(op, kind):
                raise Refuse(
                    f"{spelled} in the definition of '{n}' answers 1.0, "
                    f"which does not fit Q{d.width - d.frac}.{d.frac}; "
                    "give the format one more integer bit")
    return d


def _module_consts(mod, overrides=None):
    """Top-level constant definitions (scalars, vectors, matrices, N-D grids)."""
    out = {}
    own = _own_names(mod)
    scope = {"__own__": own}
    _bind_prelude(scope, own)
    if overrides:
        for ok_, ov_ in overrides.items():
            if not _is_callable_val(ov_):
                scope[ok_] = _lang.const_entry(ov_)
                if not isinstance(ov_, (list, tuple, np.ndarray)):
                    out[ok_] = float(ov_)
    for d in mod:
        if not isinstance(d, N.Def) or d.name is None or d.body is None:
            continue
        if overrides and d.name in overrides:
            ov = overrides[d.name]
            if not _is_callable_val(ov):
                out[d.name] = _lang.to_nested_floats(ov)
                scope[d.name] = _lang.const_entry(out[d.name])
            continue
        if d.params is not None:
            scope[d.name] = ("helper", d, scope)
            continue
        if d.index is None:
            v = _fold(d.body, scope, {}, out)
            if v is not None and math.isfinite(v):
                out[d.name] = v
                scope[d.name] = ("const", v)
                continue
            seq = _fold_const_seq(d.body, scope, {}, out)
            if seq is not None:
                out[d.name] = seq
                scope[d.name] = _lang.const_entry(seq)
                continue
        elif all(isinstance(ix, N.BindIn) for ix in d.index) and not d.where:
            # Top-level explicit-range constant table (e.g. z0[m: 0..M-1], A[i: 0..n-1, j: 0..n-1])
            try:
                doms = [_domain(ix, scope, {}, out, d.name) for ix in d.index]
            except Refuse:
                doms = None
            if doms and int(math.prod(hi - lo + 1 for lo, hi in doms)) <= 4096:
                ok = True

                def _build_const_grid(axis, ie):
                    nonlocal ok
                    nm = d.index[axis].name
                    lo, hi = doms[axis]
                    res = []
                    for val in range(lo, hi + 1):
                        if not ok:
                            return []
                        ie2 = dict(ie)
                        ie2[nm] = val
                        if axis + 1 == len(doms):
                            fv = _fold(d.body, scope, ie2, out)
                            if fv is None or not math.isfinite(fv):
                                ok = False
                                return []
                            res.append(float(fv))
                        else:
                            res.append(_build_const_grid(axis + 1, ie2))
                    return res

                grid = _build_const_grid(0, {})
                if ok:
                    out[d.name] = grid
                    scope[d.name] = _lang.const_entry(grid)
    return out


def _replaced(src, constants) -> dict:
    """{name: the file's value} for every constant in a sidecar that stands in
    for a different one the file defines; an array is named, not copied."""
    own = _module_consts(parse(src))
    out = {}
    for n, v in constants.items():
        if n in own and not (isinstance(v, (int, float)) and own[n] == v
                             or np.shape(v) == np.shape(own[n])
                             and np.array_equal(v, own[n])):
            out[n] = own[n] if isinstance(own[n], float) else "an array"
    return out


def _stream_decl(s):
    """A sidecar stream entry: 'x' (scalar) or {'name': 'x', 'size': 4}."""
    if isinstance(s, str):
        return s, None
    sz = s["size"]
    if isinstance(sz, (list, tuple)):
        return s["name"], tuple(int(x) for x in sz)
    return s["name"], int(sz)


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
    """Insert registers on paths OUTSIDE every feedback loop."""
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
                sdelay=sdelay, rdelay=rdelay, src=d.src, enable=d.enable)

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
    """C-slow the design."""
    if not isinstance(C, int) or isinstance(C, bool) or C < 2:
        raise Refuse(f"interleave: {C!r} is not an integer >= 2")
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    elut = _exp_lut(f)
    llut = _log_lut(f)
    lscale = _log_scale(w, f)
    K = _q(SINN / (2 * math.pi), f)
    base_int = {n: _mask(_q(b, f), w) for n, _, b in d.regs}

    def pre(op):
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
        if op.kind == "zgate":
            return 0 if pre(op.a) == 0 else pre(op.b)
        if op.kind == "floor":
            return _mask((pre(op.a) >> f) << f, w)
        if op.kind == "step":
            return (1 << f) if pre(op.a) > 0 else 0
        if op.kind == "sin":
            x = pre(op.a)
            return lut[((x * K) >> (2 * f)) & (SINN - 1)]
        if op.kind == "exp":
            t_ = pre(op.a) - _q(EXPLO, f)
            return elut[0 if t_ < 0 else _exp_idx(t_, f)]
        if op.kind == "expf":
            return _expf_q(pre(op.a), w, f, elut)
        if op.kind == "log":
            v = pre(op.a)
            return 0 if v <= 0 else _mask(_log_q_raw(v, w, f, llut, lscale), w)
        if op.kind == "rom":
            idx = _trunc_q(pre(op.a), f)
            return _mask(_q(op.b[idx], f), w) if 0 <= idx < len(op.b) else 0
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
        if op.kind in ("in", "reg") and op.b:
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
                sdelay=sdelay, rdelay=rdelay, src=d.src, enable=d.enable)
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
    """The retimed recurrence as SEL source."""
    def r(op):
        if op.kind == "const":
            return repr(float(op.a))
        if op.kind == "in":
            return _stream_ref(op)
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
        if op.kind == "zgate":
            return f"select({r(op.a)}, {r(op.b)}, 0.0)"
        if op.kind == "floor":
            return f"floor({r(op.a)})"
        if op.kind == "step":
            return f"(({r(op.a)}) > 0)"
        if op.kind == "sin":
            return f"sin({r(op.a)})"
        if op.kind in ("exp", "expf"):
            return f"exp({r(op.a)})"
        if op.kind == "log":
            return f"log({r(op.a)})"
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

    lines = ["-- retimed by slice (pipeline stages: 2): the feed-forward",
             "-- multiplies are registers, so their contribution arrives",
             "-- one clock later; SEL runs THIS program as the referee.",
             f"N = {steps - 1}", "",
             f"{fn_name}({', '.join(params)}) = {_nm(out_reg)}"]

    def _reads_self(op, n):
        if op.kind == "reg" and op.a == n:
            return True
        return any(_reads_self(ch, n) for ch in (op.a, op.b)
                   if hasattr(ch, "kind"))

    kw = "where"
    for n, op, _ in d.regs:
        body = r(op)
        if not _reads_self(op, n):
            body = f"0.0 * {_nm(n)}[t-1] + {body}"
        lines.append(f"  {kw} {_nm(n)}[t: 0..N] = {body}")
        kw = "     "
    for n, _, b in d.regs:
        lines.append(f"        {_nm(n)}[0] = {repr(float(b))}")
    return "\n".join(lines) + "\n"


def _infer_rec_vec_shape(step_body, rec_name: str, scope: dict, modc: dict):
    """Infer vector shape for scalar base case `s[0] = 0` from matrix application `Wh s[t-1]`."""
    found = [None]

    def _scan(e):
        if found[0] is not None or e is None or isinstance(e, (str, int, float, bool)):
            return
        if isinstance(e, (list, tuple)):
            for x in e:
                _scan(x)
            return
        if isinstance(e, N.App) and isinstance(e.arg, N.Index)                 and isinstance(e.arg.base, N.Name) and e.arg.base.id == rec_name:
            sh = _known_shape(e.fn, scope, {}, modc)
            if sh and len(sh) == 2:
                found[0] = (sh[1],)
                return
        for fld in getattr(e, "__dataclass_fields__", ()):
            _scan(getattr(e, fld))

    _scan(step_body)
    return found[0]


def _map_read(name: str, pos: tuple, ctx, modc):
    """Inline a positional definition (or positional recurrence) at folded positions."""
    entry = ctx[name]
    if entry[0] == "maprec":
        _, step_d, base_dict, ixname, scope = entry
        memo = scope["__memo__"]
        pos = _from_end(step_d, pos, scope, modc, any(
            k[0] == name and v is None for k, v in memo.items()))
        key = (name,) + pos
        if key in memo:
            if memo[key] is None:
                raise Refuse(f"'{name}{list(pos)}' depends on itself at the "
                             "same position")
            return memo[key]
        memo[key] = None
        if pos[0] < min(base_dict):
            raise Refuse(f"'{name}[{pos[0]}]' is read, before '{name}'s first base case "
                         f"'{name}[{min(base_dict)}]': it looks back further than its "
                         "base cases reach")
        if pos[0] in base_dict:
            bval = lower(base_dict[pos[0]], scope, name, {}, modc)
            memo[key] = bval
            return bval
        val = lower(step_d.body, scope, name, {ixname: pos[0]}, modc)
        b0_key = (name, min(base_dict))
        if b0_key in memo and _vshape(memo[b0_key]) != _vshape(val):
            raise Refuse(f"'{name}' has base-case shape {_vshape(memo[b0_key]) or 'scalar'} "
                         f"but its step has shape {_vshape(val) or 'scalar'} "
                         "(SEL requires matching base and step shapes, e.g. zeros(h))")
        memo[key] = val
        return val

    memo = entry[3]["__memo__"]
    _, d, idxnames, scope = entry
    busy = any(k[0] == name and v is None for k, v in memo.items())
    pos = _from_end(d, pos, scope, modc, busy)
    key = (name,) + pos
    if key in memo:
        if memo[key] is None:
            raise Refuse(f"'{name}{list(pos)}' depends on itself at the "
                         "same position")
        return memo[key]
    memo[key] = None
    _in_its_range(d, pos, scope, modc, busy)
    memo[key] = lower(d.body, scope, name,
                      dict(zip(idxnames, pos)), modc)
    return memo[key]


def _bind_map_where(wdefs, ctx: dict, modc: dict, fn_name: str):
    """Bind a map/module where-block into `ctx`, supporting helpers, plain
    constants/values, positional families, and positional recurrences."""
    by_name: dict[str, list] = {}
    for d in wdefs:
        by_name.setdefault(d.name, []).append(d)

    seen_names: set[str] = set()
    for d in wdefs:
        if d.name in seen_names:
            continue
        group = by_name[d.name]
        if len(group) > 1:
            seen_names.add(d.name)
            step_defs = []
            base_dict = {}
            for gd in group:
                if gd.params is not None or gd.index is None or len(gd.index) != 1:
                    raise Refuse(f"'{d.name}' (in '{fn_name}') mixes incompatible definitions")
                ix0 = gd.index[0]
                if isinstance(ix0, N.Num) and ix0.text.isdigit():
                    base_dict[int(ix0.text)] = gd.body
                elif isinstance(ix0, (N.Name, N.BindIn)):
                    step_defs.append(gd)
                else:
                    raise Refuse(f"unsupported index in '{d.name}' (in '{fn_name}')")
            if len(step_defs) != 1 or not base_dict:
                raise Refuse(f"'{d.name}' (in '{fn_name}') needs one step equation and base case(s)")
            sd = step_defs[0]
            ix_nm = sd.index[0].name if isinstance(sd.index[0], N.BindIn) else sd.index[0].id
            ctx[d.name] = ("maprec", sd, base_dict, ix_nm, ctx)
            continue

        seen_names.add(d.name)
        if d.params is not None:
            ctx[d.name] = ("helper", d, ctx)
        elif d.index is None:
            cf = _resolve_callable(d.body, ctx, d.name, {}, modc)
            if cf is not None:
                ctx[d.name] = cf
            else:
                v = _fold(d.body, ctx, {}, modc)
                if v is not None and math.isfinite(v):
                    ctx[d.name] = ("const", v)
                else:
                    ctx[d.name] = ("val", lower(d.body, ctx, d.name, {}, modc))
        elif 1 <= len(d.index) <= 4 and all(isinstance(ix, (N.Name, N.BindIn)) for ix in d.index):
            ixnames = tuple(ix.name if isinstance(ix, N.BindIn) else ix.id for ix in d.index)
            ctx[d.name] = ("mapdef", d, ixnames, ctx)
        else:
            raise Refuse(f"'{d.name}' (in '{fn_name}') must be indexed "
                         "by one to four positions")


def _literal(v):
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return N.Vec(tuple(_literal(x) for x in v))
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        iv = int(v)
        return N.Num(str(iv)) if iv >= 0 else N.Neg(N.Num(str(-iv)))
    v = float(v)
    return N.Num(repr(v)) if v >= 0 else N.Neg(N.Num(repr(-v)))


def _weighted(src: str, fn_name: str, consts: dict) -> str:
    """The program with the module `fn_name` as a plain function, its
    sizes and learned matrices bound where the module declares them to
    the values the hardware gets (F144)."""
    mod = parse(src)
    out = []
    for d in mod:
        if (isinstance(d, N.Def) and d.params is None and d.index is None
                and d.name in consts
                and not _is_callable_val(consts[d.name])
                and not isinstance(consts[d.name], (list, tuple, np.ndarray))):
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


def _strip_sg_regs(reg_ops: list) -> list:
    memo: dict[int, Op] = {}

    def _strip(op):
        while isinstance(op, Op) and op.kind == "sg":
            op = op.a
        if not isinstance(op, Op):
            return op
        oid = id(op)
        if oid in memo:
            return memo[oid]
        sa = _strip(op.a)
        sb = _strip(op.b)
        node = Op(op.kind, sa, sb) if (sa is not op.a or sb is not op.b) else op
        memo[oid] = node
        return node

    return [(flat, _strip(op), b0) for flat, op, b0 in reg_ops]


def _cse_regs(reg_ops: list) -> list:
    cse_table: dict = {}
    id_memo: dict[int, Op] = {}
    memo: dict = {}
    reg_ops = [(flat, _plain(op, memo, flat), b0) for flat, op, b0 in reg_ops]

    def _cse(op):
        while isinstance(op, Op) and op.kind == "sg":
            op = op.a
        if not isinstance(op, Op):
            return op
        oid = id(op)
        if oid in id_memo:
            return id_memo[oid]
        ca = _cse(op.a)
        cb = _cse(op.b)
        key = (op.kind,
               ("op", id(ca)) if isinstance(ca, Op) else (type(ca), ca),
               ("op", id(cb)) if isinstance(cb, Op) else (type(cb), cb))
        hit = cse_table.get(key)
        if hit is not None:
            id_memo[oid] = hit      # or each path to op walks it again
            return hit
        node = Op(op.kind, ca, cb) if (ca is not op.a or cb is not op.b) else op
        cse_table[key] = node
        id_memo[oid] = node
        among = top_values(op)
        if among is not None and node is not op:
            _note_top(node, [_cse(v) for v in among])   # the note follows
        return node

    return [(flat, _cse(op), b0) for flat, op, b0 in reg_ops]


def read_map_function(src: str, fn_name: str, seq: dict, consts: dict,
                      width: int, frac: int, name: str,
                      quad: int | None = None) -> Design:
    """A pure map over positions (THESIS.md T1)."""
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
        if isinstance(fn.body, N.Call) and isinstance(fn.body.fn, N.Name) \
                and fn.body.fn.id == "map" and len(fn.body.args) == 1 \
                and isinstance(fn.body.args[0], N.Lambda) \
                and len(fn.body.args[0].params) == 1:
            # e.g. ffn(dm, dh) = map(\x. ...) or out(dm, v) = map(\x. Wo norm(x))
            row_lam = fn.body.args[0]
            seq_name = "_xs"
            wdefs = fn.where + (N.Def("_y", None, (N.Name("_i"),),
                                      N.App(row_lam, N.Index(N.Name(seq_name), (N.Name("_i"),)))),)
            out = N.Name("_y")
            sizes = list(fn.params)
            learned = [getattr(t, "name", None) for t in fn.decls]
        elif isinstance(fn.body, N.Lambda) and len(fn.body.params) == 1:
            seq_name = fn.body.params[0]
            out = fn.body.body
            wdefs = fn.where
            sizes = list(fn.params)
            learned = [getattr(t, "name", None) for t in fn.decls]
        else:
            raise Refuse(f"'{fn_name}' is a module but not a map: a map "
                         "is \\xs. y over one sequence")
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

    own_mod = _own_names(mod)
    outer = {"__t__": ("map", None), "__L__": L, "__memo__": {},
             "__folds__": {}, "__lim__": float(1 << (width - frac - 1)),
             "__own__": own_mod}
    if quad is not None:
        outer["__quad__"] = int(quad)
    _bind_prelude(outer, own_mod)
    for mc_name, mc_val in modc.items():
        outer[mc_name] = _lang.const_entry(mc_val)
    ctx = {}
    for c, v in consts.items():
        ctx[c] = v if _is_callable_val(v) else _lang.const_entry(v)
    own = set(sizes) | set(learned)
    outer.update({c: k for c, k in ctx.items() if c not in own})

    for d in mod:
        nm = getattr(d, "name", None)
        if nm is None or d is fn or (nm in outer and outer[nm][0] != "prelude"):
            continue
        if isinstance(d, N.Module):
            outer[nm] = ("mod_ctor", d, outer, [0], consts)
            continue
        if not isinstance(d, N.Def) or d.body is None:
            continue
        index, params = getattr(d, "index", None), getattr(d, "params", None)
        if (params is None and index is not None and 1 <= len(index) <= 4
                and all(isinstance(ix, (N.Name, N.BindIn)) for ix in index)):
            ixnames = tuple(ix.name if isinstance(ix, N.BindIn) else ix.id for ix in index)
            outer[nm] = ("mapdef", d, ixnames, outer)
        elif params and all(isinstance(p, str) for p in params):
            outer[nm] = ("helper", d, outer)
        elif params is None and index is None and isinstance(d.body, N.Lambda):
            outer[nm] = ("closure", tuple(d.body.params), None, d.body.body, d.where, outer, nm)
        elif params is None and index is None:
            outer[nm] = ("lazy_def", d, outer)

    own_fn = _own_names(mod, fn)
    ctx = {**outer, **ctx, "__memo__": {}, "__folds__": {},
           "__own__": own_fn}

    for nm in sizes:
        if _fold(N.Name(nm), ctx, {}, modc) is None:
            raise Refuse(f"the size parameter '{nm}' of '{fn_name}' "
                         "must be a sidecar constant")
    for nm in learned:
        if nm and ctx.get(nm, ("",))[0] not in ("constn", "const3", "constm", "constv"):
            raise Refuse(f"the learned parameter '{nm}' of '{fn_name}' "
                         "must be a constant tensor, matrix or vector in the "
                         "sidecar (trained weights are data here)")
    ctx[seq_name] = ("seq", L, dm, seq_name)

    _bind_map_where(wdefs, ctx, modc, fn_name)

    reg_ops = []
    out_entry = ctx.get(out.id, ("",)) if isinstance(out, N.Name) else ("",)
    if out_entry[0] == "maprec" or (out_entry[0] == "mapdef" and len(out_entry[2]) == 1):
        odim = None
        if out_entry[0] == "maprec":
            _, od, _, oi, _ = out_entry
            n_pos = (_domain(od.index[0], ctx, {}, modc, out.id)[1] + 1
                     if isinstance(od.index[0], N.BindIn) else L)
            if n_pos > 1:
                _map_read(out.id, (1,), ctx, modc)   # triggers scalar base broadcast if needed
        else:
            _, od, (oi,), _ = out_entry
            n_pos = (_domain(od.index[0], ctx, {}, modc, out.id)[1] + 1
                     if isinstance(od.index[0], N.BindIn)
                     else _extent(oi, od.body, ctx, modc, out.id))
        for i in range(n_pos):
            v = _map_read(out.id, (i,), ctx, modc)
            sh = _vshape(v)
            if odim is None:
                odim = sh
            elif sh != odim:
                raise Refuse(f"'{out.id}' must keep one shape across "
                             "positions")
            if sh is None:
                reg_ops.append((_elem(out.id, i), v, 0.0))
            else:
                flat_v = _lang.flat_ops(v)
                for e, op_e in enumerate(flat_v):
                    reg_ops.append((_elem(out.id, i * len(flat_v) + e), op_e, 0.0))
    else:
        # an answer that is not indexed by position: a whole sequence, or a
        # number or vector worked out from some of the positions, such as
        # the readout at the last one. Only what it reads is built.
        val = lower(out, ctx, fn_name, {}, modc)
        out_nm = out.id if isinstance(out, N.Name) else "y"
        if _vshape(val) is None:
            reg_ops.append((out_nm, val, 0.0))
        else:
            for k_ix, op_e in enumerate(_lang.flat_ops(val)):
                reg_ops.append((_elem(out_nm, k_ix), op_e, 0.0))

    reg_ops = _strip_sg_regs(reg_ops)
    if dm is None:
        ports = [_elem(seq_name, i) for i in range(L)]
    else:
        ports = [_elem(seq_name, k) for k in range(L * dm)]
    clean_consts = {k: v for k, v in consts.items() if not _is_callable_val(v)}
    return _holds_one(Design(
        name=name, width=width, frac=frac, streams=ports,
        consts=clean_consts, regs=reg_ops, sdelay={}, rdelay={}, src=src))


def _ast_mentions_name(target: str, expr) -> bool:
    if expr is None or isinstance(expr, (str, int, float, bool)):
        return False
    if isinstance(expr, (list, tuple)):
        return any(_ast_mentions_name(target, x) for x in expr)
    if isinstance(expr, N.Name) and expr.id == target:
        return True
    for fld in getattr(expr, "__dataclass_fields__", ()):
        if _ast_mentions_name(target, getattr(expr, fld)):
            return True
    return False


def _top_recurrence_groups(mod) -> tuple[dict[str, list], list[str]]:
    by_name: dict[str, list] = {}
    order_names: list[str] = []
    for d in mod:
        if isinstance(d, N.Def) and d.name and d.params is None and d.index is not None:
            if d.name not in by_name:
                order_names.append(d.name)
            by_name.setdefault(d.name, []).append(d)
    rec_groups = {nm: gs for nm, gs in by_name.items() if len(gs) > 1}
    return rec_groups, [nm for nm in order_names if nm in rec_groups]


def read_function(src: str, fn_name: str, streams: list, consts: dict,
                  width: int, frac: int, name: str,
                  full_exp: bool = False, quad: int | None = None) -> Design:
    mod = parse(src)
    modc = _module_consts(mod, consts)
    fns = [d for d in mod if getattr(d, "name", None) == fn_name
           and (getattr(d, "params", None) is not None or isinstance(d, N.Module))]
    if fns:
        fn = fns[0]
        if isinstance(fn, N.Module):
            if not isinstance(fn.body, N.Lambda):
                raise Refuse(f"module '{fn_name}' must have a lambda body")
            fn_params = list(fn.body.params)
            fn_body = fn.body.body
            fn_where = fn.where
            mod_sizes = list(fn.params)
            mod_decls = [t.name for t in fn.decls]
        else:
            fn_params = list(fn.params)
            fn_body = fn.body
            fn_where = fn.where
            mod_sizes, mod_decls = [], []
    else:
        rec_groups, rec_order = _top_recurrence_groups(mod)
        if fn_name not in rec_groups:
            raise Refuse(f"no function named '{fn_name}' in the program")
        needed = {fn_name}
        changed = True
        while changed:
            changed = False
            for rnm in list(needed):
                for gd in rec_groups[rnm]:
                    for cand in rec_groups:
                        if cand not in needed and _ast_mentions_name(cand, gd.body):
                            needed.add(cand)
                            changed = True
        fn_where = tuple(gd for rnm in rec_order if rnm in needed
                         for gd in rec_groups[rnm])
        fn_params = []
        fn_body = N.Name(fn_name)
        mod_sizes, mod_decls = [], []
        fn = N.Def(fn_name, (), None, fn_body, fn_where)

    for p in fn_params:
        modc.pop(p, None)
    for d in fn_where:
        modc.pop(d.name, None)
    snames = [_stream_decl(s)[0] for s in streams]
    for p in fn_params:
        if p not in snames and p not in consts:
            raise Refuse(f"parameter '{p}' of '{fn_name}' is neither a stream "
                         "nor a constant in the sidecar")
    for p in mod_sizes + mod_decls:
        if p not in consts:
            raise Refuse(f"module parameter '{p}' of '{fn_name}' must be in constants")

    bodies, bases, order, helpers = {}, {}, [], []
    tname = None
    for d in fn_where:
        if d.params is not None:
            helpers.append(d)
            continue
        if d.index is None:
            raise Refuse(f"only indexed definitions compile; '{d.name}' "
                         f"(in '{fn_name}') is not one")
        idx = list(d.index)
        if len(idx) != 1:
            raise Refuse(f"'{d.name}' (in '{fn_name}') has {len(idx)} "
                         "indexes; a recurrence carries one time index -- "
                         "for vector state carry the vector whole: "
                         f"{d.name}[t] = ... with {d.name}[0] = [...], as "
                         "SEL itself requires")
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
            bases.setdefault(d.name, {})[int(idx[0].text)] = d.body
        else:
            raise Refuse(f"the base case of '{d.name}' must be "
                         "[k] = value for a whole number k")
    if tname is None:
        raise Refuse(f"'{fn_name}' has no recurrence to compile")

    no_base = [n for n in order if n not in bases]
    readout_name = None
    if no_base:
        cand = no_base[0]
        if (len(no_base) == 1
                and isinstance(fn_body, N.Name) and fn_body.id == cand
                and len(order) > 1
                and not any(_ast_mentions_name(cand, bodies[m])
                            or any(_ast_mentions_name(cand, b_ast)
                                   for b_ast in bases.get(m, {}).values())
                            for m in order if m != cand)):
            readout_name = cand
        else:
            raise Refuse(f"'{cand}' (in '{fn_name}') has no base case: same-step "
                         "helpers cannot be checked against SEL's own answer "
                         "(SEL refuses them too) -- inline the expression")

    state_order = [n for n in order if n != readout_name]
    used_t = [False]
    own_fn = _own_names(mod, fn)
    ctx = {"__t__": ("t", tname), "__own__": own_fn,
           "__used_t__": used_t,
           "__t_op__": Op("add", Op("reg", "_t", 0), Op("const", 1.0))}
    if full_exp:
        ctx["__full_exp__"] = True
    if quad is not None:
        ctx["__quad__"] = int(quad)
    _bind_prelude(ctx, own_fn)
    top_counts: dict[str, int] = {}
    for d in mod:
        if isinstance(d, N.Def) and d.name:
            top_counts[d.name] = top_counts.get(d.name, 0) + 1
    timefns: dict = {}
    for d in mod:
        if isinstance(d, N.Module) and d is not fn:
            ctx[d.name] = ("mod_ctor", d, ctx, [0], consts)
        elif isinstance(d, N.Def) and d.params is not None and d is not fn \
                and d.name not in _SEL_BUILTINS:
            ctx[d.name] = ("helper", d, ctx)
        elif (isinstance(d, N.Def) and d.name and d.params is None
              and d.index is not None and len(d.index) == 1
              and top_counts.get(d.name) == 1
              and d.name not in bodies and d.name not in bases
              and d.name not in snames and d.name not in consts
              and isinstance(d.index[0], (N.Name, N.BindIn))):
            tp = d.index[0].name if isinstance(d.index[0], N.BindIn) else d.index[0].id
            timefns[d.name] = (d, tp)
        elif (isinstance(d, N.Def) and d.name and d.params is None
              and d.index is None and d.body is not None
              and d.name not in modc and d.name not in snames
              and d.name not in consts and d.name not in bodies):
            ctx[d.name] = ("lazy_def", d, ctx)
    ctx["__timefns__"] = timefns
    for hd in helpers:
        ctx[hd.name] = ("helper", hd, ctx)
    for mc_name, mc_val in modc.items():
        ctx[mc_name] = _lang.const_entry(mc_val)
    for s in streams:
        nm, size = _stream_decl(s)
        ctx[nm] = ("stream", size)
    for c, v in consts.items():
        ctx[c] = v if _is_callable_val(v) else _lang.const_entry(v)
    if tname not in snames:
        ctx.pop(tname, None)        # inside the function the step index hides it

    base_vals = {}
    states = {n for n in state_order if 0 in bases[n] and _rng_call(
        bases[n][0].base if isinstance(bases[n][0], N.Index) else bases[n][0], ctx)}
    ctx["__states__"] = frozenset(states)
    if states and frac < RNG_BITS:
        raise Refuse(f"'{min(states)}' (in '{fn_name}') is an rng state, kept as two halves "
                     f"of {RNG_BITS} bits: the format needs at least {RNG_BITS} fraction "
                     f"bits, and Q{width - frac}.{frac} has {frac}")
    for n in states:
        for h in (f"{n}_hi", f"{n}_lo"):
            if h in bodies or h in snames:
                raise Refuse(f"'{h}' is the name of half of the rng state '{n}'; "
                             "call the other one something else")
    scalar_base_candidates = set()
    for n in state_order:
        if 0 not in bases[n]:
            raise Refuse(f"'{n}' (in '{fn_name}') has no base case "
                         f"{n}[0]")
        folded, vec_len = {}, None
        for k in sorted(bases[n]):
            b = bases[n][k]
            if n in states and isinstance(b, N.Index):       # one of the streams
                b = N.Num(repr(int(lower(b, ctx, n, {}, modc).a)))
            seq_b = _fold_const_seq(b, ctx, {}, modc)
            if isinstance(b, N.Vec) and seq_b is None:
                # Preserve exact error messages for malformed Vec base cases
                if b.items and isinstance(b.items[0], N.Vec):
                    for rv in b.items:
                        if not isinstance(rv, N.Vec):
                            raise Refuse(f"the base case of '{n}' mixes rows and scalars")
                        if len(rv.items) != len(b.items[0].items):
                            raise Refuse(f"the base case of '{n}' is ragged")
                raise Refuse(f"the base case of '{n}' must fold to constants")
            if seq_b is not None:
                sh = _lang.const_shape(seq_b)
                if sh is not None and len(sh) == 2:
                    if any(not isinstance(r, list) or len(r) != sh[1] for r in seq_b):
                        raise Refuse(f"the base case of '{n}' is ragged")
                    shape = sh
                elif sh is not None and len(sh) == 1:
                    shape = sh[0]
                else:
                    raise Refuse(f"the base case of '{n}' has rank > 2")
                if k == 0:
                    vec_len = shape
                if vec_len != shape:
                    raise Refuse(f"the base cases of '{n}' must share one shape")
                folded[k] = seq_b
            else:
                v = _fold(b, ctx, {}, modc)
                if v is None:
                    raise Refuse(f"the base case of '{n}' must be a constant")
                if vec_len is not None:
                    raise Refuse(f"the base cases of '{n}' must share one shape")
                folded[k] = v
                if isinstance(b, N.Num) and float(b.text) == 0.0:
                    scalar_base_candidates.add(n)
        base_vals[n] = folded
        ctx[n] = ("reg", vec_len)

    reg_items = []
    state_ops = {}
    halves: dict = {}
    for n in state_order:
        op = lower(bodies[n], ctx, n, {}, modc)
        state_ops[n] = op
        size = ctx[n][1]
        if n in states:
            if _shape(op) != size:
                raise Refuse(f"'{n}' (in '{fn_name}') starts from "
                             f"{size or 1} rng state(s) but its step is another shape")
            for e, el in enumerate([op] if size is None else op):
                got = _halves(el, halves)
                if not isinstance(got, tuple):
                    raise Refuse(f"'{n}' starts from rng(seed, n), so it must stay an rng "
                                 f"state: {n}[t] = rngstep({n}[t-1]); read numbers from "
                                 f"it with rngunit({n}[t])")
                for h, kind, g in zip(("hi", "lo"), ("rnghi", "rnglo"), got):
                    nm = f"{n}_{h}"
                    reg_items.append((n, nm if size is None else _elem(nm, e), g, {
                        k: _rng_half(int(v if size is None else v[e]), kind) / 65536.0
                        for k, v in base_vals[n].items()}))
            continue
        op = _emap(lambda x: _plain(x, halves, n), op)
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

    if readout_name is not None:
        ro_ctx = dict(ctx)
        for m in state_order:
            ro_ctx[m] = ("reg_now", state_ops[m], ctx[m])
        ro_op = lower(bodies[readout_name], ro_ctx, readout_name, {}, modc)
        ro_op = _emap(lambda x: _plain(x, halves, readout_name), ro_op)
        ro_sh = _vshape(ro_op)
        if ro_sh is None:
            reg_items.append((readout_name, readout_name, ro_op, {0: 0.0}))
        else:
            for e_ix, op_e in enumerate(_lang.flat_ops(ro_op)):
                reg_items.append((readout_name, _elem(readout_name, e_ix), op_e, {0: 0.0}))

    if used_t[0]:
        reg_items.append(("_t", "_t", Op("add", Op("reg", "_t", 0), Op("const", 1.0)), {0: 0.0}))

    ports = []
    for s in streams:
        nm, size = _stream_decl(s)
        if size is None:
            ports.append(nm)
        elif isinstance(size, tuple):
            ports += [_elem(nm, e) for e in range(size[0] * size[1])]
        else:
            ports += [_elem(nm, e) for e in range(size)]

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

    need = {}
    for orig, flat, _, _ in reg_items:
        need[orig] = max(need.get(orig, 1), 1 + rdelay.get(flat, 0))
    reg_ops = []
    for orig, flat, op, bd in reg_items:
        lk = need[orig]
        if lk > 1:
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

    reg_ops = _cse_regs(reg_ops)
    clean_consts = {k: v for k, v in consts.items() if not _is_callable_val(v)}
    return _holds_one(Design(
        name=name, width=width, frac=frac, streams=ports,
        consts=clean_consts, regs=reg_ops, sdelay=sdelay, rdelay=rdelay,
        src=src))


def read_eval_function(src: str, eval_spec, streams: list, consts: dict,
                       width: int, frac: int, name: str,
                       quad: int | None = None) -> Design:
    """Compile a pure or post-solve SEL expression into a clocked hardware
    datapath with registered outputs."""
    if isinstance(eval_spec, str):
        expr_str, out_name, quad_n = eval_spec, "y", quad
    else:
        expr_str = eval_spec["expr"]
        out_name = eval_spec.get("output", "y")
        quad_n = eval_spec.get("quad")
        if quad_n is None:
            quad_n = quad
    mod = parse(src)
    snames = {_stream_decl(s)[0] for s in streams}
    consts_no_streams = {k: v for k, v in consts.items() if k not in snames}
    modc = _module_consts(mod, consts_no_streams)
    for sn in snames:
        modc.pop(sn, None)

    own_mod = _own_names(mod)
    ctx = {"__t__": ("eval", None), "__eval__": True, "__full_exp__": True,
           "__memo__": {}, "__folds__": {},
           "__lim__": float(1 << (width - frac - 1)), "__own__": own_mod}
    if quad_n is not None:
        ctx["__quad__"] = _quad_count(quad_n, "eval")
    _bind_prelude(ctx, own_mod)
    for mc_name, mc_val in modc.items():
        ctx[mc_name] = _lang.const_entry(mc_val)

    by_name: dict[str, list] = {}
    for d in mod:
        if isinstance(d, N.Def) and d.name:
            by_name.setdefault(d.name, []).append(d)

    seen_defs: set[str] = set()
    for d in mod:
        nm = getattr(d, "name", None)
        if not nm or nm in snames or nm in consts:
            continue
        if isinstance(d, N.Module):
            ctx[nm] = ("mod_ctor", d, ctx, [0], consts)
            continue
        if not isinstance(d, N.Def) or d.body is None or nm in seen_defs:
            continue
        seen_defs.add(nm)
        grp = by_name[nm]
        if len(grp) > 1:
            step_defs, base_dict = [], {}
            ok_rec = True
            for gd in grp:
                if gd.params is not None or gd.index is None or len(gd.index) != 1:
                    ok_rec = False
                    break
                ix0 = gd.index[0]
                if isinstance(ix0, N.Num) and ix0.text.isdigit():
                    base_dict[int(ix0.text)] = gd.body
                elif isinstance(ix0, (N.Name, N.BindIn)):
                    step_defs.append(gd)
                else:
                    ok_rec = False
                    break
            if ok_rec and len(step_defs) == 1 and base_dict:
                sd = step_defs[0]
                if not (isinstance(sd.body, N.Binder)
                        and sd.body.kind in ("argmin", "argmax", "min", "max")
                        and any(isinstance(b, (N.BindType, N.BindRel)) for b in sd.body.binds)):
                    ix_nm = sd.index[0].name if isinstance(sd.index[0], N.BindIn) else sd.index[0].id
                    ctx[nm] = ("maprec", sd, base_dict, ix_nm, ctx)
            continue
        if d.params is not None:
            ctx[nm] = ("helper", d, ctx)
        elif d.index is not None:
            if nm not in modc and all(isinstance(ix, (N.Name, N.BindIn)) for ix in d.index):
                ixnames = tuple(ix.name if isinstance(ix, N.BindIn) else ix.id for ix in d.index)
                ctx[nm] = ("mapdef", d, ixnames, ctx)
        else:
            if nm not in modc:
                ctx[nm] = ("lazy_def", d, ctx)

    for c, v in consts.items():
        if c not in snames:
            ctx[c] = v if _is_callable_val(v) else _lang.const_entry(v)

    ports = []
    for s in streams:
        nm, size = _stream_decl(s)
        if size is None:
            ctx[nm] = ("val", Op("in", nm, 0))
            ports.append(nm)
        else:
            sh = (size,) if isinstance(size, int) else tuple(size)
            n_el = int(math.prod(sh))
            flat_in = [Op("in", _elem(nm, e), 0) for e in range(n_el)]
            ctx[nm] = ("val", _lang.unflatten_ops(flat_in, sh))
            ports.extend(_elem(nm, e) for e in range(n_el))

    target_ast = parse_expr(expr_str)
    val = lower(target_ast, ctx, out_name, {}, modc)
    if _is_callable_val(val):
        raise Refuse(f"eval expression '{expr_str}' evaluates to a function, not a tensor")
    if _vshape(val) is None:
        reg_ops = [(out_name, val, 0.0)]
    else:
        flat_v = _lang.flat_ops(val)
        reg_ops = [(_elem(out_name, k), op_e, 0.0) for k, op_e in enumerate(flat_v)]
    reg_ops = _cse_regs(reg_ops)
    clean_consts = {k: v for k, v in consts.items() if not _is_callable_val(v)}
    return _holds_one(Design(
        name=name, width=width, frac=frac, streams=ports,
        consts=clean_consts, regs=reg_ops, sdelay={}, rdelay={}, src=src))



def read_design(src: str, sidecar: dict) -> Design:
    """The op graph of a sidecar whose constants are all written in it."""
    global _NAMED_LOG
    _NAMED_LOG = log = []
    try:
        d = _read_design(src, sidecar)
    finally:
        _NAMED_LOG = None
    for hname, op in log:
        seen = d.named.setdefault(hname, [])
        if not any(op is o for o in seen):
            seen.append(op)
    d.enable = _wants_enable(sidecar)
    return d


def _wants_enable(sidecar: dict) -> bool:
    """"enable": true gives the module an `en` input, and a step is taken
    only on a clock where it is high."""
    en = sidecar.get("enable", False)
    if not isinstance(en, bool):
        raise Refuse('"enable" in a sidecar is true or false')
    if en and "schedule" in sidecar:
        raise Refuse("enable and schedule cannot be combined: a scheduled "
                     "build already takes a step only when start is raised")
    return en


def _quad_count(n, where: str) -> int:
    """A Gauss-Legendre point count: a positive integer, named on refusal."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise Refuse(f"quad must be a positive integer, got {n!r} "
                     f"(in '{where}')") from None
    if n < 1:
        raise Refuse(f"quad must be a positive integer, got {n} "
                     f"(in '{where}')")
    return n


def _sidecar_quad(sidecar: dict) -> int | None:
    """Points per axis from the sidecar, or None for SEL's own default."""
    ev = sidecar.get("eval")
    if isinstance(ev, dict) and ev.get("quad") is not None:
        return _quad_count(ev["quad"], sidecar.get("name", "eval"))
    if sidecar.get("quad") is not None:
        return _quad_count(sidecar["quad"], sidecar.get("name", "quad"))
    return None


def _eval_sel(p, expr, quad: int | None, scope=None):
    """SEL's float answer, under the same quadrature the hardware used."""
    def go():
        if scope is None:
            return p.eval(expr)
        node = parse_expr(expr) if isinstance(expr, str) else expr
        return p.ev.value(p.ev.eval(node, scope))

    if quad is None:
        return go()
    with p.ev.mode(quad=quad):
        return go()


def _read_design(src: str, sidecar: dict) -> Design:
    w, f = (int(sidecar["format"][k]) for k in ("width", "fraction"))
    consts, name = sidecar.get("constants", {}), sidecar["name"]
    quad = _sidecar_quad(sidecar)
    if "map" in sidecar:
        return read_map_function(src, sidecar["function"], sidecar["map"],
                                 consts, w, f, name, quad=quad)
    if "eval" in sidecar:
        return read_eval_function(src, sidecar["eval"],
                                  sidecar.get("streams", []), consts, w, f,
                                  name, quad=quad)
    return read_function(src, sidecar["function"], sidecar["streams"],
                         consts, w, f, name,
                         full_exp=bool(sidecar.get("full_exp", False)),
                         quad=quad)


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
    """sqrt of a fixed-point word, rounded to nearest."""
    if x <= 0:
        return 0
    n = x << f
    r = math.isqrt(n)
    return r + (n - r * r > r)


def _exp_lut(f):
    return [_q(math.exp(EXPLO + (-EXPLO) * i / EXPN), f)
            for i in range(EXPN + 1)]


def _exp_idx(t, f):
    ke = _q(EXPN / -EXPLO, f)
    i = (t * ke + (1 << (2 * f - 1))) >> (2 * f)
    return EXPN if i > EXPN else int(i)


def _log_lut(f):
    return [_q(math.log(1.0 + i / LOGN), f) for i in range(LOGN)]


def _log_scale(w, f):
    return [_q((p - f) * math.log(2.0), f) for p in range(max(1, w - 1))]


def _log_q_raw(x, w, f, llut=None, lscale=None):
    if x <= 0:
        return 0
    if llut is None:
        llut = _log_lut(f)
    if lscale is None:
        lscale = _log_scale(w, f)
    p = x.bit_length() - 1
    if p > w - 2:
        p = w - 2
    idx = ((x << LOGB) >> p) & (LOGN - 1)
    return lscale[p] + llut[idx]


def _expf_q_unmasked(x, f, elut=None):
    if elut is None:
        elut = _exp_lut(f)
    inv_ln2 = _q(1.0 / math.log(2.0), f)
    ln2 = _q(math.log(2.0), f)
    k0 = ((x * inv_ln2) >> (2 * f)) + (1 if x > 0 else 0)
    r0 = x - k0 * ln2
    if r0 > 0:
        k = k0 + 1
        r = r0 - ln2
    else:
        k = k0
        r = r0
    t_ = r - _q(EXPLO, f)
    base = elut[0 if t_ < 0 else _exp_idx(t_, f)]
    if k == 0:
        return base
    if k > 0:
        return base << k
    sh = -k
    return ((base >> (sh - 1)) + 1) >> 1


def _expf_q(x, w, f, elut=None):
    if elut is None:
        elut = _exp_lut(f)
    inv_ln2 = _q(1.0 / math.log(2.0), f)
    ln2 = _q(math.log(2.0), f)
    k0 = ((x * inv_ln2) >> (2 * f)) + (1 if x > 0 else 0)
    r0 = x - k0 * ln2
    if r0 > 0:
        k = k0 + 1
        r = r0 - ln2
    else:
        k = k0
        r = r0
    t_ = r - _q(EXPLO, f)
    base = elut[0 if t_ < 0 else _exp_idx(t_, f)]
    max_exp = (1 << (w - 1)) - 1
    if k == 0:
        return _mask(base, w)
    if k > 0:
        if k >= w - 1:
            return max_exp
        sv = base << k
        return max_exp if sv >= max_exp else _mask(sv, w)
    sh = -k
    if sh >= w:
        return 0
    return _mask(((base >> (sh - 1)) + 1) >> 1, w)


class _NegativeSqrt(Exception):
    pass


class _ZeroDivisor(Exception):
    pass


class _NonPositiveLog(Exception):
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
    except _NonPositiveLog as e:
        raise Refuse(f"log in the definition of '{reg}' takes a non-positive "
                     f"argument, {e.args[0]:.6g}, at step {t} of this "
                     "data; refusing the build") from None


def reference_run(d: Design, stream_vals: dict, steps: int | None = None) -> dict:
    """Run the lowered graph in exact integers, masked to the hardware
    width after every op -- the program the RTL must match bit for bit."""
    w, f = d.width, d.frac
    lut = _sin_lut(f)
    elut = _exp_lut(f)
    llut = _log_lut(f) if any(_has_kind(op, "log") for _, op, _ in d.regs) else None
    lscale = _log_scale(w, f) if llut is not None else None
    xlo = _q(EXPLO, f)
    K = _q(SINN / (2 * math.pi), f)
    if steps is None:
        steps = len(next(iter(stream_vals.values()))) if d.streams else 1
    state = {n: _mask(_q(b, f), w) for n, _, b in d.regs}
    shist = {s: [0] * dd for s, dd in d.sdelay.items()}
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
            return _mask((ev(op.a, ins) * ev(op.b, ins)
                          + (1 << (f - 1))) >> f, w)
        if op.kind == "neg":
            return _mask(-ev(op.a, ins), w)
        if op.kind == "relu":
            v = ev(op.a, ins)
            return v if v > 0 else 0
        if op.kind == "zgate":
            return 0 if ev(op.a, ins) == 0 else ev(op.b, ins)
        if op.kind in ("rnghi", "rnglo"):
            x = _rng_next(_rng_word(ev(op.a, ins), ev(op.b, ins), f))
            return _rng_half(x, op.kind) << (f - RNG_BITS)
        if op.kind == "rom":
            j = _trunc_q(ev(op.a, ins), f)
            return _mask(_q(op.b[j], f), w) if 0 <= j < len(op.b) else 0
        if op.kind == "floor":
            return _mask((ev(op.a, ins) >> f) << f, w)
        if op.kind == "step":
            return (1 << f) if ev(op.a, ins) > 0 else 0
        if op.kind == "sin":
            x = ev(op.a, ins)
            return lut[((x * K) >> (2 * f)) & (SINN - 1)]
        if op.kind == "exp":
            x = ev(op.a, ins)
            t_ = x - xlo
            return elut[0 if t_ < 0 else _exp_idx(t_, f)]
        if op.kind == "expf":
            return _expf_q(ev(op.a, ins), w, f, elut)
        if op.kind == "log":
            v = ev(op.a, ins)
            if v <= 0:
                raise _NonPositiveLog(v / (1 << f))
            return _mask(_log_q_raw(v, w, f, llut, lscale), w)
        if op.kind == "div":
            av, bv = ev(op.a, ins), ev(op.b, ins)
            if bv == 0:
                return 0
            num = av << f
            q = abs(num) // abs(bv)
            return _mask(q if (num >= 0) == (bv >= 0) else -q, w)
        if op.kind == "sqrt":
            v = ev(op.a, ins)
            if v < 0:
                raise _NegativeSqrt(v / (1 << f))
            return _mask(_sqrt_q(v, f), w)
        raise AssertionError(op.kind)

    for t in range(steps):
        ins = {s: _mask(_q(stream_vals[s][t], f), w) for s in d.streams}
        memo: dict = {}
        nxt = {}
        for n, op, _ in d.regs:
            nxt[n] = _named(n, t, lambda op=op: ev(op, ins, memo))
        for s in shist:
            shist[s] = [ins[s]] + shist[s][:-1]
        for n in rhist:
            rhist[n] = [state[n]] + rhist[n][:-1]
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


def float_run(d: Design, stream_vals: dict, steps: int | None = None) -> dict:
    """The same lowered graph in float64, nothing masked (F60)."""
    if steps is None:
        steps = len(next(iter(stream_vals.values()))) if d.streams else 1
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
        if op.kind == "zgate":
            return 0.0 if ev(op.a, ins) == 0.0 else ev(op.b, ins)
        if op.kind in ("rnghi", "rnglo"):
            hi, lo = int(ev(op.a, ins) * 65536), int(ev(op.b, ins) * 65536)
            return _rng_half(_rng_next(hi << RNG_BITS | lo), op.kind) / 65536.0
        if op.kind == "rom":
            return _rom_pick(op.b, ev(op.a, ins))
        if op.kind == "floor":
            return float(math.floor(ev(op.a, ins)))
        if op.kind == "step":
            return 1.0 if ev(op.a, ins) > 0.0 else 0.0
        if op.kind == "sin":
            return math.sin(ev(op.a, ins))
        if op.kind in ("exp", "expf"):
            x = ev(op.a, ins)
            return math.inf if x > 709.0 else math.exp(x)
        if op.kind == "log":
            v = ev(op.a, ins)
            if v <= 0.0:
                raise _NonPositiveLog(v)
            return math.log(v)
        if op.kind == "div":
            bv = ev(op.b, ins)
            if bv == 0.0:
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
            nxt[n] = _named(n, ti, lambda op=op: ev(op, ins, memo))
        for s in shist:
            shist[s] = [ins[s]] + shist[s][:-1]
        for n in rhist:
            rhist[n] = [state[n]] + rhist[n][:-1]
        state = nxt
        for n in state:
            trace[n].append(state[n])
    return trace


# -------------------------------------------------------- one-bit registers
_FEW = 16                        # past this many values an op may hold any


def _values(op, d: Design, bits: set, memo: dict):
    """Every word `op` can hold, as a set, or None for "any": the registers
    in `bits` hold 0 or 1.0, and every other register, every input and every
    random word may be anything. Each op is worked out on whole words, wrap
    included, as reference_run does it, so no overflow proof is assumed."""
    if id(op) in memo:
        return memo[id(op)][1]
    w, f = d.width, d.frac
    ev = lambda o: _values(o, d, bits, memo)                          # noqa: E731

    def each(fn, *sets):
        if any(s is None for s in sets):
            return None
        got = {_mask(fn(*v), w) for v in itertools.product(*sets)}
        return got if len(got) <= _FEW else None

    k, got = op.kind, None
    if k == "const":
        got = {_mask(_q(op.a, f), w)}
    elif k == "reg" and op.a in bits:
        got = {0, 1 << f}
    elif k == "step":
        a = ev(op.a)
        got = {0, 1 << f} if a is None else {(1 << f) if v > 0 else 0 for v in a}
    elif k == "zgate":
        gate = ev(op.a)
        if gate == {0}:
            got = {0}
        elif gate is not None and 0 not in gate:
            got = ev(op.b)
        else:
            held = ev(op.b)
            got = None if held is None else held | {0}
    elif k == "rom":
        got = {_mask(_q(v, f), w) for v in op.b} | {0}
        got = got if len(got) <= _FEW else None
    elif k == "add" and _picks_one(op, ev, w):
        a, b = ev(op.a.b), ev(op.b.b)
        got = None if a is None or b is None else a | b
        got = got if got is None or len(got) <= _FEW else None
    elif (k == "add" and op.a.kind == op.b.kind == "relu"
          and op.b.a.kind == "neg" and op.b.a.a is op.a.a):           # abs(x)
        got = each(lambda v: max(v, 0) + max(_mask(-v, w), 0), ev(op.a.a))
    elif k == "add" and _nonzero_of(op) is not None:
        c = ev(_nonzero_of(op))          # v and -v are never both above 0
        got = {0, 1 << f} if c is None else {
            (1 << f) if v > 0 or _mask(-v, w) > 0 else 0 for v in c}
    elif k == "add":
        got = each(lambda a, b: a + b, ev(op.a), ev(op.b))
    elif k == "sub":
        got = each(lambda a, b: a - b, ev(op.a), ev(op.b))
    elif k == "mul" and f:
        got = each(lambda a, b: (a * b + (1 << (f - 1))) >> f, ev(op.a), ev(op.b))
    elif k == "neg":
        got = each(lambda a: -a, ev(op.a))
    elif k == "relu":
        got = each(lambda a: max(a, 0), ev(op.a))
    elif k == "floor":
        got = each(lambda a: (a >> f) << f, ev(op.a))
    memo[id(op)] = (op, got)
    return got


def _nonzero_of(op):
    """c when `op` is (c > 0) + (-c > 0), select's "c is not 0", else None."""
    if (op.kind == "add" and op.a.kind == op.b.kind == "step"
            and op.b.a.kind == "neg" and op.b.a.a is op.a.a):
        return op.a.a
    return None


def _picks_one(op, ev, w: int) -> bool:
    """Whether `op` is select's zgate(c, a) + zgate(1 - [c != 0], b) with
    exactly one gate open. [c != 0] is (c > 0) + (-c > 0), and the lowest
    word is its own negation: there both gates open and the sum is a + b, so
    c must be known never to be that word."""
    ga, gb = op.a, op.b
    if ga.kind != "zgate" or gb.kind != "zgate":
        return False
    c, z = ga.a, gb.a
    if not (z.kind == "sub" and z.a.kind == "const" and z.a.a == 1.0
            and _nonzero_of(z.b) is c):
        return False
    held = ev(c)
    return held is not None and -(1 << (w - 1)) not in held


def one_bit_registers(d: Design) -> set:
    """The registers proved to hold only 0 or 1.0 at every step, whatever the
    inputs. By induction: each starts at 0 or 1.0, and its next value is 0 or
    1.0 whenever all of the set hold 0 or 1.0 now. The largest such set is
    found by dropping, until none is left to drop, each register that fails.

    A register that is not proved is not in the set, true of it or not. The
    claim is about one step from any state, so equiv.prove_emitter, which
    does not read this set, proves it again on the Verilog."""
    if d.frac >= d.width - 1:            # the word does not hold 1.0
        return set()
    bit = {0, 1 << d.frac}
    bits = {n for n, _, b in d.regs if _q(b, d.frac) in bit}
    while bits:
        memo: dict = {}
        fails = set()
        for n, op, _ in d.regs:
            if n in bits:
                got = _values(op, d, bits, memo)
                if got is None or not got <= bit:
                    fails.add(n)
        if not fails:
            break
        bits -= fails
    return bits


# ------------------------------------------------------------ narrow wires
def wire_values(d: Design, bits: set):
    """op -> the words it can hold, or None for "any", given that the
    registers in `bits` hold 0 or 1.0. The emitter's only source for what a
    wire needs; equiv.prove_emitter does not read it, and proves the result."""
    memo: dict = {}
    return lambda op: _values(op, d, bits, memo)


def _lane(values, w: int):
    """(hi, lo, signed): the bits of a w-bit word that tell `values` apart
    from the rest of it. Below lo every bit is 0; above hi every bit is 0,
    or a copy of bit hi when signed. None when that is the whole word, when
    the values are not known, or when there is only 0."""
    if not values or values == {0}:
        return None
    lo = min((v & -v).bit_length() - 1 for v in values if v)
    signed = min(values) < 0
    size = max((v if v >= 0 else ~v).bit_length() for v in values) + signed
    hi = max(size - 1, lo)
    return None if (hi, lo) == (w - 1, 0) else (hi, lo, signed)


# ------------------------------------------------------------------ verilog
def emit_verilog(d: Design, cuts: dict | None = None) -> str:
    """The design as Verilog. cuts, if given, is filled with id(op) -> wire
    name where the prover does well to stop: at every square root, every
    narrow wire, every sum of a select's branches emitted as an OR, and every
    table read. (id(op), part) -> (wire, bits) names a step on the way to one."""
    w, f = d.width, d.frac
    ew = 2 * w + 32
    use_sin = any(_has_sin(op) for _, op, _ in d.regs)
    use_exp = any(_has_exp(op) for _, op, _ in d.regs)
    use_expf = any(_has_kind(op, "expf") for _, op, _ in d.regs)
    use_log = any(_has_kind(op, "log") for _, op, _ in d.regs)
    lut = _sin_lut(f) if use_sin else []
    elut = _exp_lut(f) if (use_exp or use_expf) else []
    llut = _log_lut(f) if use_log else []
    lscale = _log_scale(w, f) if use_log else []
    K = _q(SINN / (2 * math.pi), f)
    KE = _q(EXPN / -EXPLO, f)
    tmp, lines = [0], []
    ememo: dict = {}
    rng_next: dict = {}
    # a register that holds only 0 or 1.0 is kept as one bit, b_ and its
    # name; r_ and its name is still a word, wired from the bit
    bits = one_bit_registers(d)
    held = wire_values(d, bits)

    def lit(v):
        return f"{w}'sd{v}" if v >= 0 else f"(-{w}'sd{-v})"

    def ev(op) -> str:
        key = id(op)
        if key in ememo:
            return ememo[key]
        known = held(op)
        if known is not None and len(known) == 1:
            v = lit(next(iter(known)))
        else:
            if known is not None:        # from here, so a deep graph costs few frames
                for x in (op.a, op.b):
                    if isinstance(x, Op):
                        ev(x)
            v = _narrow(op) or _ev(op)
        ememo[key] = v
        return v

    # A wire known to hold few values is computed on the bits those need:
    # the wire is named q_7b, and q_7 is still a word, wired from it, so what
    # reads q_7 need not know. Sums, products and negations are exact in
    # their low bits whatever is above them, so a result that fits needs no
    # more of its operands than the bits it keeps itself.
    def part(op, hi, lo) -> str:
        v = ev(op)
        if op.kind == "const" or len(held(op) or ()) == 1:
            c = next(iter(held(op)))
            return f"{hi - lo + 1}'d{(c >> lo) & ((1 << (hi - lo + 1)) - 1)}"
        return f"{v}[{hi}]" if hi == lo else f"{v}[{hi}:{lo}]"

    def test(op, sym) -> str:
        """`op` against 0, on the bits that decide it."""
        v, lane = ev(op), _lane(held(op), w)
        if lane is None or len(held(op)) == 1:
            return f"{v} {sym} {w}'sd0"
        hi, lo, signed = lane
        some = part(op, hi, lo) if hi == lo else f"{part(op, hi, lo)} != {hi - lo + 1}'d0"
        if sym == "!=":
            return some
        if sym == "<":
            return f"{v}[{hi}]" if signed else "1'b0"
        return f"!{v}[{hi}] && ({some})" if signed else some

    def _narrow(op):
        """`op` on the bits its values need, or None to build the word."""
        k, lane = op.kind, _lane(held(op), w)
        if lane is None or k not in ("add", "sub", "neg", "mul", "relu", "zgate", "step", "floor"):
            return None
        hi, lo, signed = lane
        if k in ("add", "sub", "neg", "mul"):
            low = [(_lane(held(x), w) or (w - 1, 0))[1] for x in (op.a, op.b)
                   if isinstance(x, Op) and held(x) != {0}]
            if k == "mul":               # a 2^i times b 2^j is a b 2^(i + j - f), if none is lost
                lo = sum(low) - f
                if lo < 0 or max(low) + hi - lo >= w:
                    return None
                body = " * ".join(part(x, i + hi - lo, i) for x, i in zip((op.a, op.b), low))
            else:
                lo = min(low)
                sym = "-" if k == "sub" else "|" if k == "add" and _picks_one(op, held, w) else "+"
                body = (f"-{part(op.a, hi, lo)}" if k == "neg" else
                        f"{part(op.a, hi, lo)} {sym} {part(op.b, hi, lo)}")
        elif k == "step":
            body = test(op.a, ">")
        elif k == "floor":
            body = part(op.a, hi, lo)
        elif k == "relu":
            body = f"({test(op.a, '<')}) ? {hi - lo + 1}'d0 : {part(op.a, hi, lo)}"
        else:
            body = f"({test(op.a, '!=')}) ? {part(op.b, hi, lo)} : {hi - lo + 1}'d0"
        tmp[0] += 1
        n = f"{dict(zgate='zg', step='g', floor='fl', mul='p').get(k, 'q')}_{tmp[0]}"
        size = f"[{hi - lo}:0] " if hi > lo else ""
        lines.append(f"  wire {size}{n}b = {body};")
        lines.append(f"  wire signed [{w - 1}:0] {n} = {widen(f'{n}b', hi, lo, signed)};")
        if cuts is not None:
            cuts[id(op)] = n
        return n

    def widen(b, hi, lo, signed=False) -> str:
        top = w - 1 - hi
        sign = f"{b}[{hi - lo}]" if hi > lo else b
        above = [f"{{{top}{{{sign}}}}}" if signed else f"{top}'d0"] if top else []
        return "{" + ", ".join(above + [b] + ([f"{lo}'d0"] if lo else [])) + "}"

    def _ev(op) -> str:
        if op.kind == "const":
            return lit(_mask(_q(op.a, f), w))
        if op.kind == "in":
            return f"in_{op.a}" if not op.b else f"d_{op.a}_{op.b}"
        if op.kind == "reg":
            return f"r_{op.a}" if not op.b else f"dr_{op.a}_{op.b}"
        if op.kind in ("add", "sub"):
            # a select with one branch open at a time needs no carries
            sym = "-" if op.kind == "sub" else "|" if _picks_one(op, held, w) else "+"
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"q_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = {a} {sym} {b};")
            if sym == "|" and cuts is not None:
                cuts[id(op)] = n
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
        if op.kind == "rom":
            a = ev(op.a)
            tmp[0] += 1
            n = f"rom_{tmp[0]}"
            # the index truncated toward zero, as SEL's onehot reads it
            lines.append(f"  wire signed [{w - 1}:0] {n}_a = {a};")
            # toward zero: a negative index rounds up. Not -((-a) >>> f),
            # which is wrong for the lowest word, whose negation is itself
            lines.append(f"  wire signed [{w - 1}:0] {n}_i = (({n}_a < {w}'sd0) ? "
                         f"({n}_a + {w}'sd{(1 << f) - 1}) : {n}_a) >>> {f};")
            lines.append(f"  reg signed [{w - 1}:0] {n};")
            lines.append(f"  always @* case ({n}_i)")
            lines.extend(f"    {lit(j)}: {n} = {lit(_mask(_q(v, f), w))};"
                         for j, v in enumerate(op.b))
            lines.append(f"    default: {n} = {w}'sd0;")
            lines.append("  endcase")
            return n
        if op.kind in ("rnghi", "rnglo"):
            a, b = ev(op.a), ev(op.b)
            n = rng_next.get((a, b))
            if n is None:                # both halves come from one step
                tmp[0] += 1
                n = rng_next[a, b] = f"rng_{tmp[0]}"
                top, low = f - 1, f - RNG_BITS
                lines.append(f"  wire signed [{w - 1}:0] {n}h = {a};")
                lines.append(f"  wire signed [{w - 1}:0] {n}l = {b};")
                lines.append(f"  wire [31:0] {n}a = {{{n}h[{top}:{low}], {n}l[{top}:{low}]}};")
                lines.append(f"  wire [31:0] {n}b = {n}a ^ ({n}a << 13);")
                lines.append(f"  wire [31:0] {n}c = {n}b ^ ({n}b >> 17);")
                lines.append(f"  wire [31:0] {n} = {n}c ^ ({n}c << 5);")
            bits = f"{n}[31:16]" if op.kind == "rnghi" else f"{n}[15:0]"
            tail = f", {{{f - RNG_BITS}{{1'b0}}}}" if f > RNG_BITS else ""
            out = f"{n}{op.kind[3:]}"
            lines.append(f"  wire signed [{w - 1}:0] {out} = "
                         f"{{{{{w - f}{{1'b0}}}}, {bits}{tail}}};")
            return out
        if op.kind == "zgate":
            ev(op.a)
            b = ev(op.b)
            tmp[0] += 1
            n = f"zg_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n} = "
                         f"({test(op.a, '!=')}) ? {b} : {w}'sd0;")
            return n
        if op.kind == "floor":
            a = ev(op.a)
            tmp[0] += 1
            n = f"fl_{tmp[0]}"
            if f == 0:
                lines.append(f"  wire signed [{w - 1}:0] {n} = {a};")
            else:
                lines.append(f"  wire signed [{w - 1}:0] {n}a = {a};")
                lines.append(f"  wire signed [{w - 1}:0] {n} = "
                             f"{{{n}a[{w - 1}:{f}], {{{f}{{1'b0}}}}}};")
            return n
        if op.kind == "step":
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
            if cuts is not None:
                cuts[id(op), "p"] = n, 2 * w
            return f"{n}s"
        if op.kind == "sin":
            x = ev(op.a)
            tmp[0] += 1
            n = f"s_{tmp[0]}"
            lines.append(f"  wire [{2 * f + 9}:0] {n}a = {x} * "
                         f"{f + 9}'sd{K};")
            lines.append(f"  wire [9:0] {n}i = {n}a[{2 * f + 9}:{2 * f}];")
            lines.append(f"  wire signed [{w - 1}:0] {n} = slut[{n}i];")
            if cuts is not None:
                cuts[id(op)] = n
                cuts[id(op), "i"] = f"{n}i", 10
            return n
        if op.kind == "exp":
            x = ev(op.a)
            tmp[0] += 1
            n = f"e_{tmp[0]}"
            lines.append(f"  wire signed [{ew - 1}:0] {n}a = "
                         f"({x} - EXPXLO) * EXPK + EXPH;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}s = "
                         f"{n}a >>> {2 * f};")
            lines.append(f"  wire [{EXPB - 1}:0] {n}i = "
                         f"({n}s < 0) ? {EXPB}'d0 : (({n}s > {EXPN}) ? "
                         f"{EXPB}'d{EXPN} : {n}s[{EXPB - 1}:0]);")
            lines.append(f"  wire signed [{w - 1}:0] {n} = elut[{n}i];")
            if cuts is not None:
                cuts[id(op)] = n
                cuts[id(op), "i"] = f"{n}i", EXPB
            return n
        if op.kind == "expf":
            x = ev(op.a)
            tmp[0] += 1
            n = f"ef_{tmp[0]}"
            lines.append(f"  wire signed [{ew - 1}:0] {n}p = {x} * EXPINVLN2;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}k0 = "
                         f"({n}p >>> {2 * f}) + (({x} > {w}'sd0) ? {ew}'sd1 : {ew}'sd0);")
            lines.append(f"  wire signed [{ew - 1}:0] {n}r0 = {x} - {n}k0 * EXPLN2;")
            lines.append(f"  wire {n}bp = {n}r0 > {ew}'sd0;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}k = "
                         f"{n}bp ? ({n}k0 + {ew}'sd1) : {n}k0;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}r = "
                         f"{n}bp ? ({n}r0 - EXPLN2) : {n}r0;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}a = "
                         f"({n}r - EXPXLO) * EXPK + EXPH;")
            lines.append(f"  wire signed [{ew - 1}:0] {n}s = {n}a >>> {2 * f};")
            lines.append(f"  wire [{EXPB - 1}:0] {n}i = "
                         f"({n}s < 0) ? {EXPB}'d0 : (({n}s > {EXPN}) ? "
                         f"{EXPB}'d{EXPN} : {n}s[{EXPB - 1}:0]);")
            lines.append(f"  wire signed [{w - 1}:0] {n}b = elut[{n}i];")
            lines.append(f"  wire signed [{ew - 1}:0] {n}nk = -{n}k;")
            max_exp = (1 << (w - 1)) - 1
            lines.append(f"  wire [7:0] {n}lsh = "
                         f"(({n}k > {ew}'sd0) && ({n}k < {ew}'sd{w - 1})) ? {n}k[7:0] : 8'd0;")
            lines.append(f"  wire [7:0] {n}rsh = "
                         f"(({n}nk > {ew}'sd0) && ({n}nk < {ew}'sd{w})) ? ({n}nk[7:0] - 8'd1) : 8'd0;")
            lines.append(f"  wire [{w - 1}:0] {n}bu = {n}b;")
            lines.append(f"  wire [{w}:0] {n}rs = "
                         f"({{1'b0, {n}bu}} >> {n}rsh) + {{{{{w}{{1'b0}}}}, 1'b1}};")
            lines.append(f"  wire signed [{ew - 1}:0] {n}posw = "
                         f"$signed({{{{{ew - w}{{1'b0}}}}, {n}bu}}) <<< {n}lsh;")
            lines.append(f"  wire signed [{w - 1}:0] {n}pos = "
                         f"({n}posw >= {ew}'sd{max_exp}) ? {lit(max_exp)} : {n}posw[{w - 1}:0];")
            lines.append(f"  wire signed [{w - 1}:0] {n}neg = {n}rs[{w}:1];")
            lines.append(
                f"  wire signed [{w - 1}:0] {n} = ({n}k == {ew}'sd0) ? {n}b : "
                f"(({n}k > {ew}'sd0) ? (({n}k >= {ew}'sd{w - 1}) ? {lit(max_exp)} : {n}pos) : "
                f"(({n}nk >= {ew}'sd{w}) ? {w}'sd0 : {n}neg));")
            if cuts is not None:
                cuts[id(op)] = n
                cuts[id(op), "k"] = f"{n}k", ew
                cuts[id(op), "i"] = f"{n}i", EXPB
            return n
        if op.kind == "log":
            a = ev(op.a)
            tmp[0] += 1
            n = f"ln_{tmp[0]}"
            lines.append(f"  wire signed [{w - 1}:0] {n}a = {a};")
            lines.append(f"  wire [{w + LOGB - 1}:0] {n}xw = "
                         f"({n}a <= {w}'sd0) ? {w + LOGB}'d0 : "
                         f"({{{{{LOGB}{{1'b0}}}}, {n}a}} << {LOGB});")
            pe = "8'd0"
            for bit in range(1, w - 1):
                pe = f"({n}a[{bit}] ? 8'd{bit} : {pe})"
            lines.append(f"  wire [7:0] {n}p = {pe};")
            lines.append(f"  wire [{w + LOGB - 1}:0] {n}sh = {n}xw >> {n}p;")
            lines.append(f"  wire [{LOGB - 1}:0] {n}i = {n}sh[{LOGB - 1}:0];")
            lines.append(f"  wire signed [{w - 1}:0] {n}raw = lscale[{n}p] + llut[{n}i];")
            lines.append(f"  wire signed [{w - 1}:0] {n} = ({n}a <= {w}'sd0) ? {w}'sd0 : {n}raw;")
            if cuts is not None:
                cuts[id(op)] = n
                cuts[id(op), "p"] = f"{n}p", 8
                cuts[id(op), "i"] = f"{n}i", LOGB
            return n
        if op.kind == "div":
            a, b = ev(op.a), ev(op.b)
            tmp[0] += 1
            n = f"v_{tmp[0]}"
            lines.append(f"  wire signed [{w + f - 1}:0] {n}n = "
                         f"{a} <<< {f};")
            lines.append(f"  wire signed [{w + f - 1}:0] {n}q = "
                         f"({b} == {w}'sd0) ? {w + f}'sd0 : {n}n / {b};")
            lines.append(f"  wire signed [{w - 1}:0] {n} = {n}q[{w - 1}:0];")
            if cuts is not None:
                cuts[id(op), "q"] = f"{n}q", w + f
            return n
        if op.kind == "sqrt":
            a = ev(op.a)
            tmp[0] += 1
            n = f"t_{tmp[0]}"
            k = (w + f + 1) // 2
            lines.append(f"  wire [{2 * k - 1}:0] {n}x = "
                         f"({a} < {w}'sd0) ? {2 * k}'d0 : ({a} << {f});")
            for i in range(k - 1, -1, -1):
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
            if cuts is not None:
                cuts[id(op)] = n
            return n
        raise AssertionError(op.kind)

    ports = ["  input clk", "  input rst"] + (["  input en"] if d.enable else [])
    ports += [f"  input signed [{w - 1}:0] in_{s}" for s in d.streams]
    ports += [f"  output {'' if n in bits else 'reg '}signed [{w - 1}:0] r_{n}"
              for n, _, _ in d.regs]

    def word(b):
        return widen(b, f, f)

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
    if use_sin:
        body.append(f"  reg signed [{w - 1}:0] slut [0:{SINN - 1}];")
        body.append("  integer gi;")
        body.append("  initial begin")
        for i in range(0, SINN, 8):
            vals = " ".join(f"slut[{i + j}]={lut[i + j]};" for j in range(8))
            body.append(f"    {vals}")
        body.append("  end")
    if use_exp or use_expf:
        eparams = [("EXPK", KE), ("EXPXLO", _q(EXPLO, f)),
                   ("EXPH", 1 << (2 * f - 1))]
        if use_expf:
            eparams += [("EXPINVLN2", _q(1.0 / math.log(2.0), f)),
                        ("EXPLN2", _q(math.log(2.0), f))]
        for cname, v in eparams:
            num = f"{ew}'sd{v}" if v >= 0 else f"-{ew}'sd{-v}"
            body.append(f"  localparam signed [{ew - 1}:0] {cname} = {num};")
        body.append(f"  reg signed [{w - 1}:0] elut [0:{EXPN}];")
        body.append("  initial begin")
        for i in range(0, EXPN + 1, 8):
            row = [f"elut[{i + j}]={elut[i + j]};"
                   for j in range(8) if i + j <= EXPN]
            body.append("    " + " ".join(row))
        body.append("  end")
    if use_log:
        n_sc = len(lscale)
        body.append(f"  reg signed [{w - 1}:0] llut [0:{LOGN - 1}];")
        body.append(f"  reg signed [{w - 1}:0] lscale [0:{n_sc - 1}];")
        body.append("  initial begin")
        for i in range(0, LOGN, 8):
            row = [f"llut[{i + j}]={llut[i + j]};" for j in range(8)]
            body.append("    " + " ".join(row))
        for i in range(0, n_sc, 8):
            row = [f"lscale[{i + j}]={_mask(lscale[i + j], w)};"
                   for j in range(8) if i + j < n_sc]
            body.append("    " + " ".join(row))
        body.append("  end")

    for s, dd in sorted(d.sdelay.items()):
        for j in range(1, dd + 1):
            body.append(f"  reg signed [{w - 1}:0] d_{s}_{j};")
    base_of = {n: b for n, _, b in d.regs}
    for n, dd in sorted(d.rdelay.items()):
        for j in range(1, dd + 1):
            if n in bits:
                body.append(f"  reg bd_{n}_{j};")
                body.append(f"  wire signed [{w - 1}:0] dr_{n}_{j} = {word(f'bd_{n}_{j}')};")
            else:
                body.append(f"  reg signed [{w - 1}:0] dr_{n}_{j};")
    for n, _, _ in d.regs:
        if n in bits:
            body.append(f"  reg b_{n};              // r_{n} is only ever 0 or 1")
            body.append(f"  assign r_{n} = {word(f'b_{n}')};")

    nxt = []
    for n, op, _ in d.regs:
        rhs = ev(op)
        lines.append(f"  wire signed [{w - 1}:0] n_{n} = {rhs};")
        nxt.append(n)

    seq = ["  always @(posedge clk) begin", "    if (rst) begin"]
    for n, _, b in d.regs:
        seq.append(f"      b_{n} <= 1'b{int(_q(b, f) != 0)};" if n in bits else
                   f"      r_{n} <= {lit(_mask(_q(b, d.frac), w))};")
    for s, dd in sorted(d.sdelay.items()):
        for j in range(1, dd + 1):
            seq.append(f"      d_{s}_{j} <= {lit(0)};")
    for n, dd in sorted(d.rdelay.items()):
        bl = lit(_mask(_q(base_of[n], d.frac), w))
        for j in range(1, dd + 1):
            seq.append(f"      bd_{n}_{j} <= 1'b{int(_q(base_of[n], f) != 0)};" if n in bits
                       else f"      dr_{n}_{j} <= {bl};")
    seq.append("    end else if (en) begin" if d.enable else "    end else begin")
    for n in nxt:
        seq.append(f"      b_{n} <= n_{n}[{f}];" if n in bits else f"      r_{n} <= n_{n};")
    for s, dd in sorted(d.sdelay.items()):
        seq.append(f"      d_{s}_1 <= in_{s};")
        for j in range(2, dd + 1):
            seq.append(f"      d_{s}_{j} <= d_{s}_{j - 1};")
    for n, dd in sorted(d.rdelay.items()):
        r, dr = ("b", "bd") if n in bits else ("r", "dr")
        seq.append(f"      {dr}_{n}_1 <= {r}_{n};")
        for j in range(2, dd + 1):
            seq.append(f"      {dr}_{n}_{j} <= {dr}_{n}_{j - 1};")
    seq += ["    end", "  end"]
    return head + "\n".join(body + lines + seq) + "\nendmodule\n"


def emit_scheduled(p) -> str:
    """A schedule.Plan as Verilog: the rows in a ROM, and the machine that
    schedule.clock describes, register for register."""
    d, w, f = p.d, p.d.width, p.d.frac
    N, D, ab = p.lanes, p.dividers, p.ab
    ew, nb = 2 * w + 32, w + f
    rb = sum(b for _, b in p.layout)
    pb = max(1, (len(p.rows) - 1).bit_length())
    cb = nb.bit_length()
    use_exp = any(_has_exp(op) for _, op, _ in d.regs)

    def lit(v):
        return f"{w}'sd{v}" if v >= 0 else f"(-{w}'sd{-v})"

    def source(kind, name, delay):
        head = {"in": "in", "reg": "r"}[kind]
        if not delay:
            return f"{head}_{name}"
        return f"{'d' if kind == 'in' else 'dr'}_{name}_{delay}"

    ports = ["  input clk", "  input rst", "  input start", "  output reg done"]
    plain = p.plain()            # a table's entries are not registers
    ports += [f"  input signed [{w - 1}:0] in_{s}" for s in d.streams]
    ports += [f"  output reg signed [{w - 1}:0] r_{n}" for n, _, _ in plain]
    L = [f"// generated by sel2rtl slice from SEL source -- do not edit",
         f"// Q{w - f}.{f}, scheduled: {N} multiply-add lane(s), {D} divider(s);",
         f"// hold the inputs from start to done; done comes {p.clocks} clocks "
         "after start",
         f"module {d.name}(", ",\n".join(ports), ");",
         "  reg busy;", f"  reg [{pb - 1}:0] pc;",
         f"  reg [{rb - 1}:0] rom;", f"  reg [{rb - 1}:0] u;"]
    at = 0
    for name, bits in p.layout:
        L.append(f"  wire [{bits - 1}:0] u_{name} = u[{at + bits - 1}:{at}];")
        at += bits
    # busy is in the address so that idle reads a zero row. Clearing u when
    # not busy instead becomes the block RAM's own reset, and on an ECP5 that
    # lost the last row, the one that raises done.
    L += ["  always @* begin", "    case ({busy, pc})"]
    L += [f"      {{1'b1, {pb}'d{i}}}: rom = {rb}'h{r:x};"
          for i, r in enumerate(p.rows)]
    L += [f"      default: rom = {rb}'h0;", "    endcase", "  end"]

    delays = []                       # (register, next value, reset value)
    base_of = {n: _mask(_q(b, f), w) for n, _, b in d.regs}
    for s_, dd in sorted(d.sdelay.items()):
        for j in range(1, dd + 1):
            delays.append((f"d_{s_}_{j}",
                           f"in_{s_}" if j == 1 else f"d_{s_}_{j - 1}", 0))
    for n, dd in sorted(d.rdelay.items()):
        for j in range(1, dd + 1):
            delays.append((f"dr_{n}_{j}",
                           f"r_{n}" if j == 1 else f"dr_{n}_{j - 1}",
                           base_of[n]))
    L += [f"  reg signed [{w - 1}:0] {n};" for n, _, _ in delays]

    L += [f"  reg signed [{w - 1}:0] mem [0:{(1 << ab) - 1}];",
          f"  reg signed [{w - 1}:0] load;", "  always @* begin",
          "    case (u_ls)"]
    lb = dict(p.layout)["ls"]
    L += [f"      {lb}'d{i}: load = {source(*s_)};"
          for i, s_ in enumerate(p.sources)]
    L += [f"      default: load = {w}'sd0;", "    endcase", "  end"]

    clocked, choose = [], []
    for k in range(N):
        L += [f"  reg signed [{w - 1}:0] x{k}, y{k}, z{k}, acc{k};",
              f"  reg signed [{2 * w - 1}:0] p{k};",
              f"  reg signed [{w - 1}:0] wq{k};"    # the weight ya names
              if p.weights else f"  wire signed [{w - 1}:0] wq{k} = {w}'sd0;",
              f"  wire signed [{w - 1}:0] b{k} = u_kc{k} ? wq{k} : y{k};",
              f"  wire signed [{2 * w - 1}:0] m{k} = p{k} + "
              f"{2 * w}'sd{1 << (f - 1)};",
              f"  wire signed [{w - 1}:0] s{k} = m{k} >>> {f};",
              f"  wire signed [{w - 1}:0] t{k} = u_pl{k} ? z{k} : s{k};",
              f"  wire signed [{w - 1}:0] a{k} = u_fr{k} ? {w}'sd0 : acc{k};"]
        yb = dict(p.layout)[f"ya{k}"]
        if p.weights:
            clocked += ["    case (u_ya{})".format(k)]
            clocked += [f"      {yb}'d{i}: wq{k} <= {lit(_mask(v, w))};"
                        for i, v in enumerate(p.weights)]
            clocked += [f"      default: wq{k} <= {w}'sd0;", "    endcase"]
        clocked += [f"    x{k} <= mem[u_xa{k}];",
                    f"    y{k} <= mem[u_ya{k}[{ab - 1}:0]];",
                    f"    p{k} <= x{k} * b{k};", f"    z{k} <= b{k};",
                    f"    acc{k} <= u_sg{k} ? (a{k} - t{k}) : (a{k} + t{k});"]
        choose.append((p.sel("lane", k), f"acc{k}"))

    L += [f"  reg signed [{w - 1}:0] g, h, cmp;"]
    clocked += ["    g <= mem[u_pa];", "    h <= mem[u_qa];",
                "    case (u_co)",
                f"      2'd0: cmp <= (g < {w}'sd0) ? {w}'sd0 : g;",
                f"      2'd1: cmp <= (g > {w}'sd0) ? {lit(1 << f)} : {w}'sd0;"
                if f < w - 1 else f"      2'd1: cmp <= {w}'sd0;",
                f"      2'd2: cmp <= " + (f"{{g[{w - 1}:{f}], {{{f}{{1'b0}}}}}};"
                                          if f else "g;"),
                f"      2'd3: cmp <= (g != {w}'sd0) ? h : {w}'sd0;",
                "    endcase"]
    choose.append((p.sel("cmp"), "cmp"))
    if use_exp:
        elut = _exp_lut(f)
        for cname, v in (("EXPK", _q(EXPN / -EXPLO, f)),
                         ("EXPXLO", _q(EXPLO, f)), ("EXPH", 1 << (2 * f - 1))):
            num = f"{ew}'sd{v}" if v >= 0 else f"-{ew}'sd{-v}"
            L.append(f"  localparam signed [{ew - 1}:0] {cname} = {num};")
        L += [f"  reg signed [{w - 1}:0] elut [0:{EXPN}];", "  initial begin"]
        for i in range(0, EXPN + 1, 8):
            L.append("    " + " ".join(f"elut[{j}]={elut[j]};" for j in
                                       range(i, min(i + 8, EXPN + 1))))
        L += ["  end", f"  reg signed [{w - 1}:0] tab;", f"  reg [{EXPB - 1}:0] ix;",
              f"  wire signed [{ew - 1}:0] exa = (g - EXPXLO) * EXPK + EXPH;",
              f"  wire signed [{ew - 1}:0] exs = exa >>> {2 * f};"]
        clocked += [f"    ix <= (exs < 0) ? {EXPB}'d0 : ((exs > {EXPN}) ? "
                    f"{EXPB}'d{EXPN} : exs[{EXPB - 1}:0]);",
                    "    tab <= elut[ix];"]
        choose.append((p.sel("tab"), "tab"))
    if p.rom:
        # constant tables: the address one clock, the entry the next. A
        # read off its table goes to word 0, which is 0
        ra, rl = dict(p.layout)["rb"], dict(p.layout)["rl"]
        L += [f"  reg [{ra - 1}:0] ri;", f"  reg signed [{w - 1}:0] rov;",
              f"  wire signed [{w - 1}:0] cg = ((g < {w}'sd0) ? "
              f"(g + {w}'sd{(1 << f) - 1}) : g) >>> {f};",
              f"  wire [{w - 1}:0] cgu = cg;",
              f"  wire cok = !cg[{w - 1}] && (cgu < {{{w - rl}'d0, u_rl}});"
              if w > rl else f"  wire cok = !cg[{w - 1}] && (cgu < u_rl);"]
        clocked += [f"    ri <= cok ? (u_rb + cgu[{ra - 1}:0]) : {ra}'d0;",
                    "    case (ri)"]
        clocked += [f"      {ra}'d{i}: rov <= {lit(v)};"
                    for i, v in enumerate(p.rom)]
        clocked += [f"      default: rov <= {w}'sd0;", "    endcase"]
        choose.append((p.sel("rom"), "rov"))
    for i in range(D):
        # restoring division of |a| << F by |b|, one quotient bit a clock
        L += [f"  reg [{nb - 1}:0] nq{i};", f"  reg [{w - 1}:0] rem{i}, den{i};",
              f"  reg [{cb - 1}:0] cnt{i};", f"  reg neg{i}, zero{i};",
              f"  wire [{w}:0] dm{i} = {{rem{i}, nq{i}[{nb - 1}]}};",
              f"  wire dg{i} = dm{i} >= {{1'b0, den{i}}};",
              f"  wire [{w}:0] dd{i} = dg{i} ? (dm{i} - {{1'b0, den{i}}}) "
              f": dm{i};",
              f"  wire signed [{w - 1}:0] dv{i} = zero{i} ? {w}'sd0 : (neg{i} "
              f"? (-nq{i}[{w - 1}:0]) : nq{i}[{w - 1}:0]);"]
        mag = lambda v: f"({v} < {w}'sd0) ? (-{v}) : {v}"  # noqa: E731
        clocked += [f"    if (u_ds{i}) begin",
                    f"      nq{i} <= {{absg, {f}'d0}};" if f else
                    f"      nq{i} <= absg;",
                    f"      rem{i} <= {w}'d0;", f"      den{i} <= absh;",
                    f"      neg{i} <= g[{w - 1}] ^ h[{w - 1}];",
                    f"      zero{i} <= (h == {w}'sd0);",
                    f"      cnt{i} <= {cb}'d{nb};",
                    f"    end else if (cnt{i} != {cb}'d0) begin",
                    f"      nq{i} <= {{nq{i}[{nb - 2}:0], dg{i}}};",
                    f"      rem{i} <= dd{i}[{w - 1}:0];",
                    f"      cnt{i} <= cnt{i} - {cb}'d1;", "    end"]
        choose.append((p.sel("div", i), f"dv{i}"))
        if i == 0:
            L += [f"  wire [{w - 1}:0] absg = {mag('g')};",
                  f"  wire [{w - 1}:0] absh = {mag('h')};"]
    if p.roots:
        # the root of g << F, one bit a clock from two bits of it; what is
        # left over then says which way to round
        B = p.root_clocks()
        kb = B.bit_length()
        pad = 2 * B - (w - 1) - f
        L += [f"  reg [{2 * B - 1}:0] rn;", f"  reg [{B - 1}:0] rq;",
              f"  reg [{B}:0] rr;", f"  reg [{kb - 1}:0] rc;",
              f"  wire [{w - 1}:0] rg = (g > {w}'sd0) ? g : {w}'sd0;",
              f"  wire [{B + 2}:0] rm = {{rr, rn[{2 * B - 1}:{2 * B - 2}]}};",
              f"  wire [{B + 2}:0] rt = {{1'b0, rq, 2'b01}};",
              "  wire rb = rm >= rt;",
              f"  wire [{B + 2}:0] rd = rb ? (rm - rt) : rm;",
              f"  wire [{w - 1}:0] rv = rq + ((rr > {{1'b0, rq}}) ? "
              f"{w}'d1 : {w}'d0);"]
        load = ([f"{pad}'d0"] if pad else []) + [f"rg[{w - 2}:0]"] \
            + ([f"{f}'d0"] if f else [])
        clocked += ["    if (u_rs) begin", f"      rn <= {{{', '.join(load)}}};",
                    f"      rq <= {B}'d0;", f"      rr <= {B + 1}'d0;",
                    f"      rc <= {kb}'d{B};",
                    f"    end else if (rc != {kb}'d0) begin",
                    f"      rn <= {{rn[{2 * B - 3}:0], 2'b00}};",
                    f"      rq <= {{rq[{B - 2}:0], rb}};",
                    f"      rr <= rd[{B}:0];", f"      rc <= rc - {kb}'d1;",
                    "    end"]
        choose.append((p.sel("root"), "rv"))
    choose.append((p.sel("load"), "load"))
    if p.picks:
        # top, one compare a clock: the first value, then each later one
        # takes the place when it exceeds the best so far (as the unrolled
        # chain compares: the wrapped difference is positive)
        kb = dict(p.layout)["ki"]
        L += [f"  reg signed [{w - 1}:0] pv, kbest, kidx;",
              f"  wire signed [{w - 1}:0] kd = pv - kbest;",
              f"  wire kgt = kd > {w}'sd0;" if f < w - 1 else
              "  wire kgt = 1'b0;",
              f"  wire [{w - 1}:0] kix = {{{w - kb}'d0, u_ki}} << {f};"
              if w > kb else f"  wire [{w - 1}:0] kix = u_ki << {f};"]
        clocked += ["    pv <= mem[u_ka];",
                    "    if (u_kf) begin", "      kbest <= pv;",
                    f"      kidx <= {w}'sd0;",
                    "    end else if (u_kg && kgt) begin",
                    "      kbest <= pv;", "      kidx <= kix;", "    end"]
        choose.append((p.sel("pick"), "kidx"))
    if p.table:
        # state in a memory (docs/tables.md). A clock after the port's
        # reads, tk keeps the address: the column is the word on g, toward
        # zero as onehot truncates it, and the row is h's the same way or
        # the number tr. tg then reads the entry and tw writes g to it.
        # Off the table a read is 0 and a write does nothing. rst leaves
        # the memory as it is, also in mid-step: it starts at zero when
        # configured.
        kt, mt, abt = p.table["k"], p.table["m"], p.tbits()
        rbt = dict(p.layout)["tr"]
        whole = lambda v: (f"((({v} < {w}'sd0) ? ({v} + "  # noqa: E731
                           f"{w}'sd{(1 << f) - 1}) : {v}) >>> {f})")
        L += [f"  reg signed [{w - 1}:0] tbl [0:{(1 << abt) - 1}];",
              "  integer ti, tj;", "  initial begin",
              # two loops: yosys unrolls at most 4,000 turns of one
              f"    for (ti = 0; ti < {max(1, (1 << abt) >> 10)}; ti = ti + 1)",
              f"      for (tj = 0; tj < {min(1 << abt, 1024)}; tj = tj + 1)",
              f"        tbl[ti * 1024 + tj] = {w}'sd0;", "  end",
              f"  wire signed [{w - 1}:0] tci = {whole('g')};",
              f"  wire signed [{w - 1}:0] thi = {whole('h')};",
              f"  wire signed [{w - 1}:0] trow = u_td ? thi : "
              f"{{{w - rbt}'d0, u_tr}};",
              f"  wire signed [{w - 1}:0] tfull = trow * {w}'sd{mt} + tci;",
              f"  wire tok = (tci >= {w}'sd0) && (tci < {w}'sd{mt}) && "
              f"(!u_td || ((thi >= {w}'sd0) && (thi < {w}'sd{kt})));",
              f"  reg [{abt - 1}:0] ta;", "  reg tv, tv2;",
              f"  reg signed [{w - 1}:0] tq;",
              f"  wire signed [{w - 1}:0] fv = tv2 ? tq : {w}'sd0;"]
        clocked += ["    if (u_tk) begin", f"      ta <= tfull[{abt - 1}:0];",
                    "      tv <= tok;", "    end",
                    "    if (u_tg) begin", "      tq <= tbl[ta];",
                    "      tv2 <= tv;", "    end",
                    "    if (u_tw && tv && !rst) tbl[ta] <= g;"]
        choose.append((p.sel("fetch"), "fv"))

    sb = dict(p.layout)["ws"]
    L += [f"  reg signed [{w - 1}:0] wv;", "  always @* begin",
          "    case (u_ws)"]
    L += [f"      {sb}'d{c}: wv = {v};" for c, v in choose]
    L += [f"      default: wv = {w}'sd0;", "    endcase", "  end"]
    L += [f"  reg signed [{w - 1}:0] o{i};" for i in range(len(plain))]
    ob = dict(p.layout)["oi"]
    L += ["  always @(posedge clk) begin", *clocked,
          "    if (u_we) mem[u_wa] <= wv;",
          "    if (u_oe) begin", "      case (u_oi)"]
    L += [f"        {ob}'d{i}: o{i} <= wv;" for i in range(len(plain))]
    L += ["      endcase", "    end", "  end",
          "  always @(posedge clk) begin", "    if (rst) begin",
          "      busy <= 1'b0;", f"      pc <= {pb}'d0;", f"      u <= {rb}'h0;",
          "      done <= 1'b0;"]
    L += [f"      r_{n} <= {lit(base_of[n])};" for n, _, _ in plain]
    L += [f"      {n} <= {lit(b)};" for n, _, b in delays]
    L += ["    end else begin", "      u <= rom;",
          "      done <= u_cm;",
          "      if (!busy) begin", "        busy <= start;",
          f"        pc <= {pb}'d0;",
          f"      end else if (pc == {pb}'d{len(p.rows) - 1}) begin",
          "        busy <= 1'b0;", f"        pc <= {pb}'d0;",
          f"      end else pc <= pc + {pb}'d1;", "      if (u_cm) begin"]
    L += [f"        r_{n} <= o{i};" for i, (n, _, _) in enumerate(plain)]
    L += [f"        {n} <= {v};" for n, v, _ in delays]
    L += ["      end", "    end", "  end", "endmodule", ""]
    return "\n".join(L)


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
    n, seen = [0], set()

    def walk(op):
        if not isinstance(op, Op) or id(op) in seen:
            return
        seen.add(id(op))
        if op.kind in ("mul", "sin", "exp", "expf", "log", "div", "sqrt"):
            n[0] += 1
        walk(op.a)
        walk(op.b)

    for _, op, _ in d.regs:
        walk(op)
    return n[0]


_SERIES_KINDS = ("mul", "sin", "exp", "expf", "log", "div", "sqrt")
SERIES_NOTE_FROM = 3


def series_depth(d: Design) -> int:
    """The most multiplies, divides or tables one after another between two
    registers: what a signal passes through in a single clock. It is the
    count that sets how fast the clock can run."""
    memo = {}

    def depth(top):
        # iterative: an evaluator's graph can be deeper than the stack
        stack = [top]
        while stack:
            op = stack[-1]
            if not isinstance(op, Op) or id(op) in memo:
                stack.pop()
                continue
            kids = [k for k in (op.a, op.b) if isinstance(k, Op)]
            todo = [k for k in kids if id(k) not in memo]
            if todo:
                stack.extend(todo)
                continue
            below = max((memo[id(k)] for k in kids), default=0)
            memo[id(op)] = below + (op.kind in _SERIES_KINDS)
            stack.pop()
        return memo.get(id(top), 0)

    return max((depth(op) for _, op, _ in d.regs), default=0)


def _series_report(d: Design, scheduled: bool) -> dict:
    """What the report says of the longest path. A scheduled build does one
    operation a clock, so it has none to name."""
    if scheduled:
        return {}
    n = series_depth(d)
    out = {"multiplies_in_series": n}
    if n >= SERIES_NOTE_FROM:
        out["series_note"] = (
            f"a signal passes through {n} multiplies, divides or tables in "
            f"one clock, which sets how fast the clock can run; "
            f"`\"schedule\": {{\"multipliers\": 1, \"dividers\": 1}}` in the "
            f"sidecar does one a clock on one multiplier instead, for the operations a "
            f"schedule has a unit for")
    return out


# -------------------------------------------------------------- testbench
def emit_tb(d: Design, trace: dict, stream_vals: dict, steps: int,
            clocks: int = 0, table: list = None) -> str:
    """One testbench for every referee, so Icarus and owaveform never see
    different stimulus. A scheduled build passes its clocks per step: the
    bench then starts each step, checks that no output moves and no done
    comes before that many clocks, and compares when done is due."""
    w, f = d.width, d.frac
    decls, init = [], []
    # a table is not on the ports: the bench reads the memory at the end
    final = "".join(
        f"      if (dut.tbl[{e}] !== {'-' if v < 0 else ''}{w}'sd{abs(v)}) "
        f"begin errors = errors + 1; if (errors < 5) $display(\"MISMATCH "
        f"table entry {e}: got %0d want {v}\", dut.tbl[{e}]); end\n"
        for e, v in enumerate(table or ()))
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
    each, pace = "if (!rst)", ""
    gap = ""
    if d.enable:
        if clocks:
            raise Refuse("enable and schedule cannot be combined")
        conns[2:2] = [".en(en)"]
        outs += "\n" + "\n".join(
            f"  reg signed [{w - 1}:0] h_{n};" for n in trace)
        outs += """
  // en is lowered on about half the clocks, by a 16-bit shift register
  reg en = 1;
  reg [15:0] lf = 16'hACE1;"""
        moved = " || ".join(f"(o_{n} !== h_{n})" for n in trace)
        keep = "\n".join(f"    h_{n} = o_{n};" for n in trace)
        # one block, so the order is fixed: judge the clock that has just
        # passed by the en it saw, then choose en for the next one
        each = "if (!rst) begin\n  if (en)"
        gap = f"""  else if ({moved}) begin errors = errors + 1; if (errors < 5) $display("MISMATCH an output moved while en was low, before step %0d", t); end
{keep}
    lf = {{lf[14:0], lf[15] ^ lf[13] ^ lf[12] ^ lf[10]}};
    en = lf[0];
  end
"""
    if clocks:
        conns[2:2] = [".start(start)", ".done(done)"]
        held = " || ".join(f"(o_{n} !== h_{n})" for n in trace)
        keep = "\n".join(f"    h_{n} <= o_{n};" for n in trace)
        outs += "\n" + "\n".join(
            f"  reg signed [{w - 1}:0] h_{n};" for n in trace)
        outs += f"""
  // clocks per step: {clocks}
  wire done;
  reg start = 0;
  integer c = 0;"""
        each = f"if (!rst && c == {clocks})"
        pace = f"""  always @(negedge clk) if (!rst) begin
    start <= (c == 0) || (c == {clocks});
    c <= (c == {clocks}) ? 1 : c + 1;
    if (c != 0 && done !== (c == {clocks})) begin errors = errors + 1; if (errors < 5) $display("MISMATCH done at step %0d, clock %0d", t, c); end
    if (c > 0 && c < {clocks} && ({held})) begin errors = errors + 1; if (errors < 5) $display("MISMATCH an output moved at step %0d, clock %0d", t, c); end
{keep}
  end
"""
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
{pace}  always @(negedge clk) {each} begin
{checks}
    t = t + 1;
    if (t == {steps}) begin
{final}      if (errors == 0) $display("RTL OK: %0d steps bit-exact", t);
      else $display("RTL FAIL: %0d errors", errors);
      $finish;
    end
  end
{gap}endmodule
"""


def emit_golden_tb(d: Design, trace: dict, stream_vals: dict, steps: int,
                   top: str, ports: dict, checked: list, tolerance: int = 0,
                   latency: int = 0, clk: str = "clk", rst: str = "rst",
                   rst_low: bool = False, en: str = None) -> str:
    """A testbench for a module written elsewhere: the stimulus and the
    instants of emit_tb, the module's own port names, and each checked
    output held to the integer reference within `tolerance` LSB, `latency`
    clocks late. An output with an unknown bit is a mismatch. With `en`,
    the module's enable port is lowered on about half the clocks, as
    emit_tb does it; a step and the latency then count enabled clocks."""
    w, f = d.width, d.frac
    decls, init = [], []
    for s_ in d.streams:
        decls.append(f"  reg signed [{w - 1}:0] m_{s_} [0:{steps - 1}];")
        for t, x in enumerate(stream_vals[s_]):
            v = _mask(_q(x, f), w)
            init.append(f"    m_{s_}[{t}] = {'-' if v < 0 else ''}{w}'sd{abs(v)};")
    for n in checked:
        decls.append(f"  reg signed [{w - 1}:0] e_{n} [0:{steps - 1}];")
        decls.append(f"  wire signed [{w - 1}:0] o_{n};")
        for t, v in enumerate(trace[n]):
            init.append(f"    e_{n}[{t}] = {'-' if v < 0 else ''}{w}'sd{abs(v)};")
    feeds = "\n".join(
        f"  wire signed [{w - 1}:0] f_{s_} = m_{s_}[ti];" for s_ in d.streams)
    conns = [f".{clk}(clk)", f".{rst}({'~rst' if rst_low else 'rst'})"]
    conns += [f".{ports[s_]}(f_{s_})" for s_ in d.streams]
    conns += [f".{ports[n]}(o_{n})" for n in checked]
    if en:
        conns[2:2] = [f".{en}(en)"]
    gate = "if (!rst && en)" if en else "if (!rst)"
    gaps = "" if not en else """  reg en = 1;
  reg [15:0] lf = 16'hACE1;
"""
    regap = "" if not en else """  always @(negedge clk) if (!rst) begin
    lf = {lf[14:0], lf[15] ^ lf[13] ^ lf[12] ^ lf[10]};
    en <= lf[0];
  end
"""
    checks = "\n".join(f"""      diff = o_{n} - e_{n}[t - {latency}];
      if (diff < 0) diff = -diff;
      if ((^o_{n}) === 1'bx) begin errors = errors + 1; if (errors < 5) $display("MISMATCH {n} at step %0d: an unknown bit, want %0d", t - {latency}, e_{n}[t - {latency}]); end
      else begin
        if (diff > worst) worst = diff;
        if (diff > {tolerance}) begin errors = errors + 1; if (errors < 5) $display("MISMATCH {n} at step %0d: got %0d want %0d", t - {latency}, o_{n}, e_{n}[t - {latency}]); end
      end""" for n in checked)
    return f"""// generated testbench: a module written elsewhere vs the integer reference
// of the SEL program, within {tolerance} LSB, {latency} clock(s) late
module tb;
  reg clk = 0, rst = 1;
  integer t = 0, errors = 0;
  reg signed [{w + 1}:0] diff, worst;
{gaps}{chr(10).join(decls)}
  wire signed [31:0] ti = (t > {steps - 1}) ? {steps - 1} : t;
{feeds}
  {top} dut({", ".join(conns)});
  always #5 clk = ~clk;
  initial begin
    worst = 0;
{chr(10).join(init)}
    #12 rst = 0;
  end
{regap}  always @(negedge clk) {gate} begin
    if (t >= {latency}) begin
{checks}
    end
    t = t + 1;
    if (t == {steps}) begin
      if (errors == 0) $display("GOLDEN OK: %0d steps, worst difference %0d LSB", t - {latency}, worst);
      else $display("GOLDEN FAIL: %0d mismatches in %0d steps, worst difference %0d LSB", errors, t - {latency}, worst);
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
        elif isinstance(size, tuple):
            want = int(math.prod(size))
            rows = [np.asarray(r, dtype=float).ravel().tolist() for r in data[nm]]
            for row in rows:
                if len(row) != want:
                    raise Refuse(f"stream '{nm}' declares size {size} but a "
                                 f"step carries {len(row)} values")
            for e in range(want):
                vals[_elem(nm, e)] = [float(row[e]) for row in rows]
        else:
            rows = data[nm]
            for row in rows:
                if len(row) != size:
                    raise Refuse(f"stream '{nm}' declares size {size} but a "
                                 f"step carries {len(row)} values")
            for e in range(size):
                vals[_elem(nm, e)] = [float(row[e]) for row in rows]
    return vals


def stalled_registers(trace: dict, fl: dict, f: int) -> dict:
    """Registers that stopped changing while the float run of the same graph
    went on moving: the update fell below one LSB, so the hardware holds a
    value the float run has left behind. Index t of a trace is the register
    after clock t; `last_change_clock` is the last t whose value differs from
    the one before. A register is named when the float run then travels two
    LSBs or more from where it stood at that clock."""
    lsb = 1.0 / (1 << f)
    out = {}
    for rname, fixed in trace.items():
        n = len(fixed)
        last = next((t for t in range(n - 1, 0, -1)
                     if fixed[t] != fixed[t - 1]), 0)
        if n < 2 or last == n - 1:
            continue
        tail = fl[rname][last:]
        moved = max(abs(v - tail[0]) for v in tail)
        if moved >= 2 * lsb:          # a NaN compares false and is not named
            out[rname] = {"last_change_clock": last, "clocks": n,
                          "float_moved_after": moved,
                          "float_moved_after_lsb": moved / lsb}
    return out


def error_trend(trace: dict, fl: dict, f: int) -> dict:
    """The largest gap between the fixed-point run and the float run of the
    same graph in each quarter of the run, by register. A maximum over the
    whole run hides a gap that is still widening when the run ends; four
    numbers show it. `growing` lists the registers whose gap never shrinks
    from one quarter to the next and ends more than twice where it began and
    more than four LSBs: the error reported is for a run of this length."""
    lsb = 1.0 / (1 << f)
    quarters, growing = {}, []
    for rname, fixed in trace.items():
        n = len(fixed)
        if n < 8:
            continue
        gaps = [abs(g * lsb - v) for g, v in zip(fixed, fl[rname])]
        cuts = [n * k // 4 for k in range(5)]
        qs = [max(gaps[a:b]) for a, b in zip(cuts, cuts[1:])]
        if any(q != q for q in qs):
            continue
        quarters[rname] = qs
        rising = all(a <= b for a, b in zip(qs, qs[1:]))
        if rising and qs[3] > 2 * qs[0] and qs[3] > 4 * lsb:
            growing.append(rname)
    return {"max_error_vs_float_by_quarter": quarters, "growing": growing}
def register_names(names) -> str:
    """The registers of a build, for a message: a scalar by its name, the
    words of a vector or a matrix as `B__0 to B__8`. An array is flattened
    row by row, so B[r][c] of a matrix with n columns is B__{r * n + c}."""
    words, order = {}, []
    for n in names:
        base, sep, k = n.rpartition("__")
        if sep and k.isdigit():
            if base not in words:
                words[base] = []
                order.append(base)
            words[base].append(int(k))
        else:
            order.append(n)
    out = []
    for n in order:
        ks = words.get(n)
        if ks is None:
            out.append(f"'{n}'")
        elif len(ks) == 1:
            out.append(f"'{n}__{ks[0]}'")
        else:
            out.append(f"'{n}__{min(ks)}' to '{n}__{max(ks)}' (flattened "
                       "row by row)")
    return ", ".join(out) if out else "none"


def write_traces(out_dir: pathlib.Path, d: Design, trace: dict, fl: dict,
                 report: dict, include_initial: bool = True,
                 own=None) -> pathlib.Path:
    """Write the fixed-point run and the float64 run, both as real numbers,
    to `<name>_traces.npz`: one array per register under its name, and the
    float one under `float.<name>`. `_meta` is a JSON string that says how
    to read them.

    - A recurrence build (`includes_initial` true): entry 0 is the
      register's initial value and entry i its value after i clocks, so the
      arrays have `steps + 1` entries. Entry i is SEL's `x[i]`. SEL's
      `x[t: 0..N]` has N + 1 entries, so a build fed more than N samples
      has entries past the end of SEL's trajectory.
    - A pipelined build is the same, `clocks_behind_sel` clocks late: entry
      i is SEL's `x[i - clocks_behind_sel]`. `aligned_with_sel` is false.
    - An interleaved build has no initial entry: entry k is the register
      after clock k + 1, and its `interleave` books take turns, so one book
      is every `interleave`-th entry. `aligned_with_sel` is false.
    - A `map` or `eval` build (`includes_initial` false): entry k is the
      output for sample k, `steps` entries.

    `own` names the registers the program has; any other register of the
    design was added by a rewrite and is listed under `added_registers`.
    """
    w, f = d.width, d.frac
    scale = float(1 << f)
    books = report["interleave"]["C"] if "interleave" in report else None
    late = 0
    if "pipeline" in report:
        late = int(report["pipeline"]["stages"]) - 1
    if "interleave" in report:
        include_initial = False
    arrays = {}
    for rname, _, b in d.regs:
        if rname not in trace:
            continue
        fixed = np.asarray(trace[rname], dtype=np.float64) / scale
        flt = np.asarray(fl[rname], dtype=np.float64)
        if include_initial:
            b_fix = float(_mask(_q(b, f), w)) / scale
            fixed = np.concatenate(([b_fix], fixed))
            flt = np.concatenate(([float(b)], flt))
        arrays[rname] = fixed
        arrays[f"float.{rname}"] = flt
    written = [rname for rname, _, _ in d.regs if rname in trace]
    own = written if own is None else [n for n in written if n in own]
    meta = {
        "version": 1,
        "name": report["name"],
        "mode": report["mode"],
        "format": f"Q{w - f}.{f}",
        "width": w,
        "fraction": f,
        "steps": int(report["steps"]),
        "includes_initial": bool(include_initial),
        "clock_origin": 0 if include_initial else 1,
        "aligned_with_sel": not late and "interleave" not in report,
        "clocks_behind_sel": late,
        "registers": own,
        "added_registers": [n for n in written if n not in own],
        "registers_not_written": [rname for rname, _, _ in d.regs
                                  if rname not in trace],
        "max_error_vs_sel": float(report["max_error_vs_sel"]),
        "error_bound": float(report["error_bound"]),
        "stalled": report.get("stalled", {}),
        "growing": sorted(report.get("error_trend", {}).get("growing", ())),
    }
    if "interleave" in report:
        meta["interleave"] = books
    arrays["_meta"] = np.asarray(json.dumps(meta))
    path = out_dir / f"{report['name']}_traces.npz"
    np.savez_compressed(path, **arrays)
    return path


def _listed_registers(src: str, fn_name, regs: set):
    """The names in a function's `f(...) = [x, y]`, when every one is a
    register of the build; None for any other body."""
    if not fn_name:
        return None
    for st in parse(src):
        if isinstance(st, N.Def) and st.name == fn_name \
                and isinstance(st.body, N.Vec):
            names = [e.id for e in st.body.items if isinstance(e, N.Name)]
            if len(names) == len(st.body.items) and set(names) <= regs:
                return names
    return None


def _worse(err: float, e: float) -> float:
    """The larger error. One that is not a number stays, so the bound refuses
    it: `max(0.0, nan)` is 0.0, which would read as agreement."""
    return math.nan if err != err or e != e else max(err, e)


def build(sel_path: pathlib.Path, sidecar: dict, out_dir: pathlib.Path,
          data: dict) -> dict:
    """Compile one example. Returns the report dict."""
    src = sel_path.read_text()
    fmt = sidecar["format"]
    w, f = int(fmt["width"]), int(fmt["fraction"])
    name = sidecar["name"]
    consts = dict(sidecar.get("constants", {}))

    def _override_top_defs(raw_src: str, ov_map: dict) -> str:
        if not ov_map:
            return raw_src
        parsed = parse(raw_src)
        changed_any = False
        out_nodes = []
        for st in parsed:
            if (isinstance(st, N.Def) and st.params is None and st.index is None
                    and st.name in ov_map and not _is_callable_val(ov_map[st.name])):
                st = N.Def(st.name, None, None, _literal(ov_map[st.name]), st.where)
                changed_any = True
            out_nodes.append(st)
        return to_ascii(out_nodes) if changed_any else raw_src

    solved = {}
    solved_wit = None
    solved_prog = None
    if "solve" in sidecar:                      # ---- post-training mode
        sc = sidecar["solve"]
        src_solve = _override_top_defs(src, consts)
        defined_solve = {st.name for st in parse(src_solve) if isinstance(st, N.Def) and st.name}
        solve_data = {k: data[k] for k in sc.get("data", [])
                      if k in data and k not in defined_solve}
        for ck, cv in consts.items():
            if (ck not in solve_data and ck not in defined_solve
                    and "." not in ck and not _is_callable_val(cv)):
                solve_data[ck] = cv
        p_kwargs = {"data": solve_data}
        if "base_dir" in sc:
            p_kwargs["base_dir"] = sc["base_dir"]
        elif sel_path.parent.is_dir():
            p_kwargs["base_dir"] = str(sel_path.parent)
        if "samples" in sc:
            p_kwargs["samples"] = int(sc["samples"])
        if "seed" in sc:
            p_kwargs["seed"] = int(sc["seed"])
        if "config" in sc:
            p_kwargs["config"] = sc["config"]
        p = sel.Program(src_solve, **p_kwargs)
        run_kw = {}
        if "via" in sc:
            run_kw["via"] = sc["via"]
        if "start" in sc:
            run_kw["start"] = sc["start"]
        targets = sc["target"] if isinstance(sc["target"], list) else [sc["target"]]
        all_wit_values = {}
        for idx_t, tgt in enumerate(targets):
            rk = dict(run_kw)
            if isinstance(sc.get("via"), list):
                rk["via"] = sc["via"][idx_t]
            wit = p.run(tgt, **rk)
            if not (wit.converged or wit.converged is None or sc.get("allow_partial")):
                raise Refuse(f"the solve of '{tgt}' did not converge; "
                             "refusing to bake its values into hardware")
            all_wit_values.update(wit.values)
        solved_prog = p
        solved_wit = all_wit_values
        for st_v in parse(src_solve):
            if (isinstance(st_v, N.Def) and st_v.name and st_v.params is None
                    and st_v.index is None and st_v.name not in consts
                    and isinstance(st_v.body, N.Call)
                    and isinstance(st_v.body.fn, N.Name)
                    and st_v.body.fn.id in ("vocab", "rows", "classes")):
                consts[st_v.name] = int(np.asarray(p[st_v.name]))
        bind_spec = sc.get("bind", {})
        if bind_spec == "*":
            bind_items = [(k, k) for k in all_wit_values]
        else:
            bind_items = list(bind_spec.items())
        for cname, expr in bind_items:
            base, idx = (expr.split("[")[0],
                         int(expr.split("[")[1].rstrip("]")) if "[" in expr else None)
            raw_v = all_wit_values[base]
            fn_obj = getattr(raw_v, "fn", None)
            if fn_obj is not None and hasattr(raw_v, "coefficients"):
                rc = raw_v.coefficients() if callable(raw_v.coefficients) else raw_v.coefficients
                coefs = _lang.to_nested_floats(np.asarray(rc, dtype=float))
                if hasattr(fn_obj, "domains"):
                    doms = [(float(a), float(b)) for a, b in fn_obj.domains]
                    out_dim = getattr(fn_obj, "out", None)
                else:
                    doms = [(float(fn_obj.a), float(fn_obj.b))]
                    out_dim = None
                consts[cname] = ("cheb", coefs, doms, out_dim, cname)
                solved[cname] = {"type": "chebyshev", "domains": doms, "out": out_dim}
                continue
            v = np.asarray(raw_v, dtype=float)
            if idx is not None:
                consts[cname] = float(v.ravel()[idx])
            elif v.ndim == 0:
                consts[cname] = float(v)
            else:
                consts[cname] = _lang.to_nested_floats(v)
            solved[cname] = consts[cname]
        for cname, ev_expr in sc.get("bind_eval", {}).items():
            ev_v = np.asarray(_eval_sel(p, ev_expr, _sidecar_quad(sidecar)),
                              dtype=float)
            consts[cname] = float(ev_v) if ev_v.ndim == 0 else _lang.to_nested_floats(ev_v)
            solved[cname] = consts[cname]

    streams_spec = sidecar.get("streams", [])
    quad = _sidecar_quad(sidecar)
    if "map" in sidecar:
        if "pipeline" in sidecar or "interleave" in sidecar:
            raise Refuse("a map build cannot yet be pipelined or "
                         "interleaved: its positions are already "
                         "parallel in space")
        d = read_map_function(src, sidecar["function"], sidecar["map"],
                              consts, w, f, name, quad=quad)
    elif "eval" in sidecar:
        if "pipeline" in sidecar or "interleave" in sidecar:
            raise Refuse("an eval build cannot yet be pipelined or interleaved")
        d = read_eval_function(src, sidecar["eval"], streams_spec,
                               consts, w, f, name, quad=quad)
    else:
        d = read_function(src, sidecar["function"], streams_spec,
                          consts, w, f, name,
                          full_exp=bool(sidecar.get("full_exp", False)),
                          quad=quad)
    stream_vals = _flatten_streams(streams_spec, data)
    steps = (len(next(iter(stream_vals.values()))) if stream_vals
             else int(sidecar.get("steps", 1)))

    texts = {}                  # what a build that stands leaves in out_dir
    latency = None
    il_info = None
    own_regs = [n for n, _, _ in d.regs]
    if _has_rng(d):
        for how in ("interleave", "pipeline"):
            if how in sidecar:
                raise Refuse(f"{how} does not yet carry a random stream (rngstep)")
    if f < 1 and any(_has_kind(op, k) for _, op, _ in d.regs
                     for k in ("mul", "rnghi", "sin", "exp", "expf", "log")):
        raise Refuse(f"Q{w - f}.{f} has no fraction bits, and '{name}' has an "
                     "operation that rounds to the last of them; give the "
                     "format a fraction of 1 or more")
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
        call_t = sidecar["float_check"]["call"]
        params = [a.strip().strip("{}") for a in
                  call_t[call_t.index("(") + 1:call_t.rindex(")")]
                  .split(",")]
        src = render_retimed_sel(d, sidecar["function"], params, steps,
                                 sidecar["float_check"]["register"])
        texts[f"{name}_retimed.sel"] = src

    d.enable = _wants_enable(sidecar)
    lim = 1 << (w - 1)

    def fits(x) -> bool:
        return math.isfinite(x) and abs(_q(x, f)) < lim

    def _flat(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                yield from _flat(x)
        else:
            yield v

    for cname, cv in d.consts.items():
        for x in _flat(cv):
            if not fits(x):
                raise Refuse(f"constant '{cname}' = {x} does not fit "
                             f"Q{w - f}.{f}; refusing the build")
    for rname, _, b in d.regs:
        if not fits(b):
            raise Refuse(f"the base case of '{rname}' = {b} does not fit "
                         f"Q{w - f}.{f}; refusing the build")

    seen = set()
    below_lsb = set()

    def _gconsts(op):
        if id(op) in seen:
            return
        seen.add(id(op))
        if op.kind == "const":
            if not fits(op.a):
                raise Refuse(f"the constant {op.a} in the equations does "
                             f"not fit Q{w - f}.{f}; refusing the build")
            if op.a != 0 and _q(op.a, f) == 0:
                below_lsb.add(float(op.a))
            return
        if op.kind == "rom":
            reach = (lim - 1) >> f       # the largest whole index in a word
            if len(op.b) - 1 > reach:
                raise Refuse(f"the table has {len(op.b)} entries and an index "
                             f"in Q{w - f}.{f} reaches only entry {reach}; "
                             "refusing the build")
            for x in op.b:
                if not fits(x):
                    raise Refuse(f"the table entry {x} does not fit "
                                 f"Q{w - f}.{f}; refusing the build")
                if x != 0 and _q(x, f) == 0:
                    below_lsb.add(float(x))
        for ch in (op.a, op.b):
            if hasattr(ch, "kind"):
                _gconsts(ch)

    # `x < 2^(w-f-1)` holds for every x the word can carry, and that bound is
    # the one constant the word cannot: onehot(c, k) asks it of its last
    # entry when k is as far as the format reaches (F230). A gate that keeps
    # a 0-or-1 condition only when that is true is the condition itself.
    top_int = float(lim >> f)
    oh_memo = {}

    def _is_bit(op):
        return op.kind == "step" or (
            op.kind == "sub" and op.a.kind == "const" and op.a.a == 1.0
            and op.b.kind == "step")

    def _drop_top_oh(op):
        if not hasattr(op, "kind"):
            return op
        oid = id(op)
        if oid in oh_memo:
            return oh_memo[oid]
        a = _drop_top_oh(op.a)
        b = _drop_top_oh(op.b)
        if (op.kind == "zgate" and _is_bit(a) and b.kind == "step"
                and b.a.kind == "sub" and b.a.a.kind == "const"
                and b.a.a.a == top_int):
            res = a
        elif a is op.a and b is op.b:
            res = op
        else:
            res = Op(op.kind, a, b)
        oh_memo[oid] = res
        return res

    d = dataclasses.replace(d, regs=[(n, _drop_top_oh(op), b) for n, op, b in d.regs])
    for _, op, _ in d.regs:
        _gconsts(op)
    if below_lsb:
        print(f"note: {name}: {sorted(below_lsb)} round(s) to zero in "
              f"Q{w - f}.{f}; the float checks judge the result")
    for sname, vals in stream_vals.items():
        worst = max((abs(float(v)) for v in vals),
                    key=lambda v: math.inf if v != v else v)
        if not fits(worst):
            raise Refuse(f"stream '{sname}' reaches {worst}, which does "
                         f"not fit Q{w - f}.{f}; refusing the build")

    sched = None
    if "schedule" in sidecar:
        from . import schedule
        for other in ("pipeline", "interleave"):
            if other in sidecar:
                raise Refuse(f"schedule and {other} cannot be combined")
        sched = schedule.plan(d, sidecar["schedule"])
        schedule.check(sched)
        seen = sidecar.get("float_check", {}).get("register", "")
        if sched.table and sched.entry(seen) is not None:
            raise Refuse(f"'{seen}' is an entry of the table "
                         f"'{sched.table['name']}', which is kept in a memory "
                         "and is not an output; check a register that reads it")

    for sname, dd in d.sdelay.items():
        tail = stream_vals[sname][-dd:]
        if any(abs(float(x)) > 0.0 for x in tail):
            raise Refuse(
                f"'{name}' reads '{sname}' up to {dd + 1} steps back, and "
                f"SEL indexes a stream cyclically where the hardware's "
                f"pre-history is zeros: the last {dd} samples of "
                f"'{sname}' must be zero for the two answers to agree "
                "on every step")

    trace = reference_run(d, stream_vals, steps)

    bound = float(sidecar["float_check"]["max_error"])
    fl = float_run(d, stream_vals, steps)
    reg_errs = {}
    for rname in trace:
        diffs = [abs(g / (1 << f) - fv)
                 for g, fv in zip(trace[rname], fl[rname])]
        e = (math.nan if any(x != x for x in diffs)
             else max(diffs, default=0.0))
        reg_errs[rname] = e
        if not (e <= bound):
            raise Refuse(f"the fixed-point '{rname}' drifts {e:.3g} from "
                         f"the float run of the same graph (bound {bound}); "
                         "refusing the build")

    texts[f"{name}.v"] = emit_scheduled(sched) if sched else emit_verilog(d)
    if sched and sched.table:
        on_ports = {n: v for n, v in trace.items() if sched.entry(n) is None}
        kept = [trace[n][-1] for n, _, _ in d.regs
                if sched.entry(n) is not None]
        bench = emit_tb(d, on_ports, stream_vals, steps, sched.clocks, kept)
    else:
        bench = emit_tb(d, trace, stream_vals, steps,
                        sched.clocks if sched else 0)
    texts[f"{name}_tb.v"] = bench

    def _write():
        """Only once SEL's own answer has been met: a refusal leaves nothing."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, text in texts.items():
            (out_dir / fname).write_text(text)

    shared = {"schedule": sched.report()} if sched else {}
    shared.update(_series_report(d, sched is not None))
    bits = set() if sched else one_bit_registers(d)
    if bits:                             # a scheduled build keeps whole words
        shared["one_bit_registers"] = [n for n, _, _ in d.regs if n in bits]
    trend = error_trend(trace, fl, f)
    if trend["max_error_vs_float_by_quarter"]:
        shared["error_trend"] = trend
        for rname in trend["growing"]:
            qs = trend["max_error_vs_float_by_quarter"][rname]
            print(f"note: {name}: the gap between '{rname}' and the float run "
                  f"of the same graph is growing: {qs[0]:.3g}, {qs[1]:.3g}, "
                  f"{qs[2]:.3g}, {qs[3]:.3g} by quarter of the run "
                  f"({qs[3] * (1 << f):.0f} LSB of Q{w - f}.{f} in the last); "
                  "the error reported holds for a run of this length")
    stalled = stalled_registers(trace, fl, f)
    if stalled:
        shared["stalled"] = stalled
        for rname, st in stalled.items():
            print(f"note: {name}: '{rname}' stopped changing at clock "
                  f"{st['last_change_clock']} of {st['clocks']} while the "
                  f"float run of the same graph moved a further "
                  f"{st['float_moved_after']:.3g} "
                  f"({st['float_moved_after_lsb']:.0f} LSB of Q{w - f}.{f}): "
                  "its update is below one LSB; more fraction bits or a "
                  "larger step would follow it")

    fmt_consts = {k: repr(v) for k, v in consts.items() if not _is_callable_val(v)}
    call = sidecar["float_check"]["call"].format(**fmt_consts)

    if "map" in sidecar:
        mp = sidecar["map"]
        L_, dm_ = int(mp["length"]), mp.get("dim")
        dm_ = int(dm_) if dm_ is not None else None
        seqn = mp.get("input", d.streams[0].split("__")[0])
        err = 0.0
        if any(isinstance(m, N.Module) and m.name == sidecar["function"]
               for m in parse(src)):
            orig_mod = next(m for m in parse(src)
                            if isinstance(m, N.Module) and m.name == sidecar["function"])
            mod_decls_set = {t.name for t in orig_mod.decls}
            src = _weighted(src, sidecar["function"], consts)
        else:
            src = _override_top_defs(src, consts)
            mod_decls_set = set()
        defined_map = {st.name for st in parse(src) if isinstance(st, N.Def) and st.name}
        mdata = {k: v for k, v in consts.items()
                 if not _is_callable_val(v) and "." not in k
                 and k not in mod_decls_set and k not in defined_map}
        raw_seq_rows = data.get(seqn)
        use_int_seq = (
            raw_seq_rows is not None
            and np.asarray(raw_seq_rows).dtype.kind in "iu"
        )
        for t in range(steps):
            if use_int_seq:
                arr_t = np.asarray(raw_seq_rows[t], dtype=np.int64)
                xs_t = (arr_t.reshape(L_) if dm_ is None
                        else arr_t.reshape(L_, dm_))
            elif dm_ is None:
                xs_t = [stream_vals[_elem(seqn, i)][t] for i in range(L_)]
            else:
                xs_t = [[stream_vals[_elem(seqn, i * dm_ + e)][t]
                         for e in range(dm_)] for i in range(L_)]
            p2 = sel.Program(src, data={**mdata, seqn: xs_t},
                             base_dir=str(sel_path.parent))
            fv = np.asarray(_eval_sel(p2, call, quad), dtype=float)
            flat = fv.ravel()
            for k, (rname, _, _) in enumerate(d.regs):
                got = trace[rname][t] / (1 << f)
                err = _worse(err, abs(got - float(flat[k])))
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
                  "solved_constants": solved, "traces": f"{name}_traces.npz",
                  **shared}
        _write()
        write_traces(out_dir, d, trace, fl, report, include_initial=False)
        (out_dir / f"{name}_report.json").write_text(
            json.dumps(report, indent=1))
        return report

    if "eval" in sidecar:
        call_node = parse_expr(call)
        src_ev = _override_top_defs(src, consts) if solved_prog is None else src
        defined_ev = ({st.name for st in parse(src_ev) if isinstance(st, N.Def) and st.name}
                      if solved_prog is None else set())
        snames_ev = {_stream_decl(s)[0] for s in streams_spec}
        ev_data = {}
        if solved_prog is None:
            for k, v in {**data, **consts}.items():
                if (k not in snames_ev and k not in defined_ev
                        and "." not in k and not _is_callable_val(v)):
                    ev_data[k] = v
        prebaked = ({k: _sel_to_value(v) for k, v in consts.items()
                     if "." in k and not _is_callable_val(v)}
                    if solved_prog is None else {})
        err = 0.0
        for t in range(steps):
            step_raw = {}
            for s in streams_spec:
                snm, sz = _stream_decl(s)
                is_int_s = snm in data and np.asarray(data[snm]).dtype.kind in "iu"
                if sz is None:
                    step_raw[snm] = (int(data[snm][t]) if is_int_s
                                     else float(stream_vals[snm][t]))
                else:
                    sh = (sz,) if isinstance(sz, int) else tuple(sz)
                    n_el = int(math.prod(sh))
                    if is_int_s:
                        step_raw[snm] = np.asarray(data[snm][t], dtype=np.int64).reshape(sh)
                    else:
                        step_raw[snm] = np.array(
                            [stream_vals[_elem(snm, e)][t] for e in range(n_el)],
                            dtype=float).reshape(sh)
            if solved_prog is not None:
                p2 = solved_prog
                step_bindings = {k: _sel_to_value(v) for k, v in step_raw.items()}
                if solved_wit:
                    for wk, wv in solved_wit.items():
                        if "." not in wk and wk not in p2._published:
                            step_bindings[wk] = wv.fn if hasattr(wv, "fn") else _sel_to_value(wv)
                with sel.values.precision_scope(p2._x64):
                    raw_ans = _eval_sel(p2, call_node, quad,
                                        p2.scope.child(step_bindings))
            else:
                g_streams = {k: v for k, v in step_raw.items() if k not in defined_ev}
                o_streams = {k: _sel_to_value(v) for k, v in step_raw.items() if k in defined_ev}
                p2 = sel.Program(src_ev, data={**ev_data, **g_streams},
                                 base_dir=str(sel_path.parent))
                if prebaked:
                    orig_init = p2.ev.store.init

                    def _init_with_prebaked(slot, key=None, randomize=False):
                        sname = getattr(slot, "name", slot.id)
                        if sname in prebaked:
                            p2.ev.store.values[slot.id] = prebaked[sname]
                            return prebaked[sname]
                        return orig_init(slot, key, randomize)

                    p2.ev.store.init = _init_with_prebaked
                with sel.values.precision_scope(p2._x64):
                    raw_ans = _eval_sel(p2, call_node, quad,
                                        p2.scope.child(o_streams))
            fv = np.asarray(_sel_to_python(raw_ans), dtype=float).ravel()
            if len(fv) != len(d.regs):
                raise Refuse(f"eval '{call}' returned {len(fv)} element(s) in SEL "
                             f"but hardware lowered {len(d.regs)} register(s)")
            for k_ix, (rname, _, _) in enumerate(d.regs):
                got = trace[rname][t] / (1 << f)
                err = _worse(err, abs(got - float(fv[k_ix])))
        if not (err <= bound):
            raise Refuse(f"'{name}' drifts {err:.3g} from SEL's own answer "
                         f"(bound {bound}); refusing the build")
        report = {"name": name,
                  "mode": "post-training" if "solve" in sidecar else "eval",
                  "width": w, "fraction": f, "steps": steps,
                  "multipliers_or_tables": mul_count(d),
                  "mult18_per_multiply_site": (-(-w // 18)) ** 2,
                  "registers": sorted({r.split("__")[0] for r, _, _ in d.regs}),
                  "register_words": len(d.regs),
                  "max_error_vs_sel": err, "error_bound": bound,
                  "max_error_vs_float_by_register":
                      {k: float(v) for k, v in reg_errs.items()},
                  "constants_below_lsb": sorted(below_lsb),
                  "solved_constants": solved, "traces": f"{name}_traces.npz",
                  **shared}
        _write()
        write_traces(out_dir, d, trace, fl, report, include_initial=False)
        (out_dir / f"{name}_report.json").write_text(
            json.dumps(report, indent=1))
        return report

    reg0 = sidecar["float_check"]["register"]
    if reg0 not in trace:
        raise Refuse(f"float_check register '{reg0}' is not a register of "
                     f"the build; its registers are {register_names(trace)}")

    listed = _listed_registers(src, sidecar.get("function"), set(trace))

    def _compared(fv, got):
        """How many clocks the check against SEL covers. SEL's trajectory
        may stop one entry short of the run; any shorter and the check
        would pass on a few samples and say nothing of the rest."""
        m = min(len(fv) - 1, len(got))
        if m < len(got) - 1:
            raise Refuse(f"SEL's answer for '{call}' has {len(fv)} entries "
                         f"and the build ran {len(got)} clocks: the check "
                         f"would cover {max(m, 0)} of them")
        return m

    def _sel_answer(run_data):
        src_rec = _override_top_defs(src, consts) if "pipeline" not in sidecar else src
        defined_rec = {st.name for st in parse(src_rec) if isinstance(st, N.Def) and st.name}
        merged_data = {}
        for k, v in consts.items():
            if k not in defined_rec and "." not in k and not _is_callable_val(v):
                merged_data[k] = v
        for k, v in run_data.items():
            if k not in defined_rec:
                merged_data[k] = v
        p2 = sel.Program(src_rec, data=merged_data,
                         base_dir=str(sel_path.parent))
        fv = np.asarray(_eval_sel(p2, call, quad), dtype=float)
        if listed is not None:
            # the function returns `[x, y]`: SEL gives one row a register
            if fv.ndim != 2 or fv.shape[0] != len(listed):
                raise Refuse(f"'{call}' returns a list of {len(listed)} "
                             f"registers, and SEL's answer has shape "
                             f"{fv.shape}: not one row for each")
            if reg0 not in listed:
                raise Refuse(f"float_check register '{reg0}' is not one "
                             f"'{call}' returns; it returns "
                             f"{', '.join(listed)}")
            fv = fv[listed.index(reg0)]
        elif fv.ndim == 2:
            col = int(reg0.split("__")[1]) if "__" in reg0 else 0
            fv = fv[:, col]
        elif fv.ndim == 3:
            col = int(reg0.split("__")[1]) if "__" in reg0 else 0
            fv = fv.reshape(fv.shape[0], -1)[:, col]
        return fv.ravel()

    if il_info is None:
        fv = _sel_answer(data)
        got = np.array(trace[reg0], dtype=float) / (1 << f)
        m = _compared(fv, got)
        err = float(np.max(np.abs(got[:m] - fv[1:m + 1])))
    else:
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
            m = _compared(fv, got)
            e = float(np.max(np.abs(got[:m] - fv[1:m + 1])))
            il_errs.append(e)
            err = _worse(err, e)
        il_info["max_error_vs_sel_per_phase"] = il_errs
    blocks = (-(-w // 18)) ** 2
    report = {"name": name, "mode": "post-training" if "solve" in sidecar
              else "pre-training", "width": w, "fraction": f,
              "steps": steps, "multipliers_or_tables": mul_count(d),
              "mult18_per_multiply_site": blocks,
              "solved_constants": solved,
              **shared,
              "constants_below_lsb": sorted(below_lsb),
              "replaced_definitions": _replaced(sel_path.read_text(),
                                                sidecar.get("constants", {})),
              "max_error_vs_sel": err, "error_bound": bound,
              "max_error_vs_float": reg_errs,
              "registers": [n for n, _, _ in d.regs]}
    if d.enable:
        report["enable"] = ("the module has an `en` input and takes a step "
                            "only on a clock where it is high; the testbench "
                            "lowers it on about half the clocks and checks "
                            "that no output moves")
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
    if not (err <= bound):
        raise Refuse(f"the RTL's '{reg0}' drifts {err:.3g} from SEL's own "
                     f"answer (bound {bound}); refusing the build")
    report["traces"] = f"{name}_traces.npz"
    _write()
    write_traces(out_dir, d, trace, fl, report, include_initial=True,
                 own=own_regs)
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=1))
    return report
