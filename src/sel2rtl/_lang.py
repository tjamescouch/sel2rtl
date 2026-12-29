"""_lang: complete SEL expression, N-D tensor, prelude, closure, and Op-DAG AD
lowering helpers for sel2rtl.slice.

This module builds scalar Op DAGs (and nested Python lists of Ops for N-D
tensors) only; it never emits Verilog (src/sel2rtl/slice.py is the sole
Verilog emitter per THESIS.md T3).
"""
from __future__ import annotations

import itertools
import math
import pathlib

import numpy as np
import sel
import sel.nodes as N
from sel.builtins import FUNCTIONS as _SEL_BUILTINS
from sel.parser import parse

_PRELUDE_PATH = pathlib.Path(sel.__file__).resolve().parent / "prelude.sel"
_PRELUDE_MOD = parse(_PRELUDE_PATH.read_text())

_VAR_COUNTER = itertools.count(1)


# --------------------------------------------------------- N-D tensor shapes
def vshape(v):
    """None for a scalar Op; (d0, d1, ...) tuple of ints for an N-D tensor."""
    if not isinstance(v, list):
        return None
    if not v:
        return (0,)
    sub = vshape(v[0])
    return (len(v),) if sub is None else (len(v),) + sub


def flat_ops(v) -> list:
    out: list = []

    def _walk(x):
        if isinstance(x, list):
            for it in x:
                _walk(it)
        else:
            out.append(x)

    _walk(v)
    return out


def unflatten_ops(flat: list, shape: tuple[int, ...] | None):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat[:shape[0]])
    step = int(math.prod(shape[1:]))
    return [unflatten_ops(flat[i * step:(i + 1) * step], shape[1:])
            for i in range(shape[0])]


def emap(fn, v):
    if isinstance(v, list):
        return [emap(fn, x) for x in v]
    return fn(v)


def broadcast_zip2(a, b, fn, refuse_cls, where_of: str, what: str):
    """Full NumPy right-aligned N-D broadcasting over scalar/nested-list Ops."""
    sa, sb = vshape(a), vshape(b)
    if sa is None and sb is None:
        return fn(a, b)
    if sa is None:
        return emap(lambda y: fn(a, y), b)
    if sb is None:
        return emap(lambda x: fn(x, b), a)
    nd = max(len(sa), len(sb))
    pa = (1,) * (nd - len(sa)) + sa
    pb = (1,) * (nd - len(sb)) + sb
    out_sh = []
    for da, db in zip(pa, pb):
        if da == db:
            out_sh.append(da)
        elif da == 1:
            out_sh.append(db)
        elif db == 1:
            out_sh.append(da)
        else:
            sh_a = f"[{sa[0]}]" if len(sa) == 1 else str(sa)
            sh_b = f"[{sb[0]}]" if len(sb) == 1 else str(sb)
            raise refuse_cls(
                f"shape mismatch in {what} (in the definition of "
                f"'{where_of}'): {sh_a} against {sh_b}")

    def _pad(v, orig_len):
        for _ in range(nd - orig_len):
            v = [v]
        return v

    va = _pad(a, len(sa))
    vb = _pad(b, len(sb))

    def _rec(xa, xb, axis):
        n_ = out_sh[axis]
        na_, nb_ = pa[axis], pb[axis]
        if axis == nd - 1:
            return [fn(xa[i if na_ > 1 else 0], xb[i if nb_ > 1 else 0])
                    for i in range(n_)]
        return [_rec(xa[i if na_ > 1 else 0], xb[i if nb_ > 1 else 0], axis + 1)
                for i in range(n_)]

    return _rec(va, vb, 0)


def const_shape(v):
    if not isinstance(v, (list, tuple)):
        return None
    if not v:
        return (0,)
    sub = const_shape(v[0])
    return (len(v),) if sub is None else (len(v),) + sub


def to_nested_floats(v):
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return float(v.item())
        return to_nested_floats(v.tolist())
    if isinstance(v, (list, tuple)):
        return [to_nested_floats(x) for x in v]
    return float(v)


def const_entry(v):
    """Classify a constant value into slice's ctx tag format."""
    nf = to_nested_floats(v)
    sh = const_shape(nf)
    if sh is None:
        return ("const", float(nf))
    if len(sh) == 1:
        return ("constv", nf)
    if len(sh) == 2:
        return ("constm", nf)
    if len(sh) == 3:
        return ("const3", nf)
    return ("constn", sh, nf)


def entry_to_floats(k):
    tag = k[0]
    if tag == "const":
        return k[1]
    if tag in ("constv", "constm", "const3"):
        return k[1]
    if tag == "constn":
        return k[2]
    return None


def floats_to_ops(nf, op_cls):
    if isinstance(nf, list):
        return [floats_to_ops(x, op_cls) for x in nf]
    return op_cls("const", float(nf))


# ------------------------------------------------ contractions & matmul
def sumtree(terms, op_cls):
    if not terms:
        return op_cls("const", 0.0)
    terms = list(terms)
    while len(terms) > 1:
        terms = [op_cls("add", terms[i], terms[i + 1])
                 if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    return terms[0]


def tensordot_1(a, b, mk_mul, op_cls, refuse_cls, where_of: str, what: str):
    """Contract last axis of `a` with first axis of `b` (jnp.tensordot(a, b, 1))."""
    sa, sb = vshape(a), vshape(b)
    if sa is None or sb is None:
        return broadcast_zip2(a, b, mk_mul, refuse_cls, where_of, what)
    if sa[-1] != sb[0]:
        if len(sa) == 2 and len(sb) == 1:
            raise refuse_cls(
                f"a {sa[0]}x{sa[1]} matrix applied to a [{sb[0]}] vector "
                f"(in the definition of '{where_of}')")
        raise refuse_cls(
            f"shape mismatch in {what} (in the definition of '{where_of}'): "
            f"{sa} against {sb}")
    K = sa[-1]
    lead_sh = sa[:-1]
    trail_sh = sb[1:]

    # Flatten leading axes of `a` to list of length-K vectors
    fa = flat_ops(a)
    n_lead = int(math.prod(lead_sh)) if lead_sh else 1
    a_vecs = [fa[i * K:(i + 1) * K] for i in range(n_lead)]

    # Flatten trailing axes of `b` to (K, n_trail)
    fb = flat_ops(b)
    n_trail = int(math.prod(trail_sh)) if trail_sh else 1
    b_rows = [fb[k * n_trail:(k + 1) * n_trail] for k in range(K)]

    out_flat = []
    for av in a_vecs:
        for j in range(n_trail):
            terms = []
            for k in range(K):
                p = mk_mul(av[k], b_rows[k][j])
                if not (p.kind == "const" and p.a == 0.0):
                    terms.append(p)
            out_flat.append(sumtree(terms, op_cls))

    out_sh = lead_sh + trail_sh
    return unflatten_ops(out_flat, out_sh)


def contract_ops(a, b, mk_mul, op_cls, refuse_cls, where_of: str):
    """SEL `.` operator: scalar product, full inner product if same shape,
    else 1-axis tensordot."""
    sa, sb = vshape(a), vshape(b)
    if sa is None or sb is None:
        return broadcast_zip2(a, b, mk_mul, refuse_cls, where_of, "'.'")
    if sa == sb:
        fa, fb = flat_ops(a), flat_ops(b)
        return sumtree([mk_mul(x, y) for x, y in zip(fa, fb)], op_cls)
    if len(sa) == 1 and len(sb) == 1:
        raise refuse_cls(
            f"'.' needs two vectors of one length (in the definition of "
            f"'{where_of}')")
    return tensordot_1(a, b, mk_mul, op_cls, refuse_cls, where_of, "'.'")


# --------------------------------------------------------- scalar math ops
def abs_op(x, op_cls):
    return op_cls("add", op_cls("relu", x), op_cls("relu", op_cls("neg", x)))


def cmp_op(op_name: str, a, b, op_cls):
    """All 6 SEL comparisons returning 1.0 or 0.0 via Op('step', ...)."""
    one = op_cls("const", 1.0)
    if op_name == ">":
        if b.kind == "const" and b.a == 0.0:
            return op_cls("step", a)
        return op_cls("step", op_cls("sub", a, b))
    if op_name == "<":
        if a.kind == "const" and a.a == 0.0:
            return op_cls("step", b)
        return op_cls("step", op_cls("sub", b, a))
    if op_name == ">=":
        return op_cls("sub", one, cmp_op("<", a, b, op_cls))
    if op_name == "<=":
        return op_cls("sub", one, cmp_op(">", a, b, op_cls))
    if op_name == "!=":
        d = a if (b.kind == "const" and b.a == 0.0) else op_cls("sub", a, b)
        return op_cls("add", op_cls("step", d), op_cls("step", op_cls("neg", d)))
    if op_name == "=":
        return op_cls("sub", one, cmp_op("!=", a, b, op_cls))
    raise AssertionError(op_name)


def select_scalar(cond, a, b, op_cls):
    if cond.kind == "const":
        return a if cond.a != 0.0 else b
    if a is b:
        return a
    is_nz = cmp_op("!=", cond, op_cls("const", 0.0), op_cls)
    is_z = op_cls("sub", op_cls("const", 1.0), is_nz)
    ta = op_cls("const", 0.0) if (a.kind == "const" and a.a == 0.0) else op_cls("zgate", cond, a)
    tb = op_cls("const", 0.0) if (b.kind == "const" and b.a == 0.0) else op_cls("zgate", is_z, b)
    if ta.kind == "const" and ta.a == 0.0:
        return tb
    if tb.kind == "const" and tb.a == 0.0:
        return ta
    return op_cls("add", ta, tb)


def select_ops(cond, a, b, op_cls, refuse_cls, where_of: str):
    ab = broadcast_zip2(
        a, b, lambda x, y: (x, y), refuse_cls, where_of, "'select'")
    if not isinstance(ab, tuple) and not isinstance(ab, list):
        raise AssertionError(ab)

    def _pair_shape(p):
        if isinstance(p, tuple):
            return None
        sub = _pair_shape(p[0])
        return (len(p),) if sub is None else (len(p),) + sub

    sc = vshape(cond)
    sp = _pair_shape(ab)
    if sc is None and sp is None:
        return select_scalar(cond, ab[0], ab[1], op_cls)
    if sc is None:
        def _map_pair(p):
            if isinstance(p, tuple):
                return select_scalar(cond, p[0], p[1], op_cls)
            return [_map_pair(it) for it in p]
        return _map_pair(ab)
    # Broadcast cond against a and b separately via zgate
    nz = emap(lambda c: cmp_op("!=", c, op_cls("const", 0.0), op_cls), cond)
    iz = emap(lambda c: op_cls("sub", op_cls("const", 1.0), c), nz)
    ga = broadcast_zip2(cond, a, lambda c, x: op_cls("zgate", c, x),
                        refuse_cls, where_of, "'select'")
    gb = broadcast_zip2(iz, b, lambda c, y: op_cls("zgate", c, y),
                        refuse_cls, where_of, "'select'")
    return broadcast_zip2(ga, gb, lambda x, y: op_cls("add", x, y),
                          refuse_cls, where_of, "'select'")


def ipow_pos(x, n: int, op_cls):
    """Exact binary exponentiation for n >= 1 (preserves x*x for n == 2)."""
    if n == 1:
        return x
    if n == 2:
        return op_cls("mul", x, x)
    half = ipow_pos(x, n >> 1, op_cls)
    sq = op_cls("mul", half, half)
    return op_cls("mul", sq, x) if (n & 1) else sq


def _abs_from_right(x, op_cls):
    """|x| again, with slope 1 at 0 where abs has 0. For functions that are
    smooth at 0 but computed from |x|: their slope there is the one from the
    right."""
    n = op_cls("relu", op_cls("neg", x))
    return op_cls("add", op_cls("add", x, n), n)


def tanh_op(x, op_cls):
    ax = _abs_from_right(x, op_cls)
    e = op_cls("exp", op_cls("mul", op_cls("const", -2.0), ax))
    one = op_cls("const", 1.0)
    mag = op_cls("div", op_cls("sub", one, e), op_cls("add", one, e))
    ge0 = cmp_op(">=", x, op_cls("const", 0.0), op_cls)
    return select_scalar(ge0, mag, op_cls("neg", mag), op_cls)


def sigmoid_op(x, op_cls):
    ax = _abs_from_right(x, op_cls)
    e = op_cls("exp", op_cls("neg", ax))
    one = op_cls("const", 1.0)
    ge0 = cmp_op(">=", x, op_cls("const", 0.0), op_cls)
    num = select_scalar(ge0, one, e, op_cls)
    return op_cls("div", num, op_cls("add", one, e))


def softplus_op(x, op_cls):
    ax = _abs_from_right(x, op_cls)
    e = op_cls("exp", op_cls("neg", ax))
    up = op_cls("add", x, op_cls("relu", op_cls("neg", x)))     # relu, as above
    return op_cls("add", up,
                  op_cls("log", op_cls("add", op_cls("const", 1.0), e)))


def atan2_op(y, x, op_cls):
    """4-quadrant atan2(y, x) via [5/4] rational Chebyshev fit (< 2.5e-7)."""
    ax, ay = _abs_from_right(x, op_cls), _abs_from_right(y, op_cls)
    over = op_cls("relu", op_cls("sub", ay, ax))
    mx, mn = op_cls("add", ax, over), op_cls("sub", ay, over)
    mx_pos = op_cls("step", mx)
    z = op_cls("zgate", mx_pos, op_cls("div", mn, mx))
    z2 = op_cls("mul", z, z)
    a0 = op_cls("const", 0.999997120475)
    a1 = op_cls("const", 0.652633701428)
    a2 = op_cls("const", 0.039977107238)
    b1 = op_cls("const", 0.985888490640)
    b2 = op_cls("const", 0.169206498643)
    num = op_cls("mul", z, op_cls("add", a0, op_cls("mul", z2, op_cls("add", a1, op_cls("mul", a2, z2)))))
    den = op_cls("add", op_cls("const", 1.0), op_cls("mul", z2, op_cls("add", b1, op_cls("mul", b2, z2))))
    at = op_cls("div", num, den)
    a1_ = select_scalar(cmp_op(">", ay, ax, op_cls),
                        op_cls("sub", op_cls("const", math.pi / 2.0), at), at, op_cls)
    a2_ = select_scalar(cmp_op("<", x, op_cls("const", 0.0), op_cls),
                        op_cls("sub", op_cls("const", math.pi), a1_), a1_, op_cls)
    return select_scalar(cmp_op("<", y, op_cls("const", 0.0), op_cls),
                         op_cls("neg", a2_), a2_, op_cls)


def erf_op(x, op_cls):
    """Abramowitz & Stegun 7.1.26 erf(x) (< 1.5e-7 across R)."""
    ax = _abs_from_right(x, op_cls)
    one = op_cls("const", 1.0)
    t = op_cls("div", one, op_cls("add", one, op_cls("mul", op_cls("const", 0.3275911), ax)))
    c1 = op_cls("const", 0.254829592)
    c2 = op_cls("const", -0.284496736)
    c3 = op_cls("const", 1.421413741)
    c4 = op_cls("const", -1.453152027)
    c5 = op_cls("const", 1.061405429)
    p = op_cls("mul", t, op_cls("add", c1, op_cls("mul", t, op_cls("add", c2,
        op_cls("mul", t, op_cls("add", c3, op_cls("mul", t, op_cls("add", c4, op_cls("mul", c5, t)))))))))
    e = op_cls("exp", op_cls("neg", op_cls("mul", x, x)))
    mag = op_cls("sub", one, op_cls("mul", p, e))
    ge0 = cmp_op(">=", x, op_cls("const", 0.0), op_cls)
    return select_scalar(ge0, mag, op_cls("neg", mag), op_cls)


def sort_vec(vec: list, op_cls) -> list:
    """Odd-even sorting network over fixed-length 1D list of Ops."""
    arr = list(vec)
    n = len(arr)
    for stage in range(n):
        start = stage & 1
        for i in range(start, n - 1, 2):
            a, b = arr[i], arr[i + 1]
            diff = op_cls("relu", op_cls("sub", a, b))
            arr[i] = op_cls("sub", a, diff)
            arr[i + 1] = op_cls("add", b, diff)
    return arr


def topk_vec(vec: list, k: int, op_cls) -> list:
    """0/1 mask marking the k largest entries of vec (ties broken left-to-right)."""
    n = len(vec)
    # Count for each i how many jBeat i: (v[j] > v[i]) or (v[j] == v[i] and j < i)
    out = []
    for i in range(n):
        beats = []
        for j in range(n):
            if j == i:
                continue
            gt = cmp_op(">", vec[j], vec[i], op_cls)
            if j < i:
                eq = cmp_op("=", vec[j], vec[i], op_cls)
                beats.append(op_cls("add", gt, eq))
            else:
                beats.append(gt)
        rank = sumtree(beats, op_cls)
        out.append(cmp_op("<", rank, op_cls("const", float(k)), op_cls))
    return out


# ---------------------------------------------- Clenshaw Chebyshev series
def clenshaw_1d(coefs, x_op, op_cls):
    """Evaluate sum_k coefs[k] * T_k(x_op) where coefs[k] may be floats, Ops,
    or nested lists (contracting the leading axis)."""
    def _as_op(c):
        if isinstance(c, list):
            return [_as_op(it) for it in c]
        if hasattr(c, "kind"):
            return c
        return op_cls("const", float(c))

    cs = [_as_op(c) for c in coefs]
    n = len(cs)
    if n == 1:
        return cs[0]
    two_x = op_cls("mul", op_cls("const", 2.0), x_op)

    def _add(a, b):
        if isinstance(a, list):
            return [_add(u, v) for u, v in zip(a, b)]
        return op_cls("add", a, b)

    def _sub(a, b):
        if isinstance(a, list):
            return [_sub(u, v) for u, v in zip(a, b)]
        return op_cls("sub", a, b)

    def _mul_x(scale_op, val):
        if isinstance(val, list):
            return [_mul_x(scale_op, it) for it in val]
        return op_cls("mul", scale_op, val)

    b1 = emap(lambda _: op_cls("const", 0.0), cs[0])
    b2 = emap(lambda _: op_cls("const", 0.0), cs[0])
    for ck in reversed(cs[1:]):
        b1, b2 = _sub(_add(ck, _mul_x(two_x, b1)), b2), b1
    return _sub(_add(cs[0], _mul_x(x_op, b1)), b2)


def eval_cheb_witness(cheb_spec, arg_ops: list, op_cls, refuse_cls, where_of: str):
    """Evaluate ("cheb", coefs, domains, out_dim, name) on lowered scalar args."""
    _, coefs, domains, out_dim, cname = cheb_spec
    if len(arg_ops) == 1 and isinstance(arg_ops[0], tuple):
        arg_ops = list(arg_ops[0])
    if len(arg_ops) != len(domains):
        raise refuse_cls(
            f"'{cname}' takes {len(domains)} argument(s), got {len(arg_ops)} "
            f"(in the definition of '{where_of}')")
    # Broadcast arguments if vector/grid arguments are supplied
    norm_args = []
    for (a, b), t_op in zip(domains, arg_ops):
        scale = 2.0 / (b - a)
        shift = -(a + b) / (b - a)
        norm_args.append(
            emap(lambda t: op_cls("add", op_cls("mul", op_cls("const", scale), t),
                                  op_cls("const", shift)), t_op))
    if any(vshape(na) is not None for na in norm_args):
        # Broadcast all arguments to a common grid and evaluate point-by-point
        acc = norm_args[0]
        for na in norm_args[1:]:
            acc = broadcast_zip2(acc, na, lambda u, _: u, refuse_cls, where_of, cname)
        sh = vshape(acc)
        n_pts = int(math.prod(sh))
        bcast = [flat_ops(broadcast_zip2(na, acc, lambda u, _: u, refuse_cls, where_of, cname))
                 for na in norm_args]
        pts = [eval_cheb_point(coefs, [bcast[d][p] for d in range(len(domains))],
                               out_dim, op_cls)
               for p in range(n_pts)]
        if out_dim is not None:
            # shape + (out_dim,)
            return unflatten_ops([x for pt in pts for x in pt], sh + (out_dim,))
        return unflatten_ops(pts, sh)
    return eval_cheb_point(coefs, norm_args, out_dim, op_cls)


def eval_cheb_point(coefs, xs: list, out_dim: int | None, op_cls):
    if out_dim is not None:
        return [eval_cheb_point(coefs[k], xs, None, op_cls)
                for k in range(out_dim)]
    v = coefs
    for x_op in xs:
        v = clenshaw_1d(v, x_op, op_cls)
    return v


# -------------------------------------------- Reverse-mode AD on Op DAGs
def make_var_leaves(template, op_cls):
    """Create fresh Op('__var__', id) leaves matching template's shape,
    returning (var_tree, {var_id: actual_op})."""
    mapping = {}

    def _mk(x):
        if isinstance(x, list):
            return [_mk(it) for it in x]
        vid = next(_VAR_COUNTER)
        vop = op_cls("__var__", vid)
        mapping[vid] = x
        return vop

    return _mk(template), mapping


def subst_vars(tree, mapping: dict, op_cls):
    """Substitute Op('__var__', id) leaves in `tree` with their actual Ops."""
    memo: dict[int, object] = {}

    def _sub(o):
        if isinstance(o, list):
            return [_sub(it) for it in o]
        if not hasattr(o, "kind"):
            return o
        oid = id(o)
        if oid in memo:
            return memo[oid]
        if o.kind == "__var__":
            res = mapping.get(o.a, o)
        elif o.kind in ("const", "in", "reg"):
            res = o
        else:
            na = _sub(o.a) if hasattr(o.a, "kind") else o.a
            nb = _sub(o.b) if hasattr(o.b, "kind") else o.b
            res = o if (na is o.a and nb is o.b) else op_cls(o.kind, na, nb)
        memo[oid] = res
        return res

    return _sub(tree)


def op_grad(root_op, var_tree, op_cls, refuse_cls, where_of: str):
    """Exact reverse-mode automatic differentiation on a scalar Op DAG."""
    if vshape(root_op) is not None:
        raise refuse_cls(
            f"gradient binder '[...] requires a scalar body, got shape "
            f"{vshape(root_op)} (in the definition of '{where_of}')")

    # Topological order of reachable Op nodes (skipping stop-gradient subtrees)
    order = []
    visited = set()

    def _dfs(o):
        if not hasattr(o, "kind") or id(o) in visited:
            return
        visited.add(id(o))
        if o.kind == "sg":
            return
        if hasattr(o.a, "kind"):
            _dfs(o.a)
        if hasattr(o.b, "kind"):
            _dfs(o.b)
        order.append(o)

    _dfs(root_op)

    adjs: dict[int, object] = {id(root_op): op_cls("const", 1.0)}

    def _acc(target, term):
        if not hasattr(target, "kind") or target.kind == "sg":
            return
        if term.kind == "const" and term.a == 0.0:
            return
        tid = id(target)
        prev = adjs.get(tid)
        if prev is None or (prev.kind == "const" and prev.a == 0.0):
            adjs[tid] = term
        else:
            adjs[tid] = op_cls("add", prev, term)

    def _mul(a, b):
        if a.kind == "const":
            if a.a == 0.0:
                return op_cls("const", 0.0)
            if a.a == 1.0:
                return b
            if a.a == -1.0:
                return op_cls("neg", b)
        if b.kind == "const":
            if b.a == 0.0:
                return op_cls("const", 0.0)
            if b.a == 1.0:
                return a
            if b.a == -1.0:
                return op_cls("neg", a)
        return op_cls("mul", a, b)

    for o in reversed(order):
        adj = adjs.get(id(o))
        if adj is None or (adj.kind == "const" and adj.a == 0.0):
            continue
        k = o.kind
        if k in ("const", "in", "reg", "__var__", "step", "floor", "sg", "rom",
                 "rngstep", "rngunit"):
            continue
        elif k == "add":
            _acc(o.a, adj)
            _acc(o.b, adj)
        elif k == "sub":
            _acc(o.a, adj)
            _acc(o.b, op_cls("neg", adj))
        elif k == "neg":
            _acc(o.a, op_cls("neg", adj))
        elif k == "mul":
            _acc(o.a, _mul(adj, o.b))
            _acc(o.b, _mul(adj, o.a))
        elif k == "div":
            da = op_cls("div", adj, o.b)
            db = op_cls("neg", op_cls("div", _mul(adj, o), o.b))
            _acc(o.a, da)
            _acc(o.b, db)
        elif k == "relu":
            _acc(o.a, op_cls("zgate", op_cls("step", o.a), adj))
        elif k == "zgate":
            _acc(o.b, op_cls("zgate", o.a, adj))
        elif k == "sqrt":
            pos = op_cls("step", o.a)
            denom = op_cls("mul", op_cls("const", 2.0), o)
            _acc(o.a, op_cls("zgate", pos, op_cls("div", adj, denom)))
        elif k == "sin":
            cos_a = op_cls("sin", op_cls("add", o.a, op_cls("const", math.pi / 2.0)))
            _acc(o.a, _mul(adj, cos_a))
        elif k in ("exp", "expf"):
            _acc(o.a, _mul(adj, o))
        elif k == "log":
            _acc(o.a, op_cls("div", adj, o.a))
        else:
            raise refuse_cls(f"cannot differentiate op '{k}' in '{where_of}'")

    def _collect(vt):
        if isinstance(vt, list):
            return [_collect(it) for it in vt]
        return adjs.get(id(vt), op_cls("const", 0.0))

    return _collect(var_tree)


# ----------------------------------------- Free Einstein index discovery
def free_rhs_indices(expr, bound_names: set[str]) -> list[str]:
    """Find names that appear ONLY inside Index.args (Einstein summation
    convention, e.g. `i, m` in `layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]`),
    preserving first-seen order."""
    in_idx: list[str] = []
    outside: set[str] = set()

    def _walk(e, scope: set[str], inside_idx: bool):
        if e is None or isinstance(e, (str, int, float, bool)):
            return
        if isinstance(e, (list, tuple)):
            for x in e:
                _walk(x, scope, inside_idx)
            return
        if isinstance(e, N.Name):
            if e.id not in scope:
                if inside_idx:
                    if e.id not in in_idx:
                        in_idx.append(e.id)
                else:
                    outside.add(e.id)
            return
        if isinstance(e, N.Index):
            _walk(e.base, scope, False)
            for a in e.args:
                _walk(a, scope, True)
            return
        if isinstance(e, N.Call):
            if isinstance(e.fn, N.Name) and e.fn.id in scope:
                pass
            else:
                _walk(e.fn, scope, False)
            for a in e.args:
                _walk(a, scope, inside_idx)
            return
        if isinstance(e, N.Lambda):
            _walk(e.body, scope | set(e.params), False)
            return
        if isinstance(e, N.Binder):
            sc = set(scope)
            for b in e.binds:
                if isinstance(b, N.BindVar):
                    sc.add(b.name)
                elif isinstance(b, N.BindIn):
                    _walk(b.domain, sc, False)
                    sc.add(b.name)
                elif isinstance(b, N.BindDraw):
                    _walk(b.dist, sc, False)
                    sc |= set(b.names)
                elif isinstance(b, N.BindType):
                    sc.add(b.name)
                elif isinstance(b, N.BindRel):
                    _walk(b.expr, sc, False)
                    sc.add(b.name)
            _walk(e.temp, sc, False)
            _walk(e.constraints, sc, False)
            _walk(e.body, sc, False)
            return
        for fld in getattr(e, "__dataclass_fields__", ()):
            _walk(getattr(e, fld), scope, inside_idx)

    _walk(expr, bound_names, False)
    return [nm for nm in in_idx if nm not in outside]
