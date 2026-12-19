"""THESIS.md T2: the training step is derived, not written.

Given an objective and a solver line --

    loss = @[w: [4]] E ((w . x - yt)^2)
    loss via sgd(0.025)

-- this module produces the update recurrence as a .sel program.
Nobody types ``w[t] = w[t-1] - lr * ...``: the gradient is taken
symbolically on SEL's own syntax tree (the same parse slice compiles),
the numeric factor the differentiation produces is folded into the
step size exactly (2 * 0.025 = 0.05 in binary), and the result is
written out as SEL source, so SEL itself referees the derived program
and slice lowers it like any other file.

The supported objective subset is stated by refusal, like slice's:
sums and differences, products linear in each unknown, the dot
product, and an even square. Anything else is refused by name --
a quadratic-in-the-unknown product, a power other than 2, an
unknown inside an unsupported node. The derivative of E[loss] per
sample IS the stochastic-gradient update; the streams supply the
samples, one per clock.
"""
import re

import sel.nodes as N
from sel.parser import parse

from .slice import Refuse

_ONE = ("one",)


def _contains(e, u):
    if isinstance(e, N.Name):
        return e.id == u
    if isinstance(e, N.Num):
        return False
    if isinstance(e, N.BinOp):
        return _contains(e.left, u) or _contains(e.right, u)
    # any other node that mentions the unknown is out of the subset;
    # one that does not is a constant for this derivative
    return _mentions(e, u)


def _mentions(e, u):
    for v in vars(e).values():
        if isinstance(v, N.Name) and v.id == u:
            return True
        if hasattr(v, "__dict__") and _mentions(v, u):
            return True
        if isinstance(v, (list, tuple)) and any(
                hasattr(x, "__dict__") and _mentions(x, u) for x in v):
            return True
    return False


def _touch(e, u):
    if isinstance(e, N.Name):
        return e.id == u
    return _mentions(e, u)


def _mul(a, b):
    """Elementwise product with the identity folded away."""
    if a is _ONE:
        return b
    if b is _ONE:
        return a
    return ("mul", a, b)


def _back(e, adj, grads, unknowns):
    """Reverse mode: push the adjoint `adj` (a render tree; _ONE at the
    root) down through e, accumulating into grads[u]. The supported
    subset is stated by refusal: sums and differences, products and
    dots linear in each unknown, relu (whose derivative is the gate
    (u > 0)), a matrix unknown applied to a vector (whose adjoint is
    the outer product), and an even square."""
    if isinstance(e, N.Name):
        if e.id in unknowns:
            g = grads.get(e.id)
            grads[e.id] = adj if g is None else ("add", g, adj)
        return
    if isinstance(e, N.Num):
        return
    if isinstance(e, N.BinOp):
        anyu = any(_touch(e, u) for u in unknowns)
        if not anyu:
            return
        if e.op == "+":
            _back(e.left, adj, grads, unknowns)
            _back(e.right, adj, grads, unknowns)
            return
        if e.op == "-":
            _back(e.left, adj, grads, unknowns)
            _back(e.right, ("neg", adj), grads, unknowns)
            return
        if e.op in ("*", "."):
            both = [u for u in unknowns
                    if _touch(e.left, u) and _touch(e.right, u)]
            if both:
                raise Refuse(f"the objective is quadratic in "
                             f"'{both[0]}' through a product of the "
                             "unknown with itself; only terms linear in "
                             "each unknown are derived")
            if any(_touch(e.left, u) for u in unknowns):
                _back(e.left, _mul(adj, ("ast", e.right)), grads, unknowns)
            if any(_touch(e.right, u) for u in unknowns):
                _back(e.right, _mul(("ast", e.left), adj), grads, unknowns)
            return
        if e.op == "^":
            if not (isinstance(e.right, N.Num) and e.right.text == "2"):
                raise Refuse("only an even square (...)^2 is derived; "
                             f"the power here is "
                             f"{getattr(e.right, 'text', '?')}")
            _back(e.left, ("coeff", 2.0, _mul(("ast", e.left), adj)),
                  grads, unknowns)
            return
        raise Refuse(f"the objective uses '{e.op}', which the deriver "
                     "does not differentiate")
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name) \
            and e.fn.id == "relu" and len(e.args) == 1:
        # d relu(z) = (z > 0): the gate is a comparator, not a table
        _back(e.args[0], ("gate", e.args[0], adj), grads, unknowns)
        return
    if isinstance(e, N.App):
        # a matrix unknown applied to a vector: d(M v)/dM adj is the
        # outer product adj (x) v
        if isinstance(e.fn, N.Name) and e.fn.id in unknowns:
            if any(_touch(e.arg, u) for u in unknowns):
                raise Refuse(f"the vector under '{e.fn.id}' holds an "
                             "unknown too; its adjoint needs the "
                             "transposed matrix, which is out of the "
                             "derived subset")
            n, m = unknowns[e.fn.id]
            grads[e.fn.id] = _acc(grads.get(e.fn.id),
                                  ("outer", adj, ("ast", e.arg), n, m))
            return
        if not any(_touch(e, u) for u in unknowns):
            return
        raise Refuse("an unknown sits inside an application the deriver "
                     "cannot invert; only a bare matrix unknown applies")
    if not any(_touch(e, u) for u in unknowns):
        return
    raise Refuse(f"the objective holds a {type(e).__name__} node that "
                 "mentions an unknown in an unsupported position")


def _acc(g, t):
    return t if g is None else ("add", g, t)


def _hoist(g):
    """Pull the numeric factor the calculus produced out to the top,
    so it folds into the step size exactly."""
    if g is _ONE or g[0] == "ast":
        return 1.0, g
    if g[0] == "coeff":
        c, t = _hoist(g[2])
        return g[1] * c, t
    if g[0] == "neg":
        c, t = _hoist(g[1])
        return -c, t
    if g[0] == "mul":
        ca, a = _hoist(g[1])
        cb, b = _hoist(g[2])
        return ca * cb, _mul(a, b)
    if g[0] == "gate":
        c, t = _hoist(g[2])
        return c, ("gate", g[1], t)
    if g[0] == "outer":
        ca, a = _hoist(g[1])
        cb, b = _hoist(g[2])
        return ca * cb, ("outer", a, b, g[3], g[4])
    return 1.0, g         # add/sub: a shared factor is not chased


def _render_ast(e, names):
    if isinstance(e, N.Num):
        return e.text
    if isinstance(e, N.Name):
        if e.id in names:          # unknowns and streams read at t-1
            return f"{e.id}[t-1]"
        return e.id
    if isinstance(e, N.BinOp):
        op = " . " if e.op == "." else f" {e.op} "
        return f"({_render_ast(e.left, names)}{op}" \
               f"{_render_ast(e.right, names)})"
    if isinstance(e, N.App):
        return f"({_render_ast(e.fn, names)} {_render_ast(e.arg, names)})"
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name):
        args = ", ".join(_render_ast(a, names) for a in e.args)
        return f"{e.fn.id}({args})"
    raise Refuse(f"cannot render a {type(e).__name__} node back to SEL")


def _render(g, names):
    if g is _ONE:
        return "1.0"
    kind = g[0]
    if kind == "ast":
        return _render_ast(g[1], names)
    if kind == "mul":
        return f"({_render(g[1], names)} * {_render(g[2], names)})"
    if kind == "add":
        return f"({_render(g[1], names)} + {_render(g[2], names)})"
    if kind == "sub":
        return f"({_render(g[1], names)} - {_render(g[2], names)})"
    if kind == "neg":
        return f"(0.0 - {_render(g[1], names)})"
    if kind == "coeff":
        return f"({g[1]!r} * {_render(g[2], names)})"
    if kind == "gate":
        return (f"({_render(g[2], names)} * "
                f"(({_render_ast(g[1], names)}) > 0))")
    if kind == "outer":
        return (f"(reshape({_render(g[1], names)}, {g[3]}, 1) * "
                f"reshape({_render(g[2], names)}, 1, {g[4]}))")
    raise AssertionError(kind)


def derive_sgd(selection: str, stream_names: list, steps: int,
               fn_name: str, init: dict = None) -> str:
    """Turn an objective + solver line into the update recurrence, as
    SEL source. selection is the two lines quoted in the module
    docstring; stream_names are the data streams in port order. init
    maps an unknown to its starting value (a number, a list, or rows);
    the starting point is data, not calculus -- a ReLU layer started
    at zero has a zero gradient and never moves."""
    m = re.search(r"=\s*@\[(.*?)\]\s*E\b\s*(.*)", selection)
    if not m:
        raise Refuse("no selection of the form `name = @[...] E (...)` "
                     "found")
    decls, body_src = m.group(1), m.group(2).strip()
    mv = re.search(r"via\s+sgd\(\s*([0-9.eE+-]+)\s*\)", selection)
    if not mv:
        raise Refuse("no solver line of the form `name via sgd(step)` "
                     "found; sgd is the one derived solver today")
    step = float(mv.group(1))

    unknowns = []     # (name, None | n | (n, m))
    for part in re.split(r",(?![^\[]*\])", decls):
        dm = re.match(r"\s*(\w+)\s*:\s*(?:\[(\d+)(?:\s*,\s*(\d+))?\]|R)"
                      r"\s*$", part)
        if not dm:
            raise Refuse(f"unknown declaration '{part.strip()}' is not "
                         "`name: [n]`, `name: [n, m]` or `name: R`")
        if dm.group(3):
            shape = (int(dm.group(2)), int(dm.group(3)))
        elif dm.group(2):
            shape = int(dm.group(2))
        else:
            shape = None
        unknowns.append((dm.group(1), shape))

    # the objective's math goes through SEL's own parser
    args = ", ".join([u for u, _ in unknowns] + stream_names)
    mod = parse(f"zzobj({args}) = {body_src}")
    expr = mod[0].body
    names = {u for u, _ in unknowns} | set(stream_names)

    lines = [f"-- DERIVED by sel2rtl.derive (THESIS.md T2): nobody wrote",
             f"-- the update below. It is the gradient step on",
             f"--   {body_src}",
             f"-- at step size {step!r}; the factor the square",
             f"-- contributes is folded into the constant exactly.",
             f"N = {steps - 1}", "",
             f"{fn_name}({', '.join(stream_names)}) = {unknowns[0][0]}"]
    shapes = {u: (n if isinstance(n, tuple) else n)
              for u, n in unknowns}
    mshapes = {u: n for u, n in unknowns if isinstance(n, tuple)}
    grads = {}
    _back(expr, _ONE, grads, {u: mshapes.get(u, shapes[u])
                              for u, _ in unknowns})
    kw = "where"
    for u, _n in unknowns:
        g = grads.get(u)
        if g is None:
            raise Refuse(f"the objective does not depend on '{u}'")
        c, g = _hoist(g)
        lines.append(f"  {kw} {u}[t: 0..N] = {u}[t-1] - {step * c!r} * "
                     f"{_render(g, names)}")
        kw = "     "
    init = init or {}
    for u, n in unknowns:
        if u in init:
            v = init[u]
            if isinstance(n, tuple):
                base = "[" + ", ".join(
                    "[" + ", ".join(repr(float(x)) for x in row) + "]"
                    for row in v) + "]"
            elif n:
                base = "[" + ", ".join(repr(float(x)) for x in v) + "]"
            else:
                base = repr(float(v))
        elif isinstance(n, tuple):
            base = "[" + ", ".join(
                "[" + ", ".join(["0.0"] * n[1]) + "]"
                for _ in range(n[0])) + "]"
        elif n:
            base = "[" + ", ".join(["0.0"] * n) + "]"
        else:
            base = "0"
        lines.append(f"        {u}[0] = {base}")
    return "\n".join(lines) + "\n"
