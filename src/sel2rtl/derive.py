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
        if isinstance(v, list) and any(
                hasattr(x, "__dict__") and _mentions(x, u) for x in v):
            return True
    return False


def _grad(e, u):
    """The derivative of e with respect to unknown u, as a small tree:
    None for zero, _ONE for one, ("ast", node) for a subtree of the
    objective itself, ("mul", a, b), ("neg", a), ("coeff", c, t) for a
    numeric factor the calculus produced."""
    if isinstance(e, N.Name):
        return _ONE if e.id == u else None
    if isinstance(e, N.Num):
        return None
    if isinstance(e, N.BinOp):
        if e.op in ("+", "-"):
            gl, gr = _grad(e.left, u), _grad(e.right, u)
            if gr is None:
                return gl
            if gl is None:
                return ("neg", gr) if e.op == "-" else gr
            return (("sub", gl, gr) if e.op == "-" else ("add", gl, gr))
        if e.op == ".":
            lu, ru = _contains(e.left, u), _contains(e.right, u)
            if lu and ru:
                raise Refuse(f"the objective is quadratic in '{u}' "
                             "through a dot of the unknown with itself; "
                             "only terms linear in each unknown side are "
                             "derived")
            if lu:
                if not (isinstance(e.left, N.Name) and e.left.id == u):
                    raise Refuse(f"'{u}' sits inside the left side of a "
                                 "dot; only a bare unknown is derived")
                return ("ast", e.right)
            if ru:
                if not (isinstance(e.right, N.Name) and e.right.id == u):
                    raise Refuse(f"'{u}' sits inside the right side of a "
                                 "dot; only a bare unknown is derived")
                return ("ast", e.left)
            return None
        if e.op == "*":
            lu, ru = _contains(e.left, u), _contains(e.right, u)
            if lu and ru:
                raise Refuse(f"the objective multiplies '{u}' by itself; "
                             "write the square as (...)^2")
            if lu:
                g = _grad(e.left, u)
                return ("ast", e.right) if g is _ONE \
                    else ("mul", g, ("ast", e.right))
            if ru:
                g = _grad(e.right, u)
                return ("ast", e.left) if g is _ONE \
                    else ("mul", ("ast", e.left), g)
            return None
        if e.op == "^":
            if not _contains(e.left, u):
                return None
            if not (isinstance(e.right, N.Num) and e.right.text == "2"):
                raise Refuse("only an even square (...)^2 is derived; "
                             f"the power here is {getattr(e.right, 'text', '?')}")
            du = _grad(e.left, u)
            if du is None:
                return None
            inner = ("ast", e.left) if du is _ONE \
                else ("mul", ("ast", e.left), du)
            return ("coeff", 2.0, inner)
        raise Refuse(f"the objective uses '{e.op}', which the deriver "
                     "does not differentiate")
    raise Refuse(f"the objective holds a {type(e).__name__} node that "
                 "mentions no supported form")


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
    raise AssertionError(kind)


def derive_sgd(selection: str, stream_names: list, steps: int,
               fn_name: str) -> str:
    """Turn an objective + solver line into the update recurrence, as
    SEL source. selection is the two lines quoted in the module
    docstring; stream_names are the data streams in port order."""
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

    unknowns = []               # (name, vector length or None)
    for part in decls.split(","):
        dm = re.match(r"\s*(\w+)\s*:\s*(?:\[(\d+)\]|R)\s*$", part)
        if not dm:
            raise Refuse(f"unknown declaration '{part.strip()}' is not "
                         "`name: [n]` or `name: R`")
        unknowns.append((dm.group(1), int(dm.group(2))
                         if dm.group(2) else None))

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
    kw = "where"
    for u, _n in unknowns:
        g = _grad(expr, u)
        if g is None:
            raise Refuse(f"the objective does not depend on '{u}'")
        c = step
        if isinstance(g, tuple) and g[0] == "coeff":
            c = step * g[1]
            g = g[2]
        lines.append(f"  {kw} {u}[t: 0..N] = {u}[t-1] - {c!r} * "
                     f"{_render(g, names)}")
        kw = "     "
    for u, n in unknowns:
        base = "[" + ", ".join(["0.0"] * n) + "]" if n else "0"
        lines.append(f"        {u}[0] = {base}")
    return "\n".join(lines) + "\n"
