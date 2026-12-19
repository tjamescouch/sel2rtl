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

SEL's parser reads the whole selection, so a continued line, a comment
or a `start` means here what it means there, and a part this module has
no rule for is refused, never skipped.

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
from sel.parser import ParseError, parse
from sel.printer import to_ascii

from .slice import Refuse, _fold

_ONE = ("one",)


def _touch(e, u):
    """Does the name u occur anywhere in e? Every field is searched, a
    call's arguments included: a term this misses would be dropped from
    the gradient as a constant (F138)."""
    if isinstance(e, N.Name):
        return e.id == u
    if isinstance(e, (list, tuple)):
        return any(_touch(x, u) for x in e)
    return any(_touch(getattr(e, f), u)
               for f in getattr(e, "__dataclass_fields__", ()))


def _wide(e, unknowns):
    """Is e certainly a vector or a matrix, going by the unknowns alone?"""
    if isinstance(e, N.Name):
        return unknowns.get(e.id) is not None
    if isinstance(e, N.BinOp):
        return e.op != "." and (_wide(e.left, unknowns)
                                or _wide(e.right, unknowns))
    if isinstance(e, N.App):
        return _wide(e.fn, unknowns) or _wide(e.arg, unknowns)
    if isinstance(e, N.Call):
        return any(_wide(a, unknowns) for a in e.args)
    return False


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
    if isinstance(e, N.App) and (
            isinstance(e.fn, N.Num) or isinstance(e.fn, N.Name)
            and e.fn.id in unknowns and unknowns[e.fn.id] is None):
        # a scalar beside a value multiplies it: 0.5 w, w0 x0
        _back(N.BinOp("*", e.fn, e.arg), adj, grads, unknowns)
        return
    if isinstance(e, N.App):
        # a matrix unknown applied to a vector: d(M v)/dM adj is the
        # outer product adj (x) v
        if isinstance(e.fn, N.Name) \
                and isinstance(unknowns.get(e.fn.id), tuple):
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


def _read_selection(selection):
    """(objective, step size, [(unknown, shape)], {unknown: start})."""
    # E over the stream's samples is this module's own spelling; SEL's
    # names the draw, so one is put there for its parser
    try:
        stmts = parse(re.sub(r"\bE\b(?!\s*\[)", "E[zzsample ~ zzstream]",
                             selection))
    except ParseError as e:
        raise Refuse(f"SEL cannot read the selection: {e}") from None
    sels = [d for d in stmts if isinstance(d, N.Def)
            and isinstance(d.body, N.Binder) and d.body.kind == "argmin"]
    if len(sels) != 1 or not isinstance(sels[0].body.body, N.Binder) \
            or sels[0].body.body.kind != "E":
        raise Refuse("no selection of the form `name = @[...] E (...)` "
                     "found")
    d, pick, mean = sels[0], sels[0].body, sels[0].body.body
    if d.params is not None or d.index is not None or d.where:
        raise Refuse(f"'{d.name}' has parameters, an index or a "
                     "where-block, which the deriver does not read")
    if pick.constraints or mean.constraints:
        raise Refuse(f"'{d.name}' has constraints; a gradient step does "
                     "not keep them")
    if [b.names for b in mean.binds] != [("zzsample",)] \
            or mean.binds[0].dist != N.Name("zzstream"):
        raise Refuse("the expectation is over the streams' own samples, "
                     "written `E (...)`; a named draw is not derived")

    vias = [v for v in stmts if isinstance(v, N.Strategy)]
    if len(vias) != 1 or vias[0].target != d.name \
            or not isinstance(vias[0].solver, N.Call) \
            or vias[0].solver.fn != N.Name("sgd") \
            or len(vias[0].solver.args) != 1 \
            or _fold(vias[0].solver.args[0], {}, {}, {}) is None:
        raise Refuse("no solver line of the form `name via sgd(step)` "
                     "found; sgd is the one derived solver today")
    step = _fold(vias[0].solver.args[0], {}, {}, {})
    for st in stmts:
        if st is not d and st is not vias[0]:
            raise Refuse(f"the deriver does not read `{to_ascii([st])}`: "
                         "one objective and its solver line are the input")

    unknowns = []     # (name, None | n | (n, m))
    for b in pick.binds:
        ty = getattr(b, "type", None)
        dims = None
        if isinstance(b, N.BindType) and isinstance(ty, N.TShape):
            dims = [_fold(x, {}, {}, {}) for x in ty.shape]
            if len(dims) > 2 or any(x is None or x < 1 or x != int(x)
                                    for x in dims):
                dims = None
            else:
                dims = tuple(int(x) for x in dims)
        elif isinstance(b, N.BindType) and ty == N.TBase("R", None):
            dims = ()
        if dims is None:
            raise Refuse(f"the declaration of "
                         f"'{getattr(b, 'name', '?')}' is not "
                         "`name: [n]`, `name: [n, m]` or `name: R`")
        unknowns.append((b.name, dims if len(dims) == 2 else
                         dims[0] if dims else None))

    start = {}
    for o in vias[0].options:
        if o.key != "start" or o.target not in dict(unknowns):
            raise Refuse(f"the solver option '{o.key}' "
                         f"{o.target or ''} is not derived; only "
                         "`start <unknown>: <value>` is")
        start[o.target] = _start_value(o.value, o.target)
    return mean.body, step, unknowns, start


def _start_value(e, u):
    if isinstance(e, N.Vec):
        return [_start_value(x, u) for x in e.items]
    v = _fold(e, {}, {}, {})
    if v is None:
        raise Refuse(f"the start of '{u}' must be numbers")
    return v


def _dims(v):
    """The shape of a start value, as the unknowns spell theirs."""
    if not isinstance(v, (list, tuple)):
        return None
    inner = {_dims(x) for x in v}
    if inner == {None}:
        return len(v)
    if len(inner) == 1 and isinstance(next(iter(inner)), int):
        return (len(v), next(iter(inner)))
    return "ragged"


def derive_sgd(selection: str, stream_names: list, steps: int,
               fn_name: str, init: dict = None) -> str:
    """Turn an objective + solver line into the update recurrence, as
    SEL source. selection is the two lines quoted in the module
    docstring; stream_names are the data streams in port order. init
    maps an unknown to its starting value (a number, a list, or rows),
    as the solver line's own `start w: ...` does; the starting point is
    data, not calculus -- a ReLU layer started at zero has a zero
    gradient and never moves."""
    expr, step, unknowns, start = _read_selection(selection)
    for u, v in (init or {}).items():
        if u in start:
            raise Refuse(f"'{u}' is started twice, by the solver line and "
                         "by init")
        start[u] = v
    for u, v in start.items():
        if u not in dict(unknowns):
            raise Refuse(f"init starts '{u}', which is not an unknown")
        if _dims(v) != dict(unknowns)[u]:
            raise Refuse(f"the start of '{u}' does not have its shape")
    init = start

    names = {u for u, _ in unknowns} | set(stream_names)
    if _wide(expr, dict(unknowns)):
        raise Refuse("the objective is a vector, and SEL selects by a "
                     "number; sum it with a dot product, w . w")

    lines = [f"-- DERIVED by sel2rtl.derive (THESIS.md T2): nobody wrote",
             f"-- the update below. It is the gradient step on",
             f"--   {to_ascii(expr)}",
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
