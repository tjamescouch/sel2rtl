"""THESIS.md T2: the training or control step is derived, not written.

Given an objective and a solver line --

    loss = @[w: [4]] E ((w . x - yt)^2)
    loss via sgd(0.025)

or a box-constrained quadratic / control selection --

    ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) st u >= -0.75, u <= 0.75
    ctrl via pgd(0.1875)

-- this module produces the update recurrence as a .sel program.
Nobody types ``w[t] = w[t-1] - lr * ...`` or ``u[t] = clip(...)``: the
gradient is taken symbolically on SEL's own syntax tree (the same parse
slice compiles), the numeric factor the differentiation produces is
folded into the step size exactly (2 * 0.025 = 0.05 in binary), box
constraints under `pgd` lower to exact `clip` / `relu` projections, and
the result is written out as SEL source, so SEL itself referees the
derived program and slice lowers it like any other file.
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


def _quad_form(left, right, u, unknowns, consts):
    """Recognize `u . (P u)` or `(P u) . u` for a vector unknown `u` and
    a symmetric constant matrix `P` supplied in `consts`. Returns the
    AST node `P u` (whose gradient contribution is `2 * (P u)`), or
    raises Refuse naming why the quadratic form cannot be derived."""
    def match(a, b):
        if (isinstance(a, N.Name) and a.id == u
                and isinstance(b, N.App) and isinstance(b.fn, N.Name)
                and isinstance(b.arg, N.Name) and b.arg.id == u):
            return b.fn.id, b
        return None, None

    pname, app_node = match(left, right)
    if pname is None:
        pname, app_node = match(right, left)
    if pname is None:
        return None

    dim = unknowns.get(u)
    if not isinstance(dim, int):
        raise Refuse(f"quadratic form '{u} . ({pname} {u})' needs '{u}' "
                     "declared as a vector `u: [n]`")
    mat = (consts or {}).get(pname)
    if not (isinstance(mat, (list, tuple)) and len(mat) == dim
            and all(isinstance(r, (list, tuple)) and len(r) == dim
                    for r in mat)):
        raise Refuse(f"quadratic form '{u} . ({pname} {u})' needs '{pname}' "
                     f"supplied as a {dim}x{dim} matrix in constants so "
                     "symmetry can be verified")
    for i in range(dim):
        for j in range(i + 1, dim):
            if abs(float(mat[i][j]) - float(mat[j][i])) > 1e-12:
                raise Refuse(f"the quadratic matrix '{pname}' is not "
                             f"symmetric ({pname}[{i},{j}] != "
                             f"{pname}[{j},{i}]); symmetrize it as "
                             f"0.5 * ({pname} + {pname}^T) first")
    return app_node


def _back(e, adj, grads, unknowns, consts=None):
    """Reverse mode: push the adjoint `adj` (a render tree; _ONE at the
    root) down through e, accumulating into grads[u]."""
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
            _back(e.left, adj, grads, unknowns, consts)
            _back(e.right, adj, grads, unknowns, consts)
            return
        if e.op == "-":
            _back(e.left, adj, grads, unknowns, consts)
            _back(e.right, ("neg", adj), grads, unknowns, consts)
            return
        if e.op in ("*", "."):
            both = [u for u in unknowns
                    if _touch(e.left, u) and _touch(e.right, u)]
            if both:
                if e.op == "." and len(both) == 1:
                    u0 = both[0]
                    pu = _quad_form(e.left, e.right, u0, unknowns, consts)
                    if pu is not None:
                        # Fold 0.5 * 2.0 = 1.0 cleanly when preceded by 0.5 *
                        if (isinstance(adj, tuple) and adj[0] == "ast"
                                and isinstance(adj[1], N.Num)):
                            term = ("coeff", 2.0 * float(adj[1].text),
                                    ("ast", pu))
                        else:
                            term = ("coeff", 2.0, _mul(adj, ("ast", pu)))
                        grads[u0] = _acc(grads.get(u0), term)
                        return
                raise Refuse(f"the objective is quadratic in "
                             f"'{both[0]}' through a product of the "
                             "unknown with itself; only terms linear in "
                             "each unknown (or symmetric u . (P u)) are "
                             "derived")
            if any(_touch(e.left, u) for u in unknowns):
                _back(e.left, _mul(adj, ("ast", e.right)), grads,
                      unknowns, consts)
            if any(_touch(e.right, u) for u in unknowns):
                _back(e.right, _mul(("ast", e.left), adj), grads,
                      unknowns, consts)
            return
        if e.op == "^":
            if not (isinstance(e.right, N.Num) and e.right.text == "2"):
                raise Refuse("only an even square (...)^2 is derived; "
                             f"the power here is "
                             f"{getattr(e.right, 'text', '?')}")
            _back(e.left, ("coeff", 2.0, _mul(("ast", e.left), adj)),
                  grads, unknowns, consts)
            return
        raise Refuse(f"the objective uses '{e.op}', which the deriver "
                     "does not differentiate")
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name) \
            and e.fn.id == "relu" and len(e.args) == 1:
        _back(e.args[0], ("gate", e.args[0], adj), grads, unknowns, consts)
        return
    if isinstance(e, N.App) and (
            isinstance(e.fn, N.Num) or isinstance(e.fn, N.Name)
            and e.fn.id in unknowns and unknowns[e.fn.id] is None):
        _back(N.BinOp("*", e.fn, e.arg), adj, grads, unknowns, consts)
        return
    if isinstance(e, N.App):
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


def _fold_bound(expr, u_shape, consts, u_name):
    """Evaluate a box bound expression to a float or a length-n float list."""
    c_ctx = {}
    for k, v in (consts or {}).items():
        if isinstance(v, (int, float)):
            c_ctx[k] = ("const", float(v))
        elif isinstance(v, (list, tuple)) and (not v or not isinstance(v[0], (list, tuple))):
            c_ctx[k] = ("constv", [float(x) for x in v])
    if isinstance(expr, N.Name) and expr.id in c_ctx and c_ctx[expr.id][0] == "constv":
        vals = c_ctx[expr.id][1]
        if u_shape != len(vals):
            raise Refuse(f"box bound '{expr.id}' on '{u_name}' has length "
                         f"{len(vals)}, expected {u_shape}")
        return vals
    if isinstance(expr, N.Vec):
        vals = [_fold(it, c_ctx, {}, {}) for it in expr.items]
        if any(v is None for v in vals):
            raise Refuse(f"box bound on '{u_name}' must fold to constant numbers")
        if u_shape != len(vals):
            raise Refuse(f"vector box bound on '{u_name}' has length "
                         f"{len(vals)}, expected {u_shape}")
        return [float(x) for x in vals]
    v = _fold(expr, c_ctx, {}, {})
    if v is None:
        raise Refuse(f"box bound '{to_ascii(expr)}' on '{u_name}' must fold "
                     "to a constant scalar or vector")
    return float(v)


def _fmt_bound(b):
    if isinstance(b, list):
        return "[" + ", ".join(repr(float(x)) for x in b) + "]"
    return repr(float(b))


def _parse_box_constraints(constraints, unknowns_dict, consts):
    """Parse `st` constraints for `pgd(step)` into `{u: (lo, hi)}` box bounds.
    Refuses non-box, coupled, strict, or empty constraints by name."""
    boxes = {}
    for c in constraints:
        if not (isinstance(c, N.BinOp) and c.op in (">=", "<=")):
            raise Refuse(f"pgd only derives closed box inequalities "
                         f"(`u >= lo`, `u <= hi`); cannot project "
                         f"`{to_ascii(c)}`")
        if isinstance(c.left, N.Name) and c.left.id in unknowns_dict \
                and not any(_touch(c.right, u) for u in unknowns_dict):
            u, side, bexpr = c.left.id, ("lo" if c.op == ">=" else "hi"), c.right
        elif isinstance(c.right, N.Name) and c.right.id in unknowns_dict \
                and not any(_touch(c.left, u) for u in unknowns_dict):
            u, side, bexpr = c.right.id, ("hi" if c.op == ">=" else "lo"), c.left
        else:
            raise Refuse(f"pgd only derives per-unknown box bounds; "
                         f"`{to_ascii(c)}` couples or transforms unknowns")
        ushape = unknowns_dict[u]
        if isinstance(ushape, tuple):
            raise Refuse(f"pgd box bounds currently cover scalar or vector "
                         f"unknowns, not matrix '{u}'")
        bval = _fold_bound(bexpr, ushape, consts, u)
        lo, hi = boxes.get(u, (None, None))
        if side == "lo":
            if lo is not None:
                raise Refuse(f"'{u}' has two lower bounds in `st`")
            lo = bval
        else:
            if hi is not None:
                raise Refuse(f"'{u}' has two upper bounds in `st`")
            hi = bval
        boxes[u] = (lo, hi)

    for u, (lo, hi) in boxes.items():
        if lo is not None and hi is not None:
            n = unknowns_dict[u]
            los = lo if isinstance(lo, list) else [lo] * (n or 1)
            his = hi if isinstance(hi, list) else [hi] * (n or 1)
            if any(l_ > h_ for l_, h_ in zip(los, his)):
                raise Refuse(f"the box constraint on '{u}' is empty: "
                             f"lower bound {lo} exceeds upper bound {hi}")
    return boxes


def _project_expr(step_sel: str, box) -> str:
    if box is None:
        return step_sel
    lo, hi = box
    if lo is not None and hi is not None:
        return f"clip({step_sel}, {_fmt_bound(lo)}, {_fmt_bound(hi)})"
    if lo is not None:
        if not isinstance(lo, list) and lo == 0.0:
            return f"relu({step_sel})"
        ls = _fmt_bound(lo)
        return f"({ls} + relu(({step_sel}) - {ls}))"
    hs = _fmt_bound(hi)
    return f"({hs} - relu({hs} - ({step_sel})))"


def _read_selection(selection, consts=None):
    """(objective, solver_kind, step_size, [(unknown, shape)], {unknown: start}, boxes)."""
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
    if [b.names for b in mean.binds] != [("zzsample",)] \
            or mean.binds[0].dist != N.Name("zzstream"):
        raise Refuse("the expectation is over the streams' own samples, "
                     "written `E (...)`; a named draw is not derived")

    vias = [v for v in stmts if isinstance(v, N.Strategy)]
    if (len(vias) != 1 or vias[0].target != d.name
            or not isinstance(vias[0].solver, N.Call)
            or not isinstance(vias[0].solver.fn, N.Name)
            or vias[0].solver.fn.id not in ("sgd", "pgd")
            or len(vias[0].solver.args) != 1
            or _fold(vias[0].solver.args[0], {}, {}, {}) is None):
        raise Refuse("no solver line of the form `name via sgd(step)` or "
                     "`name via pgd(step)` found")
    solver_kind = vias[0].solver.fn.id
    step = _fold(vias[0].solver.args[0], {}, {}, {})
    if step <= 0:
        raise Refuse(f"{solver_kind} step size must be positive, got {step}")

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

    all_constraints = list(pick.constraints or ()) + list(mean.constraints or ())
    if solver_kind == "sgd":
        if all_constraints:
            raise Refuse(f"'{d.name}' has constraints; a gradient step does "
                         "not keep them (use `via pgd(step)` for box constraints)")
        boxes = {}
    else:
        if mean.constraints:
            raise Refuse("place `st` constraints on the `@[...]` selection, "
                         "not inside `E (...)`")
        if not pick.constraints:
            raise Refuse(f"'{d.name}' uses `pgd` without `st` box constraints; "
                         "use `sgd` for unconstrained selections")
        boxes = _parse_box_constraints(pick.constraints, dict(unknowns), consts)

    start = {}
    for o in vias[0].options:
        if o.key != "start" or o.target not in dict(unknowns):
            raise Refuse(f"the solver option '{o.key}' "
                         f"{o.target or ''} is not derived; only "
                         "`start <unknown>: <value>` is")
        start[o.target] = _start_value(o.value, o.target)
    return mean.body, solver_kind, step, unknowns, start, boxes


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
               fn_name: str, init: dict = None,
               constants: dict = None) -> str:
    """Turn an objective (+ optional box constraints) + solver line
    (`sgd` or `pgd`) into the update recurrence, as SEL source."""
    expr, solver_kind, step, unknowns, start, boxes = _read_selection(
        selection, consts=constants)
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

    # Under pgd, verify initial values lie inside declared box bounds so base
    # cases satisfy the invariant from t = 0.
    for u, (lo, hi) in boxes.items():
        n = dict(unknowns)[u]
        base_v = init.get(u, [0.0] * n if isinstance(n, int) else 0.0)
        b_list = base_v if isinstance(base_v, (list, tuple)) else [base_v]
        if lo is not None:
            los = lo if isinstance(lo, list) else [lo] * len(b_list)
            if any(float(bv) < float(lv) - 1e-12 for bv, lv in zip(b_list, los)):
                raise Refuse(f"the start of '{u}' lies below its lower box bound {lo}")
        if hi is not None:
            his = hi if isinstance(hi, list) else [hi] * len(b_list)
            if any(float(bv) > float(hv) + 1e-12 for bv, hv in zip(b_list, his)):
                raise Refuse(f"the start of '{u}' lies above its upper box bound {hi}")

    names = {u for u, _ in unknowns} | set(stream_names)
    if _wide(expr, dict(unknowns)):
        raise Refuse("the objective is a vector, and SEL selects by a "
                     "number; sum it with a dot product, w . w")

    label = "projected-gradient" if solver_kind == "pgd" else "gradient"
    lines = [f"-- DERIVED by sel2rtl.derive (THESIS.md T2): nobody wrote",
             f"-- the update below. It is the {label} step on",
             f"--   {to_ascii(expr)}",
             f"-- at step size {step!r}; numeric factors fold into the step."]
    for cname, cval in (constants or {}).items():
        if isinstance(cval, (int, float)):
            lines.append(f"{cname} = {float(cval)!r}")
        elif isinstance(cval, (list, tuple)) and cval \
                and isinstance(cval[0], (list, tuple)):
            rows = "[" + ", ".join(
                "[" + ", ".join(repr(float(x)) for x in row) + "]"
                for row in cval) + "]"
            lines.append(f"{cname} = {rows}")
        elif isinstance(cval, (list, tuple)):
            vec = "[" + ", ".join(repr(float(x)) for x in cval) + "]"
            lines.append(f"{cname} = {vec}")
    lines += [f"N = {steps - 1}", "",
              f"{fn_name}({', '.join(stream_names)}) = {unknowns[0][0]}"]

    shapes = {u: (n if isinstance(n, tuple) else n)
              for u, n in unknowns}
    mshapes = {u: n for u, n in unknowns if isinstance(n, tuple)}
    grads = {}
    _back(expr, _ONE, grads, {u: mshapes.get(u, shapes[u])
                              for u, _ in unknowns}, consts=constants)
    kw = "where"
    for u, _n in unknowns:
        g = grads.get(u)
        if g is None:
            raise Refuse(f"the objective does not depend on '{u}'")
        c, g = _hoist(g)
        raw_step = f"{u}[t-1] - {step * c!r} * {_render(g, names)}"
        rhs = _project_expr(raw_step, boxes.get(u))
        lines.append(f"  {kw} {u}[t: 0..N] = {rhs}")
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
