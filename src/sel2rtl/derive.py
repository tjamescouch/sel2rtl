"""THESIS.md T2: the training, control, or dual-pricing step is derived.

Given an objective and a solver line --

    loss = @[w: [4]] E ((w . x - yt)^2)
    loss via sgd(0.025)

or a box-constrained quadratic / control selection --

    ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) st u >= -0.75, u <= 0.75
    ctrl via pgd(0.1875)

or a separable strictly convex quadratic selection with affine balance
equality and optional two-sided capacity / line limits --

    opf = @[g: [5]] E (c2 . (g^2) + c1 . g)
            st g >= 0.0, g <= pmax,
               g . onesg = D0 + dload,
               abs((Hm g) + (f0 + (f0 * (dload * Dinv)))) <= fmax
    opf via dual_ascent(0.25, 3.25) cap 100.0

-- this module produces the update recurrence as a .sel program.
Nobody types ``w[t] = w[t-1] - lr * ...``, ``u[t] = clip(...)``, or the
projected Lagrangian dual updates: gradients and KKT stationarity
inversions are taken symbolically on SEL's own syntax tree (the same
parse slice compiles), numeric factors fold exactly, and the result is
written out as SEL source so SEL itself referees the derived program and
slice lowers it like any other file.

What the gradient is taken through: `+`, `-`, `*`, `.`, an even square
`(...)^2`, `/` (a quotient of two numbers, or of two arrays of one shape;
the divider it costs is slice's own), `relu`, `xent`, a matrix unknown
applied to a vector, and the symmetric form `u . (P u)`. Anything else that
holds an unknown is refused by name, never dropped.
"""
import dataclasses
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
    if isinstance(e, N.Vec):
        return True
    if isinstance(e, N.Name):
        return unknowns.get(e.id) is not None
    if isinstance(e, N.BinOp):
        return e.op != "." and (_wide(e.left, unknowns)
                                or _wide(e.right, unknowns))
    if isinstance(e, N.App):
        return _wide(e.fn, unknowns) or _wide(e.arg, unknowns)
    if isinstance(e, N.Call):
        if isinstance(e.fn, N.Name) and e.fn.id == "xent":
            return False                # a number, whatever its logits are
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
            res_wide = _wide(e, unknowns)
            if any(_touch(e.left, u) for u in unknowns):
                if not _wide(e.left, unknowns) and res_wide:
                    raise Refuse("the objective multiplies a scalar that holds "
                                 "an unknown by an array; only products matching "
                                 "the unknown's shape are derived there")
                _back(e.left, _mul(adj, ("ast", e.right)), grads,
                      unknowns, consts)
            if any(_touch(e.right, u) for u in unknowns):
                if not _wide(e.right, unknowns) and res_wide:
                    raise Refuse("the objective multiplies a scalar that holds "
                                 "an unknown by an array; only products matching "
                                 "the unknown's shape are derived there")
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
        if e.op == "/":
            # d(a / b) = da / b - a db / b^2. The quotient is elementwise or
            # by a number; a vector over a number that holds an unknown would
            # need a sum the adjoint here does not carry.
            num_u = any(_touch(e.left, u) for u in unknowns)
            den_u = any(_touch(e.right, u) for u in unknowns)
            res_wide = _wide(e, unknowns)
            if ((den_u and _wide(e.left, unknowns) != _wide(e.right, unknowns))
                    or (num_u and not _wide(e.left, unknowns) and res_wide)):
                raise Refuse("the objective divides a vector by a number "
                             "that holds an unknown (or the reverse); only "
                             "a quotient of two numbers, or of two arrays "
                             "of one shape, is derived there")
            if num_u:
                over = N.BinOp("/", N.Num("1.0"), e.right)
                _back(e.left, _mul(adj, ("ast", over)), grads, unknowns,
                      consts)
            if den_u:
                slope = N.BinOp("/", e.left, N.BinOp("*", e.right, e.right))
                _back(e.right, ("neg", _mul(adj, ("ast", slope))), grads,
                      unknowns, consts)
            return
        raise Refuse(f"the objective uses '{e.op}', which the deriver "
                     "does not differentiate")
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name) \
            and e.fn.id == "relu" and len(e.args) == 1:
        _back(e.args[0], ("gate", e.args[0], adj), grads, unknowns, consts)
        return
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name) \
            and e.fn.id == "xent" and len(e.args) == 2:
        # d xent(z, y) / dz = softmax(z) - onehot(y, k): the model's
        # distribution less the letter that came
        z, y = e.args
        if any(_touch(y, u) for u in unknowns):
            raise Refuse("the label of xent holds an unknown; only the "
                         "logits are differentiated")
        k = (unknowns.get(z.fn.id) if isinstance(z, N.App)
             and isinstance(z.fn, N.Name) else None)
        if not isinstance(k, tuple):
            raise Refuse("the logits of xent must be a matrix unknown "
                         "applied to a vector, so their length is known")
        slope = N.BinOp("-", N.Call(N.Name("softmax"), (z,)),
                        N.Call(N.Name("onehot"), (y, N.Num(str(k[0])))))
        _back(z, _mul(adj, ("ast", slope)), grads, unknowns, consts)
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
    if isinstance(e, N.Neg):
        return f"(0.0 - {_render_ast(e.expr, names)})"
    if isinstance(e, N.Vec):
        return "[" + ", ".join(_render_ast(it, names) for it in e.items) + "]"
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


def _const_ctx(consts):
    c_ctx = {}
    for k, v in (consts or {}).items():
        if isinstance(v, (int, float)):
            c_ctx[k] = ("const", float(v))
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
            c_ctx[k] = ("constm", [[float(x) for x in r] for r in v])
        elif isinstance(v, (list, tuple)):
            c_ctx[k] = ("constv", [float(x) for x in v])
    return c_ctx


def _fold_bound(expr, u_shape, consts, u_name):
    """Evaluate a box bound expression to a float or a length-n float list."""
    c_ctx = _const_ctx(consts)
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


def _check_box_pair(u, lo, hi, n):
    if lo is not None and hi is not None:
        los = lo if isinstance(lo, list) else [lo] * (n or 1)
        his = hi if isinstance(hi, list) else [hi] * (n or 1)
        if any(l_ > h_ for l_, h_ in zip(los, his)):
            raise Refuse(f"the box constraint on '{u}' is empty: "
                         f"lower bound {lo} exceeds upper bound {hi}")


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
        _check_box_pair(u, lo, hi, unknowns_dict[u])
    return boxes


def _project_expr(step_sel: str, box) -> str:
    if box is None:
        return step_sel
    lo, hi = box
    if lo is None and hi is None:
        return step_sel
    if lo is not None and hi is not None:
        return f"clip({step_sel}, {_fmt_bound(lo)}, {_fmt_bound(hi)})"
    if lo is not None:
        if not isinstance(lo, list) and lo == 0.0:
            return f"relu({step_sel})"
        ls = _fmt_bound(lo)
        return f"({ls} + relu(({step_sel}) - {ls}))"
    hs = _fmt_bound(hi)
    return f"({hs} - relu({hs} - ({step_sel})))"


# ------------------------------------------------------- dual_ascent (T2)
def _eval_const_vec(expr, dim: int, consts, what: str) -> list[float]:
    """Fold a constant vector (or broadcast scalar) expression of length `dim`."""
    c_ctx = _const_ctx(consts)
    if isinstance(expr, N.Name) and expr.id in c_ctx and c_ctx[expr.id][0] == "constv":
        vals = c_ctx[expr.id][1]
        if len(vals) != dim:
            raise Refuse(f"{what} '{expr.id}' has length {len(vals)}, "
                         f"expected {dim}")
        return list(vals)
    if isinstance(expr, N.Vec):
        vals = [_fold(it, c_ctx, {}, {}) for it in expr.items]
        if any(v is None for v in vals):
            raise Refuse(f"{what} `{to_ascii(expr)}` must fold to constants")
        if len(vals) != dim:
            raise Refuse(f"{what} `{to_ascii(expr)}` has length {len(vals)}, "
                         f"expected {dim}")
        return [float(x) for x in vals]
    if isinstance(expr, N.BinOp) and expr.op == "*":
        sl_ = _fold(expr.left, c_ctx, {}, {})
        if sl_ is not None:
            return [float(sl_) * x
                    for x in _eval_const_vec(expr.right, dim, consts, what)]
        sr_ = _fold(expr.right, c_ctx, {}, {})
        if sr_ is not None:
            return [float(sr_) * x
                    for x in _eval_const_vec(expr.left, dim, consts, what)]
    sc = _fold(expr, c_ctx, {}, {})
    if sc is not None:
        return [float(sc)] * dim
    raise Refuse(f"{what} `{to_ascii(expr)}` must fold to a constant "
                 f"length-{dim} vector (or scalar)")


def _signed_terms(expr, scale: float, u: str, c_ctx) -> list[tuple[float, object]]:
    """Decompose an objective into `[(coeff, ast_term), ...]` over `+`, `-`,
    unary `-`, and constant scalar multiples."""
    if not _touch(expr, u):
        return []
    if isinstance(expr, N.Neg):
        return _signed_terms(expr.expr, -scale, u, c_ctx)
    if isinstance(expr, N.BinOp) and expr.op == "+":
        return (_signed_terms(expr.left, scale, u, c_ctx)
                + _signed_terms(expr.right, scale, u, c_ctx))
    if isinstance(expr, N.BinOp) and expr.op == "-":
        return (_signed_terms(expr.left, scale, u, c_ctx)
                + _signed_terms(expr.right, -scale, u, c_ctx))
    if isinstance(expr, N.BinOp) and expr.op == "*":
        cl = _fold(expr.left, c_ctx, {}, {})
        if cl is not None:
            return _signed_terms(expr.right, scale * float(cl), u, c_ctx)
        cr = _fold(expr.right, c_ctx, {}, {})
        if cr is not None:
            return _signed_terms(expr.left, scale * float(cr), u, c_ctx)
    if isinstance(expr, N.App):
        cl = _fold(expr.fn, c_ctx, {}, {})
        if cl is not None:
            return _signed_terms(expr.arg, scale * float(cl), u, c_ctx)
    return [(scale, expr)]


def _is_usq(e, u: str) -> bool:
    return ((isinstance(e, N.BinOp) and e.op == "^"
             and isinstance(e.left, N.Name) and e.left.id == u
             and isinstance(e.right, N.Num) and e.right.text == "2")
            or (isinstance(e, N.BinOp) and e.op == "*"
                and isinstance(e.left, N.Name) and e.left.id == u
                and isinstance(e.right, N.Name) and e.right.id == u))


def _parse_separable_qp(expr, u: str, dim: int, consts):
    """Extract diagonal quadratic curvature `quad_a` (`sum_i a_i u_i^2`,
    requiring `a_i > 0`) and signed linear cost terms `[(coeff, b_ast)]`."""
    c_ctx = _const_ctx(consts)
    quad_a = [0.0] * dim
    has_quad = False
    lin_terms: list[tuple[float, object]] = []

    for coeff, term in _signed_terms(expr, 1.0, u, c_ctx):
        if isinstance(term, N.BinOp) and term.op == ".":
            l_, r_ = term.left, term.right
            # 1. Separable square: a . (u^2) or a . (u * u)
            if _is_usq(r_, u) and not _touch(l_, u):
                avec = _eval_const_vec(l_, dim, consts, "quadratic cost")
                quad_a = [q + coeff * a for q, a in zip(quad_a, avec)]
                has_quad = True
                continue
            if _is_usq(l_, u) and not _touch(r_, u):
                avec = _eval_const_vec(r_, dim, consts, "quadratic cost")
                quad_a = [q + coeff * a for q, a in zip(quad_a, avec)]
                has_quad = True
                continue
            # 2. Matrix quadratic form u . (P u): must be diagonal for closed-form inversion
            pu = _quad_form(l_, r_, u, {u: dim}, consts)
            if pu is not None:
                pname = pu.fn.id
                mat = consts[pname]
                for i in range(dim):
                    for j in range(dim):
                        if i != j and abs(float(mat[i][j])) > 1e-12:
                            raise Refuse(
                                f"dual_ascent requires a separable (diagonal) "
                                f"quadratic cost to invert KKT stationarity in "
                                f"closed form; '{pname}' has off-diagonal "
                                f"entry {pname}[{i},{j}] = {mat[i][j]}")
                quad_a = [q + coeff * float(mat[i][i]) for i, q in enumerate(quad_a)]
                has_quad = True
                continue
            # 3. Linear dot term: b . u or u . b
            if isinstance(r_, N.Name) and r_.id == u and not _touch(l_, u):
                lin_terms.append((coeff, l_))
                continue
            if isinstance(l_, N.Name) and l_.id == u and not _touch(r_, u):
                lin_terms.append((coeff, r_))
                continue
        raise Refuse(
            f"dual_ascent requires a separable quadratic objective "
            f"`a . ({u}^2) + b . {u}`; cannot invert `{to_ascii(term)}`")

    if not has_quad or any(a <= 0.0 for a in quad_a):
        raise Refuse(
            f"dual_ascent requires strictly positive quadratic curvature "
            f"on every coordinate of '{u}' (got {quad_a}); linear or "
            "non-convex costs have no unique primal minimizer")
    return quad_a, lin_terms


def _parse_affine_flow(expr, u: str, dim: int, consts):
    """Decompose `Hm u` or `(Hm u) +/- offset` where `Hm` is an m x dim
    constant matrix and `offset` does not mention `u`."""
    def _is_mat_app(node):
        if (isinstance(node, N.App) and isinstance(node.fn, N.Name)
                and isinstance(node.arg, N.Name) and node.arg.id == u):
            mname = node.fn.id
            mat = (consts or {}).get(mname)
            if not (isinstance(mat, (list, tuple)) and len(mat) >= 1
                    and all(isinstance(r, (list, tuple)) and len(r) == dim
                            for r in mat)):
                raise Refuse(
                    f"line-limit matrix '{mname}' must be supplied in "
                    f"constants with {dim} columns")
            return mname, len(mat)
        return None

    direct = _is_mat_app(expr)
    if direct is not None:
        return direct[0], direct[1], None, 1
    if isinstance(expr, N.BinOp) and expr.op in ("+", "-"):
        dl = _is_mat_app(expr.left)
        if dl is not None and not _touch(expr.right, u):
            return dl[0], dl[1], expr.right, (1 if expr.op == "+" else -1)
        if expr.op == "+":
            dr = _is_mat_app(expr.right)
            if dr is not None and not _touch(expr.left, u):
                return dr[0], dr[1], expr.left, 1
    raise Refuse(
        f"dual_ascent affine limit `{to_ascii(expr)}` must have the form "
        f"`M {u}` or `(M {u}) + offset` with `M` a constant matrix")


def _parse_dual_constraints(constraints, u: str, dim: int, consts):
    """Classify `st` constraints for `dual_ascent`:
      - primal box bounds `u >= lo`, `u <= hi`
      - one scalar affine balance equality `u . w = d`
      - optional two-sided affine capacity limits `abs(flow) <= fmax`
        (or matching pair `flow <= fmax, -(flow) <= fmax`)."""
    lo_b, hi_b, lo_expr, hi_expr = None, None, None, None
    eqs = []
    abs_limits = []
    upper_half = []
    lower_half = []

    for c in constraints:
        if not isinstance(c, N.BinOp):
            raise Refuse(f"unsupported constraint `{to_ascii(c)}` in `st`")
        # 1. Equality constraint
        if c.op == "=":
            def _match_dot(dot_side, rhs_side):
                if isinstance(dot_side, N.BinOp) and dot_side.op == "." \
                        and not _touch(rhs_side, u):
                    if isinstance(dot_side.left, N.Name) and dot_side.left.id == u \
                            and not _touch(dot_side.right, u):
                        return dot_side.right, rhs_side
                    if isinstance(dot_side.right, N.Name) and dot_side.right.id == u \
                            and not _touch(dot_side.left, u):
                        return dot_side.left, rhs_side
                return None

            m = _match_dot(c.left, c.right) or _match_dot(c.right, c.left)
            if m is None:
                raise Refuse(
                    f"dual_ascent equality `{to_ascii(c)}` must be a scalar "
                    f"affine balance `{u} . w = d`")
            w_node, d_node = m
            # Validate weight vector length if constant
            c_ctx = _const_ctx(consts)
            if isinstance(w_node, N.Name) and w_node.id in c_ctx \
                    and c_ctx[w_node.id][0] == "constv":
                if len(c_ctx[w_node.id][1]) != dim:
                    raise Refuse(
                        f"equality weight '{w_node.id}' has length "
                        f"{len(c_ctx[w_node.id][1])}, expected {dim}")
            elif isinstance(w_node, N.Vec) and len(w_node.items) != dim:
                raise Refuse(
                    f"equality weight `{to_ascii(w_node)}` has length "
                    f"{len(w_node.items)}, expected {dim}")
            eqs.append((w_node, d_node))
            continue

        if c.op not in (">=", "<="):
            raise Refuse(
                f"dual_ascent only derives closed constraints (`=`, `<=`, `>=`); "
                f"got `{to_ascii(c)}`")

        # 2. Primal box bounds on `u`
        if isinstance(c.left, N.Name) and c.left.id == u and not _touch(c.right, u):
            side, bexpr = ("lo" if c.op == ">=" else "hi"), c.right
        elif isinstance(c.right, N.Name) and c.right.id == u and not _touch(c.left, u):
            side, bexpr = ("hi" if c.op == ">=" else "lo"), c.left
        else:
            side, bexpr = None, None

        if side is not None:
            bval = _fold_bound(bexpr, dim, consts, u)
            if side == "lo":
                if lo_b is not None:
                    raise Refuse(f"'{u}' has two lower bounds in `st`")
                lo_b, lo_expr = bval, bexpr
            else:
                if hi_b is not None:
                    raise Refuse(f"'{u}' has two upper bounds in `st`")
                hi_b, hi_expr = bval, bexpr
            continue

        # Normalize remaining inequality to `lhs <= rhs`
        lhs, rhs = (c.left, c.right) if c.op == "<=" else (c.right, c.left)

        # 3a. Two-sided `abs(flow) <= fmax`
        if (isinstance(lhs, N.Call) and isinstance(lhs.fn, N.Name)
                and lhs.fn.id == "abs" and len(lhs.args) == 1
                and not _touch(rhs, u)):
            abs_limits.append((lhs.args[0], rhs))
            continue

        # 3b. Half-inequalities `flow <= fmax` and `-(flow) <= fmax`
        if not _touch(rhs, u) and _touch(lhs, u):
            if isinstance(lhs, N.Neg):
                lower_half.append((lhs.expr, rhs))
            else:
                upper_half.append((lhs, rhs))
            continue
        if not _touch(lhs, u) and _touch(rhs, u) and isinstance(lhs, N.Neg):
            # `-fmax <= flow`  <=>  `-flow <= fmax`
            lower_half.append((rhs, lhs.expr))
            continue

        raise Refuse(f"dual_ascent cannot classify constraint `{to_ascii(c)}`")

    _check_box_pair(u, lo_b, hi_b, dim)

    if len(eqs) == 0:
        raise Refuse("dual_ascent requires an affine equality constraint "
                     f"`{u} . w = d` (use `via pgd(step)` for box-only problems)")
    if len(eqs) > 1:
        raise Refuse("dual_ascent currently derives one scalar equality "
                     f"constraint, got {len(eqs)}")

    if upper_half or lower_half:
        if abs_limits or len(upper_half) != 1 or len(lower_half) != 1 \
                or upper_half[0] != lower_half[0]:
            raise Refuse(
                "two-sided affine limits in dual_ascent must either be written "
                "`abs(flow) <= fmax` or pair matching `flow <= fmax` and "
                "`-(flow) <= fmax` constraints")
        abs_limits.append(upper_half[0])

    if len(abs_limits) > 1:
        raise Refuse("stack multiple limited lines as rows of one matrix "
                     "`Hm` in `abs((Hm g) + offset) <= fmax`")

    line_spec = None
    if abs_limits:
        flow_node, fmax_node = abs_limits[0]
        hm_name, m_lines, off_node, off_sgn = _parse_affine_flow(
            flow_node, u, dim, consts)
        fmax_val = _fold_bound(fmax_node, m_lines, consts, hm_name)
        fvals = fmax_val if isinstance(fmax_val, list) else [fmax_val] * m_lines
        if any(v < 0.0 for v in fvals):
            raise Refuse(f"line/capacity limit `{to_ascii(fmax_node)}` has a "
                         f"negative bound ({fmax_val})")
        line_spec = (hm_name, m_lines, off_node, off_sgn, fmax_node, fmax_val)

    return (lo_b, hi_b, lo_expr, hi_expr), eqs[0], line_spec


def _fresh_name(preferred: str, taken: set[str]) -> str:
    if preferred not in taken:
        return preferred
    k = 1
    while f"{preferred}_{k}" in taken:
        k += 1
    return f"{preferred}_{k}"


def _emit_const_lines(constants: dict) -> list[str]:
    lines = []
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
    return lines


def _derive_dual_ascent(d, pick, mean, via, stream_names: list, steps: int,
                        fn_name: str, init: dict | None,
                        constants: dict | None,
                        price_floor: float | None = None) -> str:
    """Symbolically derive same-tick projected dual ascent from a separable
    strictly convex primal QP with box bounds, equality, and optional
    two-sided affine line/capacity limits."""
    consts = dict(constants or {})
    if len(pick.binds) != 1 or not isinstance(pick.binds[0], N.BindType):
        raise Refuse("dual_ascent requires a single vector primal unknown "
                     "`@[g: [n]]`")
    b0 = pick.binds[0]
    ty = b0.type
    dims = None
    if isinstance(ty, N.TShape) and len(ty.shape) == 1:
        d0 = _fold(ty.shape[0], {}, {}, {})
        if d0 is not None and d0 >= 1 and d0 == int(d0):
            dims = int(d0)
    if dims is None:
        raise Refuse(f"dual_ascent unknown '{b0.name}' must be a 1D vector "
                     "`name: [n]`")
    u, n = b0.name, dims

    if mean.constraints:
        raise Refuse("place `st` constraints on the `@[...]` selection, "
                     "not inside `E (...)`")
    if not pick.constraints:
        raise Refuse(f"'{d.name}' uses `dual_ascent` without `st` constraints")

    quad_a, lin_terms = _parse_separable_qp(mean.body, u, n, consts)
    box_info, (w_node, d_node), line_spec = _parse_dual_constraints(
        pick.constraints, u, n, consts)
    lo_b, hi_b, lo_expr, hi_expr = box_info

    # Step sizes: 1 arg (alpha) without line limits, 2 args (alpha, beta) with
    s_args = [_fold(a, _const_ctx(consts), {}, {}) for a in via.solver.args]
    if any(v is None for v in s_args):
        raise Refuse("dual_ascent step size(s) must fold to positive numbers")
    need_args = 2 if line_spec is not None else 1
    if len(s_args) != need_args:
        what = ("two step sizes `dual_ascent(alpha, beta)` when two-sided "
                "affine limits are present" if need_args == 2
                else "one step size `dual_ascent(alpha)` when only an "
                     "equality constraint is present")
        raise Refuse(f"dual_ascent expects {what}, got {len(s_args)}")
    if any(float(v) <= 0.0 for v in s_args):
        raise Refuse(f"dual_ascent step sizes must be positive, got {s_args}")
    alpha = float(s_args[0])
    beta = float(s_args[1]) if need_args == 2 else None

    # Options on `via`: `cap <number>` and `start <dual_reg>: <val>`
    dual_shapes = {"lam": None}
    if line_spec is not None:
        m_lines = line_spec[1]
        dual_shapes["mup"] = m_lines
        dual_shapes["mum"] = m_lines
    cap_val = None
    start = {}
    c_ctx = _const_ctx(consts)
    for o in via.options:
        if o.key == "cap" and o.target is None:
            if cap_val is not None:
                raise Refuse("duplicate `cap` option on `dual_ascent`")
            cv = _fold(o.value, c_ctx, {}, {})
            if cv is None or float(cv) <= 0.0:
                raise Refuse("`cap` on `dual_ascent` must be a positive number")
            cap_val = float(cv)
        elif o.key == "start" and o.target in dual_shapes:
            start[o.target] = _start_value(o.value, o.target)
        else:
            raise Refuse(
                f"the solver option '{o.key}' {o.target or ''} is not "
                "derived by dual_ascent; supported options are `cap <max>` "
                f"and `start <{'|'.join(dual_shapes)}>: <value>`")

    if price_floor is not None and (
            cap_val is None or not -cap_val <= price_floor < cap_val):
        raise Refuse(f"price_floor {price_floor} needs a `cap` above it, and "
                     "cannot lie below -cap")
    lam_lo = None if cap_val is None else \
        -cap_val if price_floor is None else float(price_floor)

    for k, v in (init or {}).items():
        if k in start:
            raise Refuse(f"'{k}' is started twice, by the solver line and by init")
        start[k] = v
    for k, v in start.items():
        if k not in dual_shapes:
            raise Refuse(f"init starts '{k}', which is not a dual register "
                         f"({list(dual_shapes)})")
        if _dims(v) != dual_shapes[k]:
            raise Refuse(f"the start of '{k}' does not have its shape")
        vals = v if isinstance(v, (list, tuple)) else [v]
        if k in ("mup", "mum") and any(float(x) < -1e-12 for x in vals):
            raise Refuse(f"the start of '{k}' cannot be negative")
        low = lam_lo if k == "lam" else 0.0
        if cap_val is not None and any(
                float(x) < low - 1e-12 or float(x) > cap_val + 1e-12 for x in vals):
            raise Refuse(f"the start of '{k}' lies outside [{low}, {cap_val}]")

    stream_set = set(stream_names)
    taken = (set(consts) | stream_set
             | {fn_name, u, "lam", "mup", "mum", "N", "t"})

    inv2a_name = _fresh_name("c2_inv", taken)
    taken.add(inv2a_name)
    derived_consts = dict(consts)
    derived_consts[inv2a_name] = [1.0 / (2.0 * a_i) for a_i in quad_a]

    ht_name = None
    if line_spec is not None:
        hm_name, m_lines, off_node, off_sgn, fmax_node, _ = line_spec
        hm_mat = consts[hm_name]
        ht_name = _fresh_name(f"{hm_name}_T", taken)
        taken.add(ht_name)
        derived_consts[ht_name] = [
            [float(hm_mat[r][c]) for r in range(m_lines)]
            for c in range(n)
        ]

    # Render primal KKT stationary response u*(y[t-1])
    w_str = _render_ast(w_node, stream_set)
    d_str = _render_ast(d_node, stream_set)
    if line_spec is None:
        price_u = f"(lam[t-1] * {w_str})"
    else:
        price_u = f"((lam[t-1] * {w_str}) - {ht_name} (mup[t-1] - mum[t-1]))"

    if not lin_terms:
        u_unc = f"({inv2a_name} * {price_u})"
    else:
        b_parts = []
        for coeff, bnode in lin_terms:
            bs = _render_ast(bnode, stream_set)
            b_parts.append(bs if coeff == 1.0 else f"({coeff!r} * {bs})")
        b_str = b_parts[0]
        for bp in b_parts[1:]:
            b_str = f"({b_str} + {bp})"
        u_unc = f"({inv2a_name} * ({price_u} - {b_str}))"

    lo_is_zero = (lo_b is not None and (
        (isinstance(lo_b, float) and lo_b == 0.0)
        or (isinstance(lo_b, list) and all(x == 0.0 for x in lo_b))
    ))
    if lo_is_zero and hi_b is not None:
        hi_s = (_render_ast(hi_expr, stream_set)
                if isinstance(hi_expr, N.Name) and hi_expr.id in consts
                else _fmt_bound(hi_b))
        u_star = f"({hi_s} - relu({hi_s} - relu({u_unc})))"
    else:
        u_star = _project_expr(u_unc, (lo_b, hi_b))

    # Render dual updates
    lam_raw = f"lam[t-1] + {alpha!r} * ({d_str} - ({u_star} . {w_str}))"
    # the price of an equality takes either sign; only a limit's toll is >= 0
    lam_rhs = (f"clip({lam_raw}, {lam_lo!r}, {cap_val!r})"
               if cap_val is not None else lam_raw)

    lines = [
        "-- DERIVED by sel2rtl.derive (THESIS.md T2): nobody wrote",
        "-- the dual-ascent updates below. They come from KKT stationarity on",
        f"--   {to_ascii(mean.body)}",
        f"-- subject to {', '.join(to_ascii(c) for c in pick.constraints)}.",
    ]
    lines += _emit_const_lines(derived_consts)
    lines += [f"N = {steps - 1}", "",
              f"{fn_name}({', '.join(stream_names)}) = lam",
              f"  where lam[t: 0..N] = {lam_rhs}"]

    if line_spec is not None:
        hm_name, m_lines, off_node, off_sgn, fmax_node, fmax_val = line_spec
        hm_u = f"({hm_name} {u_star})"
        if off_node is None:
            flow_str = hm_u
        else:
            off_s = _render_ast(off_node, stream_set)
            op_s = "+" if off_sgn > 0 else "-"
            flow_str = f"({hm_u} {op_s} {off_s})"
        fmax_s = (_render_ast(fmax_node, stream_set)
                  if isinstance(fmax_node, N.Name) and fmax_node.id in consts
                  else _fmt_bound(fmax_val))
        mup_raw = f"mup[t-1] + {beta!r} * ({flow_str} - {fmax_s})"
        mum_raw = f"mum[t-1] - {beta!r} * ({flow_str} + {fmax_s})"
        if cap_val is not None:
            mup_rhs = f"clip({mup_raw}, 0.0, {cap_val!r})"
            mum_rhs = f"clip({mum_raw}, 0.0, {cap_val!r})"
        else:
            mup_rhs = f"relu({mup_raw})"
            mum_rhs = f"relu({mum_raw})"
        lines.append(f"        mup[t: 0..N] = {mup_rhs}")
        lines.append(f"        mum[t: 0..N] = {mum_rhs}")

    lam_init = float(start.get("lam", 0.0))
    lines.append(f"        lam[0] = {lam_init!r}")
    if line_spec is not None:
        m_lines = line_spec[1]
        for rnm in ("mup", "mum"):
            rv = start.get(rnm, [0.0] * m_lines)
            base = "[" + ", ".join(repr(float(x)) for x in rv) + "]"
            lines.append(f"        {rnm}[0] = {base}")
    return "\n".join(lines) + "\n"


def _parse_top_selection(selection: str, plain_ok: bool = False):
    """plain_ok: with no stream to average over, an objective may be written
    without `E (...)`; it is read as if it had one."""
    try:
        stmts = parse(re.sub(r"\bE\b(?!\s*\[)", "E[zzsample ~ zzstream]",
                             selection))
    except ParseError as e:
        raise Refuse(f"SEL cannot read the selection: {e}") from None
    sels = [d for d in stmts if isinstance(d, N.Def)
            and isinstance(d.body, N.Binder) and d.body.kind == "argmin"]
    if len(sels) != 1:
        raise Refuse("no selection of the form `name = @[...] E (...)` "
                     "found")
    d, pick, mean = sels[0], sels[0].body, sels[0].body.body
    if not isinstance(mean, N.Binder) or mean.kind != "E":
        if not plain_ok:
            raise Refuse(
                f"'{d.name}' has no `E (...)`. Over streams the objective "
                "is the mean of a loss on each sample, written "
                f"`{d.name} = @[...] E (...)`; only an objective that "
                "reads no stream may leave it out")
        shell = parse("zz = @[zzq: R] E[zzsample ~ zzstream] (0)")[0].body.body
        mean = dataclasses.replace(shell, body=mean)
    if d.params is not None or d.index is not None or d.where:
        raise Refuse(f"'{d.name}' has parameters, an index or a "
                     "where-block, which the deriver does not read")
    if [b.names for b in mean.binds] != [("zzsample",)] \
            or mean.binds[0].dist != N.Name("zzstream"):
        raise Refuse("the expectation is over the streams' own samples, "
                     "written `E (...)`; a named draw is not derived")
    vias = [v for v in stmts if isinstance(v, N.Strategy)]
    if len(vias) == 1 and vias[0].target == d.name \
            and vias[0].solver == N.Name("exact"):
        for st in stmts:
            if st is not d and st is not vias[0]:
                raise Refuse(f"the deriver does not read `{to_ascii([st])}`: "
                             "one objective and its solver line are the input")
        return d, pick, mean, vias[0]
    if (len(vias) != 1 or vias[0].target != d.name
            or not isinstance(vias[0].solver, N.Call)
            or not isinstance(vias[0].solver.fn, N.Name)
            or vias[0].solver.fn.id not in ("sgd", "pgd", "dual_ascent")):
        raise Refuse("no solver line of the form `name via sgd(step)`, "
                     "`name via pgd(step)`, `name via exact`, or "
                     "`name via dual_ascent(alpha[, beta])` found")
    for st in stmts:
        if st is not d and st is not vias[0]:
            raise Refuse(f"the deriver does not read `{to_ascii([st])}`: "
                         "one objective and its solver line are the input")
    return d, pick, mean, vias[0]


def _read_selection(selection, consts=None, plain_ok=False):
    """(objective, solver_kind, step_size, [(unknown, shape)], {unknown: start}, boxes)."""
    d, pick, mean, via = _parse_top_selection(selection, plain_ok)
    solver_kind = via.solver.fn.id
    if len(via.solver.args) != 1 \
            or _fold(via.solver.args[0], {}, {}, {}) is None:
        raise Refuse(f"`{solver_kind}` takes one numeric step size: "
                     f"`{d.name} via {solver_kind}(step)`")
    step = _fold(via.solver.args[0], {}, {}, {})
    if step <= 0:
        raise Refuse(f"{solver_kind} step size must be positive, got {step}")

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
                         "not keep them (use `via pgd(step)` for box "
                         "constraints or `via dual_ascent(...)` for "
                         "equality/line limits)")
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
    for o in via.options:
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


def _read_output(output, taken):
    """`output=(name, expression)`: what the derived machine publishes at
    each step, in place of its whole state. Returns the name and the tree."""
    try:
        name, text = output
        stmts = parse(f"{name} = {text}")
    except (TypeError, ValueError):
        raise Refuse("output is a pair: a name and a SEL expression") from None
    except ParseError as e:
        raise Refuse(f"SEL cannot read the output: {e}") from None
    if (len(stmts) != 1 or not isinstance(stmts[0], N.Def)
            or stmts[0].name != name or stmts[0].params is not None
            or stmts[0].index is not None or stmts[0].where):
        raise Refuse("the output is one name and one expression")
    if name in taken:
        raise Refuse(f"the output's name '{name}' is already in use")
    return name, stmts[0].body


def _output_lines(name, rhs):
    """The output as a register: the expression over the previous step's
    state and samples. SEL reads an earlier iterate only from a recurrence,
    hence the term that multiplies the register's own past by zero."""
    return [f"        {name}[t: 0..N] = 0.0 * {name}[t-1] + {rhs}",
            f"        {name}[0] = 0"]


def _derive_exact(d, pick, mean, via, stream_names: list, steps: int,
                  fn_name: str, output=None) -> str:
    """`via exact`: the minimiser in closed form, kept as a running
    statistic. Today one closed form is known, cross-entropy over a table:

        @[B: [k, m]] E (xent(B onehot(c, m), y))

    Setting the gradient in column j to zero over the samples with c = j,
    sum (softmax(B_j) - onehot(y, k)) = 0, gives softmax(B_j) = n_j / sum n_j
    where n[i, j] counts the samples with y = i and c = j. So B_j = log n_j
    up to a constant per column, and the statistic n is all there is to
    keep: one increment per sample."""
    no = ("`exact` has no closed form for this objective; it derives "
          "`@[B: [k, m]] E (xent(B onehot(c, m), y))` with c and y streams")
    if via.options or len(pick.binds) != 1 or pick.constraints:
        raise Refuse(no)
    b = pick.binds[0]
    ty = getattr(b, "type", None)
    dims = ([_fold(x, {}, {}, {}) for x in ty.shape]
            if isinstance(b, N.BindType) and isinstance(ty, N.TShape) else [])
    if len(dims) != 2 or any(x is None or x < 1 or x != int(x) for x in dims):
        raise Refuse(no)
    k, m = (int(x) for x in dims)
    e = mean.body
    if not (isinstance(e, N.Call) and e.fn == N.Name("xent") and len(e.args) == 2):
        raise Refuse(no)
    z, y = e.args
    if not (isinstance(z, N.App) and z.fn == N.Name(b.name)
            and isinstance(z.arg, N.Call) and z.arg.fn == N.Name("onehot")
            and len(z.arg.args) == 2 and _fold(z.arg.args[1], {}, {}, {}) == m
            and isinstance(z.arg.args[0], N.Name) and isinstance(y, N.Name)
            and {z.arg.args[0].id, y.id} <= set(stream_names)
            and z.arg.args[0].id != y.id):
        raise Refuse(no)
    c = z.arg.args[0].id
    n = _fresh_name("n", {b.name, fn_name} | set(stream_names))
    zeros = "[" + ", ".join("[" + ", ".join(["0.0"] * m) + "]" for _ in range(k)) + "]"
    ret, out = n, []
    if output is not None:
        ret, o = _read_output(output, {b.name, fn_name, n, "N", "t"} | set(stream_names))
        # the counts stand in for the table only where a constant per column
        # cannot matter: the largest entry of one column
        if not (isinstance(o, N.Call) and o.fn == N.Name("top") and len(o.args) == 1
                and isinstance(o.args[0], N.App) and o.args[0].fn == N.Name(b.name)
                and isinstance(o.args[0].arg, N.Call)
                and o.args[0].arg.fn == N.Name("onehot")
                and len(o.args[0].arg.args) == 2
                and isinstance(o.args[0].arg.args[0], N.Name)
                and o.args[0].arg.args[0].id in stream_names
                and _fold(o.args[0].arg.args[1], {}, {}, {}) == m):
            raise Refuse(f"under `exact` the machine keeps counts, which equal "
                         f"log {b.name} only up to a constant per column; the "
                         f"one output they give is `top({b.name} onehot(s, {m}))` "
                         "for a stream s")
        s_ = o.args[0].arg.args[0].id
        out = _output_lines(ret, f"top({n}[t-1] onehot({s_}[t-1], {m}))")
    return "\n".join([
        "-- DERIVED by sel2rtl.derive (THESIS.md T2): nobody wrote",
        "-- the update below. It is the exact minimiser of",
        f"--   {to_ascii(e)}",
        f"-- over the samples so far: {b.name} = log {n} up to a constant per",
        f"-- column, where {n}[i, j] counts the samples with {y.id} = i and",
        f"-- {c} = j. So top({b.name} onehot({c}, {m})) = top({n} onehot({c}, {m})).",
        f"N = {steps - 1}", "",
        f"{fn_name}({', '.join(stream_names)}) = {ret}",
        f"  where {n}[t: 0..N] = {n}[t-1] + (reshape(onehot({y.id}[t-1], {k}), {k}, 1)"
        f" * reshape(onehot({c}[t-1], {m}), 1, {m}))",
        f"        {n}[0] = {zeros}", *out]) + "\n"


def derive_sgd(selection: str, stream_names: list, steps: int,
               fn_name: str, init: dict = None,
               constants: dict = None, price_floor: float = None,
               output: tuple = None) -> str:
    """Turn an objective (+ optional constraints) + solver line
    (`sgd`, `pgd`, `exact` or `dual_ascent`) into the update recurrence as SEL.

    With no stream there is nothing to average over, and the objective
    may be written without `E (...)`: `f = @[x: R, y: R] (1 - x)^2 + ...`.

    The derived function returns its unknown. Where the selection has
    several and each is one number, it returns them all, `[x, y]`, in the
    order they are declared; where any is a vector or a matrix, it returns
    the first. With
    `output=(name, expression)` it returns the expression instead, a number
    worked out at each step from the unknowns and samples of the step
    before: `output=("pred", "top(B onehot(c, 65))")`.

    `cap C` holds a balance's price to [-C, C]: the price of an equality can
    take either sign. Where it is known not to fall below some value, say so
    with price_floor; nothing here checks it."""
    plain_ok = not stream_names
    d_top, pick_top, mean_top, via_top = _parse_top_selection(selection,
                                                              plain_ok)
    if via_top.solver == N.Name("exact"):
        if init or price_floor is not None:
            raise Refuse("`exact` takes no start and no price floor")
        return _derive_exact(d_top, pick_top, mean_top, via_top,
                             stream_names, steps, fn_name, output=output)
    if via_top.solver.fn.id == "dual_ascent":
        if output is not None:
            raise Refuse("an output is not derived for dual_ascent, whose "
                         "machine returns its prices")
        return _derive_dual_ascent(d_top, pick_top, mean_top, via_top,
                                   stream_names, steps, fn_name,
                                   init=init, constants=constants,
                                   price_floor=price_floor)
    if price_floor is not None:
        raise Refuse("price_floor is for dual_ascent, which has a price")

    expr, solver_kind, step, unknowns, start, boxes = _read_selection(
        selection, consts=constants, plain_ok=plain_ok)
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
    lines += _emit_const_lines(constants)
    ret, out_tree = unknowns[0][0], None
    if len(unknowns) > 1 and all(n is None for _, n in unknowns):
        # several numbers: the function returns them all, in the order
        # the selection declares them
        ret = "[" + ", ".join(u for u, _ in unknowns) + "]"
    if output is not None:
        ret, out_tree = _read_output(output, names | {fn_name, "N", "t"}
                                     | set(constants or {}))
    lines += [f"N = {steps - 1}", "",
              f"{fn_name}({', '.join(stream_names)}) = {ret}"]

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
    if out_tree is not None:
        lines += _output_lines(ret, _render_ast(out_tree, names))
    return "\n".join(lines) + "\n"


derive = derive_sgd
