"""Milestone 0: trusted flows and LMPs, from an independent solver.

DC optimal power flow in shift-factor form:

    min_g  sum_i c2_i g_i^2 + c1_i g_i
    s.t.   sum_i g_i = sum_b d_b              (energy balance, dual lam)
           -f_max <= PTDF (Cg g - d) <= f_max (line limits, duals mu+-)
           0 <= g_i <= pmax_i

Linear-cost cases (PJM5) go through scipy.optimize.linprog (HiGHS),
whose exact duals give the LMPs:

    LMP_b = lam + sum_l (mu+_l - mu-_l) PTDF[l, b]

(the sign is fixed by the certificate below, not by convention).
Quadratic-cost cases go through an active-set loop: solve the
equality-constrained KKT system for the current binding set, add the
worst violated limit or drop the most negative multiplier, repeat --
exact linear algebra at every step, no tolerance tuning.

Every answer must then earn its place through the certificate:
balance, limits, bounds, stationarity (each strictly-interior
generator's marginal cost equals the LMP at its bus), complementary
slackness, and no random feasible perturbation lowering the objective.
A reference that fails its own KKT conditions raises; nothing is
written.

    python3 sel2rtl/examples_grid/reference.py            # both cases
    python3 sel2rtl/examples_grid/reference.py pjm5       # one case

Writes <case>_reference.json beside this file.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cases import CASES, Case  # noqa: E402


def _lp(case: Case, ptdf, Cg, d, fmax, rows):
    """Linear costs: HiGHS, with its exact duals."""
    from scipy.optimize import linprog

    ng = case.n_gen
    # rows of PTDF@Cg for the limited lines only
    H = (ptdf @ Cg)[rows]
    base_flow = (ptdf @ (-d))[rows]       # flow with no generation
    A_ub = np.vstack([H, -H])
    b_ub = np.concatenate([fmax[rows] - base_flow, fmax[rows] + base_flow])
    res = linprog(
        c=case.gen_c1,
        A_ub=A_ub, b_ub=b_ub,
        A_eq=np.ones((1, ng)), b_eq=[float(np.sum(d))],
        bounds=list(zip(np.zeros(ng), case.gen_pmax)),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"{case.name}: LP failed: {res.message}")
    g = res.x
    # scipy's marginals ARE dV/d(rhs). The load d_b enters the rhs as
    # +1 in the balance, +PTDF[l,b] in the upper rows and -PTDF[l,b]
    # in the lower rows, so the LMP (dV/dd_b) is assembled directly:
    lam = float(res.eqlin.marginals[0])
    m = res.ineqlin.marginals            # <= 0 (raising a cap relaxes)
    k = len(rows)
    mu_net = m[:k] - m[k:]
    lmp = lam * np.ones(case.n_bus) + ptdf[rows].T @ mu_net
    return g, lmp, {rows[i]: float(mu_net[i]) for i in range(k)
                    if abs(mu_net[i]) > 1e-9}


def _qp_active_set(case: Case, ptdf, Cg, d, fmax, rows):
    """Strictly convex quadratic costs: primal active-set QP (Nocedal &
    Wright 16.5). Iterates stay feasible: start from a feasible vertex
    (the same constraints under the linear cost alone), solve the
    equality-constrained subproblem on the working set, walk until a
    blocking constraint joins, and at a stationary point drop the most
    negative multiplier -- or, when none is negative, the multipliers
    ARE the prices. Small cases only: dense solves throughout."""
    ng = case.n_gen
    if np.any(case.gen_c2 <= 0):
        raise RuntimeError("active-set path needs strictly convex costs")
    Q = np.diag(2.0 * case.gen_c2)
    c = case.gen_c1
    H = (ptdf @ Cg)[rows] if len(rows) else np.zeros((0, ng))
    f0 = (ptdf @ (-d))[rows] if len(rows) else np.zeros(0)
    D = float(np.sum(d))

    # every inequality as a_j^T g <= b_j, labeled for the price assembly
    A_list, b_list, kind = [], [], []
    for i in range(ng):
        e = np.zeros(ng)
        e[i] = 1.0
        A_list.append(e.copy()); b_list.append(case.gen_pmax[i])
        kind.append(("up", i))
        A_list.append(-e); b_list.append(0.0)
        kind.append(("lo", i))
    for k in range(len(rows)):
        A_list.append(H[k].copy()); b_list.append(fmax[rows[k]] - f0[k])
        kind.append(("l+", k))
        A_list.append(-H[k]); b_list.append(fmax[rows[k]] + f0[k])
        kind.append(("l-", k))
    A = np.array(A_list)
    b = np.array(b_list)

    from scipy.optimize import linprog
    res = linprog(c, A_ub=A, b_ub=b, A_eq=np.ones((1, ng)), b_eq=[D],
                  method="highs")
    if not res.success:
        raise RuntimeError(f"{case.name}: no feasible start: {res.message}")
    g = res.x

    # working set: active rows, kept linearly independent with balance
    W: list[int] = []
    E = np.ones((1, ng))
    for j in range(len(b)):
        if abs(A[j] @ g - b[j]) < 1e-9:
            E2 = np.vstack([E, A[j]])
            if np.linalg.matrix_rank(E2) == E2.shape[0]:
                W.append(j)
                E = E2

    for _ in range(500):
        Ew = np.vstack([np.ones((1, ng)), A[W]]) if W else np.ones((1, ng))
        m = Ew.shape[0]
        K = np.zeros((ng + m, ng + m))
        K[:ng, :ng] = Q
        K[:ng, ng:] = Ew.T
        K[ng:, :ng] = Ew
        rhs = np.concatenate([-(Q @ g + c), np.zeros(m)])
        sol = np.linalg.solve(K, rhs)
        p_step = sol[:ng]
        if np.max(np.abs(p_step)) < 1e-11:
            # stationary on the working set: Qg + c + Ew^T y = 0
            lam = -float(sol[ng])
            mu_w = sol[ng + 1:]
            if len(mu_w) == 0 or float(np.min(mu_w)) >= -1e-9:
                lmp = lam * np.ones(case.n_bus)
                mu_net: dict[int, float] = {}
                for j, m_j in zip(W, mu_w):
                    t, k = kind[j]
                    if t == "l+":
                        lmp -= m_j * ptdf[rows[k]]
                        mu_net[rows[k]] = mu_net.get(rows[k], 0.0) - m_j
                    elif t == "l-":
                        lmp += m_j * ptdf[rows[k]]
                        mu_net[rows[k]] = mu_net.get(rows[k], 0.0) + m_j
                return g, lmp, {k: float(v) for k, v in mu_net.items()
                                if abs(v) > 1e-9}
            W.pop(int(np.argmin(mu_w)))
            continue
        # walk to the nearest blocking constraint
        alpha, block = 1.0, None
        Ap = A @ p_step
        for j in range(len(b)):
            if j in W or Ap[j] <= 1e-12:
                continue
            aj = max((b[j] - A[j] @ g) / Ap[j], 0.0)
            if aj < alpha - 1e-15:
                alpha, block = aj, j
        g = g + alpha * p_step
        if block is not None:
            E2 = np.vstack([np.ones((1, ng)), A[W], A[block]])
            if np.linalg.matrix_rank(E2) == E2.shape[0]:
                W.append(block)
    raise RuntimeError("active set did not settle")


def solve(case: Case):
    ptdf = case.ptdf()
    Cg = case.gen_map()
    d = case.load
    fmax = case.line_limit
    rows = [k for k in range(case.n_line) if np.isfinite(fmax[k])]
    if np.all(case.gen_c2 == 0):
        g, lmp, mu = _lp(case, ptdf, Cg, d, fmax, rows)
    else:
        g, lmp, mu = _qp_active_set(case, ptdf, Cg, d, fmax, rows)
    flow = ptdf @ (Cg @ g - d)
    obj = float(case.gen_c2 @ g**2 + case.gen_c1 @ g)
    certify(case, ptdf, g, flow, lmp, mu, obj)
    return g, flow, lmp, mu, obj


def certify(case: Case, ptdf, g, flow, lmp, mu, obj, tol=1e-7):
    """The answer must satisfy its own optimality conditions exactly."""
    d, fmax = case.load, case.line_limit
    assert abs(float(np.sum(g) - np.sum(d))) < tol, "energy balance"
    assert np.all(g > -tol) and np.all(g < case.gen_pmax + tol), "gen bounds"
    assert np.all(np.abs(flow) <= fmax + tol), "line limits"
    # stationarity: a generator strictly inside its bounds earns exactly
    # the LMP at its bus
    for i in range(case.n_gen):
        if tol < g[i] < case.gen_pmax[i] - tol:
            mc = 2.0 * case.gen_c2[i] * g[i] + case.gen_c1[i]
            assert abs(mc - lmp[case.gen_bus[i]]) < 1e-5, (
                f"stationarity: {case.gen_name[i]} mc={mc} "
                f"lmp={lmp[case.gen_bus[i]]}")
        elif g[i] >= case.gen_pmax[i] - tol:
            # at its ceiling a generator must be cheap for its bus, and
            # at zero too dear -- the sign conditions of the KKT
            # multipliers on the bound (F122)
            mc = 2.0 * case.gen_c2[i] * g[i] + case.gen_c1[i]
            assert mc <= lmp[case.gen_bus[i]] + 1e-5, (
                f"at pmax but mc {mc} > lmp {lmp[case.gen_bus[i]]}: "
                f"{case.gen_name[i]}")
        else:
            mc = case.gen_c1[i]
            assert mc >= lmp[case.gen_bus[i]] - 1e-5, (
                f"at zero but mc {mc} < lmp {lmp[case.gen_bus[i]]}: "
                f"{case.gen_name[i]}")
    # EVERY bus price decomposes as lam + line terms: lmp - sum_k mu_k
    # PTDF[k] must be one constant (the energy price) across all buses.
    # The stationarity test above only reaches buses with an interior
    # generator, so a wrong price at any other bus slipped through (F122)
    lam_vec = lmp.astype(float).copy()
    for k, m in mu.items():
        lam_vec -= m * ptdf[k]
    assert float(np.max(lam_vec) - np.min(lam_vec)) < 1e-5, (
        f"prices do not decompose as lam + line terms: {lam_vec}")
    # complementary slackness: a priced line is a binding line
    for k, m in mu.items():
        assert abs(abs(flow[k]) - fmax[k]) < 1e-6, f"slackness on line {k}"
    # no random feasible perturbation does better: 200 FEASIBLE ones,
    # drawing until accepted -- skipped draws used to count (F122)
    rng = np.random.default_rng(0)
    Cg = case.gen_map()
    rows = [k for k in range(case.n_line) if np.isfinite(fmax[k])]
    accepted = 0
    for _ in range(100000):
        if accepted == 200:
            break
        dg = rng.normal(size=case.n_gen) * 0.01
        dg -= dg.mean()                     # stay balanced
        g2 = g + dg
        if np.any(g2 < 0) or np.any(g2 > case.gen_pmax):
            continue
        f2 = ptdf @ (Cg @ g2 - case.load)
        if rows and np.any(np.abs(f2[rows]) > fmax[rows]):
            continue
        o2 = float(case.gen_c2 @ g2**2 + case.gen_c1 @ g2)
        assert o2 >= obj - 1e-9, f"perturbation improved: {o2} < {obj}"
        accepted += 1
    assert accepted == 200, f"only {accepted} feasible perturbations"


# MATPOWER's case5.m stores the solved dispatch in its Pg column
# (40, 170, 323.49, 0, 466.51 MW); the reference must land on it.
PJM5_PUBLISHED_PG_MW = np.array([40.0, 170.0, 323.49, 0.0, 466.51])
# ... and the LMPs the README quotes must be asserted, not just printed
# (F122): the five bus prices of the congested pjm5 solve, $/MWh
PJM5_PUBLISHED_LMP = np.array([16.9774, 26.3845, 30.0000, 39.9427, 10.0000])


def report(case: Case):
    g, flow, lmp, mu, obj = solve(case)
    base = case.base_mva
    if case.name == "pjm5":
        assert np.allclose(g * base, PJM5_PUBLISHED_PG_MW, atol=5e-3), (
            "pjm5 dispatch must match the published answer")
        assert np.allclose(lmp / base, PJM5_PUBLISHED_LMP, atol=5e-4), (
            f"pjm5 LMPs must match the published answer: {lmp / base}")
    print(f"== {case.name}: cost {obj:.2f} $/h")
    for i in range(case.n_gen):
        print(f"  {case.gen_name[i]:<10} bus {case.gen_bus[i] + 1:>2} "
              f"{g[i] * base:8.2f} MW  (max {case.gen_pmax[i] * base:.0f})")
    for k in range(case.n_line):
        lim = ("" if not np.isfinite(case.line_limit[k])
               else f"  limit {case.line_limit[k] * base:.0f}"
               + ("  BINDING" if k in mu else ""))
        print(f"  line {case.line_from[k] + 1}-{case.line_to[k] + 1}: "
              f"{flow[k] * base:8.2f} MW{lim}")
    print("  LMP $/MWh:", " ".join(f"{v / base:.4f}" for v in lmp))
    out = {
        "case": case.name,
        "base_mva": base,
        "dispatch_mw": [round(float(v * base), 6) + 0.0 for v in g],
        "flow_mw": [round(float(v * base), 6) + 0.0 for v in flow],
        "lmp_usd_per_mwh": [round(float(v / base), 6) + 0.0 for v in lmp],
        "binding_lines": {str(k): round(float(v), 6) + 0.0 for k, v in mu.items()},
        "objective_usd_per_h": round(obj, 6),
    }
    path = HERE / f"{case.name}_reference.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"  wrote {path.name}; certificate passed "
          "(KKT + 200 feasible perturbations)")
    return out


def selftest():
    """Exercise the congested quadratic path (no stock case binds a line
    with quadratic costs): ieee14 with line 1-2 capped at 80 MW. The
    active-set answer must satisfy the certificate AND match an
    independent trust-constr solve of the same QP on the primal
    objective."""
    import dataclasses as dc

    from scipy.optimize import Bounds, LinearConstraint, minimize

    base = CASES["ieee14"]
    lim = base.line_limit.copy()
    lim[0] = 80.0 / base.base_mva
    case = dc.replace(base, name="ieee14_cap12", line_limit=lim)
    g, flow, lmp, mu, obj = solve(case)
    assert 0 in mu and abs(abs(flow[0]) * case.base_mva - 80.0) < 1e-5, \
        "the imposed limit must bind"
    assert float(np.ptp(lmp)) > 1e-6, "congestion must separate the LMPs"

    ptdf, Cg, d = case.ptdf(), case.gen_map(), case.load
    fun = lambda x: float(case.gen_c2 @ x**2 + case.gen_c1 @ x)  # noqa: E731
    jac = lambda x: 2.0 * case.gen_c2 * x + case.gen_c1  # noqa: E731
    D = float(np.sum(d))
    shift = float(ptdf[0] @ d)
    res = minimize(
        fun, case.gen_pmax * (D / float(np.sum(case.gen_pmax))),
        jac=jac, method="trust-constr",
        bounds=Bounds(np.zeros(case.n_gen), case.gen_pmax),
        constraints=[
            LinearConstraint(np.ones((1, case.n_gen)), D, D),
            LinearConstraint((ptdf[0] @ Cg)[None, :],
                             -lim[0] + shift, lim[0] + shift),
        ],
        options={"xtol": 1e-14, "gtol": 1e-12, "maxiter": 3000},
    )
    assert res.success, res.message
    assert abs(res.fun - obj) < 1e-4 * obj, (res.fun, obj)

    # the certificate must catch a tampered price at ANY bus, not only
    # at buses with a strictly-interior generator (F122)
    for c in (CASES["pjm5"], case):
        gg, ff, ll, mm, oo = solve(c)
        for b in range(c.n_bus):
            bad_lmp = ll.copy()
            bad_lmp[b] = -999.0 * c.base_mva
            try:
                certify(c, c.ptdf(), gg, ff, bad_lmp, mm, oo)
                raise AssertionError(
                    f"{c.name}: a -999 price at bus {b + 1} passed")
            except AssertionError as e:
                if "passed" in str(e):
                    raise
    print(f"selftest: active-set {obj:.4f} $/h == trust-constr {res.fun:.4f} $/h; "
          f"line 1-2 binds at 80 MW; LMP spread "
          f"{np.ptp(lmp) / case.base_mva:.4f} $/MWh; certificate passed, "
          "and a tampered price at every single bus is refused")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    names = sys.argv[1:] or list(CASES)
    for n in names:
        report(CASES[n])
