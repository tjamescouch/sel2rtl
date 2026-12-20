"""Milestone 4: congested locational prices, in hardware (no delay, Q9.15,
box-clamped to [0, 100] $/MWh)."""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from sel2rtl import slice as sl  # noqa: E402
from sel2rtl import tools  # noqa: E402

import gen_dual  # noqa: E402
import reference  # noqa: E402
from cases import CASES  # noqa: E402

N_STARTS = 40

RUN_CFG = {
    "pjm5q": dict(step_at=1200, step_mw=50.0, settle_steps=600),
    "ieee14c": dict(step_at=None, step_mw=0.0, settle_steps=800),
}


def icarus(name: str) -> None:
    tools.icarus(name, OUT)


def run(case_name: str) -> None:
    case = CASES[case_name]
    rcfg = RUN_CFG[case_name]
    fname, n_steps = gen_dual.LMP_SPECS[case_name]
    name = fname.rsplit(".", 1)[0]
    src = gen_dual.render_lmp(case_name, n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")
    sidecar = json.loads((HERE / f"{name}.json").read_text())
    assert sidecar == gen_dual.sidecar_lmp(case_name, name), (
        f"{name}.json drifted from gen_dual.py; re-run gen_dual.py")

    consts = sidecar["constants"]
    L = gen_dual.dual_lipschitz(case_name, consts["alpha"], consts["beta"])
    assert L < 2.0, f"{case_name}: L = {L:.4f} >= 2.0"

    ref = json.loads((HERE / f"{case_name}_reference.json").read_text())
    base = ref["base_mva"]
    lmp_ref = np.array(ref["lmp_usd_per_mwh"])

    ptdf = case.ptdf()
    Cg = case.gen_map()
    rows = [k for k in range(case.n_line)
            if np.isfinite(case.line_limit[k])]
    H = (ptdf @ Cg)[rows]
    f0 = ptdf[rows] @ (-case.load)
    D = float(np.sum(case.load))
    pmax_arr = case.gen_pmax
    c1_arr = case.gen_c1 / base
    c2inv_arr = base / (2.0 * case.gen_c2)

    step_at = rcfg["step_at"] if rcfg["step_at"] is not None else n_steps
    dload = ([0.0] * step_at
             + [rcfg["step_mw"] / base] * (n_steps - 1 - step_at)
             + [0.0])

    rep = sl.build(HERE / fname, sidecar, OUT, {"dload": dload})
    w = sidecar["format"]["width"]
    f = sidecar["format"]["fraction"]
    print(f"{name} (Q{w - f}.{f}, cap={consts['cap']:g}, L={L:.3f} < 2): "
          f"{rep['steps']} steps, {rep['multipliers_or_tables']} multiplier "
          f"sites, max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound 0.05)")
    icarus(name)

    d = sl.read_function(src, "lmp5", sidecar["streams"], consts,
                         w, f, name)
    tr = sl.reference_run(d, {"dload": dload})
    S = float(1 << f)

    def market(trace, t):
        lam = trace["lam"][t] / S
        mup = np.array([trace[f"mup__{k}"][t] for k in range(len(rows))]) / S
        mum = np.array([trace[f"mum__{k}"][t] for k in range(len(rows))]) / S
        g = np.clip(c2inv_arr * (lam - H.T @ (mup - mum) - c1_arr),
                    0.0, pmax_arr)
        lmp = lam - ptdf[rows].T @ (mup - mum)
        return lam, mup, mum, g, lmp

    # at rest: prices, located congestion, flows on their limits
    lam, mup, mum, g, lmp = market(tr, step_at - 1)
    err_rest = float(np.max(np.abs(lmp - lmp_ref)))
    assert err_rest < 0.002, (lmp, lmp_ref)
    flow = H @ g + f0
    binding = {int(k): v for k, v in ref["binding_lines"].items()}
    located = []
    for k in range(len(rows)):
        mu_net_ref = binding.get(rows[k], 0.0) / base
        if mu_net_ref < -1e-6:       # upper limit binds
            assert abs(mup[k] + mu_net_ref) < 0.02 and mum[k] < 0.01, \
                (k, mup[k], mum[k], mu_net_ref)
            assert abs(flow[k] - case.line_limit[rows[k]]) * base < 1.0
            located.append((rows[k], "+", mup[k]))
        elif mu_net_ref > 1e-6:      # lower limit binds
            assert abs(mum[k] - mu_net_ref) < 0.02 and mup[k] < 0.01, \
                (k, mup[k], mum[k], mu_net_ref)
            assert abs(flow[k] + case.line_limit[rows[k]]) * base < 1.0
            located.append((rows[k], "-", mum[k]))
        else:
            assert mup[k] < 0.01 and mum[k] < 0.01, (k, mup[k], mum[k])
    desc = ", ".join(
        f"line {case.line_from[r] + 1}-{case.line_to[r] + 1} at its "
        f"{'upper' if sgn == '+' else 'lower'} limit, mu {m:.2f} $/MWh"
        for r, sgn, m in located)
    print(f"  at rest: {case.n_bus} bus prices within {err_rest:.1e} $/MWh "
          f"of the reference; binding exactly as certified: {desc}")

    # 40 random dual starts across the FULL [0, cap] box on fixed-point RTL
    rng = np.random.default_rng(5 if case_name == "pjm5q" else 14)
    zeros = {"dload": [0.0] * rcfg["settle_steps"]}
    cap = float(consts["cap"])
    worst_start = 0.0
    for _ in range(N_STARTS):
        inits = {"lam": float(rng.uniform(0.0, cap))}
        for k in range(len(rows)):
            inits[f"mup__{k}"] = float(rng.uniform(0.0, cap))
            inits[f"mum__{k}"] = float(rng.uniform(0.0, cap))
        d_start = dataclasses.replace(
            d, regs=[(n, op, inits[n]) for n, op, _ in d.regs])
        tr_s = sl.reference_run(d_start, zeros)
        _, _, _, _, lmp_s = market(tr_s, -1)
        err_s = float(np.max(np.abs(lmp_s - lmp_ref)))
        assert err_s < 0.005, (inits, lmp_s, lmp_ref, err_s)
        worst_start = max(worst_start, err_s)
    print(f"  {N_STARTS} random dual starts in [0, {cap:g}] settle on the "
          f"fixed-point circuit within {worst_start:.1e} $/MWh")

    if rcfg["step_at"] is None:
        return
    stepped = dataclasses.replace(
        case, name=f"{case_name}_step",
        load=case.load * (1.0 + (rcfg["step_mw"] / base) / D))
    _, _, lmp2, _, _ = reference.solve(stepped)
    lam, mup, mum, g, lmp = market(tr, len(tr["lam"]) - 2)
    err_step = float(np.max(np.abs(lmp - lmp2 / base)))
    assert err_step < 0.02, (lmp, lmp2 / base)
    print(f"  +{rcfg['step_mw']:g} MW at step {step_at}, no reset: all "
          f"{case.n_bus} prices walk to the fresh certified reference "
          f"within {err_step:.1e} $/MWh")


if __name__ == "__main__":
    for nm in sys.argv[1:] or list(gen_dual.LMP_SPECS):
        run(nm)
