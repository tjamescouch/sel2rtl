"""Milestone 4: congested locational prices, in hardware (no delay).

lmp5.sel and lmp14.sel run same-tick projected dual ascent -- the energy
price and both line-multiplier vectors as fixed-point registers, every
projection a relu, generator outputs evaluated from t-1 duals with no
intermediate g[t-1] register delay. slice's referees hold (integer
reference, Icarus bit-exact, SEL float); this runner then verifies:

- L = lambda_max(A^{1/2} M Q^{-1} M^T A^{1/2}) < 2 per case;
- at rest, bus prices match the certified reference JSON within 0.001 $/MWh;
- congestion is real and located on the exact binding lines and sides;
- on pjm5q, a +50 MW proportional load step with no reset walks all five
  prices to a fresh certified reference of the stepped case;
- 40 random dual starts per case settle on the compiled fixed-point
  circuit to within 0.005 $/MWh of the reference.
"""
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

WIDTH, FRAC = 24, 16
N_STARTS = 40

# exact binary step fractions retuned under the no-delay L < 2 theorem
CFG = {
    "pjm5q": dict(alpha=0.25, beta=3.25, step_at=1200, step_mw=50.0,
                  settle_steps=600),
    "ieee14c": dict(alpha=0.5625, beta=0.6875, step_at=None, step_mw=0.0,
                    settle_steps=800),
}


def icarus(name: str) -> None:
    tools.icarus(name, OUT)


def run(case_name: str) -> None:
    case = CASES[case_name]
    cfg = CFG[case_name]
    fname, n_steps = gen_dual.LMP_SPECS[case_name]
    name = fname.rsplit(".", 1)[0]
    src = gen_dual.render_lmp(case_name, n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

    L = gen_dual.dual_lipschitz(case_name, cfg["alpha"], cfg["beta"])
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

    step_at = cfg["step_at"] if cfg["step_at"] is not None else n_steps
    dload = ([0.0] * step_at
             + [cfg["step_mw"] / base] * (n_steps - 1 - step_at)
             + [0.0])

    consts = {
        "alpha": cfg["alpha"], "beta": cfg["beta"], "D0": D, "Dinv": 1.0 / D,
        "pmax": [float(v) for v in pmax_arr],
        "c1": [float(v) for v in c1_arr],
        "c2inv": [float(v) for v in c2inv_arr],
        "onesg": [1.0] * case.n_gen,
        "fmax": [float(v) for v in case.line_limit[rows]],
        "f0": [float(v) for v in f0],
        "Hm": [[float(v) for v in r_] for r_ in H],
        "Ht": [[float(v) for v in r_] for r_ in H.T],
    }
    sidecar = {
        "name": name,
        "function": "lmp5",
        "streams": ["dload"],
        "constants": consts,
        "format": {"width": WIDTH, "fraction": FRAC},
        "float_check": {
            "call": "lmp5(dload, {alpha}, {beta}, {D0}, {Dinv}, {pmax}, "
                    "{c1}, {c2inv}, {onesg}, {fmax}, {f0}, {Hm}, {Ht})",
            "register": "lam", "max_error": 0.05},
        "formal": {"bounds": {"dload": [-1.0, 1.0]}},
    }
    rep = sl.build(HERE / fname, sidecar, OUT, {"dload": dload})
    print(f"{name} (L={L:.3f} < 2): {rep['steps']} steps, "
          f"{rep['multipliers_or_tables']} multiplier sites, max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} (bound 0.05)")
    icarus(name)

    d = sl.read_function(src, "lmp5", sidecar["streams"], consts,
                         WIDTH, FRAC, name)
    tr = sl.reference_run(d, {"dload": dload})
    S = float(1 << FRAC)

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
    assert err_rest < 0.001, (lmp, lmp_ref)
    flow = H @ g + f0
    binding = {int(k): v for k, v in ref["binding_lines"].items()}
    located = []
    for k in range(len(rows)):
        mu_net_ref = binding.get(rows[k], 0.0) / base    # $/MWh, <=0 upper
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

    # 40 random dual starts on the compiled fixed-point circuit
    rng = np.random.default_rng(5 if case_name == "pjm5q" else 14)
    zeros = {"dload": [0.0] * cfg["settle_steps"]}
    worst_start = 0.0
    for _ in range(N_STARTS):
        inits = {"lam": float(rng.uniform(0.0, 60.0))}
        for k in range(len(rows)):
            inits[f"mup__{k}"] = float(rng.uniform(0.0, 60.0))
            inits[f"mum__{k}"] = float(rng.uniform(0.0, 60.0))
        d_start = dataclasses.replace(
            d, regs=[(n, op, inits[n]) for n, op, _ in d.regs])
        tr_s = sl.reference_run(d_start, zeros)
        _, _, _, _, lmp_s = market(tr_s, -1)
        err_s = float(np.max(np.abs(lmp_s - lmp_ref)))
        assert err_s < 0.005, (inits, lmp_s, lmp_ref, err_s)
        worst_start = max(worst_start, err_s)
    print(f"  {N_STARTS} random dual starts settle on the fixed-point "
          f"circuit within {worst_start:.1e} $/MWh")

    if cfg["step_at"] is None:
        return
    stepped = dataclasses.replace(
        case, name=f"{case_name}_step",
        load=case.load * (1.0 + (cfg["step_mw"] / base) / D))
    _, _, lmp2, _, _ = reference.solve(stepped)
    lam, mup, mum, g, lmp = market(tr, len(tr["lam"]) - 2)
    err_step = float(np.max(np.abs(lmp - lmp2 / base)))
    assert err_step < 0.02, (lmp, lmp2 / base)
    print(f"  +{cfg['step_mw']:g} MW at step {step_at}, no reset: all "
          f"{case.n_bus} prices walk to the fresh certified reference "
          f"within {err_step:.1e} $/MWh")


if __name__ == "__main__":
    for nm in sys.argv[1:] or list(gen_dual.LMP_SPECS):
        run(nm)
