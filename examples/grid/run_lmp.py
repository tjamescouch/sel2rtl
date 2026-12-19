"""Milestone 4: congested locational prices, in hardware.

lmp5.sel and lmp14.sel run the full projected dual ascent -- the energy
price and both line-multiplier vectors as fixed-point registers, every
projection a relu, the case data baked through the sidecar. pjm5q
congests on its published 240 MW limit; ieee14c congests on the
IMPOSED 80 MW cap on line 1-2 (the source data carries no limits --
cases.py documents the imposition). slice's referees hold (integer
reference, Icarus bit-exact, SEL float); this runner then reads the
market off the registers:

- at rest, the bus prices assembled from the dual registers
  (lmp = lam - PTDF^T mu_net: the same linear map milestone 2 proved as
  hardware) match the certified reference JSON;
- congestion is real and located: exactly the reference's binding lines
  have charged mu registers, on the correct side, at the reference
  price, and the reconstructed flow sits on the limit;
- on pjm5q, a +50 MW proportional load step with no reset walks all
  five prices to a fresh certified reference of the stepped case.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from sel2rtl import slice as sl  # noqa: E402

import gen_dual  # noqa: E402
import reference  # noqa: E402
from cases import CASES  # noqa: E402

WIDTH, FRAC = 24, 16

# steps obey the Jacobi second-order bound sqrt(alpha * dual slope) < 1,
# measured per case; step_at/step_mw: the tracking exercise (pjm5q only)
CFG = {
    "pjm5q": dict(alpha=0.6, beta=1.2, step_at=1200, step_mw=50.0),
    "ieee14c": dict(alpha=0.3, beta=0.8, step_at=None, step_mw=0.0),
}


def icarus(name: str) -> None:
    iv = shutil.which("iverilog")
    if not iv:
        if __import__("os").environ.get("SEL2RTL_REQUIRE_ICARUS"):
            raise SystemExit("iverilog is required (SEL2RTL_REQUIRE_ICARUS)")
        print(f"[skip] iverilog not found; {name} unchecked in Icarus")
        return
    subprocess.run([iv, "-o", str(OUT / f"{name}.vvp"),
                    str(OUT / f"{name}.v"), str(OUT / f"{name}_tb.v")],
                   check=True)
    r = subprocess.run(["vvp", str(OUT / f"{name}.vvp")],
                       capture_output=True, text=True, check=True)
    assert "RTL OK" in r.stdout, r.stdout
    print(f"[icarus] {[ln for ln in r.stdout.splitlines() if 'RTL' in ln][0]}")


def run(case_name: str) -> None:
    case = CASES[case_name]
    cfg = CFG[case_name]
    fname, n_steps = gen_dual.LMP_SPECS[case_name]
    name = fname.rsplit(".", 1)[0]
    src = gen_dual.render_lmp(case_name, n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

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

    step_at = cfg["step_at"] if cfg["step_at"] is not None else n_steps
    dload = ([0.0] * step_at
             + [cfg["step_mw"] / base] * (n_steps - 1 - step_at)
             + [0.0])

    consts = {
        "alpha": cfg["alpha"], "beta": cfg["beta"], "D0": D, "Dinv": 1.0 / D,
        "pmax": [float(v) for v in case.gen_pmax],
        "c1": [float(v) for v in case.gen_c1 / base],
        "c2inv": [float(v) for v in base / (2.0 * case.gen_c2)],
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
    print(f"{name}: {rep['steps']} steps, "
          f"{rep['multipliers_or_tables']} multiplier sites, max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} (bound 0.05)")
    icarus(name)

    d = sl.read_function(src, "lmp5", sidecar["streams"], consts,
                         WIDTH, FRAC, name)
    tr = sl.reference_run(d, {"dload": dload})
    S = float(1 << FRAC)

    def market(t):
        lam = tr["lam"][t] / S
        mup = np.array([tr[f"mup__{k}"][t] for k in range(len(rows))]) / S
        mum = np.array([tr[f"mum__{k}"][t] for k in range(len(rows))]) / S
        g = np.array([tr[f"g__{i}"][t] for i in range(case.n_gen)]) / S
        lmp = lam - ptdf[rows].T @ (mup - mum)
        return lam, mup, mum, g, lmp

    # at rest: prices, located congestion, flows on their limits
    lam, mup, mum, g, lmp = market(step_at - 1)
    err_rest = float(np.max(np.abs(lmp - lmp_ref)))
    assert err_rest < 0.02, (lmp, lmp_ref)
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

    if cfg["step_at"] is None:
        return
    stepped = dataclasses.replace(
        case, name=f"{case_name}_step",
        load=case.load * (1.0 + (cfg["step_mw"] / base) / D))
    _, _, lmp2, _, _ = reference.solve(stepped)
    lam, mup, mum, g, lmp = market(len(tr["lam"]) - 2)
    err_step = float(np.max(np.abs(lmp - lmp2 / base)))
    assert err_step < 0.02, (lmp, lmp2 / base)
    print(f"  +{cfg['step_mw']:g} MW at step {step_at}, no reset: all "
          f"{case.n_bus} prices walk to the fresh certified reference "
          f"within {err_step:.1e} $/MWh")


if __name__ == "__main__":
    for nm in sys.argv[1:] or list(gen_dual.LMP_SPECS):
        run(nm)
