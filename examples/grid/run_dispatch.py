"""Milestone 3: uncongested dispatch in RTL -- the price is a register.

dispatch14.sel compiles the no-delay dual-ascent dispatch for the IEEE
14-bus case: one Q8.16 price register in $/MWh, five generators bidding
their marginal curves against it in the same tick, the balance residual
driving the update. slice's referees hold (integer reference, Icarus
bit-exact, SEL float). This runner then verifies:

- L = lambda_max(A^{1/2} M Q^{-1} M^T A^{1/2}) < 2 (global settling);
- held at base load, the price register settles on 39.0162 $/MWh and
  recovered dispatch matches generator-by-generator;
- +30 MW at step 128 with NO reset walks the price to a fresh certified
  reference solve of the stepped case;
- 40 random starting prices in [0, 100] $/MWh all settle on the compiled
  fixed-point circuit to within 0.01 $/MWh of the reference.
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
ALPHA = 1.125    # exact 9/8: no-delay L = 1.841 < 2 (global contraction)
STEP_AT = 128
STEP_MW = 30.0
N_STARTS = 40


def icarus(name: str) -> None:
    tools.icarus(name, OUT)


def main():
    case = CASES["ieee14"]
    fname, n_steps = gen_dual.DISPATCH_SPECS["ieee14"]
    src = gen_dual.render_dispatch("ieee14", n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

    L = gen_dual.dual_lipschitz("ieee14", ALPHA)
    assert L < 2.0, f"ieee14: L = {L:.4f} >= 2.0"

    ref = json.loads((HERE / "ieee14_reference.json").read_text())
    base = ref["base_mva"]
    lmp_ref = np.array(ref["lmp_usd_per_mwh"])
    assert float(np.ptp(lmp_ref)) == 0.0, (
        "milestone 3 is the uncongested case: the reference LMP vector "
        "must be uniform")
    lam_ref = float(lmp_ref[0])

    # load deviation stream: at rest, then a +30 MW step, then the one
    # zero sample slice's cyclic-index rule needs
    dload = [0.0] * STEP_AT + [STEP_MW / base] * (n_steps - 1 - STEP_AT)
    dload += [0.0]

    pmax_arr = case.gen_pmax
    c1_arr = case.gen_c1 / base
    c2inv_arr = base / (2.0 * case.gen_c2)
    consts = {
        "alpha": ALPHA,
        "D0": float(np.sum(case.load)),
        "pmax": [float(v) for v in pmax_arr],
        "c1": [float(v) for v in c1_arr],
        "c2inv": [float(v) for v in c2inv_arr],
        "onesg": [1.0] * case.n_gen,
    }
    sidecar = {
        "name": "dispatch14",
        "function": "price",
        "streams": ["dload"],
        "constants": consts,
        "format": {"width": WIDTH, "fraction": FRAC},
        "float_check": {
            "call": "price(dload, {alpha}, {D0}, {pmax}, {c1}, {c2inv}, "
                    "{onesg})",
            "register": "lam", "max_error": 0.02},
        "formal": {"bounds": {"dload": [-1.0, 1.0]}},
    }
    rep = sl.build(HERE / fname, sidecar, OUT, {"dload": dload})
    print(f"dispatch14 (L={L:.3f} < 2): {rep['steps']} steps, "
          f"{rep['multipliers_or_tables']} multiplier sites, max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} (bound 0.02)")
    icarus("dispatch14")

    d = sl.read_function(src, "price", sidecar["streams"], consts,
                         WIDTH, FRAC, "dispatch14")
    tr = sl.reference_run(d, {"dload": dload})
    S = float(1 << FRAC)
    lam = np.array(tr["lam"], dtype=float) / S

    # at rest: the register sits on the milestone-0 price, and the
    # same-tick dispatch matches the milestone-0 dispatch
    lam_rest = float(lam[STEP_AT - 1])
    err_rest = abs(lam_rest - lam_ref)
    assert err_rest < 0.01, (lam_rest, lam_ref)
    g_rest = np.clip(c2inv_arr * (lam_rest - c1_arr), 0.0, pmax_arr)
    g_ref = np.array(ref["dispatch_mw"]) / base
    err_g = float(np.max(np.abs(g_rest - g_ref))) * base
    assert err_g < 1.0, (g_rest * base, ref["dispatch_mw"])

    # after the step: a fresh certified reference of the stepped case
    stepped = dataclasses.replace(
        case, name="ieee14_step",
        load=case.load * (1.0 + (STEP_MW / base) / float(np.sum(case.load))))
    _, _, lmp2, _, _ = reference.solve(stepped)
    lam2 = float(lmp2[0]) / base
    err_step = abs(float(lam[-2]) - lam2)
    assert err_step < 0.01, (lam[-2], lam2)

    # 40 random starts on the compiled fixed-point graph
    rng = np.random.default_rng(14)
    zeros = {"dload": [0.0] * STEP_AT}
    worst_start = 0.0
    for _ in range(N_STARTS):
        lam0 = float(rng.uniform(0.0, 100.0))
        d_start = dataclasses.replace(
            d, regs=[(n, op, lam0 if n == "lam" else b0)
                     for n, op, b0 in d.regs])
        tr_s = sl.reference_run(d_start, zeros)
        err_s = abs(tr_s["lam"][-1] / S - lam_ref)
        assert err_s < 0.01, (lam0, tr_s["lam"][-1] / S, lam_ref)
        worst_start = max(worst_start, err_s)

    print(f"price register at rest: {lam_rest:.4f} $/MWh "
          f"(reference {lam_ref}, one price at all {case.n_bus} buses); "
          f"dispatch within {err_g:.2f} MW of the reference")
    print(f"+{STEP_MW:g} MW at step {STEP_AT}, no reset: price walks to "
          f"{lam[-2]:.4f} $/MWh (fresh certified reference {lam2:.4f}, "
          f"err {err_step:.1e}); {N_STARTS} random starts settle within "
          f"{worst_start:.1e} $/MWh")


if __name__ == "__main__":
    main()
