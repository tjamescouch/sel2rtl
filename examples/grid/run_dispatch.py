"""Milestone 3: uncongested dispatch in RTL -- the price is a register.

dispatch14.sel compiles the dual-ascent dispatch for the IEEE 14-bus
case: one Q8.16 price register in $/MWh, five generators bidding their
marginal curves against it, the balance residual driving the update.
slice's referees hold as always (integer reference, Icarus bit-exact,
SEL float). This runner then reads the market off the trace:

- held at the base load, the price register settles on the milestone-0
  answer, 39.0162 $/MWh -- and because the case is uncongested, that
  one register IS the price at all 14 buses (the reference JSON's LMP
  vector is uniform; asserted, not assumed);
- dispatch at rest matches the reference generator-by-generator;
- at step 128 the load steps up 30 MW with NO reset: the price walks to
  the new clearing level, checked against a fresh certified reference
  solve of the stepped case.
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
ALPHA = 0.5  # the Jacobi delay makes the loop second order: need sqrt(alpha * steepest dual slope) < 1, slope 1.64 above the 40 $/MWh kink
STEP_AT = 128
STEP_MW = 30.0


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


def main():
    case = CASES["ieee14"]
    fname, n_steps = gen_dual.DISPATCH_SPECS["ieee14"]
    src = gen_dual.render_dispatch("ieee14", n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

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

    consts = {
        "alpha": ALPHA,
        "D0": float(np.sum(case.load)),
        "pmax": [float(v) for v in case.gen_pmax],
        "c1": [float(v) for v in case.gen_c1 / base],
        "c2inv": [float(v) for v in base / (2.0 * case.gen_c2)],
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
    print(f"dispatch14: {rep['steps']} steps, "
          f"{rep['multipliers_or_tables']} multiplier sites, max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} (bound 0.02)")
    icarus("dispatch14")

    d = sl.read_function(src, "price", sidecar["streams"], consts,
                         WIDTH, FRAC, "dispatch14")
    tr = sl.reference_run(d, {"dload": dload})
    S = float(1 << FRAC)
    lam = np.array(tr["lam"], dtype=float) / S
    g = np.array([[tr[f"g__{i}"][t] for i in range(case.n_gen)]
                  for t in range(len(lam))]) / S

    # at rest: the register sits on the milestone-0 price, the dispatch
    # on the milestone-0 dispatch
    err_rest = abs(float(lam[STEP_AT - 1]) - lam_ref)
    assert err_rest < 0.01, (lam[STEP_AT - 1], lam_ref)
    g_ref = np.array(ref["dispatch_mw"]) / base
    err_g = float(np.max(np.abs(g[STEP_AT - 1] - g_ref))) * base
    assert err_g < 1.0, (g[STEP_AT - 1] * base, ref["dispatch_mw"])

    # after the step: a fresh certified reference of the stepped case
    stepped = dataclasses.replace(
        case, name="ieee14_step",
        load=case.load * (1.0 + (STEP_MW / base) / float(np.sum(case.load))))
    g2, _, lmp2, _, _ = reference.solve(stepped)
    lam2 = float(lmp2[0]) / base
    err_step = abs(float(lam[-2]) - lam2)
    assert err_step < 0.01, (lam[-2], lam2)

    print(f"price register at rest: {lam[STEP_AT - 1]:.4f} $/MWh "
          f"(reference {lam_ref}, one price at all {case.n_bus} buses); "
          f"dispatch within {err_g:.2f} MW of the reference")
    print(f"+{STEP_MW:g} MW at step {STEP_AT}, no reset: price walks to "
          f"{lam[-2]:.4f} $/MWh (fresh certified reference {lam2:.4f}, "
          f"err {err_step:.1e})")


if __name__ == "__main__":
    main()
