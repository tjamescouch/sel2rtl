"""Milestone 1: the no-delay dual-ascent SEL program lands reference prices.

Renders the .sel from the case data (and fails if the committed copy
drifted), asserts L < 2 for the retuned steps, evaluates it with sel
itself -- no numpy mirror of the iteration -- and holds the final prices
to the milestone-0 reference:

- L = lambda_max(A^{1/2} M Q^{-1} M^T A^{1/2}) < 2 asserted;
- every bus LMP within 1e-5 $/MWh of <case>_reference.json;
- convergence speed pinned both ways (inside 1e-3 $/MWh by t=160, and not
  yet there at t=40);
- the congestion spread matches the reference spread.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_dev_sel = HERE.parents[2] / "sel" / "src"
if _dev_sel.is_dir():
    sys.path.insert(0, str(_dev_sel))

import sel  # noqa: E402

import gen_dual  # noqa: E402

CONV_AT = {"pjm5q": 160}        # measured: first <1e-3 $/MWh at t=79


def run(case_name: str) -> None:
    fname, alpha, beta, n = gen_dual.SPECS[case_name]
    src = gen_dual.render(case_name, alpha, beta, n)
    committed = (HERE / fname).read_text()
    assert src == committed, (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

    ref = json.loads((HERE / f"{case_name}_reference.json").read_text())
    base = ref["base_mva"]
    lmp_ref = np.array(ref["lmp_usd_per_mwh"])

    L = gen_dual.dual_lipschitz(case_name, alpha / base, beta / base)
    assert L < 2.0, f"{case_name}: L = {L:.4f} >= 2.0"

    p = sel.Program(src)
    series = np.asarray(p.eval("prices"), dtype=float) / base  # $/MWh
    assert series.shape == (n + 1, len(lmp_ref)), series.shape

    err = np.max(np.abs(series - lmp_ref[None, :]), axis=1)
    final = float(err[-1])
    assert final < 1e-5, f"final LMP error {final:.2e} $/MWh"

    t_conv = int(np.argmax(err < 1e-3))
    pin = CONV_AT[case_name]
    assert err[pin] < 1e-3 and np.all(err[pin:] < 1e-3), (
        f"not converged by the pinned step {pin}: {err[pin]:.2e}")
    assert not np.all(err[pin // 4:] < 1e-3), (
        "converged a quarter of the way in -- the pin has gone slack, "
        "tighten it")

    spread = float(np.max(series[-1]) - np.min(series[-1]))
    spread_ref = float(np.max(lmp_ref) - np.min(lmp_ref))
    assert abs(spread - spread_ref) < 1e-5, (spread, spread_ref)

    print(f"{case_name}: SEL no-delay dual ascent (L={L:.3f} < 2), "
          f"{n} iterations -- final LMP error {final:.1e} $/MWh vs "
          f"reference; inside 1e-3 $/MWh from t={t_conv} (pin {pin}); "
          f"congestion spread {spread:.4f} $/MWh matches")


if __name__ == "__main__":
    for name in sys.argv[1:] or list(gen_dual.SPECS):
        run(name)
