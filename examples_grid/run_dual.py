"""Milestone 1: the dual-ascent SEL program lands the reference prices.

Renders the .sel from the case data (and fails if the committed copy
drifted), evaluates it with sel itself -- no numpy mirror of the
iteration, the program under test is the program that runs -- and holds
the final prices to the milestone-0 reference:

- every bus LMP within 1e-5 $/MWh of <case>_reference.json
  (the reference JSON itself is rounded at 1e-6);
- the convergence SPEED is measured and pinned: the iteration must be
  inside 1e-3 $/MWh by the stated step, and must NOT be there at a
  quarter of it (so the pin would catch a silently easier problem);
- the binding line's multiplier is live: the congestion spread
  lmp_max - lmp_min of the final prices matches the reference spread.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_dev_sel = HERE.parent.parent / "sel" / "src"
if _dev_sel.is_dir():
    sys.path.insert(0, str(_dev_sel))

import sel  # noqa: E402

import gen_dual  # noqa: E402

CONV_AT = {"pjm5q": 400}        # measured: first <1e-3 $/MWh at t=173


def run(case_name: str) -> None:
    fname, alpha, beta, n = gen_dual.SPECS[case_name]
    src = gen_dual.render(case_name, alpha, beta, n)
    committed = (HERE / fname).read_text()
    assert src == committed, (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

    ref = json.loads((HERE / f"{case_name}_reference.json").read_text())
    base = ref["base_mva"]
    lmp_ref = np.array(ref["lmp_usd_per_mwh"])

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

    print(f"{case_name}: SEL dual ascent, {n} iterations -- final LMP "
          f"error {final:.1e} $/MWh vs reference; inside 1e-3 $/MWh from "
          f"t={t_conv} (pin {pin}); congestion spread {spread:.4f} $/MWh "
          f"matches")


if __name__ == "__main__":
    for name in sys.argv[1:] or list(gen_dual.SPECS):
        run(name)
