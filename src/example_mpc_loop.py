"""Closed-loop linear plant + constrained box-QP MPC harness (THESIS.md T2 + T4).

    python3 sel2rtl/src/example_mpc_loop.py

Couples a 4-state discrete-time linear plant with the box-constrained
projected-gradient controller (`boxqp4`) inside one `slice`-compiled
18-bit Q4.14 (1 MULT18X18D DSP/mul on ECP5) RTL module:

    x[t] = A x[t-1] + B u[t-1] + d[t-1]
    u[t] = clip(u[t-1] - 0.1875 * (P u[t-1] + F x[t-1]), -0.75, 0.75)

Verification battery:
  1. `slice.build` vs SEL float simulation of the exact same `.sel` program.
  2. Icarus Verilog bit-exact across 401 clocks (two opposite disturbance
     impulses that saturate actuators against both -0.75 and +0.75 rails,
     then settle back to the origin with no reset).
  3. Actuator box feasibility on every clock and rail-saturation count.
  4. Planted one-LSB bug in the upper saturation rail caught by Icarus.
  5. yosys + z3 unbounded next-state emitter equivalence: PROVED (8 regs).
  6. z3 inductive no-overflow contract: honest named refusal on the coupled
     plant state (interval arithmetic cannot carry the Lyapunov correlation).
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import equiv, formal, tools  # noqa: E402
from sel2rtl import slice as sl           # noqa: E402


def disturbance_stream():
    d = [[0.0, 0.0, 0.0, 0.0] for _ in range(401)]
    for t in range(0, 10):
        d[t] = [0.16, -0.18, 0.15, -0.14]
    for t in range(200, 210):
        d[t] = [-0.19, 0.17, -0.16, 0.18]
    return {"d": d}


def main():
    OUT.mkdir(exist_ok=True)
    sc = json.loads((EX / "mpc_loop.json").read_text())
    sel_path = EX / "mpc_loop.sel"
    data = disturbance_stream()

    # 1. Compile through slice & check against SEL float simulation
    rep = sl.build(sel_path, sc, OUT, data)
    print(
        f"mpc_loop4: Q4.14 (18-bit, 1 DSP/mul), max error vs SEL "
        f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})"
    )

    # 2. Icarus bit-exact simulation over all 401 steps
    tools.icarus("mpc_loop4", OUT, "RTL OK: 401 steps bit-exact")

    # 3. Verify actuator box feasibility, rail saturation, and recovery
    d = sl.read_function(sel_path.read_text(), sc["function"], sc["streams"],
                         sc["constants"], 18, 14, "mpc_loop4")
    tr = sl.reference_run(d, sl._flatten_streams(sc["streams"], data))
    sc_val = float(1 << 14)
    xs = np.array([[tr[f"x__{i}"][t] / sc_val for i in range(4)] for t in range(401)])
    us = np.array([[tr[f"u__{i}"][t] / sc_val for i in range(4)] for t in range(401)])
    assert np.all(us >= -0.75 - 1e-12) and np.all(us <= 0.75 + 1e-12)
    hi_hits = int((us >= 0.75 - 1e-4).sum())
    lo_hits = int((us <= -0.75 + 1e-4).sum())
    assert hi_hits > 0 and lo_hits > 0, (hi_hits, lo_hits)
    peak1 = float(np.max(np.abs(xs[10])))
    mid = float(np.max(np.abs(xs[199])))
    peak2 = float(np.max(np.abs(xs[210])))
    end = float(np.max(np.abs(xs[400])))
    assert mid < 0.02 and end < 0.02, (peak1, mid, peak2, end)
    print(
        f"  closed-loop response: kick1 peak {peak1:.3f} -> {mid:.4f} (t=199), "
        f"kick2 peak {peak2:.3f} -> {end:.4f} (t=400); "
        f"rail hits (+0.75: {hi_hits}, -0.75: {lo_hits})"
    )

    # 4. Planted one-LSB bug in upper saturation rail caught by Icarus
    tools.planted("mpc_loop4", OUT, "= 18'sd12288 -", "= 18'sd12289 -")

    # 5. yosys + z3 unbounded next-state emitter equivalence
    eq = equiv.prove_emitter("mpc_loop4", (OUT / "mpc_loop4.v").read_text(), d)
    if tools.proof(eq, "proved"):
        print(f"mpc_loop4: emitter PROVED equivalent ({eq['registers']} registers)")

    # 6. z3 formal no-overflow contract (honest refusal on coupled plant)
    try:
        import z3 as _z3  # noqa: F401
        has_z3 = True
    except ImportError:
        has_z3 = False
    if has_z3:
        rf = formal.prove(sel_path, sc, dict(sc["constants"]))
        # not proved, and not refuted either: whether z3 decides the
        # candidate boxes in time varies, that the intervals never close
        # does not
        assert rf["status"] in ("unprovable", "unknown"), rf
        assert "never closes" in rf["why"], rf
        print("mpc_loop4: no-overflow is not proved: the coupled plant's "
              f"intervals never close ({rf['status']})")

    tools.closing("closed-loop plant + constrained box-QP controller verified "
                  "bit-exact in Q4.14 RTL and proved equivalent")


if __name__ == "__main__":
    main()
