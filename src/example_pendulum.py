"""An inverted pendulum, balanced by a gain SEL solves: pend.sel compiled.

    python3 sel2rtl/src/example_pendulum.py

The Riccati equation is a selection, and the gain it yields is folded into
a closed loop whose controller AND nonlinear plant are both registers on
the chip. This replaces a hand-written emitter (THESIS.md T3); every check
that one carried is here:

  - SEL's P is scipy's stabilizing Riccati root, and the closed loop is
    stable;
  - under |theta| <= 4, |omega| <= 8 no word of the Q11.13 step overflows;
  - released at 0.6 rad, the fixed-point loop tracks a Radau solution of
    the unquantized ODE and settles upright;
  - every step of (theta, omega, u) is bit-exact in Icarus and, for the
    16-bit build, in owaveform (verify_pendulum.mjs).

New with slice: SEL's own float run referees the loop, and the loop is
shoved hard enough to pin the actuator at its limit, which the old run
never reached. The 16-bit word cannot hold that shove, and is refused.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import equiv, formal        # noqa: E402
from sel2rtl import slice as sl          # noqa: E402

G_L, B_DAMP, R_COST, U_MAX = 9.81, 0.2, 0.5, 16.0     # as in pend.sel
A = np.array([[0.0, 1.0], [G_L, -B_DAMP]])
B = np.array([[0.0], [1.0]])
Q = np.diag([10.0, 1.0])
FREE, STEPS = 256, 385                   # released, then shoved at FREE


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def shove(torque, ticks=8):
    d = np.zeros(STEPS)
    d[FREE:FREE + ticks] = torque
    return {"d": d.tolist()}


def trace(sc, rep, data):
    w, f = sc["format"]["width"], sc["format"]["fraction"]
    d = sl.read_function((EX / "pend.sel").read_text(), "pend", ["d"],
                         rep["solved_constants"], w, f, sc["name"])
    tr = {k: np.array(v) / (1 << f)
          for k, v in sl.reference_run(d, data).items()}
    # entry t is the register AFTER step t; the state that step t starts
    # from is one earlier, with the base case in front. u[t] is computed
    # from that state, so the rows line up as (theta, omega, u).
    for k, base in (("th", 0.6), ("om", 0.0)):
        tr[k] = np.concatenate([[round(base * (1 << f)) / (1 << f)],
                                tr[k][:-1]])
    return d, tr


def main():
    fin, softmax = _load("example_finance"), _load("example_softmax")
    OUT.mkdir(exist_ok=True)
    sc = json.loads((EX / "pend.json").read_text())
    hard = shove(20.0)
    rep = sl.build(EX / "pend.sel", sc, OUT, hard)

    # ------------------------------------------ the gain, against scipy
    l1, l2, l3 = (rep["solved_constants"][k] for k in ("l1", "l2", "l3"))
    P = np.array([[l1 * l1, l1 * l2], [l1 * l2, l2 * l2 + l3 * l3]])
    assert np.max(np.abs(P - solve_continuous_are(
        A, B, Q, np.array([[R_COST]])))) < 1e-9
    K = (B.T @ P / R_COST).ravel()
    eigs = np.linalg.eigvals(A - B @ K.reshape(1, 2))
    assert np.all(eigs.real < 0)
    print(f"pend: Riccati root solved in SEL matches scipy to 1e-9: "
          f"K = {K.round(4)}, closed-loop eigs {eigs.round(3)}")

    # ------------------------------ headroom under the same state bounds
    top = 2.0 ** (sc["format"]["width"] - 1 - sc["format"]["fraction"])
    worst = max(U_MAX + K[0] * 4 + K[1] * 8,
                G_L + B_DAMP * 8 + 20.0 + U_MAX + K[0] * 4 + K[1] * 8)
    assert worst < top, "a word overflows under the state bounds"
    print(f"pend: headroom under |theta|<=4, |omega|<=8: {top / worst:.1f}x")

    # --------------------- fixed point against the ODE, then SEL's answer
    d, tr = trace(sc, rep, hard)

    def rhs(t, x):
        u = float(np.clip(-K @ x, -U_MAX, U_MAX))
        return [x[1], G_L * np.sin(x[0]) - B_DAMP * x[1] + u]
    ts = np.arange(FREE) / 32.0
    ode = solve_ivp(rhs, [0, ts[-1]], [0.6, 0.0], t_eval=ts, method="Radau",
                    rtol=1e-10, atol=1e-12).y[0]
    gap = float(np.max(np.abs(tr["th"][:FREE] - ode)))
    assert gap < 2e-2 and abs(tr["th"][FREE - 1]) < 1e-2, gap
    print(f"pend: within {gap:.2g} rad of the unquantized ODE; settles to "
          f"{abs(tr['th'][FREE - 1]):.2g} rad")
    err = rep["max_error_vs_float"]
    assert rep["max_error_vs_sel"] < 0.01 and err["om"] < 0.03, err
    pinned = int(np.sum(tr["u"] == -U_MAX))
    assert pinned >= 5 and np.abs(tr["u"]).max() == U_MAX
    assert abs(tr["th"][FREE:]).max() > 0.5 and abs(tr["th"][-1]) < 1e-2
    print(f"pend: shoved to {abs(tr['th'][FREE:]).max():.2f} rad, u pinned "
          f"at its limit for {pinned} steps, and it recovers; max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} rad")
    fin.icarus("pend", "RTL OK")
    old = "wire signed [23:0] n_th = "
    softmax._plant(OUT / "pend.v", old, old + "24'sd1 + ", fin, "pend")

    # the sine on every word a 16-bit build accepts: Icarus against the integer reference
    every = OUT / "every_sin.sel"
    every.write_text("sine(x) = y\n  where y[t: 0..65534] = 0.0 * y[t-1] + "
                     "sin(x[t-1])\n        y[0] = 0\n")
    words = np.arange(-(1 << 15) + 1, 1 << 15) / 1024
    srep = sl.build(every, {
        "name": "every_sin", "function": "sine", "streams": ["x"],
        "format": {"width": 16, "fraction": 10},
        "float_check": {"call": "sine(x)", "register": "y",
                        "max_error": 0.01}}, OUT, {"x": words.tolist()})
    assert srep["steps"] == (1 << 16) - 1
    fin.icarus("every_sin", "RTL OK: 65535 steps")
    print("sine: the 1024-entry table is the reference's on every Q6.10 word; "
          f"within {srep['max_error_vs_sel']:.2g} of sin")

    # the two proofs say by name why they do not apply here
    r = equiv.prove_emitter("pend", (OUT / "pend.v").read_text(), d)
    assert r["status"] == "gap" and "sin" in r["why"], r
    r = formal.prove(EX / "pend.sel", sc, rep["solved_constants"])
    assert r["status"] == "unprovable", r
    print("pend: named gaps: the sine table (equivalence), correlated state "
          "(no-overflow)")

    # ------------------------------------- 16 bits, for owaveform as well
    narrow = {**sc, "name": "pend16", "format": {"width": 16, "fraction": 10}}
    try:
        sl.build(EX / "pend.sel", narrow, OUT, hard)
        raise SystemExit("pend16: a shove that overflows Q6.10 was built")
    except sl.Refuse as e:
        assert "drifts" in str(e), str(e)
        print(f"pend16: the same shove is refused: {e}")
    soft = shove(12.0)
    rep16 = sl.build(EX / "pend.sel", narrow, OUT, soft)
    _, tr = trace(narrow, rep16, soft)
    gap16 = float(np.max(np.abs(tr["th"][:FREE] - ode)))
    assert gap16 < 2e-2 and abs(tr["th"][FREE - 1]) < 1e-2
    assert abs(tr["th"][-1]) < 1e-2
    assert rep16["max_error_vs_sel"] < 0.01, rep16
    assert np.abs(tr["u"]).max() < U_MAX        # render_pendulum.py says so
    print(f"pend16: one multiplier block per product, within {gap16:.2g} rad "
          f"of the ODE, max error vs SEL {rep16['max_error_vs_sel']:.2g} rad")
    fin.icarus("pend16", "RTL OK")

    (OUT / "pendulum_ref.json").write_text(json.dumps({
        "frac": 10, "steps": STEPS, "free": FREE, "K": K.tolist(),
        "th_float": ode.tolist(),
        "traj": [{"step": i, "th": th, "om": om, "u": u} for i, (th, om, u)
                 in enumerate(zip(*((tr[k] * 1024).astype(int).tolist()
                                    for k in ("th", "om", "u"))))]}))


if __name__ == "__main__":
    main()
