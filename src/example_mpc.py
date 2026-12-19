"""Constrained real-time control core: box-QP / MPC derived, compiled,
certified by KKT, and proved overflow-free by z3 (THESIS.md T2 + T4).

    python3 sel2rtl/src/example_mpc.py

Input: a declarative 4-actuator box-constrained quadratic selection:

    ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) st u >= -0.75, u <= 0.75
    ctrl via pgd(0.1875)

where P is a coupled symmetric positive-definite Hessian (eigenvalues in
[1.24, 2.81], so step 0.1875 < 2 / lambda_max(P) is a global contraction)
and q[t] is the live linear cost stream (e.g. -B^T K x[t] from plant
sensors), stepping through an interior regime and two disturbance jumps
that pin different actuators against both the -0.75 and +0.75 rails
without resetting the chip.

Every referee in sel2rtl holds this build simultaneously:
  1. Derived, not written (T2): `sel2rtl.derive` generates `out/boxqp4.sel`
     (and `examples/slice/boxqp.sel` for formal/equiv drivers).
  2. Certified against SEL's own constrained QP solver (`Program.run`) and
     exact KKT complementary slackness on every regime.
  3. Integer reference == Icarus Verilog == owaveform across 401 clocks
     in 18-bit Q4.14 (1 single MULT18X18D DSP slice per multiply on ECP5).
  4. yosys + z3 unbounded next-state emitter equivalence: PROVED.
  5. z3 inductive universal no-overflow proof: PROVED across infinite-length
     adversarial streams q[t] in [-2.0, 2.0]^4 (unlike unconstrained SGD,
     the box projection bounds the state invariant in 2 steps).
  6. A planted one-LSB bug in the emitted Verilog is caught by Icarus.
"""
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
EX = ROOT / "examples" / "slice"
OUT = ROOT / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import derive, equiv, formal, tools  # noqa: E402
from sel2rtl import slice as sl                   # noqa: E402

SELECTION = (
    "ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) "
    "st u >= -0.75, u <= 0.75\n"
    "ctrl via pgd(0.1875)"
)


def qp_stream():
    """401 clocks across three control regimes with no reset:
      t = 0..130:   interior optimum (no rail binding)
      t = 131..265: actuators 0 & 2 saturate on +0.75 / -0.75 rails
      t = 266..400: disturbance reversal flipping active actuator set
    """
    q0 = [-0.6, 0.5, -0.4, 0.3]
    q1 = [-1.95, -0.35, 1.85, -0.8]
    q2 = [1.75, -1.9, -0.45, 1.65]
    qs = [q0] * 131 + [q1] * 135 + [q2] * 135
    assert len(qs) == 401
    return {"q": qs}, [(130, q0), (265, q1), (400, q2)]


def check_kkt_and_sel_qp(P_mat, q_vec, u_hw, lo=-0.75, hi=0.75, tol=1.5e-3):
    P = np.asarray(P_mat, dtype=float)
    q = np.asarray(q_vec, dtype=float)
    u = np.asarray(u_hw, dtype=float)

    # 1. Primal box feasibility
    assert np.all(u >= lo - 1e-12) and np.all(u <= hi + 1e-12), u

    # 2. KKT stationarity + complementary slackness:
    #    grad_i = (P u + q)_i:
    #      at lower rail u_i ~ lo -> grad_i >= -tol
    #      at upper rail u_i ~ hi -> grad_i <= +tol
    #      strictly interior      -> |grad_i| <= tol
    grad = P @ u + q
    for i in range(len(u)):
        if abs(u[i] - lo) <= tol:
            assert grad[i] >= -tol, (i, u[i], grad[i])
        elif abs(u[i] - hi) <= tol:
            assert grad[i] <= tol, (i, u[i], grad[i])
        else:
            assert abs(grad[i]) <= tol, (i, u[i], grad[i])

    # 3. Direct agreement with SEL's own constrained QP solver
    qp_sel = (
        "opt = @[u: [4]] 0.5 * (u . (P u)) + q . u "
        f"st u >= {lo}, u <= {hi}\n"
        "opt via lbfgs"
    )
    w = sl.sel.Program(qp_sel, data={"P": P, "q": q}).run("opt")
    u_star = np.asarray(w["u"], dtype=float)
    err = float(np.max(np.abs(u - u_star)))
    assert err <= tol, f"hardware QP {u} missed SEL optimum {u_star} by {err}"
    return err, u_star


def main():
    OUT.mkdir(exist_ok=True)
    sc = json.loads((EX / "boxqp.json").read_text())
    P = sc["constants"]["P"]
    data, regimes = qp_stream()

    # 1. Derive the projected-gradient recurrence from the constrained selection
    derived_src = derive.derive_sgd(
        SELECTION, ["q"], 401, sc["function"], constants={"P": P}
    )
    assert "clip(" in derived_src and "nobody wrote" in derived_src
    (EX / "boxqp.sel").write_text(derived_src)
    (OUT / "boxqp4.sel").write_text(derived_src)

    # 2. Compile through slice & check every register against SEL's float answer
    rep = sl.build(EX / "boxqp.sel", sc, OUT, data)
    print(
        f"boxqp4: derived from `{SELECTION.splitlines()[0]}` -> "
        f"Q4.14 (18-bit, 1 DSP/mul), max error vs SEL "
        f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})"
    )

    # 3. Icarus bit-exact simulation over all 401 steps
    tools.icarus("boxqp4", OUT, "RTL OK: 401 steps bit-exact")

    # 4. Verify hardware fixed-point outputs hit KKT optimum on all 3 regimes
    d = sl.read_function(derived_src, sc["function"], sc["streams"],
                         sc["constants"], 18, 14, "boxqp4")
    tr = sl.reference_run(d, sl._flatten_streams(sc["streams"], data))
    for idx_r, (step_t, q_vec) in enumerate(regimes, 1):
        u_hw = [tr[f"u__{i}"][step_t] / float(1 << 14) for i in range(4)]
        err, u_star = check_kkt_and_sel_qp(P, q_vec, u_hw)
        active = sum(abs(abs(x) - 0.75) < 1e-3 for x in u_hw)
        print(f"  regime {idx_r} (t={step_t}, {active} rail(s) active): "
              f"KKT + SEL QP match within {err:.2e} (u={np.round(u_hw, 4).tolist()})")

    # 5. Planted one-LSB bug caught by Icarus
    tools.planted("boxqp4", OUT, "= 18'sd12288 -", "= 18'sd12289 -")

    # 6. yosys + z3 unbounded next-state emitter equivalence
    eq = equiv.prove_emitter("boxqp4", (OUT / "boxqp4.v").read_text(), d)
    if tools.proof(eq, "proved"):
        print(f"boxqp4: emitter PROVED equivalent ({eq['registers']} registers)")

    # 7. z3 universal inductive no-overflow proof (when z3 is installed)
    try:
        import z3 as _z3  # noqa: F401
        has_z3 = True
    except ImportError:
        has_z3 = False
    if has_z3:
        rf = formal.prove(EX / "boxqp.sel", sc, dict(sc["constants"]))
        assert rf["status"] == "proved", rf
        print(f"boxqp4: z3 no-overflow PROVED ({rf['headroom_bits']} bits headroom "
              "over infinite-length streams q in [-2, 2]^4)")

    # 8. Constrained deriver refusals by name
    bad_cases = [
        ("ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) st u >= 1.0, u <= -1.0\n"
         "ctrl via pgd(0.1)", {"P": P}, "empty"),
        ("ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u) st u = 0\n"
         "ctrl via pgd(0.1)", {"P": P}, "closed box"),
        ("ctrl = @[u: [4]] E (0.5 * (u . (P u)) + q . u)\n"
         "ctrl via pgd(0.1)", {"P": P}, "without `st`"),
        ("ctrl = @[u: [2]] E (0.5 * (u . (A u)) + q . u) st u >= -1, u <= 1\n"
         "ctrl via pgd(0.1)", {"A": [[2.0, 1.0], [0.0, 2.0]]}, "not symmetric"),
    ]
    for sel_bad, c_bad, needle in bad_cases:
        try:
            derive.derive_sgd(sel_bad, ["q"], 10, "solve_qp", constants=c_bad)
            raise SystemExit(f"not refused: {sel_bad!r}")
        except sl.Refuse as e:
            assert needle in str(e), (needle, str(e))
    print("boxqp4: empty boxes, equality constraints, unconstrained pgd, and "
          "asymmetric Hessians refused by name")

    tools.closing("constrained box-QP control step derived from @[u] ... st ..., "
                  "certified against KKT, bit-exact in RTL, and proved overflow-free")


if __name__ == "__main__":
    main()
