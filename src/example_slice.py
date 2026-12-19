"""Both compilation modes of slice, end to end, with their referees.

    python3 sel2rtl/src/example_slice.py

post-training (pll.sel): SEL tunes the loop gains in software; slice
bakes the witness's values into the datapath as constants.
pre-training (learn.sel): the gradient-descent step is a recurrence in
the program, so the weights are registers and the chip keeps learning
-- when the target changes at step 300, the hardware re-learns it.

Checks, in the order that matters:
  1. the RTL against SEL's own float answer (catches lowering bugs the
     integer reference cannot, since both come from one lowering);
  2. the RTL against the integer reference, bit-exact in Icarus;
  3. the pre-training build re-learns a changed target on-chip;
  4. a planted fault in the RTL is caught at the first step;
  5. refusals: log, an indexed family and a lag of two are refused
     by name (exp and division by a signal compile -- THESIS.md T1,
     their battery lives in example_softmax.py).
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
EX = ROOT / "examples" / "slice"
OUT = ROOT / "out"

sys.path.insert(0, str(HERE))
from sel2rtl import slice as sl  # noqa: E402


def icarus(name: str, expect: str):
    iv = shutil.which("iverilog")
    if not iv:
        if __import__("os").environ.get("SEL2RTL_REQUIRE_ICARUS"):
            raise SystemExit("iverilog is required (SEL2RTL_REQUIRE_ICARUS)")
        print(f"[skip] iverilog not found; {name} unchecked in Icarus")
        return ""
    subprocess.run([iv, "-o", str(OUT / f"{name}.vvp"),
                    str(OUT / f"{name}.v"), str(OUT / f"{name}_tb.v")],
                   check=True)
    r = subprocess.run(["vvp", str(OUT / f"{name}.vvp")],
                       capture_output=True, text=True, check=True)
    line = [l for l in r.stdout.splitlines() if "RTL" in l or "MISMATCH" in l]
    print(f"[icarus] {line[0] if line else r.stdout.strip()[:80]}")
    assert expect in r.stdout, r.stdout
    return r.stdout


def pll_data():
    rng = np.random.default_rng(42)
    T = 401
    dth = 0.03 + 0.002 * rng.standard_normal(T)
    theta = np.cumsum(dth)
    y = theta + 0.05 * rng.standard_normal(T)
    return {"y": y.tolist(), "theta": theta.tolist()}


def fir_true_taps():
    # a smooth 8-tap lowpass, the "measured system" fit recovers
    return [0.08, 0.15, 0.22, 0.26, 0.22, 0.15, 0.08, 0.03]


def fir_data():
    rng = np.random.default_rng(3)
    T = 301
    h = np.array(fir_true_taps())
    x = rng.uniform(-1, 1, T)
    x[-8:] = 0.0                     # the silence the deep lags require
    target = np.zeros(T)
    for t in range(T):
        acc = 0.0
        for i in range(8):
            j = t - 1 - i
            acc += h[i] * (x[j] if j >= 0 else 0.0)
        target[t] = acc
    return {"x": x.tolist(), "target": target.tolist()}


def ss_true():
    return ([[0.9, 0.1], [-0.15, 0.85]], [[0.5], [0.25]])


def ss_data():
    rng = np.random.default_rng(5)
    T = 401
    A, B = (np.array(m) for m in ss_true())
    u = rng.uniform(-1, 1, (T, 1))
    xs = np.zeros((T, 2))
    for t in range(1, T):
        xs[t] = A @ xs[t - 1] + (B @ u[t - 1])
    return {"u": u.tolist(), "xs": xs.tolist()}


def lms_targets():
    return [0.6, -0.3, 0.2, -0.5], [-0.4, 0.7, -0.2, 0.3]


def lms_data():
    rng = np.random.default_rng(11)
    N = 601
    x = rng.uniform(-1, 1, (N, 4))
    wa, wb = (np.array(w) for w in lms_targets())
    w_true = np.where(np.arange(N)[:, None] < 300, wa, wb)
    yt = (w_true * x).sum(axis=1)
    return {"x": x.tolist(), "yt": yt.tolist()}


def learn_data():
    rng = np.random.default_rng(7)
    N = 601
    x0 = rng.uniform(-1, 1, N)
    x1 = rng.uniform(-1, 1, N)
    w_true = np.where(np.arange(N)[:, None] < 300,
                      np.array([0.7, -0.3]), np.array([-0.4, 0.9]))
    yt = w_true[:, 0] * x0 + w_true[:, 1] * x1
    return {"x0": x0.tolist(), "x1": x1.tolist(), "yt": yt.tolist()}


def main():
    # ---------------------------------------------- post-training: the PLL
    sidecar = json.loads((EX / "pll.json").read_text())
    rep = sl.build(EX / "pll.sel", sidecar, OUT, pll_data())
    print(f"post-training pll: gains {rep['solved_constants']}, "
          f"{rep['steps']} steps, max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound {rep['error_bound']}), "
          f"{rep['multipliers_or_tables']} multiplier/table sites")
    icarus("pll_loop", "RTL OK")

    # --------------------------------------------- pre-training: the learner
    sidecar = json.loads((EX / "learn.json").read_text())
    data = learn_data()
    rep = sl.build(EX / "learn.sel", sidecar, OUT, data)
    print(f"pre-training learner: {rep['steps']} steps, max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("gd_learner", "RTL OK")

    # the chip re-learns: the target flips at step 300, the registers follow
    d = sl.read_function((EX / "learn.sel").read_text(), "learn",
                         ["x0", "x1", "yt"], {"lr": 0.05}, 24, 16, "gd_learner")
    tr = sl.reference_run(d, {k: data[k] for k in ("x0", "x1", "yt")})
    S = 1 << 16
    w0_mid, w1_mid = tr["w0"][298] / S, tr["w1"][298] / S
    w0_end, w1_end = tr["w0"][-1] / S, tr["w1"][-1] / S
    assert abs(w0_mid - 0.7) < 0.05 and abs(w1_mid + 0.3) < 0.05, (w0_mid, w1_mid)
    assert abs(w0_end + 0.4) < 0.05 and abs(w1_end - 0.9) < 0.05, (w0_end, w1_end)
    print(f"on-chip re-learning: ({w0_mid:.3f}, {w1_mid:.3f}) at step 299 -> "
          f"({w0_end:.3f}, {w1_end:.3f}) at step 600 after the target flip")

    # ------------------------------------------------- planted fault: caught
    v = (OUT / "gd_learner.v").read_text()
    bad = re.sub(r">>> 16;", ">>> 15;", v, count=1)
    assert bad != v
    (OUT / "gd_learner.v").write_text(bad)
    out = icarus("gd_learner", "RTL FAIL")
    if out:
        step = re.search(r"at step (\d+)", out)
        print(f"planted fault (wrong shift): caught at step {step.group(1)}")
    (OUT / "gd_learner.v").write_text(v)          # restore the good build

    # a 16-bit build of the same learner: 16x16 products fit owaveform's
    # 32-bit evaluator, so the three-way check (reference, Icarus,
    # owaveform) runs on this one -- verify_slice.mjs picks it up
    sidecar16 = json.loads((EX / "learn.json").read_text())
    sidecar16["name"] = "gd_learner16"
    sidecar16["format"] = {"width": 16, "fraction": 10}
    sidecar16["float_check"]["max_error"] = 0.05
    rep = sl.build(EX / "learn.sel", sidecar16, OUT, data)
    print(f"16-bit learner (for owaveform): max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("gd_learner16", "RTL OK")

    # ------------------------- post-training with a VECTOR witness: FIR
    sidecar = json.loads((EX / "fir.json").read_text())
    data = fir_data()
    rep = sl.build(EX / "fir.sel", sidecar, OUT, data)
    taps = rep["solved_constants"]["h"]
    true = fir_true_taps()
    worst_tap = max(abs(a - b) for a, b in zip(taps, true))
    assert worst_tap < 1e-3, worst_tap
    print(f"post-training fir8: 8 solved taps match the generating filter "
          f"to {worst_tap:.2g}; max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("fir8", "RTL OK")

    # a deep-lag build whose stream does not end in silence is refused:
    # SEL indexes cyclically, the hardware's pre-history is zeros
    loud = dict(data)
    loud["x"] = list(data["x"])
    loud["x"][-1] = 0.5
    try:
        sl.build(EX / "fir.sel", sidecar, OUT, loud)
        raise AssertionError("a loud-tailed stream was not refused")
    except sl.Refuse as e:
        assert "cyclically" in str(e), str(e)
        print(f"refused loud tail: {str(e)[:84]}")

    # --------------------- pre-training with VECTOR state: the LMS learner
    sidecar = json.loads((EX / "learnvec.json").read_text())
    data = lms_data()
    rep = sl.build(EX / "learnvec.sel", sidecar, OUT, data)
    print(f"pre-training lms4: {rep['steps']} steps, 4 weight registers, "
          f"max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound {rep['error_bound']})")
    icarus("lms4", "RTL OK")

    # the chip re-learns with vector state: target flips at step 300
    d = sl.read_function((EX / "learnvec.sel").read_text(), "learn",
                         sidecar["streams"], {"lr": 0.05}, 24, 16, "lms4")
    tr = sl.reference_run(d, sl._flatten_streams(sidecar["streams"], data))
    S = 1 << 16
    w_true_a, w_true_b = lms_targets()
    mid = [tr[f"w__{i}"][298] / S for i in range(4)]
    end = [tr[f"w__{i}"][-1] / S for i in range(4)]
    assert all(abs(m - w) < 0.05 for m, w in zip(mid, w_true_a)), mid
    assert all(abs(e - w) < 0.05 for e, w in zip(end, w_true_b)), end
    print(f"on-chip re-learning, 4 registers: {[round(m, 2) for m in mid]} "
          f"at step 299 -> {[round(e, 2) for e in end]} after the flip")

    # a 16-bit build of the vector learner: 16x16 products fit
    # owaveform's 32-bit evaluator, so the three-way check (reference,
    # Icarus, owaveform) runs on this one too -- verify_slice.mjs
    sidecar16 = json.loads((EX / "learnvec.json").read_text())
    sidecar16["name"] = "lms416"
    sidecar16["format"] = {"width": 16, "fraction": 10}
    sidecar16["float_check"]["max_error"] = 0.05
    rep = sl.build(EX / "learnvec.sel", sidecar16, OUT, data)
    print(f"16-bit lms4 (for owaveform): max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("lms416", "RTL OK")

    # ------------- post-training with MATRIX witnesses: the plant model
    sidecar = json.loads((EX / "ss.json").read_text())
    data = ss_data()
    rep = sl.build(EX / "ss.sel", sidecar, OUT, data)
    A_hat = np.array(rep["solved_constants"]["Am"])
    A_true = np.array(ss_true()[0])
    worst_A = float(np.max(np.abs(A_hat - A_true)))
    assert worst_A < 1e-4, worst_A
    print(f"post-training ss2: identified A matches the plant to "
          f"{worst_A:.2g}; max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound {rep['error_bound']})")
    icarus("ss2", "RTL OK")

    # ---------------------------------------------------- refusals, by name
    # exp and division by a signal COMPILE now (THESIS.md T1, see
    # example_softmax.py); log and division by a vector still refuse
    refusals = [
        ("log", "f(y) = a\n  where a[t: 0..9] = log(a[t-1]) + y[t-1]\n        a[0] = 1",
         "the call to 'log'"),
        ("unfoldable lag", "f(y) = a\n  where a[t: 0..9] = a[t-h] + y[t-1]\n        a[0] = 0",
         "cannot compile the lag"),
        ("an indexed family",
         "f(y) = a\n  where a[i: 0..2, t: 0..9] = a[i, t-1] + y[t-1]\n        a[i, 0] = 0",
         "carry the vector whole"),
        ("same-step helper",
         "f(y) = a\n  where e[t: 0..9] = y[t-1] + 1\n        a[t: 0..9] = a[t-1] + e[t]\n        a[0] = 0",
         "has no base case"),
    ]
    for label, src, want in refusals:
        try:
            sl.read_function(src, "f", ["y"], {}, 24, 16, "x")
            raise AssertionError(f"{label} was not refused")
        except sl.Refuse as e:
            assert want in str(e), (label, str(e))
            print(f"refused {label}: {str(e)[:84]}")

    # deep lags of a STREAM compile; a deep lag of STATE refuses with
    # the workaround named (F107): SEL's extra base cases (a[1], ...)
    # are given, not generated by the recurrence, so no RTL that steps
    # the recurrence can agree with SEL on every step. The same
    # computation compiles when the older value is carried explicitly.
    deep_src = ("f(y) = a\n"
                "  where a[t: 0..9] = a[t-2] + y[t-1] - y[t-3] / 2\n"
                "        a[0] = 0\n"
                "        a[1] = 0.25")
    try:
        sl.read_function(deep_src, "f", ["y"], {}, 24, 16, "deep")
        raise AssertionError("a[t-2] was not refused")
    except sl.Refuse as e:
        assert "p[t] = a[t-1]" in str(e), str(e)
        print(f"refused deep state lag: {str(e)[:84]}")

    # the hardware form of the same recurrence: the older value in its
    # own register, one-step lags only -- held to SEL through build()
    deep2_src = ("f(y) = a\n"
                 "  where a[t: 0..9] = p[t-1] + y[t-1] - y[t-3] / 2\n"
                 "        p[t: 0..9] = a[t-1]\n"
                 "        a[0] = 0.25\n"
                 "        p[0] = 0")
    deep_sidecar = {"name": "deep", "function": "f", "streams": ["y"],
                    "constants": {},
                    "format": {"width": 24, "fraction": 16},
                    "float_check": {"call": "f(y)", "register": "a",
                                    "max_error": 1e-3}}
    ys = [0.5, -0.25, 1.0, 0.75, -0.5, 0.25, 1.0, 0.0, 0.0, 0.0]
    (EX / "_deep.sel").write_text(deep2_src)
    try:
        rep = sl.build(EX / "_deep.sel", deep_sidecar, OUT, {"y": ys})
    finally:
        (EX / "_deep.sel").unlink()
        # a probe, not a shipped build: keep it out of the survey table
        (OUT / "deep_report.json").unlink(missing_ok=True)
    print(f"the explicit two-register form compiles: y[t-3], /2 "
          f"(drift vs SEL {rep['max_error_vs_sel']:.2g})")

    # --------------------------------------- refusals found by review (F60)
    # a recurrence whose SEL answer blows up: the error is NaN, and NaN
    # must refuse, not pass a float bound by vacuous comparison
    nan_sidecar = {"name": "nan_cube", "function": "f", "streams": ["y"],
                   "constants": {}, "format": {"width": 16, "fraction": 8},
                   "float_check": {"call": "f(y)", "register": "a",
                                   "max_error": 0.01}}
    nan_src = ("f(y) = a\n"
               "  where a[t: 0..600] = a[t-1]*a[t-1] - a[t-1]*a[t-1]*a[t-1]"
               " + y[t-1]\n"
               "        a[0] = 3")
    (EX / "_nan.sel").write_text(nan_src)
    try:
        sl.build(EX / "_nan.sel", nan_sidecar, OUT,
                 {"y": [1.0] * 601})
        raise AssertionError("the NaN build was not refused")
    except sl.Refuse as e:
        print(f"refused NaN build: {str(e)[:84]}")
    finally:
        (EX / "_nan.sel").unlink()

    # a register the sidecar never names wraps: the float run of the
    # same graph catches it even though the checked register is fine
    wrap_sidecar = {"name": "wrap_b", "function": "f", "streams": ["y"],
                    "constants": {}, "format": {"width": 16, "fraction": 8},
                    "float_check": {"call": "f(y)", "register": "a",
                                    "max_error": 0.01}}
    # 100 fits Q8.8, so the constant check passes and the WRAP in the
    # unnamed register is what refuses (300 would already refuse as a
    # constant that does not fit the word, F76)
    wrap_src = ("f(y) = a\n"
                "  where a[t: 0..3] = a[t-1] + y[t-1]\n"
                "        b[t: 0..3] = b[t-1] + 100*y[t-1]\n"
                "        a[0] = 0\n"
                "        b[0] = 0")
    (EX / "_wrap.sel").write_text(wrap_src)
    try:
        sl.build(EX / "_wrap.sel", wrap_sidecar, OUT, {"y": [1.0] * 4})
        raise AssertionError("the wrapped register was not refused")
    except sl.Refuse as e:
        assert "'b'" in str(e) or '"b"' in str(e), str(e)
        print(f"refused unchecked wrap: {str(e)[:84]}")
    finally:
        (EX / "_wrap.sel").unlink()

    # a number written in the equation is checked against the word just
    # like a sidecar constant (F76)
    lit_src = ("f(y) = a\n"
               "  where a[t: 0..3] = a[t-1] + 300*(y[t-1] - 1)\n"
               "        a[0] = 0")
    (EX / "_lit.sel").write_text(lit_src)
    try:
        sl.build(EX / "_lit.sel", wrap_sidecar, OUT, {"y": [1.0] * 4})
        raise AssertionError("the unfittable literal was not refused")
    except sl.Refuse as e:
        assert "300" in str(e) and "does not fit" in str(e), str(e)
        print(f"refused literal outside the word: {str(e)[:84]}")
    finally:
        (EX / "_lit.sel").unlink()

    # a negative constant must emit Verilog that compiles: (-16'sd128),
    # never --16'sd128 (F77) -- and a negated negative constant now
    # FOLDS to its positive value before the emitter sees it, held
    # through Icarus either way
    neg_sidecar = {"name": "negk", "function": "f", "streams": ["y"],
                   "constants": {"k": -0.5},
                   "format": {"width": 16, "fraction": 8},
                   "float_check": {"call": "f(y, -0.5)", "register": "a",
                                   "max_error": 0.01}}
    neg_src = ("f(y, k) = a\n"
               "  where a[t: 0..3] = 0.5*a[t-1] + k*y[t-1] + (-k)*y[t-1]\n"
               "        a[0] = 0")
    (EX / "_negk.sel").write_text(neg_src)
    try:
        sl.build(EX / "_negk.sel", neg_sidecar, OUT, {"y": [1.0] * 4})
    finally:
        (EX / "_negk.sel").unlink()
    v = (OUT / "negk.v").read_text()
    assert "--16'sd" not in v, "double minus in emitted Verilog (F77)"
    assert "(-16'sd128)" in v, "the negative literal lost its parentheses"
    assert "16'sd128 *" in v, "(-k) did not fold to its positive value"
    icarus("negk", "RTL OK")
    (OUT / "negk_report.json").unlink(missing_ok=True)  # a probe, not a build

    # a module constant must not shadow a function parameter of the
    # same name -- SEL resolves the parameter first (F108)
    shadow_src = ("g = 0.25\n"
                  "f(x, g) = y\n"
                  "  where y[t: 0..9] = g*y[t-1] + x[t-1]\n"
                  "        y[0] = 0")
    dsh = sl.read_function(shadow_src, "f", ["x"], {"g": 0.5}, 16, 8, "sh")
    tr = sl.reference_run(dsh, {"x": [1.0] * 10})
    # with the sidecar's g = 0.5 the fixpoint is 2; with the module's
    # 0.25 it would be 4/3
    assert abs(tr["y"][-1] / 256.0 - 2.0) < 0.1, tr["y"][-1]
    print("the parameter g wins over the module constant g (F108)")

    # a constant that does not fit the word is refused before anything runs
    big_sidecar = {"name": "big_c", "function": "f", "streams": ["y"],
                   "constants": {"k": 300.0},
                   "format": {"width": 16, "fraction": 8},
                   "float_check": {"call": "f(y, 300.0)", "register": "a",
                                   "max_error": 0.01}}
    big_src = ("f(y, k) = a\n"
               "  where a[t: 0..3] = a[t-1] + k*y[t-1]\n"
               "        a[0] = 0")
    (EX / "_big.sel").write_text(big_src)
    try:
        sl.build(EX / "_big.sel", big_sidecar, OUT, {"y": [0.0] * 4})
        raise AssertionError("the oversize constant was not refused")
    except sl.Refuse as e:
        assert "'k'" in str(e), str(e)
        print(f"refused oversize constant: {str(e)[:84]}")
    finally:
        (EX / "_big.sel").unlink()

    # ------------------------------------------- overflow agreement (F61)
    # when values DO wrap, the reference and the RTL must wrap together:
    # adds used to ride inline inside the wider product, keeping a carry
    # the reference had masked. Built directly, past the float gate,
    # because disagreement between the two is the bug being pinned.
    ov_src = ("f(a, b) = r\n"
              "  where r[t: 0..3] = 0*r[t-1] + 0.25*(a[t-1] + b[t-1])\n"
              "        r[0] = 0")
    dov = sl.read_function(ov_src, "f", ["a", "b"], {}, 16, 8, "ov_wrap")
    ov_streams = {"a": [100.0] * 4, "b": [100.0] * 4}
    ov_trace = sl.reference_run(dov, ov_streams)
    assert ov_trace["r"][0] == -3584, ov_trace["r"][0]   # wrapped, on purpose
    (OUT / "ov_wrap.v").write_text(sl.emit_verilog(dov))
    (OUT / "ov_wrap_tb.v").write_text(
        sl.emit_tb(dov, ov_trace, ov_streams, 4))
    icarus("ov_wrap", "RTL OK")
    print("overflow agreement: reference and RTL wrap together (F61)")

    print("\nboth modes build from .sel + sidecar only; all checks pass")


if __name__ == "__main__":
    main()
