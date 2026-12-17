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
  5. refusals: exp, division and a lag of two are refused by name.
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
EX = ROOT / "examples_slice"
OUT = ROOT / "out"

sys.path.insert(0, str(HERE))
import slice as sl  # noqa: E402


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

    # ---------------------------------------------------- refusals, by name
    refusals = [
        ("exp", "f(y) = a\n  where a[t: 0..9] = exp(a[t-1]) + y[t-1]\n        a[0] = 0",
         "the call to 'exp'"),
        ("lag two", "f(y) = a\n  where a[t: 0..9] = a[t-2] + y[t-1]\n        a[0] = 0",
         "cannot compile the lag"),
        ("division", "f(y) = a\n  where a[t: 0..9] = a[t-1] / 2 + y[t-1]\n        a[0] = 0",
         "cannot compile '/'"),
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

    print("\nboth modes build from .sel + sidecar only; all checks pass")


if __name__ == "__main__":
    main()
