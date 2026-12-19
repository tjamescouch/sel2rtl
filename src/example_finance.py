"""The finance rungs: sel's stochastic-finance selections, on a chip.

    python3 sel2rtl/src/example_finance.py

Honest framing first: these are the ARITHMETIC of trading decisions at
one tick per clock -- a bet-sizer, a signal filter, an adaptive hedge
ratio -- compiled from .sel + sidecar and held to the same referees as
every other build (integer reference bit-for-bit in Icarus, SEL's own
float answer, and the z3 no-overflow contract where it proves). No
market interface, no venue, no latency claim is made.

Checks, in the order that matters:
  1. kelly: the SOLVED fraction lands on Merton's closed form
     f* = (mu - rf) / sig^2 -- the selection found the formula from
     sampled paths; the chip compounds wealth with it, bit-exact.
  2. ewma: the SOLVED smoothing constant beats every neighbour on a
     brute-force grid (it is the argmin, not a plausible value), and
     the filter tracks SEL to the sidecar bound.
  3. bhedge: the on-chip ratio re-hedges a mid-stream correlation flip,
     and hedging with it beats the first regime's static OLS beta --
     variance of the hedged book, measured, not asserted.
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


def kelly_data():
    rng = np.random.default_rng(21)
    z = np.clip(rng.standard_normal(65), -3.0, 3.0)
    return {"z": z.tolist()}


def ewma_data():
    # a random-walk level under observation noise: the local-level model,
    # whose optimal smoothing constant is the steady-state Kalman gain
    # g = (-l + sqrt(l^2 + 4l)) / 2 with l = q/r -- here ~0.18. The solve
    # must find it from the path alone; the grid pins the argmin.
    rng = np.random.default_rng(13)
    N = 601
    lvl = 2.0 + np.cumsum(0.02 * rng.standard_normal(N))
    p = lvl + 0.1 * rng.standard_normal(N)
    return {"p": np.clip(p, 0.0, 4.0).tolist()}


def bhedge_true():
    return 0.7, -0.4


def bhedge_data():
    rng = np.random.default_rng(8)
    N = 601
    dx = 0.2 * rng.standard_normal(N)
    ba, bb = bhedge_true()
    beta = np.where(np.arange(N) < 300, ba, bb)
    dy = beta * dx + 0.02 * rng.standard_normal(N)
    return {"dx": np.clip(dx, -0.5, 0.5).tolist(),
            "dy": np.clip(dy, -0.5, 0.5).tolist()}


def main():
    # ------------------------------------------ kelly: the solved bet size
    sidecar = json.loads((EX / "kelly.json").read_text())
    data = kelly_data()
    rep = sl.build(EX / "kelly.sel", sidecar, OUT, data)
    f = rep["solved_constants"]["f"]
    merton = (0.12 - 0.02) / 0.35 ** 2
    assert abs(f - merton) < 0.05, (f, merton)
    print(f"kelly: solved fraction {f:.4f} vs Merton's closed form "
          f"{merton:.4f} (|gap| {abs(f - merton):.3f}); max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("kelly", "RTL OK")

    # --------------------------------------- ewma: the solved signal filter
    sidecar = json.loads((EX / "ewma.json").read_text())
    data = ewma_data()
    rep = sl.build(EX / "ewma.sel", sidecar, OUT, data)
    a = rep["solved_constants"]["a"]
    p = np.array(data["p"])

    def sse(av):
        m, s = 2.0, 0.0
        for t in range(1, len(p)):
            m = m + av * (p[t - 1] - m)
            s += (p[t] - m) ** 2
        return s
    grid = np.arange(max(0.02, a - 0.1), a + 0.1, 0.01)
    assert sse(a) <= min(sse(g) for g in grid) + 1e-9, a
    lam = 0.02 ** 2 / 0.1 ** 2
    kalman = (-lam + np.sqrt(lam ** 2 + 4 * lam)) / 2
    assert abs(a - kalman) < 0.08, (a, kalman)
    print(f"ewma: solved smoothing {a:.4f} beats every grid neighbour "
          f"(one-step-ahead SSE) and sits by the steady-state Kalman "
          f"gain {kalman:.3f}; max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("ewma", "RTL OK")

    # a 16-bit build for the owaveform three-way (verify_finance.mjs):
    # the EWMA is a contraction, so truncation error decays instead of
    # compounding -- the one finance rung a 16-bit word holds easily
    # (the kelly product at Q6.10 drifts 0.15 over 64 ticks; refused)
    sc16 = json.loads((EX / "ewma.json").read_text())
    sc16["name"] = "ewma16"
    sc16["format"] = {"width": 16, "fraction": 10}
    sc16["float_check"]["max_error"] = 0.01
    rep = sl.build(EX / "ewma.sel", sc16, OUT, data)
    print(f"16-bit ewma (for owaveform): max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")
    icarus("ewma16", "RTL OK")

    # --------------------------- bhedge: the chip re-hedges a regime flip
    sidecar = json.loads((EX / "bhedge.json").read_text())
    data = bhedge_data()
    rep = sl.build(EX / "bhedge.sel", sidecar, OUT, data)
    d = sl.read_function((EX / "bhedge.sel").read_text(), "track",
                         sidecar["streams"], {"lr": 0.3}, 24, 16, "bhedge")
    tr = sl.reference_run(d, sl._flatten_streams(sidecar["streams"], data))
    S = 1 << 16
    ba, bb = bhedge_true()
    b_mid, b_end = tr["b"][298] / S, tr["b"][-1] / S
    assert abs(b_mid - ba) < 0.1 and abs(b_end - bb) < 0.1, (b_mid, b_end)
    dx, dy = np.array(data["dx"]), np.array(data["dy"])
    b_path = np.array([1.0] + [v / S for v in tr["b"][:-1]])  # b known at t-1
    b_path[0] = 0.0
    static = float(np.polyfit(dx[:300], dy[:300], 1)[0])
    v_adapt = float(np.var(dy - b_path * dx))
    v_static = float(np.var(dy - static * dx))
    assert v_adapt < 0.5 * v_static, (v_adapt, v_static)
    print(f"bhedge: ratio {b_mid:+.3f} at tick 299 -> {b_end:+.3f} after "
          f"the flip (true {ba:+.1f} -> {bb:+.1f}); hedged-book variance "
          f"{v_adapt:.2e} adaptive vs {v_static:.2e} static OLS "
          f"({v_static / v_adapt:.1f}x); max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g}")
    icarus("bhedge", "RTL OK")

    # ------------------- bhedge at Q4.14: the narrow word, same bound.
    # 18 bits is the ECP5 block's native width: one MULT18X18D per
    # multiply instead of four, at drift the sidecar bound still holds
    sc18 = {**sidecar, "name": "bhedge18",
            "format": {"width": 18, "fraction": 14}}
    rep18 = sl.build(EX / "bhedge.sel", sc18, OUT, data)
    assert rep18["max_error_vs_sel"] <= rep18["error_bound"], rep18
    assert rep18["mult18_per_multiply_site"] == 1, rep18
    d18 = sl.read_function((EX / "bhedge.sel").read_text(), "track",
                           sidecar["streams"], {"lr": 0.3}, 18, 14,
                           "bhedge18")
    tr18 = sl.reference_run(d18, sl._flatten_streams(sidecar["streams"],
                                                     data))
    S18 = 1 << 14
    b18_mid, b18_end = tr18["b"][298] / S18, tr18["b"][-1] / S18
    assert abs(b18_mid - ba) < 0.1 and abs(b18_end - bb) < 0.1, \
        (b18_mid, b18_end)
    print(f"bhedge18 (Q4.14): ratio {b18_mid:+.3f} -> {b18_end:+.3f} "
          f"across the flip (true {ba:+.1f} -> {bb:+.1f}); max error vs "
          f"SEL {rep18['max_error_vs_sel']:.2g} "
          f"(bound {rep18['error_bound']}); one 18x18 block per multiply "
          f"instead of four")
    icarus("bhedge18", "RTL OK")

    print("\nthe finance rungs build from .sel + sidecar only; "
          "all checks pass")


if __name__ == "__main__":
    main()
