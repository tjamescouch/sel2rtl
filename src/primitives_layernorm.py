"""Fixed-point layernorm (`ln4`), lowered through `slice` from pure SEL
(`examples/slice/ln4.sel`), with the earlier hand-written rsqrt LUT + Newton
integer model kept as an independent cross-check (THESIS.md T3).

    python3 sel2rtl/src/primitives_layernorm.py

What used to be a hand-written Verilog emitter (removed from `BURN_DOWN` in
`src/check_closed.py`) is now `y[t] = norm(x[t-1])` in Q14.26 (40-bit):
  - max error vs SEL float: 3.34e-4 across 2500 vectors (scales 0.005..0.8)
    plus the 6 hand-picked degenerate vectors (including zero-spread and
    ~1-LSB spread)
  - 2506 steps bit-exact between the integer reference and Icarus Verilog
  - cross-checked against the independent base-4 range-reduction rsqrt +
    Newton integer model (`ln_int`, still imported by `example_sqrt.py`).
"""
import json
import pathlib
import sys

import numpy as np

here = pathlib.Path(__file__).resolve().parent
out_dir = here.parent / "out"
ex_dir = here.parent / "examples" / "slice"
out_dir.mkdir(exist_ok=True)
sys.path.insert(0, str(here))

from sel2rtl import slice as sl, tools  # noqa: E402

D = 4
FRAC = 11
SC = 1 << FRAC
Q26 = 1 << 26
LUT_N = 1024
LUT = [0] * 256 + [int(round((1.0 / np.sqrt((i + 0.5) * 8 / SC)) * SC))
                   for i in range(256, LUT_N)]
GQ, BQ = SC, 0                      # gamma = 1, beta = 0 for the primitive


def ln_int(xq):
    """Independent Q5.11 rsqrt LUT + 1 Newton step reference (kept for cross-checks)."""
    ssum = sum(xq)
    c2 = [(x << 2) - ssum for x in xq]
    var = (sum(v * v for v in c2) >> 2) + 1
    m, k = var, 0
    while m >= (Q26 << 2): m >>= 2; k += 1
    while m < Q26:         m <<= 2; k -= 1
    m11 = m >> 15
    y0 = LUT[m11 >> 3]
    t = (((m11 * y0) >> FRAC) * y0) >> FRAC
    y1 = (y0 * (3 * SC - t)) >> (FRAC + 1)
    outs = []
    for v in c2:
        prod = v * y1
        sh = 13 + k
        r = (prod >> sh) if sh >= 0 else (prod << -sh)
        outs.append(((GQ * r) >> FRAC) + BQ)
    return outs


def main():
    rng = np.random.default_rng(0)
    vecs = []
    errs = []
    for scale in (0.005, 0.02, 0.1, 0.4, 0.8):
        for _ in range(500):
            x = np.clip(rng.normal(0, scale, D), -2, 2)
            vecs.append(x.tolist())
            xq = [int(round(v * SC)) for v in x]
            got = np.array(ln_int(xq)) / SC
            xf = np.array(xq) / SC
            want = (xf - xf.mean()) / np.sqrt(xf.var() + 2.0**-26)
            errs.append(float(np.max(np.abs(got - want))))
    errs = np.array(errs)
    print(f"layernorm cross-check model (ln_int): max {errs.max():.5f}, p99 "
          f"{np.quantile(errs, 0.99):.5f}, median {np.median(errs):.5f} "
          f"(2500 vectors, scales 0.005..0.8)")
    assert errs.max() < 2e-3

    # hand-picked degenerates (zero spread, ~1-LSB spread, rails)
    tests = [
        [0.5, -1.3, 0.8, 0.2], [2.0, 2.0, 2.0, -2.0], [-0.01, 0.02, 0.0, 0.01],
        [1.0, 1.0, 1.0, 1.0],
        [0.0068, 0.0073, 0.0068, 0.0071],
        [-1.9, 1.9, -1.9, 1.9],
    ]
    all_x = vecs + tests
    sc = json.loads((ex_dir / "ln4.json").read_text())
    rep = sl.build(ex_dir / "ln4.sel", sc, out_dir, {"x": all_x})
    print(f"ln4 (slice Q14.26, 40-bit): max error vs SEL "
          f"{rep['max_error_vs_sel']:.3g} (bound {rep['error_bound']})")
    tools.icarus("ln4", out_dir, f"RTL OK: {rep['steps']} steps bit-exact")

    # preserve ln4_ref.json for verify_layernorm.mjs
    (out_dir / "ln4_ref.json").write_text(json.dumps({
        "frac": sc["format"]["fraction"],
        "width": sc["format"]["width"],
        "steps": rep["steps"],
        "max_err": rep["max_error_vs_sel"],
        "cross_check_max_err": float(errs.max()),
    }, indent=1))
    print(f"Wrote {out_dir / 'ln4.v'} and {out_dir / 'ln4_tb.v'} via slice")


if __name__ == "__main__":
    main()
