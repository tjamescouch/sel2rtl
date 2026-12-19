"""The square root of a signal, and the unit-RMS normalizer built on it
(THESIS.md T1; the router's rms helper needs both).

    python3 sel2rtl/src/example_sqrt.py

  - root.sel: r = sqrt(x) alone. The stream is EVERY non-negative Q6.10
    word, so Icarus holds the RTL to math.isqrt on the whole domain; the
    yosys/z3 proof covers every state; the no-overflow contract proves.
  - rms4.sel: x / sqrt(mean(x^2) + 1e-6). Reference, Icarus, SEL float
    check and the equivalence proof; no-overflow refuses the division by
    name. A hand-written reciprocal square root
    (primitives_layernorm.py) lands on the same answer for zero-mean
    vectors.

1e-6 rounds to zero in Q6.10. What that does is pinned: an all-zero
input gives exactly 0, as SEL does, and a stream of one-LSB inputs, whose
energy rounds away, is refused. So is a negative argument, by register
and step. A planted one-LSB bug in the root is caught by Icarus and by
the proof.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import equiv, formal        # noqa: E402
from sel2rtl import slice as sl          # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _design(name, sc, width=16, frac=10):
    return sl.read_function((EX / f"{name}.sel").read_text(), name,
                            sc["streams"], {}, width, frac, name)


def _refused(name, sc, data, needle):
    bad = f"{name}_bad"
    try:
        sl.build(EX / f"{name}.sel", {**sc, "name": bad}, OUT, data)
    except sl.Refuse as e:
        assert needle in str(e), str(e)
        return str(e)
    finally:
        for ext in (".v", "_tb.v", "_report.json"):
            (OUT / f"{bad}{ext}").unlink(missing_ok=True)
    raise SystemExit(f"{name}: data that must be refused ({needle!r}) "
                     "was built")


def _plant(name, d, old, new, softmax, fin):
    path = OUT / f"{name}.v"
    softmax._plant(path, old, new, fin, name)
    r = equiv.prove_emitter(name, path.read_text().replace(old, new, 1), d)
    assert r["status"] == "FAILED" and r["verdict"] == "sat", r
    print(f"{name}: the same bug fails the equivalence proof")


def main():
    fin, softmax = _load("example_finance"), _load("example_softmax")
    OUT.mkdir(exist_ok=True)

    # ------------------------------------------------ the root, alone
    rsc = json.loads((EX / "root.json").read_text())
    words = np.arange(1 << 15)
    rep = sl.build(EX / "root.sel", rsc, OUT, {"x": (words / 1024).tolist()})
    assert rep["steps"] == 1 << 15
    print(f"root: every non-negative Q6.10 word, max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']}, "
          "half an LSB is 0.00049)")
    fin.icarus("root", "RTL OK")

    d = _design("root", rsc)
    r = equiv.prove_emitter("root", (OUT / "root.v").read_text(), d)
    assert r["status"] == "proved", r
    r = formal.prove(EX / "root.sel", rsc, {})
    assert r["status"] == "proved", r
    print(f"root: emitter proved; no-overflow proved "
          f"(headroom {r['headroom_bits']} bits)")

    neg = {**rsc, "formal": {"bounds": {"x": [-1.0, 1.0]}}}
    r = formal.prove(EX / "root.sel", neg, {})
    assert r["status"] == "unprovable" and "non-negative" in r["why"], r
    why = _refused("root", rsc, {"x": [1.0, 0.5, -0.25, 1.0]},
                   "negative argument, -0.25, at step 2")
    print(f"root: refused: {why}")

    _plant("root", d, "u;", "u + 16'sd1;", softmax, fin)

    # -------------------------------------------- x / sqrt(mean(x^2))
    msc = json.loads((EX / "rms4.json").read_text())
    rng = np.random.default_rng(3)
    xs = rng.uniform(-2, 2, (601, 4))
    xs[100:110] = 0.0
    rep = sl.build(EX / "rms4.sel", msc, OUT, {"x": xs.tolist()})
    assert rep["constants_below_lsb"] == [1e-6], rep
    print(f"rms4: max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound {rep['error_bound']}); 1e-6 reported as below one LSB")
    fin.icarus("rms4", "RTL OK")

    d = _design("rms4", msc)
    r = equiv.prove_emitter("rms4", (OUT / "rms4.v").read_text(), d)
    assert r["status"] == "proved", r
    print("rms4: emitter proved, root and dividers together")
    r = formal.prove(EX / "rms4.sel", msc, {})
    assert r["status"] == "unprovable" and "division" in r["why"], r
    print("rms4: no-overflow refuses the division by name")

    cols = {f"x__{e}": xs[:, e].tolist() for e in range(4)}
    tr = sl.reference_run(d, cols)
    assert all(tr[f"y__{e}"][t] == 0 for e in range(4)
               for t in range(100, 110))
    print("rms4: a zero-energy input gives exactly 0")
    _refused("rms4", msc, {"x": [[1 / 1024] * 4] * 8}, "drifts")
    print("rms4: one-LSB inputs, whose energy rounds away, are refused")

    # the hand-written reciprocal square root: on a zero-mean vector its
    # layernorm is the same normalization
    ln = _load("primitives_layernorm")
    half = rng.uniform(-1, 1, (400, 2))
    zm = np.rint(np.concatenate([half, -half], 1) * ln.SC) / ln.SC
    wide = _design("rms4", msc, 24, 16)
    tr = sl.reference_run(wide, {f"x__{e}": zm[:, e].tolist()
                                 for e in range(4)})
    ours = np.array([tr[f"y__{e}"] for e in range(4)]).T / (1 << 16)
    hand = np.array([ln.ln_int([int(v * ln.SC) for v in row])
                     for row in zm]) / ln.SC
    true = zm / np.sqrt(np.mean(zm ** 2, axis=1, keepdims=True) + 1e-6)
    e1, e2 = np.abs(ours - true).max(), np.abs(hand - true).max()
    assert e1 < 2e-3 and e2 < 2e-3, (e1, e2)   # the hand unit's own limit
    print(f"rms4: on 400 zero-mean vectors slice is within {e1:.2g} of the "
          f"true answer, the hand-written rsqrt within {e2:.2g}")

    print("\nsqrt of a signal carries the full battery, and both builds are "
          "proved")


if __name__ == "__main__":
    main()
