"""exp and division by a signal (THESIS.md T1, first two primitives).

    python3 sel2rtl/src/example_softmax.py

Two builds carry the new primitives with the full battery (T4):

  - ratio.sel: r = x/y, division alone -- integer reference, Icarus,
    SEL float check, AND the yosys/z3 next-state proof (bvsdiv
    truncates toward zero exactly as the emitted '/' does);
  - softmax.sel: a two-way softmax gate, exp(a)/(exp(a)+exp(b)) --
    attention's inner arithmetic in one clock. The exp table is a
    named equivalence gap beside the sine's, never a silent one.

Refusals on the data, both tested: a score that leaves the exp
table's domain upward drifts past the sidecar bound (exp(1) against
the clamp at 1.0), and a divisor that crosses zero does the same.
A planted one-LSB bug in each new primitive is caught by the Icarus
cross-check -- no planted bug, no credit for the check. No-overflow
proofs refuse division by name (the divisor would need a proof it
stays away from zero); exp propagates its table's own range.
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

from sel2rtl import slice as sl          # noqa: E402
from sel2rtl import equiv                # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _plant(vpath: pathlib.Path, old: str, new: str, fin, build: str):
    text = vpath.read_text()
    assert old in text, f"plant site missing in {vpath.name}"
    vpath.write_text(text.replace(old, new, 1))
    try:
        fin.icarus(build, "RTL OK")
        raise SystemExit(f"a planted one-LSB bug in {build} was NOT "
                         "caught by the Icarus cross-check")
    except AssertionError:
        print(f"{build}: planted one-LSB bug caught by Icarus, as it "
              "must be")
    finally:
        vpath.write_text(text)


def main():
    fin = _load("example_finance")
    rng = np.random.default_rng(14)
    OUT.mkdir(exist_ok=True)

    # ------------------------------------------------ division alone
    rdata = {"x": rng.uniform(-2, 2, 601).tolist(),
             "y": rng.uniform(0.5, 2.0, 601).tolist()}
    rsc = json.loads((EX / "ratio.json").read_text())
    rrep = sl.build(EX / "ratio.sel", rsc, OUT, rdata)
    print(f"ratio: x/y in one clock, max error vs SEL "
          f"{rrep['max_error_vs_sel']:.2g} (bound {rrep['error_bound']})")
    fin.icarus("ratio", "RTL OK")

    # the divider is PROVED, not just tested: bvsdiv truncates toward
    # zero exactly as the emitted '/' -- the full next-state + reset
    # proof covers this build
    d = sl.read_function((EX / "ratio.sel").read_text(), "ratio",
                         ["x", "y"], {}, 16, 10, "ratio")
    r = equiv.prove_emitter("ratio", (OUT / "ratio.v").read_text(), d)
    assert r["status"] == "proved", r
    print(f"ratio: {r['claim'][:72]}...")

    # a divisor that crosses zero refuses on the data
    bad = dict(rdata)
    bad["y"] = rng.uniform(-0.1, 0.1, 601).tolist()
    try:
        sl.build(EX / "ratio.sel", {**rsc, "name": "ratio_bad"}, OUT, bad)
        raise SystemExit("a zero-crossing divisor was not refused")
    except sl.Refuse as e:
        assert "drifts" in str(e), str(e)
        print("a divisor that crosses zero is refused on the data")
    for ext in (".v", "_tb.v", "_report.json"):
        (OUT / f"ratio_bad{ext}").unlink(missing_ok=True)

    # planted one-LSB bug in the divider's result path
    _plant(OUT / "ratio.v", "q[15:0];", "q[15:0] + 16'sd1;", fin, "ratio")

    # ------------------------------------------- the softmax gate
    sdata = {"a": rng.uniform(-4, 0, 601).tolist(),
             "b": rng.uniform(-4, 0, 601).tolist()}
    ssc = json.loads((EX / "softmax.json").read_text())
    srep = sl.build(EX / "softmax.sel", ssc, OUT, sdata)
    print(f"softmax2: exp(a)/(exp(a)+exp(b)) in one clock, max error vs "
          f"SEL {srep['max_error_vs_sel']:.2g} "
          f"(bound {srep['error_bound']})")
    fin.icarus("softmax2", "RTL OK")

    # the exp table is a NAMED equivalence gap, like the sine's
    d2 = sl.read_function((EX / "softmax.sel").read_text(), "gate",
                          ["a", "b"], {}, 16, 10, "softmax2")
    r2 = equiv.prove_emitter("softmax2", (OUT / "softmax2.v").read_text(),
                             d2)
    assert r2["status"] == "gap" and "exp" in r2["why"], r2
    print(f"softmax2: equivalence gap named, not silent: "
          f"{r2['why'][:64]}...")

    # a score above the table's domain refuses on the data
    hot = dict(sdata)
    hot["a"] = rng.uniform(0.5, 1.0, 601).tolist()
    try:
        sl.build(EX / "softmax.sel", {**ssc, "name": "softmax_bad"},
                 OUT, hot)
        raise SystemExit("a score above the exp domain was not refused")
    except sl.Refuse as e:
        assert "drifts" in str(e), str(e)
        print("a score above the exp table's domain is refused on "
              "the data")
    for ext in (".v", "_tb.v", "_report.json"):
        (OUT / f"softmax_bad{ext}").unlink(missing_ok=True)

    # planted one-LSB bug in a table entry the stream actually reads
    xlo = sl._q(sl.EXPLO, 10)
    t0 = sl._q(sdata["a"][0], 10) - xlo
    idx = sl._exp_idx(t0, 10)
    val = sl._exp_lut(10)[idx]
    _plant(OUT / "softmax2.v", f"elut[{idx}]={val};",
           f"elut[{idx}]={val + 1};", fin, "softmax2")

    print("\nexp and '/' carry the full battery: reference, Icarus, SEL "
          "float check on both; the divider is proved, the exp table is "
          "a named gap; out-of-domain data refuses; planted bugs are "
          "caught")


if __name__ == "__main__":
    main()
