"""A map over positions: attention compiles from source (THESIS.md T1).

    python3 sel2rtl/src/example_map.py

attn4.sel spells causal attention exactly as transformer.sel's attn and
router.sel's dense spell it: y[i] = xs[i] + E[j ~ %[j; sqrt(dk)]
(M[i,j] - q.k)] (Wv xs[j]). The sidecar's "map" key unrolls positions
at compile time: the whole sequence (4 positions x 4 dims) arrives
each clock as 16 parallel words, the 16 outputs land one clock later.
E[j ~ %[...]] lowers to the exp table and one divider per output
element -- the weights are softmax(-(score - min)/tau), the min a relu
tree -- so this is exactly the arithmetic the exp and division
primitives were built for.

The referee is SEL itself, per clock: build() evaluates the SAME
source on every clock's sequence (weights and mask are data to both
sides) and compares every output register. Icarus holds the netlist
to the integer reference bit for bit. The REAL transformer.sel attn
is asserted to lower structurally (the survey row "compiles (map)" is
a test here, not just a table). A planted one-LSB bug is caught; the
constructs a map cannot carry refuse by name; the equivalence gap
(the exp table) and the no-overflow refusal (the divider) are named,
never silent.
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
from sel2rtl import equiv, formal        # noqa: E402

SEL_EX = pathlib.Path(sl.sel.__file__).resolve().parents[2] \
    / "examples" / "files"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    fin = _load("example_finance")
    rng = np.random.default_rng(14)
    OUT.mkdir(exist_ok=True)

    # ------------------------------------------------ the map build
    T = 200
    data = {"xs": rng.uniform(-1, 1, (T, 16)).round(4).tolist()}
    sc = json.loads((EX / "attn4.json").read_text())
    rep = sl.build(EX / "attn4.sel", sc, OUT, data)
    print(f"attn4: causal attention over 4 positions in one clock, "
          f"max error vs SEL's own per-clock answer "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']}), "
          f"{rep['multipliers_or_tables']} mul/table sites")
    fin.icarus("attn4", "RTL OK")

    # ------------------------- the REAL attn lowers, structurally
    src_t = (SEL_EX / "transformer" / "transformer.sel").read_text()
    Wm = [[0.3] * 4 for _ in range(4)]
    dt = sl.read_map_function(src_t, "attn", {"length": 12, "dim": 4},
                              {"dm": 4, "dk": 4,
                               "Wq": Wm, "Wk": Wm, "Wv": Wm},
                              24, 16, "probe")
    assert len(dt.regs) == 48, len(dt.regs)
    print(f"transformer.sel attn lowers from source: {len(dt.regs)} "
          f"registers, {sl.mul_count(dt)} mul/table sites (the survey "
          "row is this assertion)")

    # ------------------------------------------------ refusals by name
    # a one-expression helper inlines (example_router.py builds on it);
    # one with definitions of its own is still refused
    helper = ("g(a) = b\n  where b = a + 1\n"
              "f(xs) = y\n"
              "  where y[i] = g(xs[i])\n")
    try:
        sl.read_map_function(helper, "f", {"length": 2, "dim": None},
                             {}, 16, 10, "bad")
        raise SystemExit("a helper with a where-block was not refused")
    except sl.Refuse as e:
        assert "where-block" in str(e), str(e)
        print(f"refused helper with a where-block: {str(e)[:64]}")
    cyc = ("f(xs) = y\n"
           "  where y[i] = y[i] + xs[i]\n")
    try:
        sl.read_map_function(cyc, "f", {"length": 2, "dim": None},
                             {}, 16, 10, "bad")
        raise SystemExit("a same-position cycle was not refused")
    except sl.Refuse as e:
        assert "depends on itself" in str(e), str(e)
        print(f"refused cycle: {str(e)[:64]}")
    # E outside a map: the time frontend must refuse it by name
    tsrc = ("f(x) = a\n"
            "  where a[t: 0..9] = a[t-1] + E[j ~ %[j] x[t-1]] x[t-1]\n"
            "        a[0] = 0\n")
    try:
        sl.read_function(tsrc, "f", ["x"], {}, 16, 10, "bad")
        raise SystemExit("E in a time recurrence was not refused")
    except sl.Refuse as e:
        assert "map over" in str(e), str(e)
        print(f"refused E outside a map: {str(e)[:64]}")

    # ------------------------------------- planted one-LSB bug caught
    elut = sl._exp_lut(10)
    vtext = (OUT / "attn4.v").read_text()
    # corrupt the exp(0) entry: every softmax row reads it (the min
    # score's own weight is exp(0))
    old = f"elut[{sl.EXPN}]={elut[sl.EXPN]};"
    assert old in vtext
    (OUT / "attn4.v").write_text(
        vtext.replace(old, f"elut[{sl.EXPN}]={elut[sl.EXPN] + 1};", 1))
    try:
        fin.icarus("attn4", "RTL OK")
        raise SystemExit("a planted one-LSB bug in attn4's exp table "
                         "was NOT caught")
    except AssertionError:
        print("attn4: planted one-LSB bug in the exp table caught by "
              "Icarus, as it must be")
    finally:
        (OUT / "attn4.v").write_text(vtext)

    # --------------------- gaps and refusals of the proofs, by name
    d4 = sl.read_map_function((EX / "attn4.sel").read_text(), "gate",
                              sc["map"], sc["constants"], 16, 10, "attn4")
    r = equiv.prove_emitter("attn4", (OUT / "attn4.v").read_text(), d4)
    assert r["status"] == "gap" and "exp" in r["why"], r
    print(f"attn4: equivalence gap named, not silent: {r['why'][:58]}...")
    rf = formal.prove(EX / "attn4.sel", sc, dict(sc["constants"]))
    assert rf["status"] == "unprovable" and "division" in rf["why"], rf
    print(f"attn4: no-overflow refuses by name: {rf['why'][:58]}...")

    print("\nattention compiles from source and SEL referees every "
          "clock; the map's positions are parallel in space, its "
          "refusals, gaps and planted-bug catches are all named")


if __name__ == "__main__":
    main()
