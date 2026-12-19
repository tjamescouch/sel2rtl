"""A map over positions: single-head and multi-head pre-norm attention compile
from source (THESIS.md T1).

    python3 sel2rtl/src/example_map.py

Covers both `transformer.sel` (single-head `attn`) and `stories.sel` /
`bigbabytalk` (multi-head pre-norm `attn(dm, dk, nh)` with 3D weight tensors
`Wq[nh, dk, dm]`, 2-index positional families `q[h, i]`, and `norm(xs[i])`).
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
from sel2rtl import equiv, formal, tools # noqa: E402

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

    # ------------------------------------------------ single-head map build
    T = 200
    data = {"xs": rng.uniform(-1, 1, (T, 16)).round(4).tolist()}
    sc = json.loads((EX / "attn4.json").read_text())
    rep = sl.build(EX / "attn4.sel", sc, OUT, data)
    print(f"attn4: causal attention over 4 positions in one clock, "
          f"max error vs SEL's own per-clock answer "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']}), "
          f"{rep['multipliers_or_tables']} mul/table sites")
    fin.icarus("attn4", "RTL OK")

    # ------------------------------------ multi-head pre-norm map build (T1)
    mh_data = {"xs": rng.uniform(-1.0, 1.0, (100, 16)).round(4).tolist()}
    mh_sc = json.loads((EX / "mhattn4.json").read_text())
    mh_rep = sl.build(EX / "mhattn4.sel", mh_sc, OUT, mh_data)
    print(f"mhattn4: 2-head pre-norm causal attention (q[h, i] = Wq[h] norm(xs[i])), "
          f"max error vs SEL {mh_rep['max_error_vs_sel']:.2g} "
          f"(bound {mh_rep['error_bound']}), "
          f"{mh_rep['multipliers_or_tables']} mul/table sites")
    fin.icarus("mhattn4", "RTL OK")

    # ----------------------------- the REAL transformer.sel attn, built
    src_t = (SEL_EX / "transformer" / "transformer.sel").read_text()
    survey = _load("survey")
    Wm = rng.uniform(-0.5, 0.5, (3, 4, 4)).round(4).tolist()
    real = {"dm": 4, "dk": 4, "Wq": Wm[0], "Wk": Wm[1], "Wv": Wm[2]}
    rt = survey.build_map(src_t, "attn", 12, real)
    assert rt["register_words"] == 48, rt
    print(f"transformer.sel attn builds from its own file: "
          f"{rt['register_words']} registers, "
          f"{rt['multipliers_or_tables']} mul/table sites, "
          f"{rt['max_error_vs_sel']:.2g} from SEL with the same weights")

    # ----------------------------- the REAL stories.sel multi-head attn, built
    src_s = (SEL_EX / "stories" / "stories.sel").read_text()
    W3 = rng.uniform(-0.35, 0.35, (3, 2, 2, 4)).round(4).tolist()
    Wo3 = rng.uniform(-0.35, 0.35, (2, 4, 2)).round(4).tolist()
    real_stories = {
        "L": 4.0, "dm": 4.0, "dk": 2.0, "nh": 2.0,
        "Wq": W3[0], "Wk": W3[1], "Wv": W3[2], "Wo": Wo3,
    }
    rs = survey.build_map(src_s, "attn", 4, real_stories)
    assert rs["register_words"] == 16, rs
    print(f"stories.sel multi-head pre-norm attn builds from its own file: "
          f"{rs['register_words']} registers, "
          f"{rs['multipliers_or_tables']} mul/table sites, "
          f"{rs['max_error_vs_sel']:.2g} from SEL")

    # SEL must be running the weights the hardware got: give it others
    honest = sl._weighted
    sl._weighted = lambda src, fn, c: honest(src, fn, {**c, "Wv": Wm[0]})
    try:
        survey.build_map(src_t, "attn", 12, real)
        raise SystemExit("SEL ran another network and nothing noticed")
    except sl.Refuse as e:
        assert "from SEL's own answer" in str(e), str(e)
        print("with one matrix changed on SEL's side only: refused")
    finally:
        sl._weighted = honest

    # ------------------------------------------------ refusals by name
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
    tsrc = ("f(x) = a\n"
            "  where a[t: 0..9] = a[t-1] + E[j ~ %[j] x[t-1]] x[t-1]\n"
            "        a[0] = 0\n")
    try:
        sl.read_function(tsrc, "f", ["x"], {}, 16, 10, "bad")
        raise SystemExit("E in a time recurrence was not refused")
    except sl.Refuse as e:
        assert "map over" in str(e), str(e)
        print(f"refused E outside a map: {str(e)[:64]}")

    # ------------------------------------- planted one-LSB bugs caught
    elut10 = sl._exp_lut(10)
    tools.planted("attn4", OUT, f"elut[{sl.EXPN}]={elut10[sl.EXPN]};",
                  f"elut[{sl.EXPN}]={elut10[sl.EXPN] + 1};")
    elut12 = sl._exp_lut(12)
    tools.planted("mhattn4", OUT, f"elut[{sl.EXPN}]={elut12[sl.EXPN]};",
                  f"elut[{sl.EXPN}]={elut12[sl.EXPN] + 1};")

    # --------------------- gaps and refusals of the proofs, by name
    for bname, sfile, sc_d, fn_n, w_, f_ in [
        ("attn4", "attn4.sel", sc, "gate", 16, 10),
        ("mhattn4", "mhattn4.sel", mh_sc, "mhattn", 20, 12),
    ]:
        dm = sl.read_map_function((EX / sfile).read_text(), fn_n,
                                  sc_d["map"], sc_d["constants"], w_, f_, bname)
        r = equiv.prove_emitter(bname, (OUT / f"{bname}.v").read_text(), dm)
        if tools.proof(r, "gap"):
            assert "exp" in r["why"], r
            print(f"{bname}: equivalence gap named, not silent: "
                  f"{r['why'][:58]}...")
        rf = formal.prove(EX / sfile, sc_d, dict(sc_d["constants"]))
        assert rf["status"] == "unprovable" and "division" in rf["why"], rf
        print(f"{bname}: no-overflow refuses by name: {rf['why'][:58]}...")

    tools.closing("single-head and multi-head pre-norm attention compile from "
                  "source and SEL referees every clock; refusals, gaps and "
                  "planted-bug catches are all named")


if __name__ == "__main__":
    main()
