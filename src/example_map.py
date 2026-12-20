"""A map over positions: single-head and multi-head pre-norm attention compile
from source (THESIS.md T1).

    python3 sel2rtl/src/example_map.py

Covers both `transformer.sel` (single-head `attn`) and `stories.sel` /
`bigbabytalk` (multi-head pre-norm `attn(dm, dk, nh)` with 3D weight tensors
`Wq[nh, dk, dm]`, 2-index positional families `q[h, i]`, and `norm(xs[i])`).
"""
import dataclasses
import importlib.util
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import slice as sl          # noqa: E402
from sel2rtl import equiv, formal, schedule, tools  # noqa: E402

SEL_EX = pathlib.Path(sl.sel.__file__).resolve().parents[2] \
    / "examples" / "files"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SHARED = {"multipliers": 2, "dividers": 2}


def scheduled(sc, data, fin):
    """attn4 again on two multipliers and two dividers (THESIS.md T6): the
    same integers, many clocks a step, and the proof that says so."""
    name = "attn4_s"
    rep = sl.build(EX / "attn4.sel", {**sc, "name": name, "schedule": SHARED},
                   OUT, data)
    fin.icarus(name, "RTL OK")
    expected = [[ln for ln in (OUT / f"{n}_tb.v").read_text().splitlines()
                 if re.match(r"\s*(initial|[es]_\w+\[)", ln)
                 and "VERDICT" not in ln] for n in ("attn4", name)]
    assert len(expected[0]) > 100 and expected[0] == expected[1], \
        "the two builds were not held to the same numbers"
    at = rep["schedule"]
    print(f"attn4_s: the same 200 steps and the same integers as the one-clock "
          f"build, on {at['multipliers']} multipliers and {at['dividers']} "
          f"dividers, {at['clocks_per_step']} clocks a step")

    d = sl.read_map_function((EX / "attn4.sel").read_text(), "gate",
                             sc["map"], sc["constants"], 16, 10, name)
    p = schedule.plan(d, SHARED)
    v = (OUT / f"{name}.v").read_text()
    assert v == sl.emit_scheduled(p)
    r = equiv.prove_scheduled(name, v, p)
    if tools.proof(r, "proved"):
        assert "exp table" in r["gap"], r
        print(f"attn4_s: proved, {r['questions']} questions: {r['claim']}")
        print(f"attn4_s: named gap: {r['gap']}")

    # ------------------------------ faults in the rows: no solver needed
    def row(i, **new):
        """The plan with some fields of row i replaced."""
        u, v_, at_ = {**p.decode(p.rows[i]), **new}, 0, 0
        for field, bits in p.layout:
            v_ |= u[field] << at_
            at_ += bits
        return dataclasses.replace(p, rows=p.rows[:i] + [v_] + p.rows[i + 1:])

    rows = [p.decode(x) for x in p.rows]
    mul = next(i for i, u in enumerate(rows) if u["xa0"] and not
               rows[i + 1]["kc0"] and not rows[i + 2]["pl0"])
    more = next(i for i, u in enumerate(rows)       # a sum's second term
                if i > mul and not u["fr0"] and u["sg0"] == 0
                and rows[i - 1]["fr0"] and not u["pl0"])
    write = next(i for i, u in enumerate(rows) if u["we"] and u["ws"] == 0)
    last = len(rows) - 1
    faults = {
        "another operand address": row(mul, xa0=rows[mul]["xa0"] ^ 1),
        "a term dropped from a sum": row(more, fr0=1),
        "a term subtracted, not added": row(more, sg0=1),
        "a result taken from the wrong unit":
            row(write, ws=p.sel("lane", 1)),
        "registers that change early": row(last - 1, cm=1)}
    early = None                       # an operand read before it is written
    for i in range(1, last):
        a = rows[i]["wa"]
        if rows[i]["we"] and rows[i + 1]["xa0"] == a != 0:
            early = dataclasses.replace(row(i, xa0=a))
            early = dataclasses.replace(early, rows=[
                *early.rows[:i + 1],
                *row(i + 1, xa0=0).rows[i + 1:]])
            break
    assert early, "no operand is read the clock after its write"
    faults["an operand read one clock too early"] = early
    for what, bad in faults.items():
        try:
            schedule.check(bad)
        except AssertionError as e:
            print(f"planted in the rows: {what}: {str(e)[:60]}")
        else:
            raise SystemExit(f"a planted fault passed: {what}")

    # ------------------------- faults in the Verilog: the proof must fail
    faults = {
        "another operand address": ("mem[u_xa0]", "mem[u_xa0 ^ 1]"),
        "a product rounded down": ("p1 + 32'sd512", "p1 + 32'sd0"),
        "a term dropped from a sum": ("(a0 + t0)", "a0"),
        "a register that changes before done":
            ("if (u_cm) begin", "if (u_cm | u_oe) begin"),
        "a quotient bit": ("dm1 >= {1'b0, den1}", "dm1 > {1'b0, den1}"),
        "a write that start can block": ("if (u_we)", "if (u_we & ~start)"),
        "a reset value": ("r_y__3 <= 16'sd0", "r_y__3 <= 16'sd1")}
    for what, (old, new) in faults.items():
        assert v.count(old) >= 1, old
        r = equiv.prove_scheduled(name, v.replace(old, new, 1), p)
        if tools.proof(r, "FAILED"):
            print(f"planted in the Verilog: {what}: {r['verdict'][:60]}")
    tools.planted(name, OUT, "if (u_cm) begin", "if (u_cm | u_oe) begin")
    tools.planted(name, OUT, "(a0 + t0)", "a0")
    elut = sl._exp_lut(10)               # the named gap: simulation sees it
    tools.planted(name, OUT, f"elut[{sl.EXPN}]={elut[sl.EXPN]};",
                  f"elut[{sl.EXPN}]={elut[sl.EXPN] + 1};")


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

    scheduled(sc, data, fin)

    # ------------------------------------ multi-head pre-norm map build (T1)
    mh_data = {"xs": rng.uniform(-1.0, 1.0, (100, 16)).round(4).tolist()}
    mh_sc = json.loads((EX / "mhattn4.json").read_text())
    mh_rep = sl.build(EX / "mhattn4.sel", mh_sc, OUT, mh_data)
    assert sl._replaced("L = 128\nk = 2\nv = [1, 2]\n",
                        {"L": 12, "k": 2, "v": [1, 3], "W": 1.0}) \
        == {"L": 128.0, "v": "an array"}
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

    # ------------------------------------------------ where-helpers + refusals
    helper = ("g(a) = b\n  where b = a + 1\n"
              "f(xs) = y\n"
              "  where y[i] = g(xs[i])\n")
    dh = sl.read_map_function(helper, "f", {"length": 2, "dim": None},
                              {}, 16, 10, "ok_where")
    assert len(dh.regs) == 2
    print("compiled helper with a where-block: 2 registers")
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
