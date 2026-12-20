"""The router compiles from source (THESIS.md T1).

    python3 sel2rtl/src/example_router.py

router.sel is attention that reads block summaries: pool retrieves the
summary itself, route uses it only to choose the block. Three constructs
carry them beyond attn4: one-expression helpers (rms, and route's
pick(i, b), itself an expectation over positions) inlined at their call, definitions over a second index set (blocks b beside positions
i), whose length comes from the arrays the index reads, and masks of
1e9, which no word here holds.

Each real function is built from router.sel itself, as
docs/slice_survey.md's row says. A small version is built and refereed like attn4: SEL evaluates
the same source on every clock's sequence and every output register is
compared, and Icarus holds the netlist to the integer reference. Its
masks, rms and where-block are asserted to parse to router.sel's own
trees.

The bound, 0.01, is over the worst of 600 random sequences per build in
Q6.12: 0.0052 for pool8, 0.0071 for route8. The error comes from rms of
a low-energy vector, and a stream low enough to pass the bound is
refused.

Masks are compiled, not approximated: a constant shared by every score
cancels, and an index that a mask puts out of reach is dropped. Dropping
one index too many must fail the SEL check, and does.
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

from sel2rtl import equiv, formal, tools # noqa: E402
from sel2rtl import slice as sl          # noqa: E402

ROUTER = pathlib.Path(sl.sel.__file__).resolve().parents[2] \
    / "examples" / "files" / "router" / "router.sel"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SHARED = ("pos", "M", "Mf", "Mc", "has_c", "in_b", "Mw", "rms")


def _defs(text):
    """{name: definition}, parsed: comments and spacing are not in it."""
    defs = [d for d in sl.parse(text) if hasattr(d, "name")]
    out = {d.name: d for d in defs}
    assert len(out) == len(defs), "a name is defined twice"
    return out


def differs(real_src, mine_src, small, fn):
    """Names whose definitions are not the same tree in both programs: the
    masks, rms, and everything inside the function. Its header is not
    compared: router.sel's declares the matrices that arrive here as data."""
    real, mine = _defs(real_src), _defs(mine_src)
    out = [n for n in SHARED if real[n] != mine[n]]
    r, m = real[fn], mine[small]
    if r.body.params != m.params or r.body.body != m.body:
        out.append(fn)
    if [d.name for d in r.where] != [d.name for d in m.where]:
        out.append(f"{fn}'s where-names")
    return out + [f"{fn}.{a.name}" for a, b in zip(r.where, m.where) if a != b]


def same_trees(small, fn):
    """The small build's masks, rms and where-block are router.sel's."""
    src, mine = ROUTER.read_text(), (EX / f"{small}.sel").read_text()
    bad = differs(src, mine, small, fn)
    assert not bad, f"{small}.sel differs from router.sel in {bad}"

    # a comment and spacing change nothing; one operator does, in a mask,
    # in rms and in the where-block
    def swap(old, new):
        assert mine.count(old) == 1, (small, old)
        return differs(src, mine.replace(old, new), small, fn)
    assert swap("pos[i]) > 0)\nMf", "pos[i])   >  0)  -- causal\nMf") == []
    assert swap("pos[i]) > 0)\nMf", "pos[i]) >= 0)\nMf") == ["M"]
    assert swap("mean(x^2) + 1e-6", "mean(x^2) - 1e-6") == ["rms"]
    assert swap("xs[i] + yf[i] + yc[i]", "xs[i] + yf[i] - yc[i]") == [f"{fn}.y"]
    print(f"{small}.sel has router.sel's own masks, rms and {fn} where-block "
          "(as parsed); an operator changed in any of them is caught")


def survey_row(fn, survey):
    """The real function, built with survey.py's own guesses."""
    src = ROUTER.read_text()
    mod = sl.parse(src)
    f = next(d for d in mod if getattr(d, "name", None) == fn)
    L = int(sl._module_consts(mod)["L"])
    r = survey.build_map(src, fn, L, survey._map_guess(f, src, L))
    regs, sites = r["register_words"], r["multipliers_or_tables"]
    assert regs == L * 4, regs
    row = (f"| router/router.sel | {fn} | compiles (map): {regs} "
           f"register(s), {sites} multiplier/table site(s); built, ")
    doc = (HERE.parent / "docs" / "slice_survey.md").read_text()
    assert row in doc, f"docs/slice_survey.md does not read: {row}"
    print(f"router.sel {fn} builds from its own file: {regs} registers, "
          f"{sites} sites, {r['max_error_vs_sel']:.2g} from SEL")


def build_small(name, fin, rng):
    sc = json.loads((EX / f"{name}.json").read_text())
    data = {"xs": rng.uniform(-1, 1, (200, 32)).round(4).tolist()}
    rep = sl.build(EX / f"{name}.sel", sc, OUT, data)
    print(f"{name}: max error vs SEL's own per-clock answer "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']}), "
          f"{rep['multipliers_or_tables']} mul/table sites")
    fin.icarus(name, "RTL OK")

    # planted: exp(0), which every softmin's smallest score reads
    f = sc["format"]["fraction"]
    path, one = OUT / f"{name}.v", sl._q(1.0, f)
    tools.planted(name, OUT, f"elut[{sl.EXPN}]={one};",
                  f"elut[{sl.EXPN}]={one + 1};")

    # planted in the lowering, where both the RTL and its reference are
    # wrong together and only SEL can tell
    honest = sl._drop_masked

    def one_too_many(scores, lim, tau):
        keep, out = honest(scores, lim, tau)
        return (keep[:-1], out[:-1]) if len(keep) > 1 else (keep, out)
    sl._drop_masked = one_too_many
    try:
        sl.build(EX / f"{name}.sel", {**sc, "name": f"{name}_bad"}, OUT,
                 {"xs": data["xs"][:10]})
        raise SystemExit(f"{name}: a wrongly masked index was NOT caught")
    except sl.Refuse as e:
        assert "from SEL's own answer" in str(e), str(e)
        print(f"{name}: masking one index too many is refused by SEL's check")
    finally:
        sl._drop_masked = honest
        for ext in (".v", "_tb.v", "_report.json"):
            (OUT / f"{name}_bad{ext}").unlink(missing_ok=True)

    w = sc["format"]["width"]
    d = sl.read_map_function((EX / f"{name}.sel").read_text(), name,
                             sc["map"], sc["constants"], w, f, name)
    r = equiv.prove_emitter(name, path.read_text(), d)
    if tools.proof(r, "gap"):
        assert "exp" in r["why"], r
        print(f"{name}: equivalence names the exp gap")
    r = formal.prove(EX / f"{name}.sel", sc, dict(sc["constants"]))
    assert r["status"] == "unprovable", r
    assert "division" in r["why"] or "sqrt" in r["why"], r
    print(f"{name}: no-overflow refuses: "
          f"{r['why'][:50]}...")


def refusals():
    def refused(src, needle, length=3):
        try:
            sl.read_map_function(src, "f", {"length": length}, {}, 16, 10,
                                 "bad")
        except sl.Refuse as e:
            assert needle in str(e), str(e)
            print(f"refused: {str(e)[:90]}")
            return
        raise SystemExit(f"not refused: {needle}\n{src}")

    refused("g(a) = g(a) + 1\nf(xs) = y\n  where y[i] = g(xs[i])\n",
            "calls itself")
    refused("g(a, b) = a + b\nf(xs) = y\n  where y[i] = g(xs[i])\n",
            "takes 2 argument(s)")
    refused("v = linspace(0, 4, 5)\nf(xs) = y\n"
            "  where y[i] = xs[i] + (+[j] v[j] xs[j])\n", "disagree")
    refused("f(xs) = y\n  where y[i] = xs[i] + (+[j] 1.0)\n",
            "no array gives it a length")


def main():
    fin, survey = _load("example_finance"), _load("survey")
    OUT.mkdir(exist_ok=True)
    survey_row("dense", survey)
    for fn in ("pool", "route"):
        survey_row(fn, survey)
        same_trees(f"{fn}8", fn)
        build_small(f"{fn}8", fin, np.random.default_rng(22))
    refusals()
    tools.closing("the router's pool and route compile from their own "
                  "source")


if __name__ == "__main__":
    main()
