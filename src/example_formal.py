"""The no-overflow contracts, proved or honestly refused, per build.

    python3 sel2rtl/src/example_formal.py      # after example_slice.py

For each sidecar with a formal.bounds contract, prove by z3 induction
that no intermediate of the lowered graph can exceed the word for ANY
in-range stream -- or report, by named register, why the claim is not
provable by interval invariants, in which case the per-build
float-shadow check on the build's own stream remains the guarantee.
The solved constants come from the build reports example_slice.py
wrote, so the proof covers the datapath that actually shipped.
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
EX = ROOT / "examples" / "slice"
GRID = ROOT / "examples" / "grid"
OUT = ROOT / "out"

sys.path.insert(0, str(HERE))
from sel2rtl import formal  # noqa: E402

BUILDS = [
    ("fir.json", "fir.sel", "fir8"),
    ("ss.json", "ss.sel", "ss2"),
    ("learnvec.json", "learnvec.sel", "lms4"),
    ("learn.json", "learn.sel", "gd_learner"),
    ("pll.json", "pll.sel", "pll_loop"),
    ("kelly.json", "kelly.sel", "kelly"),
    ("ewma.json", "ewma.sel", "ewma"),
    ("bhedge.json", "bhedge.sel", "bhedge"),
    ("softmax.json", "softmax.sel", "softmax2"),
    ("ratio.json", "ratio.sel", "ratio"),
    ("root.json", "root.sel", "root"),
    ("rms4.json", "rms4.sel", "rms4"),
    ("boxqp.json", "boxqp.sel", "boxqp4"),
    ("flow5.json", "flow5.sel", "dcflow5"),
    ("dispatch14.json", "dispatch14.sel", "dispatch14"),
    ("lmp5.json", "lmp5.sel", "lmp5"),
    ("lmp14.json", "lmp14.sel", "lmp14"),
]

# the honest split, asserted: feedforward datapaths, 1- and 2-tick
# contractions, and range-capped dual-ascent grid solvers prove; state
# that can drift (a learner's weights, an integrator, a compounding
# product) or that needs a non-linear invariant refuses by name
EXPECT_PROVED = {"fir8", "ss2", "ewma", "root", "ratio", "boxqp4",
                 "dcflow5", "dispatch14", "lmp5", "lmp14"}
EXPECT_UNPROVABLE = {"lms4", "gd_learner", "pll_loop",
                     "kelly", "bhedge", "softmax2", "rms4"}


def prove_build(entry):
    sc_name, sel_name, build = entry
    base = EX if (EX / sc_name).exists() else GRID
    sidecar = json.loads((base / sc_name).read_text())
    consts = dict(sidecar.get("constants", {}))
    rep_path = OUT / f"{build}_report.json"
    if rep_path.exists():
        consts.update(json.loads(rep_path.read_text())["solved_constants"])
    elif "solve" in sidecar:
        raise SystemExit(f"{build}: run example_slice.py first (the "
                         "proof wants the shipped constants)")
    return build, formal.prove(base / sel_name, sidecar, consts)


def main():
    statuses = {}
    with ProcessPoolExecutor() as pool:      # the proofs are independent
        results = list(pool.map(prove_build, BUILDS))
    for build, r in results:
        statuses[build] = r["status"]
        if r["status"] == "proved":
            print(f"PROVED      {build}: {r['claim']} "
                  f"(headroom {r['headroom_bits']} bits)")
        else:
            print(f"unprovable  {build}: {r['why'][:150]}")

    assert {b for b, s in statuses.items() if s == "proved"} == EXPECT_PROVED, statuses
    assert {b for b, s in statuses.items() if s == "unprovable"} == EXPECT_UNPROVABLE, statuses

    # F106: a contract about values the word cannot hold proves nothing
    # -- it must refuse, not prove the wrapped program
    probes = [
        ("a declared bound outside the word",
         {"x": [-100.0, 100.0]},
         "f(x) = y\n  where y[t: 0..9] = 0.5*y[t-1] + 0.1*x[t-1]\n"
         "        y[0] = 0",
         "bound"),
        ("a constant in the equations outside the word",
         {"x": [-0.1, 0.1]},
         "f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + 100*x[t-1]\n"
         "        y[0] = 0",
         "constant"),
        ("a base case outside the word",
         {"x": [-0.1, 0.1]},
         "f(x) = y\n  where y[t: 0..9] = 0.5*y[t-1] + x[t-1]\n"
         "        y[0] = 40",
         "base case"),
        # F116: a reversed bound is an empty input range, and every
        # obligation over an empty range is vacuously true -- the old
        # check proved ANY program with it
        ("a reversed bound (empty input range)",
         {"x": [1.0, -1.0]},
         "f(x) = y\n  where y[t: 0..9] = 0.5*y[t-1] + 0.1*x[t-1]\n"
         "        y[0] = 0",
         "empty"),
    ]
    for label, bounds, src, needle in probes:
        path = EX / "_illposed.sel"
        path.write_text(src)
        sidecar = {"name": "illposed", "function": "f", "streams": ["x"],
                   "constants": {},
                   "format": {"width": 16, "fraction": 10},
                   "formal": {"bounds": bounds}}
        try:
            r = formal.prove(path, sidecar, {})
        finally:
            path.unlink()
        assert r["status"] == "refused", (label, r)
        assert needle in r["why"], (label, r["why"])
        print(f"refused     {label}: {r['why'][:80]}")

    # F198: z3 may answer with a sin value that cannot occur. That is no proof
    # and no counterexample, so the status says neither.
    path = EX / "_abstract.sel"
    path.write_text("f(x) = y\n  where y[0] = 0\n"
                    "        y[t] = 0.0*y[t-1] + sin(x[t-1])\n")
    try:
        for top, want in ((1.0, "proved"), (0.6, "unknown"), (0.3, "unprovable")):
            r = formal.prove(path, {
                "name": "abstract", "function": "f", "streams": ["x"],
                "format": {"width": 16, "fraction": 10},
                "formal": {"bounds": {"x": [-0.5, 0.5]},
                           "invariant": {"y": [-top, top]}}}, {})
            assert r["status"] == want, (top, r)
    finally:
        path.unlink()
    print("unknown     an invariant on sin that z3 breaks only with a "
          "value sin does not take")

    print("\nthe boundary is pinned: what proves, proves; what cannot, "
          "says why -- and an ill-posed contract refuses")


if __name__ == "__main__":
    main()
