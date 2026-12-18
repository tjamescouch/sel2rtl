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

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
EX = ROOT / "examples_slice"
OUT = ROOT / "out"

sys.path.insert(0, str(HERE))
import formal  # noqa: E402

BUILDS = [
    ("fir.json", "fir.sel", "fir8"),
    ("ss.json", "ss.sel", "ss2"),
    ("learnvec.json", "learnvec.sel", "lms4"),
    ("learn.json", "learn.sel", "gd_learner"),
    ("pll.json", "pll.sel", "pll_loop"),
    ("kelly.json", "kelly.sel", "kelly"),
    ("ewma.json", "ewma.sel", "ewma"),
    ("bhedge.json", "bhedge.sel", "bhedge"),
]

# the honest split, asserted: feedforward datapaths and contractions
# prove; state that can drift (a learner's weights, an integrator, a
# compounding product) or that needs a correlation-carrying invariant
# refuses by name
EXPECT_PROVED = {"fir8", "ewma"}
EXPECT_UNPROVABLE = {"ss2", "lms4", "gd_learner", "pll_loop",
                     "kelly", "bhedge"}


def main():
    statuses = {}
    for sc_name, sel_name, build in BUILDS:
        sidecar = json.loads((EX / sc_name).read_text())
        consts = dict(sidecar.get("constants", {}))
        rep_path = OUT / f"{build}_report.json"
        if rep_path.exists():
            consts.update(json.loads(rep_path.read_text())["solved_constants"])
        elif "solve" in sidecar:
            raise SystemExit(f"{build}: run example_slice.py first (the "
                             "proof wants the shipped constants)")
        r = formal.prove(EX / sel_name, sidecar, consts)
        statuses[build] = r["status"]
        if r["status"] == "proved":
            print(f"PROVED      {build}: {r['claim']} "
                  f"(headroom {r['headroom_bits']} bits)")
        else:
            print(f"unprovable  {build}: {r['why'][:150]}")

    assert {b for b, s in statuses.items() if s == "proved"} == EXPECT_PROVED, statuses
    assert {b for b, s in statuses.items() if s == "unprovable"} == EXPECT_UNPROVABLE, statuses
    print("\nthe boundary is pinned: what proves, proves; what cannot, says why")


if __name__ == "__main__":
    main()
