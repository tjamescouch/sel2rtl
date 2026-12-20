"""Step 3 formal verification for all four grid builds:
  1. Proves universal no-overflow on dcflow5, dispatch14 ([0, 44] unclamped),
     lmp5 (Q9.15, [0, 100] cap), and lmp14 (Q9.15, [0, 100] cap).
  2. Proves the delayed 2-register dispatch14 design via 2-tick induction
     on the compiled op graph (where 1-tick induction fails).
  3. Falsifiability: a too-tight box and a planted step-size bug BOTH fail
     on dispatch14 (no-delay and 2-tick delayed) and on lmp5/lmp14, and a
     Q4.20 word is too narrow for dcflow5's line flows. Each rejection must
     come with a run from reset that really breaks the contract, printed
     here; z3 giving no answer is a failure of this script, not a rejection.
     (lmp5/lmp14 have no such format: Q8.16 is proved safe below, and Q7.17
     cannot hold the 100 $/MWh cap, which is refused before z3 is asked.)
  4. Non-interference: verifies the 100 $/MWh cap strictly exceeds every
     certified optimal dual across +-100 MW on pjm5q and feasible ieee14c.

    python3 sel2rtl/examples/grid/check_formal.py
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from sel2rtl import formal, slice as sl  # noqa: E402

import gen_dual  # noqa: E402
import reference  # noqa: E402
from cases import CASES  # noqa: E402


def _prove_grid(stem: str, sel_name: str) -> dict:
    sc = json.loads((HERE / f"{stem}.json").read_text())
    return formal.prove(HERE / sel_name, sc, dict(sc["constants"]))


# a limit, not a budget: over 16 random seeds the Q8.16 proofs below took
# 8 to 60 s on an M-series laptop
formal.Z3_TIMEOUT_MS = 300_000


def rejected(what: str, sel_path: pathlib.Path, sc: dict) -> None:
    """The contract must fail, shown by a concrete run from reset."""
    r = formal.prove(sel_path, sc, dict(sc["constants"]))
    assert r["status"] == "unprovable", (what, r)
    run = r.get("from_reset")
    assert run, f"{what}: rejected, but with no run from reset: {r}"
    at = ", ".join(f"{k}={v:g}" for k, v in run["input"].items())
    print(f"REJECTED {what}: {run['breaks']} at step {run['step']} from "
          f"reset ({at}; {run['stream']})")


def check_cap_noninterference() -> None:
    cap = gen_dual.PRICE_CAP
    for cname, lo_mw, hi_mw in [("pjm5q", -100.0, 100.0),
                                ("ieee14c", -100.0, 40.0)]:
        case = CASES[cname]
        base = case.base_mva
        D = float(np.sum(case.load))
        max_lam, max_mu, min_lam = 0.0, 0.0, np.inf
        for dmw in np.linspace(lo_mw, hi_mw, 15):
            sc_case = dataclasses.replace(
                case, name=f"{cname}_{dmw:g}",
                load=case.load * (1.0 + (dmw / base) / D))
            _, _, lmp_pu, bind, _ = reference.solve(sc_case)
            # Bus 0 is slack (PTDF column 0 is identically 0), so lmp[0] == lam
            max_lam = max(max_lam, abs(float(lmp_pu[0])) / base,
                          float(np.max(np.abs(lmp_pu))) / base)
            min_lam = min(min_lam, float(lmp_pu[0]) / base)
            for v in bind.values():
                max_mu = max(max_mu, abs(float(v)) / base)
        assert max_lam < cap - 20.0 and max_mu < cap - 20.0, (
            cname, max_lam, max_mu, cap)
        # the energy price is clamped at 0 from below, so it must stay above
        assert min_lam > 0.0, (cname, min_lam)
        print(f"cap check {cname} ([{lo_mw:g}, +{hi_mw:g}] MW): "
              f"max |lam*, lmp*|={max_lam:.2f}, max |mu*|={max_mu:.2f} $/MWh "
              f"< cap {cap:g}; min lam*={min_lam:.2f} > 0")


def check_two_tick_and_falsifiability() -> None:
    # 1. All 4 shipped grid builds prove overflow-free
    for stem, sel_name in [("flow5", "flow5.sel"),
                           ("dispatch14", "dispatch14.sel"),
                           ("lmp5", "lmp5.sel"),
                           ("lmp14", "lmp14.sel")]:
        r = _prove_grid(stem, sel_name)
        assert r["status"] == "proved", (stem, r)
        print(f"PROVED {r['name']:10s} ({r['induction_ticks']}-tick z3, "
              f"headroom {r['headroom_bits']} bits)")

    # 2. Falsifiability on unclamped no-delay dispatch14:
    #    (a) too-tight box [0, 38] fails (true clearing at +100 MW > 40.9)
    #    (b) planted step-size bug alpha = 10.0 fails [0, 44]
    sc14 = json.loads((HERE / "dispatch14.json").read_text())
    tight14 = {**sc14, "formal": {**sc14["formal"],
                                  "invariant": {"lam": [0.0, 38.0]}}}
    rejected("dispatch14, box [0, 38]", HERE / "dispatch14.sel", tight14)
    rejected("dispatch14, alpha=10", HERE / "dispatch14.sel",
             {**sc14, "constants": {**sc14["constants"], "alpha": 10.0}})

    # 3. Delayed 2-register dispatch14 on compiled op graph:
    #    1-tick induction FAILS (loses g[t-1] = G(lam[t-2]) link),
    #    2-tick induction PROVES [0, 44] x [0, pmax], and rejects both
    #    too-tight [0, 38] and planted alpha = 2.5!
    c14 = CASES["ieee14"]
    pmax_max = float(np.max(c14.gen_pmax))
    delayed_src = (
        "N = 256\n"
        "price(dload, alpha, D0, pmax, c1, c2inv, onesg) = lam\n"
        "  where lam[t: 0..N] = lam[t-1] + alpha * ((D0 + dload[t-1]) - (g[t-1] . onesg))\n"
        "        g[t: 0..N] = pmax - relu(pmax - relu(c2inv * ((lam[t-1] * onesg) - c1)))\n"
        "        lam[0] = 0.0\n"
        "        g[0] = [0.0, 0.0, 0.0, 0.0, 0.0]\n"
    )
    del_consts = {**sc14["constants"], "alpha": 0.5}
    with tempfile.TemporaryDirectory() as td:
        dp = pathlib.Path(td) / "dispatch14_delayed.sel"
        dp.write_text(delayed_src)
        d_del = sl.read_function(delayed_src, "price", ["dload"],
                                 del_consts, 24, 16, "dispatch14_delayed")
        iv_del = {
            "lam": (0, sl._q(44.0, 16)),
            **{f"g__{i}": (0, sl._q(float(c14.gen_pmax[i]), 16))
               for i in range(c14.n_gen)},
        }
        bq = {"dload": (sl._q(-1.0, 16), sl._q(1.0, 16))}
        one, why = formal._z3_step(d_del, bq, iv_del)
        assert one == formal.REFUTED, (one, why)

        del_sc = {
            **sc14,
            "name": "dispatch14_delayed",
            "constants": del_consts,
            "formal": {
                "bounds": {"dload": [-1.0, 1.0]},
                "invariant": {"lam": [0.0, 44.0], "g": [0.0, pmax_max]},
            },
        }
        r_del = formal.prove(dp, del_sc, del_consts)
        assert r_del["status"] == "proved" and r_del["induction_ticks"] == 2, r_del

        # Too-tight box on 2-tick delayed build must fail
        del_tight = {
            **del_sc,
            "formal": {
                "bounds": {"dload": [-1.0, 1.0]},
                "invariant": {"lam": [0.0, 38.0], "g": [0.0, pmax_max]},
            },
        }
        rejected("dispatch14 delayed, box [0, 38]", dp, del_tight)

        # Planted step-size bug alpha = 2.5 on 2-tick delayed build must fail
        rejected("dispatch14 delayed, alpha=2.5", dp,
                 {**del_sc, "constants": {**del_consts, "alpha": 2.5}})
        print("dispatch14 (delayed 2-reg): 1-tick induction fails "
              f"({why['breaks']}), 2-tick PROVES [0, 44]")

    # 4. Falsifiability on the capped congested builds: a too-tight box
    #    [0, 20] and a planted step size beta = 100 (a wire overflows) fail.
    #    Q8.16 does hold them, by 2-tick induction: Q9.15 is a margin here,
    #    not a necessity.
    for stem in ("lmp5", "lmp14"):
        sc_l = json.loads((HERE / f"{stem}.json").read_text())
        sel_p = HERE / f"{stem}.sel"
        tight_l = {
            **sc_l,
            "formal": {
                "bounds": {"dload": [-1.0, 1.0]},
                "invariant": {"lam": [0.0, 20.0], "mup": [0.0, 20.0],
                              "mum": [0.0, 20.0]},
            },
        }
        rejected(f"{stem}, box [0, 20]", sel_p, tight_l)
        rejected(f"{stem}, beta=100", sel_p,
                 {**sc_l, "constants": {**sc_l["constants"], "beta": 100.0}})
        q816 = formal.prove(
            sel_p, {**sc_l, "format": {"width": 24, "fraction": 16}},
            dict(sc_l["constants"]))
        assert q816["status"] == "proved", (stem, q816)
        print(f"PROVED {stem} in Q8.16 too ({q816['induction_ticks']}-tick z3)")

    # 5. A format that is too narrow: dcflow5's flows pass 8 p.u. within
    #    its injection bounds. The bounds and the box are drawn just inside
    #    Q4.20's [-8, 8), so the word itself is what fails.
    sc5 = json.loads((HERE / "flow5.json").read_text())
    rejected("dcflow5 in Q4.20", HERE / "flow5.sel",
             {**sc5, "format": {"width": 24, "fraction": 20},
              "formal": {"bounds": {"inj": [-7.99, 7.99]},
                         "invariant": {"f": [-7.99, 7.99]}}})


def check_timeout_is_unknown() -> None:
    """Out of time is its own answer, on a build that is in fact safe."""
    sc = json.loads((HERE / "lmp5.json").read_text())
    limit, formal.Z3_TIMEOUT_MS = formal.Z3_TIMEOUT_MS, 1
    try:
        r = formal.prove(HERE / "lmp5.sel",
                         {**sc, "format": {"width": 24, "fraction": 16}},
                         dict(sc["constants"]))
    finally:
        formal.Z3_TIMEOUT_MS = limit
    assert r["status"] == "unknown" and "no answer" in r["why"], r
    print(f"lmp5 in Q8.16 with 1 ms for z3: {r['status']} ({r['why']})")


def main() -> None:
    check_timeout_is_unknown()
    check_cap_noninterference()
    check_two_tick_and_falsifiability()
    print("\nall four grid builds proved overflow-free; 2-tick induction and "
          "falsifiability checks pass")


if __name__ == "__main__":
    main()
