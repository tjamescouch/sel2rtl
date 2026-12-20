"""Step 3 formal verification for all four grid builds:
  1. Proves universal no-overflow on dcflow5, dispatch14 ([0, 44] unclamped),
     lmp5 (Q9.15, [0, 100] cap), and lmp14 (Q9.15, [0, 100] cap).
  2. Proves the delayed 2-register dispatch14 design via 2-tick induction
     on the compiled op graph (where 1-tick induction fails).
  3. Falsifiability: asserts a too-tight box and a planted step-size bug
     BOTH fail on dispatch14 (no-delay and 2-tick delayed) and on lmp5/lmp14,
     and that Q8.16 (without the Q9.15 range bit) fails on capped lmp5/lmp14.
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


def check_cap_noninterference() -> None:
    cap = gen_dual.PRICE_CAP
    for cname, lo_mw, hi_mw in [("pjm5q", -100.0, 100.0),
                                ("ieee14c", -100.0, 40.0)]:
        case = CASES[cname]
        base = case.base_mva
        D = float(np.sum(case.load))
        max_lam, max_mu = 0.0, 0.0
        for dmw in np.linspace(lo_mw, hi_mw, 15):
            sc_case = dataclasses.replace(
                case, name=f"{cname}_{dmw:g}",
                load=case.load * (1.0 + (dmw / base) / D))
            _, _, lmp_pu, bind, _ = reference.solve(sc_case)
            # Bus 0 is slack (PTDF column 0 is identically 0), so lmp[0] == lam
            max_lam = max(max_lam, abs(float(lmp_pu[0])) / base,
                          float(np.max(np.abs(lmp_pu))) / base)
            for v in bind.values():
                max_mu = max(max_mu, abs(float(v)) / base)
        assert max_lam < cap - 20.0 and max_mu < cap - 20.0, (
            cname, max_lam, max_mu, cap)
        print(f"cap check {cname} ([{lo_mw:g}, +{hi_mw:g}] MW): "
              f"max |lam*, lmp*|={max_lam:.2f}, max |mu*|={max_mu:.2f} $/MWh "
              f"< cap {cap:g}")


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
    rt = formal.prove(HERE / "dispatch14.sel", tight14,
                      dict(sc14["constants"]))
    assert rt["status"] == "unprovable", rt

    bug14_c = {**sc14["constants"], "alpha": 10.0}
    rb = formal.prove(HERE / "dispatch14.sel",
                      {**sc14, "constants": bug14_c}, bug14_c)
    assert rb["status"] == "unprovable", rb
    print("dispatch14 (no-delay): too-tight box [0, 38] and planted "
          "alpha=10.0 bug both rejected by z3")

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
        ok1, _ = formal._z3_step(d_del, bq, iv_del)
        assert not ok1, "1-tick induction unexpectedly closed delayed loop"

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
        assert formal.prove(dp, del_tight, del_consts)["status"] == "unprovable"

        # Planted step-size bug alpha = 2.5 on 2-tick delayed build must fail
        del_bug_c = {**del_consts, "alpha": 2.5}
        assert formal.prove(
            dp, {**del_sc, "constants": del_bug_c}, del_bug_c
        )["status"] == "unprovable"
        print("dispatch14 (delayed 2-reg): 1-tick fails, 2-tick PROVES "
              "[0, 44], and rejects too-tight [0, 38] + planted alpha=2.5")

    # 4. Falsifiability on capped congested builds (lmp5, lmp14):
    #    - Q8.16 (too narrow for intermediate bus-price wires at cap=100) fails
    #    - too-tight box [0, 20] fails
    #    - planted step-size bug beta = 100.0 (intermediate wire overflow) fails
    for stem in ("lmp5", "lmp14"):
        sc_l = json.loads((HERE / f"{stem}.json").read_text())
        sel_p = HERE / f"{stem}.sel"
        q816 = {**sc_l, "format": {"width": 24, "fraction": 16}}
        assert formal.prove(sel_p, q816, dict(sc_l["constants"]))["status"] == "unprovable"

        tight_l = {
            **sc_l,
            "formal": {
                "bounds": {"dload": [-1.0, 1.0]},
                "invariant": {"lam": [0.0, 20.0], "mup": [0.0, 20.0],
                              "mum": [0.0, 20.0]},
            },
        }
        assert formal.prove(sel_p, tight_l, dict(sc_l["constants"]))["status"] == "unprovable"

        bug_l_c = {**sc_l["constants"], "beta": 100.0}
        assert formal.prove(
            sel_p, {**sc_l, "constants": bug_l_c}, bug_l_c
        )["status"] == "unprovable"
        print(f"{stem}: rejects Q8.16 intermediate wrap, too-tight [0, 20] "
              "box, and planted beta=100.0 overflow")


def main() -> None:
    check_cap_noninterference()
    check_two_tick_and_falsifiability()
    print("\nall four grid builds proved overflow-free; 2-tick induction and "
          "falsifiability checks pass")


if __name__ == "__main__":
    main()
