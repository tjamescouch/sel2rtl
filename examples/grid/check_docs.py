"""Hold these figures in README.md and examples/grid/README.md to the
certified *_reference.json files and the out/*_report.json builds:

  - pjm5's dispatch, its prices and their range; ieee14's price;
  - the line tolls of pjm5q and ieee14c;
  - the multiplier sites of lmp5 and lmp14.

Every other figure in the two files (step counts, worst errors, clock rates,
LUTs, registers) is not checked here.

    python3 sel2rtl/examples/grid/check_docs.py
"""
from __future__ import annotations

import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out"


def _ref(name: str) -> dict:
    return json.loads((HERE / f"{name}_reference.json").read_text())


def _report(name: str) -> dict:
    p = OUT / f"{name}_report.json"
    if not p.exists():
        raise SystemExit(f"missing {p}: run the grid build scripts first")
    return json.loads(p.read_text())


def main() -> None:
    main_md = (ROOT / "README.md").read_text()
    grid_md = (HERE / "README.md").read_text()

    pjm5 = _ref("pjm5")
    pjm5q = _ref("pjm5q")
    ieee14 = _ref("ieee14")
    ieee14c = _ref("ieee14c")

    # 1. Problem statement in maths sits at the top of examples/grid/README.md
    for token in (r"\min_g", r"\mathbf{1}^\top g = D", r"|H g + f_0| \le f",
                  r"0 \le g \le g^{\max}"):
        assert token in grid_md, f"missing math token {token!r} in grid README"

    # 2. pjm5 vs pjm5q 44.52 $/MWh toll attribution
    toll_5q = pjm5q["binding_lines"]["5"] / pjm5q["base_mva"]
    assert f"{toll_5q:.2f}" == "44.52", toll_5q
    assert "pjm5` matches published MATPOWER `44.52" not in main_md, (
        "main README conflates unmodified pjm5 with pjm5q's 44.52 $/MWh toll")
    assert "pjm5q" in main_md and f"{toll_5q:.2f} $/MWh" in main_md, (
        "main README must attribute 44.52 $/MWh to pjm5q")
    lmp5_min = min(pjm5["lmp_usd_per_mwh"])
    lmp5_max = max(pjm5["lmp_usd_per_mwh"])
    assert f"{lmp5_min:.2f}–{lmp5_max:.2f} $/MWh" in main_md, (
        f"main README missing pjm5 LMP range {lmp5_min:.2f}–{lmp5_max:.2f}")

    # 3. Quoted milestone-0 figures in examples/grid/README.md
    disp_str = " / ".join(
        f"{v:.2f}".rstrip("0").rstrip(".") if v in (0.0, 40.0, 170.0)
        else f"{v:.2f}"
        for v in pjm5["dispatch_mw"]
    ) + " MW"
    assert disp_str in grid_md, f"grid README missing pjm5 dispatch {disp_str!r}"

    lmp_str = " / ".join(f"{v:.2f}" for v in pjm5["lmp_usd_per_mwh"]) + " USD/MWh"
    assert lmp_str in grid_md, f"grid README missing pjm5 LMPs {lmp_str!r}"

    lam14 = ieee14["lmp_usd_per_mwh"][0]
    assert f"{lam14:.4f} USD/MWh" in grid_md, f"grid README missing {lam14:.4f}"

    toll_14c = abs(ieee14c["binding_lines"]["0"]) / ieee14c["base_mva"]
    assert f"{toll_5q:.2f} USD/MWh" in grid_md, f"grid README missing {toll_5q:.2f}"
    assert f"{toll_14c:.2f} USD/MWh" in grid_md, f"grid README missing {toll_14c:.2f}"

    # 4. Multiplier-site counts quoted in examples/grid/README.md match reports
    r_lmp5 = _report("lmp5")
    r_lmp14 = _report("lmp14")
    m = re.search(r"(\d+)\s+\(resp\.\s+(\d+)\)\s+multiplier sites", grid_md)
    assert m, "grid README must state '<lmp5> (resp. <lmp14>) multiplier sites'"
    q5, q14 = int(m.group(1)), int(m.group(2))
    assert q5 == r_lmp5["multipliers_or_tables"], (
        f"grid README says {q5} multiplier sites for lmp5, build reports "
        f"{r_lmp5['multipliers_or_tables']}")
    assert q14 == r_lmp14["multipliers_or_tables"], (
        f"grid README says {q14} multiplier sites for lmp14, build reports "
        f"{r_lmp14['multipliers_or_tables']}")

    print(
        f"grid docs verified: math statement present, pjm5 ({lmp_str}) vs "
        f"pjm5q ({toll_5q:.2f} $/MWh toll) distinct, multiplier sites "
        f"{q5}/{q14} match build reports"
    )


if __name__ == "__main__":
    main()
