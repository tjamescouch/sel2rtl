"""Step 5 verification: DC-OPF dual-ascent updates derived, not hand-written.

For all three dual-ascent grid builds (`dispatch14`, `lmp5`, `lmp14`),
`sel2rtl.derive` takes ONLY the primal optimization problem --

    opf = @[g: [5]] E (c2 . (g^2) + c1 . g)
            st g >= 0.0, g <= pmax,
               g . onesg = D0 + dload[,
               abs((Hm g) + (f0 + (f0 * (dload * Dinv)))) <= fmax]
    opf via dual_ascent(alpha[, beta]) [cap 100.0]

with primal constants (`c2`, `c1`, `pmax`, `onesg`, `D0`, and `Hm`, `f0`,
`fmax`, `Dinv` on congested cases -- NO `c2inv` and NO `Ht` supplied!) --
symbolically inverts KKT stationarity, transposes `Hm`, projects duals,
and emits a standalone `.sel` recurrence. The two congested cases are also
told that the energy price stays above 0 (check_formal.py measures it).

Asserted in CI:
  1. Emitted Verilog is character-for-character equal (modulo module name)
     to the hand-rendered `out/{dispatch14,lmp5,lmp14}.v`.
  2. Integer traces match bit-for-bit on every register at every tick, and
     Icarus Verilog passes bit-exact on each derived build.
  3. Equivalent two-inequality spelling (`flow <= fmax, -(flow) <= fmax`)
     produces the exact same Verilog as `abs(flow) <= fmax`.
  4. A wrong step size (`alpha` or `beta`) compiles to different Verilog
     and a different integer trace (the check has teeth).
  5. Unsupported or ill-posed primal problems (linear-only `pjm5` with
     zero quadratic curvature, coupled off-diagonal Hessian, missing
     equality, wrong step-size arity, negative line limit, unmatched
     one-sided flow inequality) refuse by name.

    python3 sel2rtl/examples/grid/check_derived.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from sel2rtl import derive, slice as sl, tools  # noqa: E402

import gen_dual  # noqa: E402
import run_lmp  # noqa: E402
from cases import CASES  # noqa: E402


def _same_verilog(a: str, b: str, name_a: str, name_b: str) -> bool:
    return (a.replace(f"module {name_a}(", "module (")
            == b.replace(f"module {name_b}(", "module ("))


def _primal_dispatch(case_name: str, alpha: float) -> tuple[str, dict, list[float]]:
    case = CASES[case_name]
    base = case.base_mva
    _, n_steps = gen_dual.DISPATCH_SPECS[case_name]
    ng = case.n_gen
    sel_text = (
        f"opf = @[g: [{ng}]] E (c2 . (g^2) + c1 . g) "
        f"st g >= 0.0, g <= pmax, g . onesg = D0 + dload\n"
        f"opf via dual_ascent({alpha!r})"
    )
    primal_consts = {
        "D0": gen_dual._f(np.sum(case.load)),
        "pmax": [gen_dual._f(v) for v in case.gen_pmax],
        "c1": [gen_dual._f(v) for v in case.gen_c1 / base],
        "c2": [gen_dual._f(v) for v in case.gen_c2 / base],
        "onesg": [1.0] * ng,
    }
    dload = [0.0] * 128 + [30.0 / base] * (n_steps - 129) + [0.0]
    return sel_text, primal_consts, dload


def _primal_lmp(case_name: str, alpha: float, beta: float,
                cap: float, two_ineq: bool = False) -> tuple[str, dict, list[float]]:
    case = CASES[case_name]
    base = case.base_mva
    _, n_steps = gen_dual.LMP_SPECS[case_name]
    rcfg = run_lmp.RUN_CFG[case_name]
    ptdf = case.ptdf()
    Cg = case.gen_map()
    rows = [k for k in range(case.n_line) if np.isfinite(case.line_limit[k])]
    H = (ptdf @ Cg)[rows]
    f0 = ptdf[rows] @ (-case.load)
    D = gen_dual._f(np.sum(case.load))
    ng = case.n_gen
    flow_ast = "(Hm g) + (f0 + (f0 * (dload * Dinv)))"
    if two_ineq:
        lim_clause = f"{flow_ast} <= fmax, -({flow_ast}) <= fmax"
    else:
        lim_clause = f"abs({flow_ast}) <= fmax"
    sel_text = (
        f"opf = @[g: [{ng}]] E (c2 . (g^2) + c1 . g) "
        f"st g >= 0.0, g <= pmax, g . onesg = D0 + dload, {lim_clause}\n"
        f"opf via dual_ascent({alpha!r}, {beta!r}) cap {cap!r}"
    )
    primal_consts = {
        "D0": D,
        "Dinv": gen_dual._f(1.0 / float(np.sum(case.load))),
        "pmax": [gen_dual._f(v) for v in case.gen_pmax],
        "c1": [gen_dual._f(v) for v in case.gen_c1 / base],
        "c2": [gen_dual._f(v) for v in case.gen_c2 / base],
        "onesg": [1.0] * ng,
        "fmax": [gen_dual._f(v) for v in case.line_limit[rows]],
        "f0": [gen_dual._f(v) for v in f0],
        "Hm": [[gen_dual._f(v) for v in r_] for r_ in H],
    }
    step_at = rcfg["step_at"] if rcfg["step_at"] is not None else n_steps
    dload = ([0.0] * step_at
             + [rcfg["step_mw"] / base] * (n_steps - 1 - step_at)
             + [0.0])
    return sel_text, primal_consts, dload


def _verify_one(build: str, sc_path: pathlib.Path, hand_sel_path: pathlib.Path,
                selection: str, primal_consts: dict, dload: list[float],
                wrong_selection: str, td: pathlib.Path,
                floor: float | None = None) -> None:
    sidecar = json.loads(sc_path.read_text())
    hand_v_path = OUT / f"{build}.v"
    if not hand_v_path.exists():
        raise SystemExit(f"missing {hand_v_path}: run grid build scripts first")
    hand_v = hand_v_path.read_text()
    w = int(sidecar["format"]["width"])
    f = int(sidecar["format"]["fraction"])
    fn = sidecar["function"]

    dname = f"{build}_d"
    derived_src = derive.derive_sgd(
        selection, ["dload"], len(dload), fn, constants=primal_consts,
        price_floor=floor
    )
    dsel = td / f"{dname}.sel"
    dsel.write_text(derived_src)

    dsc = {
        "name": dname,
        "function": fn,
        "streams": ["dload"],
        "constants": {},
        "format": sidecar["format"],
        "float_check": {
            "call": f"{fn}(dload)",
            "register": sidecar["float_check"]["register"],
            "max_error": sidecar["float_check"]["max_error"],
        },
    }
    rep = sl.build(dsel, dsc, td, {"dload": dload})
    got_v = (td / f"{dname}.v").read_text()
    assert _same_verilog(got_v, hand_v, dname, build), (
        f"{dname}.v differs from hand-written {build}.v")

    d_hand = sl.read_function(
        hand_sel_path.read_text(), fn, ["dload"],
        sidecar["constants"], w, f, build)
    d_der = sl.read_function(derived_src, fn, ["dload"], {}, w, f, dname)
    tr_hand = sl.reference_run(d_hand, {"dload": dload})
    tr_der = sl.reference_run(d_der, {"dload": dload})
    assert tr_der == tr_hand, f"{dname}: integer traces differ from {build}"
    tools.icarus(dname, td)

    # Wrong step size must NOT match Verilog or integer trace
    bname = f"{build}_bad"
    bad_src = derive.derive_sgd(
        wrong_selection, ["dload"], len(dload), fn, constants=primal_consts,
        price_floor=floor
    )
    bsel = td / f"{bname}.sel"
    bsel.write_text(bad_src)
    bsc = {**dsc, "name": bname}
    sl.build(bsel, bsc, td, {"dload": dload})
    bad_v = (td / f"{bname}.v").read_text()
    assert not _same_verilog(bad_v, hand_v, bname, build), (
        f"{bname}: wrong step size produced identical Verilog")
    d_bad = sl.read_function(bad_src, fn, ["dload"], {}, w, f, bname)
    tr_bad = sl.reference_run(d_bad, {"dload": dload})
    assert tr_bad != tr_hand, f"{bname}: wrong step size produced identical trace"

    print(f"{dname:13s} == {build:10s}: Verilog & {len(dload)}-step integer "
          f"traces bit-identical across {len(tr_der)} register(s) "
          f"(err vs SEL {rep['max_error_vs_sel']:.2g}); wrong step rejected")


def check_refusals(primal_5q: dict) -> None:
    probes = [
        ("pure linear cost (unmodified pjm5, c2 = 0)",
         "opf = @[g: [5]] E (c1 . g) st g >= 0.0, g <= pmax, g . onesg = D0 + dload\n"
         "opf via dual_ascent(0.25)",
         primal_5q, "quadratic"),
        ("non-positive curvature",
         "opf = @[g: [5]] E (badc2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, g . onesg = D0 + dload\n"
         "opf via dual_ascent(0.25)",
         {**primal_5q, "badc2": [1.0, 0.0, 1.0, 1.0, 1.0]}, "strictly positive"),
        ("off-diagonal coupled Hessian",
         "opf = @[g: [2]] E (0.5 * (g . (P g))) st g >= 0.0, g <= [1.0, 1.0], g . [1.0, 1.0] = 0.5 + dload\n"
         "opf via dual_ascent(0.25)",
         {"P": [[2.0, 0.5], [0.5, 2.0]]}, "off-diagonal"),
        ("missing balance equality",
         "opf = @[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax\n"
         "opf via dual_ascent(0.25)",
         primal_5q, "equality"),
        ("1 step size when line limits exist",
         "opf = @[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, "
         "g . onesg = D0 + dload, abs((Hm g) + f0) <= fmax\n"
         "opf via dual_ascent(0.25) cap 100.0",
         primal_5q, "two step sizes"),
        ("2 step sizes without line limits",
         "opf = @[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, g . onesg = D0 + dload\n"
         "opf via dual_ascent(0.25, 3.25)",
         primal_5q, "one step size"),
        ("one-sided unmatched flow inequality",
         "opf = @[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, "
         "g . onesg = D0 + dload, (Hm g) + f0 <= fmax\n"
         "opf via dual_ascent(0.25, 3.25) cap 100.0",
         primal_5q, "two-sided"),
        ("negative line limit",
         "opf = @[g: [5]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, "
         "g . onesg = D0 + dload, abs((Hm g) + f0) <= badf\n"
         "opf via dual_ascent(0.25, 3.25) cap 100.0",
         {**primal_5q, "badf": [4.0, -1.0]}, "negative"),
    ]
    for label, sel_bad, c_bad, needle in probes:
        try:
            derive.derive_sgd(sel_bad, ["dload"], 10, "f", constants=c_bad)
            raise SystemExit(f"not refused ({label}): {sel_bad!r}")
        except sl.Refuse as e:
            assert needle in str(e), (label, needle, str(e))
    print(f"refusals verified: {len(probes)} ill-posed / out-of-scope primal "
          "problems refused by name")


def check_negative_price() -> None:
    """The price of an equality can be negative: generators that gain by
    running must be held back. A cap may not push that price up to zero."""
    c = {"c2": [1.0, 2.0], "c1": [-5.0, -4.0], "pmax": [1.0, 1.0],
         "ones": [1.0, 1.0], "D0": 1.2}
    sel = ("opf = @[g: [2]] E (c2 . (g^2) + c1 . g) st g >= 0.0, g <= pmax, "
           "g . ones = D0 + dload\nopf via dual_ascent(0.5) cap {}")

    def price(cap, **kw):
        src = derive.derive_sgd(sel.format(cap), ["dload"], 200, "f",
                                constants=c, **kw)
        d = sl.read_function(src, "f", ["dload"], {}, 24, 16, "p")
        return sl.reference_run(d, {"dload": [0.0] * 200})["lam"][-1] / (1 << 16)

    lam = price(20.0)
    g = [min(max((lam - c1) / (2 * c2), 0.0), 1.0)
         for c1, c2 in zip(c["c1"], c["c2"])]
    assert abs(lam + 46 / 15) < 1e-3 and abs(sum(g) - c["D0"]) < 1e-3, (lam, g)
    assert price(2.0) == -2.0                       # the cap holds below zero
    assert abs(price(20.0, init={"lam": -19.0}) - lam) < 1e-3
    for low in (-21.0, 20.0):
        try:
            derive.derive_sgd(sel.format(20.0), ["dload"], 200, "f",
                              constants=c, price_floor=low)
            raise SystemExit(f"not refused: price_floor={low}")
        except sl.Refuse as e:
            assert "price_floor" in str(e)
    print(f"negative price: {lam:.3f} balances the load under a cap of 20")


def main() -> None:
    check_negative_price()
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)

        # 1. dispatch14 (uncongested equality + box bounds)
        sel14, pc14, dl14 = _primal_dispatch("ieee14", gen_dual.DISPATCH_ALPHA)
        sel14_bad, _, _ = _primal_dispatch("ieee14", 0.75)
        _verify_one("dispatch14", HERE / "dispatch14.json",
                    HERE / "dispatch14.sel", sel14, pc14, dl14, sel14_bad, td)

        # 2. lmp5 (pjm5q: equality + box bounds + two-sided line limits)
        cfg5 = gen_dual.LMP_CFG["pjm5q"]
        sel5, pc5, dl5 = _primal_lmp(
            "pjm5q", cfg5["alpha"], cfg5["beta"], gen_dual.PRICE_CAP)
        sel5_bad, _, _ = _primal_lmp(
            "pjm5q", cfg5["alpha"], 2.5, gen_dual.PRICE_CAP)
        _verify_one("lmp5", HERE / "lmp5.json", HERE / "lmp5.sel",
                    sel5, pc5, dl5, sel5_bad, td, floor=0.0)

        # Verify two-inequality spelling `flow <= fmax, -(flow) <= fmax`
        # emits identical Verilog to `abs(flow) <= fmax`
        sel5_pair, _, _ = _primal_lmp(
            "pjm5q", cfg5["alpha"], cfg5["beta"], gen_dual.PRICE_CAP,
            two_ineq=True)
        src_pair = derive.derive_sgd(
            sel5_pair, ["dload"], len(dl5), "lmp5", constants=pc5,
            price_floor=0.0)
        d_pair = sl.read_function(src_pair, "lmp5", ["dload"], {}, 24, 15, "lmp5_pair")
        assert _same_verilog(sl.emit_verilog(d_pair),
                             (OUT / "lmp5.v").read_text(), "lmp5_pair", "lmp5")

        # 3. lmp14 (ieee14c: equality + box bounds + imposed line 1-2 limit)
        cfg14c = gen_dual.LMP_CFG["ieee14c"]
        sel14c, pc14c, dl14c = _primal_lmp(
            "ieee14c", cfg14c["alpha"], cfg14c["beta"], gen_dual.PRICE_CAP)
        sel14c_bad, _, _ = _primal_lmp(
            "ieee14c", 0.375, cfg14c["beta"], gen_dual.PRICE_CAP)
        _verify_one("lmp14", HERE / "lmp14.json", HERE / "lmp14.sel",
                    sel14c, pc14c, dl14c, sel14c_bad, td, floor=0.0)

        # 4. Named refusals
        check_refusals(pc5)

    tools.closing("all three dual-ascent grid builds derived bit-identically "
                  "from the stated primal DC-OPF problem; wrong step sizes "
                  "fail")


if __name__ == "__main__":
    main()
