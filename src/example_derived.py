"""The training step DERIVED, not written (THESIS.md T2, first box).

    python3 sel2rtl/src/example_derived.py    # after example_slice.py

Input: an objective and a solver line. Output: the update recurrence,
as a .sel file nobody typed. The claim is checked the strongest way
available: the derived program's build is BIT-IDENTICAL to the
hand-written one's -- the emitted Verilog is equal text (module name
aside) and the integer reference traces are equal on the same stream
-- for both shipped learners:

  - lms4 (learnvec.sel): @[w: [4]] E ((w . x - yt)^2) via sgd(0.025)
  - gd_learner (learn.sel): @[w0: R, w1: R] E ((w0*x0 + w1*x1 - yt)^2)
    via sgd(0.025)

The square's factor 2 folds into the step size exactly (2 * 0.025 =
0.05 in binary), which is why sgd(0.025) reproduces the hand-written
lr = 0.05. The derived source is written to out/ and built like any
file, so SEL referees the derived program itself (T2, third box), and
Icarus holds it bit-exact. A deliberately wrong step size (sgd(0.03))
must NOT match, so the comparison has teeth.
"""
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import slice as sl          # noqa: E402
from sel2rtl import derive               # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _same_verilog(a: str, b: str, name_a: str, name_b: str) -> bool:
    return a.replace(f"module {name_a}(", "module (") == \
           b.replace(f"module {name_b}(", "module (")


def main():
    es = _load("example_slice")
    fin = _load("example_finance")
    OUT.mkdir(exist_ok=True)

    CASES = [
        ("lms4", "learnvec.json",
         "loss = @[w: [4]] E ((w . x - yt)^2)\nloss via sgd(0.025)",
         es.lms_data()),
        ("gd_learner", "learn.json",
         "loss = @[w0: R, w1: R] E ((w0 * x0 + w1 * x1 - yt)^2)\n"
         "loss via sgd(0.025)",
         es.learn_data()),
    ]

    for build, sc_name, selection, data in CASES:
        sidecar = json.loads((EX / sc_name).read_text())
        hand_v = OUT / f"{build}.v"
        if not hand_v.exists():
            raise SystemExit(f"run example_slice.py first ({build}.v "
                             "missing)")
        flat = [s["name"] if isinstance(s, dict) else s
                for s in sidecar["streams"]]
        src = derive.derive_sgd(selection, flat, 601,
                                sidecar["function"])
        dname = f"{build}_d"
        (OUT / f"{dname}.sel").write_text(src)

        dsc = dict(sidecar)
        dsc["name"] = dname
        dsc["constants"] = {}
        dsc["float_check"] = dict(sidecar["float_check"])
        dsc["float_check"]["call"] = \
            f"{sidecar['function']}({', '.join(flat)})"
        rep = sl.build(OUT / f"{dname}.sel", dsc, OUT, data)

        got, want = (OUT / f"{dname}.v").read_text(), hand_v.read_text()
        assert _same_verilog(got, want, dname, build), \
            f"{dname}.v differs from the hand-written {build}.v"

        consts = sidecar.get("constants", {})
        hand_sel = {"lms4": "learnvec.sel",
                    "gd_learner": "learn.sel"}[build]
        d_h = sl.read_function((EX / hand_sel).read_text(),
                               sidecar["function"], sidecar["streams"],
                               consts, 24, 16, build)
        d_d = sl.read_function(src, sidecar["function"],
                               sidecar["streams"], {}, 24, 16, dname)
        sv = sl._flatten_streams(sidecar["streams"], data)
        tr_h = sl.reference_run(d_h, sv)
        tr_d = sl.reference_run(d_d, {k: v for k, v in sv.items()})
        assert tr_h == tr_d, f"{dname}: integer traces differ"
        print(f"{dname}: derived from `{selection.splitlines()[0]}` -> "
              f"Verilog equal to the hand-written {build}.v, integer "
              f"traces identical over 601 steps, max error vs SEL "
              f"{rep['max_error_vs_sel']:.2g}")
        fin.icarus(dname, "RTL OK")

    # the comparison has teeth: a wrong step size must NOT match
    src_bad = derive.derive_sgd(
        "loss = @[w: [4]] E ((w . x - yt)^2)\nloss via sgd(0.03)",
        ["x", "yt"], 601, "learn")
    (OUT / "lms4_bad.sel").write_text(src_bad)
    scb = json.loads((EX / "learnvec.json").read_text())
    scb["name"] = "lms4_bad"
    scb["constants"] = {}
    scb["float_check"] = dict(scb["float_check"])
    scb["float_check"]["call"] = "learn(x, yt)"
    sl.build(OUT / "lms4_bad.sel", scb, OUT, es.lms_data())
    assert not _same_verilog((OUT / "lms4_bad.v").read_text(),
                             (OUT / "lms4.v").read_text(),
                             "lms4_bad", "lms4"), \
        "a wrong step size produced the same Verilog: the check is blind"
    for ext in (".v", ".sel", "_tb.v", "_report.json"):
        (OUT / f"lms4_bad{ext}").unlink(missing_ok=True)
    print("sgd(0.03) does not match, as it must not: the equality "
          "check has teeth")

    # refusals by name: outside the derived subset, nothing is guessed
    for sel_text, needle in [
            ("loss = @[w: [4]] E ((w . x - yt)^3)\nloss via sgd(0.025)",
             "power"),
            ("loss = @[w: R] E ((w * w - yt)^2)\nloss via sgd(0.025)",
             "quadratic in 'w'"),
    ]:
        try:
            derive.derive_sgd(sel_text, ["x", "yt"], 601, "learn")
            raise SystemExit(f"not refused: {sel_text!r}")
        except sl.Refuse as e:
            assert needle in str(e), (needle, str(e))
    print("a cube and a self-product are refused by name")

    print("\nthe update recurrences were derived, not written; the "
          "derived .sel files are the referees' input (T2 boxes 1 "
          "and 3)")


if __name__ == "__main__":
    main()
