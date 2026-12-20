"""The emitter, proved: emitted Verilog == op graph, for all values.

    python3 sel2rtl/src/example_equiv.py    # after the build drivers

For every sin-free slice build: yosys reads out/<name>.v (its own,
independent interpretation of the Verilog text) and exports the
transition relation to SMT2; equiv.py renders the lowered op graph in
canonical full-width form; z3 proves every register's next state equal
for ALL register states and ALL input values -- no declared bounds,
both sides wrap identically. One step is the whole machine, so the
single-step proof is complete.

The proof must be falsifiable to count: a planted bug (one constant
nudged by one LSB in the Verilog text) must turn the check sat.

pll_loop is the named gap: its sine LUT needs an exact Array encoding
before this proof covers it; it keeps the empirical referees.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
EX = ROOT / "examples" / "slice"
GRID = ROOT / "examples" / "grid"
OUT = ROOT / "out"

sys.path.insert(0, str(HERE))
from sel2rtl import equiv  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402
from sel2rtl import tools  # noqa: E402

# (sidecar, sel, build, format override or None)
BUILDS = [
    ("fir.json", "fir.sel", "fir8", None),
    ("ss.json", "ss.sel", "ss2", None),
    ("learnvec.json", "learnvec.sel", "lms4", None),
    ("learn.json", "learn.sel", "gd_learner", None),
    ("kelly.json", "kelly.sel", "kelly", None),
    ("ewma.json", "ewma.sel", "ewma", None),
    ("bhedge.json", "bhedge.sel", "bhedge", None),
    ("bhedge.json", "bhedge.sel", "bhedge18", (18, 14)),
    ("bhedge_p.json", "bhedge_p.sel", "bhedge_p", None),
    ("learnvec_p.json", "learnvec_p.sel", "lms4_p", None),
    ("fir_p.json", "fir.sel", "fir8_p", None),
    ("bhedge_i2.json", "bhedge.sel", "bhedge_i2", None),
    ("bhedge_i4.json", "bhedge.sel", "bhedge_i4", None),
    ("ratio.json", "ratio.sel", "ratio", None),
    ("root.json", "root.sel", "root", None),
    ("rms4.json", "rms4.sel", "rms4", None),
    ("boxqp.json", "boxqp.sel", "boxqp4", None),
    ("flow5.json", "flow5.sel", "dcflow5", None),
    ("dispatch14.json", "dispatch14.sel", "dispatch14", None),
    ("lmp5.json", "lmp5.sel", "lmp5", None),
    ("lmp14.json", "lmp14.sel", "lmp14", None),
    ("softmax.json", "softmax.sel", "softmax2", None),  # gap: exp LUT
    ("pll.json", "pll.sel", "pll_loop", None),   # expected gap: sin LUT
]


def design_for(sc_name, sel_name, build, fmt):
    base = EX if (EX / sc_name).exists() else GRID
    sidecar = json.loads((base / sc_name).read_text())
    consts = dict(sidecar.get("constants", {}))
    rep = OUT / f"{build}_report.json"
    if rep.exists():
        consts.update(json.loads(rep.read_text())["solved_constants"])
    elif "solve" in sidecar:
        raise SystemExit(f"{build}: run the build drivers first")
    w, f = fmt or (int(sidecar["format"]["width"]),
                   int(sidecar["format"]["fraction"]))
    d = sl.read_function((base / sel_name).read_text(), sidecar["function"],
                         sidecar["streams"], consts, w, f, build)
    if "pipeline" in sidecar:
        d, _ = sl.pipeline_rewrite(d, int(sidecar["pipeline"]["stages"]))
    if "interleave" in sidecar:
        d, _ = sl.interleave_rewrite(d, int(sidecar["interleave"]))
    return d


def main():
    proved = []
    for sc_name, sel_name, build, fmt in BUILDS:
        d = design_for(sc_name, sel_name, build, fmt)
        verilog = (OUT / f"{build}.v").read_text()
        r = equiv.prove_emitter(build, verilog, d)
        if r["status"] == "proved":
            proved.append(build)
            print(f"PROVED  {build}: {r['registers']} registers, {r['claim']}")
        elif r["status"] == "gap":
            assert build in ("pll_loop", "softmax2"), r
            print(f"gap     {build}: {r['why'][:100]}")
        elif r["status"] == "skipped":
            print(f"NOT RUN {build}: {r['why']}")
        else:
            raise SystemExit(f"{build}: {r}")

    # the proof is only as good as its ability to fail: plant a bug
    sc_name, sel_name, build, fmt = BUILDS[0]
    d = design_for(sc_name, sel_name, build, fmt)
    verilog = (OUT / f"{build}.v").read_text()
    m = re.search(r"16'sd(\d+)", verilog)
    bugged = verilog[:m.start()] + f"16'sd{int(m.group(1)) + 1}" + verilog[m.end():]
    r = equiv.prove_emitter(build, bugged, d)
    if tools.proof(r, "FAILED"):
        assert r["verdict"] == "sat", r
        print(f"planted bug (one LSB in one constant of {build}): caught, "
              "as it must be")

    # the reset branch must be checked too (F111): nudge one reset value
    rb = re.search(r"(if \(rst\) begin\n\s*r_\w+ <= 16'sd)(\d+);", verilog)
    bugged = verilog[:rb.start()] + rb.group(1) + str(int(rb.group(2)) + 1) + ";" \
        + verilog[rb.end():]
    r = equiv.prove_emitter(build, bugged, d)
    if tools.proof(r, "FAILED"):
        assert r["verdict"].startswith("sat"), r
        print(f"planted reset bug (one LSB in one reset value of {build}): "
              "caught, as it must be")

    # and the clock edge: yosys's transition relation abstracts it, so
    # the text check must refuse a negedge edit (F111)
    r = equiv.prove_emitter(build, verilog.replace("posedge clk", "negedge clk"), d)
    assert r["status"] == "FAILED" and "clock edge" in r["verdict"], r
    print(f"planted edge bug (negedge clk in {build}): caught, as it must be")

    assert tools.UNCHECKED or len(proved) == len(BUILDS) - 2, proved
    tools.closing(f"the emitter is proved on {len(proved)} builds, "
                  "for all register states and inputs; pll_loop and softmax2 "
                  "are the named gaps (sine and exp LUTs)")


if __name__ == "__main__":
    main()
