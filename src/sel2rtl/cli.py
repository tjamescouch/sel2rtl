"""The command line: one program and its sidecar in, checked Verilog out.

    sel2rtl build fir.sel --data fir_data.json --out out --prove

The sidecar is the file of the same name ending .json unless --sidecar
names another. The data file holds the streams the build is checked on,
and whatever a solve reads: a JSON object of lists, or a NumPy .npz.

What a run prints is what it did. A check that could not run is listed as
not checked and never as passed; a proof has three answers, and "unknown"
is not one of the other two.

Exit status: 0 the build was written and every check that ran passed;
1 the build was refused or a check failed; with --strict, 3 when the
build stands but a check did not run or a proof did not prove.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np


def _version(cmd: list) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError:
        return ""
    return (r.stdout or r.stderr).strip().splitlines()[0] if r.returncode == 0 else ""


def load_data(path: pathlib.Path | None) -> dict:
    """Named arrays from a .json object or a .npz file; {} for no file."""
    if path is None:
        return {}
    if path.suffix == ".npz":
        with np.load(path) as z:
            return {k: z[k].tolist() for k in z.files}
    got = json.loads(path.read_text())
    if not isinstance(got, dict):
        raise SystemExit(f"{path}: the data file must be a JSON object of "
                         "named lists")
    return got


def _missing(sidecar: dict, data: dict) -> list:
    from . import slice as sl
    want = [sl._stream_decl(s)[0] for s in sidecar.get("streams", [])]
    return [n for n in want if n not in data]


def _design(src: str, sidecar: dict, consts: dict):
    from . import slice as sl
    d = sl.read_design(src, {**sidecar, "constants": consts})
    if "pipeline" in sidecar:
        d, _ = sl.pipeline_rewrite(d, int(sidecar["pipeline"].get("stages", 2)))
    if "interleave" in sidecar:
        d, _ = sl.interleave_rewrite(d, int(sidecar["interleave"]))
    return d


def _simulate(name: str, out: pathlib.Path, steps: int) -> tuple:
    """(state, line): state is 'passed', 'failed' or 'not checked'."""
    iv = shutil.which("iverilog")
    if iv is None or shutil.which("vvp") is None:
        return "not checked", ("Icarus Verilog is not installed, so the "
                               "Verilog was not simulated")
    c = subprocess.run([iv, "-o", str(out / f"{name}.vvp"),
                        str(out / f"{name}.v"), str(out / f"{name}_tb.v")],
                       capture_output=True, text=True)
    if c.returncode != 0:
        return "failed", "Icarus Verilog did not accept the build:\n" + c.stderr
    r = subprocess.run(["vvp", str(out / f"{name}.vvp")],
                       capture_output=True, text=True)
    lines = r.stdout.splitlines()
    if r.returncode == 0 and any("RTL OK" in ln for ln in lines):
        ver = _version([iv, "-V"]).replace(" (stable)", "")
        return "passed", (f"{ver}: the Verilog and the integer reference "
                          f"agree on every bit of {steps} steps")
    bad = [ln for ln in lines if "MISMATCH" in ln or "RTL FAIL" in ln]
    return "failed", ("the Verilog and the integer reference disagree in "
                      "Icarus Verilog:\n  " + "\n  ".join(bad or lines[-5:]))


def _overflow(sel_path, sidecar, consts) -> tuple:
    from . import formal
    r = formal.prove(sel_path, sidecar, consts)
    s = r["status"]
    if s == "proved":
        return "proved", (f"no overflow: proved for every stream inside the "
                          f"sidecar's bounds, of any length (headroom "
                          f"{r['headroom_bits']} bits)")
    if s == "no-contract":
        return "not checked", ("no overflow: not checked, the sidecar gives "
                               "no formal.bounds for its streams")
    if s == "unknown":
        return "unknown", f"no overflow: unknown. {r['why']}"
    word = "refused" if s == "refused" else "not proved"
    line = f"no overflow: {word}. {r['why']}"
    if r.get("from_reset"):
        line += ("\n  a run from reset that leaves the word was found; it is "
                 "in the report under overflow.from_reset")
    return s, line


def _equivalence(src, sidecar, consts, out) -> tuple:
    from . import equiv, schedule
    d = _design(src, sidecar, consts)
    verilog = (out / f"{d.name}.v").read_text()
    if shutil.which("yosys") is None:
        return "not checked", ("the Verilog is the compiled graph: not "
                               "checked, yosys is not installed"), {}
    if "schedule" in sidecar:
        r = equiv.prove_scheduled(d.name, verilog,
                                  schedule.plan(d, sidecar["schedule"]))
    else:
        r = equiv.prove_emitter(d.name, verilog, d)
    s = r["status"]
    what = "the Verilog is the compiled graph, for every state and input"
    if s == "proved":
        return "proved", f"{what}: proved (yosys and z3)", r
    if s == "FAILED":
        return "failed", f"{what}: FAILED. {r.get('verdict', '')}", r
    if s == "gap":
        return "not checked", f"{what}: not checked. {r.get('why', '')}", r
    if s == "skipped":
        return "not checked", f"{what}: not checked. {r.get('why', '')}", r
    return "unknown", f"{what}: unknown. {r.get('verdict', r.get('why', ''))}", r


def build(args) -> int:
    from . import slice as sl

    sel_path = pathlib.Path(args.program)
    if not sel_path.is_file():
        raise SystemExit(f"{sel_path}: no such program")
    side_path = pathlib.Path(args.sidecar) if args.sidecar \
        else sel_path.with_suffix(".json")
    if not side_path.is_file():
        raise SystemExit(
            f"{side_path}: no sidecar. A build needs one beside the program "
            "(or --sidecar): the function to compile, its streams, the word "
            "format and the error bound. docs/first_build.md walks through "
            "one.")
    sidecar = json.loads(side_path.read_text())
    data_path = pathlib.Path(args.data) if args.data else None
    if data_path is None and "data" in sidecar and isinstance(sidecar["data"], str):
        data_path = side_path.parent / sidecar["data"]
    if data_path is not None and not data_path.is_file():
        raise SystemExit(f"{data_path}: no such data file")
    data = load_data(data_path)
    missing = _missing(sidecar, data)
    if missing:
        raise SystemExit(
            f"the sidecar names the stream(s) {', '.join(missing)} and the "
            f"data {'file ' + str(data_path) if data_path else '(none given)'}"
            " has no such entry: a build is checked on real samples, so "
            "give them with --data")
    out = pathlib.Path(args.out)
    name = sidecar["name"]
    w, f = int(sidecar["format"]["width"]), int(sidecar["format"]["fraction"])

    try:
        rep = sl.build(sel_path, sidecar, out, data)
    except sl.Refuse as e:
        print(f"{name}: REFUSED. {e}")
        return 1

    print(f"{name}: built from {sel_path.name}, Q{w - f}.{f} in a {w}-bit "
          f"word, {rep['steps']} steps")
    for k, v in rep.get("solved_constants", {}).items():
        shown = json.dumps(v)
        print(f"  solved in software and baked in: {k} = "
              f"{shown if len(shown) < 70 else shown[:66] + ' ...'}")
    err = rep.get("max_error_vs_sel")
    if err is not None:
        print(f"  against SEL's own float answer: off by at most {err:.3g} "
              f"(the sidecar allows {rep['error_bound']})")
    print(f"  multipliers or tables: {rep['multipliers_or_tables']}")
    wrote = [f"{name}.v", f"{name}_tb.v", f"{name}_report.json"]
    print(f"  wrote {', '.join(str(out / x) for x in wrote)}")

    states = {}
    states["simulation"], line = _simulate(name, out, rep["steps"])
    print("  " + line)

    if args.prove:
        consts = dict(sidecar.get("constants", {}))
        solved = rep.get("solved_constants", {})
        if any(isinstance(v, dict) for v in solved.values()):
            states["overflow"] = states["equivalence"] = "not checked"
            print("  proofs: not checked, a solved function is baked in and "
                  "the provers read constants only")
        else:
            consts.update(solved)
            states["overflow"], line = _overflow(sel_path, sidecar, consts)
            print("  " + line)
            states["equivalence"], line, _ = _equivalence(
                sel_path.read_text(), sidecar, consts, out)
            print("  " + line)
        rep_path = out / f"{name}_report.json"
        full = json.loads(rep_path.read_text())
        full["checks"] = states
        rep_path.write_text(json.dumps(full, indent=1))

    if "failed" in states.values():
        return 1
    if args.strict and any(s not in ("passed", "proved") for s in states.values()):
        left = [k for k, s in states.items() if s not in ("passed", "proved")]
        print(f"  --strict: {', '.join(left)} did not pass, so this run is "
              "not a full one")
        return 3
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="sel2rtl",
        description="Compile a SEL program to fixed-point Verilog and check it.")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "build", help="compile one program with its sidecar, and check the result",
        description="Compile one program with its sidecar. Writes NAME.v, "
                    "NAME_tb.v and NAME_report.json, and simulates the pair "
                    "in Icarus Verilog when it is installed.")
    b.add_argument("program", help="the .sel file")
    b.add_argument("--sidecar", help="the JSON sidecar (default: the "
                                     "program's name ending .json)")
    b.add_argument("--data", help="the streams to check on, and what a solve "
                                  "reads: a .json object of lists, or a .npz")
    b.add_argument("--out", default="out", help="where to write (default: out)")
    b.add_argument("--prove", action="store_true",
                   help="also try the two proofs: no overflow for every "
                        "stream inside formal.bounds (z3), and the Verilog "
                        "equal to the compiled graph (yosys and z3)")
    b.add_argument("--strict", action="store_true",
                   help="exit 3 when a check did not run or a proof did not "
                        "prove")
    b.set_defaults(run=build)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
