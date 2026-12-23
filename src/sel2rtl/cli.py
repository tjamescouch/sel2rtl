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


def _inputs(args) -> tuple:
    """The program's path, its sidecar and its data, or a plain exit."""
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
    return sel_path, sidecar, data


def build(args) -> int:
    from . import slice as sl

    sel_path, sidecar, data = _inputs(args)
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


def _hex(v: int, w: int) -> str:
    return format(v & ((1 << w) - 1), f"0{-(-w // 4)}x")


def golden(args) -> int:
    """Hold a module written elsewhere to the program's answer."""
    from . import slice as sl

    sel_path, sidecar, data = _inputs(args)
    out = pathlib.Path(args.out)
    name = sidecar["name"]
    w, f = int(sidecar["format"]["width"]), int(sidecar["format"]["fraction"])
    duts = [pathlib.Path(x) for x in args.dut]
    for x in duts:
        if not x.is_file():
            raise SystemExit(f"{x}: no such Verilog file")
    if "schedule" in sidecar:
        raise SystemExit(
            f"{name}: its sidecar has a schedule, so a step takes many "
            "clocks; this command checks modules that take one step a clock")
    if args.tolerance < 0 or args.latency < 0:
        raise SystemExit("--tolerance and --latency count up from 0")

    try:
        rep = sl.build(sel_path, sidecar, out, data)
    except sl.Refuse as e:
        print(f"{name}: REFUSED. {e}\n  with no reference there is nothing to "
              "hold the module to")
        return 1
    consts = dict(sidecar.get("constants", {}))
    solved = rep.get("solved_constants", {})
    if any(isinstance(v, dict) for v in solved.values()):
        raise SystemExit(f"{name}: a solved function is baked into this "
                         "build, and the reference is replayed from "
                         "constants only")
    consts.update(solved)
    d = _design(sel_path.read_text(), sidecar, consts)
    stream_vals = sl._flatten_streams(sidecar.get("streams", []), data)
    steps = rep["steps"]
    trace = sl.reference_run(d, stream_vals, steps)
    if args.latency >= steps:
        raise SystemExit(f"--latency {args.latency} leaves none of the "
                         f"{steps} steps to compare")

    regs = list(trace)
    if args.check == "all":
        checked = regs
    elif args.check:
        checked = [x.strip() for x in args.check.split(",")]
    else:
        checked = [sidecar["float_check"]["register"]]
    for n in checked:
        if n not in trace:
            raise SystemExit(f"--check {n}: the program has no such register; "
                             f"it has {', '.join(regs)}")
    ports = {s: f"in_{s}" for s in d.streams}
    ports.update({n: f"r_{n}" for n in checked})
    for item in args.port:
        k, sep, v = item.partition("=")
        if not sep or k not in ports:
            raise SystemExit(f"--port {item}: write NAME=PORT, where NAME is "
                             f"one of {', '.join(ports)}")
        ports[k] = v

    tb = out / f"{name}_golden_tb.v"
    tb.write_text(sl.emit_golden_tb(
        d, trace, stream_vals, steps, args.top, ports, checked,
        args.tolerance, args.latency, args.clk, args.rst, args.rst_active_low))
    wrote = [tb]
    for s in d.streams:
        hp = out / f"{name}_in_{s}.hex"
        hp.write_text("".join(_hex(sl._q(x, f), w) + "\n" for x in stream_vals[s]))
        wrote.append(hp)
    for n in checked:
        hp = out / f"{name}_want_{n}.hex"
        hp.write_text("".join(_hex(v, w) + "\n" for v in trace[n]))
        wrote.append(hp)

    lsb = 1.0 / (1 << f)
    print(f"{name}: the reference is {sel_path.name} in Q{w - f}.{f}, "
          f"{steps} steps; it is within {rep['max_error_vs_sel']:.3g} of "
          "SEL's own float answer")
    print(f"  wrote {', '.join(str(x) for x in wrote)}")
    print(f"  {args.top} must give {', '.join(checked)} within "
          f"{args.tolerance} LSB ({args.tolerance * lsb:.3g}), "
          f"{args.latency} clock(s) late")

    iv = shutil.which("iverilog")
    result = {"top": args.top, "checked": checked, "tolerance_lsb": args.tolerance,
              "latency": args.latency, "state": "not checked"}
    code = 0
    if iv is None or shutil.which("vvp") is None:
        print("  not checked: Icarus Verilog is not installed. The testbench "
              "and the .hex vectors run in any Verilog simulator")
        if args.strict:
            code = 3
    else:
        vvp = out / f"{name}_golden.vvp"
        c = subprocess.run([iv, "-o", str(vvp), *map(str, duts), str(tb)],
                           capture_output=True, text=True)
        if c.returncode != 0:
            result["state"] = "failed"
            print(f"  {args.top}: Icarus Verilog did not accept it against "
                  "this testbench (a port name, a width, or the module "
                  "itself):\n" + c.stderr.rstrip())
            code = 1
        else:
            r = subprocess.run(["vvp", str(vvp)], capture_output=True, text=True)
            lines = r.stdout.splitlines()
            ver = _version([iv, "-V"]).replace(" (stable)", "")
            ok = [ln for ln in lines if ln.startswith("GOLDEN OK")]
            bad = [ln for ln in lines if ln.startswith("GOLDEN FAIL")]
            if ok and r.returncode == 0:
                worst = int(ok[0].split("worst difference ")[1].split()[0])
                result.update(state="passed", worst_lsb=worst)
                print(f"  {ver}: {args.top} agrees on all "
                      f"{steps - args.latency} steps; worst difference "
                      f"{worst} LSB ({worst * lsb:.3g})")
            else:
                result["state"] = "failed"
                if bad:
                    result["worst_lsb"] = int(
                        bad[0].split("worst difference ")[1].split()[0])
                print(f"  {ver}: {args.top} does NOT agree. "
                      + (bad[0][len('GOLDEN FAIL: '):] if bad
                         else "the run ended with no verdict"))
                for ln in lines:
                    if ln.startswith("MISMATCH"):
                        print("    " + ln)
                code = 1
    (out / f"{name}_golden.json").write_text(json.dumps(
        {"name": name, "width": w, "fraction": f, "steps": steps,
         "reference_max_error_vs_sel": rep["max_error_vs_sel"],
         "ports": ports, **result}, indent=1))
    return code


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
    g = sub.add_parser(
        "golden", help="hold a module written elsewhere to the program's answer",
        description="Build the program as the reference, then run a module "
                    "written elsewhere on the same samples and compare its "
                    "outputs with the reference, word for word. Writes "
                    "NAME_golden_tb.v and the samples and expected words as "
                    ".hex files for any other bench.")
    g.add_argument("program", help="the .sel file that is the specification")
    g.add_argument("--dut", nargs="+", required=True, metavar="FILE",
                   help="the Verilog file(s) of the module to check")
    g.add_argument("--top", required=True, help="the module's name")
    g.add_argument("--port", action="append", default=[], metavar="NAME=PORT",
                   help="the module's port for a stream or a checked "
                        "register (default: in_NAME for a stream, r_NAME "
                        "for a register, as sel2rtl writes them)")
    g.add_argument("--clk", default="clk", help="its clock port (default: clk)")
    g.add_argument("--rst", default="rst",
                   help="its synchronous reset port (default: rst)")
    g.add_argument("--rst-active-low", action="store_true",
                   help="the reset is asserted low")
    g.add_argument("--check", help="the registers to compare, with commas, "
                                   "or 'all' (default: the sidecar's "
                                   "float_check.register)")
    g.add_argument("--tolerance", type=int, default=0, metavar="LSB",
                   help="how many LSB an output may differ by (default: 0, "
                        "bit-exact)")
    g.add_argument("--latency", type=int, default=0, metavar="CLOCKS",
                   help="how many clocks later than the reference the "
                        "module answers (default: 0)")
    g.add_argument("--sidecar", help="the JSON sidecar (default: the "
                                     "program's name ending .json)")
    g.add_argument("--data", help="the samples: a .json object of lists, or a .npz")
    g.add_argument("--out", default="out", help="where to write (default: out)")
    g.add_argument("--strict", action="store_true",
                   help="exit 3 when the comparison could not run")
    g.set_defaults(run=golden)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
