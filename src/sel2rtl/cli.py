"""The command line: one program and its sidecar in, checked Verilog out.

    sel2rtl init fir.sel --data fir_data.json     # draft the sidecar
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

With CI or SEL2RTL_REQUIRE_TOOLS set, a tool a run would need and cannot
find stops it before anything is compiled, with exit status 1.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from . import tools


def _show_link(what: str, files: list) -> None:
    from . import link
    url = link.link([pathlib.Path(x).read_text() for x in files])
    if len(url) > link.LONGEST:
        print(f"  no link: {what} make an address of {len(url)} characters, "
              f"more than the {link.LONGEST} a browser can be trusted with")
        return
    print(f"  open {what} in owaveform and press RUN (the sources are in "
          f"the address, after the #, and are not sent anywhere):\n  {url}")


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


def _require(*names: str) -> None:
    """In CI, or with SEL2RTL_REQUIRE_TOOLS set, stop now for a tool that is
    not here. Elsewhere the check that needs it says it was not made."""
    lost = [n for n in names if shutil.which(n) is None]
    if lost and tools.strict():
        raise SystemExit(
            f"ERROR: {', '.join(lost)} not installed, and CI or "
            "SEL2RTL_REQUIRE_TOOLS asks for every check: nothing was built")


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


def _overflow(sel_path, sidecar, consts, data=None) -> tuple:
    from . import formal
    r = formal.prove(sel_path, sidecar, consts, data_example=data)
    s = r["status"]
    if s == "proved":
        given = ""
        if r.get("assumed"):
            given = ", given " + ", ".join(
                f"'{h}' in [{a:g}, {b:g}]"
                for h, (a, b) in sorted(r["assumed"].items())) + (
                " (the sidecar's promise, not proved; it holds on this "
                "build's samples)" if r.get("assumed_checked_on")
                else " (the sidecar's promise, not proved)")
        return "proved", (f"no overflow: proved for every stream inside the "
                          f"sidecar's bounds, of any length{given} (headroom "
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

    _require("iverilog", "vvp", *(["yosys"] if args.prove else []))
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
    series = rep.get("multiplies_in_series")
    print(f"  multipliers or tables: {rep['multipliers_or_tables']}"
          + (f", at most {series} in series in one clock"
             if series and series > 1 else ""))
    if rep.get("series_note"):
        print(f"  note: {rep['series_note']}")
    wrote = [f"{name}.v", f"{name}_tb.v", f"{name}_report.json"]
    if rep.get("traces"):
        wrote.append(rep["traces"])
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
            states["overflow"], line = _overflow(sel_path, sidecar, consts,
                                                 data)
            print("  " + line)
            states["equivalence"], line, _ = _equivalence(
                sel_path.read_text(), sidecar, consts, out)
            print("  " + line)
        rep_path = out / f"{name}_report.json"
        full = json.loads(rep_path.read_text())
        full["checks"] = states
        rep_path.write_text(json.dumps(full, indent=1))

    if args.link:
        _show_link("the module and its testbench",
                   [out / f"{name}.v", out / f"{name}_tb.v"])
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

    _require("iverilog", "vvp")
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
        args.tolerance, args.latency, args.clk, args.rst, args.rst_active_low,
        args.en))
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
    if args.link:
        _show_link(f"{args.top} and the testbench", [*duts, tb])
    (out / f"{name}_golden.json").write_text(json.dumps(
        {"name": name, "width": w, "fraction": f, "steps": steps,
         "reference_max_error_vs_sel": rep["max_error_vs_sel"],
         "ports": ports, **result}, indent=1))
    return code


def _up(x: float) -> float:
    """x rounded up to one significant figure."""
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x))
    return float(f"{math.ceil(x / 10 ** e - 1e-12) * 10 ** e:.12g}")


def _peak(v) -> float:
    a = np.abs(np.asarray(v, dtype=float))
    return float(a.max()) if a.size else 0.0


def _walk(node):
    """Every syntax node under one, itself first."""
    import dataclasses
    if dataclasses.is_dataclass(node):
        yield node
        for fld in dataclasses.fields(node):
            yield from _walk(getattr(node, fld.name))
    elif isinstance(node, (list, tuple)):
        for x in node:
            yield from _walk(x)


def _solve_binding(tree, fn, lost: list):
    """Which solved value each of `lost` is: the selection, among those the
    program solves, that calls `fn` with its unknowns in those places.
    (target, {parameter: "unknown" or "unknown[i]"}) for the selection that
    accounts for most of them, or None."""
    import sel.nodes as N
    best = None
    defs = {st.name: st for st in tree if isinstance(st, N.Def)}
    for st in tree:
        d = defs.get(st.target) if isinstance(st, N.Strategy) else None
        if d is None:
            continue
        unknowns = {b.name for n in _walk(d.body)
                    if isinstance(n, N.Binder) and n.kind in ("argmin", "argmax")
                    for b in n.binds if getattr(b, "name", None)}
        for call in _walk(d.body):
            if not (isinstance(call, N.Call) and isinstance(call.fn, N.Name)
                    and call.fn.id == fn.name and len(call.args) == len(fn.params)):
                continue
            bind = {}
            for prm, arg in zip(fn.params, call.args):
                if prm not in lost:
                    continue
                if isinstance(arg, N.Name) and arg.id in unknowns:
                    bind[prm] = arg.id
                elif (isinstance(arg, N.Index) and isinstance(arg.base, N.Name)
                      and arg.base.id in unknowns and len(arg.args) == 1
                      and isinstance(arg.args[0], N.Num)
                      and arg.args[0].text.isdigit()):
                    bind[prm] = f"{arg.base.id}[{arg.args[0].text}]"
            if bind and (best is None or len(bind) > len(best[1])):
                best = (d.name, bind)
    return best


def init(args) -> int:
    """Draft a sidecar: the streams, the constants, the word and the bound."""
    import sel.nodes as N
    from sel.parser import parse

    from . import slice as sl

    sel_path = pathlib.Path(args.program)
    if not sel_path.is_file():
        raise SystemExit(f"{sel_path}: no such program")
    side_path = pathlib.Path(args.sidecar) if args.sidecar \
        else sel_path.with_suffix(".json")
    if side_path.exists() and not args.force:
        raise SystemExit(f"{side_path} is already there; --force writes over it")
    data_path = pathlib.Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"{data_path}: no such data file")
    data = load_data(data_path)
    src = sel_path.read_text()
    tree = parse(src)
    fns = [st for st in tree if isinstance(st, N.Def) and st.params is not None
           and st.where]
    names = [st.name for st in fns]
    if args.function:
        fn = next((st for st in fns if st.name == args.function), None)
        if fn is None:
            raise SystemExit(f"--function {args.function}: the program's "
                             f"functions with a where are {', '.join(names) or 'none'}")
    elif len(fns) == 1:
        fn = fns[0]
    else:
        raise SystemExit(
            f"{sel_path.name} has {len(fns)} functions with a where"
            + (f" ({', '.join(names)}); name one with --function" if fns else
               "; a build compiles a function whose where holds a recurrence"))

    given = {}
    for item in args.const:
        k, sep, v = item.partition("=")
        try:
            given[k] = float(v)
        except ValueError:
            sep = ""
        if not sep:
            raise SystemExit(f"--const {item}: write NAME=NUMBER")
    streams, consts, lost = [], {}, []
    steps = None
    for prm in fn.params:
        if prm in given:
            consts[prm] = given[prm]
        elif prm in data and np.ndim(data[prm]) == 0:
            consts[prm] = float(data[prm])
        elif prm in data:
            a = np.asarray(data[prm], dtype=float)
            if a.ndim > 2:
                raise SystemExit(f"stream '{prm}' has {a.ndim} axes in "
                                 f"{data_path.name}; a stream is a list of "
                                 "numbers or a list of rows")
            if steps not in (None, len(a)):
                raise SystemExit(f"stream '{prm}' has {len(a)} samples and "
                                 f"another has {steps}")
            steps = len(a)
            streams.append(prm if a.ndim == 1 else {"name": prm, "size": int(a.shape[1])})
        else:
            lost.append(prm)
    solve = None
    if lost:
        found = _solve_binding(tree, fn, lost)
        if found:
            solve = {"target": found[0],
                     "data": [k for k, v in data.items() if np.ndim(v) > 0],
                     "bind": found[1]}
            lost = [q for q in lost if q not in found[1]]
    if lost:
        raise SystemExit(
            f"{fn.name}({', '.join(fn.params)}): nothing says what "
            f"{', '.join(lost)} {'is' if len(lost) == 1 else 'are'}. A "
            f"parameter with samples in {data_path.name} is a stream; one "
            "given there as a single number, or with --const NAME=NUMBER, is "
            "a constant; one that a selection the program solves passes "
            "to the function as its unknown is solved")
    if not streams:
        raise SystemExit(f"{fn.name}: none of its parameters has samples in "
                         f"{data_path.name}, so there is nothing to clock in")
    W = args.width
    if not 4 <= W <= 64:
        raise SystemExit("--width is between 4 and 64 bits")
    name = args.name or fn.name

    call = (f"{fn.name}(" + ", ".join(
        "{" + q + "}" if q in consts or (solve and q in solve["bind"]) else q
        for q in fn.params) + ")")
    rel = os.path.relpath(data_path, side_path.parent)
    base = {"name": name, "function": fn.name, "streams": streams}
    if consts:
        base["constants"] = dict(consts)
    base["data"] = rel

    # a selection is solved once, in a word wide enough not to matter; the
    # formats are then tried with its values as constants
    solved = {}
    if solve:
        import sel
        defined = {st.name for st in tree if isinstance(st, N.Def)}
        prog = sel.Program(src, base_dir=str(sel_path.parent), data={
            **{k: data[k] for k in solve["data"] if k not in defined},
            **{k: v for k, v in consts.items() if k not in defined}})
        with contextlib.redirect_stdout(io.StringIO()):
            wit = prog.run(solve["target"])
        if not (wit.converged or wit.converged is None):
            print(f"{name}: REFUSED. the solve of '{solve['target']}' did "
                  "not converge, so there is no value to bake in")
            return 1
        for prm, expr in solve["bind"].items():
            unk, _, idx = expr.partition("[")
            raw = wit.values[unk]
            if hasattr(raw, "coefficients"):
                solved[prm] = {"type": "function"}
                continue
            v = np.asarray(raw, dtype=float)
            if idx:
                solved[prm] = float(v.ravel()[int(idx.rstrip("]"))])
            else:
                solved[prm] = float(v) if v.ndim == 0 else v.tolist()
        if any(isinstance(v, dict) for v in solved.values()):
            raise SystemExit(f"{name}: '{solve['target']}' solves for a "
                             "function, and this command drafts sidecars "
                             "for solved numbers only")
        consts.update(solved)
        base["constants"] = dict(consts)

    # how large the values get, from a float run of the graph in that word
    try:
        wide = sl.read_function(src, fn.name, streams, consts, 64, 32, name)
    except sl.Refuse as e:
        print(f"{name}: REFUSED. {e}")
        return 1
    stream_vals = sl._flatten_streams(streams, data)
    fl = sl.float_run(wide, stream_vals, steps)
    bounds = {}
    for s in streams:
        nm = s if isinstance(s, str) else s["name"]
        m = _up(_peak(data[nm])) or 1.0
        bounds[nm] = [-m, m]
    peak = max([_peak(v) for v in fl.values()]
               + [_peak(v) for v in consts.values()]
               + [b[1] for b in bounds.values()])
    if not math.isfinite(peak):
        raise SystemExit(f"{name}: the float run of this program on this "
                         "data is not finite, so no word holds it")
    whole = max(0, math.floor(math.log2(peak)) + 1)
    top = W - 1 - whole
    if top < 0:
        raise SystemExit(f"{name}: values reach {peak:.3g}, which needs "
                         f"{whole + 1} bits before any fraction; --width "
                         f"{W} is too narrow")
    returned = fn.body.id if isinstance(fn.body, N.Name) else None
    regs = [n for n, _, _ in wide.regs]
    reg = next((n for n in regs if n == returned or n.startswith(f"{returned}__")), None)
    if reg is None:
        print(f"{name}: REFUSED. '{fn.name}' returns an expression rather than a "
              f"register name ({', '.join(regs)}); add a float_check.register "
              "or return the register directly")
        return 1
    # the widest fraction that holds the data, and up to five narrower: the
    # first whose no-overflow proof goes through for the drafted ranges is
    # the draft; with no proof, one spare bit over what the data reached
    from . import formal
    tried, why, proved = {}, None, None
    for frac in range(top, max(top - 6, -1), -1):
        trial = {**base, "format": {"width": W, "fraction": frac},
                 "float_check": {"call": call, "register": reg,
                                 "max_error": float("inf")},
                 "formal": {"bounds": bounds}}
        with tempfile.TemporaryDirectory() as td, \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                r = sl.build(sel_path, trial, pathlib.Path(td), data)
            except sl.Refuse as e:
                why = str(e)
                continue
            err = max([r["max_error_vs_sel"]] + list(r["max_error_vs_float"].values()))
            if not math.isfinite(err) or err > max(1.0, peak):
                why = f"a value wraps in Q{W - frac}.{frac}"
                continue
            tried[frac] = err
            pr = formal.prove(sel_path, trial, consts)
        if pr["status"] == "proved":
            proved = (frac, pr["headroom_bits"])
            break
        if pr["status"] == "unknown":
            why = pr["why"]
    if not tried:
        print(f"{name}: REFUSED at every format tried in {W} bits. {why}")
        return 1
    if proved:
        frac = proved[0]
    else:
        frac = max(tried) - 1 if max(tried) - 1 in tried else max(tried)
    err = tried[frac]
    lsb = 1.0 / (1 << frac)
    bound = _up(max(2 * err, lsb))
    sidecar = {**base, "format": {"width": W, "fraction": frac},
               "float_check": {"call": call, "register": reg, "max_error": bound},
               "formal": {"bounds": bounds}}
    if solve:
        given_consts = {k: v for k, v in consts.items() if k not in solved}
        sidecar = {k: v for k, v in sidecar.items() if k != "constants"}
        if given_consts:
            sidecar["constants"] = given_consts
        sidecar["solve"] = solve
    side_path.write_text(json.dumps(sidecar, indent=1) + "\n")

    print(f"{side_path}: a sidecar for {fn.name}, drafted from "
          f"{data_path.name} ({steps} steps)")
    shown = [s if isinstance(s, str) else f"{s['name']} ({s['size']} wide)"
             for s in streams]
    print(f"  streams: {', '.join(shown)}")
    given_consts = {k: v for k, v in consts.items() if k not in solved}
    if given_consts:
        print("  constants: " + ", ".join(f"{k} = {v:g}" for k, v in given_consts.items()))
    if solve:
        for k, v in solved.items():
            shown = json.dumps(v)
            print(f"  solved by '{solve['target']}' and baked in: {k} = "
                  f"{solve['bind'][k]} = "
                  f"{shown if len(shown) < 60 else shown[:56] + ' ...'}")
    print(f"  format: Q{W - frac}.{frac} in {W} bits; values reach "
          f"{peak:.3g} on this data and in the ranges below")
    if proved:
        print(f"    it is the finest of {len(tried)} formats tried whose "
              "no-overflow proof goes through for those ranges (headroom "
              f"{proved[1]} bits)")
    else:
        print(f"    no overflow was not proved at any of {len(tried)} formats "
              "tried (a learner's weights and an integrator have no bound to "
              "prove), so this leaves one spare bit over what the data "
              "reached and the check is the run on this data")
    print(f"    it is {err:.3g} from SEL's float answer on this data")
    print(f"  float_check: {call}, register {reg}, max_error {bound:g} "
          "(twice what was measured, rounded up)")
    print("  formal.bounds: " + ", ".join(
        f"{k} in [{lo:g}, {hi:g}]" for k, (lo, hi) in bounds.items())
        + ". This is the range seen in the data, rounded outward; a proof "
          "is about streams inside it, so make it the range the stream "
          "really keeps and run init again")
    if W > 18:
        print(f"  note: a {W}-bit multiply takes {(-(-W // 18)) ** 2} "
              "18x18 blocks on an ECP5; 18 bits or fewer takes one")
    print(f"  next: sel2rtl build {sel_path} --prove")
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
    b.add_argument("--link", action="store_true",
                   help="print an address that opens the module and its "
                        "testbench in owaveform, in a browser")
    b.set_defaults(run=build)
    i = sub.add_parser(
        "init", help="draft a sidecar from a program and its data",
        description="Draft the sidecar for a function whose where holds a "
                    "recurrence: which parameters are streams, the word "
                    "format, the error bound and the stream ranges, each "
                    "from the data file. It is a draft to read and edit.")
    i.add_argument("program", help="the .sel file")
    i.add_argument("--data", required=True,
                   help="samples for every stream: a .json object of lists, "
                        "or a .npz. A parameter given as a single number "
                        "here is a constant")
    i.add_argument("--function", help="the function to compile (needed "
                                      "when the program has several)")
    i.add_argument("--const", action="append", default=[], metavar="NAME=NUMBER",
                   help="a parameter that is a constant")
    i.add_argument("--width", type=int, default=18,
                   help="the word's width in bits (default: 18, one ECP5 "
                        "multiplier)")
    i.add_argument("--name", help="the module's name (default: the function's)")
    i.add_argument("--sidecar", help="where to write (default: the "
                                     "program's name ending .json)")
    i.add_argument("--force", action="store_true",
                   help="write over a sidecar that is already there")
    i.set_defaults(run=init)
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
    g.add_argument("--en", metavar="PORT",
                   help="its clock-enable port, if it has one: the bench "
                        "lowers it on about half the clocks")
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
    g.add_argument("--link", action="store_true",
                   help="print an address that opens the module and the "
                        "testbench in owaveform, in a browser")
    g.set_defaults(run=golden)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
