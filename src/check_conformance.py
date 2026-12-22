"""sel's conformance suite, run by sel2rtl.

sel publishes conformance/suite.json: small programs, each with what must be
true of it. sel2rtl compiles a subset of sel to fixed-point Verilog, so most
of that file is outside what it builds. What it owes every case is this:

  - a value the suite expects either BUILDS, and then the Verilog's answer is
    within tolerance of the suite's (and bit-exact against the integer
    reference in Icarus), or is REFUSED, by slice.Refuse or by sel's own
    error. Nothing else: no other exception, no build with a wrong answer;
  - what the suite says is refused is refused here too;
  - what the suite says does not parse does not parse (sel2rtl reads programs
    through sel's parser, so this one holds by construction and is checked).

Which values build and which are refused is written down in
src/conformance_expected.json. A value that used to build and is now refused,
or the reverse, fails this check until that file is rewritten, so a change in
what sel2rtl covers is seen in review:

    python3 sel2rtl/src/check_conformance.py            check
    python3 sel2rtl/src/check_conformance.py --write    rewrite the file
    python3 sel2rtl/src/check_conformance.py --filter root/

Fixed point is not float64. A build is held to the suite's tolerance or to
ERROR (1e-2), whichever is looser: exp, log and sin are tables here, and the corpus check holds its builds to the same order.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import multiprocessing
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sel  # noqa: E402
from sel.lexer import LexError  # noqa: E402
from sel.parser import ParseError, parse  # noqa: E402
from sel.printer import to_ascii  # noqa: E402
from sel import nodes as N  # noqa: E402

SEL_ROOT = pathlib.Path(sel.__file__).resolve().parent.parent.parent
SUITE = SEL_ROOT / "conformance" / "suite.json"
EXPECTED = HERE / "conformance_expected.json"

WIDTH, FRACTION = 48, 24
ERROR = 1e-2


def _selections(stmts) -> dict:
    """Each top-level selection by name: its unknowns' names, or None when
    they cannot be read off the binder (module parameters)."""
    out = {}
    for st in stmts:
        if not (isinstance(st, N.Def) and st.params is None and st.index is None):
            continue
        b = st.body
        if isinstance(b, N.Binder) and b.kind in ("argmin", "argmax"):
            names = [getattr(v, "name", None) for v in b.binds]
            out[st.name] = None if (not names or None in names) else names
    return out


def _renamed(e, names: dict):
    """The expression with each selection's name replaced by its unknown's:
    slice binds a solved unknown under its own name, so `mid = g(0.5)` is
    built as `u(0.5)`."""
    if isinstance(e, N.Name):
        return N.Name(names[e.id]) if e.id in names else e
    if isinstance(e, tuple):
        return tuple(_renamed(x, names) for x in e)
    if dataclasses.is_dataclass(e) and not isinstance(e, type):
        return dataclasses.replace(e, **{f.name: _renamed(getattr(e, f.name), names)
                                         for f in dataclasses.fields(e)})
    return e


def _mentions(e, name: str) -> bool:
    if isinstance(e, N.Name):
        return e.id == name
    if isinstance(e, tuple):
        return any(_mentions(x, name) for x in e)
    if dataclasses.is_dataclass(e) and not isinstance(e, type):
        return any(_mentions(getattr(e, f.name), name) for f in dataclasses.fields(e))
    return False


def _icarus(out_dir: pathlib.Path, name: str, steps: int) -> list:
    vvp = out_dir / f"{name}.vvp"
    subprocess.run(["iverilog", "-g2005-sv", "-o", str(vvp), str(out_dir / f"{name}.v"),
                    str(out_dir / f"{name}_tb.v")], check=True, capture_output=True, text=True)
    res = subprocess.run(["vvp", str(vvp)], check=True, capture_output=True, text=True)
    if f"RTL OK: {steps} steps bit-exact" not in res.stdout:
        raise AssertionError(f"Icarus did not report bit-exact: {res.stdout[-300:]}")
    # The outputs at the first clock, in order: the testbench's expected
    # words, which Icarus has just found the hardware to match bit for bit.
    tb = (out_dir / f"{name}_tb.v").read_text()
    words = re.findall(r"^\s*e_\w+\[0\] = (-?)\d+'sd(\d+);", tb, flags=re.M)
    return [(-int(n) if sign else int(n)) / (1 << FRACTION) for sign, n in words]


def _words(msg: str) -> str:
    """The start of a refusal, without the numbers and names that vary."""
    return " ".join(str(msg).split())[:70]


def run_value(case: dict, check: dict, out_dir: pathlib.Path) -> tuple[str, str]:
    """One expected value: ('builds', '') or ('refused', why) or ('wrong', why)."""
    from sel2rtl import slice as sl
    name = check["name"]
    src = case["source"]
    sels = _selections(parse(src))
    stmts = parse(src)
    refused_names = {c["name"] for c in case["checks"] if c["kind"] == "refused"}
    # every selection is solved first, except those the suite says are
    # refused; one of those is solved only when it is the one asked for
    targets = [s for s in sels if s not in refused_names or s == name]
    one = {s: u[0] for s, u in sels.items() if u is not None and len(u) == 1}
    if name in sels:
        if name not in one:
            return "refused", "a selection's value needs exactly one named unknown"
        expr, targets = one[name], [name]
    else:
        plain = [st for st in stmts if isinstance(st, N.Def) and st.name == name
                 and st.params is None and st.index is None and not st.where]
        read = [s for s in sels if plain and _mentions(plain[0].body, s)]
        if read and all(s in one for s in read):
            expr, targets = to_ascii(_renamed(plain[0].body, one)), read
        else:
            expr = name
    # slice binds each solved unknown under its own name, so two selections
    # solved for one build must not both call their unknown x
    unknowns = [u for s in targets for u in (sels[s] or [])]
    if len(set(unknowns)) != len(unknowns):
        return "refused", "two selections solved for one build share an unknown's name"
    tol = max(float(check["atol"]), ERROR)
    build = "conf_" + case["id"].replace("/", "_").replace("-", "_") + "_" + name
    sidecar = {"name": build, "eval": {"expr": expr, "output": "y"}, "streams": [], "steps": 1,
               "format": {"width": WIDTH, "fraction": FRACTION},
               "float_check": {"call": expr, "max_error": tol}}
    if targets:
        sidecar["solve"] = {"target": targets, "bind": "*"}
    path = out_dir / f"{build}.sel"
    path.write_text(src)
    try:
        rep = sl.build(path, sidecar, out_dir, {})
    except sl.Refuse as e:
        if "drifts" in str(e):
            return "wrong", _words(e)
        return "refused", _words(e)
    except sel.SelError as e:
        return "refused", "sel: " + _words(e)
    except Exception as e:                       # a crash: the thing this check exists to find
        return "wrong", f"{type(e).__name__}: {_words(e)}"
    try:
        outs = _icarus(out_dir, build, int(rep["steps"]))
    except Exception as e:
        return "wrong", f"Icarus: {_words(e)}"
    want = check.get("value")
    if want is not None:                 # the suite's number, not only SEL's run here
        if len(outs) != len(want):
            return "wrong", f"{len(outs)} outputs, the suite has {len(want)} numbers"
        worst = max((abs(a - b) for a, b in zip(outs, want)), default=0.0)
        if not worst <= tol:
            return "wrong", f"the hardware's answer is {worst:.3g} from the suite's (allowed {tol:g})"
    return "builds", ""


def run_case(case: dict, out_dir_str: str) -> tuple[str, dict]:
    out_dir = pathlib.Path(out_dir_str)
    got = {}
    kinds = {c["kind"] for c in case["checks"]}
    if "syntax_error" in kinds:
        try:
            parse(case["source"])
            got["(syntax)"] = "wrong: it parses"
        except (ParseError, LexError):
            got["(syntax)"] = "syntax error"
        return case["id"], got
    for c in case["checks"]:
        if c["kind"] == "refused":
            how, why = run_value(case, {"name": c["name"], "atol": 0.0}, out_dir)
            got[c["name"]] = ("refused: " + why if how == "refused" else
                              "wrong: " + (why or "built what the suite says is refused"))
        elif c["kind"] == "value":
            how, why = run_value(case, c, out_dir)
            got[c["name"]] = how if how == "builds" else f"{how}: {why}"
    return case["id"], got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rewrite conformance_expected.json")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--filter", type=str, default=None)
    args = ap.parse_args()
    if not shutil.which("iverilog"):
        raise SystemExit("check_conformance.py requires iverilog")
    if not SUITE.exists():
        raise SystemExit(f"no {SUITE}: this sel has no conformance suite")
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    cases = [c for c in suite["cases"] if not args.filter or args.filter in c["id"]]

    got: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=max(1, args.jobs),
                mp_context=multiprocessing.get_context("spawn")) as pool:
            for cid, res in pool.map(run_case, cases, [tmp] * len(cases)):
                got[cid] = res

    flat = [(cid, n, v) for cid, r in sorted(got.items()) for n, v in r.items()]
    wrong = [(cid, n, v) for cid, n, v in flat if v.startswith("wrong")]
    count = {k: sum(1 for _, _, v in flat if v.startswith(k))
             for k in ("builds", "refused", "syntax error")}
    for cid, n, v in wrong:
        print(f"WRONG {cid} {n}: {v}")

    if args.write:
        if args.filter:
            raise SystemExit("--write needs the whole suite")
        if wrong:
            raise SystemExit(f"{len(wrong)} wrong; not writing {EXPECTED.name}")
        EXPECTED.write_text(json.dumps({"language": suite["language"], "cases": dict(sorted(got.items()))},
                                       indent=1) + "\n")
        print(f"wrote {EXPECTED.name}")
    else:
        want = json.loads(EXPECTED.read_text())["cases"] if EXPECTED.exists() else {}
        moved = []
        for cid, r in sorted(got.items()):
            for n, v in r.items():
                w = want.get(cid, {}).get(n)
                if w is None:
                    moved.append(f"{cid} {n}: not in {EXPECTED.name} (now: {v})")
                elif w.split(":")[0] != v.split(":")[0]:
                    moved.append(f"{cid} {n}: was '{w}', now '{v}'")
        if not args.filter:
            for cid in sorted(set(want) - set(got)):
                moved.append(f"{cid}: in {EXPECTED.name} and not in the suite")
        for m in moved:
            print("MOVED", m)
        if wrong or moved:
            raise SystemExit(f"{len(wrong)} wrong, {len(moved)} moved since {EXPECTED.name} "
                             "was written (--write after reading the difference)")
    print(f"sel's conformance suite (language {suite['language']}, {len(cases)} cases): "
          f"{count['builds']} values build and match in fixed point and run bit-exact in Icarus, "
          f"{count['refused']} are refused by name, {count['syntax error']} programs do not parse, "
          f"{len(wrong)} wrong")


if __name__ == "__main__":
    main()
