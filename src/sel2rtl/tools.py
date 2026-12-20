"""External tools: a check that cannot run must never look like one that passed.

In CI (GitHub sets CI=true) or with SEL2RTL_REQUIRE_TOOLS=1, a missing tool
is an error. Elsewhere the run goes on, says so where the check would have
been, and ends with a list of everything left unchecked."""
from __future__ import annotations

import atexit
import os
import pathlib
import shutil
import subprocess
import sys

UNCHECKED: list[str] = []


def strict() -> bool:
    on = lambda k: os.environ.get(k, "").lower() not in ("", "0", "false")  # noqa: E731
    return on("CI") or on("SEL2RTL_REQUIRE_TOOLS") or on("SEL2RTL_REQUIRE_ICARUS")


def need(tool: str, what: str) -> str | None:
    """The tool's path; or None, loudly, with `what` recorded as unchecked."""
    found = shutil.which(tool)
    if found:
        return found
    if strict():
        raise SystemExit(f"ERROR: {tool} is not installed, so this cannot be checked: {what}")
    print(f"WARNING: {tool} is not installed; NOT CHECKED: {what}", file=sys.stderr)
    if not UNCHECKED:
        atexit.register(_summary)
    UNCHECKED.append(f"{what} (needs {tool})")
    return None


def _summary():
    sys.stdout.flush()
    print(f"\nWARNING: {len(UNCHECKED)} check(s) did NOT run:", file=sys.stderr)
    for w in UNCHECKED:
        print(f"  - {w}", file=sys.stderr)


def closing(claim: str) -> None:
    """The last line of a run. It claims everything only if everything ran."""
    if UNCHECKED:
        print(f"\nwhat ran has passed, but {len(UNCHECKED)} check(s) above did "
              "NOT run, so this run does not show all it is meant to")
    else:
        print(f"\n{claim}")


def proof(report: dict, status: str) -> bool:
    """Hold an equivalence report to the status it must have. False when no
    prover was there to ask, which `need` has already recorded."""
    if report["status"] == "skipped":
        assert UNCHECKED, report
        return False
    assert report["status"] == status, report
    return True


def planted(name: str, out: pathlib.Path, old: str, new: str) -> None:
    """Put a one-place bug in out/<name>.v and demand that Icarus sees it."""
    if need("iverilog", f"{name}: a planted bug is caught") is None:
        return
    path = out / f"{name}.v"
    text = path.read_text()
    assert old in text, f"plant site missing in {path.name}"
    path.write_text(text.replace(old, new, 1))
    try:
        icarus(name, out, "RTL FAIL")
    except AssertionError:
        raise SystemExit(f"a planted one-LSB bug in {name} was NOT caught "
                         "by the Icarus cross-check") from None
    finally:
        path.write_text(text)
    print(f"{name}: planted one-LSB bug caught by Icarus, as it must be")


def icarus(name: str, out: pathlib.Path, expect: str = "RTL OK") -> str | None:
    """Simulate out/<name>.v with its testbench in Icarus Verilog and hold the
    verdict it prints to `expect`. None when Icarus is not there to ask."""
    iv = need("iverilog", f"{name} in Icarus Verilog")
    if iv is None:
        return None
    subprocess.run([iv, "-o", str(out / f"{name}.vvp"),
                    str(out / f"{name}.v"), str(out / f"{name}_tb.v")], check=True)
    r = subprocess.run(["vvp", str(out / f"{name}.vvp")],
                       capture_output=True, text=True, check=True)
    line = [ln for ln in r.stdout.splitlines() if "RTL" in ln or "MISMATCH" in ln]
    print(f"[icarus] {line[0] if line else r.stdout.strip()[:80]}")
    assert expect in r.stdout, r.stdout
    return r.stdout


def sel_examples(sel_mod) -> pathlib.Path:
    """Locate `sel/examples/files`, whether `sel` is installed editable or as a wheel."""
    candidates: list[pathlib.Path] = []
    if env := os.environ.get("SEL_ROOT"):
        candidates.append(pathlib.Path(env) / "examples" / "files")
    sel_file = pathlib.Path(sel_mod.__file__).resolve()
    if len(sel_file.parents) > 2:
        candidates.append(sel_file.parents[2] / "examples" / "files")
    repo_parent = pathlib.Path(__file__).resolve().parents[3]
    candidates.append(repo_parent / "sel" / "examples" / "files")
    candidates.append(repo_parent / "selection-calculus" / "sel" / "examples" / "files")
    for p in candidates:
        if p.is_dir():
            return p
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"sel/examples/files not found (tried: {tried})")
