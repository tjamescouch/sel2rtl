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
