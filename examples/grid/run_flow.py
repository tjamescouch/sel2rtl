"""Milestone 2: DC flow in RTL -- the shift-factor product as hardware.

flow5.sel (rendered from the case data, drift-pinned) carries the whole
PTDF matrix as fixed-point constants; slice compiles it and holds the
build to its usual referees: the exact integer reference baked into the
generated testbench, Icarus Verilog, and SEL's own float answer.

On top of slice's checks, this runner feeds the milestone-0 reference
injection (dispatch minus load, the operating point the market solved
to) as the final stream step and reads the flows off the RTL trace:
every line must match <case>_reference.json within fixed-point
quantization -- the binding line's hardware flow sits on 240 MW.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import shutil
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from sel2rtl import slice as sl  # noqa: E402

import gen_dual  # noqa: E402
from cases import CASES  # noqa: E402

WIDTH, FRAC = 24, 16


def icarus(name: str) -> None:
    iv = shutil.which("iverilog")
    if not iv:
        if __import__("os").environ.get("SEL2RTL_REQUIRE_ICARUS"):
            raise SystemExit("iverilog is required (SEL2RTL_REQUIRE_ICARUS)")
        print(f"[skip] iverilog not found; {name} unchecked in Icarus")
        return
    subprocess.run([iv, "-o", str(OUT / f"{name}.vvp"),
                    str(OUT / f"{name}.v"), str(OUT / f"{name}_tb.v")],
                   check=True)
    r = subprocess.run(["vvp", str(OUT / f"{name}.vvp")],
                       capture_output=True, text=True, check=True)
    assert "RTL OK" in r.stdout, r.stdout
    line = [ln for ln in r.stdout.splitlines() if "RTL" in ln]
    print(f"[icarus] {line[0] if line else r.stdout.strip()[:70]}")


def main():
    case = CASES["pjm5"]
    fname, n_steps = gen_dual.FLOW_SPECS["pjm5"]
    src = gen_dual.render_flow("pjm5", n_steps)
    assert src == (HERE / fname).read_text(), (
        f"{fname} drifted from gen_dual.py + cases.py; re-run gen_dual.py")

    ref = json.loads((HERE / "pjm5_reference.json").read_text())
    base = ref["base_mva"]
    inj_ref = (case.gen_map() @ (np.array(ref["dispatch_mw"]) / base)
               - case.load)

    # a stream of operating points: scaled versions of the reference
    # injection ending AT it, then the one zero sample slice's
    # cyclic-index rule needs (max lag 1)
    rng = np.random.default_rng(7)
    rows = []
    for t in range(n_steps - 1):
        scale = 0.2 + 0.8 * t / (n_steps - 2)
        noise = rng.normal(size=case.n_bus) * 0.05
        noise -= noise.mean()
        rows.append(list(inj_ref * scale + noise))
    rows.append(list(inj_ref))          # the market's operating point
    rows.append([0.0] * case.n_bus)

    sidecar = {
        "name": "dcflow5",
        "function": "dcflow",
        "streams": [{"name": "inj", "size": case.n_bus}],
        "constants": {"P": [[float(v) for v in row]
                            for row in case.ptdf()]},
        "format": {"width": WIDTH, "fraction": FRAC},
        "float_check": {"call": "dcflow(inj, {P})", "register": "f__0",
                        "max_error": 0.001},
        "formal": {"bounds": {"inj": [-8.0, 8.0]}},
    }
    rep = sl.build(HERE / fname, sidecar, OUT, {"inj": rows})
    print(f"dcflow5: {rep['steps']} steps, "
          f"{rep['multipliers_or_tables']} multiplier sites, max error vs "
          f"SEL {rep['max_error_vs_sel']:.2g} (bound 0.001)"
          + (f"; no-overflow: {rep['no_overflow']}"
             if "no_overflow" in rep else ""))
    icarus("dcflow5")

    # the RTL flows at the reference operating point, against milestone 0
    d = sl.read_function(src, "dcflow", sidecar["streams"],
                         sidecar["constants"], WIDTH, FRAC, "dcflow5")
    tr = sl.reference_run(d, sl._flatten_streams(sidecar["streams"],
                                                 {"inj": rows}))
    S = float(1 << FRAC)
    flow_ref = np.array(ref["flow_mw"]) / base
    got = np.array([tr[f"f__{k}"][-2] for k in range(case.n_line)]) / S
    err = np.max(np.abs(got - flow_ref))
    assert err < 2e-4, (got * base, ref["flow_mw"])
    k_bind = int(list(ref["binding_lines"])[0])
    print(f"RTL flows at the market's operating point: all {case.n_line} "
          f"lines within {err * base:.3f} MW of the reference; the binding "
          f"line carries {got[k_bind] * base:.2f} MW (limit 240)")


if __name__ == "__main__":
    main()
