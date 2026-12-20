#!/usr/bin/env python3
"""Judge one core's run.

    python3 check.py serial lmp5 icarus.out    the bytes on the serial line
    python3 check.py timing lmp5 report.json   nextpnr's clock, with margin
"""
import json
import pathlib
import sys

MHZ = 10.0       # the PLL in prices.v
MARGIN = 1.15

what, core, path = sys.argv[1:]
text = pathlib.Path(path).read_text()
if what == "serial":
    out = pathlib.Path(__file__).resolve().parents[3] / "out"
    q = json.loads((out / f"prices_{core}.json").read_text())
    lines = text.splitlines()
    if "DONE" not in lines:
        sys.exit(f"{core}: {path} stops before the testbench does")
    got = [int(ln.split()[1]) for ln in lines if ln.startswith("BYTE")]
    want = [v >> 8 * i & 0xFF for p in q["packets"]
            for v in p["registers"] + [0] * (5 - len(p["registers"]))
            for i in range(4)]
    if got != want:
        at = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w),
                  min(len(got), len(want)))
        sys.exit(f"{core}: {path}: {len(got)} bytes against {len(want)}, "
                 f"first wrong in packet {at // 20}, byte {at % 20}")
    print(f"{core}: {path}: {len(q['packets'])} answers, {len(got)} bytes, "
          "all as the integer reference")
else:
    clocks = json.loads(text)["fmax"]
    # every clock in the design is the PLL's; the 25 MHz pin drives only it
    if len(clocks) != 1:
        sys.exit(f"{core}: expected one clock, nextpnr reports {list(clocks)}")
    (c,) = clocks.values()
    if abs(c["constraint"] - MHZ) > 0.01:
        sys.exit(f"{core}: timed against {c['constraint']} MHz, not {MHZ}")
    if c["achieved"] < MARGIN * MHZ:
        sys.exit(f"{core}: {c['achieved']:.2f} MHz is under {MHZ} MHz "
                 f"with {MARGIN - 1:.0%} to spare")
    print(f"{core}: {c['achieved']:.2f} MHz placed and routed, run at {MHZ} "
          f"MHz: {c['achieved'] / MHZ - 1:.0%} margin")
