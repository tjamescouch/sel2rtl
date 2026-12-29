#!/usr/bin/env python3
"""Verify simulated UART trace and nextpnr timing report for the board annealer.

    python3 check.py serial icarus.out
    python3 check.py timing annealer.report.json
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]

what, path = sys.argv[1], pathlib.Path(sys.argv[2])
text = path.read_text()

if what == "serial":
    ref = json.loads((ROOT / "out" / "annealer_board_ref.json").read_text())
    lines = text.splitlines()
    if "DONE" not in lines:
        sys.exit(f"annealer: {path} stopped before DONE")

    # Verify autonomous boot LED transition: Blue active-low (1 1 0) -> Green active-low (1 0 1)
    boot_leds = [ln for ln in lines if ln.startswith("LED_BOOT")]
    idle_leds = [ln for ln in lines if ln.startswith("LED_IDLE")]
    after_leds = [ln for ln in lines if ln.startswith("LED_AFTER")]
    if not boot_leds or boot_leds[0] != "LED_BOOT 1 1 0":
        sys.exit(f"annealer: expected autonomous boot Blue LED (1 1 0), got {boot_leds}")
    if not idle_leds or idle_leds[0] != "LED_IDLE 1 0 1":
        sys.exit(f"annealer: expected post-boot Green LED at -22 (1 0 1), got {idle_leds}")
    if any(ln != "LED_AFTER 1 0 1" for ln in after_leds):
        sys.exit(f"annealer: expected Green LED after UART sweeps (1 0 1), got {after_leds}")

    got = [int(ln.split()[1]) for ln in lines if ln.startswith("BYTE")]
    want = []
    for run in ref["runs"]:
        for item in run["trajectory"]:
            mask = item["spins"]
            e_u8 = item["energy"] & 0xFF
            want.extend([mask & 0xFF, (mask >> 8) & 0xFF, e_u8])

    if got != want:
        at = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w),
                  min(len(got), len(want)))
        run_idx = at // (257 * 3)
        rem = at % (257 * 3)
        sys.exit(
            f"annealer: {path}: {len(got)} bytes vs {len(want)} expected; "
            f"first mismatch at run {run_idx}, step {rem // 3}, byte {rem % 3}: "
            f"got {got[at] if at < len(got) else 'EOF'} vs {want[at] if at < len(want) else 'EOF'}"
        )

    r0 = ref["runs"][0]["trajectory"]
    r1 = ref["runs"][1]["trajectory"]
    print(
        f"annealer: {path}: {len(ref['runs'])} runs ({len(got)} UART bytes, "
        f"{len(r0)} steps/run) match model.py bit-for-bit! "
        f"Run 'A': {r0[0]['energy']:+d} -> {r0[-1]['energy']:+d}; "
        f"Run 'R': {r1[0]['energy']:+d} -> {r1[-1]['energy']:+d}; LED Blue -> Solid Green"
    )
else:
    report = json.loads(text)
    clocks = report["fmax"]
    (clk_name, c), = clocks.items()
    fmax = c["achieved"]
    target = c["constraint"]
    if fmax < target:
        sys.exit(f"annealer: timing failed: {fmax:.2f} MHz < {target:.2f} MHz")
    util = report.get("utilization", {})
    lut = util.get("TRELLIS_COMB", util.get("LUT4", {}))
    ff = util.get("TRELLIS_FF", {})
    ramw = util.get("TRELLIS_RAMW", {})
    bram = util.get("DP16KD", {})
    print(
        f"annealer: nextpnr-ecp5 Fmax = {fmax:.2f} MHz (constraint {target:.2f} MHz, "
        f"+{fmax / target - 1:.0%} margin) | "
        f"TRELLIS_COMB: {lut.get('used')}/{lut.get('available')} | "
        f"TRELLIS_FF: {ff.get('used')}/{ff.get('available')} | "
        f"DP16KD: {bram.get('used', 0)}/{bram.get('available', 56)} | "
        f"RAMW: {ramw.get('used', 0)}/{ramw.get('available', 3036)}"
    )
