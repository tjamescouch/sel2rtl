"""fmax: place-and-route every slice build and hold its clock rate.

    python3 sel2rtl/src/example_fmax.py            # measure + hold floors
    python3 sel2rtl/src/example_fmax.py --quick    # one seed, nothing held
    python3 sel2rtl/src/example_fmax.py --group G  # one of GROUPS: CI's split

slice emits one combinational step per clock, so a build's clock rate
is set by how many multiplies sit between registers. This driver puts
a NUMBER on that, per build, and CI holds it:

    each emitted module is wrapped so every input reaches the datapath
    through a register (a shift register fed from one pin) and every
    output lands in one -- the figure is register to register through
    the DUT's logic, never an I/O path; yosys synth_ecp5 once, then
    nextpnr-ecp5 on three place-and-route seeds per part (the yowasp
    wheels, so CI needs no toolchain image); the held figure is the
    MEDIAN of the three seeds on the LFE5U-25F speed 6, or on the
    LFE5U-85F speed 8 for a build the 25F cannot hold, which is
    reported by name -- never skipped. "Cannot hold" means nextpnr
    counted more blocks than the part has; any other failure stops the
    run, and so does a build held on another part than its floor's.

The grid price builds are also placed without multiplier blocks (synth_ecp5
-nodsp), which is how all three fit the 25F and go on the board
(boards/icesugar-pro/prices). Those figures go under "fpga_logic".

Each build's floor is committed below, set 15-35% under the median
measured on 2026-12-18 (observed seed-to-seed spread: 1-4 MHz on most
builds, ~15% of the figure on the smallest); CI fails when the median
drops below the floor. CELLS holds the area the same way: a build that
takes more blocks, logic cells or flip-flops than its ceiling fails. Results land in the build's
out/<name>_report.json under "fpga", which docs/slice_survey.md reads
for its clock-rate and multiplier columns.
"""
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "out"

# the slice-survey and grid corpus (example_slice.py + examples/grid/);
# one-clock attention maps are out of scope (not loop-clock bound); attn4_s
# is attn4 on a schedule, whose clock is a loop clock
BUILDS = ["fir8", "ss2", "lms4", "gd_learner",
          "kelly", "ewma", "bhedge", "bhedge18", "bhedge_p",
          "lms4_p", "fir8_p", "bhedge_i2", "bhedge_i4", "ratio",
          "softmax2", "pll_loop", "attn4_s", "block4_s",
          "dcflow5", "dispatch14", "lmp5", "lmp14"]

# a retimed build must at least DOUBLE its original's clock; asserted
# on the 85F-8, the part every build fits (example_retimed.py builds
# the pair on the same stream and holds the quality side)
RETIMED = {"bhedge_p": "bhedge", "lms4_p": "lms4"}

# (nextpnr args, label) per part; the 25F is the held target
PARTS = [
    (["--25k", "--package", "CABGA256", "--speed", "6"], "25F-6"),
    (["--85k", "--package", "CABGA381", "--speed", "8"], "85F-8"),
]

SEEDS = [1, 2, 3]

# committed floors in MHz and the part each was measured on: the 25F
# unless the build does not fit it. A floor on one part says nothing
# about another, so a build that moves fails. Measured medians sit
# 15-35% above these; a regression below a floor is a CI failure.
FLOORS = {
    "fir8": (52, "25F-6"), "ss2": (55, "25F-6"), "lms4": (22, "85F-8"),
    "gd_learner": (20, "25F-6"), "kelly": (23, "25F-6"),
    "bhedge18": (28, "25F-6"), "bhedge_p": (50, "25F-6"),
    "lms4_p": (45, "85F-8"), "fir8_p": (85, "25F-6"),
    "bhedge_i2": (30, "25F-6"), "bhedge_i4": (50, "25F-6"),
    "ewma": (50, "25F-6"), "bhedge": (22, "25F-6"),
    "pll_loop": (23, "25F-6"), "ratio": (6, "25F-6"),
    "softmax2": (13, "25F-6"), "attn4_s": (50, "25F-6"),
    "block4_s": (45, "25F-6"),
    "dcflow5": (50, "85F-8"), "dispatch14": (19, "25F-6"),
    "lmp5": (13, "85F-8"), "lmp14": (12, "85F-8"),
}

# the same on the 25F-6 with every multiplier built from logic cells. The
# board runs these at 10 MHz and asks for 15% to spare, so no floor may be
# under 11.5. Medians measured 2026-12-20 with yosys 0.72 and nextpnr
# 0.11.1: 27.82, 14.44 and 13.90.
LOGIC_FLOORS = {"dispatch14": 21, "lmp5": 11.5, "lmp14": 11.5}

# (MULT18X18D, DP16KD, logic cells, flip-flops) each build takes, inside the
# harness, as CI counted them on 2026-12-29. Neither the part nor the seed
# moves them. A block more is a failure; cells and flip-flops may grow by
# SPARE, which is room for another yosys, not for another design.
CELLS = {
    "fir8": (8, 0, 465, 146), "ss2": (8, 0, 444, 74),
    "lms4": (40, 0, 1345, 218), "gd_learner": (20, 0, 637, 122),
    "kelly": (8, 0, 282, 50), "ewma": (2, 0, 123, 50),
    "bhedge": (10, 0, 302, 74), "bhedge18": (3, 0, 125, 56),
    "bhedge_p": (10, 0, 329, 170), "lms4_p": (40, 0, 1399, 458),
    "fir8_p": (8, 0, 500, 274), "bhedge_i2": (10, 0, 310, 170),
    "bhedge_i4": (10, 0, 331, 266), "ratio": (0, 0, 2490, 50),
    "softmax2": (0, 0, 2224, 50), "pll_loop": (8, 0, 1173, 74),
    "attn4_s": (2, 13, 1321, 1111), "block4_s": (6, 20, 1593, 923),
    "dcflow5": (36, 0, 1667, 266), "dispatch14": (6, 0, 806, 50),
    "lmp5": (38, 0, 3377, 146), "lmp14": (30, 0, 2462, 98),
}
LOGIC_CELLS = {"dispatch14": (0, 0, 2171, 50), "lmp5": (0, 0, 12285, 146),
               "lmp14": (0, 0, 7561, 98)}
SPARE = 0.10

# CI places these on separate machines: (BUILDS names, LOGIC_FLOORS names),
# about equal in work. A retimed build sits with its original, which it is
# compared with.
GROUPS = {
    "lmp5-logic": ([], ["lmp5"]),
    "lmp14-logic": ([], ["lmp14", "dispatch14"]),
    "builds1": (["bhedge", "bhedge_p", "lms4", "lms4_p", "lmp5", "softmax2",
                 "dispatch14", "ss2", "attn4_s", "block4_s"], []),
    "builds2": (["ratio", "gd_learner", "pll_loop", "dcflow5", "lmp14",
                 "bhedge_i2", "fir8", "bhedge_i4", "kelly", "fir8_p",
                 "bhedge18", "ewma"], []),
}
assert sorted(b for g, _ in GROUPS.values() for b in g) == sorted(BUILDS)
assert sorted(b for _, g in GROUPS.values() for b in g) == sorted(LOGIC_FLOORS)
assert sorted(CELLS) == sorted(BUILDS) and sorted(LOGIC_CELLS) == sorted(LOGIC_FLOORS)
assert all((r in g) == (o in g) for g, _ in GROUPS.values()
           for r, o in RETIMED.items())


def _tool(name: str) -> str:
    cand = pathlib.Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"{name} not found (pip install yowasp-yosys "
                     "yowasp-nextpnr-ecp5)")


def harness(verilog: str, top: str) -> str:
    """Wrap the DUT so every timing path is register to register: each
    input feeds from its own shift register (chained off one pin, so
    nothing constant-folds) and the outputs XOR-reduce into one flop."""
    w = int(re.search(r"input signed \[(\d+):0\]", verilog).group(1)) + 1 \
        if re.search(r"input signed \[(\d+):0\]", verilog) else \
        int(re.search(r"output (?:reg )?signed \[(\d+):0\]", verilog).group(1)) + 1
    ins = re.findall(r"input signed \[\d+:0\] (in_\w+)", verilog)
    outs = re.findall(r"output (?:reg )?signed \[\d+:0\] (r_\w+)", verilog)
    L = ["module fmax_top(input clk, input rst_pin, input din, "
         "output reg dout);",
         "  reg rst_r; always @(posedge clk) rst_r <= rst_pin;"]
    prev = "din"
    conns = [".clk(clk)", ".rst(rst_r)"]
    wires = []
    if "input start" in verilog:             # a scheduled build's handshake
        L += ["  reg go; always @(posedge clk) go <= din;", "  wire w_done;"]
        conns += [".start(go)", ".done(w_done)"]
        wires.append("w_done")
    for i, p in enumerate(ins):
        L.append(f"  reg [{w - 1}:0] sr_{i};")
        L.append(f"  always @(posedge clk) "
                 f"sr_{i} <= {{sr_{i}[{w - 2}:0], {prev}}};")
        prev = f"sr_{i}[{w - 1}]"
        conns.append(f".{p}(sr_{i})")
    for o in outs:
        L.append(f"  wire signed [{w - 1}:0] w_{o};")
        conns.append(f".{o}(w_{o})")
        wires.append(f"w_{o}")
    L.append(f"  {top} dut({', '.join(conns)});")
    L.append(f"  always @(posedge clk) dout <= ^{{{', '.join(wires)}}};")
    L.append("endmodule")
    return verilog + "\n" + "\n".join(L) + "\n"


def _over(util: dict) -> str | None:
    """What the design needs more of than the part has, or None."""
    short = [f"{used} {cell} against {avail} available"
             for cell, (used, avail) in util.items() if used > avail]
    return ", ".join(short) or None


def _util(log: str) -> dict:
    """Cell counts from nextpnr's device-utilisation block (printed
    after packing, so available even when placement then fails)."""
    u = {}
    for cell in ("MULT18X18D", "DP16KD", "TRELLIS_COMB", "TRELLIS_FF"):
        m = re.search(rf"{cell}:\s+(\d+)/\s*(\d+)", log)
        if m:
            u[cell] = (int(m.group(1)), int(m.group(2)))
    return u


def over_ceiling(build: str, entry: dict, cells: dict = CELLS) -> list[str]:
    """What a placed build takes more of than its ceiling, each by name."""
    mult, ram, luts, ffs = cells[build]
    held = {"mult18": ("MULT18X18D", mult), "block_rams": ("DP16KD", ram),
            "luts": ("logic cells", int(luts * (1 + SPARE))),
            "ffs": ("flip-flops", int(ffs * (1 + SPARE)))}
    return [f"{build}: {entry[k]} {what}, over its ceiling of {most}"
            for k, (what, most) in held.items() if entry[k] > most]


def pnr(build: str, seeds: list[int], logic: bool = False) -> dict:
    """synth once, place-and-route per part and seed; returns the
    report's "fpga" value, or "fpga_logic" with no multiplier blocks."""
    nodsp = " -nodsp" if logic else ""
    verilog = (OUT / f"{build}.v").read_text()
    result = {"toolchain": f"yowasp yosys synth_ecp5{nodsp} + nextpnr-ecp5",
              "harness": "register-to-register (shift-register inputs, "
                         "registered xor-reduced output)",
              "parts": {}}
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        (tdp / "h.v").write_text(harness(verilog, build))
        r = subprocess.run(
            [_tool("yowasp-yosys"), "-q", "-p",
             f"read_verilog h.v; synth_ecp5{nodsp} -top fmax_top "
             "-json h.json"],
            cwd=td, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"yosys failed on {build}:\n{r.stderr[-2000:]}")
        for args, label in PARTS[:1] if logic else PARTS:
            mhz, util = [], {}
            fits = True

            def place(seed):
                # --timing-allow-fail: a build slower than nextpnr's
                # default 12 MHz target (the one-clock divider) is a
                # measured number, not a does-not-fit
                return subprocess.run(
                    [_tool("yowasp-nextpnr-ecp5"), *args,
                     "--timing-allow-fail",
                     "--json", "h.json", "--seed", str(seed)],
                    cwd=td, capture_output=True, text=True)

            with ThreadPoolExecutor(len(seeds)) as pool:
                runs = list(pool.map(place, seeds))
            for seed, r in zip(seeds, runs):
                log = r.stderr + r.stdout
                util = _util(log) or util
                if r.returncode:
                    if _over(util) is None:
                        raise SystemExit(
                            f"nextpnr failed on {build}, {label}, seed "
                            f"{seed}, and not for want of room:\n"
                            f"{log[-2000:]}")
                    fits = False
                    break
                m = re.findall(
                    r"Max frequency for clock\s+'\S*clk\S*': ([\d.]+) MHz",
                    log)
                if not m:
                    raise SystemExit(f"no fmax in nextpnr log for {build} "
                                     f"on {label}:\n{log[-2000:]}")
                mhz.append(float(m[-1]))
            entry: dict = {
                "mult18": util.get("MULT18X18D", (0, 0))[0],
                "block_rams": util.get("DP16KD", (0, 0))[0],
                "luts": util.get("TRELLIS_COMB", (0, 0))[0],
                "ffs": util.get("TRELLIS_FF", (0, 0))[0],
            }
            if fits:
                entry["mhz_per_seed"] = mhz
                entry["median_mhz"] = round(statistics.median(mhz), 2)
            else:
                entry["fits"] = False
                entry["reason"] = _over(util)
            result["parts"][label] = entry
    if logic:
        return result
    # the held figure: 25F when it fits, else the 85F -- by name
    p25 = result["parts"]["25F-6"]
    held_part = "25F-6" if p25.get("fits", True) else "85F-8"
    held = result["parts"][held_part]
    result["held"] = {"part": held_part,
                      "median_mhz": held.get("median_mhz"),
                      "floor_mhz": FLOORS[build][0],
                      "floor_part": FLOORS[build][1]}
    return result


def hold_logic(build: str, fpga: dict, quick: bool) -> list[str]:
    """Report a build without multiplier blocks; what it fails, if anything."""
    e = fpga["parts"]["25F-6"]
    rep_path = OUT / f"{build}_report.json"
    rep = json.loads(rep_path.read_text())
    rep["fpga_logic"] = fpga
    rep_path.write_text(json.dumps(rep, indent=1) + "\n")
    if not e.get("fits", True):
        return [f"{build}: does not fit the 25F without multiplier blocks: "
                f"{e['reason']}"]
    print(f"{build:14s} 25F-6, no multiplier blocks: {e['median_mhz']:7.2f} "
          f"MHz (seeds {e['mhz_per_seed']}), {e['mult18']} MULT18X18D, "
          f"{e['luts']} LUT, {e['ffs']} FF")
    failed = [] if quick else over_ceiling(build, e, LOGIC_CELLS)
    if not quick and e["median_mhz"] < LOGIC_FLOORS[build]:
        failed.append(f"{build}: median {e['median_mhz']} MHz without "
                      f"multiplier blocks is under {LOGIC_FLOORS[build]} MHz")
    return failed


def main() -> None:
    quick = "--quick" in sys.argv
    seeds = SEEDS[:1] if quick else SEEDS
    builds, logic_builds = BUILDS, list(LOGIC_FLOORS)
    if "--group" in sys.argv:
        builds, logic_builds = GROUPS[sys.argv[sys.argv.index("--group") + 1]]
    failures = []
    for build in dict.fromkeys(builds + logic_builds):
        vfile = OUT / f"{build}.v"
        if not vfile.exists():
            raise SystemExit(f"{build}: run example_slice.py first "
                             f"(missing {vfile})")
    for tool in ("yowasp-yosys", "yowasp-nextpnr-ecp5"):
        _tool(tool)
    with ThreadPoolExecutor(
            max(1, min(6, (os.cpu_count() or 1) // len(seeds)))) as pool:
        placed = pool.map(lambda b: pnr(b, seeds), builds)
        logic = pool.map(lambda b: pnr(b, seeds, logic=True), logic_builds)
        placed, logic = list(placed), dict(zip(logic_builds, logic))
    for build, fpga in zip(builds, placed):
        for label, e in fpga["parts"].items():
            if e.get("fits", True):
                spread = (max(e["mhz_per_seed"]) - min(e["mhz_per_seed"]))
                print(f"{build:14s} {label}: {e['median_mhz']:7.2f} MHz "
                      f"(seeds {e['mhz_per_seed']}, spread "
                      f"{spread:.1f}), {e['mult18']} MULT18X18D, "
                      f"{e['block_rams']} DP16KD, "
                      f"{e['luts']} LUT, {e['ffs']} FF")
            else:
                # a build that does not fit is REPORTED, never skipped
                print(f"{build:14s} {label}: does not fit -- {e['reason']}")
        rep_path = OUT / f"{build}_report.json"
        rep = json.loads(rep_path.read_text())
        rep["fpga"] = fpga
        rep_path.write_text(json.dumps(rep, indent=1) + "\n")
        if not quick:
            failures += over_ceiling(build, fpga["parts"]["85F-8"])
        held = fpga["held"]
        if held["part"] != held["floor_part"]:
            failures.append(
                f"{build}: held on {held['part']}, but its floor was "
                f"measured on {held['floor_part']}")
        elif not quick:
            if held["median_mhz"] is None or \
                    held["median_mhz"] < held["floor_mhz"]:
                failures.append(
                    f"{build}: median {held['median_mhz']} MHz on "
                    f"{held['part']} is under the committed floor "
                    f"{held['floor_mhz']} MHz")
    for build, fpga in logic.items():
        failures += hold_logic(build, fpga, quick)
    if not quick:
        reports = {b: json.loads((OUT / f"{b}_report.json").read_text())
                   for b in builds}
        for ret, orig in RETIMED.items():
            if ret not in builds:
                continue
            r = reports[ret]["fpga"]["parts"]["85F-8"]["median_mhz"]
            o = reports[orig]["fpga"]["parts"]["85F-8"]["median_mhz"]
            if r < 2 * o:
                failures.append(f"{ret}: {r} MHz is under twice "
                                f"{orig}'s {o} MHz (85F-8)")
            else:
                print(f"{ret}: {r} MHz >= 2x {orig}'s {o} MHz (85F-8)")
    if failures:
        raise SystemExit("clock-rate floors or cell ceilings violated:\n  "
                         + "\n  ".join(failures))
    if not quick:
        print(f"\nall {len(builds) + len(logic_builds)} builds hold their committed "
              "clock-rate floors (median of 3 seeds) and cell ceilings")


if __name__ == "__main__":
    main()
