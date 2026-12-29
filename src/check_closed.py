"""THESIS.md T3: the language is closed -- one compiler writes design
Verilog, and the gap to that state is visible on every push.

    python3 sel2rtl/src/check_closed.py

Every text file git knows or would add is read, whatever its extension:
a generator in JavaScript or a Verilog file written by hand breaks the
claim as surely as one in Python.

The only file allowed to write design Verilog is src/sel2rtl/slice.py.
Testbench and measurement harnesses, and the board's own files, are
exempt by name: they wrap a
design for a simulator or a place-and-route run, they do not define
one. Every other emitter is on the BURN_DOWN list below, which may
only shrink:

  - a file that emits Verilog and is on neither list FAILS the
    check (no new hand-written emitters, ever);
  - a BURN_DOWN entry that no longer emits FAILS too, with the order
    to delete it from the list (so the list cannot go stale and the
    progress is a diff anyone can read).

"Emits Verilog" is tested by the one string every emitter must write:
endmodule.

A project that builds its hardware with sel2rtl holds itself to the same
rule:

    python3 sel2rtl/src/check_closed.py --downstream ../babytalk

There the compiler is sel2rtl, outside the repository, so no file in it
may write design Verilog. The project's closed.json names its harnesses
and its burn-down list, under the same two rules: an emitter on neither
list fails, and a burn-down entry that no longer emits fails.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

THE_COMPILER = "src/sel2rtl/slice.py"

# wrap a design for a simulator or a pnr run; they define no datapath
HARNESSES = {
    "boards/icesugar-pro/gen_tb.py",   # board testbench generator
    "src/example_fmax.py",             # register-to-register fmax wrapper
    "examples/annealer/gen_view.py",   # the bench shown in owaveform
    "src/check_closed.py",             # this file quotes the marker
    "boards/icesugar-pro/top.v",       # pins, reset and UART framing
    "boards/icesugar-pro/uart.v",      # the serial port itself
    # the grid prices on the same board: framing, the clock, the testbench
    "boards/icesugar-pro/prices/prices.v",
    "boards/icesugar-pro/prices/pll.v",
    "boards/icesugar-pro/prices/gen_tb.py",
    # the spin-glass annealer on the same board: framing, VCD dump, testbench
    "boards/icesugar-pro/annealer/top.v",
    "boards/icesugar-pro/annealer/vcd_dump.v",
    "boards/icesugar-pro/annealer/gen_tb.py",
    # external netlist equivalence & formal miter harnesses (mjtomei/compression wg_w1)
    "examples/wg_w1_equiv/cells_comb.v",
    "examples/wg_w1_equiv/lemmas.v",
    "examples/wg_w1_equiv/prove_bit_level.py",
    "examples/wg_w1_equiv/prove_sequential.py",
    "examples/wg_w1_equiv/ref.v",
    "examples/wg_w1_equiv/simulate_clocked.py",
    "examples/wg_w1_equiv/wrap_comb.v",
}

# hand-written emitters that predate slice: each is to be deleted, or
# kept only as an independent cross-check of a slice build (T3).
# THIS LIST MAY ONLY SHRINK.
# It has been empty since 2026-12-20: keep it so.
BURN_DOWN = set()


def emitters(root):
    """Every file under root, tracked or about to be, that holds the marker."""
    ls = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, capture_output=True, check=True)
    found = set()
    for rel in filter(None, ls.stdout.decode().split("\0")):
        p = root / rel
        if p.is_file() and b"endmodule" in p.read_bytes():
            found.add(rel)
    return found


def self_test():
    """An emitter this check cannot see would pass for a closed language."""
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        for name in ("gen.mjs", "hand.v", "gen.sh"):
            (root / name).write_text("module m; endmodule\n")
        (root / "notes.md").write_text("no Verilog here\n")
        assert emitters(root) == {"gen.mjs", "hand.v", "gen.sh"}
        (root / "closed.json").write_text(json.dumps(
            {"harnesses": {"gen.sh": "a testbench"}, "burn_down": {"gen.mjs": "x", "gone.py": "y"}}))
        errors, _ = downstream_errors(root)
        assert any("NEW EMITTER: hand.v" in e for e in errors), errors
        assert any("STALE ENTRY: gone.py" in e for e in errors), errors
        assert not any("gen.sh" in e or "gen.mjs" in e for e in errors), errors


def downstream_errors(root):
    """A project built with sel2rtl: every file in it that writes Verilog
    must be a harness or on its burn-down list (closed.json)."""
    cfg = json.loads((root / "closed.json").read_text())
    harnesses, burn_down = set(cfg.get("harnesses", {})), set(cfg.get("burn_down", {}))
    emitting = emitters(root)
    errors = [f"NEW EMITTER: {rel} writes Verilog; designs here come from sel2rtl "
              "(THESIS.md T3) -- express it as .sel + sidecar, or list it in closed.json"
              for rel in sorted(emitting - harnesses - burn_down)]
    errors += [f"STALE ENTRY: {rel} no longer emits Verilog -- delete it from "
               "burn_down in closed.json so the list keeps shrinking"
               for rel in sorted(burn_down - emitting)]
    return errors, len(burn_down & emitting)


def main():
    self_test()
    if sys.argv[1:2] == ["--downstream"]:
        root = pathlib.Path(sys.argv[2]).resolve()
        errors, n = downstream_errors(root)
        if errors:
            print("\n".join(errors))
            raise SystemExit(1)
        print(f"closed-language check ({root.name}): designs come from sel2rtl; "
              f"{n or 'no'} hand-written emitters remain (THESIS.md T3)")
        return
    emitting = emitters(ROOT)

    errors = []
    for rel in sorted(emitting - {THE_COMPILER} - HARNESSES - BURN_DOWN):
        errors.append(f"NEW EMITTER: {rel} writes Verilog; only "
                      f"{THE_COMPILER} may define a datapath (THESIS.md "
                      "T3) -- express the design as .sel + sidecar")
    for rel in sorted(BURN_DOWN - emitting):
        errors.append(f"STALE ENTRY: {rel} no longer emits Verilog -- "
                      "delete it from BURN_DOWN in src/check_closed.py "
                      "so the list keeps shrinking")
    if THE_COMPILER not in emitting:
        errors.append(f"{THE_COMPILER} does not emit Verilog?")

    n = len(BURN_DOWN & emitting)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print(f"closed-language check: {THE_COMPILER} is the one compiler; "
          f"{n or 'no'} hand-written emitters remain (THESIS.md T3)")


if __name__ == "__main__":
    main()
