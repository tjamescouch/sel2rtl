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
"""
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
    "src/check_closed.py",             # this file quotes the marker
    "boards/icesugar-pro/top.v",       # pins, reset and UART framing
    "boards/icesugar-pro/uart.v",      # the serial port itself
    # the grid prices on the same board: framing, the clock, the testbench
    "boards/icesugar-pro/prices/prices.v",
    "boards/icesugar-pro/prices/pll.v",
    "boards/icesugar-pro/prices/gen_tb.py",
}

# hand-written emitters that predate slice: each is to be deleted, or
# kept only as an independent cross-check of a slice build (T3).
# THIS LIST MAY ONLY SHRINK.
BURN_DOWN = {
    "src/example_attention.py",
    "src/example_block.py",
    "src/example_pairs.py",
    "src/sel2rtl/block_seq.py",
    "src/sel2rtl/mlp.py",
}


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


def main():
    self_test()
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
          f"{n} hand-written emitter(s) remain on the burn-down list "
          f"(THESIS.md T3)")


if __name__ == "__main__":
    main()
