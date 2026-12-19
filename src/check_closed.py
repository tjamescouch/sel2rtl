"""THESIS.md T3: the language is closed -- one compiler writes design
Verilog, and the gap to that state is visible on every push.

    python3 sel2rtl/src/check_closed.py

The only file allowed to write design Verilog is src/sel2rtl/slice.py.
Testbench and measurement harnesses are exempt by name: they wrap a
design for a simulator or a place-and-route run, they do not define
one. Every other emitter is on the BURN_DOWN list below, which may
only shrink:

  - a .py file that emits Verilog and is on neither list FAILS the
    check (no new hand-written emitters, ever);
  - a BURN_DOWN entry that no longer emits FAILS too, with the order
    to delete it from the list (so the list cannot go stale and the
    progress is a diff anyone can read).

"Emits Verilog" is tested by the one string every emitter must write:
endmodule.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

THE_COMPILER = "src/sel2rtl/slice.py"

# wrap a design for a simulator or a pnr run; they define no datapath
HARNESSES = {
    "boards/icesugar-pro/gen_tb.py",   # board testbench generator
    "src/example_fmax.py",             # register-to-register fmax wrapper
    "src/check_closed.py",             # this file quotes the marker
}

# hand-written emitters that predate slice: each is to be deleted, or
# kept only as an independent cross-check of a slice build (T3).
# THIS LIST MAY ONLY SHRINK.
BURN_DOWN = {
    "src/example_attention.py",
    "src/example_block.py",
    "src/example_pairs.py",
    "src/example_pendulum.py",
    "src/primitives_layernorm.py",
    "src/sel2rtl/block_seq.py",
    "src/sel2rtl/mlp.py",
}


def main():
    emitting = set()
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if "endmodule" in p.read_text(errors="replace"):
            emitting.add(rel)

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
