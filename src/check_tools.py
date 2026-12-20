"""Take the Verilog tools away and see what the checks say about it.

A run without Icarus must stop in CI, and elsewhere must say what it did not
check and must not claim an agreement it never tested. A cross-check that
compared nothing must fail too. The example scripts are run for real, with
no Verilog tool to find: each must finish, list what it left, and neither
accuse the checks of missing a bug nor claim all of them passed."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

SRC = pathlib.Path(__file__).resolve().parent
OFF = ("CI", "SEL2RTL_REQUIRE_TOOLS", "SEL2RTL_REQUIRE_ICARUS")


def run(cmd, bare_path, **env):
    e = {k: v for k, v in os.environ.items() if k not in OFF}
    r = subprocess.run(cmd, env={**e, "PATH": bare_path, **env},
                       capture_output=True, text=True, cwd=SRC)
    return r.returncode, r.stdout + r.stderr


# what a run may say only when every check ran
CLAIMS = ("all checks pass", "bit-exact, and", "NOT caught",
          "caught by Icarus", "(one LSB in one", "bug (> became >=) is caught",
          "emitter proved", "full battery", "is proved on")


def examples(bare):
    """The scripts whose checks need Icarus or yosys. They read what
    example_slice.py, example_retimed.py, and the grid builders emit, so
    those come first."""
    grid_dir = SRC.parent / "examples" / "grid"

    def script(name):
        target = (grid_dir / f"{name}.py" if name.startswith("run_")
                  else SRC / f"example_{name}.py")
        return name, *run([sys.executable, str(target)], bare)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(script, ("slice", "finance", "retimed",
                                         "softmax", "sqrt", "mpc",
                                         "mpc_loop", "run_flow",
                                         "run_dispatch", "run_lmp")))
        results += pool.map(script, ("derived", "mlp", "map", "router",
                                     "pendulum", "equiv"))
    for name, code, out in results:
        assert code == 0, f"example_{name} without tools:\n{out[-2000:]}"
        assert "check(s) did NOT run" in out, f"example_{name} is silent"
        said = [c for c in CLAIMS if c in out]
        assert not said, f"example_{name} without tools says {said}"
    print(f"{len(results)} example scripts finish without the tools and "
          "claim nothing they did not check")


def main():
    node = shutil.which("node")
    assert node, "node runs the owaveform half of every cross-check"
    with tempfile.TemporaryDirectory() as bare:
        py = [sys.executable, "-c",
              "import sys; sys.path.insert(0, '.')\n"
              "from sel2rtl.tools import need\n"
              "assert need('iverilog', 'the adder') is None\nprint('went on')"]
        js = [node, "--input-type=module", "-e",
              f"import {{crossCheckIcarus}} from '{(SRC / 'icarus.mjs').as_uri()}';"
              "const ok = crossCheckIcarus('the adder', [''], ['MISMATCH 1']);"
              "console.log('went on', ok);"]
        for cmd in (py, js):
            for k in OFF:
                code, out = run(cmd, bare, **{k: "true" if k == "CI" else "1"})
                assert code != 0 and "iverilog" in out and "went on" not in out, (k, out)
            code, out = run(cmd, bare)
            assert code == 0 and "went on" in out, out
            assert out.count("the adder") >= 2 and "did NOT run" in out, out
        assert "went on false" in out, out

        # the scripts that announce a three-way agreement ask first
        claims = [f for f in SRC.glob("verify*.mjs")
                  if "three-way agreement" in f.read_text().lower()]
        assert claims
        for f in claims:
            assert "agreement(" in f.read_text(), f"{f.name} claims agreement unconditionally"
        code, out = run([node, "--input-type=module", "-e",
                         f"import {{agreement}} from '{(SRC / 'icarus.mjs').as_uri()}';"
                         "agreement([true, false]);"], bare)
        assert code == 0 and "== Icarus" not in out and "NOT" in out, out

        examples(bare)

    if shutil.which("iverilog"):
        # a simulation that prints no results has compared nothing: the
        # board's UART, with no testbench around it
        uart = SRC.parent / "boards" / "icesugar-pro" / "uart.v"
        code, out = run([node, "--input-type=module", "-e",
                         f"import {{crossCheckIcarus}} from '{(SRC / 'icarus.mjs').as_uri()}';"
                         "import fs from 'node:fs';"
                         f"crossCheckIcarus('empty', [fs.readFileSync('{uart}', 'utf8')], []);"], os.environ["PATH"])
        assert code != 0 and "no result lines" in out, out
    print("missing tools stop CI, are listed elsewhere, and never read as agreement")


if __name__ == "__main__":
    main()
