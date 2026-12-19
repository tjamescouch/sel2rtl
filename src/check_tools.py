"""Take the Verilog tools away and see what the checks say about it.

A run without Icarus must stop in CI, and elsewhere must say what it did not
check and must not claim an agreement it never tested. A cross-check that
compared nothing must fail too."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

SRC = pathlib.Path(__file__).resolve().parent
OFF = ("CI", "SEL2RTL_REQUIRE_TOOLS", "SEL2RTL_REQUIRE_ICARUS")


def run(cmd, bare_path, **env):
    e = {k: v for k, v in os.environ.items() if k not in OFF}
    r = subprocess.run(cmd, env={**e, "PATH": bare_path, **env},
                       capture_output=True, text=True, cwd=SRC)
    return r.returncode, r.stdout + r.stderr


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
