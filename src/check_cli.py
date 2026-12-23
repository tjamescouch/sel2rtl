"""The command line, held to what it prints.

    python3 sel2rtl/src/check_cli.py

`sel2rtl build` is run as a user would run it, on examples/first and on
small programs written here. A build that stands exits 0; a refusal and a
failed check exit 1; a check that could not run is said to be not checked
and, under --strict, exits 3.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FIRST = HERE.parent / "examples" / "first"
sys.path.insert(0, str(HERE))

from sel2rtl import cli, tools  # noqa: E402


def run(*args, path=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    if path is not None:
        env["PATH"] = path
    r = subprocess.run([sys.executable, "-m", "sel2rtl", *map(str, args)],
                       capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


INTEGRATOR = ("T = 50\n\nsum(x) = y\n"
              "  where y[t: 0..T] = y[t-1] + x[t-1]\n        y[0] = 0\n")


def main():
    have_icarus = tools.need("iverilog", "the command's simulation line") is not None
    have_yosys = tools.need("yosys", "the command's equivalence line") is not None
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        out = td / "out"

        # the first example, as the guide runs it
        code, text = run("build", FIRST / "lowpass.sel", "--out", out, "--prove")
        assert code == 0, text
        assert "lowpass: built from lowpass.sel, Q4.12 in a 16-bit word, 201 steps" in text, text
        assert "no overflow: proved" in text, text
        rep = json.loads((out / "lowpass_report.json").read_text())
        assert rep["checks"]["overflow"] == "proved", rep["checks"]
        if have_icarus:
            assert "agree on every bit of 201 steps" in text, text
            assert rep["checks"]["simulation"] == "passed", rep["checks"]
        if have_yosys:
            assert "compiled graph, for every state and input: proved" in text, text
        if have_icarus and have_yosys:
            assert run("build", FIRST / "lowpass.sel", "--out", out,
                       "--prove", "--strict")[0] == 0
        print("first example: built, simulated and proved; exit 0")
        good = (out / "lowpass.v").read_text()

        # the same samples from a .npz give the same Verilog
        x = json.loads((FIRST / "lowpass_data.json").read_text())["x"]
        np.savez(td / "d.npz", x=np.array(x))
        code, text = run("build", FIRST / "lowpass.sel", "--data", td / "d.npz",
                         "--out", td / "o2")
        assert code == 0, text
        assert (td / "o2" / "lowpass.v").read_text() == good
        print("data from a .npz: the same Verilog")

        # a simulation that disagrees is a failure, with the step named
        if have_icarus:
            bad = good.replace("+ 32'sd2048", "+ 32'sd2047", 1)
            assert bad != good
            (out / "lowpass.v").write_text(bad)
            state, line = cli._simulate("lowpass", out, 201)
            assert state == "failed" and "MISMATCH y at step" in line, (state, line)
            (out / "lowpass.v").write_text(good)
            print("a one-LSB change to the Verilog: " + line.splitlines()[1].strip())

        # no Icarus: said, never passed; --strict turns it into exit 3
        empty = td / "nothing"
        empty.mkdir()
        code, text = run("build", FIRST / "lowpass.sel", "--out", td / "o3",
                         path=str(empty))
        assert code == 0 and "was not simulated" in text, text
        assert "agree on every bit" not in text, text
        code, text = run("build", FIRST / "lowpass.sel", "--out", td / "o3",
                         "--strict", path=str(empty))
        assert code == 3 and "simulation did not pass" in text, text
        print("without Icarus: 'not simulated', exit 0; exit 3 under --strict")

        # a refusal is exit 1, by name, and writes no Verilog
        side = json.loads((FIRST / "lowpass.json").read_text())
        tight = {**side, "float_check": {**side["float_check"], "max_error": 1e-7}}
        (td / "lowpass.sel").write_text((FIRST / "lowpass.sel").read_text())
        (td / "lowpass.json").write_text(json.dumps(tight))
        code, text = run("build", td / "lowpass.sel", "--data",
                         FIRST / "lowpass_data.json", "--out", td / "o4")
        assert code == 1 and "lowpass: REFUSED." in text and "drifts" in text, text
        assert not (td / "o4" / "lowpass.v").exists()
        print("a bound the word cannot meet: " + text.strip()[:76])

        # what a build needs, said before anything is compiled
        code, text = run("build", td / "lowpass.sel", "--out", td / "o5")
        assert code != 0 and "lowpass_data.json: no such data file" in text, text
        (td / "lowpass.json").write_text(json.dumps(
            {k: v for k, v in side.items() if k != "data"}))
        code, text = run("build", td / "lowpass.sel", "--out", td / "o5")
        assert code != 0 and "names the stream(s) x" in text, text
        (td / "alone.sel").write_text(INTEGRATOR)
        code, text = run("build", td / "alone.sel", "--out", td / "o5")
        assert code != 0 and "no sidecar" in text, text
        print("no data, no stream, no sidecar: each said by name")

        # a proof that does not go through is not a proof and not a failure
        (td / "sum.sel").write_text(INTEGRATOR)
        (td / "sum.json").write_text(json.dumps({
            "name": "sum", "function": "sum", "streams": ["x"],
            "format": {"width": 16, "fraction": 8},
            "float_check": {"call": "sum(x)", "register": "y", "max_error": 0.01},
            "formal": {"bounds": {"x": [-1.0, 1.0]}}}))
        (td / "sum_data.json").write_text(json.dumps(
            {"x": [0.25 if t % 2 else -0.25 for t in range(51)]}))
        code, text = run("build", td / "sum.sel", "--data", td / "sum_data.json",
                         "--out", td / "o6", "--prove")
        assert code == 0 and "no overflow: not proved." in text, text
        assert "no overflow: proved" not in text, text
        code, text = run("build", td / "sum.sel", "--data", td / "sum_data.json",
                         "--out", td / "o6", "--prove", "--strict")
        assert code == 3 and "overflow" in text.splitlines()[-1], text
        nb = json.loads((td / "sum.json").read_text())
        del nb["formal"]
        (td / "sum.json").write_text(json.dumps(nb))
        code, text = run("build", td / "sum.sel", "--data", td / "sum_data.json",
                         "--out", td / "o6", "--prove")
        assert code == 0 and "no overflow: not checked" in text, text
        print("an integrator: 'not proved', exit 0; exit 3 under --strict; "
              "'not checked' with no bounds")

    tools.closing("the command line: all checks pass")


if __name__ == "__main__":
    main()
