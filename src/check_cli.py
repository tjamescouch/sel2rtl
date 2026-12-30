"""The command line, held to what it prints.

    python3 sel2rtl/src/check_cli.py

`sel2rtl build` is run as a user would run it, on examples/first and on
small programs written here, and `sel2rtl golden` on altered copies of the
module it generates, and `sel2rtl init` on programs with no sidecar. A
build that stands exits 0; a refusal and a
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


WANTS_TOOLS = ("CI", "SEL2RTL_REQUIRE_TOOLS", "SEL2RTL_REQUIRE_ICARUS")


def run(*args, path=None, **more):
    """The command as a reader's shell runs it, wherever this is running."""
    env = {k: v for k, v in os.environ.items() if k not in WANTS_TOOLS}
    env.update(more)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    if path is not None:
        env["PATH"] = path
    r = subprocess.run([sys.executable, "-m", "sel2rtl", *map(str, args)],
                       capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


INTEGRATOR = ("T = 50\n\nsum(x) = y\n"
              "  where y[t: 0..T] = y[t-1] + x[t-1]\n        y[0] = 0\n")


def golden(td, generated, have_icarus):
    """`sel2rtl golden`: a module from somewhere else, held to the program.
    The modules here are the generated one with its text altered, the way
    a second implementation differs: other names, truncation where the
    compiler rounds, an output register, a reset that was forgotten."""
    def g(dut, *more, top="my_filter", path=None):
        return run("golden", FIRST / "lowpass.sel", "--dut", dut, "--top", top,
                   "--out", td / "g", *more, path=path)

    named = ("--port", "x=din", "--port", "y=dout")
    hand = (generated.replace("module lowpass(", "module my_filter(")
            .replace("in_x", "din").replace("r_y", "dout"))
    trunc = hand.replace("p_2 + 32'sd2048", "p_2")
    late = trunc.replace(
        "output reg signed [15:0] dout\n);",
        "output reg signed [15:0] dout_q\n);\n  reg signed [15:0] dout;\n"
        "  always @(posedge clk) dout_q <= dout;")
    noreset = trunc.replace("dout <= 16'sd0;", "dout <= dout;")
    assert len({generated, hand, trunc, late, noreset}) == 5
    for nm, text in (("gen.v", generated), ("hand.v", hand), ("trunc.v", trunc),
                     ("late.v", late), ("noreset.v", noreset)):
        (td / nm).write_text(text)

    # with no simulator the vectors are still written, and nothing is claimed
    empty = td / "nothing"
    code, text = g(td / "trunc.v", *named, path=str(empty))
    assert code == 0 and "not checked: Icarus Verilog is not installed" in text, text
    assert "agrees" not in text, text
    assert g(td / "trunc.v", *named, "--strict", path=str(empty))[0] == 3
    want = [int(ln, 16) for ln in (td / "g" / "lowpass_want_y.hex").read_text().split()]
    xs = [int(ln, 16) for ln in (td / "g" / "lowpass_in_x.hex").read_text().split()]
    assert len(want) == len(xs) == 201 and want[0] == 265, (len(want), want[:2])
    assert all(0 <= v < 1 << 16 for v in want + xs)
    print("golden, no simulator: testbench and .hex vectors written, 'not "
          "checked', exit 0; exit 3 under --strict")
    if not have_icarus:
        return

    code, text = g(td / "gen.v", top="lowpass")
    assert code == 0 and "agrees on all 201 steps; worst difference 0 LSB" in text, text
    code, text = g(td / "hand.v", *named)
    assert code == 0 and "worst difference 0 LSB" in text, text
    print("golden: the generated module, and the same under other names, "
          "agree bit for bit")

    code, text = g(td / "trunc.v", *named)
    assert code == 1 and "does NOT agree" in text, text
    assert "MISMATCH y at step 0: got 264 want 265" in text, text
    assert "worst difference 4 LSB" in text, text
    code, text = g(td / "trunc.v", *named, "--tolerance", "3")
    assert code == 1, text
    code, text = g(td / "trunc.v", *named, "--tolerance", "4")
    assert code == 0 and "worst difference 4 LSB" in text, text
    rep = json.loads((td / "g" / "lowpass_golden.json").read_text())
    assert rep["state"] == "passed" and rep["worst_lsb"] == 4, rep
    print("golden: truncation where the compiler rounds is 4 LSB off; "
          "exit 1 at --tolerance 0 and 3, exit 0 at 4")

    code, text = g(td / "late.v", "--port", "x=din", "--port", "y=dout_q",
                   "--tolerance", "4")
    assert code == 1 and "does NOT agree" in text, text
    code, text = g(td / "late.v", "--port", "x=din", "--port", "y=dout_q",
                   "--tolerance", "4", "--latency", "1")
    assert code == 0 and "agrees on all 200 steps" in text, text
    print("golden: an output register fails at --latency 0 and passes at 1")

    code, text = g(td / "noreset.v", *named, "--tolerance", "60000")
    assert code == 1 and "an unknown bit" in text, text
    print("golden: a forgotten reset is caught at any tolerance (unknown bits)")

    code, text = g(td / "trunc.v")
    assert code == 1 and "did not accept" in text and "in_x" in text, text
    code, text = g(td / "trunc.v", "--port", "z=din")
    assert code != 0 and "one of x, y" in text, text
    code, text = g(td / "trunc.v", *named, "--check", "q")
    assert code != 0 and "no such register" in text, text
    side = json.loads((FIRST / "lowpass.json").read_text())
    (td / "s.json").write_text(json.dumps({**side, "schedule": {"multipliers": 1}}))
    code, text = g(td / "trunc.v", *named, "--sidecar", td / "s.json",
                   "--data", FIRST / "lowpass_data.json")
    assert code != 0 and "one step a clock" in text, text
    print("golden: a wrong port, an unknown name and a scheduled sidecar "
          "are each said by name")


def enable(td, have_icarus, have_yosys):
    """A sidecar with "enable": true, through both commands."""
    o = td / "en"
    code, text = run("build", FIRST / "lowpass.sel", "--sidecar",
                     FIRST / "lowpass_en.json", "--out", o, "--prove",
                     *(["--strict"] if have_icarus and have_yosys else []))
    assert code == 0 and "no overflow: proved" in text, text
    assert "  input en,\n" in (o / "lowpass_en.v").read_text()
    rep = json.loads((o / "lowpass_en_report.json").read_text())
    assert "enable" in rep, rep
    if have_icarus:
        g = ("golden", FIRST / "lowpass.sel", "--sidecar",
             FIRST / "lowpass_en.json", "--dut", o / "lowpass_en.v",
             "--top", "lowpass_en", "--out", o)
        code, text = run(*g, "--en", "en")
        assert code == 0 and "worst difference 0 LSB" in text, text
        code, text = run(*g)
        assert code == 1 and "does NOT agree" in text, text
    print("enable: the first example with an en port builds and proves; "
          "golden --en drives the port, and without it the module never steps")


def init(td, full):
    """`sel2rtl init`: the sidecar drafted from the program and its data,
    then built by the command with nothing edited."""
    w = td / "init"
    w.mkdir()
    (w / "lowpass.sel").write_text((FIRST / "lowpass.sel").read_text())
    (w / "d.json").write_text((FIRST / "lowpass_data.json").read_text())
    code, text = run("init", w / "lowpass.sel", "--data", w / "d.json")
    assert code == 0, text
    assert "whose no-overflow proof goes through" in text, text
    side = json.loads((w / "lowpass.json").read_text())
    assert side["streams"] == ["x"] and side["data"] == "d.json", side
    assert side["format"] == {"width": 18, "fraction": 16}, side["format"]
    assert side["formal"]["bounds"] == {"x": [-0.7, 0.7]}, side["formal"]
    code, text = run("build", w / "lowpass.sel", "--out", w / "out", "--prove",
                     *(["--strict"] if full else []))
    assert code == 0 and "no overflow: proved" in text, text
    print("init: a drafted sidecar builds as written, and its format is one "
          "whose no-overflow proof goes through")

    code, text = run("init", w / "lowpass.sel", "--data", w / "d.json")
    assert code != 0 and "already there" in text, text
    x = json.loads((w / "d.json").read_text())["x"]
    (w / "big.json").write_text(json.dumps({"x": [300 * v for v in x]}))
    code, text = run("init", w / "lowpass.sel", "--data", w / "big.json",
                     "--width", "8", "--force")
    assert code != 0 and "too narrow" in text, text

    # a learner: a constant must be named, and no format proves
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1, 1, (601, 4))
    (w / "learn.sel").write_text(
        (FIRST.parent / "slice" / "learnvec.sel").read_text())
    (w / "l.json").write_text(json.dumps(
        {"x": xs.tolist(), "yt": (xs @ [0.6, -0.3, 0.2, -0.5]).tolist()}))
    code, text = run("init", w / "learn.sel", "--data", w / "l.json")
    assert code != 0 and "nothing says what lr is" in text, text
    code, text = run("init", w / "learn.sel", "--data", w / "l.json",
                     "--const", "lr=0.05", "--width", "24")
    assert code == 0 and "was not proved at any of" in text, text
    side = json.loads((w / "learn.json").read_text())
    assert side["streams"] == [{"name": "x", "size": 4}, "yt"], side
    assert side["float_check"]["call"] == "learn(x, yt, {lr})", side
    code, text = run("build", w / "learn.sel", "--out", w / "out", "--prove")
    assert code == 0 and "no overflow: not proved." in text, text
    print("init: a learner needs its constant named; drafted with one spare "
          "bit, it builds, and no overflow is 'not proved'")

    # a value the program solves for: the selection that passes its unknown
    # to the function is found, solved once, and written as a solve block
    from example_slice import fir_data, fir_true_taps
    (w / "fir.sel").write_text((FIRST.parent / "slice" / "fir.sel").read_text())
    (w / "f.json").write_text(json.dumps(fir_data()))
    code, text = run("init", w / "fir.sel", "--data", w / "f.json", "--width", "24")
    assert code == 0 and "solved by 'fit' and baked in: h = h = [" in text, text
    side = json.loads((w / "fir.json").read_text())
    assert side["solve"] == {"target": "fit", "data": ["x", "target"],
                             "bind": {"h": "h"}}, side["solve"]
    assert "constants" not in side and side["float_check"]["call"] == "fir(x, {h})", side
    code, text = run("build", w / "fir.sel", "--out", w / "out", "--prove",
                     *(["--strict"] if full else []))
    assert code == 0 and "no overflow: proved" in text, text
    taps = json.loads((w / "out" / "fir_report.json").read_text())["solved_constants"]["h"]
    assert max(abs(a - b) for a, b in zip(taps, fir_true_taps())) < 1e-3, taps
    print("init: a filter whose taps the program solves for gets a solve "
          "block; it builds as written with the taps recovered")

    # two parameters that are entries of one unknown, k[0] and k[1]
    from example_slice import pll_data
    (w / "pll.sel").write_text((FIRST.parent / "slice" / "pll.sel").read_text())
    (w / "p.json").write_text(json.dumps(pll_data()))
    code, text = run("init", w / "pll.sel", "--data", w / "p.json", "--width", "24")
    assert code == 0, text
    side = json.loads((w / "pll.json").read_text())
    assert side["solve"]["bind"] == {"kp": "k[0]", "ki": "k[1]"}, side["solve"]
    code, text = run("build", w / "pll.sel", "--out", w / "out")
    assert code == 0 and "baked in: ki = 0.0257" in text, text
    print("init: a loop whose two gains are entries of one unknown binds "
          "each to its entry, and builds")

    # a parameter that is neither in the data nor an unknown of a selection
    (w / "odd.sel").write_text(
        (FIRST.parent / "slice" / "fir.sel").read_text()
        .replace("fir(x, h) = y", "fir(x, h, g) = y")
        .replace("fir(x, h)[t]", "fir(x, h, 2.0)[t]"))
    code, text = run("init", w / "odd.sel", "--data", w / "f.json")
    assert code != 0 and "nothing says what g is" in text, text
    print("init: a parameter no selection solves for is still asked for by name")


def links(td):
    """--link: the address hosted owaveform reads its sources from. The
    compression is held to values the lz-string library gives."""
    import hashlib

    from sel2rtl import link
    assert link.compress_uri("a") == "IZA"
    assert (link.compress_uri("hello hello hello \u00e9 \u2713 \U0001F600 hello")
            == "BYUwNmD2AEoTcrQJfUMjk1C8G4AD3bikA")
    x, s = 12345, []
    for _ in range(30000):
        x = (x * 1103515245 + 12345) % (1 << 31)
        s.append("module \n01ab\u00e9\u2713"[(x >> 16) % 14])
    assert (hashlib.sha256(link.compress_uri("".join(s)).encode()).hexdigest()
            == "c7cdaffc41e56494436900b58ebc1a62ed3f83d22b1c193d588ff6c27df839d0")
    code, text = run("build", FIRST / "lowpass.sel", "--out", td / "lk", "--link")
    assert code == 0, text
    url = next(ln.strip() for ln in text.splitlines() if "#src=" in ln)
    both = ((td / "lk" / "lowpass.v").read_text() + "\n"
            + (td / "lk" / "lowpass_tb.v").read_text())
    assert url == link.PAGE + "#src=" + link.compress_uri(both), url[:80]
    assert set(url.split("#src=")[1]) <= set(link._URI), "not URL-safe"
    code, text = run("golden", FIRST / "lowpass.sel", "--dut",
                     td / "lk" / "lowpass.v", "--top", "lowpass",
                     "--out", td / "lk", "--link")
    assert "#src=" in text, text
    print(f"--link: the compression is lz-string's on three texts; a build's "
          f"address is {len(url)} characters")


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

        # where every tool is asked for, a missing one stops the command
        some = td / "some"                  # simulators there, yosys not
        some.mkdir()
        for t in ("iverilog", "vvp"):
            (some / t).write_text("#!/bin/sh\n")
            (some / t).chmod(0o755)
        build_ = ("build", FIRST / "lowpass.sel", "--out", td / "o3b")
        gold = ("golden", FIRST / "lowpass.sel", "--dut", out / "lowpass.v",
                "--top", "lowpass", "--out", td / "o3b")
        for cmd, where, lost in ((build_, empty, "iverilog, vvp"),
                                 (gold, empty, "iverilog, vvp"),
                                 ((*build_, "--prove"), some, "yosys")):
            for env in ({"CI": "true"}, {"SEL2RTL_REQUIRE_TOOLS": "1"}):
                code, text = run(*cmd, path=str(where), **env)
                assert code == 1 and f"ERROR: {lost} not installed" in text, text
                assert not (td / "o3b").exists()
        code, text = run(*build_, path=str(empty), CI="false")
        assert code == 0 and "was not simulated" in text, text
        print("without a tool, under CI or SEL2RTL_REQUIRE_TOOLS: exit 1, "
              "before anything is compiled")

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

        golden(td, good, have_icarus)
        enable(td, have_icarus, have_yosys)
        init(td, have_icarus and have_yosys)
        links(td)

    tools.closing("the command line: all checks pass")


if __name__ == "__main__":
    main()
