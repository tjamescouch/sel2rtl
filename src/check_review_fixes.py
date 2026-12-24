"""Regression checks for review findings F228-F230, F263, F264, F288, F297, F303.

Each fails on the tree before its fix, except F229 (a table read at c and
written at c + 1), which already built and is kept as a guard."""
import os
import pathlib
import subprocess
import sys
import tempfile
import numpy as np

from sel2rtl import derive, equiv, schedule, slice as sl


def refused(fn, substr=""):
    try:
        fn()
    except sl.Refuse as e:
        if substr and substr not in str(e):
            raise AssertionError(f"expected {substr!r} in {e!r}")
        return
    raise AssertionError(f"expected Refuse({substr!r})")


# F297: scalar unknown / vector, and scalar unknown * vector
refused(lambda: derive.derive_sgd(
    "loss = @[w: R] E (((w / [1.0, 2.0]) . [1.0, 2.0] - yt)^2)\nloss via sgd(0.5)",
    ["x0", "yt"], 3, "f", init={"w": 0.7}))
refused(lambda: derive.derive_sgd(
    "loss = @[w: R] E (((w * [1.0, 2.0]) . [1.0, 2.0] - yt)^2)\nloss via sgd(0.5)",
    ["x0", "yt"], 3, "f", init={"w": 0.7}))
print("F297 OK")

# F288: mutual recursion without base is refused (not RecursionError), and negative index works
with tempfile.TemporaryDirectory() as td:
    p1 = pathlib.Path(td) / "mut.sel"
    p1.write_text("a[t: 0..3] = b[t-1] + 1\nb[t: 0..3] = a[t-1]\ny = a[3]\n")
    refused(lambda: sl.build(
        p1, {"name": "mut", "format": {"width": 32, "fraction": 16},
             "eval": "y", "steps": 1, "streams": [],
             "float_check": {"call": "y", "max_error": 1e-4}},
        pathlib.Path(td) / "out1", {}))

    p2 = pathlib.Path(td) / "neg.sel"
    p2.write_text("x[t: 0..3] = x[t-1] + 1\nx[0] = 2\ny = x[-1]\n")
    r2 = sl.build(
        p2, {"name": "neg", "format": {"width": 32, "fraction": 16},
             "eval": "y", "steps": 1, "streams": [],
             "float_check": {"call": "y", "max_error": 1e-4}},
        pathlib.Path(td) / "out2", {})
    assert abs(r2["max_error_vs_sel"]) < 1e-6, r2
print("F288 OK")

# F264: scheduled build with all-zero weight proves
with tempfile.TemporaryDirectory() as td:
    p_z_sel = pathlib.Path(td) / "z.sel"
    p_z_sel.write_text("f(c) = p where p[t: 0..3] = 0.0 * p[t-1] + c[t-1][0], p[0] = 0\n")
    sc_z = {"name": "z", "function": "f", "format": {"width": 18, "fraction": 11},
            "streams": [{"name": "c", "size": 1}], "steps": 3,
            "schedule": {"multipliers": 1, "dividers": 1},
            "float_check": {"call": "f(c)", "register": "p", "max_error": 0.01}}
    out_z = pathlib.Path(td) / "out_z"
    sl.build(p_z_sel, sc_z, out_z, {"c": [[0.5], [0.25], [0.125]]})
    pr = equiv.prove_build(p_z_sel, sc_z, out_z)
    assert pr["status"] == "proved", pr
print("F264 OK")

# F263: scheduled table read with repeated/sparse rows proves
with tempfile.TemporaryDirectory() as td:
    p_id_sel = pathlib.Path(td) / "tid.sel"
    p_id_sel.write_text("pick(c) = T onehot(c[0], 4)\n")
    sc_id = {"name": "tid", "eval": "pick(c)", "format": {"width": 18, "fraction": 11},
             "streams": [{"name": "c", "size": 1}], "steps": 2,
             "constants": {"T": np.eye(4).tolist()},
             "schedule": {"multipliers": 1, "dividers": 1},
             "float_check": {"call": "pick(c)", "max_error": 0.01}}
    out_id = pathlib.Path(td) / "out_id"
    sl.build(p_id_sel, sc_id, out_id, {"c": [[0.0], [2.0]]})
    pr = equiv.prove_build(p_id_sel, sc_id, out_id)
    assert pr["status"] == "proved", pr
print("F263 OK")

# F230: onehot over as many positions as format reaches builds
with tempfile.TemporaryDirectory() as td:
    p_oh = pathlib.Path(td) / "oh.sel"
    p_oh.write_text("f(c) = y where y[t: 0..3] = 0.5 * y[t-1] + 0.25 * (onehot(c[t-1], 8)[7]), y[0] = 0\n")
    r_oh = sl.build(
        p_oh, {"name": "oh", "function": "f", "format": {"width": 16, "fraction": 12},
               "streams": ["c"], "steps": 4,
               "float_check": {"call": "f(c)", "register": "y", "max_error": 0.01}},
        pathlib.Path(td) / "out_oh", {"c": [0.0, 7.0, 3.0, 7.0]})
    assert r_oh["max_error_vs_sel"] < 0.01
print("F230 OK")

# F229: table read at c and written at c + 1
with tempfile.TemporaryDirectory() as td:
    p_tb = pathlib.Path(td) / "tb.sel"
    p_tb.write_text(
        "f(c) = p where p[t: 0..9] = 0.0 * p[t-1] + sum(n[t-1] onehot(c[t-1], 3)), "
        "n[t: 0..9] = n[t-1] + reshape([1.0], 1, 1) * reshape(onehot(c[t-1] + 1, 3), 1, 3), "
        "p[0] = 0, n[0] = zeros(1, 3)\n")
    r_tb = sl.build(
        p_tb, {"name": "tb", "function": "f", "format": {"width": 18, "fraction": 11},
               "streams": ["c"], "steps": 9, "tables": ["n"],
               "float_check": {"call": "f(c)", "register": "p", "max_error": 0.01}},
        pathlib.Path(td) / "out_tb", {"c": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0]})
    assert r_tb["max_error_vs_sel"] < 0.01
print("F229 OK")

# F228: rom in interleave, op_grad, and constants_below_lsb
d_rom = sl.read_function(
    "a(c) = y where y[t: 0..3] = 0.5 * y[t-1] + 0.5 * (T onehot(c[t-1], 4))[0], y[0] = 0",
    "a", ["c"], {"T": np.ones((2, 4))}, 18, 11, "arom")
d_il, _ = sl.interleave_rewrite(d_rom, 3)
assert d_il is not None
d_gr = sl.read_eval_function(
    "g(w, c) = '[w] ((w[0] - (T onehot(c[0], 4))[0])^2)",
    "g(w, c)", [{"name": "w", "size": 1}, {"name": "c", "size": 1}],
    {"T": np.ones((2, 4))}, 18, 11, "grom")
assert d_gr is not None
print("F228 OK")

# F303: sel2rtl init refuses expression body instead of blaming wrap
with tempfile.TemporaryDirectory() as td:
    p_init = pathlib.Path(td) / "lp.sel"
    p_init.write_text("lp(x) = 4 * y where y[t: 0..9] = y[t-1] + 0.125 * (x[t-1] - y[t-1]), y[0] = 0\n")
    np.savez(pathlib.Path(td) / "lp.npz", x=np.sin(np.arange(10) * 0.1))
    # the child finds sel2rtl where this script did, installed or not
    here = str(pathlib.Path(__file__).resolve().parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [here] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}
    proc = subprocess.run(
        [sys.executable, "-m", "sel2rtl", "init", str(p_init), "--data", str(pathlib.Path(td) / "lp.npz")],
        capture_output=True, text=True, env=env)
    assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
    assert "wraps" not in proc.stdout
    assert "expression" in proc.stdout, proc.stdout
print("F303 OK")
