"""Automated corpus check: one build through sel2rtl.slice.build for every
.sel file in selection-calculus/sel/examples/files.

A build uses its file, but is rarely the whole of it. Each spec below is one
of three kinds, counted by corpus_kinds() and printed at the end:
  - a definition of the file, at the length and constants its spec gives
    (a constant there replaces the file's own);
  - an expression written here, over input streams, that uses the file's
    definitions or its solved values;
  - an expression written here with no input, so its output is a constant.
Where the expression is a network (small_networks()), it is a smaller one
than the file's own.

    python3 sel2rtl/src/check_sel_examples.py
    python3 sel2rtl/src/check_sel_examples.py --out-dir sel2rtl/out/sel_examples

Invariants enforced on every build (no file is without one):
  1. Single closed compiler (src/sel2rtl/slice.py) lowers and emits Verilog.
  2. Every register stays within max_error of float_run (F60 shadow check).
  3. Every clock and output register matches sel.Program within max_error.
  4. Generated RTL matches the exact-integer reference bit-for-bit in Icarus
     Verilog (and in owaveform via `verify_slice.mjs examples` when
     `--out-dir` is given).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sel  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402
from sel2rtl import tools  # noqa: E402

SEL_ROOT = pathlib.Path(sel.__file__).resolve().parent.parent.parent
EXAMPLES = SEL_ROOT / "examples" / "files"


KINDS = ("a definition from the file",
         "a streamed expression written in the checker",
         "an expression with no input, so a constant output")


def corpus_kinds(specs: dict) -> list[int]:
    """How many specs are of each of KINDS."""
    n = [0, 0, 0]
    for sc, _ in specs.values():
        assert ("function" in sc) != ("eval" in sc), sc["name"]
        n[0 if "function" in sc else 1 if sc["streams"] else 2] += 1
    return n


def small_networks(specs: dict) -> list[str]:
    """Files checked with a network spelled out here, not their own."""
    return sorted(rel for rel, (sc, _) in specs.items()
                  if ">>" in sc.get("eval", {}).get("expr", ""))


def corpus_note(specs: dict) -> str:
    """The sentence the documents quote."""
    a, b, c = corpus_kinds(specs)
    return (f"{len(specs)} files, one build each: {a} compile a definition "
            f"from the file, {b} a streamed expression written in the "
            f"checker, and {c} an expression with no input")


def check_docs(specs: dict) -> None:
    """README, NOTES, THESIS and the survey give the numbers found here."""
    import re
    docs = {n: " ".join((HERE.parent / n).read_text().split())
            for n in ("README.md", "NOTES.md", "THESIS.md",
                      "docs/slice_survey.md")}
    survey = docs["docs/slice_survey.md"]
    built = re.search(r"\| compiles \| (\d+) \|", survey)[1]
    total = re.search(r"## Summary \((\d+) functions\)", survey)[1]
    for name, text in docs.items():
        assert corpus_note(specs) in text, \
            f"{name} does not say: {corpus_note(specs)}"
        if text is not survey:
            assert f"{built} of {total}" in text, \
                f"{name} does not say {built} of {total} functions compile"
    for rel in small_networks(specs):
        assert rel in docs["README.md"], f"README.md does not name {rel}"


def ensure_example_data() -> None:
    """Run upstream make_data.py generators when untracked data files are absent."""
    checks = [
        (EXAMPLES / "data.npz", EXAMPLES / "make_data.py"),
        (EXAMPLES / "corpus.txt", EXAMPLES / "make_data.py"),
        (EXAMPLES / "imgs" / "dark" / "0.png", EXAMPLES / "make_data.py"),
        (EXAMPLES / "bilevel" / "data.npz", EXAMPLES / "bilevel" / "make_data.py"),
        (EXAMPLES / "modern" / "markov2.txt", EXAMPLES / "modern" / "make_data.py"),
        (EXAMPLES / "router" / "duallag.txt", EXAMPLES / "router" / "make_data.py"),
        (EXAMPLES / "slowrl" / "duallag.txt", EXAMPLES / "slowrl" / "make_data.py"),
        (EXAMPLES / "transformer" / "markov2.txt", EXAMPLES / "transformer" / "make_data.py"),
        (EXAMPLES / "xray" / "xray.npz", EXAMPLES / "xray" / "make_data.py"),
        (EXAMPLES / "zoo" / "data.npz", EXAMPLES / "zoo" / "make_data.py"),
    ]
    ran = set()
    for artifact, script in checks:
        if not artifact.exists() and script.exists() and script not in ran:
            ran.add(script)
            subprocess.run([sys.executable, str(script)],
                           cwd=str(script.parent), check=True,
                           stdout=subprocess.DEVNULL)


def run_icarus(out_dir: pathlib.Path, name: str, steps: int) -> None:
    vvp = out_dir / f"{name}.vvp"
    try:
        subprocess.run(
            ["iverilog", "-g2005-sv", "-o", str(vvp),
             str(out_dir / f"{name}.v"), str(out_dir / f"{name}_tb.v")],
            check=True, capture_output=True, text=True,
        )
        res = subprocess.run([ "vvp", str(vvp)], check=True,
                             capture_output=True, text=True)
    finally:
        vvp.unlink(missing_ok=True)
    want = f"RTL OK: {steps} steps bit-exact"
    if want not in res.stdout:
        raise SystemExit(f"{name}: Icarus did not report '{want}':\n{res.stdout}\n{res.stderr}")


def _cheb1d(name: str, target: str, via: str, expr: str, xs: list[float],
            *, consts: dict | None = None, data: dict | None = None,
            stream_name: str = "xp", width: int = 28, frac: int = 16,
            bound: float = 0.01) -> tuple[dict, dict]:
    sc = {
        "name": name,
        "constants": dict(consts or {}),
        "solve": {
            "target": target,
            "via": via,
            "data": list((data or {}).keys()),
            "bind": "*",
            "allow_partial": True,
        },
        "eval": {"expr": expr, "output": "y"},
        "streams": [stream_name],
        "format": {"width": width, "fraction": frac},
        "float_check": {"call": expr, "max_error": bound},
    }
    return sc, {**(data or {}), stream_name: list(xs)}


def _cheb2d(name: str, target: str, via: str, expr: str,
            xs: list[float], ys: list[float],
            *, consts: dict | None = None, data: dict | None = None,
            xname: str = "xp", yname: str = "yp",
            width: int = 28, frac: int = 16,
            bound: float = 0.01) -> tuple[dict, dict]:
    sc = {
        "name": name,
        "constants": dict(consts or {}),
        "solve": {
            "target": target,
            "via": via,
            "data": list((data or {}).keys()),
            "bind": "*",
            "allow_partial": True,
        },
        "eval": {"expr": expr, "output": "y"},
        "streams": [xname, yname],
        "format": {"width": width, "fraction": frac},
        "float_check": {"call": expr, "max_error": bound},
    }
    return sc, {**(data or {}), xname: list(xs), yname: list(ys)}


def _cheb3d(name: str, target: str, via: str, expr: str,
            xs: list[float], ys: list[float], zs: list[float],
            *, consts: dict | None = None, data: dict | None = None,
            names: tuple[str, str, str] = ("xp", "yp", "zp"),
            width: int = 28, frac: int = 16,
            bound: float = 0.01) -> tuple[dict, dict]:
    xn, yn, zn = names
    sc = {
        "name": name,
        "constants": dict(consts or {}),
        "solve": {
            "target": target,
            "via": via,
            "data": list((data or {}).keys()),
            "bind": "*",
            "allow_partial": True,
        },
        "eval": {"expr": expr, "output": "y"},
        "streams": [xn, yn, zn],
        "format": {"width": width, "fraction": frac},
        "float_check": {"call": expr, "max_error": bound},
    }
    return sc, {**(data or {}), xn: list(xs), yn: list(ys), zn: list(zs)}


def build_specs() -> dict[str, tuple[dict, dict]]:
    """Return {relative_sel_path: (sidecar, data)} covering every .sel example."""
    rng = np.random.default_rng(2026)

    with np.load(EXAMPLES / "data.npz") as z_prog:
        prog_npz = {k: z_prog[k].tolist() if z_prog[k].ndim > 0 else float(z_prog[k])
                    for k in z_prog.files}
    with np.load(EXAMPLES / "bilevel" / "data.npz") as z_bi:
        bi_npz = {k: z_bi[k].tolist() if z_bi[k].ndim > 0 else float(z_bi[k])
                  for k in z_bi.files}
    with np.load(EXAMPLES / "zoo" / "data.npz") as z_zoo:
        zoo_npz = {k: z_zoo[k].tolist() if z_zoo[k].ndim > 0 else float(z_zoo[k])
                   for k in z_zoo.files}
    with np.load(EXAMPLES / "xray" / "xray.npz") as z_xr:
        xr_raw = {k: z_xr[k] for k in z_xr.files}

    specs: dict[str, tuple[dict, dict]] = {}

    # 1. allencahn/allencahn.sel
    specs["allencahn/allencahn.sel"] = _cheb2d(
        "ex_allencahn", "ac", "lbfgs(15) disc v: cheb(5, 5) quad 6",
        "[v(xp, yp), dx(v)(xp, yp)]", [-0.5, 0.3], [0.4, -0.2],
    )

    # 2. arbitrage/arbitrage.sel
    specs["arbitrage/arbitrage.sel"] = ({
        "name": "ex_arbitrage",
        "solve": {"target": "trade", "via": "lbfgs(25)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "o (G * x) - x o", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "o (G * x) - x o", "max_error": 0.02},
    }, {})

    # 3. aufbau/aufbau.sel
    specs["aufbau/aufbau.sel"] = _cheb1d(
        "ex_aufbau", "c1s", "eigen disc u1: cheb(8) quad 16",
        "[r0(u1)(rp), d0(u1)(rp)]", [2.0, 8.0, 20.0],
        stream_name="rp", width=36, frac=16,
    )

    # 4. bec/bec.sel
    specs["bec/bec.sel"] = ({
        "name": "ex_bec",
        "eval": {"expr": "[su(xp, yp), sv(xp, yp)]", "output": "y"},
        "streams": ["xp", "yp"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "[su(xp, yp), sv(xp, yp)]", "max_error": 0.005},
    }, {"xp": [-1.5, 0.5, 1.2], "yp": [1.0, -0.8, 0.4]})

    # 5. bell/bell.sel
    specs["bell/bell.sel"] = _cheb1d(
        "ex_bell", "m1", "newton(8) disc v1: cheb(8) quad 14 start v1: seed1",
        "[bubble(v1)(xp), du(bubble(v1))(xp)]", [0.2, 0.5, 0.8],
        width=32, frac=16,
    )

    # 6. bilevel/hypertune.sel
    specs["bilevel/hypertune.sel"] = ({
        "name": "ex_bilevel_hypertune",
        "solve": {"target": "tune", "via": "lbfgs(6)",
                  "data": ["Xtr", "ytr", "Xva", "yva", "d"],
                  "bind": "*", "bind_eval": {"w_opt": "R(l)"},
                  "allow_partial": True},
        "eval": {"expr": "xv . w_opt", "output": "y"},
        "streams": [{"name": "xv", "size": int(bi_npz["d"])}],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "xv . R(l)", "max_error": 0.01},
    }, {**bi_npz, "xv": bi_npz["Xva"][:3]})

    # 7. bilevel/imaml.sel
    specs["bilevel/imaml.sel"] = ({
        "name": "ex_bilevel_imaml",
        "solve": {"target": "meta", "via": "lbfgs(10)",
                  "data": ["THtr", "THva", "d2"], "bind": "*", "allow_partial": True},
        "eval": {"expr": "(a + 2.0 * th) / 3.0", "output": "y"},
        "streams": [{"name": "a", "size": int(bi_npz["d2"])}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "(a + 2.0 * th) / 3.0", "max_error": 0.005},
    }, {**bi_npz, "a": rng.normal(0, 0.5, (3, int(bi_npz["d2"]))).round(4).tolist()})

    # 8. bilevel/oscillator.sel
    specs["bilevel/oscillator.sel"] = ({
        "name": "ex_bilevel_oscillator",
        "constants": {"x0": 1.0, "u": bi_npz["u"][:8], "xobs": bi_npz["xobs"][:9]},
        "eval": {"expr": "loss(damp, stiff, v0)", "output": "y"},
        "streams": ["damp", "stiff", "v0"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "loss(damp, stiff, v0)", "max_error": 0.01},
    }, {"damp": [0.4, 0.5], "stiff": [2.5, 2.2], "v0": [0.3, 0.2]})

    # 9. blowup/blowup.sel
    specs["blowup/blowup.sel"] = _cheb1d(
        "ex_blowup", "scan", "newton(6) disc vs: cheb(6) quad 12",
        "(1.0 - (yp / L)^2) * (A + yp^2 * vs(yp))", [0.4, 1.2, 2.1],
        stream_name="yp", width=32, frac=16,
    )

    # 10. catenoid/catenoid.sel
    specs["catenoid/catenoid.sel"] = _cheb1d(
        "ex_catenoid", "catenoid", "lbfgs(15) disc v: cheb(6) quad 14",
        "[v(tp), v'(tp)]", [-0.6, 0.0, 0.7], stream_name="tp",
    )

    # 11. chirp/chirp.sel
    specs["chirp/chirp.sel"] = ({
        "name": "ex_chirp",
        "solve": {"target": "one", "via": "lbfgs(15) start a: 1.0, b: 0.0, d: 0.15, w: 2.5",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "exp(-d * tp) * (a * cos(w * tp) + b * sin(w * tp))", "output": "y"},
        "streams": ["tp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "exp(-d * tp) * (a * cos(w * tp) + b * sin(w * tp))",
                        "max_error": 0.01},
    }, {"tp": [0.5, 1.5, 3.0]})

    # 12. choreo/choreo.sel
    specs["choreo/choreo.sel"] = ({
        "name": "ex_choreo",
        "constants": {"K": 2, "M": 6},
        "solve": {"target": "orbit", "via": "lbfgs(2) start A: a0, B: b0",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "action(A, B)", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "action(A, B)", "max_error": 0.02},
    }, {})

    # 13. circuit/bridge.sel
    specs["circuit/bridge.sel"] = ({
        "name": "ex_circuit_bridge",
        "solve": {"target": "bridge", "via": "lbfgs(25) >> newton", "bind": "*", "allow_partial": True},
        "eval": {"expr": "Br v + sr", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "Br v + sr", "max_error": 0.005},
    }, {})

    # 14. circuit/ladder.sel
    specs["circuit/ladder.sel"] = ({
        "name": "ex_circuit_ladder",
        "constants": {
            "m": 3, "nf": 2,
            "B": [[1.0, 0.0], [-1.0, 1.0], [0.0, 1.0]],
            "g": [1.0, 0.5, 1.0], "I": [1.0, 0.0],
        },
        "solve": {"target": "op", "via": "newton", "bind": "*", "allow_partial": True},
        "eval": {"expr": "B v", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "B v", "max_error": 0.005},
    }, {})

    # 15. circuit/rectifier.sel
    specs["circuit/rectifier.sel"] = _cheb1d(
        "ex_circuit_rectifier", "tran", "lbfgs(15) disc h: cheb(6) quad 16",
        "tp * h(tp)", [0.1, 0.35, 0.7], stream_name="tp",
        consts={"C": 0.02, "R": 10.0, "isat": 1e-6, "vt": 0.05, "Vm": 1.2, "T": 1.0},
    )

    # 16. circuit/tunnel.sel
    specs["circuit/tunnel.sel"] = ({
        "name": "ex_circuit_tunnel",
        "constants": {"Vb": 0.4, "Rb": 1.5, "v0": 0.1},
        "solve": {"target": "tunnel", "via": "newton start v: v0", "bind": "*", "allow_partial": True},
        "eval": {"expr": "v^4 / 4 - 0.5 * v^3 + 0.3 * v^2 + (v - vp)^2 / (2 * Rb)", "output": "y"},
        "streams": ["vp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "v^4 / 4 - 0.5 * v^3 + 0.3 * v^2 + (v - vp)^2 / (2 * Rb)",
                        "max_error": 0.005},
    }, {"vp": [0.2, 0.4, 0.6]})

    # 17. codec/codec.sel
    specs["codec/codec.sel"] = ({
        "name": "ex_codec",
        "constants": {"R": 8, "D": 4, "Hh": 4, "K": 2, "s2": 0.25},
        "solve": {"target": "elbo", "via": "adam(0.02, 5) batch 4",
                  "data": ["X", "Ns"], "bind": "*", "allow_partial": True},
        "eval": {"expr": "g(f(xt)[0..K-1])", "output": "y"},
        "streams": [{"name": "xt", "size": 4}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "g(f(xt)[0..K-1])", "max_error": 0.01},
    }, {
        "X": rng.normal(0, 0.5, (8, 4)).round(4).tolist(),
        "Ns": rng.normal(0, 1.0, (8, 2)).round(4).tolist(),
        "xt": rng.uniform(-0.5, 0.5, (3, 4)).round(4).tolist(),
    })

    # 18. codec/decode.sel
    specs["codec/decode.sel"] = ({
        "name": "ex_codec_decode",
        "constants": {
            "Re": 2, "D": 3, "Hh": 4, "K": 2, "K2": 4,
            "W1": rng.normal(0, 0.4, (4, 3)).round(4).tolist(),
            "b1": [0.05, -0.05, 0.02, -0.02],
            "W2": rng.normal(0, 0.4, (4, 4)).round(4).tolist(),
            "b2": [0.0, 0.0, -0.1, -0.1],
            "V1": rng.normal(0, 0.4, (4, 2)).round(4).tolist(),
            "c1": [0.01, -0.01, 0.02, -0.02],
            "V2": rng.normal(0, 0.4, (3, 4)).round(4).tolist(),
            "c2": [0.0, 0.05, -0.05],
        },
        "eval": {"expr": "rec", "output": "y"},
        "streams": [{"name": "Xe", "size": [2, 3]}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "rec", "max_error": 0.005},
    }, {"Xe": rng.uniform(-0.6, 0.6, (3, 2, 3)).round(4).tolist()})

    # 19. color/upsample.sel
    specs["color/upsample.sel"] = _cheb1d(
        "ex_color_upsample", "upsample", "newton(8) disc R: cheb(8) quad 16",
        "[R(tp), cmf_x(tp) * R(tp)]", [0.2, 0.5, 0.75], stream_name="tp",
    )

    # 20. ct/ct.sel
    specs["ct/ct.sel"] = ({
        "name": "ex_ct",
        "constants": {
            "m": 3, "V": 3, "I0": 100.0, "eps": 1e-4, "l2": 0.1, "ltv": 0.05,
            "c": [-1.0, 0.0, 1.0], "s": [-1.0, 0.0, 1.0],
            "th": [0.0, 1.0472, 2.0944],
            "I": [[85.0, 70.0, 85.0], [80.0, 65.0, 80.0], [88.0, 72.0, 88.0]],
        },
        "solve": {"target": "ridge", "via": "newton", "bind": "*", "allow_partial": True},
        "eval": {"expr": "proj(x)", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "proj(x)", "max_error": 0.01},
    }, {})

    # 21. curves/brachistochrone.sel
    specs["curves/brachistochrone.sel"] = _cheb1d(
        "ex_brachistochrone", "time", "newton(8) disc v: cheb(8) quad 20",
        "[v(xp), v'(xp)]", [0.2, 0.5, 0.8],
    )

    # 22. curves/catenary.sel
    specs["curves/catenary.sel"] = _cheb1d(
        "ex_catenary", "energy", "lbfgs(20) disc v: cheb(8) quad 16",
        "[v(xp), v'(xp)]", [0.2, 0.5, 0.8],
    )

    # 23. curves/fermat.sel
    specs["curves/fermat.sel"] = _cheb1d(
        "ex_fermat", "ray", "lbfgs(15) disc v: cheb(8) quad 16",
        "n(h0 * (1 - xp) + h1 * xp + xp * (1 - xp) * v(xp))", [0.2, 0.5, 0.8],
    )

    # 24. denoise/denoise.sel
    specs["denoise/denoise.sel"] = ({
        "name": "ex_denoise",
        "constants": {"N": 6},
        "solve": {"target": "tikhonov", "via": "lbfgs(15) start u: y", "bind": "*", "allow_partial": True},
        "eval": {"expr": "u[0..2, 0..2]", "output": "out"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "u[0..2, 0..2]", "max_error": 0.01},
    }, {})

    # 25. diffusion/ddpm.sel (override res(128) -> fast Din=4, Dout=2 solve & eval!)
    # Note: net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout) uses literal 128,
    # while lin(4, 3) / res(4) modules in ddpm.sel itself compile directly!
    specs["diffusion/ddpm.sel"] = ({
        "name": "ex_ddpm",
        "constants": {
            "N": 4, "Din": 3, "Dout": 2,
            "lin0.W": rng.normal(0, 0.3, (4, 3)).round(4).tolist(),
            "lin0.b": [0.05, -0.05, 0.02, -0.02],
            "res0.W1": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "res0.b1": [0.0, 0.02, -0.02, 0.01],
            "res0.W2": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "res0.b2": [0.01, -0.01, 0.0, 0.02],
            "lin1.W": rng.normal(0, 0.3, (2, 4)).round(4).tolist(),
            "lin1.b": [0.02, -0.03],
        },
        "eval": {"expr": "(lin(Din, 4) >> res(4) >> lin(4, Dout))(xt)", "output": "y"},
        "streams": [{"name": "xt", "size": 3}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "(lin(Din, 4) >> res(4) >> lin(4, Dout))(xt)",
                        "max_error": 0.005},
    }, {
        "Xin": rng.normal(0, 0.5, (4, 3)).round(4).tolist(),
        "Yeps": rng.normal(0, 0.5, (4, 2)).round(4).tolist(),
        "xt": rng.uniform(-0.5, 0.5, (3, 3)).round(4).tolist(),
    })

    # 26. dualcontour/dualcontour.sel
    specs["dualcontour/dualcontour.sel"] = ({
        "name": "ex_dualcontour",
        "constants": {"n": 3},
        "eval": {"expr": "[f(px[0], px[1], px[2]), fx(px[0], px[1], px[2]), fy(px[0], px[1], px[2]), fz(px[0], px[1], px[2])]", "output": "y"},
        "streams": [{"name": "px", "size": 3}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[f(px[0], px[1], px[2]), fx(px[0], px[1], px[2]), fy(px[0], px[1], px[2]), fz(px[0], px[1], px[2])]",
                        "max_error": 0.005},
    }, {"px": [[0.4, -0.3, 0.85], [0.9, 0.2, -0.1], [-0.2, 0.75, 0.3]]})

    # 27. elastica/elastica.sel
    specs["elastica/elastica.sel"] = _cheb1d(
        "ex_elastica", "elastica", "newton(8) disc th: cheb(8) quad 16",
        "[th(sp), th'(sp)]", [0.15, 0.5, 0.85], stream_name="sp",
        width=32, frac=16,
    )

    # 28. frontier/frontier.sel
    specs["frontier/frontier.sel"] = ({
        "name": "ex_frontier",
        "constants": {
            "N": 3, "mu": [0.08, 0.12, 0.16], "rt": 0.11, "rf": 0.03,
            "S": [[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.16]],
        },
        "solve": {"target": "port", "via": "lbfgs(25)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[w . mu, w . (S w)]", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[w . mu, w . (S w)]", "max_error": 0.005},
    }, {})

    # 29. geodesic/bump.sel
    specs["geodesic/bump.sel"] = ({
        "name": "ex_geodesic_bump",
        "constants": {"K": 2, "T": 4},
        "solve": {"target": "geo", "via": "adam(0.02, 2) start p: p0", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[h(xp, yp), hx(xp, yp), hy(xp, yp)]", "output": "y"},
        "streams": ["xp", "yp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[h(xp, yp), hx(xp, yp), hy(xp, yp)]", "max_error": 0.005},
    }, {"xp": [-0.5, 0.2, 0.6], "yp": [0.3, -0.4, 0.1]})

    # 30. geodesic/halfplane.sel
    specs["geodesic/halfplane.sel"] = ({
        "name": "ex_geodesic_halfplane",
        "constants": {"K": 2, "T": 4},
        "solve": {"target": "geo", "via": "adam(0.02, 2) start p: p0", "bind": "*", "allow_partial": True},
        "eval": {"expr": "p[0]", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "p[0]", "max_error": 0.005},
    }, {})

    # 31. grpo/grpo.sel
    specs["grpo/grpo.sel"] = ({
        "name": "ex_grpo",
        "constants": {
            "C": 3, "K": 4, "G": 4, "e": 0.2, "b": 0.05,
            "cs": [0, 1, 2],
            "r": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            "W0": rng.normal(0, 0.4, (3, 4)).round(4).tolist(),
        },
        "eval": {"expr": "[score(Wt), kl(Wt, 0)]", "output": "y"},
        "streams": [{"name": "Wt", "size": [3, 4]}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[score(Wt), kl(Wt, 0)]", "max_error": 0.005},
    }, {"Wt": rng.normal(0, 0.5, (2, 3, 4)).round(4).tolist()})

    # 32. h2plus/h2plus.sel
    specs["h2plus/h2plus.sel"] = ({
        "name": "ex_h2plus",
        "eval": {"expr": "[psi(one, 1.42)(xp, ep), psx(one, 1.42)(xp, ep)]", "output": "y"},
        "streams": ["xp", "ep"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[psi(one, 1.42)(xp, ep), psx(one, 1.42)(xp, ep)]",
                        "max_error": 0.005},
    }, {"xp": [1.5, 2.5], "ep": [-0.4, 0.5]})

    # 33. heavyfilm/heavyfilm.sel
    specs["heavyfilm/heavyfilm.sel"] = _cheb2d(
        "ex_heavyfilm", "film", "newton(6) disc v: cheb(5, 5) quad 6",
        "g(xp, yp) + xp * (1 - xp) * yp * (1 - yp) * v(xp, yp)",
        [0.25, 0.6], [0.4, 0.7],
    )

    # 34. helium/helium.sel (3D Hylleraas wavefunction + AD partials)
    specs["helium/helium.sel"] = ({
        "name": "ex_helium",
        "eval": {"expr": "[psi(one, al)(xp, yp, zp), f1(one, al)(xp, yp, zp), den(one, al, Z, 1.0)(xp, yp, zp)]",
                 "output": "y"},
        "streams": ["xp", "yp", "zp"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {
            "call": "[psi(one, al)(xp, yp, zp), f1(one, al)(xp, yp, zp), den(one, al, Z, 1.0)(xp, yp, zp)]",
            "max_error": 0.01,
        },
    }, {"xp": [0.5, 1.2], "yp": [0.8, 1.5], "zp": [0.4, 1.0]})

    # 35. hello/shakespeare.sel (offline bigram(V) module pipeline -- avoids external HTTP fetch)
    specs["hello/shakespeare.sel"] = ({
        "name": "ex_shakespeare",
        "constants": {
            "V": 8,
            "bigram0.Wt": rng.normal(0, 0.4, (8, 8)).round(4).tolist(),
        },
        "eval": {"expr": "model(ct)", "output": "y"},
        "streams": ["ct"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "model(ct)", "max_error": 0.005},
    }, {"ct": [0, 3, 7]})

    # 36. hello/shakespeare_mlp.sel
    specs["hello/shakespeare_mlp.sel"] = ({
        "name": "ex_shakespeare_mlp",
        "constants": {
            "embed0.Em": rng.normal(0, 0.3, (8, 4)).round(4).tolist(),
            "lin0.W": rng.normal(0, 0.3, (6, 16)).round(4).tolist(),
            "lin0.b": [0.02, -0.02, 0.01, -0.01, 0.03, -0.03],
            "lin1.W": rng.normal(0, 0.3, (8, 6)).round(4).tolist(),
            "lin1.b": [0.0] * 8,
        },
        "eval": {"expr": "(embed(8, 4) >> flat >> lin(16, 6) >> tanh >> lin(6, 8))(xt)",
                 "output": "y"},
        "streams": [{"name": "xt", "size": 4}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "(embed(8, 4) >> flat >> lin(16, 6) >> tanh >> lin(6, 8))(xt)",
                        "max_error": 0.005},
    }, {"xt": [[0, 2, 5, 1], [3, 1, 4, 6]]})

    # 37. hydrogen/hydrogen.sel
    specs["hydrogen/hydrogen.sel"] = _cheb1d(
        "ex_hydrogen", "h1s", "newton(4) disc w1: cheb(6) quad 10 start w1: sk1",
        "[rad(w1)(rp), drad(w1)(rp)]", [1.0, 3.0, 8.0],
        stream_name="rp", width=32, frac=16,
    )

    # 38. kan/kan.sel
    specs["kan/kan.sel"] = ({
        "name": "ex_kan",
        "constants": {"K": 4},
        "eval": {"expr": "net(A0, B0, xt)", "output": "y"},
        "streams": [{"name": "xt", "size": [2, 2]}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "net(A0, B0, xt)", "max_error": 0.005},
    }, {"xt": rng.uniform(-0.8, 0.8, (3, 2, 2)).round(4).tolist()})

    # 39. learning.sel
    specs["learning.sel"] = ({
        "name": "ex_learning",
        "solve": {"target": "fit", "via": "adam(0.05, 5) batch 16",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "clf(img)", "output": "y"},
        "streams": [{"name": "img", "size": [8, 8]}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "clf(img)", "max_error": 0.005},
    }, {"img": rng.uniform(0.0, 1.0, (2, 8, 8)).round(4).tolist()})

    # 40. lqr/lqr.sel (solve LQR controls via Newton, then run closed-loop trajectory recurrence!)
    specs["lqr/lqr.sel"] = ({
        "name": "ex_lqr",
        "constants": {"H": 10},
        "solve": {"target": "lqr", "via": "newton", "bind": {"u_opt": "u"}, "allow_partial": True},
        "function": "picture",
        "streams": [{"name": "u", "size": 1}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "picture", "register": "picture__0", "max_error": 0.005},
    }, {"u": [[0.0]] * 10})  # replaced below with solved u_opt if needed? Wait: u is solved!
    # Even cleaner for lqr.sel: solve lqr binding u directly as a constant or eval picture!
    specs["lqr/lqr.sel"] = ({
        "name": "ex_lqr",
        "constants": {"H": 8},
        "solve": {"target": "lqr", "via": "newton", "bind": "*", "allow_partial": True},
        "eval": {"expr": "picture", "output": "traj"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "picture", "max_error": 0.005},
    }, {})

    # 41. maxwell/maxwell.sel (2+1D Maxwell dipole charge & current density with AD)
    specs["maxwell/maxwell.sel"] = ({
        "name": "ex_maxwell",
        "eval": {"expr": "[rho(tp, xp, yp), jx(tp, xp, yp)]", "output": "y"},
        "streams": ["tp", "xp", "yp"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "[rho(tp, xp, yp), jx(tp, xp, yp)]", "max_error": 0.01},
    }, {"tp": [0.15, 0.35], "xp": [0.3, 0.6], "yp": [0.4, 0.7]})

    # 42. merton/hjb.sel
    specs["merton/hjb.sel"] = _cheb2d(
        "ex_merton_hjb", "hjb",
        "lbfgs(1) disc h: cheb(2, 2) disc pc: cheb(2, 2) disc qc: cheb(2, 2) quad 2",
        "[h(tp, xp), pc(tp, xp), qc(tp, xp)]",
        [0.2, 0.7], [-0.3, 0.4], xname="tp", yname="xp",
    )

    # 43. merton/policy.sel
    T_mp = 4
    tv_mp = (np.arange(T_mp + 1) / T_mp).tolist()
    specs["merton/policy.sel"] = _cheb2d(
        "ex_merton_policy", "act",
        "adam(0.01, 2) disc p: cheb(2, 2) disc q: cheb(2, 2) samples 8",
        "[p(tp, xp), q(tp, xp)]",
        [0.2, 0.6], [-0.2, 0.3], xname="tp", yname="xp",
        data={"T": T_mp, "zs": [0.0] * T_mp, "tv": tv_mp,
              "dw": np.exp(-0.05 * np.array(tv_mp)).tolist()},
    )

    # 44. modern/modern.sel (full modern RoPE + GQA + SwiGLU Transformer map!)
    specs["modern/modern.sel"] = ({
        "name": "ex_modern",
        "function": "modern",
        "map": {"length": 4, "input": "x"},
        "constants": {
            "L": 4, "DK": 4, "v": 4, "dm": 4, "dk": 4, "ng": 2, "nr": 1, "dh": 6,
            "Em": rng.normal(0, 0.35, (4, 4)).round(4).tolist(),
            "Wqa": rng.normal(0, 0.3, (2, 1, 2, 4)).round(4).tolist(),
            "Wqb": rng.normal(0, 0.3, (2, 1, 2, 4)).round(4).tolist(),
            "Wka": rng.normal(0, 0.3, (2, 2, 4)).round(4).tolist(),
            "Wkb": rng.normal(0, 0.3, (2, 2, 4)).round(4).tolist(),
            "Wv": rng.normal(0, 0.3, (2, 4, 4)).round(4).tolist(),
            "Wo": rng.normal(0, 0.3, (2, 1, 4, 4)).round(4).tolist(),
            "W1": rng.normal(0, 0.3, (6, 4)).round(4).tolist(),
            "W3": rng.normal(0, 0.3, (6, 4)).round(4).tolist(),
            "W2": rng.normal(0, 0.3, (4, 6)).round(4).tolist(),
        },
        "streams": [{"name": "x", "size": 4}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "modern(x)", "max_error": 0.01},
    }, {"x": [[0, 1, 2, 3], [3, 0, 2, 1]]})

    # 45. nls3d/nls3d.sel
    specs["nls3d/nls3d.sel"] = _cheb1d(
        "ex_nls3d", "nls3d",
        "lbfgs(2) disc f: cheb(4) disc g: cheb(4) quad 6 start A: A0 start b: b0",
        "[A / (1 + d * yp^2 / 4) + (yp / L)^2 * f(yp), (yp / L)^2 * g(yp)]",
        [0.5, 2.0, 5.0], stream_name="yp", width=32, frac=16,
    )

    # 46. nosecone/nosecone.sel
    specs["nosecone/nosecone.sel"] = _cheb1d(
        "ex_nosecone", "cone", "lbfgs(15) disc q: cheb(8) quad 16",
        "H * (1.0 - sp) + sp * (1.0 - sp) * q(sp)", [0.2, 0.5, 0.8],
        stream_name="sp",
    )

    # 47. optimizers/optimizers.sel (coupled top-level recurrence with Op-DAG AD!)
    specs["optimizers/optimizers.sel"] = ({
        "name": "ex_optimizers",
        "function": "xm",
        "constants": {}, "streams": [], "steps": 10,
        "format": {"width": 44, "fraction": 24},
        "float_check": {"call": "xm", "register": "xm__0", "max_error": 0.05},
    }, {})

    # 48. orbitals/orbitals.sel (3D Chebyshev eigenproblem!)
    specs["orbitals/orbitals.sel"] = _cheb3d(
        "ex_orbitals", "s1", "eigen disc us: cheb(3, 3, 3) quad 4",
        "us(xp, yp, zp)", [-1.0, 0.5], [0.5, -0.5], [0.0, 1.0],
        width=32, frac=16,
    )

    # 49. overdrive/overdrive.sel
    specs["overdrive/overdrive.sel"] = ({
        "name": "ex_overdrive",
        "eval": {"expr": "[vin(tp), i_diode(vd)]", "output": "y"},
        "streams": ["tp", "vd"],
        "format": {"width": 36, "fraction": 24},
        "float_check": {"call": "[vin(tp), i_diode(vd)]", "max_error": 0.005},
    }, {"tp": [0.15, 0.45, 0.8], "vd": [0.1, 0.25, -0.2]})

    # 50. paths/paths.sel (clocked Bellman 2D grid recurrence!)
    specs["paths/paths.sel"] = ({
        "name": "ex_paths",
        "function": "V",
        "constants": {
            "n": 3, "K": 6,
            "c": [[1.0, 2.0, 1.0], [3.0, 1.0, 2.0], [1.0, 1.0, 0.0]],
            "V0": [[10.0, 10.0, 10.0], [10.0, 10.0, 10.0], [10.0, 10.0, 0.0]],
        },
        "streams": [], "steps": 6,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "V", "register": "V__0", "max_error": 0.005},
    }, {})

    # 51. pendulum/pendulum.sel
    specs["pendulum/pendulum.sel"] = _cheb1d(
        "ex_pendulum", "swing", "lbfgs(5) disc th: cheb(6) quad 10",
        "[th(tp), th'(tp)]", [1.0, 5.0, 12.0],
        stream_name="tp", width=32, frac=16,
    )

    # 52. pll/detector.sel
    specs["pll/detector.sel"] = ({
        "name": "ex_pll_detector",
        "constants": {
            "T": 6, "M": 3,
            "theta": rng.uniform(0.0, 1.5, (7, 3)).round(4).tolist(),
            "y": rng.uniform(0.0, 1.5, (7, 3)).round(4).tolist(),
        },
        "eval": {"expr": "cost(cv, qv)", "output": "y_out"},
        "streams": [{"name": "cv", "size": 4}, "qv"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "cost(cv, qv)", "max_error": 0.005},
    }, {
        "cv": [[0.3, 0.05, -0.02, 0.01], [0.25, 0.0, 0.03, -0.01]],
        "qv": [0.03, 0.04],
    })

    # 53. pll/pll.sel
    specs["pll/pll.sel"] = ({
        "name": "ex_pll",
        "function": "e",
        "constants": {"T": 24, "kp": 0.3, "ki": 0.03},
        "streams": ["nz"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "e(0.3, 0.03)", "register": "err", "max_error": 0.01},
    }, {"nz": rng.normal(0, 0.04, 24).round(4).tolist()})

    # 54. programs.sel
    specs["programs.sel"] = _cheb1d(
        "ex_programs", "osc", "lsq disc u: cheb(6) quad 10",
        "[u(tp), u'(tp)]", [0.5, 2.5, 6.0],
        stream_name="tp", data=prog_npz, width=32, frac=16,
    )

    # 55. qbounce/qbounce.sel
    specs["qbounce/qbounce.sel"] = _cheb1d(
        "ex_qbounce", "n1", "newton(4) disc a1: cheb(6) quad 10 start a1: b1s",
        "[bz(a1)(zp), dbz(a1)(zp)]", [1.0, 2.5, 5.0],
        stream_name="zp", width=32, frac=16,
    )

    # 56. raytrace/raytrace.sel
    d_rt = rng.normal(0, 0.4, (4, 3))
    d_rt[:, 2] = 1.0
    d_rt = d_rt / np.linalg.norm(d_rt, axis=1, keepdims=True)
    l_rt = np.array([-0.5, 0.7, -0.5])
    l_rt = (l_rt / np.linalg.norm(l_rt)).round(4).tolist()
    specs["raytrace/raytrace.sel"] = ({
        "name": "ex_raytrace",
        "constants": {
            "lx": l_rt[0], "ly": l_rt[1], "lz": l_rt[2],
            "dx": d_rt[:, 0].round(4).tolist(),
            "dy": d_rt[:, 1].round(4).tolist(),
            "dz": d_rt[:, 2].round(4).tolist(),
        },
        "eval": {"expr": "shade(cx, cy, cz, 0.55, 0.7, sky(0.05, 0.07))", "output": "pix"},
        "streams": ["cx", "cy", "cz"],
        "format": {"width": 40, "fraction": 16},
        "float_check": {"call": "shade(cx, cy, cz, 0.55, 0.7, sky(0.05, 0.07))",
                        "max_error": 0.01},
    }, {"cx": [0.0, 0.1], "cy": [-0.05, 0.05], "cz": [0.4, 0.3]})

    # 57. reforming/reforming.sel
    specs["reforming/reforming.sel"] = ({
        "name": "ex_reforming",
        "solve": {"target": "eq", "via": "lbfgs(30) start [0.5, 2.3, 0.3, 0.2, 1.5]",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "A n - b", "output": "res"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "A n - b", "max_error": 0.01},
    }, {})

    # 58. ring/ring.sel
    specs["ring/ring.sel"] = ({
        "name": "ex_ring",
        "constants": {"n": 6},
        "solve": {"target": "ground", "via": "eigen", "bind": "*", "allow_partial": True},
        "eval": {"expr": "K v", "output": "kv"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "K v", "max_error": 0.005},
    }, {})

    # 59. rosetta.sel
    specs["rosetta.sel"] = ({
        "name": "ex_rosetta",
        "function": "head",
        "map": {"length": 4, "dim": 4, "input": "X"},
        "constants": {
            "d": 4,
            "Wq": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist(),
            "Wk": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist(),
            "Wv": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist(),
        },
        "streams": [{"name": "X", "size": 16}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "head(X)", "max_error": 0.005},
    }, {"X": rng.uniform(-0.5, 0.5, (2, 16)).round(4).tolist()})

    # 60. router/router.sel
    specs["router/router.sel"] = ({
        "name": "ex_router",
        "function": "route",
        "map": {"length": 12, "dim": 4},
        "constants": {
            "L": 12, "B": 2.0, "W": 2.0, "dm": 4, "dk": 4,
            "Wq": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wk": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wv": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wqr": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wkr": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "log_tc": [0.0],
        },
        "streams": [{"name": "xs", "size": 48}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "route(xs)", "max_error": 0.01},
    }, {"xs": rng.uniform(-0.8, 0.8, (2, 48)).round(4).tolist()})

    # 61. routes/routes.sel
    specs["routes/routes.sel"] = _cheb1d(
        "ex_routes", "north", "lbfgs(15) disc h: cheb(8) quad 20",
        "(2.2 + h(xp)) * xp * (1.0 - xp)", [0.2, 0.5, 0.8],
    )

    # 62. schmitt/schmitt.sel
    specs["schmitt/schmitt.sel"] = _cheb1d(
        "ex_schmitt", "schmitt", "lbfgs(12) disc h: cheb(8) quad 20",
        "[vin(tp), Vdd + tp * h(tp)]", [0.15, 0.5, 0.85],
        stream_name="tp", width=32, frac=16,
    )

    # 63. schrodinger/schrodinger.sel
    specs["schrodinger/schrodinger.sel"] = _cheb1d(
        "ex_schrodinger", "h0", "newton(4) disc u0: cheb(6) quad 10 start u0: gs",
        "[u0(xp), dpsi(u0)(xp)]", [-1.5, 0.0, 1.2], width=32, frac=16,
    )

    # 64. schwarz/schwarz.sel
    specs["schwarz/schwarz.sel"] = ({
        "name": "ex_schwarz",
        "constants": {"n": 3},
        "eval": {"expr": "area(FP(av))", "output": "ar"},
        "streams": [{"name": "av", "size": 5}],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "area(FP(av))", "max_error": 0.01},
    }, {"av": [[0.5, -0.3, 0.2, 0.1, -0.1], [0.1, 0.0, -0.1, 0.05, 0.0]]})

    # 65. slowrl/slowrl.sel
    pi_slow = rng.dirichlet(np.ones(6), size=12).round(4).tolist()
    specs["slowrl/slowrl.sel"] = ({
        "name": "ex_slowrl",
        "function": "mix",
        "map": {"length": 12, "dim": 4},
        "constants": {
            "L": 12, "B": 2.0, "W": 2.0, "dm": 4, "dk": 4,
            "PI": pi_slow,
            "Wq": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wk": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wv": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
        },
        "streams": [{"name": "xs", "size": 48}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "mix(xs)", "max_error": 0.01},
    }, {"xs": rng.uniform(-0.8, 0.8, (2, 48)).round(4).tolist()})

    # 66. soapfilm/pringle.sel
    specs["soapfilm/pringle.sel"] = _cheb2d(
        "ex_pringle", "tent", "lbfgs(15) disc v: cheb(5, 5) quad 6",
        "g(xp, yp) + xp * (1 - xp) * yp * (1 - yp) * v(xp, yp)",
        [0.25, 0.7], [0.3, 0.65],
    )

    # 67. soapfilm/soapfilm.sel
    specs["soapfilm/soapfilm.sel"] = _cheb2d(
        "ex_soapfilm", "area", "lbfgs(15) disc v: cheb(5, 5) quad 6",
        "[v(xp, yp), dx(v)(xp, yp)]", [-0.5, 0.3], [0.4, -0.2],
    )

    # 68. solitons/solitons.sel
    specs["solitons/solitons.sel"] = _cheb1d(
        "ex_solitons", "kink", "lbfgs(15) disc v: cheb(8) quad 16",
        "xp / Xk + xp * (Xk - xp) * v(xp)", [1.5, 4.0, 7.5],
        width=32, frac=16,
    )

    # 69. stokes/stokes.sel (streamfunction curl + 3rd-order prelude Laplacian AD!)
    specs["stokes/stokes.sel"] = ({
        "name": "ex_stokes",
        "eval": {"expr": "[us1(xp, yp), us2(xp, yp), f1(xp, yp)]", "output": "y"},
        "streams": ["xp", "yp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[us1(xp, yp), us2(xp, yp), f1(xp, yp)]", "max_error": 0.01},
    }, {"xp": [0.3, 0.65], "yp": [0.4, 0.7]})

    # 70. stories/stories.sel
    specs["stories/stories.sel"] = ({
        "name": "ex_stories",
        "function": "attn",
        "map": {"length": 4, "dim": 4},
        "constants": {
            "L": 4, "dm": 4, "dk": 2, "nh": 2,
            "Wq": rng.normal(0, 0.3, (2, 2, 4)).round(4).tolist(),
            "Wk": rng.normal(0, 0.3, (2, 2, 4)).round(4).tolist(),
            "Wv": rng.normal(0, 0.3, (2, 2, 4)).round(4).tolist(),
            "Wo": rng.normal(0, 0.3, (2, 4, 2)).round(4).tolist(),
        },
        "streams": [{"name": "xs", "size": 16}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "attn(xs)", "max_error": 0.01},
    }, {"xs": rng.uniform(-0.8, 0.8, (2, 16)).round(4).tolist()})

    # 71. swarm/swarm.sel
    specs["swarm/swarm.sel"] = ({
        "name": "ex_swarm",
        "constants": {
            "T": 3, "T1": 4, "N": 2, "lam": 0.1,
            "P0": [[-1.0, 0.0], [1.0, 0.0]],
            "P1": [[1.0, 0.1], [-1.0, -0.1]],
            "dmin2": [[0.0, 0.25], [0.25, 0.0]],
        },
        "solve": {"target": "traj", "via": "lbfgs(20)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "p", "output": "traj_p"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "p", "max_error": 0.01},
    }, {})

    # 72. teapot/teapot.sel (clocked hardware SDF raymarcher recurrence!)
    specs["teapot/teapot.sel"] = ({
        "name": "ex_teapot",
        "function": "T",
        "constants": {"dx": [-0.03, 0.02], "dy": [-0.18, -0.12], "dz": [-0.9832, -0.9926]},
        "streams": [], "steps": 8,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "T", "register": "T__0", "max_error": 0.02},
    }, {})

    # 73. tline/coax.sel
    specs["tline/coax.sel"] = _cheb1d(
        "ex_tline_coax", "cw", "lbfgs(15) >> newton disc f: cheb(8) quad 16",
        "[f(rp), f'(rp)]", [1.3, 2.0, 2.7], stream_name="rp",
    )

    # 74. tline/fano.sel
    specs["tline/fano.sel"] = ({
        "name": "ex_tline_fano",
        "constants": {"om": [0.8, 1.0, 1.2], "c": 1.2},
        "solve": {"target": "fano",
                  "via": "lbfgs(25) start L1: 0.5 start C2: 0.5 start L3: 0.5 start s: 0.5",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "[L1, C2, L3, s]", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[L1, C2, L3, s]", "max_error": 0.005},
    }, {})

    # 75. tline/line.sel (pre-verified 4-field Chebyshev witness + telegrapher PDE eval)
    specs["tline/line.sel"] = ({
        "name": "ex_tline_line",
        "constants": {
            "l": 1.0, "om": 2.0, "R": 0.1, "L": 0.5, "G": 0.02, "C": 0.5,
            "Rl": 1.5, "Xl": 0.4,
        },
        "solve": {
            "target": "line",
            "via": "lsq disc vr: cheb(3) disc vi: cheb(3) disc ir: cheb(3) disc ii: cheb(3) quad 4",
            "bind": "*", "allow_partial": True,
        },
        "eval": {"expr": "[vr(zp), vi(zp), ir(zp), ii(zp)]", "output": "y"},
        "streams": ["zp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[vr(zp), vi(zp), ir(zp), ii(zp)]", "max_error": 0.01},
    }, {"zp": [0.1, 0.5, 0.9]})

    # 76. tline/match.sel
    specs["tline/match.sel"] = ({
        "name": "ex_tline_match",
        "constants": {"gr": 0.3, "gi": -0.2, "d0": 0.4, "l0": 0.6},
        "solve": {"target": "match", "via": "newton start d: d0 start ls: l0",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "[gr * cos(2 * d) + gi * sin(2 * d), gi * cos(2 * d) - gr * sin(2 * d)]",
                 "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {
            "call": "[gr * cos(2 * d) + gi * sin(2 * d), gi * cos(2 * d) - gr * sin(2 * d)]",
            "max_error": 0.005,
        },
    }, {})

    # 77. transformer/transformer.sel
    specs["transformer/transformer.sel"] = ({
        "name": "ex_transformer",
        "function": "attn",
        "map": {"length": 4, "dim": 4},
        "constants": {
            "L": 4, "dm": 4, "dk": 4,
            "Wq": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wk": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
            "Wv": rng.normal(0, 0.3, (4, 4)).round(4).tolist(),
        },
        "streams": [{"name": "xs", "size": 16}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "attn(xs)", "max_error": 0.01},
    }, {"xs": rng.uniform(-0.8, 0.8, (2, 16)).round(4).tolist()})

    # 78. transport/transport.sel
    specs["transport/transport.sel"] = ({
        "name": "ex_transport",
        "constants": {
            "n": 3, "m": 3, "eps": 0.1,
            "a": [0.3, 0.4, 0.3], "b": [0.25, 0.5, 0.25],
            "X": [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8]],
            "Y": [[0.1, 0.2], [0.9, 0.1], [0.4, 0.9]],
        },
        "solve": {"target": "plan", "via": "lbfgs(30)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "ot", "output": "ot_cost"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "ot", "max_error": 0.01},
    }, {})

    # 79. trefoil/trefoil.sel (3D trefoil knot charge density)
    specs["trefoil/trefoil.sel"] = ({
        "name": "ex_trefoil",
        "constants": {"M": 16},
        "eval": {"expr": "rho(xp, yp, zp)", "output": "y"},
        "streams": ["xp", "yp", "zp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "rho(xp, yp, zp)", "max_error": 0.005},
    }, {"xp": [0.3, 0.6], "yp": [0.4, 0.7], "zp": [0.35, 0.55]})

    # 80. tsp/tsp.sel
    specs["tsp/tsp.sel"] = ({
        "name": "ex_tsp",
        "constants": {"n": 5, "M": 8},
        "solve": {"target": "net", "via": "lbfgs(10) start y: y0", "bind": "*", "allow_partial": True},
        "eval": {"expr": "y", "output": "ring"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "y", "max_error": 0.01},
    }, {})

    # 81. tunneling/tunneling.sel
    specs["tunneling/tunneling.sel"] = _cheb1d(
        "ex_tunneling", "w0", "newton(4) disc v0: cheb(6) quad 10 start v0: sw0",
        "[v0(xp), dpsi(v0)(xp)]", [-2.0, 0.0, 1.8], width=32, frac=16,
    )

    # 82. turing/turing.sel (coupled 2D Gray-Scott reaction-diffusion recurrence!)
    specs["turing/turing.sel"] = ({
        "name": "ex_turing",
        "function": "V",
        "constants": {
            "n": 4, "T": 6, "dt": 0.25, "Du": 0.16, "Dv": 0.08, "f": 0.04, "k": 0.06,
            "U0": np.full((4, 4), 0.85).round(4).tolist(),
            "V0": rng.uniform(0.1, 0.35, (4, 4)).round(4).tolist(),
        },
        "streams": [], "steps": 6,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "V", "register": "V__0", "max_error": 0.005},
    }, {})

    # 83. video/video.sel
    specs["video/video.sel"] = ({
        "name": "ex_video",
        "constants": {
            "n": 3, "lam": 0.2,
            "Ix": rng.normal(0, 0.5, (3, 3)).round(4).tolist(),
            "Iy": rng.normal(0, 0.5, (3, 3)).round(4).tolist(),
            "It": rng.normal(0, 0.3, (3, 3)).round(4).tolist(),
        },
        "solve": {"target": "flow", "via": "lbfgs(25)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[u, v]", "output": "uv"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[u, v]", "max_error": 0.005},
    }, {})

    # 84. vortex/vortex.sel
    specs["vortex/vortex.sel"] = _cheb1d(
        "ex_vortex", "viscous", "newton(8) disc v: cheb(8) quad 16",
        "rp^2 + rp * (1.0 - rp) * v(rp)", [0.2, 0.5, 0.85], stream_name="rp",
    )

    # 85. wells/wells.sel
    specs["wells/wells.sel"] = ({
        "name": "ex_wells",
        "solve": {"target": "well", "via": "lbfgs(15) >> newton start x: 1.0, y: 0.8",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "[V(x, y), V(xp, yp)]", "output": "val"},
        "streams": ["xp", "yp"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[V(x, y), V(xp, yp)]", "max_error": 0.005},
    }, {"xp": [0.5, -1.0], "yp": [0.5, 0.9]})

    # 86. wiener/hedge.sel
    specs["wiener/hedge.sel"] = _cheb2d(
        "ex_wiener_hedge", "hedge",
        "adam(0.05, 8) disc h: cheb(3, 3) samples 16",
        "[h(tp, sp), c]", [0.2, 0.7], [0.4, 0.6],
        xname="tp", yname="sp", consts={"T": 6},
    )

    # 87. wiener/kelly.sel
    specs["wiener/kelly.sel"] = ({
        "name": "ex_wiener_kelly",
        "constants": {"T": 8},
        "solve": {"target": "grow", "via": "lbfgs(10) samples 32", "bind": "*", "allow_partial": True},
        "eval": {"expr": "1 + rf * dt + f * ((mu - rf) * dt + sig * sqrt(dt) * zt)", "output": "step_g"},
        "streams": ["zt"],
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "1 + rf * dt + f * ((mu - rf) * dt + sig * sqrt(dt) * zt)",
                        "max_error": 0.005},
    }, {"zt": [-0.8, 0.0, 1.1]})

    # 88. xray/xray.sel
    K_xr = 8
    idx_xr = np.linspace(0, len(xr_raw["E"]) - 1, K_xr, dtype=int)
    specs["xray/xray.sel"] = ({
        "name": "ex_xray",
        "constants": {
            "K": K_xr, "MA": 4, "MC": 4, "sg": float(xr_raw["sigma"]), "lam": 0.1,
            "Ev": xr_raw["E"][idx_xr].round(4).tolist(),
            "kram": xr_raw["kram"][idx_xr].round(5).tolist(),
            "lines": xr_raw["lines"][idx_xr].round(5).tolist(),
            "KA": (xr_raw["KA"][:4][:, idx_xr] / 100.0).round(5).tolist(),
            "KC": (xr_raw["KC"][:4][:, idx_xr] / 100.0).round(5).tolist(),
            "mA": xr_raw["m_al"][:4].round(5).tolist(),
            "mC": xr_raw["m_cu"][:4].round(5).tolist(),
        },
        "solve": {"target": "fit", "via": "lbfgs(20) start p: p0, b: 0.1",
                  "bind": "*", "allow_partial": True},
        "eval": {"expr": "picture", "output": "spec"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "picture", "max_error": 0.01},
    }, {})

    # 89. zoo/policy_gradient.sel
    specs["zoo/policy_gradient.sel"] = ({
        "name": "ex_zoo_pg",
        "constants": {
            "zoo_C": 4, "zoo_K": 4,
            "zoo_cs": [0, 1, 2, 3],
            "zoo_r": np.asarray(zoo_npz["zoo_r"])[:4, :4].round(4).tolist(),
            "zoo_W0": np.asarray(zoo_npz["zoo_W0"])[:4, :4].round(4).tolist(),
        },
        "solve": {"target": "oracle", "via": "adam(0.1, 10)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[score(W), kl(W, 0)]", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 28, "fraction": 16},
        "float_check": {"call": "[score(W), kl(W, 0)]", "max_error": 0.005},
    }, {})

    # 90. zoo/preference.sel
    specs["zoo/preference.sel"] = ({
        "name": "ex_zoo_pref",
        "constants": {
            "zoo_C": 4, "zoo_K": 4,
            "zoo_cs": [0, 1, 2, 3],
            "zoo_r": np.asarray(zoo_npz["zoo_r"])[:4, :4].round(4).tolist(),
            "zoo_W0": np.asarray(zoo_npz["zoo_W0"])[:4, :4].round(4).tolist(),
            "zoo_pc": [0, 1, 2, 3, 0, 1],
            "zoo_pw": [0, 1, 2, 3, 1, 2],
            "zoo_pl": [1, 2, 3, 0, 2, 3],
        },
        "solve": {"target": "dpo", "via": "lbfgs(8)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[score(W), klref(W)]", "output": "y"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 20},
        "float_check": {"call": "[score(W), klref(W)]", "max_error": 0.015},
    }, {})

    # convection/onset.sel: the marginal mode between solid plates, at 6 coefficients
    specs["convection/onset.sel"] = _cheb1d(
        "ex_convection_onset", "rigid", "eigen disc p1: cheb(6), q1: cheb(6) quad 16",
        "[wall(p1)(zp), slip(q1)(zp)]", [0.2, 0.5, 0.8], stream_name="zp",
        width=32, frac=16,
    )

    # convection/rolls.sel: the steady roll at 3 by 4 modes: one mode each of its stream function and
    # temperature, from the solved coefficients. The file's own psi and temp are not compiled: f0 and g0
    # (a helper with a recurrence in its where) crash the integer reference with AssertionError('__var__')
    specs["convection/rolls.sel"] = ({
        "name": "ex_convection_rolls",
        "constants": {"M": 2, "N": 4, "J": 4, "I": 6, "Ra": 2000.0},
        "solve": {"target": "roll", "via": "newton(40)", "bind": "*", "allow_partial": True},
        "eval": {"expr": "[X[1, 0] zp^2 (1 - zp)^2 sin(k xp), 1 - zp + Y[0, 1] zp (1 - zp) (2 zp - 1)]", "output": "y"},
        "streams": ["xp", "zp"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "[X[1, 0] zp^2 (1 - zp)^2 sin(k xp), 1 - zp + Y[0, 1] zp (1 - zp) (2 zp - 1)]", "max_error": 0.01},
    }, {"xp": [0.3, 1.1], "zp": [0.25, 0.7]})

    # flow/flow.sel: one Runge-Kutta step of the starting vorticity, on an 8 by 8 grid with 5 by 5 modes
    specs["flow/flow.sel"] = ({
        "name": "ex_flow",
        "constants": {"n": 8, "m": 2, "dt": 0.05, "nu": 0.01, "d": 0.6},
        "eval": {"expr": "step(Qt w0 Q, G(nu))", "output": "w1"},
        "streams": [], "steps": 1,
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "step(Qt w0 Q, G(nu))", "max_error": 0.01},
    }, {})

    # nurbs/nurbs.sel: one cubic B-spline basis function of the file's knot
    # vector U (Cox-de Boor, four levels of the file's own N0..N3), at a
    # stream of parameter values that crosses three knot spans
    specs["nurbs/nurbs.sel"] = ({
        "name": "ex_nurbs",
        "eval": {"expr": "N3(U, 2, t)", "output": "b"},
        "streams": ["t"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "N3(U, 2, t)", "max_error": 0.001},
    }, {"t": [0.05, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9]})

    # magnet/magnet.sel: the pendulum's acceleration, the file's own fx and
    # fy (three magnets, the spring and the drag), at a stream of positions
    # and velocities; the last sample sits over a magnet
    specs["magnet/magnet.sel"] = ({
        "name": "ex_magnet",
        "constants": {"n": 4, "r": 2, "T": 2, "C": 1, "Q": 1},
        "eval": {"expr": "[fx(xs, ys, us), fy(xs, ys, ws)]", "output": "a"},
        "streams": ["xs", "ys", "us", "ws"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "[fx(xs, ys, us), fy(xs, ys, ws)]", "max_error": 0.01},
    }, {"xs": [0.4, -1.2, 2.0, 0.0, 1.0], "ys": [0.3, 0.9, -1.7, 0.0, 0.0],
        "us": [0.0, 0.5, -0.8, 0.2, 0.0], "ws": [0.0, -0.4, 0.6, -0.1, 0.0]})

    # thinfilm/thinfilm.sel: the X tristimulus value of a film of a streamed
    # thickness in nanometres: the file's Airy reflectance at its 36
    # wavelengths, weighed by its xbar and divided by its gain
    specs["thinfilm/thinfilm.sel"] = ({
        "name": "ex_thinfilm",
        "constants": {"n": 4},
        "eval": {"expr": "(+[w: 0..W-1] (F sin(2.0 pi nf dd / lam[w])^2 / (1.0 + F sin(2.0 pi nf dd / lam[w])^2)) xbar[w]) / gain", "output": "X"},
        "streams": ["dd"],
        "format": {"width": 32, "fraction": 16},
        "float_check": {"call": "(+[w: 0..W-1] (F sin(2.0 pi nf dd / lam[w])^2 / (1.0 + F sin(2.0 pi nf dd / lam[w])^2)) xbar[w]) / gain", "max_error": 0.01},
    }, {"dd": [0.0, 3.0, 103.4, 250.0, 480.0, 900.0]})

    return specs


def _compile_one_worker(task: tuple[int, int, str, dict, dict, str]) -> tuple[int, str, str, dict, float]:
    import gc
    import jax
    idx, total, rel, sc, data, out_dir_str = task
    t0 = time.time()
    out_dir = pathlib.Path(out_dir_str)
    rep = sl.build(EXAMPLES / rel, sc, out_dir, data)
    run_icarus(out_dir, sc["name"], int(rep["steps"]))
    if idx % 6 == 0:
        jax.clear_caches()
        gc.collect()
    return idx, rel, sc["name"], rep, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=None,
                    help="keep generated .v / _tb.v / manifest.json here for verify_slice.mjs examples")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel worker processes (default: min(4, cpu_count))")
    ap.add_argument("--filter", type=str, default=None,
                    help="optional substring filter for debugging individual files")
    args = ap.parse_args()

    if not shutil.which("iverilog"):
        if os.environ.get("SEL2RTL_REQUIRE_ICARUS"):
            raise SystemExit("SEL2RTL_REQUIRE_ICARUS is set and iverilog is missing")
        raise SystemExit("check_sel_examples.py requires iverilog")

    ensure_example_data()
    files = sorted(EXAMPLES.rglob("*.sel"))
    if len(files) < 91:
        raise SystemExit(f"expected >= 91 .sel files in {EXAMPLES}, found {len(files)}")

    specs = build_specs()
    discovered = [str(f.relative_to(EXAMPLES)) for f in files]
    missing = [rel for rel in discovered if rel not in specs]
    if missing:
        raise SystemExit(
            f"{len(missing)} .sel file(s) in {EXAMPLES} have no compile spec "
            f"(0 skips allowed): {missing}"
        )

    stale = sorted(set(specs) - set(discovered))
    if stale:
        raise SystemExit(f"specs for files that are not there: {stale}")
    check_docs(specs)

    if args.filter:
        discovered = [rel for rel in discovered if args.filter in rel]

    t_all = time.time()
    manifest: dict[str, int] = {}

    def _run_into(out_dir: pathlib.Path) -> None:
        import concurrent.futures
        import multiprocessing
        out_dir.mkdir(parents=True, exist_ok=True)
        worst_err = 0.0
        tasks = [
            (idx, len(discovered), rel, specs[rel][0], specs[rel][1], str(out_dir))
            for idx, rel in enumerate(discovered, 1)
        ]
        n_jobs = max(1, min(int(args.jobs), len(tasks)))
        if n_jobs == 1:
            results = (_compile_one_worker(t) for t in tasks)
            for idx, rel, bname, rep, dt in results:
                manifest[bname] = int(rep["steps"])
                worst_err = max(worst_err, float(rep["max_error_vs_sel"]))
                print(f"[{idx:2d}/{len(discovered)}] {rel:30s} -> {bname:22s} "
                      f"({rep['mode']:13s}, {rep['steps']:2d} clk, "
                      f"{len(rep['registers']):2d} reg, {rep['multipliers_or_tables']:5d} sites, "
                      f"err={rep['max_error_vs_sel']:.2g} <= {rep['error_bound']:g}, "
                      f"{dt:.1f}s)")
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
                futs = [pool.submit(_compile_one_worker, t) for t in tasks]
                for fut in concurrent.futures.as_completed(futs):
                    idx, rel, bname, rep, dt = fut.result()
                    manifest[bname] = int(rep["steps"])
                    worst_err = max(worst_err, float(rep["max_error_vs_sel"]))
                    print(f"[{idx:2d}/{len(discovered)}] {rel:30s} -> {bname:22s} "
                          f"({rep['mode']:13s}, {rep['steps']:2d} clk, "
                          f"{len(rep['registers']):2d} reg, {rep['multipliers_or_tables']:5d} sites, "
                          f"err={rep['max_error_vs_sel']:.2g} <= {rep['error_bound']:g}, "
                          f"{dt:.1f}s)")

        # Planted 1-LSB fault check on a compiled example to prove the harness catches bugs
        probe_name = next(iter(manifest))
        vpath = out_dir / f"{probe_name}.v"
        vtxt = vpath.read_text()
        target_line = next(ln for ln in vtxt.splitlines() if "<= n_" in ln)
        reg_lhs = target_line.split("<=")[0].strip()
        reg_rhs = target_line.split("<=")[1].rstrip(";").strip()
        tools.planted(probe_name, out_dir, target_line,
                      f"      {reg_lhs} <= {reg_rhs} + 1;")
        print(f"planted 1-LSB fault on {probe_name} caught by Icarus")

        if args.out_dir is not None:
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        n = corpus_kinds({rel: specs[rel] for rel in discovered})
        print("what the builds compile: "
              + "; ".join(f"{k} {what}" for k, what in zip(n, KINDS)))
        print("a smaller network than the file's own: "
              + (", ".join(r for r in small_networks(specs)
                           if r in discovered) or "none"))
        tools.closing(
            f"{len(discovered)} build(s), one per sel example file, "
            f"matched SEL (worst error {worst_err:.2g}), and ran bit-exact in Icarus "
            f"({time.time() - t_all:.1f}s)"
        )

    if args.out_dir is not None:
        _run_into(args.out_dir)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run_into(pathlib.Path(td))


if __name__ == "__main__":
    main()
