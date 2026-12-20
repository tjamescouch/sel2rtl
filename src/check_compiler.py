"""What slice and derive must refuse, or get right, for any program.

    python3 sel2rtl/src/check_compiler.py

The example drivers hold particular builds. These checks hold rules that
no shipped build happens to exercise, each found by a review as a wrong
answer that nothing caught: a rewrite that changed the answer, a term
dropped from a derived gradient, a builtin standing in for the program's
own function, a constant wider than its declaration.
"""
import pathlib
import random
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sel2rtl import derive, tools          # noqa: E402
from sel2rtl import slice as sl            # noqa: E402

W, F = 24, 16


def read(src, streams, w=W, f=F):
    return sl.read_function(src, "f", streams, {}, w, f, "probe")


def refused(thunk, *needles):
    try:
        thunk()
    except sl.Refuse as e:
        assert all(n in str(e) for n in needles), str(e)
        return
    raise SystemExit(f"not refused: {needles}")


def build(src, data, out, w=W, f=F, bound=0.01, reg="y", **more):
    path = out / "probe.sel"
    path.write_text(src)
    sidecar = {"name": "probe", "function": "f", "streams": list(data),
               "format": {"width": w, "fraction": f},
               "float_check": {"call": f"f({', '.join(data)})",
                               "register": reg, "max_error": bound}, **more}
    return sl.build(path, sidecar, out, data)


def samples(rng, n, quiet, lo=-1.0, hi=1.0):
    """n samples in Q ticks' reach, the last `quiet` of them zero."""
    return [round(rng.uniform(lo, hi), 4) for _ in range(n - quiet)] \
        + [0.0] * quiet


# ---------------------------------------------------------------- rewrites
def random_term(rng, streams, regs, cuttable):
    """A product or a plain read, up to three steps back."""
    def stream():
        return f"{rng.choice(streams)}[t-{rng.randint(1, 4)}]"
    c = round(rng.uniform(-0.4, 0.4), 3)
    return rng.choice([
        f"({c}) * {stream()}",
        f"{stream()} * {stream()}" + ("" if cuttable else " * 0.25"),
        f"({c}) * {rng.choice(regs)}[t-1]",
        f"({c}) * {rng.choice(regs)}[t-1] * {stream()}",
        f"relu({stream()} - {rng.choice(regs)}[t-1]) * 0.25",
    ])


def random_program(rng, cuttable=False):
    """cuttable: no product of products, which the pipeline cut refuses,
    mostly from rest, and now and then a constant that breaks the delay."""
    lines = []
    for r in ("y", "z"):
        body = " + ".join(random_term(rng, ["a", "b"], ["y", "z"],
                                      cuttable)
                          for _ in range(rng.randint(1, 3)))
        if cuttable and rng.random() < 0.2:
            body += " + 0.125"
        lines.append(f"{r}[t: 0..N] = 0.25 * {r}[t-1] + {body}")
    base = ["0.5" if rng.random() < (0.1 if cuttable else 0.5) else "0"
            for _ in "yz"]
    return ("f(a, b) = y\n  where " + "\n        ".join(
        lines + [f"y[0] = {base[0]}", f"z[0] = {base[1]}"]) + "\n")


def interleaving(rng):
    """Each stream of an interleaved design is its own original run."""
    lagged = 0
    for _ in range(300):
        d = read(random_program(rng), ["a", "b"])
        lagged += bool(d.sdelay)
        C = rng.choice([2, 3, 4])
        di, _ = sl.interleave_rewrite(d, C)
        data = {s: samples(rng, 12 * C, 0) for s in "ab"}
        got = sl.reference_run(di, data)
        for c in range(C):
            j = (c + 1) % C
            own = {s: v[j::C] for s, v in data.items()}
            if c != C - 1:               # one silent tick comes first
                own = {s: [0.0] + v[:-1] for s, v in own.items()}
            want = sl.reference_run(d, own)
            for n in want:
                assert got[n][c::C] == want[n], (C, c, n, d.src)
    assert lagged > 200, lagged
    print(f"interleaving: 300 random programs, {lagged} of them reading two "
          "or more steps back, equal their separate runs")


def pipelining(rng, out):
    """Every register one clock late, or a refusal; and the true latency."""
    same = no = 0
    for _ in range(300):
        d = read(random_program(rng, cuttable=True), ["a", "b"])
        data = {s: samples(rng, 20, 0) for s in "ab"}
        try:
            dp, _ = sl.pipeline_rewrite(d, 2)
        except sl.Refuse:
            no += 1
            continue
        same += 1
        was, now = sl.reference_run(d, data), sl.reference_run(dp, data)
        for n in was:
            assert now[n][1:] == was[n][:-1], (n, d.src)
    assert same > 20 and no > 20, (same, no)

    offset = ("f(x) = y\n  where y[t: 0..N] = 0*y[t-1] + 0.5*x[t-1] + 1\n"
              "        y[0] = 0\n")
    data = {"x": [0.1, 0.2, 0.3, 0.0]}
    build("N = 3\n" + offset, data, out)
    refused(lambda: build("N = 3\n" + offset, data, out,
                          pipeline={"stages": 2}), "'y'", "one clock later")

    # y and z share x's multiply, and v sees x only through y
    d = read("f(x, u) = y\n  where y[t: 0..9] = 0*y[t-1] + 0.5*x[t-1]\n"
             "        z[t: 0..9] = 0*z[t-1] + 0.5*x[t-1] + u[t-1]\n"
             "        v[t: 0..9] = 0*v[t-1] + y[t-1]\n"
             "        y[0] = 0\n        z[0] = 0\n        v[0] = 0\n",
             ["x", "u"])
    dp, lat = sl.pipeline_rewrite(d, 2)
    assert lat == {"y": {"x": 2}, "z": {"x": 2, "u": 2}, "v": {"x": 3}}, lat
    for n, by in lat.items():            # and the machine agrees
        for s, clocks in by.items():
            pulse = {k: [1.0 if k == s else 0.0] + [0.0] * 5 for k in "xu"}
            seen = [t for t, v in enumerate(sl.reference_run(dp, pulse)[n])
                    if v]
            assert seen[0] + 1 == clocks, (n, s, seen)
    print(f"pipelining: {same} random programs arrive exactly one clock "
          f"late, {no} that would not are refused; a pulse on each input "
          "arrives when the report says")


# ----------------------------------------------------------- the arithmetic
def arithmetic(out):
    step = "f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + {}\n        y[0] = 0\n"
    for body in ("(x[t-1] > 0)", "exp(x[t-1])", "sin(x[t-1])"):
        src = step.format(body)
        refused(lambda: read(src, ["x"], 16, 15), "answers 1.0", "Q1.15")
        read(src, ["x"], 16, 14)
    print("1.0 from a comparison, exp or sin is refused where the word "
          "cannot hold it")

    # constants past 32 bits: F = 24, in Icarus
    n = 200
    build("N = 199\n" + step.format("exp(x[t-1])").replace("0..9", "0..N"),
          {"x": np.linspace(-7.9, 0.0, n).round(5).tolist()}, out, 32, 24)
    tools.icarus("probe", out)

    src = ("f(x, u) = y\n  where y[t: 0..9] = 0.5*y[t-1] + 0.1*x[t-1]\n"
           "        q[t: 0..9] = 0*q[t-1] + x[t-1] / u[t-1]\n"
           "        y[0] = 0\n        q[0] = 0\n")
    ones = [1.0] * 10
    build(src, {"x": ones, "u": ones}, out)
    refused(lambda: build(src, {"x": ones, "u": ones[:6] + [0.0] + ones[:3]},
                          out), "'q'", "divides by zero at step 6")
    print("a zero divisor is refused in a register the sidecar never names")

    bad_clip = ("f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + "
                "clip(x[t-1], 0.5, -0.5)\n        y[0] = 0\n")
    refused(lambda: read(bad_clip, ["x"]), "clip", "lower bound exceeds")
    prim_src = (
        "N = 19\n"
        "f(a, b) = y\n"
        "  where y[t: 0..N] = 0.25*y[t-1] + clip(a[t-1], -0.4, 0.4)"
        " + 0.2*min(a[t-1], b[t-1]) - 0.15*max(a[t-1], b[t-1])"
        " + 0.1*abs(b[t-1])\n"
        "        y[0] = 0\n"
    )
    xs_a = np.linspace(-0.9, 0.9, 20).round(4).tolist()
    xs_b = np.linspace(0.8, -0.8, 20).round(4).tolist()
    build(prim_src, {"a": xs_a, "b": xs_b}, out)
    tools.icarus("probe", out)
    print("clip, min, max and abs match SEL and Icarus; reversed clip bounds "
          "refuse by name")


# ------------------------------------------------- the program's own names
def own_names(out):
    for fn in ("sqrt", "mean", "norm", "sin", "exp", "relu", "abs", "min",
               "max", "clip"):
        args = ("x[t-1], -0.5, 0.5" if fn == "clip"
                else "x[t-1], 0.25" if fn in ("min", "max")
                else "x[t-1]")
        params = ("a, b, c" if fn == "clip"
                  else "a, b" if fn in ("min", "max")
                  else "a")
        src = (f"{fn}({params}) = 2*a\nf(x) = y\n  where y[t: 0..9] = "
               f"0*y[t-1] + x[t-1] + {fn}({args})\n        y[0] = 0\n")
        refused(lambda: read(src, ["x"]), f"'{fn}'", "itself")
    # in a map the program's helper is inlined, and SEL agrees
    path = out / "own.sel"
    path.write_text("exp(a) = 2*a\nf(xs) = y\n"
                    "  where y[i] = exp(xs[i]) + exp(0.25)\n")
    sl.build(path, {"name": "own", "function": "f",
                    "map": {"input": "xs", "length": 3},
                    "streams": [{"name": "xs", "size": 3}],
                    "format": {"width": W, "fraction": F},
                    "float_check": {"call": "f(xs)", "max_error": 1e-3}},
             out, {"xs": [[0.5, -0.5, 1.0], [0.1, 0.2, 0.3]]})
    print("a program's own sqrt, mean, norm, sin, exp, relu, abs, min, max "
          "or clip is never taken for the builtin")


# ------------------------------------------------------ derived gradients
def gradients():
    """The derived step against a difference quotient of the objective,
    which SEL evaluates from the selection's own text."""
    at = {"w": 0.7, "v": [0.3, -0.4], "x": [0.5, 0.25], "x0": -0.6,
          "yt": 0.2}
    for obj in ("(w * x0 - yt)^2 + 0.1 * w^2",
                "(w * x0 - yt)^2\n  + 0.5 * relu(w)\n  - 0.25 * relu(w * x0)",
                "(w x0 - yt)^2 + 0.5 w",
                "(v . x + w - yt)^2 + 0.1 * w^2",
                "(w * (v . x) - yt)^2"):
        names = ["w"] + (["v"] if "v" in obj else [])
        decl = ", ".join("v: [2]" if n == "v" else "w: R" for n in names)
        src = derive.derive_sgd(
            f"loss = @[{decl}] E ({obj})\nloss via sgd(0.5)",
            ["x", "x0", "yt"], 3, "f", init={n: at[n] for n in names})
        flat = " ".join(obj.split())

        def loss(**kw):
            p = sl.sel.Program(f"val = {flat}", data={**at, **kw})
            return float(p.eval("val"))
        for n in names:
            # the step under test, read back out of the emitted program
            p = sl.sel.Program(src.replace(") = w\n", f") = {n}\n"),
                               data={k: [at[k]] * 3 for k in
                                     ("x", "x0", "yt")})
            got = np.ravel(np.asarray(p.eval("f(x, x0, yt)"))[1])
            here = np.ravel(at[n]).astype(float)
            for e in range(len(here)):
                h = np.zeros(len(here))
                h[e] = 1e-5
                up, dn = ((here + s * h).tolist() for s in (1, -1))
                if np.ndim(at[n]) == 0:
                    up, dn = up[0], dn[0]
                want = (loss(**{n: up}) - loss(**{n: dn})) / 2e-5
                slope = (here[e] - got[e]) / 0.5
                assert abs(slope - want) < 1e-6, (obj, n, e, slope, want)

    # symmetric quadratic form u . (P u) + box projection via pgd
    P2 = [[2.0, -0.5], [-0.5, 1.5]]
    u0 = [0.25, -0.3]
    q0 = [1.8, -1.7]
    src_pgd = derive.derive_sgd(
        "ctrl = @[u: [2]] E (0.5 * (u . (P u)) + q . u) "
        "st u >= -0.5, u <= 0.5\nctrl via pgd(0.25)",
        ["q"], 3, "f", init={"u": u0}, constants={"P": P2})
    p_pgd = sl.sel.Program(src_pgd, data={"q": [q0] * 3})
    got_pgd = np.asarray(p_pgd.eval("f(q)"))[1]
    want_pgd = np.clip(np.array(u0) - 0.25 * (np.array(P2) @ u0 + q0),
                       -0.5, 0.5)
    assert np.max(np.abs(got_pgd - want_pgd)) < 1e-12, (got_pgd, want_pgd)

    # separable QP + equality + two-sided capacity limit via dual_ascent
    da_consts = {
        "c2": [1.0, 2.0],
        "c1": [1.0, 2.0],
        "pmax": [1.0, 1.0],
        "ones": [1.0, 1.0],
        "D0": 1.2,
        "Hm": [[1.0, -0.5]],
        "fmax": [0.4],
    }
    src_da = derive.derive_sgd(
        "opf = @[g: [2]] E (c2 . (g^2) + c1 . g) "
        "st g >= 0.0, g <= pmax, g . ones = D0 + dload, abs(Hm g) <= fmax\n"
        "opf via dual_ascent(0.5, 0.5) cap 20.0",
        ["dload"], 201, "f", constants=da_consts)
    p_da = sl.sel.Program(src_da, data={"dload": [0.0] * 201})
    lam_da = float(np.asarray(p_da.eval("f(dload)"))[-1])
    # Exact KKT optimum: g1 - 0.5*g2 = 0.4 and g1 + g2 = 1.2 => g* = [2/3, 8/15]
    # Stationary: mc1 = 7/3 = lam - mu, mc2 = 62/15 = lam + 0.5*mu => lam* = 53/15
    assert abs(lam_da - (53.0 / 15.0)) < 1e-6, lam_da

    def d(text):
        return lambda: derive.derive_sgd(text, ["x0", "yt"], 4, "f")
    head, via = "loss = @[w: R] E ((w * x0 - yt)^2{})\n", "loss via sgd(0.1)"
    for term in (" + abs(w)", " + 0.1*exp(w)", "\n  + sin(w * x0)",
                 " + [1, w] . [1, 2]"):
        refused(d(head.format(term) + via), "mentions an unknown")
    refused(d(head.format("") + via + " batch 8"), "batch")
    refused(d(head.format("").rstrip() + " st w >= 0\n" + via), "constraints")
    refused(d(head.format("") + "k = 3\n" + via), "k = 3")
    refused(d("loss = @[w: [2]] E (w^2)\n" + via), "vector")
    refused(d(head.format("") + via + " start w: [1, 2]"), "shape")
    assert "w[0] = 3.0" in d(head.format("") + via + " start w: 3.0")()
    print("derived steps match SEL's objective by difference quotient; what "
          "the deriver has no rule for is refused, not dropped")


def main():
    rng = random.Random(20261219)
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        interleaving(rng)
        pipelining(rng, out)
        arithmetic(out)
        own_names(out)
        gradients()
    print("\nthe compiler's rules hold on programs no example ships")


if __name__ == "__main__":
    main()
