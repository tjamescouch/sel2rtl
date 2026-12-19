"""A one-hidden-ReLU-layer network learns on-stream from a DERIVED
update, and re-learns a mid-stream target change (THESIS.md T2).

    python3 sel2rtl/src/example_mlp.py       # after example_slice.py

The objective is written once --

    loss = @[W1: [3, 2], b1: [3], w2: [3], b2: R]
             E ((w2 . relu(W1 x + b1) + b2 - yt)^2)
    loss via sgd(0.025)

-- and sel2rtl.derive takes the gradient symbolically on SEL's own
parse: the chain rule through relu is the gate (u > 0), a comparator
in hardware, not a table; the matrix's adjoint is the outer product,
spelled reshape(g, 3, 1) * reshape(x, 1, 2); the square's factor 2
folds into the step size exactly. Nobody types an update. The starting
point is data, not calculus (a ReLU layer started at zero has a zero
gradient and never moves), so the driver passes init= like it passes
the streams.

What is checked: the derived program builds (slice carries the matrix
whole, as six registers; SEL referees the whole run in float); Icarus
holds the RTL bit-exact against the integer reference; the exact
integer trace itself shows LEARNING -- the prediction error falls,
the mid-stream teacher change breaks it, and it falls again; a wrong
step size derives a different program (teeth); and the two new
refusals are pinned by name: an unknown under the matrix (whose
adjoint would need the transpose) and a comparison against anything
but zero.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import slice as sl          # noqa: E402
from sel2rtl import derive               # noqa: E402

SELECTION = ("loss = @[W1: [3, 2], b1: [3], w2: [3], b2: R] "
             "E ((w2 . relu(W1 x + b1) + b2 - yt)^2)\n"
             "loss via sgd(0.025)")
INIT = {"W1": [[0.3, -0.2], [0.1, 0.4], [-0.3, 0.2]],
        "b1": [0.1, -0.1, 0.2], "w2": [0.2, 0.3, -0.1]}
FLIP, T = 600, 1200

# two teachers the net can represent; the stream switches mid-run
def _teach(phase, x):
    if phase == 0:
        return 0.8 * max(x[0], 0.0) - 0.5 * x[1]
    return -0.8 * max(x[0], 0.0) + 0.5 * x[1]


def mlp_data():
    rng = np.random.default_rng(5)
    xs = rng.uniform(-1.0, 1.0, (T + 1, 2))
    yt = [float(_teach(0 if t < FLIP else 1, xs[t]))
          for t in range(T + 1)]
    return {"x": xs.tolist(), "yt": yt}


def _pred_err(trace, data, f, t_w, phase, n=60):
    """Mean |prediction - teacher| with the weights FROZEN at step t_w
    of the exact integer trace, over a fixed probe set of inputs --
    so the probe sees the state of learning at one instant, not a
    window the update keeps improving inside."""
    xs = np.array(data["x"])[100:100 + n]
    W1 = np.array([[trace[f"W1__{i * 2 + j}"][t_w] for j in range(2)]
                   for i in range(3)]) / (1 << f)
    b1 = np.array([trace[f"b1__{i}"][t_w] for i in range(3)]) / (1 << f)
    w2 = np.array([trace[f"w2__{i}"][t_w] for i in range(3)]) / (1 << f)
    b2 = trace["b2"][t_w] / (1 << f)
    errs = [abs(w2 @ np.maximum(W1 @ x + b1, 0.0) + b2 - _teach(phase, x))
            for x in xs]
    return float(np.mean(errs))


def main():
    fin = None
    spec = importlib.util.spec_from_file_location(
        "example_finance", HERE / "example_finance.py")
    fin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fin)
    OUT.mkdir(exist_ok=True)

    data = mlp_data()
    # The build is refereed on the unbroken teacher-A stream; the
    # derived program returns its first unknown, so the float check
    # watches W1__0.
    srcA = derive.derive_sgd(SELECTION, ["x", "yt"], FLIP + 1, "mlp",
                             init=INIT)
    (OUT / "mlp_d.sel").write_text(srcA)
    sidecar = {"name": "mlp3", "function": "mlp",
               "streams": [{"name": "x", "size": 2}, "yt"],
               "constants": {},
               "format": {"width": 24, "fraction": 16},
               "float_check": {"call": "mlp(x, yt)", "register": "W1__0",
                               "max_error": 0.02}}
    dataA = {"x": data["x"][:FLIP + 1], "yt": data["yt"][:FLIP + 1]}
    rep = sl.build(OUT / "mlp_d.sel", sidecar, OUT, dataA)
    print(f"[build] mlp3 (derived): {len(rep['registers'])} "
          f"registers, err vs SEL {rep['max_error_vs_sel']:.2e}")
    fin.icarus("mlp3", "RTL OK")

    # ---- learning and re-learning, read off the exact integer trace
    src = derive.derive_sgd(SELECTION, ["x", "yt"], T + 1, "mlp",
                            init=INIT)
    d = sl.read_function(src, "mlp", [{"name": "x", "size": 2}, "yt"],
                     {}, 24, 16, "mlp3")
    xs = np.array(data["x"])
    sv = {"x__0": xs[:, 0].tolist(), "x__1": xs[:, 1].tolist(),
          "yt": data["yt"]}
    trace = sl.reference_run(d, sv)   # it quantizes internally
    e_start = _pred_err(trace, data, 16, 1, 0)
    e_learned = _pred_err(trace, data, 16, FLIP - 1, 0)
    e_broken = _pred_err(trace, data, 16, FLIP - 1, 1)
    e_again = _pred_err(trace, data, 16, T, 1)
    print(f"[learn] start {e_start:.3f} -> learned {e_learned:.3f}; "
          f"the flipped teacher scores {e_broken:.3f} there -> "
          f"re-learned {e_again:.3f}")
    assert e_learned < e_start / 3, "the derived update did not learn"
    assert e_broken > 3 * e_learned, "the teacher change left no mark"
    assert e_again < e_broken / 3, "the net did not re-learn after the flip"

    # ---- SEL itself re-learns over the flip (same behavior, its own
    # trajectory): the float referee for the part the build cannot pin
    import sel
    ps = sel.Program(src, data={"x": data["x"], "yt": data["yt"]})
    w2s = np.asarray(ps.eval("mlp(x, yt)"), dtype=float)
    assert w2s.shape[0] == T + 1
    # recompute SEL's own prediction error from its register series:
    # cheap proxy -- w2 must MOVE at the flip and settle after
    move_flip = float(np.abs(w2s[FLIP + 60] - w2s[FLIP]).max())
    move_end = float(np.abs(w2s[T] - w2s[T - 60]).max())
    assert move_flip > 5 * move_end, (move_flip, move_end)
    print(f"[sel] float referee re-learns too: w2 moves {move_flip:.3f} "
          f"after the flip, {move_end:.4f} once settled")

    # ---- teeth: a wrong step size derives a DIFFERENT program
    wrong = derive.derive_sgd(SELECTION.replace("0.025", "0.03"),
                              ["x", "yt"], T + 1, "mlp", init=INIT)
    assert wrong != src and "0.06" in wrong

    # ---- the refusals, by name
    try:
        derive.derive_sgd(
            "loss = @[W1: [3, 2], v: [2]] E ((z . relu(W1 v))^2)\n"
            "loss via sgd(0.025)", ["z"], 10, "bad")
        raise AssertionError("the transposed adjoint was not refused")
    except sl.Refuse as e:
        assert "transposed" in str(e), e
        print(f"[refuse] {e}")
    try:
        sl.build_source = None  # (no such attr; keep namespace clean)
    except Exception:
        pass
    bad = ("g(x) = y\n  where y[t: 0..9] = y[t-1] + (x[t-1] > 1)\n"
           "        y[0] = 0\n")
    (OUT / "badgate.sel").write_text(bad)
    try:
        sl.build(OUT / "badgate.sel",
                 {"name": "badgate", "function": "g", "streams": ["x"],
                  "constants": {},
                  "format": {"width": 16, "fraction": 10},
                  "float_check": {"call": "g(x)", "register": "y",
                                  "max_error": 0.01}},
                 OUT, {"x": [0.5] * 10})
        raise AssertionError("the (u > 1) comparison was not refused")
    except sl.Refuse as e:
        assert "(u > 0)" in str(e), e
        print(f"[refuse] {e}")

    print("example_mlp: all checks passed -- the ReLU learner is "
          "derived, bit-exact, and it re-learns")


if __name__ == "__main__":
    main()
