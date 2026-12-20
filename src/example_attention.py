"""Attention-to-RTL: SEL trains a single-query attention head on a retrieval
task (predict the value of the token with the largest key), and the head is
compiled by slice from examples/slice/head.sel, on a schedule of one
multiplier and one divider.

Hardware-aware training, in one line: the score hinge in the SEL objective
IS the fixed-point budget. Q5.11 carries |score| < 16, so the program says
"scores past 12 are penalized" and the trained head lands at |score| <= 13.4.
Without the hinge the unconstrained head drifts to |score| ~ 9000, which no
32-bit Q-format can carry; with it, quantization costs almost nothing.

The explicit-unknown form (no module) is deliberate: it makes the score
penalty expressible, and it exposes a lesson -- explicit unknowns start at
zero, and (q, Wk) = 0 pins a product saddle, so the program supplies random
starts.

int_forward is an integer model of the same head written by hand, with its
own rounding, table and division. It shares no code with slice, so the two
must only agree within the sidecar's bound.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sel
from sel2rtl import equiv, tools
from sel2rtl import slice as sl

here = pathlib.Path(__file__).resolve().parent
out_dir = here.parent / "out"
out_dir.mkdir(exist_ok=True)

S = 4                                   # tokens per sequence
FRAC = 11                               # Q5.11, like the pendulum
SC_UNIT = 1 << FRAC
CAP = 12.0                              # score hinge = the format's budget
LUT_BITS, LUT_LO = 10, -16.0            # exp LUT over [-16, 0)
LUT_N = 1 << LUT_BITS

# ------------------------------------------------------------ 1. the task
rng = np.random.default_rng(3)
N = 400
X = rng.uniform(-1, 1, (N, S, 2))
Y = X[np.arange(N), np.argmax(X[:, :, 0], axis=1), 1]
Xt = np.swapaxes(X, 1, 2).copy()        # samples as [2, S]: no transpose op

# ------------------------------------------------------- 2. train in SEL
prog_src = """
D = data(Xt, Y)
fit = @[q: [2], Wk: [2, 2], Wv: [1, 2]]
  E[(X, y) ~ D] ((sum(softmax((q (Wk X)) / s) * (Wv X)) - y)^2
                 + lam * mean(relu((q (Wk X)) / s - cap)^2
                            + relu(0 - (q (Wk X)) / s - cap)^2))
fit via lbfgs start q: q0 start Wk: K0 start Wv: V0
"""
r0 = np.random.default_rng(0)
w = sel.Program(prog_src,
                data={"Xt": Xt, "Y": Y, "s": np.sqrt(2.0), "lam": 1e-2,
                      "cap": CAP, "q0": r0.normal(0, 0.5, 2),
                      "K0": r0.normal(0, 0.5, (2, 2)),
                      "V0": r0.normal(0, 0.5, (1, 2))},
                seed=0).run("fit")
q, Wk, Wv = (np.asarray(w[k]) for k in ("q", "Wk", "Wv"))
sc = (q @ Wk) / np.sqrt(2.0)            # the folded score vector
wv = Wv.ravel()

def float_forward(Xb):
    sco = Xb @ sc
    A = np.exp(sco - sco.max(-1, keepdims=True))
    A = A / A.sum(-1, keepdims=True)
    return (A * (Xb @ wv)).sum(-1)

Xf = rng.uniform(-1, 1, (200, S, 2))
Yf = Xf[np.arange(200), np.argmax(Xf[:, :, 0], axis=1), 1]
rmse = float(np.sqrt(np.mean((float_forward(Xf) - Yf) ** 2)))
base = float(np.sqrt(np.mean((Yf - Yf.mean()) ** 2)))
print(f"attention head: scores {np.round(sc, 3)}, holdout rmse {rmse:.4f} "
      f"(mean-predictor baseline {base:.3f})")
assert rmse < 0.16 and rmse < base / 3
assert np.abs(sc).sum() < 16.0          # every |score| fits Q5.11
assert np.abs(wv).sum() < 16.0

# ----------------------------------- 3. exact fixed-point reference (Q5.11)
SC_Q = [int(round(v * SC_UNIT)) for v in sc]
WV_Q = [int(round(v * SC_UNIT)) for v in wv]
LUT = [int(round(np.exp(LUT_LO * (1 - i / LUT_N)) * SC_UNIT))
       for i in range(LUT_N)]           # entry i: exp(-16 + 16 i / 1024)

def int_forward(tok_q):
    """tok_q: list of S (x0, x1) integer pairs, in Q5.11."""
    k = [(SC_Q[0] * a + SC_Q[1] * b) >> FRAC for a, b in tok_q]
    v = [(WV_Q[0] * a + WV_Q[1] * b) >> FRAC for a, b in tok_q]
    m = max(k)
    esum, num = 0, 0
    for ki, vi in zip(k, v):
        d = ki - m                                   # <= 0
        if d <= LUT_LO * SC_UNIT:
            e = 0
        else:
            idx = min(LUT_N - 1, (d - int(LUT_LO * SC_UNIT)) >> 5)
            e = LUT[idx]
        esum += e
        num += e * vi
    # truncating signed division, as Verilog's: sign-split on |num|
    sign = num < 0
    out = (-num if sign else num) // esum
    return -out if sign else out, k, v

# ------------------------------------- 4. the same head, compiled by slice
EX = here.parent / "examples" / "slice"
sc_ = json.loads((EX / "head.json").read_text())
sc_["constants"] = {"q": q.tolist(), "Wk": Wk.tolist(), "Wv": wv.tolist()}
NAME, BOUND = sc_["name"], sc_["float_check"]["max_error"]
rep = sl.build(EX / "head.sel", sc_, out_dir, {"xs": Xf.tolist()})
at = rep["schedule"]
print(f"{NAME}: {len(Xf)} holdout sequences, max error vs SEL "
      f"{rep['max_error_vs_sel']:.2g} (bound {BOUND}), {at['multipliers']} "
      f"multiplier and {at['dividers']} divider, {at['clocks_per_step']} "
      "clocks each")


def answers(sidecar):
    d = sl.read_design((EX / "head.sel").read_text(), sidecar)
    flat = {sl._elem("xs", 2 * t + j): Xf[:, t, j].tolist()
            for t in range(S) for j in range(2)}
    return np.array(sl.reference_run(d, flat)["y"]) / (1 << d.frac)


hand = np.array([int_forward([tuple(int(v) for v in t) for t in seq])[0]
                 for seq in np.rint(Xf * SC_UNIT).astype(np.int64)]) / SC_UNIT
gap = float(np.abs(answers(sc_) - hand).max())
own = float(np.abs(hand - float_forward(Xf)).max())
print(f"{NAME}: {gap:.2g} from the hand-written integer model, itself "
      f"{own:.2g} from float (bound {BOUND})")
assert gap < BOUND and own < BOUND
# the comparison can fail: attend to the smallest key, not the largest
wrong = {**sc_, "constants": {**sc_["constants"], "q": (-q).tolist()}}
assert float(np.abs(answers(wrong) - hand).max()) > 10 * BOUND

tools.icarus(NAME, out_dir)
tools.planted(NAME, out_dir, "(a0 + t0)", "a0")
r = equiv.prove_build(EX / "head.sel", sc_, out_dir)
if tools.proof(r, "proved"):
    print(f"{NAME}: proved, {r['questions']} questions; named gap: {r['gap']}")
tools.closing("the attention head compiles from source, and agrees with SEL "
              "and with the hand-written integer model")
