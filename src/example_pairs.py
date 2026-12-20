"""Self-attention to RTL: runtime QK^T. SEL trains a full S x S attention
head on a pairing task -- tokens come in +/-p pairs and each token must
attend to its partner -- and slice compiles the head from
examples/slice/pairs.sel: sixteen products of runtime values, on a schedule
of one multiplier and one divider.

The task is chosen because dot-product attention solves it *exactly*: with
features (p, p^2, 1), the score q_i . k_j can realize -(p_i + p_j)^2, which
is maximal precisely at the partner. Training starts AT that algebraic
solution and polishes it under two selection-expressed budgets: the score
hinge (|score| <= Q5.11's range) and an anchor to the known structure.
Under the cap, sharpness is bounded; the trained head identifies the
partner on ~86% of holdout tokens, every miss is a near-tie (winner vs
runner-up score gap < 1.5), and the mean attention weight on the true
partner is ~0.69.

int_forward is an integer model of the same head written by hand. It shares
no code with slice, so the two must only agree within the sidecar's bound.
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

S, NF, DH = 4, 4, 3                     # tokens, features, head dim
FRAC = 11
SC_UNIT = 1 << FRAC
LUT_BITS, LUT_LO = 10, -16.0
LUT_N = 1 << LUT_BITS
SEP = 0.15


def make(seed, n):
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0.4, 1.0, n)
    q2 = rng.uniform(0.4, 1.0, n)
    p2 = np.where(np.abs(q2 - p1) < SEP,
                  np.clip(p1 + np.sign(q2 - p1 + 1e-9) * SEP, 0.4, 1.0), q2)
    vals = rng.uniform(-1, 1, (n, S))
    P = np.stack([p1, -p1, p2, -p2], 1)
    perm = np.argsort(rng.random((n, S)), axis=1)
    P = np.take_along_axis(P, perm, 1)
    partner = np.argsort(np.abs(P[:, :, None] + P[:, None, :]), axis=2)[:, :, 0]
    Y = np.take_along_axis(vals, partner, 1)
    F = np.stack([P, P**2, np.ones_like(P), vals], 2)      # [n, S, NF]
    T = np.eye(S)[partner]
    return F, Y, partner, T


# --------------------------------------------------------- 1. train in SEL
F, Y, _, T = make(5, 600)
Ft = np.swapaxes(F, 1, 2).copy()
c = 6.0                                  # the algebraic start: -(p_i+p_j)^2
Q0 = np.zeros((NF, DH)); Q0[1, 0] = -c; Q0[0, 1] = -2 * c; Q0[2, 2] = -c
K0 = np.zeros((DH, NF)); K0[0, 2] = 1.0; K0[1, 0] = 1.0; K0[2, 1] = 1.0
WV = np.array([0.0, 0.0, 0.0, 1.0])      # readout: the value feature

prog_src = """
D = data(Ft, Fr, T)
fit = @[Uq: [4, 3], Wk: [3, 4]]
  E[(X, Xr, t) ~ D] (mean((softmax((Xr Uq) (Wk X) / s) - t)^2)
                     + lam * mean(relu((Xr Uq) (Wk X) / s - cap)^2
                                + relu(0 - (Xr Uq) (Wk X) / s - cap)^2))
  + mu * (mean((Uq - Q0)^2) + mean((Wk - K0)^2))
fit via lbfgs start Uq: Q0 start Wk: K0
"""
w = sel.Program(prog_src, data={"Ft": Ft, "Fr": F, "T": T, "s": np.sqrt(3.0),
                                "lam": 1e-2, "cap": 12.0, "mu": 1e-2,
                                "Q0": Q0, "K0": K0}, seed=0).run("fit")
Uq, Wk = np.asarray(w["Uq"]), np.asarray(w["Wk"])

Fh, Yh, ph, _ = make(99, 1000)
sc = np.einsum("nsd,ntd->nst", Fh @ Uq, Fh @ Wk.T) / np.sqrt(3.0)
A = np.exp(sc - sc.max(-1, keepdims=True)); A = A / A.sum(-1, keepdims=True)
pred = np.einsum("nst,nt->ns", A, Fh @ WV)
hit = float(np.mean(np.argmax(A, -1) == ph))
pweight = float(A[np.arange(len(Fh))[:, None], np.arange(S)[None, :], ph].mean())
rmse = float(np.sqrt(np.mean((pred - Yh) ** 2)))
base = float(Yh.std())
top2 = np.sort(sc, -1)
gap = top2[..., -1] - top2[..., -2]
miss = np.argmax(A, -1) != ph
miss_gap = float(gap[miss].max()) if miss.any() else 0.0
print(f"pairing head: partner hit {100 * hit:.1f}%, mean partner weight "
      f"{pweight:.3f}, retrieval rmse {rmse:.4f} (baseline {base:.3f})")
print(f"every miss is a near-tie: max winner-vs-runner-up gap on misses "
      f"{miss_gap:.3f}")
assert hit > 0.85 and pweight > 0.65
assert rmse < 0.30 and rmse < base / 1.9
assert miss_gap < 1.5                    # never confidently wrong
assert float(np.abs(sc).max()) < 16.0    # Q5.11 carries every score

# ------------------------------------ 2. an integer model by hand (Q5.11)
UQS = np.rint(Uq / np.sqrt(3.0) * SC_UNIT).astype(np.int64)   # fold 1/sqrt(d)
WKQ = np.rint(Wk * SC_UNIT).astype(np.int64)
WVQ = np.rint(WV * SC_UNIT).astype(np.int64)
LUT = [int(round(np.exp(LUT_LO * (1 - i / LUT_N)) * SC_UNIT))
       for i in range(LUT_N)]
LUT_LO_Q = int(LUT_LO * SC_UNIT)


def int_forward(xq):
    """xq: [S, NF] ints, in Q5.11."""
    q = [[int(sum(int(UQS[f, d]) * int(xq[i, f]) for f in range(NF))) >> FRAC
          for d in range(DH)] for i in range(S)]
    k = [[int(sum(int(WKQ[d, f]) * int(xq[j, f]) for f in range(NF))) >> FRAC
          for d in range(DH)] for j in range(S)]
    v = [int(sum(int(WVQ[f]) * int(xq[j, f]) for f in range(NF))) >> FRAC
         for j in range(S)]
    s = [[sum(q[i][d] * k[j][d] for d in range(DH)) >> FRAC
          for j in range(S)] for i in range(S)]
    outs = []
    for i in range(S):
        m = max(s[i])
        esum, num = 0, 0
        for j in range(S):
            d = s[i][j] - m
            e = 0 if d <= LUT_LO_Q else LUT[min(LUT_N - 1, (d - LUT_LO_Q) >> 5)]
            esum += e
            num += e * v[j]
        sign = num < 0
        o = (-num if sign else num) // esum
        outs.append(-o if sign else o)
    return outs


# ------------------------------------- 3. the same head, compiled by slice
EX = here.parent / "examples" / "slice"
sc_ = json.loads((EX / "pairs.json").read_text())
sc_["constants"] = {"Wq": Uq.T.tolist(), "Wk": Wk.tolist(), "wv": WV.tolist()}
NAME, BOUND = sc_["name"], sc_["float_check"]["max_error"]
Xt_, fl = Fh[:200], pred[:200]
flat = Xt_.reshape(len(Xt_), -1)
rep = sl.build(EX / "pairs.sel", sc_, out_dir, {"xs": flat.tolist()})
at = rep["schedule"]
print(f"{NAME}: {len(Xt_)} holdout sequences, max error vs SEL "
      f"{rep['max_error_vs_sel']:.2g} (bound {BOUND}), {at['multipliers']} "
      f"multiplier and {at['dividers']} divider, {at['clocks_per_step']} "
      "clocks each")


def answers(sidecar):
    d = sl.read_design((EX / "pairs.sel").read_text(), sidecar)
    got = sl.reference_run(d, {sl._elem("xs", e): flat[:, e].tolist()
                               for e in range(flat.shape[1])})
    return np.array([got[n] for n, _, _ in d.regs]).T / (1 << d.frac)


hand = np.array([int_forward(x) for x in
                 np.rint(Xt_ * SC_UNIT).astype(np.int64)]) / SC_UNIT
gap = float(np.abs(answers(sc_) - hand).max())
own = float(np.abs(hand - fl).max())
print(f"{NAME}: {gap:.2g} from the hand-written integer model, itself "
      f"{own:.2g} from float (bound {BOUND})")
assert gap < BOUND and own < BOUND
# the comparison can fail: attend to the token least like the partner
wrong = {**sc_, "constants": {**sc_["constants"], "Wq": (-Uq.T).tolist()}}
assert float(np.abs(answers(wrong) - hand).max()) > 10 * BOUND

tools.icarus(NAME, out_dir)
tools.planted(NAME, out_dir, "(a0 + t0)", "a0")
r = equiv.prove_build(EX / "pairs.sel", sc_, out_dir)
if tools.proof(r, "proved"):
    print(f"{NAME}: proved, {r['questions']} questions; named gap: {r['gap']}")
tools.closing("self-attention with a readout compiles from source, and agrees "
              "with SEL and with the hand-written integer model")
