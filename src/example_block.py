"""A transformer block in Q5.11 RTL: attention -> residual -> layernorm ->
relu MLP -> residual -> readout, trained in SEL, verified bit-for-bit.

Task: tokens come in +/-p pairs; each token must output (partner value)^2
- 1/2 -- retrieval composed with computation. Attention retrieves, the MLP
squares. Training is staged, merton-style: stage 1 trains the attention
head (the example_pairs objective, anchored to the exact algebraic
solution, hinge-capped to Q5.11); stage 2 freezes the attention matrix and
trains the value path, MLP and readout through the layernorm and both
residuals, with every weight hinge-capped to |w| <= 4.

The measured error budget (holdout, asserted below): the full block
reaches rmse ~0.19 against a 0.30 baseline, beating the naive
soft-retrieve-then-square floor (~0.22); the same pipeline with oracle
one-hot attention reaches rmse ~0.007. The MLP is essentially perfect --
the entire remaining error is attention softness, i.e. the Q5.11 score
cap. The fixed-point datapath tracks the float block to within 0.007.

RTL notes: the 16 attention divisions (4 rows x 4 value channels) share
one restoring divider; layernorm reuses the ln4 algorithm (exact 4x - sum
centering, exact Q26 variance, rsqrt LUT + Newton) on z >> 2 -- layernorm
is scale-invariant, and the pre-shift is what makes the variance
accumulation provably fit in 32 bits (sum c2^2 <= 64 * zs_bound^2 < 2^31,
checked at emit time from the quantized weights).
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))
import sel

here = pathlib.Path(__file__).resolve().parent
out_dir = here.parent / "out"
out_dir.mkdir(exist_ok=True)

S, NF, DH, H = 4, 4, 3, 6
FRAC = 11
SC = 1 << FRAC
Q26 = 1 << 26
LUT_N = 1024
ELO = int(-16.0 * SC)
ELUT = [int(round(np.exp(-16.0 * (1 - i / LUT_N)) * SC)) for i in range(LUT_N)]
RLUT = [0] * 256 + [int(round((1.0 / np.sqrt((i + 0.5) * 8 / SC)) * SC))
                    for i in range(256, LUT_N)]
SEP = 0.25
ZSHIFT = 2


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
    vp = np.take_along_axis(vals, partner, 1)
    F = np.stack([P, P**2, np.ones_like(P), vals], 2)
    return F, vp**2 - 0.5, partner


# ----------------------------------------------- stage 1: attention in SEL
F, Y, _ = make(5, 600)
T = np.eye(S)[make(5, 600)[2]]
Ft = np.swapaxes(F, 1, 2).copy()
c = 6.0
Q0 = np.zeros((NF, DH)); Q0[1, 0] = -c; Q0[0, 1] = -2 * c; Q0[2, 2] = -c
K0 = np.zeros((DH, NF)); K0[0, 2] = 1.0; K0[1, 0] = 1.0; K0[2, 1] = 1.0
stage1 = """
D = data(Ft, Fr, T)
fit = @[Uq: [4, 3], Wk: [3, 4]]
  E[(X, Xr, t) ~ D] (mean((softmax((Xr Uq) (Wk X) / s) - t)^2)
                     + lam * mean(relu((Xr Uq) (Wk X) / s - cap)^2
                                + relu(0 - (Xr Uq) (Wk X) / s - cap)^2))
  + mu * (mean((Uq - Q0)^2) + mean((Wk - K0)^2))
fit via lbfgs start Uq: Q0 start Wk: K0
"""
w1 = sel.Program(stage1, data={"Ft": Ft, "Fr": F, "T": T, "s": np.sqrt(3.0),
                               "lam": 1e-2, "cap": 12.0, "mu": 1e-2,
                               "Q0": Q0, "K0": K0}, seed=0).run("fit")
Uq, Wk = np.asarray(w1["Uq"]), np.asarray(w1["Wk"])


def attn_mat(F):
    sc = np.einsum("nsd,ntd->nst", F @ Uq, F @ Wk.T) / np.sqrt(3.0)
    A = np.exp(sc - sc.max(-1, keepdims=True))
    return A / A.sum(-1, keepdims=True), sc


# ------------------------------- stage 2: MLP on the frozen attention matrix
A, _ = attn_mat(F)
stage2 = """
D = data(Xr, A, y)
fit = @[Uv: [4, 4], U1: [4, 6], U2: [6, 4], wr: [4]]
  E[(X, a, y) ~ D] (mean((out wr - y)^2)
    + lam * (mean(relu(Uv * Uv - cb)) + mean(relu(U1 * U1 - cb))
           + mean(relu(U2 * U2 - cb)) + mean(relu(wr * wr - cb))))
  where z = X + a (X Uv),
        mu = (z o4) / 4,
        C = z - reshape(mu, 4, 1) or4,
        vr = ((C * C) o4) / 4,
        rs = (vr + eps) ^ (0 - 0.5),
        L = C * (reshape(rs, 4, 1) or4),
        out = z + relu(L U1) U2
fit via lbfgs start Uv: V0 start U1: W10 start U2: W20 start wr: R0
"""
r0 = np.random.default_rng(3)
w2 = sel.Program(stage2, data={"Xr": F, "A": A, "y": Y, "o4": np.ones(S),
                               "or4": np.ones((1, NF)), "eps": 1e-4,
                               "lam": 1e-2, "cb": 16.0,
                               "V0": r0.normal(0, 0.4, (NF, NF)),
                               "W10": r0.normal(0, 0.4, (NF, H)),
                               "W20": r0.normal(0, 0.4, (H, NF)),
                               "R0": r0.normal(0, 0.4, NF)}, seed=0).run("fit")
Uv, U1, U2, wr = (np.asarray(w2[k]) for k in ("Uv", "U1", "U2", "wr"))


def float_block(F):
    A, _ = attn_mat(F)
    z = F + A @ (F @ Uv)
    L = (z - z.mean(-1, keepdims=True)) / np.sqrt(z.var(-1, keepdims=True) + 1e-4)
    return (z + np.maximum(L @ U1, 0) @ U2) @ wr


# -------------------------------------------- the measured error budget
Fh, Yh, ph = make(99, 1000)
Ah, sch = attn_mat(Fh)
pred = float_block(Fh)
rmse = float(np.sqrt(np.mean((pred - Yh) ** 2)))
base = float(Yh.std())
vt = np.einsum("nst,nt->ns", Ah, Fh[:, :, 3])
blend_floor = float(np.sqrt(np.mean((vt**2 - 0.5 - Yh) ** 2)))
hit = float(np.mean(np.argmax(Ah, -1) == ph))
pw = float(Ah[np.arange(len(Fh))[:, None], np.arange(S)[None, :], ph].mean())
# the MLP-capacity ceiling: the identical architecture trained with oracle
# one-hot attention (if this is near zero, attention softness is the whole
# remaining error, and the Q5.11 score cap is the measured bottleneck).
# This is a capacity claim -- ANY start that reaches it proves it -- and
# lbfgs basins are platform-sensitive, so take the best of a few starts.
Ao = np.eye(S)[make(5, 600)[2]]
oracle = np.inf
for sd in (11, 12, 13):
    ro = np.random.default_rng(sd)
    wo = sel.Program(stage2, data={"Xr": F, "A": Ao, "y": Y, "o4": np.ones(S),
                                   "or4": np.ones((1, NF)), "eps": 1e-4,
                                   "lam": 1e-2, "cb": 16.0,
                                   "V0": ro.normal(0, 0.4, (NF, NF)),
                                   "W10": ro.normal(0, 0.4, (NF, H)),
                                   "W20": ro.normal(0, 0.4, (H, NF)),
                                   "R0": ro.normal(0, 0.4, NF)}, seed=0).run("fit")
    Uvo, U1o, U2o, wro = (np.asarray(wo[k]) for k in ("Uv", "U1", "U2", "wr"))
    zo = Fh + np.eye(S)[ph] @ (Fh @ Uvo)
    Lo = (zo - zo.mean(-1, keepdims=True)) / np.sqrt(zo.var(-1, keepdims=True) + 1e-4)
    cand = float(np.sqrt(np.mean(
        ((zo + np.maximum(Lo @ U1o, 0) @ U2o) @ wro - Yh) ** 2)))
    oracle = min(oracle, cand)
    if oracle < 0.02:
        break
print(f"block rmse {rmse:.4f} | blend-floor {blend_floor:.4f} | "
      f"baseline {base:.4f} | oracle-attention {oracle:.4f}")
print(f"attention: partner hit {100 * hit:.1f}%, mean partner weight {pw:.3f}")
assert rmse < 0.21 and rmse < blend_floor      # the MLP beats naive squaring
assert rmse < base / 1.5
assert oracle < 0.02                           # the MLP itself is near-exact
assert hit > 0.90 and pw > 0.70
assert float(np.abs(sch).max()) < 16.0         # Q5.11 carries every score

# -------------------------------------- quantize + exact fixed-point mirror
UQS = np.rint(Uq / np.sqrt(3.0) * SC).astype(np.int64)
WKQ = np.rint(Wk * SC).astype(np.int64)
UVQ = np.rint(Uv * SC).astype(np.int64)
U1Q = np.rint(U1 * SC).astype(np.int64)
U2Q = np.rint(U2 * SC).astype(np.int64)
WRQ = np.rint(wr * SC).astype(np.int64)

# interval overflow proof: |x| <= 1 (all four features), so every MAC and
# the layernorm variance accumulation are bounded from the quantized
# weights alone; no summation order can wrap 32 bits.
LIM = 1 << 31
xb = SC
qb = max(int(np.abs(UQS[:, d]).sum()) * xb >> FRAC for d in range(DH)) + 1
kb = max(int(np.abs(WKQ[d, :]).sum()) * xb >> FRAC for d in range(DH)) + 1
vb = max(int(np.abs(UVQ[:, c]).sum()) * xb >> FRAC for c in range(NF)) + 1
assert max(int(np.abs(UQS[:, d]).sum()) for d in range(DH)) * xb < LIM
assert max(int(np.abs(WKQ[d, :]).sum()) for d in range(DH)) * xb < LIM
assert max(int(np.abs(UVQ[:, c]).sum()) for c in range(NF)) * xb < LIM
assert DH * qb * kb < LIM                      # score dot
assert S * (SC - 1) * vb < LIM                 # softmax numerators
zb = xb + vb                                   # att is a convex combination
zsb = zb >> ZSHIFT
assert 64 * zsb * zsb < LIM                    # layernorm variance (exact)
lnb = int(2.0 * SC)                            # |LN| <= sqrt(3) + impl slack
hb = max(int(np.abs(U1Q[:, u]).sum()) * lnb >> FRAC for u in range(H)) + 1
assert max(int(np.abs(U1Q[:, u]).sum()) for u in range(H)) * lnb < LIM
mb = max(int(np.abs(U2Q[:, c]).sum()) * hb >> FRAC for c in range(NF)) + 1
assert max(int(np.abs(U2Q[:, cc]).sum()) for cc in range(NF)) * hb < LIM
assert int(np.abs(WRQ).sum()) * (zb + mb) < LIM
print(f"overflow proof: every accumulator bounded below 2^31 "
      f"(worst headroom {LIM / max(DH * qb * kb, 64 * zsb * zsb, int(np.abs(WRQ).sum()) * (zb + mb)):.1f}x)")


def sdiv(num, den):
    s = num < 0
    o = (-num if s else num) // den
    return -o if s else o


def int_block(xq):
    q = [[int(sum(UQS[f, d] * xq[i, f] for f in range(NF))) >> FRAC
          for d in range(DH)] for i in range(S)]
    k = [[int(sum(WKQ[d, f] * xq[j, f] for f in range(NF))) >> FRAC
          for d in range(DH)] for j in range(S)]
    xv = [[int(sum(UVQ[f, c] * xq[j, f] for f in range(NF))) >> FRAC
           for c in range(NF)] for j in range(S)]
    s = [[sum(q[i][d] * k[j][d] for d in range(DH)) >> FRAC
          for j in range(S)] for i in range(S)]
    preds = []
    for i in range(S):
        m = max(s[i])
        esum, num = 0, [0] * NF
        for j in range(S):
            d = s[i][j] - m
            e = 0 if d <= ELO else ELUT[min(LUT_N - 1, (d - ELO) >> 5)]
            esum += e
            for cc in range(NF):
                num[cc] += e * xv[j][cc]
        att = [sdiv(num[cc], esum) for cc in range(NF)]
        z = [int(xq[i, cc]) + att[cc] for cc in range(NF)]
        zs = [v >> ZSHIFT for v in z]            # layernorm is scale-invariant
        ssum = sum(zs)
        c2 = [(v << 2) - ssum for v in zs]
        var = (sum(v * v for v in c2) >> 2) + 1
        mm, kk = var, 0
        while mm >= (Q26 << 2): mm >>= 2; kk += 1
        while mm < Q26:         mm <<= 2; kk -= 1
        m11 = mm >> 15
        y0 = RLUT[m11 >> 3]
        t = (((m11 * y0) >> FRAC) * y0) >> FRAC
        y1 = (y0 * (3 * SC - t)) >> (FRAC + 1)
        L = []
        for v in c2:
            prod = v * y1
            sh = 13 + kk
            L.append((prod >> sh) if sh >= 0 else (prod << -sh))
        hh = [max(0, int(sum(U1Q[cc, u] * L[cc] for cc in range(NF))) >> FRAC)
              for u in range(H)]
        mo = [int(sum(U2Q[u, cc] * hh[u] for u in range(H))) >> FRAC
              for cc in range(NF)]
        out = [z[cc] + mo[cc] for cc in range(NF)]
        preds.append(int(sum(WRQ[cc] * out[cc] for cc in range(NF))) >> FRAC)
    return preds


Fg, _, _ = make(77, 200)
Fgq = np.rint(Fg * SC).astype(np.int64)
fx = np.array([int_block(x) for x in Fgq]) / SC
qgap = float(np.abs(fx - float_block(Fg)).max())
print(f"fixed vs float on 200 sequences: max gap {qgap:.4f}")
assert qgap < 0.02

T_TESTS = 6
tests_q = np.rint(make(123, T_TESTS)[0] * SC).astype(np.int64)
refs = [{"sample": i, "outs": int_block(seq)} for i, seq in enumerate(tests_q)]

# ------------------------------------------------------------ emit Verilog
def fmt(v: int) -> str:
    v = int(v)
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"


ports_in = ",\n".join(f"  input signed [31:0] x{i}_{f}"
                      for i in range(S) for f in range(NF))
out_ports = ",\n".join(f"  output reg signed [31:0] pred{i}" for i in range(S))
wires = []
for i in range(S):
    for d in range(DH):
        t = " + ".join(f"{fmt(UQS[f, d])} * x{i}_{f}" for f in range(NF))
        wires.append(f"  wire signed [31:0] q{i}_{d} = (({t}) >>> {FRAC});")
for j in range(S):
    for d in range(DH):
        t = " + ".join(f"{fmt(WKQ[d, f])} * x{j}_{f}" for f in range(NF))
        wires.append(f"  wire signed [31:0] k{j}_{d} = (({t}) >>> {FRAC});")
for j in range(S):
    for cc in range(NF):
        t = " + ".join(f"{fmt(UVQ[f, cc])} * x{j}_{f}" for f in range(NF))
        wires.append(f"  wire signed [31:0] xv{j}_{cc} = (({t}) >>> {FRAC});")
for i in range(S):
    for j in range(S):
        t = " + ".join(f"q{i}_{d} * k{j}_{d}" for d in range(DH))
        wires.append(f"  wire signed [31:0] s{i}_{j} = (({t}) >>> {FRAC});")

row_mux = []
for j in range(S):
    msel = " : ".join([f"(row == {i}) ? s{i}_{j}" for i in range(S - 1)]
                      + [f"s{S - 1}_{j}"])
    row_mux.append(f"  wire signed [31:0] rs{j} = {msel};")
m01 = "((rs0 > rs1) ? rs0 : rs1)"
m23 = "((rs2 > rs3) ? rs2 : rs3)"
tok_s = " : ".join([f"(tok == {j}) ? rs{j}" for j in range(S - 1)] + [f"rs{S - 1}"])
xvt = []
for cc in range(NF):
    msel = " : ".join([f"(tok == {j}) ? xv{j}_{cc}" for j in range(S - 1)]
                      + [f"xv{S - 1}_{cc}"])
    xvt.append(f"  wire signed [31:0] xvt{cc} = {msel};")
num_sel = " : ".join([f"(ch == {cc}) ? num{cc}" for cc in range(NF - 1)]
                     + [f"num{NF - 1}"])

att_store = []
for i in range(S):
    inner = "\n".join(f"          2'd{cc}: att{i}_{cc} <= res;" for cc in range(NF))
    att_store.append(f"""        2'd{i}: case (ch[1:0])
{inner}
        endcase""")

zw = []
for i in range(S):
    for cc in range(NF):
        zw.append(f"  wire signed [31:0] z{i}_{cc} = x{i}_{cc} + att{i}_{cc};")
        zw.append(f"  wire signed [31:0] zs{i}_{cc} = z{i}_{cc} >>> {ZSHIFT};")
for i in range(S):
    t = " + ".join(f"zs{i}_{cc}" for cc in range(NF))
    zw.append(f"  wire signed [31:0] zsum{i} = {t};")
    for cc in range(NF):
        zw.append(f"  wire signed [31:0] c2_{i}_{cc} = (zs{i}_{cc} <<< 2) - zsum{i};")
    t = " + ".join(f"c2_{i}_{cc} * c2_{i}_{cc}" for cc in range(NF))
    zw.append(f"  wire signed [31:0] var{i} = (({t}) >>> 2) + 32'sd1;")
var_mux = " : ".join([f"(tok == {i}) ? var{i}" for i in range(S - 1)]
                     + [f"var{S - 1}"])
c2t, zt = [], []
for cc in range(NF):
    msel = " : ".join([f"(tok == {i}) ? c2_{i}_{cc}" for i in range(S - 1)]
                      + [f"c2_{S - 1}_{cc}"])
    c2t.append(f"  wire signed [31:0] c2t{cc} = {msel};")
    msel = " : ".join([f"(tok == {i}) ? z{i}_{cc}" for i in range(S - 1)]
                      + [f"z{S - 1}_{cc}"])
    zt.append(f"  wire signed [31:0] zt{cc} = {msel};")
mlp = []
for cc in range(NF):
    mlp.append(f"""  wire signed [31:0] L{cc} = (sh >= 0)
    ? ((c2t{cc} * y1) >>> sh) : ((c2t{cc} * y1) <<< (0 - sh));""")
for u in range(H):
    t = " + ".join(f"{fmt(U1Q[cc, u])} * L{cc}" for cc in range(NF))
    mlp.append(f"  wire signed [31:0] hraw{u} = (({t}) >>> {FRAC});")
    mlp.append(f"  wire signed [31:0] h{u} = (hraw{u} < 0) ? 32'sd0 : hraw{u};")
for cc in range(NF):
    t = " + ".join(f"{fmt(U2Q[u, cc])} * h{u}" for u in range(H))
    mlp.append(f"  wire signed [31:0] mo{cc} = (({t}) >>> {FRAC});")
    mlp.append(f"  wire signed [31:0] o{cc} = zt{cc} + mo{cc};")
t = " + ".join(f"{fmt(WRQ[cc])} * o{cc}" for cc in range(NF))
mlp.append(f"  wire signed [31:0] predw = (({t}) >>> {FRAC});")
pred_store = "\n".join(f"          2'd{i}: pred{i} <= predw;" for i in range(S))
elut_lines = "\n".join(f"    elut[{i}] = {fmt(v)};" for i, v in enumerate(ELUT))
rlut_lines = "\n".join(f"    rlut[{i}] = {fmt(v)};" for i, v in enumerate(RLUT))
att_regs = "\n".join(
    f"  reg signed [31:0] att{i}_{cc};" for i in range(S) for cc in range(NF))
num_accum = "\n".join(
    f"        num{cc} <= num{cc} + ev * xvt{cc};" for cc in range(NF))
num_zero = " ".join(f"num{cc} <= 0;" for cc in range(NF))
num_regs = ", ".join(f"num{cc}" for cc in range(NF))

design = f"""// Auto-generated by sel2rtl: one transformer block, Q5.11.
// Attention (runtime QK^T, 4-channel values, one shared divider for all
// 16 divisions) -> residual -> layernorm (scale-invariant >> {ZSHIFT},
// exact Q26 variance, rsqrt LUT + Newton) -> relu MLP -> residual ->
// readout. See example_block.py for the error budget and overflow proof.
module block4(
  input clk,
  input rst,
  input start,
{ports_in},
{out_ports},
  output reg done
);
  reg signed [31:0] elut [0:{LUT_N - 1}];
  reg signed [31:0] rlut [0:{LUT_N - 1}];
{chr(10).join(wires)}

  reg [2:0] state;  // 0 idle, 1 accum, 2 divide, 3 row-next, 4 ln-load,
                    // 5 ln-reduce, 6 token-out, 7 done-hold
  reg [31:0] row, tok, ch, bit_i;
  reg signed [31:0] esum, {num_regs};
  reg [31:0] quo, rem, numa;
  reg signed [31:0] m;
  reg signed [31:0] kk;
{att_regs}

{chr(10).join(row_mux)}
  wire signed [31:0] rmax = ({m01} > {m23}) ? {m01} : {m23};
  wire signed [31:0] st = {tok_s};
{chr(10).join(xvt)}
  wire signed [31:0] dd = st - rmax;
  wire [31:0] eidx_raw = (dd - {fmt(ELO)}) >>> 5;
  wire [31:0] eidx = (eidx_raw > {LUT_N - 1}) ? {LUT_N - 1} : eidx_raw;
  wire signed [31:0] ev = (dd <= {fmt(ELO)}) ? 32'sd0 : elut[eidx];
  wire signed [31:0] numsel = {num_sel};
  wire signed [31:0] res = (numsel < 0) ? (~quo + 1) : quo;
  wire [31:0] rem_next = {{rem[30:0], numa[31]}};
  wire ge = (rem_next >= esum);

{chr(10).join(zw)}
  wire signed [31:0] varm = {var_mux};
{chr(10).join(c2t)}
{chr(10).join(zt)}
  wire signed [31:0] m11 = m >>> 15;
  wire signed [31:0] y0 = rlut[m11 >>> 3];
  wire signed [31:0] tnw = (((m11 * y0) >>> {FRAC}) * y0) >>> {FRAC};
  wire signed [31:0] y1 = (y0 * ({fmt(3 * SC)} - tnw)) >>> {FRAC + 1};
  wire signed [31:0] sh = 32'sd13 + kk;
{chr(10).join(mlp)}

  always @(posedge clk) begin
    if (rst) begin
      state <= 0; done <= 1'b0;
    end else case (state)
      3'd0: if (start) begin
        row <= 0; tok <= 0; ch <= 0; esum <= 0; {num_zero}
        done <= 1'b0; state <= 3'd1;
      end
      3'd1: begin
        esum <= esum + ev;
{num_accum}
        if (tok == {S - 1}) begin
          state <= 3'd2; ch <= 0; bit_i <= 0; quo <= 0; rem <= 0;
        end else tok <= tok + 1;
      end
      3'd2: begin
        if (bit_i == 0)
          numa <= (numsel < 0) ? -numsel : numsel;
        else if (bit_i <= 32) begin
          rem <= ge ? (rem_next - esum) : rem_next;
          quo <= {{quo[30:0], ge}};
          numa <= {{numa[30:0], 1'b0}};
        end
        if (bit_i == 33) begin
          case (row[1:0])
{chr(10).join(att_store)}
          endcase
          if (ch == {NF - 1}) state <= 3'd3;
          else begin ch <= ch + 1; bit_i <= 0; quo <= 0; rem <= 0; end
        end else bit_i <= bit_i + 1;
      end
      3'd3: begin
        if (row == {S - 1}) begin tok <= 0; state <= 3'd4; end
        else begin
          row <= row + 1; tok <= 0; esum <= 0; {num_zero}
          state <= 3'd1;
        end
      end
      3'd4: begin m <= varm; kk <= 0; state <= 3'd5; end
      3'd5: begin
        if (m >= {fmt(Q26 << 2)}) begin m <= m >>> 2; kk <= kk + 1; end
        else if (m < {fmt(Q26)}) begin m <= m <<< 2; kk <= kk - 1; end
        else state <= 3'd6;
      end
      3'd6: begin
        case (tok[1:0])
{pred_store}
        endcase
        if (tok == {S - 1}) state <= 3'd7;
        else begin tok <= tok + 1; state <= 3'd4; end
      end
      3'd7: begin done <= 1'b1; state <= 3'd0; end
    endcase
  end

  initial begin
{elut_lines}
{rlut_lines}
  end
endmodule
"""

cycles = S * (S + NF * 36 + 4) + S * 24 + 16
wait = 2 * cycles
tb_lines = []
for i, seq in enumerate(tests_q):
    sets = " ".join(f"x{t}_{f} = {fmt(int(seq[t, f]))};"
                    for t in range(S) for f in range(NF))
    tb_lines.append(f"    {sets} start = 1;")
    tb_lines.append("    #2 start = 0;")
    tb_lines.append(f'    #{wait} $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d '
                    f'o3=%0d done=%0d", sample, pred0, pred1, pred2, pred3, '
                    f"done);")
    tb_lines.append("    sample = sample + 1;")
tb_regs = "\n".join(f"  reg signed [31:0] x{t}_{f};"
                    for t in range(S) for f in range(NF))
tb_conn = ",\n".join(f"    .x{t}_{f}(x{t}_{f})"
                     for t in range(S) for f in range(NF))
tb_outs = "\n".join(f"  wire signed [31:0] pred{i};" for i in range(S))
tb_conn_o = ",\n".join(f"    .pred{i}(pred{i})" for i in range(S))
tb_zero = " ".join(f"x{t}_{f} = 0;" for t in range(S) for f in range(NF))
tb = f"""module tb;
  reg clk, rst, start;
{tb_regs}
{tb_outs}
  wire done;
  reg [31:0] sample;

  block4 dut(.clk(clk), .rst(rst), .start(start),
{tb_conn},
{tb_conn_o},
    .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    {tb_zero}
    #2 rst = 0;
{chr(10).join(tb_lines)}
    #2 $finish;
  end
endmodule
"""

(out_dir / "block4.v").write_text(design)
(out_dir / "block4_tb.v").write_text(tb)
(out_dir / "block4_ref.json").write_text(json.dumps(
    {"frac": FRAC, "rmse": rmse, "baseline": base, "blend_floor": blend_floor,
     "oracle": oracle, "hit": hit, "pweight": pw, "qgap": qgap, "refs": refs,
     "weights": {"Uq": Uq.tolist(), "Wk": Wk.tolist(), "Uv": Uv.tolist(),
                 "U1": U1.tolist(), "U2": U2.tolist(), "wr": wr.tolist()},
     "test_targets": make(123, T_TESTS)[1].tolist(),
     "test_partners": make(123, T_TESTS)[2].tolist(),
     "test_features": make(123, T_TESTS)[0].tolist(),
     # the 200-sequence sweep above, for example_block_sel.py to be held to
     "sweep": {"features": Fg.tolist(), "outs": (fx * SC).astype(int).tolist(),
               "float": float_block(Fg).tolist()}}))
print(f"Wrote {out_dir / 'block4.v'} and {out_dir / 'block4_tb.v'}")

# ---------------------------------------------- the sequential engine (v2)
# One shared multiplier instead of 256: the micro-op engine for the board.
# block_seq traces int_block onto a schedule, proves the schedule replays
# int_block exactly on every test and the 200-sample sweep, and emits the
# engine with the same ports as block4.
from sel2rtl import block_seq

P = dict(S=S, NF=NF, DH=DH, H=H, FRAC=FRAC, ZSHIFT=ZSHIFT, Q26=Q26, SC=SC,
         ELO=ELO, ELUT=ELUT, RLUT=RLUT)
W = {"UQS": UQS, "WKQ": WKQ, "UVQ": UVQ, "U1Q": U1Q, "U2Q": U2Q,
     "WRQ": WRQ}
nops, nwords = block_seq.build(int_block, W, P, tests_q, Fgq, out_dir)
print(f"Wrote {out_dir / 'block4_seq.v'}: {nops} micro-ops, "
      f"{nwords} scratch words, one multiplier")
