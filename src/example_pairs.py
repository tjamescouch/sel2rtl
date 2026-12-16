"""Self-attention to RTL: runtime QK^T. SEL trains a full S x S attention
head on a pairing task -- tokens come in +/-p pairs and each token must
attend to its partner -- and the head compiles to Q5.11 Verilog where the
score matrix is sixteen runtime-by-runtime dot products (no weight folding
possible), four row softmaxes share one exp LUT, and one restoring divider
is time-multiplexed across the rows.

The task is chosen because dot-product attention solves it *exactly*: with
features (p, p^2, 1), the score q_i . k_j can realize -(p_i + p_j)^2, which
is maximal precisely at the partner. Training starts AT that algebraic
solution and polishes it under two selection-expressed budgets: the score
hinge (|score| <= Q5.11's range) and an anchor to the known structure.
Under the cap, sharpness is bounded; the trained head identifies the
partner on ~86% of holdout tokens, every miss is a near-tie (winner vs
runner-up score gap < 1.5), and the mean attention weight on the true
partner is ~0.69.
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

# ------------------------------------ 2. exact fixed-point mirror (Q5.11)
UQS = np.rint(Uq / np.sqrt(3.0) * SC_UNIT).astype(np.int64)   # fold 1/sqrt(d)
WKQ = np.rint(Wk * SC_UNIT).astype(np.int64)
WVQ = np.rint(WV * SC_UNIT).astype(np.int64)
LUT = [int(round(np.exp(LUT_LO * (1 - i / LUT_N)) * SC_UNIT))
       for i in range(LUT_N)]
LUT_LO_Q = int(LUT_LO * SC_UNIT)


def int_forward(xq):
    """xq: [S, NF] ints. Mirrors the RTL exactly."""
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


T_TESTS = 6
tests = make(123, T_TESTS)[0]
tests_q = np.rint(tests * SC_UNIT).astype(np.int64)
refs = []
for i, seq in enumerate(tests_q):
    outs = int_forward(seq)
    refs.append({"sample": i, "outs": outs})
fx = np.array([r["outs"] for r in refs]) / SC_UNIT
sc_t = np.einsum("nsd,ntd->nst", tests @ Uq, tests @ Wk.T) / np.sqrt(3.0)
At = np.exp(sc_t - sc_t.max(-1, keepdims=True)); At /= At.sum(-1, keepdims=True)
fl = np.einsum("nst,nt->ns", At, tests @ WV)
qgap = float(np.max(np.abs(fx - fl)))
print(f"fixed vs float on test sequences: max gap {qgap:.4f}")
assert qgap < 0.02

# ------------------------------------------------------ 3. emit the Verilog
def fmt(v: int) -> str:
    v = int(v)
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"


ports_in = ",\n".join(f"  input signed [31:0] x{i}_{f}"
                      for i in range(S) for f in range(NF))
proj = []
for i in range(S):
    for d in range(DH):
        terms = " + ".join(f"{fmt(UQS[f, d])} * x{i}_{f}" for f in range(NF))
        proj.append(f"  wire signed [31:0] q{i}_{d} = (({terms}) >>> {FRAC});")
for j in range(S):
    for d in range(DH):
        terms = " + ".join(f"{fmt(WKQ[d, f])} * x{j}_{f}" for f in range(NF))
        proj.append(f"  wire signed [31:0] k{j}_{d} = (({terms}) >>> {FRAC});")
for j in range(S):
    terms = " + ".join(f"{fmt(WVQ[f])} * x{j}_{f}" for f in range(NF))
    proj.append(f"  wire signed [31:0] v{j} = (({terms}) >>> {FRAC});")
# the point of this example: runtime x runtime products
for i in range(S):
    for j in range(S):
        dots = " + ".join(f"q{i}_{d} * k{j}_{d}" for d in range(DH))
        proj.append(f"  wire signed [31:0] s{i}_{j} = (({dots}) >>> {FRAC});")
row_mux = []
for j in range(S):
    sel_s = " : ".join([f"(row == {i}) ? s{i}_{j}" for i in range(S - 1)]
                       + [f"s{S - 1}_{j}"])
    row_mux.append(f"  wire signed [31:0] rs{j} = {sel_s};")
m01 = "((rs0 > rs1) ? rs0 : rs1)"
m23 = "((rs2 > rs3) ? rs2 : rs3)"
tok_mux_s = " : ".join([f"(tok == {j}) ? rs{j}" for j in range(S - 1)]
                       + [f"rs{S - 1}"])
tok_mux_v = " : ".join([f"(tok == {j}) ? v{j}" for j in range(S - 1)]
                       + [f"v{S - 1}"])
lut_lines = "\n".join(f"    elut[{i}] = {fmt(v)};" for i, v in enumerate(LUT))
out_ports = ",\n".join(f"  output reg signed [31:0] out{i}" for i in range(S))

design = f"""// Auto-generated by sel2rtl: S x S self-attention, Q5.11.
// The score matrix is {S * S} runtime-by-runtime dot products; the four row
// softmaxes share one exp LUT and one 32-cycle restoring divider.
module pair_attn(
  input clk,
  input rst,
  input start,
{ports_in},
{out_ports},
  output reg done
);
  reg signed [31:0] elut [0:{LUT_N - 1}];
{chr(10).join(proj)}

  reg [2:0] state;    // 0 idle, 1 accumulate, 2 divide, 3 next row, 4 done
  reg [31:0] row, tok, bit_i;
  reg signed [31:0] esum, num;
  reg [31:0] quo, rem, numa;

{chr(10).join(row_mux)}
  wire signed [31:0] rmax = ({m01} > {m23}) ? {m01} : {m23};
  wire signed [31:0] st = {tok_mux_s};
  wire signed [31:0] vt = {tok_mux_v};
  wire signed [31:0] dd = st - rmax;
  wire [31:0] eidx_raw = (dd - {fmt(LUT_LO_Q)}) >>> 5;
  wire [31:0] eidx = (eidx_raw > {LUT_N - 1}) ? {LUT_N - 1} : eidx_raw;
  wire signed [31:0] ev = (dd <= {fmt(LUT_LO_Q)}) ? 32'sd0 : elut[eidx];
  wire signed [31:0] res = (num < 0) ? (~quo + 1) : quo;

  wire [31:0] rem_next = {{rem[30:0], numa[31]}};
  wire ge = (rem_next >= esum);

  always @(posedge clk) begin
    if (rst) begin
      state <= 0; done <= 1'b0;
    end else case (state)
      3'd0: if (start) begin
        row <= 0; tok <= 0; esum <= 0; num <= 0; done <= 1'b0; state <= 3'd1;
      end
      3'd1: begin
        esum <= esum + ev;
        num <= num + ev * vt;
        if (tok == {S - 1}) begin
          state <= 3'd2; bit_i <= 0; quo <= 0; rem <= 0;
        end else tok <= tok + 1;
      end
      3'd2: begin
        if (bit_i == 0)
          numa <= (num < 0) ? -num : num;
        else if (bit_i <= 32) begin
          rem <= ge ? (rem_next - esum) : rem_next;
          quo <= {{quo[30:0], ge}};
          numa <= {{numa[30:0], 1'b0}};
        end
        if (bit_i == 33) state <= 3'd3;
        else bit_i <= bit_i + 1;
      end
      3'd3: begin
        case (row)
{chr(10).join("          32'd%d: out%d <= res;" % (i, i) for i in range(S))}
        endcase
        if (row == {S - 1}) state <= 3'd4;
        else begin
          row <= row + 1; tok <= 0; esum <= 0; num <= 0; state <= 3'd1;
        end
      end
      3'd4: begin done <= 1'b1; state <= 3'd0; end
    endcase
  end

  initial begin
{lut_lines}
  end
endmodule
"""

cycles_per_row = S + 36
wait = 2 * (S * cycles_per_row + 12)
tb_sets = []
for i, seq in enumerate(tests_q):
    sets = " ".join(f"x{t}_{f} = {fmt(int(seq[t, f]))};"
                    for t in range(S) for f in range(NF))
    outs_fmt = " ".join(f"o{k}=%0d" for k in range(S))
    outs_args = ", ".join(f"out{k}" for k in range(S))
    tb_sets.append(f"    {sets} start = 1;")
    tb_sets.append("    #2 start = 0;")
    tb_sets.append(f'    #{wait} $display("SAMPLE %0d: {outs_fmt} done=%0d", '
                   f"sample, {outs_args}, done);")
    tb_sets.append("    sample = sample + 1;")
tb_regs = "\n".join(f"  reg signed [31:0] x{t}_{f};"
                    for t in range(S) for f in range(NF))
tb_conn = ",\n".join(f"    .x{t}_{f}(x{t}_{f})"
                     for t in range(S) for f in range(NF))
tb_outs = "\n".join(f"  wire signed [31:0] out{k};" for k in range(S))
tb_conn_o = ",\n".join(f"    .out{k}(out{k})" for k in range(S))
tb_zero = " ".join(f"x{t}_{f} = 0;" for t in range(S) for f in range(NF))
tb = f"""module tb;
  reg clk, rst, start;
{tb_regs}
{tb_outs}
  wire done;
  reg [31:0] sample;

  pair_attn dut(.clk(clk), .rst(rst), .start(start),
{tb_conn},
{tb_conn_o},
    .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    {tb_zero}
    #2 rst = 0;
{chr(10).join(tb_sets)}
    #2 $finish;
  end
endmodule
"""

(out_dir / "pair_attn.v").write_text(design)
(out_dir / "pair_tb.v").write_text(tb)
(out_dir / "pair_ref.json").write_text(json.dumps(
    {"frac": FRAC, "hit": hit, "pweight": pweight, "rmse": rmse,
     "baseline": base, "qgap": qgap, "refs": refs}))
print(f"Wrote {out_dir / 'pair_attn.v'} and {out_dir / 'pair_tb.v'}")
