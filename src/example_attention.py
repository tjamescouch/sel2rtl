"""Attention-to-RTL: SEL trains a single-query attention head on a retrieval
task (predict the value of the token with the largest key), and the head is
compiled to fixed-point Verilog with the two primitives a transformer
datapath needs beyond MACs: an exp LUT softmax and a restoring divider.

Hardware-aware training, in one line: the score hinge in the SEL objective
IS the fixed-point budget. Q5.11 carries |score| < 16, so the program says
"scores past 12 are penalized" and the trained head lands at |score| <= 13.4.
Without the hinge the unconstrained head drifts to |score| ~ 9000, which no
32-bit Q-format can carry; with it, quantization costs almost nothing.

The explicit-unknown form (no module) is deliberate: it makes the score
penalty expressible, and it exposes a lesson -- explicit unknowns start at
zero, and (q, Wk) = 0 pins a product saddle, so the program supplies random
starts.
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
    """tok_q: list of S (x0, x1) integer pairs. Mirrors the RTL exactly."""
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

T_TESTS = 8
tests = rng.uniform(-1, 1, (T_TESTS, S, 2))
tests_q = np.rint(tests * SC_UNIT).astype(np.int64)
refs = []
for i, seq in enumerate(tests_q):
    out, _, _ = int_forward([tuple(t) for t in seq])
    refs.append({"sample": i, "out": int(out)})
    print(f"ref {i}: out={out} ({out / SC_UNIT:+.4f}), "
          f"float {float_forward(tests[i][None])[0]:+.4f}")

# fixed point tracks float to LUT resolution
fx = np.array([r["out"] for r in refs]) / SC_UNIT
fl = float_forward(tests)
qgap = float(np.max(np.abs(fx - fl)))
print(f"fixed vs float on test sequences: max gap {qgap:.4f}")
assert qgap < 0.02

# --------------------------------------------------- 4. emit the Verilog
def fmt(v: int) -> str:
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"

ports_in = ",\n".join(f"  input signed [31:0] x{i}_{j}"
                      for i in range(S) for j in range(2))
lut_lines = "\n".join(f"    elut[{i}] = {fmt(v)};" for i, v in enumerate(LUT))
kv_lines = []
for i in range(S):
    kv_lines.append(f"  wire signed [31:0] k{i} = "
                    f"(({fmt(SC_Q[0])} * x{i}_0 + {fmt(SC_Q[1])} * x{i}_1) >>> {FRAC});")
    kv_lines.append(f"  wire signed [31:0] v{i} = "
                    f"(({fmt(WV_Q[0])} * x{i}_0 + {fmt(WV_Q[1])} * x{i}_1) >>> {FRAC});")
max01 = "((k0 > k1) ? k0 : k1)"
max23 = "((k2 > k3) ? k2 : k3)"
design = f"""// Auto-generated by sel2rtl: single-query attention head, Q5.11.
// Softmax = max-subtract + exp LUT; the weighted mean needs one division,
// done by a 32-cycle restoring divider (truncating, sign-split).
module attn_head(
  input clk,
  input rst,
  input start,
{ports_in},
  output reg signed [31:0] out,
  output reg done
);
  reg signed [31:0] elut [0:{LUT_N - 1}];
{chr(10).join(kv_lines)}
  wire signed [31:0] kmax = ({max01} > {max23}) ? {max01} : {max23};

  reg [2:0] state;    // 0 idle, 1 accumulate, 2 div, 3 out
  reg [31:0] tok, bit_i;
  reg signed [31:0] esum, num;
  reg [31:0] quo, rem, numa;

  wire signed [31:0] kt = (tok == 0) ? k0 : (tok == 1) ? k1 : (tok == 2) ? k2 : k3;
  wire signed [31:0] vt = (tok == 0) ? v0 : (tok == 1) ? v1 : (tok == 2) ? v2 : v3;
  wire signed [31:0] d = kt - kmax;
  wire [31:0] eidx_raw = (d - {fmt(int(LUT_LO * SC_UNIT))}) >>> 5;
  wire [31:0] eidx = (eidx_raw > {LUT_N - 1}) ? {LUT_N - 1} : eidx_raw;
  wire signed [31:0] ev = (d <= {fmt(int(LUT_LO * SC_UNIT))}) ? 32'sd0 : elut[eidx];

  wire [31:0] rem_next = {{rem[30:0], numa[31]}};
  wire ge = (rem_next >= esum);

  always @(posedge clk) begin
    if (rst) begin
      state <= 0; done <= 1'b0; out <= 32'sd0;
    end else case (state)
      3'd0: if (start) begin
        tok <= 0; esum <= 0; num <= 0; done <= 1'b0; state <= 3'd1;
      end
      3'd1: begin
        esum <= esum + ev;
        num <= num + ev * vt;   // raw scale; the division by esum restores Q5.11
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
        if (bit_i == 33) begin
          out <= (num < 0) ? (~quo + 1) : quo;   // truncating signed division
          state <= 3'd3;
        end else bit_i <= bit_i + 1;
      end
      3'd3: begin done <= 1'b1; state <= 3'd0; end
    endcase
  end

  initial begin
{lut_lines}
  end
endmodule
"""

tb_sets = []
wait = 2 * (S + 36 + 6)
for i, seq in enumerate(tests_q):
    sets = " ".join(f"x{t}_{j} = {fmt(int(seq[t, j]))};"
                    for t in range(S) for j in range(2))
    tb_sets.append(f"    {sets} start = 1;")
    tb_sets.append("    #2 start = 0;")
    tb_sets.append(f'    #{wait} $display("SAMPLE %0d: out=%0d done=%0d", '
                   f"sample, out, done);")
    tb_sets.append("    sample = sample + 1;")
tb_regs = "\n".join(f"  reg signed [31:0] x{t}_{j};"
                     for t in range(S) for j in range(2))
tb_conn = ",\n".join(f"    .x{t}_{j}(x{t}_{j})"
                      for t in range(S) for j in range(2))
tb_zero = " ".join(f"x{t}_{j} = 0;" for t in range(S) for j in range(2))
tb = f"""module tb;
  reg clk, rst, start;
{tb_regs}
  wire signed [31:0] out;
  wire done;
  reg [31:0] sample;

  attn_head dut(.clk(clk), .rst(rst), .start(start),
{tb_conn},
    .out(out), .done(done));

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

(out_dir / "attn_head.v").write_text(design)
(out_dir / "attn_tb.v").write_text(tb)
(out_dir / "attn_ref.json").write_text(json.dumps(
    {"frac": FRAC, "sc": SC_Q, "wv": WV_Q, "rmse": rmse, "baseline": base,
     "qgap": qgap, "refs": refs}))
print(f"Wrote {out_dir / 'attn_head.v'} and {out_dir / 'attn_tb.v'}")
