"""End-to-end demo: train a ReLU MLP in SEL, compile to fixed-point Verilog,
and verify bit-exact agreement in owaveform."""
import json
import pathlib
import sys
import numpy as np

# Allow running with sel installed or from ../sel/src
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))
import sel
from sel2rtl import (extract_mlp_layers, quantize, q_ref_forward,
                     prove_no_overflow, emit_verilog, emit_verilog_seq)

here = pathlib.Path(__file__).resolve().parent
out_dir = here.parent / "out"
out_dir.mkdir(exist_ok=True)

# 1. Generate a clean 2D XOR-like dataset
rng = np.random.default_rng(7)
X = rng.uniform(-1.0, 1.0, size=(120, 2))
# Keep points away from axes so a small 2-4-2 ReLU MLP separates cleanly
X = X[np.min(np.abs(X), axis=1) > 0.2]
Y = ((X[:, 0] * X[:, 1]) < 0).astype(np.int32)

# 2. Train in SEL
prog_src = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
net = lin(2, 4) >> relu >> lin(4, 2)
D   = data(X, Y)
-- The logit penalty removes separable cross-entropy's scale-up plateau and
-- bounds the logit dynamic range -- exactly what Q8.8 fixed point wants
-- downstream (worst-case logit 18.5x smaller here). A full newton certificate
-- would additionally need weight decay to break the ReLU rescaling symmetry
-- (relu(a z) / a is invariant), and module params aren't addressable in the
-- objective today, so the fit stays with lbfgs.
fit = @ E[(x, y) ~ D] (xent(net x, y) + lam * mean((net x)^2))
fit via lbfgs
acc = E[(x, y) ~ D] (top(net x) = y)
"""
p = sel.Program(prog_src, data={"X": X, "Y": Y, "lam": 1e-3}, seed=0)
w = p.run("fit")
print(w)
acc = float(p.eval("acc"))
print(f"SEL float64 accuracy: {acc:.4f}")
assert acc == 1.0

# 3. Extract layers & quantize to Q8.8 fixed-point
FRAC = 8
layers = extract_mlp_layers(w, [("lin0", True), ("lin1", False)])

# Prove (not spot-check) that no input in [-1, 1]^2 can overflow the 32-bit
# datapath -- interval arithmetic over the quantized weights.
headroom = prove_no_overflow(layers, FRAC, x_abs_max=1.0)
print(f"overflow proof: 32-bit datapath safe for all |x| <= 1.0, "
      f"headroom {headroom:.0f}x")

test_pts = np.array([
    [ 0.75,  0.75],  # class 0
    [-0.75, -0.75],  # class 0
    [ 0.75, -0.75],  # class 1
    [-0.75,  0.75],  # class 1
    [ 0.40,  0.60],  # class 0
    [-0.50,  0.35],  # class 1
], dtype=np.float64)
test_q = quantize(test_pts, FRAC)

# 4. Compute exact fixed-point reference & emit Verilog
refs = []
for i, xq in enumerate(test_q):
    logits, pred = q_ref_forward(layers, xq, FRAC)
    refs.append({"sample": i, "pred": pred, "logits": logits.tolist()})
    print(f"Ref sample {i}: x_q={xq.tolist()} -> pred={pred}, logits={logits.tolist()}")

design_v, tb_v = emit_verilog(layers, test_q, frac=FRAC, name="xor_net")
(out_dir / "xor_net.v").write_text(design_v)
(out_dir / "xor_net_tb.v").write_text(tb_v)
# the sequential engine: same arithmetic, weights in memories, 1 MAC/cycle
seq_v, seq_tb_v = emit_verilog_seq(layers, test_q, frac=FRAC)
(out_dir / "mlp_seq.v").write_text(seq_v)
(out_dir / "mlp_seq_tb.v").write_text(seq_tb_v)
(out_dir / "ref.json").write_text(json.dumps(refs, indent=2))
# Layers + training set for render.py (the hero image draws the shipped net)
(out_dir / "layers.json").write_text(json.dumps({
    "frac": FRAC,
    "headroom": headroom,
    "acc": acc,
    "layers": [{"name": l.name, "W": l.W.tolist(), "b": l.b.tolist(),
                "relu": l.relu} for l in layers],
    "X": X.tolist(), "Y": Y.tolist(),
    "tests": test_pts.tolist(),
}))
print(f"Wrote {out_dir / 'xor_net.v'} and {out_dir / 'xor_net_tb.v'}")
