"""End-to-end demo: train a ReLU network in SEL, compile it with slice from
examples/slice/xor.sel, and check it: SEL's own answers, Icarus, a proof that
no input in [-1, 1]^2 overflows, and a proof of the Verilog. verify.mjs runs
it in owaveform. Two builds: one clock an answer, and one shared multiplier.
"""
import json
import pathlib
import sys
import numpy as np

# Allow running with sel installed or from ../sel/src
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))
import sel
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sel2rtl import equiv, formal, tools
from sel2rtl import slice as sl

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
-- bounds the logit dynamic range -- exactly what fixed point wants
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

# 3. Compile. The hand-picked points come first (the hero image shows them),
# then every training point.
test_pts = np.array([
    [ 0.75,  0.75],  # class 0
    [-0.75, -0.75],  # class 0
    [ 0.75, -0.75],  # class 1
    [-0.75,  0.75],  # class 1
    [ 0.40,  0.60],  # class 0
    [-0.50,  0.35],  # class 1
], dtype=np.float64)
points = np.concatenate([test_pts, X])
classes = np.concatenate([(test_pts[:, 0] * test_pts[:, 1] < 0), Y])

EX = here.parent / "examples" / "slice"
sc = json.loads((EX / "xor.json").read_text())
sc["constants"] = {name: np.asarray(w[key]).tolist() for name, key in
                   (("W1", "lin0.W"), ("b1", "lin0.b"),
                    ("W2", "lin1.W"), ("b2", "lin1.b"))}
shared = {**sc, "name": "xor_net_s",
          "schedule": {"multipliers": 1, "dividers": 1}}
for build in (sc, shared):
    name = build["name"]
    rep = sl.build(EX / "xor.sel", build, out_dir, {"x": points.tolist()})
    at = rep.get("schedule", {"clocks_per_step": 1})
    print(f"{name}: {len(points)} points, max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']}), "
          f"{at['clocks_per_step']} clock(s) each")
    tools.icarus(name, out_dir)
    r = equiv.prove_build(EX / "xor.sel", build, out_dir)
    if tools.proof(r, "proved"):
        print(f"{name}: proved: {r['claim']}")

d = sl.read_design((EX / "xor.sel").read_text(), sc)
ints = sl.reference_run(d, {sl._elem("x", j): points[:, j].tolist()
                            for j in range(2)})
picked = np.array(ints["y__2"]) >> d.frac
assert (picked == classes).all(), "the integer network misclassifies a point"
print(f"the integer network classifies all {len(points)} points correctly")

# Prove (not spot-check) that no input in [-1, 1]^2 can overflow the word.
rf = formal.prove(EX / "xor.sel", sc, sc["constants"])
if tools.proof(rf, "proved"):
    print("overflow proof: no value leaves the 18-bit word for any |x| <= 1")
narrow = {**sc, "format": {"width": 16, "fraction": 12}}
rn = formal.prove(EX / "xor.sel", narrow, sc["constants"])
assert rn["status"] not in ("proved", "no-contract", "refused"), rn
print(f"and a 16-bit word is not proved: {rn['status']}")

tools.planted("xor_net", out_dir, "p_1 + 36'sd2048", "p_1 + 36'sd6144")
tools.planted("xor_net_s", out_dir, "(a0 + t0)", "a0")
# what render.py draws
(out_dir / "xor_meta.json").write_text(json.dumps({
    "sidecar": sc, "acc": acc, "X": X.tolist(), "Y": Y.tolist(),
    "tests": test_pts.tolist()}))
tools.closing("the network compiles from source, with one clock an answer or "
              "one shared multiplier")
