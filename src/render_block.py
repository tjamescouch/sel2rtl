"""Render docs/block.png from the transformer block's own outputs. Nothing
in the image is an illustration: the error-budget bars are the asserted
holdout numbers from out/block4_ref.json, the attention matrix comes from
the shipped weights on a held-out sequence, and the scatter compares the
RTL's bit-exact integer outputs with the task's true targets.

    python3 render_block.py        # after example_block.py and example_block_sel.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = pathlib.Path(__file__).resolve().parent
ref = json.loads((here.parent / "out" / "block4_ref.json").read_text())
chip = json.loads((here.parent / "out" / "block4_s_ref.json").read_text())

BG = "#0b0e14"
PANEL = "#10141d"
GRID = "#1c2330"
FG = "#c9d2e0"
DIM = "#5c6878"
C0, C1 = "#4da3ff", "#ff9c54"
WAVE = "#43d9a3"

plt.rcParams.update({
    "font.family": "monospace", "text.color": FG,
    "axes.edgecolor": GRID, "xtick.color": DIM, "ytick.color": DIM,
    "axes.labelcolor": FG,
})

fig = plt.figure(figsize=(14, 5.4), dpi=150)
fig.patch.set_facecolor(BG)

# ---------------------------------------------- 1. the measured error budget
ax = fig.add_axes([0.205, 0.16, 0.20, 0.66])
ax.set_facecolor(PANEL)
rows = [
    ("predict the mean", ref["baseline"], DIM),
    ("soft-retrieve, then square", ref["blend_floor"], C0),
    ("the trained block", ref["rmse"], WAVE),
    ("oracle one-hot attention", ref["oracle"], C1),
]
ys = np.arange(len(rows))[::-1]
for y, (label, v, col) in zip(ys, rows):
    ax.barh(y, v, height=0.52, color=col, alpha=0.9, zorder=3)
    ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9, color=col)
    ax.text(-0.004, y, label, va="center", ha="right", fontsize=8.5, color=FG)
ax.set_xlim(0, 0.32)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_yticks([])
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
ax.set_xlabel("holdout rmse", fontsize=9)
ax.set_title("where the error lives", fontsize=10, color=FG, pad=10)
fig.text(0.205, 0.045,
         "the MLP is near-exact; the gap to oracle is attention "
         "softness -- the sharpness the score cap bought",
         fontsize=7.5, color=DIM)

# ----------------------------------- 2. the attention matrix, partner-boxed
w = {k: np.array(v) for k, v in ref["weights"].items()}
F = np.array(ref["tests"]["features"])[0]            # one held-out sequence
partners = np.array(ref["tests"]["partners"])[0]
sc = (F @ w["Uq"]) @ (w["Wk"] @ F.T) / np.sqrt(3.0)
A = np.exp(sc - sc.max(-1, keepdims=True)); A = A / A.sum(-1, keepdims=True)

ax = fig.add_axes([0.445, 0.16, 0.21, 0.66])
ax.set_facecolor(PANEL)
ax.imshow(A, cmap="cividis", vmin=0, vmax=1, aspect="equal")
for i in range(4):
    j = partners[i]
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor=WAVE, lw=1.8, zorder=4))
    for jj in range(4):
        ax.text(jj, i, f"{A[i, jj]:.2f}", ha="center", va="center",
                fontsize=8, color=BG if A[i, jj] > 0.5 else FG)
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels([f"key {j}" for j in range(4)], fontsize=7.5)
ax.set_yticklabels([f"tok {i}" for i in range(4)], fontsize=7.5)
ax.set_title("softmax(QK$^T$/√3), partner boxed", fontsize=10, color=FG, pad=10)
p = [f"{v:+.2f}" for v in F[:, 0]]
ax.set_xlabel("p = " + "  ".join(p), fontsize=7.5, color=DIM)

# ------------------------------- 3. RTL integer outputs vs the true targets
ax = fig.add_axes([0.72, 0.16, 0.255, 0.66])
ax.set_facecolor(PANEL)
targets = np.array(ref["tests"]["targets"]).ravel()
rtl = np.array(chip["tests"]).ravel() / (1 << chip["frac"])
lo, hi = -0.55, 0.55
ax.plot([lo, hi], [lo, hi], color=GRID, lw=1.0, zorder=1)
ax.scatter(targets, rtl, s=26, color=C1, edgecolor=BG, lw=0.4, zorder=3)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.grid(color=GRID, lw=0.5, zorder=0)
ax.set_xlabel("true  (partner value)$^2$ - 1/2", fontsize=9)
ax.set_ylabel("RTL output (Q7.13)", fontsize=9)
ax.set_title("24 bit-exact outputs vs the task", fontsize=10, color=FG, pad=10)

fig.text(0.055, 0.945,
         "one transformer block, compiled from SEL to Q7.13 RTL -- attention → residual "
         "→ layernorm → relu MLP → residual → readout",
         fontsize=12, color=FG)
fig.text(0.055, 0.895,
         f"trained in sel (staged); partner hit {100 * ref['hit']:.1f}%, "
         "two shared multipliers, 632 clocks an answer; claims asserted in "
         "example_block.py and example_block_sel.py",
         fontsize=8.5, color=DIM)

out = here.parent / "docs" / "block.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, facecolor=BG)
print(f"wrote {out}")
