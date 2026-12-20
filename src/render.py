"""Render docs/hero.png from the pipeline's own outputs: the quantized
integer net's decision regions (left) and the simulated RTL waveforms
(right). Nothing in the image is an illustration -- the regions come from
slice's integer reference, the lanes from owaveform's change lists in
out/trace.json.

    python3 render.py        # after example_xor.py and verify.mjs
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from sel2rtl import slice as sl

here = pathlib.Path(__file__).resolve().parent
meta = json.loads((here.parent / "out" / "xor_meta.json").read_text())
trace = json.loads((here.parent / "out" / "trace.json").read_text())
net = sl.read_design((here.parent / "examples" / "slice" / "xor.sel")
                     .read_text(), meta["sidecar"])
steps_run = json.loads((here.parent / "out" / "xor_net_report.json")
                       .read_text())["steps"]


def classes(points):
    """The class the integer network picks, as the RTL computes it."""
    got = sl.reference_run(net, {sl._elem("x", j): points[:, j].tolist()
                                 for j in range(2)})
    return np.array(got["y__2"]) >> net.frac


# -- palette: owaveform's logic-analyzer night, sel's blue/ember accents
BG = "#0b0e14"
PANEL = "#10141d"
GRID = "#1c2330"
FG = "#c9d2e0"
DIM = "#5c6878"
C0, C1 = "#4da3ff", "#ff9c54"          # the two classes / the two logits
WAVE = "#43d9a3"                        # 1-bit lanes
BUSFILL = "#152033"

plt.rcParams.update({
    "font.family": "monospace", "text.color": FG,
    "axes.edgecolor": GRID, "xtick.color": DIM, "ytick.color": DIM,
})

fig = plt.figure(figsize=(13.2, 5.6), dpi=150)
fig.patch.set_facecolor(BG)

# ---------------------------------------------------------------- left panel
ax = fig.add_axes([0.055, 0.10, 0.36, 0.72])
ax.set_facecolor(PANEL)

# decision regions of the *integer* net: every pixel goes through the same
# fixed-point forward pass the RTL implements
n = 160
gx = np.linspace(-1, 1, n)
grid = np.stack(np.meshgrid(gx, gx), axis=-1).reshape(-1, 2)
preds = classes(grid).reshape(n, n)
ax.imshow(preds, origin="lower", extent=[-1, 1, -1, 1], aspect="auto",
          cmap=matplotlib.colors.ListedColormap(["#14233a", "#2d1d14"]),
          interpolation="nearest")

X, Y = np.array(meta["X"]), np.array(meta["Y"])
for cls, col in ((0, C0), (1, C1)):
    pts = X[Y == cls]
    ax.scatter(pts[:, 0], pts[:, 1], s=14, color=col, edgecolors="none",
               alpha=0.95, label=f"class {cls}")
tests = np.array(meta["tests"])
ax.scatter(tests[:, 0], tests[:, 1], s=120, marker="o", facecolors="none",
           edgecolors=FG, linewidths=1.1)
for i, (tx, ty) in enumerate(tests):
    ax.annotate(str(i), (tx, ty), ha="center", va="center", fontsize=7,
                color=FG)
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
ax.tick_params(labelsize=8)
for s in ax.spines.values():
    s.set_color(GRID)
ax.set_title("trained in SEL, shipped in Q6.12\n"
             "regions: the integer net the RTL implements",
             fontsize=9.5, color=FG, pad=8)
ax.text(0.02, 0.03, "net = lin(2, 4) >> relu >> lin(4, 2)",
        transform=ax.transAxes, fontsize=8, color="#7ea4cc")
leg = ax.legend(loc="upper left", fontsize=7.5, frameon=True,
                labelcolor=FG, handletextpad=0.2, borderaxespad=0.25)
leg.get_frame().set_facecolor(PANEL)
leg.get_frame().set_edgecolor(GRID)
leg.get_frame().set_alpha(0.85)

# ---------------------------------------------------------------- right panel
axw = fig.add_axes([0.475, 0.10, 0.495, 0.72])
axw.set_facecolor(PANEL)
END = 10 * (len(meta["tests"]) + 2)      # the six hand-picked points
axw.set_xlim(0, END)
for s in axw.spines.values():
    s.set_color(GRID)

def steps(changes, end):
    """change list [t, v, xmask] -> step arrays; xmask>0 means unknown."""
    ts = [c[0] for c in changes] + [end]
    vs = [c[1] for c in changes]
    xs = [c[2] for c in changes]
    return ts, vs, xs

def signed(v):
    return int(v) - (1 << net.width) if v >= 1 << (net.width - 1) else int(v)

LANES = [("clk", "clk", "bit"), ("rst", "rst", "bit"),
         ("x0", "f_x__0", "bus"), ("x1", "f_x__1", "bus"),
         ("y0", "o_y__0", "bus"), ("y1", "o_y__1", "bus"),
         ("class", "o_y__2", "bus")]
H, GAP = 0.62, 1.0
ylab = []
for row, (name, wire, kind) in enumerate(LANES):
    y0 = -(row * GAP)
    ylab.append((y0 + H / 2, name))
    ts, vs, xs = steps([c for c in trace["changes"][wire] if c[0] < END], END)
    col = WAVE if kind == "bit" else FG
    if kind == "bit":
        for i, v in enumerate(vs):
            t0, t1 = ts[i], ts[i + 1]
            if xs[i]:
                axw.fill_between([t0, t1], y0, y0 + H, color="#e2504a",
                                 alpha=0.45, lw=0)
                continue
            lv = y0 + (H if v else 0)
            axw.plot([t0, t1], [lv, lv], color=WAVE, lw=1.3)
            if i + 1 < len(vs) and not xs[i + 1]:
                axw.plot([t1, t1], [y0, y0 + H], color=WAVE, lw=0.9,
                         alpha=0.8)
    else:
        d = 1.1   # hexagon bevel, in time units
        for i, v in enumerate(vs):
            t0, t1 = ts[i], ts[i + 1]
            if t1 <= t0:
                continue
            if xs[i]:
                axw.fill_between([t0, t1], y0, y0 + H, color="#e2504a",
                                 alpha=0.45, lw=0)
                continue
            dd = min(d, (t1 - t0) / 2)
            poly = [(t0, y0 + H / 2), (t0 + dd, y0 + H), (t1 - dd, y0 + H),
                    (t1, y0 + H / 2), (t1 - dd, y0), (t0 + dd, y0)]
            colr = {"y0": C0, "y1": C1}.get(name, "#9aa7bb")
            axw.fill(*zip(*[(p[0], p[1]) for p in poly] + [poly[0]]),
                     facecolor=BUSFILL, edgecolor=colr, lw=1.0)
            label = str(v >> net.frac if name == "class" else signed(v))
            if (t1 - t0) > 6:
                axw.text((t0 + t1) / 2, y0 + H / 2, label, ha="center",
                         va="center", fontsize=7.2, color=colr)

for yy, name in ylab:
    axw.text(-1.75, yy, name, ha="right", va="center", fontsize=8.5,
             color=FG)
axw.set_ylim(-(len(LANES) - 1) * GAP - 0.25, H + 0.25)
axw.set_yticks([])
axw.set_xticks(range(0, END + 1, 10))
axw.tick_params(labelsize=8)
axw.set_title("verified in owaveform\n"
              "the simulated RTL, bit-for-bit against the integer reference",
              fontsize=9.5, color=FG, pad=8)

# ----------------------------------------------------------------- dressing
fig.text(0.5, 0.945, "sel2rtl", ha="center", fontsize=17, color=FG,
         fontweight="bold")
fig.text(0.5, 0.895,
         "SEL  →  Q6.12 fixed point  →  Verilog  →  owaveform",
         ha="center", fontsize=10, color="#7ea4cc")
arrow = FancyArrowPatch((0.425, 0.41), (0.465, 0.41),
                        transform=fig.transFigure, arrowstyle="-|>",
                        mutation_scale=16, color=DIM, lw=1.4)
fig.add_artist(arrow)
fig.text(0.5, 0.022,
         f"all {steps_run} points bit-exact   ·   no overflow, proved for "
         f"all |x| ≤ 1   "
         f"·   float64 accuracy {meta['acc']:.4f}",
         ha="center", fontsize=8.5, color=DIM)

docs = here.parent / "docs"
docs.mkdir(exist_ok=True)
fig.savefig(docs / "hero.png", facecolor=BG)
print(f"wrote {docs / 'hero.png'}")
