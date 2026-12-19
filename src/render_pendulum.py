"""Render docs/pendulum.png from the pipeline's outputs: phase portrait of
the fixed-point closed loop (with the float Radau reference under it) and
the simulated RTL's own traces from owaveform's change lists.

    python3 render_pendulum.py     # after example_pendulum.py and verify
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = pathlib.Path(__file__).resolve().parent
ref = json.loads((here.parent / "out" / "pendulum_ref.json").read_text())
trace = json.loads((here.parent / "out" / "pendulum_trace.json").read_text())
SC = 1 << ref["frac"]
TOP = 1 << (ref["width"] - 1)             # the sign bit

BG, PANEL, GRID, FG, DIM = "#0b0e14", "#10141d", "#1c2330", "#c9d2e0", "#5c6878"
C0, C1, WAVE = "#4da3ff", "#ff9c54", "#43d9a3"

plt.rcParams.update({
    "font.family": "monospace", "text.color": FG,
    "axes.edgecolor": GRID, "xtick.color": DIM, "ytick.color": DIM,
})

free = ref["traj"][:ref["free"]]         # released and settling, before the shove
th = np.array([r["th"] for r in free]) / SC
om = np.array([r["om"] for r in free]) / SC
th_float = np.array(ref["th_float"])

fig = plt.figure(figsize=(13.2, 5.4), dpi=150)
fig.patch.set_facecolor(BG)

# ------------------------------------------------------------ phase portrait
ax = fig.add_axes([0.06, 0.11, 0.37, 0.70])
ax.set_facecolor(PANEL)
K = np.array(ref["K"])
G_L, B_DAMP, U_MAX = 9.81, 0.2, 16.0
tt, ww = np.meshgrid(np.linspace(-0.85, 0.85, 24), np.linspace(-2.6, 2.6, 24))
uu = np.clip(-(K[0] * tt + K[1] * ww), -U_MAX, U_MAX)
dth, dom = ww, G_L * np.sin(tt) - B_DAMP * ww + uu
ax.streamplot(tt, ww, dth, dom, color="#232d3f", density=1.1, linewidth=0.7,
              arrowsize=0.7)
ax.plot(th, om, color=C0, lw=1.8, label="RTL trajectory (Q11.13)")
ax.plot(th[0], om[0], "o", color=C1, ms=8)
ax.annotate("release at 0.6 rad", (th[0], om[0]), textcoords="offset points",
            xytext=(8, 6), fontsize=8, color=C1)
ax.plot(0, 0, "+", color=WAVE, ms=12, mew=1.6)
ax.annotate("upright", (0, 0), textcoords="offset points", xytext=(8, -12),
            fontsize=8, color=WAVE)
ax.set_xlim(-0.85, 0.85); ax.set_ylim(-2.6, 2.6)
ax.set_xlabel(r"$\theta$  [rad]", fontsize=9, color=DIM)
ax.set_ylabel(r"$\omega$  [rad/s]", fontsize=9, color=DIM)
ax.tick_params(labelsize=8)
ax.set_title("the closed loop in phase space\n"
             "streamlines: the vector field the gain creates", fontsize=9.5,
             color=FG, pad=8)
leg = ax.legend(loc="lower right", fontsize=7.5, frameon=True, labelcolor=FG)
leg.get_frame().set_facecolor(PANEL); leg.get_frame().set_edgecolor(GRID)

# -------------------------------------------- RTL traces (owaveform's data)
axw = fig.add_axes([0.50, 0.11, 0.47, 0.70])
axw.set_facecolor(PANEL)

# the testbench clock rises at 5, 15, 25, ...; the edge at 5 is the reset.
# u is registered one step after the state it was computed from.
def series(name, late=0):
    ch = [c for c in trace["changes"][name] if not c[2]]      # drop unknowns
    ts = [max((c[0] - 5) / 10 - late, 0.0) / 32.0 for c in ch]
    vs = [(c[1] - 2 * TOP if c[1] >= TOP else c[1]) / SC for c in ch]
    if late:                                # its reset value is no torque
        ts, vs = ts[1:], vs[1:]
    ts.append((trace["endTime"] - 5) / 10 / 32.0)      # hold the last value
    vs.append(vs[-1])
    return np.array(ts), np.array(vs)

t_th, v_th = series("theta")
t_om, v_om = series("omega")
t_u, v_u = series("u", late=1)
axw.axhline(0, color=GRID, lw=0.8)
axw.axhline(-16.0, color="#e2504a", lw=0.8, ls="--")
axw.text(0.06, -15.5, "actuator limit (not reached here)", fontsize=7,
         color="#e2504a", ha="left", va="bottom")
axw.step(t_u, v_u, where="post", color=C1, lw=1.0, alpha=0.9,
         label="u  (torque)")
axw.step(t_om, v_om, where="post", color=DIM, lw=1.2, label=r"$\omega$")
axw.step(t_th, v_th, where="post", color=C0, lw=1.8, label=r"$\theta$")
axw.plot(np.arange(len(th_float)) / 32.0, th_float, color=WAVE, lw=1.0,
         ls="--", label=r"$\theta$ float (Radau)")
axw.set_xlim(0, 3); axw.set_ylim(-17, 3.4)
axw.set_xlabel("t  [s]", fontsize=9, color=DIM)
axw.tick_params(labelsize=8)
axw.set_title("the simulated RTL, from owaveform's change lists\n"
              "fixed point under the float reference", fontsize=9.5,
              color=FG, pad=8)
leg = axw.legend(loc="lower right", fontsize=7.5, frameon=True,
                 labelcolor=FG, ncols=2)
leg.get_frame().set_facecolor(PANEL); leg.get_frame().set_edgecolor(GRID)

fig.text(0.5, 0.945, "sel2rtl: the Riccati equation is a selection; "
         "the controller is hardware", ha="center", fontsize=13, color=FG,
         fontweight="bold")
fig.text(0.5, 0.885,
         "care = @[l1, l2, l3] mean((AᵀP + PA − PBBᵀP/r + Q)²)"
         "   where P = LLᵀ  →  u = sat(−Kx) in Q11.13",
         ha="center", fontsize=9, color="#7ea4cc")
fig.text(0.5, 0.022,
         f"{ref['steps']} closed-loop steps bit-exact (plant + controller, "
         "compiled from pend.sel)   ·   P matches scipy CARE to 1e-9, "
         "closed-loop eigs −3.13, −3.44   ·   final "
         f"|θ| = {abs(th[-1]):.1e} rad",
         ha="center", fontsize=8, color=DIM)

docs = here.parent / "docs"
docs.mkdir(exist_ok=True)
fig.savefig(docs / "pendulum.png", facecolor=BG)
print(f"wrote {docs / 'pendulum.png'}")
