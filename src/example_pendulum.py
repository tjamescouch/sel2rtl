"""Controller-to-RTL demo: SEL solves the continuous-time Riccati equation
as a selection (newton certificate, stabilizing root by construction), the
gain is quantized to Q4.12, and the emitted Verilog is a closed loop: the
controller AND the nonlinear pendulum plant (sine LUT, Euler integrator)
run together in owaveform, where the waveform shows the hardware balancing
the pendulum.

The CARE residual has several zeros; two tricks select the right one and
both are classical: parameterize P as a Cholesky square so positive
semidefiniteness holds by construction (the stabilizing solution is the
unique PSD root), and start large (the stabilizing solution is the maximal
root; Riccati-Newton iterations converge to it from above).
"""
import json
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "sel" / "src"))
import sel

here = pathlib.Path(__file__).resolve().parent
out_dir = here.parent / "out"
out_dir.mkdir(exist_ok=True)

# ---------------------------------------------------------------- the plant
# theta'' = (g/l) sin(theta) - b_damp * theta' + u      (upright = 0)
G_L, B_DAMP = 9.81, 0.2
A = np.array([[0.0, 1.0], [G_L, -B_DAMP]])     # linearized about upright
B = np.array([[0.0], [1.0]])
Q = np.diag([10.0, 1.0])
R_COST = 0.5

# ------------------------------------------------- 1. solve the CARE in SEL
prog_src = """
care = @[l1: R, l2: R, l3: R]
  mean((At P + P A - (P B) (Bt P) / r + Q)^2)
  where P = [[l1 * l1, l1 * l2], [l1 * l2, l2 * l2 + l3 * l3]]
care via lbfgs >> newton start l1: a0 start l2: b0 start l3: c0
"""
w = sel.Program(prog_src, data=dict(A=A, At=A.T, B=B, Bt=B.T, Q=Q, r=R_COST,
                                    a0=20.0, b0=5.0, c0=2.5)).run("care")
assert w.converged
l1, l2, l3 = (float(w[k]) for k in ("l1", "l2", "l3"))
P = np.array([[l1 * l1, l1 * l2], [l1 * l2, l2 * l2 + l3 * l3]])

P_ref = solve_continuous_are(A, B, Q, np.array([[R_COST]]))
assert np.max(np.abs(P - P_ref)) < 1e-9          # same root as scipy's CARE
K = (B.T @ P / R_COST).ravel()                   # u = -K x
cl_eigs = np.linalg.eigvals(A - B @ K.reshape(1, 2))
assert np.all(cl_eigs.real < 0)                  # certified stabilizing
print(f"CARE solved in SEL: K = {K}, closed-loop eigs {np.round(cl_eigs, 3)}")

# --------------------------------------------- 2. fixed-point design (Q4.12)
FRAC = 11
SC = 1 << FRAC
DT_SHIFT = 5                                     # dt = 1/32 s
N_STEPS = 256                                    # 8 seconds
THETA0 = 0.6                                     # initial tilt, rad
U_MAX = 16.0                                     # actuator saturation
LUT_BITS = 10                                    # 1024-entry sine LUT
LUT_N = 1 << LUT_BITS
LUT_LO, LUT_HI = -4.0, 4.0                       # LUT domain, power-of-two span

K1_Q, K2_Q = int(round(K[0] * SC)), int(round(K[1] * SC))
GL_Q = int(round(G_L * SC))
BD_Q = int(round(B_DAMP * SC))
UMAX_Q = int(round(U_MAX * SC))
LUT = [int(round(np.sin(LUT_LO + (LUT_HI - LUT_LO) * i / LUT_N) * SC))
       for i in range(LUT_N)]

# MAC headroom under the LUT-domain state bounds |theta| <= 4, |omega| <= 8
I32_MAX = (1 << 31) - 1
worst = max(abs(K1_Q) * 4 * SC + abs(K2_Q) * 8 * SC,
            abs(GL_Q) * SC + abs(BD_Q) * 8 * SC + UMAX_Q * SC)
assert worst < I32_MAX, "32-bit MACs would overflow under the state bounds"
print(f"MAC headroom under |theta|<=4, |omega|<=8: {I32_MAX / worst:.1f}x")


def lut_index(th_q: int) -> int:
    th_q = max(-4 * SC, min(4 * SC - 1, th_q))
    return (th_q + 4 * SC) >> (FRAC + 3 - LUT_BITS)


def int_step(th: int, om: int) -> tuple[int, int, int]:
    """One exact integer step; mirrors the RTL bit for bit."""
    u = -((K1_Q * th + K2_Q * om) >> FRAC)
    u = max(-UMAX_Q, min(UMAX_Q, u))
    acc = ((GL_Q * LUT[lut_index(th)]) >> FRAC) - ((BD_Q * om) >> FRAC) + u
    th2 = th + (om >> DT_SHIFT)
    om2 = om + (acc >> DT_SHIFT)
    return th2, om2, u


def int_trajectory():
    th, om = int(round(THETA0 * SC)), 0
    rows = []
    for _ in range(N_STEPS):
        th2, om2, u = int_step(th, om)
        rows.append((th, om, u))                 # state entering the step
        th, om = th2, om2
        assert abs(th) <= 4 * SC and abs(om) <= 8 * SC, "left the proven range"
    return rows


traj = int_trajectory()

# --------------------------------- 3. float reference: same loop, no quantize
def rhs(t, x):
    u = float(np.clip(-K @ x, -U_MAX, U_MAX))
    return [x[1], G_L * np.sin(x[0]) - B_DAMP * x[1] + u]


ts = np.arange(N_STEPS) / 32.0
sol = solve_ivp(rhs, [0, ts[-1]], [THETA0, 0.0], t_eval=ts,
                method="Radau", rtol=1e-10, atol=1e-12)
th_fix = np.array([r[0] for r in traj]) / SC
th_float = sol.y[0]
gap = float(np.max(np.abs(th_fix - th_float)))
print(f"fixed-point vs float trajectory: max |dtheta| = {gap:.2e} rad; "
      f"final |theta| = {abs(th_fix[-1]):.2e}")
assert gap < 2e-2                                # quantized Euler tracks Radau
assert abs(th_fix[-1]) < 1e-2                    # the hardware stabilizes it

# ------------------------------------------------------- 4. emit the Verilog
def fmt(v: int) -> str:
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"


ctrl = f"""// Auto-generated by sel2rtl: LQR state feedback u = sat(-K x), Q4.12
// K solved in SEL as the Riccati residual's PSD (stabilizing) root.
module pendulum_ctrl(
  input signed [31:0] theta,
  input signed [31:0] omega,
  output signed [31:0] u
);
  wire signed [31:0] raw = -(({fmt(K1_Q)} * theta + {fmt(K2_Q)} * omega) >>> {FRAC});
  assign u = (raw > {fmt(UMAX_Q)}) ? {fmt(UMAX_Q)} :
             (raw < {fmt(-UMAX_Q)}) ? {fmt(-UMAX_Q)} : raw;
endmodule
"""

lut_lines = "\n".join(f"    sin_lut[{i}] = {fmt(v)};" for i, v in enumerate(LUT))
tb = f"""// Closed loop: the controller above against the nonlinear pendulum,
// integrated in fixed point with a sine LUT. The plant is the testbench.
module tb;
  reg clk;
  reg signed [31:0] theta, omega;
  reg signed [31:0] sin_lut [0:{LUT_N - 1}];
  reg [31:0] step;
  wire signed [31:0] u;

  pendulum_ctrl dut(.theta(theta), .omega(omega), .u(u));

  wire signed [31:0] th_c = (theta > {fmt(4 * SC - 1)}) ? {fmt(4 * SC - 1)} :
                            (theta < {fmt(-4 * SC)}) ? {fmt(-4 * SC)} : theta;
  wire [31:0] idx = (th_c + {fmt(4 * SC)}) >>> {FRAC + 3 - LUT_BITS};
  wire signed [31:0] acc = (({fmt(GL_Q)} * sin_lut[idx]) >>> {FRAC})
                         - (({fmt(BD_Q)} * omega) >>> {FRAC}) + u;

  always #1 clk = ~clk;

  always @(posedge clk) begin
    if (step < {N_STEPS}) begin
      $display("STEP %0d: th=%0d om=%0d u=%0d", step, theta, omega, u);
      theta <= theta + (omega >>> {DT_SHIFT});
      omega <= omega + (acc >>> {DT_SHIFT});
      step  <= step + 1;
    end else
      $finish;
  end

  initial begin
    clk = 0; step = 0;
    theta = {fmt(int(round(THETA0 * SC)))}; omega = 32'sd0;
{lut_lines}
  end
endmodule
"""

(out_dir / "pendulum_ctrl.v").write_text(ctrl)
(out_dir / "pendulum_tb.v").write_text(tb)
(out_dir / "pendulum_ref.json").write_text(json.dumps({
    "frac": FRAC, "steps": N_STEPS, "K": K.tolist(),
    "traj": [{"step": i, "th": th, "om": om, "u": u}
             for i, (th, om, u) in enumerate(traj)],
    "th_float": th_float.tolist(),
}))
print(f"Wrote {out_dir / 'pendulum_ctrl.v'} and {out_dir / 'pendulum_tb.v'}")
