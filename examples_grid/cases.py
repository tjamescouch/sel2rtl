"""The grid cases, in per-unit form, entered from published tables.

PJM5 -- the 5-bus system of F. Li and R. Bo, "Small Test Systems for
Power System Economic Studies", Proc. 2010 IEEE PES General Meeting,
as distributed in MATPOWER's case5.m (created by Rui Bo, "distributed
with permission"): linear generator costs, one 400 MW limit on line
1-2 and the famous 240 MW limit on line 4-5 that makes Brighton's
cheap power congest off.

IEEE14 -- the IEEE 14-bus test case (1962, via the UW power systems
test case archive, as converted in MATPOWER's case14.m): quadratic
generator costs, and NO line limits in the source data (the CDF file
gives none), so its base case is uncongested; the congested variants
of later milestones must impose a limit and say so.

Everything here is per-unit on the case's own MVA base: loads and
generator limits in p.u. power, reactances in p.u., costs converted so
that cost(g_pu) = c2*g_pu^2 + c1*g_pu is in $/h (c1 multiplied by the
base, c2 by its square). LMPs computed on these units are $/p.u.-h;
divide by the base for $/MWh.
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    base_mva: float
    n_bus: int
    load: np.ndarray        # (n_bus,) p.u. real power demand
    # lines: (from_bus, to_bus) 0-indexed, x in p.u., limit in p.u. (inf = none)
    line_from: np.ndarray
    line_to: np.ndarray
    line_x: np.ndarray
    line_limit: np.ndarray
    gen_bus: np.ndarray     # (n_gen,) 0-indexed bus of each generator
    gen_pmax: np.ndarray    # (n_gen,) p.u.
    gen_c1: np.ndarray      # (n_gen,) $/h per p.u. (linear cost)
    gen_c2: np.ndarray      # (n_gen,) $/h per p.u.^2 (quadratic cost)
    gen_name: tuple

    @property
    def n_line(self) -> int:
        return len(self.line_x)

    @property
    def n_gen(self) -> int:
        return len(self.gen_bus)

    def ptdf(self, slack: int = 0) -> np.ndarray:
        """Power transfer distribution factors, (n_line, n_bus): line
        flows are PTDF @ (net bus injection), DC approximation, with the
        slack column exactly zero."""
        nb, nl = self.n_bus, self.n_line
        b = 1.0 / self.line_x
        A = np.zeros((nl, nb))
        A[np.arange(nl), self.line_from] = 1.0
        A[np.arange(nl), self.line_to] = -1.0
        Bbus = A.T @ np.diag(b) @ A
        keep = [i for i in range(nb) if i != slack]
        Binv = np.zeros((nb, nb))
        Binv[np.ix_(keep, keep)] = np.linalg.inv(Bbus[np.ix_(keep, keep)])
        return np.diag(b) @ A @ Binv

    def gen_map(self) -> np.ndarray:
        """(n_bus, n_gen) matrix mapping generator outputs to bus injections."""
        Cg = np.zeros((self.n_bus, self.n_gen))
        Cg[self.gen_bus, np.arange(self.n_gen)] = 1.0
        return Cg


def _case(name, base, loads_mw, lines, gens):
    nb = max(max(f, t) for f, t, _, _ in lines)  # 1-indexed input
    load = np.zeros(nb)
    for bus, mw in loads_mw.items():
        load[bus - 1] = mw / base
    lf = np.array([f - 1 for f, _, _, _ in lines])
    lt = np.array([t - 1 for _, t, _, _ in lines])
    lx = np.array([x for _, _, x, _ in lines])
    ll = np.array([(lim / base if lim else np.inf) for _, _, _, lim in lines])
    gb = np.array([g[0] - 1 for g in gens])
    gp = np.array([g[1] / base for g in gens])
    c1 = np.array([g[2] * base for g in gens])
    c2 = np.array([g[3] * base * base for g in gens])
    names = tuple(g[4] for g in gens)
    return Case(name, base, nb, load, lf, lt, lx, ll, gb, gp, c1, c2, names)


# MATPOWER case5.m: branch (fbus, tbus, x, rateA MW), gen (bus, Pmax MW),
# gencost model 2 with (c1 $/MWh, c0=0). Generator names from Li & Bo.
PJM5 = _case(
    "pjm5", 100.0,
    loads_mw={2: 300.0, 3: 300.0, 4: 400.0},
    lines=[
        (1, 2, 0.0281, 400.0),
        (1, 4, 0.0304, None),
        (1, 5, 0.0064, None),
        (2, 3, 0.0108, None),
        (3, 4, 0.0297, None),
        (4, 5, 0.0297, 240.0),
    ],
    # (bus, Pmax MW, c1 $/MWh, c2 $/MW^2h, name)
    gens=[
        (1, 40.0, 14.0, 0.0, "Alta"),
        (1, 170.0, 15.0, 0.0, "Park City"),
        (3, 520.0, 30.0, 0.0, "Solitude"),
        (4, 200.0, 40.0, 0.0, "Sundance"),
        (5, 600.0, 10.0, 0.0, "Brighton"),
    ],
)

# MATPOWER case14.m: IEEE 14-bus. Line limits are all absent in the
# source CDF ("MVA limits not given"), so the base case is uncongested.
IEEE14 = _case(
    "ieee14", 100.0,
    loads_mw={2: 21.7, 3: 94.2, 4: 47.8, 5: 7.6, 6: 11.2, 9: 29.5,
              10: 9.0, 11: 3.5, 12: 6.1, 13: 13.5, 14: 14.9},
    lines=[
        (1, 2, 0.05917, None), (1, 5, 0.22304, None), (2, 3, 0.19797, None),
        (2, 4, 0.17632, None), (2, 5, 0.17388, None), (3, 4, 0.17103, None),
        (4, 5, 0.04211, None), (4, 7, 0.20912, None), (4, 9, 0.55618, None),
        (5, 6, 0.25202, None), (6, 11, 0.1989, None), (6, 12, 0.25581, None),
        (6, 13, 0.13027, None), (7, 8, 0.17615, None), (7, 9, 0.11001, None),
        (9, 10, 0.0845, None), (9, 14, 0.27038, None), (10, 11, 0.19207, None),
        (12, 13, 0.19988, None), (13, 14, 0.34802, None),
    ],
    # (bus, Pmax MW, c1 $/MWh, c2 $/MW^2h, name) from case14 gen + gencost
    gens=[
        (1, 332.4, 20.0, 0.0430292599, "G1"),
        (2, 140.0, 20.0, 0.25, "G2"),
        (3, 100.0, 40.0, 0.01, "G3"),
        (6, 100.0, 40.0, 0.01, "G6"),
        (8, 100.0, 40.0, 0.01, "G8"),
    ],
)

# PJM5 with a small quadratic term (0.01 $/MW^2h) on every generator:
# the dual-ascent examples need strictly convex costs to converge
# pointwise, and the regularization moves the prices only slightly.
# Its reference comes from the same active-set solver, certificate and
# all; the published-answer pin stays on the pure linear case above.
PJM5Q = dataclasses.replace(
    PJM5, name="pjm5q",
    gen_c2=np.full(5, 0.01 * PJM5.base_mva * PJM5.base_mva))

# The IEEE 14-bus source data has no line limits, so a congested
# variant must impose one and say so: IEEE14C caps line 1-2 (the
# heaviest-loaded line, 149.5 MW in the uncongested base case) at
# 80 MW. The number is ours, not the archive's; it exists to make the
# 14-bus case price congestion, and every artifact that uses it says
# "imposed".
_lim = IEEE14.line_limit.copy()
_lim[0] = 80.0 / IEEE14.base_mva
IEEE14C = dataclasses.replace(IEEE14, name="ieee14c", line_limit=_lim)

CASES = {c.name: c for c in (PJM5, PJM5Q, IEEE14, IEEE14C)}
