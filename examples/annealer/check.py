# Origin: written by Claude Opus 5.6, 2026-12-28.
"""Checks for the spin annealer. Run one part, or all of them:

    python3 examples/annealer/check.py [sel] [rtl] [physics] [ground]
    python3 examples/annealer/check.py exact      # recompute instances.json (about a minute)

sel      annealer.sel, run by sel, == model.py on every spin at every step
rtl      KNOWN FAILING: annealer.sel built by sel2rtl. Passes while the build is
         refused, and fails the day it builds, so that this mark is taken off
physics  long runs at fixed temperature against a sum over all 65,536 states of a 4 x 4 grid
ground   the best energy found against the exact ground state of each instance
"""
import json
import os
import pathlib
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "out" / "annealer"
sys.path[:0] = [str(HERE), str(ROOT / "src")]
import model    # noqa: E402
from sel2rtl import slice as sl  # noqa: E402
from sel2rtl import tools  # noqa: E402

def instance(n, seed):
    r = random.Random(seed)
    b = [r.getrandbits(1) for _ in range(2 * n * n)]
    return b[:n * n], b[n * n:]


def problem(n, seed, sweeps=1):
    """One run: the streams and constants annealer.sel reads, and the
    model's spins after every step."""
    a = model.Annealer(n, *instance(n, seed))
    m, half = n * n, n * n // 2
    gen, black = np.zeros(m, int), np.zeros(m, int)
    gen[a.even] = gen[a.odd] = np.arange(half)
    black[a.even] = 1
    C, b = np.zeros((m, m)), np.zeros(m)
    for i in range(m):
        for nb, j in ((a.R[i], a.jr[i]), (a.L[i], a.jr[a.L[i]]),
                      (a.D[i], a.jd[i]), (a.U[i], a.jd[a.U[i]])):
            C[i, nb] += 1 - 2 * int(j)      # a neighbour's vote: s, or 1 - s across a -1 bond
            b[i] += j
    a.trace = [a.s.copy()]
    a.init()
    rows = [(1.0, 0.0, 0.0, 0.0)]
    for q2, q4 in a.table[::4]:
        for _ in range(sweeps):
            a.sweep(q2, q4)
            rows += [(0.0, odd, q2 / 65536, q4 / 65536) for odd in (0.0, 1.0)]
    streams = {k: [r[c] for r in rows] for c, k in enumerate(("ini", "odd", "q2", "q4"))}
    consts = dict(n=n, seed=7, C=C, b=b, gen=gen, black=black)
    return consts, streams, np.array(a.trace)


def sel_():
    src = (HERE / "annealer.sel").read_text()
    if "rng" not in sl._SEL_BUILTINS:
        raise SystemExit("ERROR: this sel has no rng (it needs language 3), so annealer.sel cannot run")
    for n in (4, 6, 16):
        for seed in (1, 2):
            # the last run is long enough for a draw to equal its threshold
            consts, streams, want = problem(n, seed, 100 if (n, seed) == (16, 2) else 1)

            def run(text):
                p = sl.sel.Program(text + "\nout = anneal(ini, odd, q2, q4)\n", data=dict(
                    consts, T=len(want) - 1, **{k: np.array(v) for k, v in streams.items()}))
                return np.asarray(p["out"])
            got = run(src)
            assert got.shape == want.shape and np.array_equal(got, want), (n, seed)
        print(f"sel: {n} x {n}, 2 problems, the longer of {len(want) - 1} steps: every spin matches at every step")
    for old, new in (("v[i] >= 2", "v[i] > 2"), ("u[gen[i]] < against", "u[gen[i]] <= against"),
                     ("black + odd", "black + 1 - odd"), ("mod(2 u", "mod(4 u")):
        assert src.count(old) == 1, old
        assert not np.array_equal(run(src.replace(old, new)), want), f"not caught: {new}"
    print("sel: 4 planted bugs, all caught")


def rtl():
    """The hardware this example is for. sel2rtl cannot build it yet."""
    consts, streams, want = problem(4, 1)
    out = OUT / "rtl"
    out.mkdir(parents=True, exist_ok=True)
    sidecar = {"name": "annealer4", "function": "anneal", "streams": list(streams),
               "constants": {k: np.asarray(v).tolist() for k, v in consts.items()},
               "format": {"width": 20, "fraction": 16},
               "float_check": {"call": "anneal(ini, odd, q2, q4)", "register": "s__0", "max_error": 0.0}}
    try:
        sl.build(HERE / "annealer.sel", sidecar, out, streams)
    except (sl.Refuse, sl.sel.SelError) as e:
        print(f"rtl: KNOWN FAILING, as expected: sel2rtl does not build annealer.sel\n"
              f"     {type(e).__name__}: {e}")
        return
    raise SystemExit("rtl: annealer.sel now BUILDS. Take off the known-failing mark: hold the build to "
                     "model.py on every spin, and to Icarus, here")


def exact_mean(n, jr, jd, beta):
    k = np.arange(1 << (n * n), dtype=np.uint32)
    bit = lambda i: (k >> np.uint32(i)) & 1  # noqa: E731
    sat = np.zeros(len(k), np.int32)
    for i in range(n * n):
        r, q = divmod(i, n)
        sat += 1 ^ bit(i) ^ bit(r * n + (q + 1) % n) ^ jr[i]
        sat += 1 ^ bit(i) ^ bit((r + 1) % n * n + q) ^ jd[i]
    e = 2 * n * n - 2.0 * sat
    p = np.exp(-beta * (e - e.min()))
    p /= p.sum()
    return (p * e).sum(), (p * e * e).sum()


def sample(n, jr, jd, beta, sweeps, seed):
    a = model.Annealer(n, jr, jd, seed=seed)
    q2, q4 = model.thresholds([beta])[0]
    a.init()
    for _ in range(200):
        a.sweep(q2, q4)
    es = np.empty(sweeps)
    for t in range(sweeps):
        a.sweep(q2, q4)
        es[t] = a.energy()
    return es


def physics():
    n, worst = 4, 0
    for name, (jr, jd) in (("ferromagnet", ([0] * 16, [0] * 16)), ("glass", instance(4, 7))):
        for beta in (0.1, 0.3, 0.6):
            es = sample(n, jr, jd, beta, 40000, 99)
            for power, want in zip((1, 2), exact_mean(n, jr, jd, beta)):
                blocks = (es ** power).reshape(100, -1).mean(1)
                err = blocks.std(ddof=1) / 10
                z = (blocks.mean() - want) / err
                worst = max(worst, abs(z))
                assert abs(z) < 4.5, (name, beta, power, blocks.mean(), want, z)
                if power == 1:
                    print(f"physics: {name:11} beta {beta}: mean energy {blocks.mean():8.3f} "
                          f"+/- {err:.3f}, exact {want:8.3f}")
    es = sample(n, [0] * 16, [0] * 16, 0.32, 40000, 99).reshape(100, -1).mean(1)
    z = (es.mean() - exact_mean(n, [0] * 16, [0] * 16, 0.3)[0]) / (es.std(ddof=1) / 10)
    assert abs(z) > 4.5, z
    print(f"physics: worst gap {worst:.1f} standard errors over 12 averages; "
          f"a run at the wrong temperature (0.32 for 0.30) is caught at {abs(z):.0f}")


def solve_exact(n, jr, jd, threads):
    OUT.mkdir(parents=True, exist_ok=True)
    exe = OUT / "exact"
    if not exe.exists() or exe.stat().st_mtime < (HERE / "exact.c").stat().st_mtime:
        subprocess.run(["cc", "-O3", "-pthread", "-o", str(exe), str(HERE / "exact.c")], check=True)
    return int(subprocess.run([str(exe), str(n), str(threads)], input="".join(map(str, jr + jd)),
                              capture_output=True, text=True, check=True).stdout)


def exact():
    """Each instance is (n, seed). The 4 x 4 ones are also held to a sum over all states."""
    threads = max(1, (os.cpu_count() or 2) // 3)
    got = []
    for n, seed in [(4, s) for s in range(4)] + [(8, s) for s in range(8)] + \
            [(12, s) for s in range(4)] + [(16, s) for s in range(8)]:
        jr, jd = instance(n, seed)
        e = solve_exact(n, jr, jd, threads)
        if n == 4:
            assert abs(exact_mean(4, jr, jd, 20.0)[0] - e) < 1e-6
        got.append({"n": n, "seed": seed, "ground": e})
        print(f"exact: {n} x {n} seed {seed}: {e}", flush=True)
    (HERE / "instances.json").write_text(json.dumps(got, indent=0) + "\n")


def anneal(job):
    r, runs, sweeps = job
    a = model.Annealer(r["n"], *instance(r["n"], r["seed"]))
    best = a.energy(a.solve(runs, sweeps)[0])
    assert best >= r["ground"], ("below the exact ground state", r, best)
    return best == r["ground"], sum(e == r["ground"] for e in a.all)


def ground():
    ref = json.loads((HERE / "instances.json").read_text())
    sweeps, runs = 100, 30
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        got = list(pool.map(anneal, [(r, runs, sweeps) for r in ref]))
    for n in sorted({r["n"] for r in ref}):
        rows = [g for r, g in zip(ref, got) if r["n"] == n]
        solved, hits = sum(g[0] for g in rows), [g[1] for g in rows]
        clocks = runs * (2 * 64 * sweeps + n + 2)
        print(f"ground: {n:2} x {n:<2} solved {solved} of {len(rows)} in {clocks} clocks each; "
              f"runs that hit the optimum, of {runs}: {hits}")
        assert solved == len(rows), n


if __name__ == "__main__":
    parts = sys.argv[1:] or ["sel", "rtl", "physics", "ground"]
    for p in parts:
        {"sel": sel_, "rtl": rtl, "physics": physics, "ground": ground, "exact": exact}[p]()
    ran = [p for p in parts if p != "rtl"]
    if ran:
        tools.closing("annealer: " + ", ".join(ran) + " passed")
    if "rtl" in parts:
        print("annealer: rtl is a known failing case: there is no hardware for this example yet")
