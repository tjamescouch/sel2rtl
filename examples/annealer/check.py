# Origin: written by Claude Opus 5.6, 2026-12-28.
"""Checks for the spin annealer. Run one part, or all of them:

    python3 examples/annealer/check.py [sel] [rtl] [synth] [view] [physics] [ground]
    python3 examples/annealer/check.py exact      # recompute instances.json (about a minute)

sel      annealer.sel, run by sel, == model.py on every spin at every step
rtl      annealer.sel built by sel2rtl == model.py on every spin at every clock; Icarus agrees;
         bugs planted in the generator are caught; z3 proves the Verilog is the compiled program
synth    owaveform's ECP5 netlist of the 4 x 4 grid, proved equal to its source by Yosys
view     a session file for owaveform, its energies held to the model's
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
import gen_view  # noqa: E402
import model    # noqa: E402
from sel2rtl import equiv  # noqa: E402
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
    """annealer.sel, built by sel2rtl, against model.py and in Icarus. What owaveform makes of the
    same files: node src/verify_slice.mjs build out/annealer/rtl annealer4 (under its tsx)."""
    out = OUT / "rtl"
    out.mkdir(parents=True, exist_ok=True)
    for n, seed, sweeps, width in ((4, 1, 8, 20), (6, 2, 2, 24)):     # the word holds the numbers in gen
        consts, streams, want = problem(n, seed, sweeps)
        name = f"annealer{n}"
        sidecar = {"name": name, "function": "anneal", "streams": list(streams),
                   "constants": {k: np.asarray(v).tolist() for k, v in consts.items()},
                   "format": {"width": width, "fraction": 16},
                   "float_check": {"call": "anneal(ini, odd, q2, q4)", "register": "s__0", "max_error": 0.0}}
        sl.build(HERE / "annealer.sel", sidecar, out, dict(streams, T=len(want) - 1))
        got = np.load(out / f"{name}_traces.npz")
        spins = np.stack([got[f"s__{i}"] for i in range(n * n)], axis=1)
        assert spins.shape == want.shape and np.array_equal(spins, want), (n, seed)
        print(f"rtl: {n} x {n}: every spin matches model.py at every one of {len(want) - 1} clocks")
        tools.icarus(name, out)
    for old, new in (("<< 13", "<< 12"), (">> 17", ">> 16"), ("<< 5)", "<< 6)"), ("[31:16]", "[30:15]")):
        tools.planted("annealer4", out, old, new)
    proved = equiv.prove_emitter("annealer4", (out / "annealer4.v").read_text(), design(4, 1))
    if tools.proof(proved, "proved"):
        print("rtl: 4 x 4: z3 proves each clock of the Verilog is the compiled program's, for every state and input")


LIMIT = 900    # seconds, against a hang: 28,133 LUTs take about 70 on an M-series Mac, and longer in CI
PROVE = """
read_verilog {source}; proc; opt_clean; rename annealer4 gold; design -stash gold
read_json {netlist}; read_verilog -icells +/ecp5/cells_sim.v; hierarchy -top annealer4
proc; flatten; opt_clean; rename annealer4 gate; design -stash gate
design -copy-from gold -as gold gold; design -copy-from gate -as gate gate
miter -equiv -flatten -make_assert gold gate m; hierarchy -top m; opt -full
sat -verify -tempinduct -prove-asserts -seq 1 -set-at 1 in_rst 1 -maxsteps 5 -timeout {limit} m
"""


def synth():
    """owaveform maps annealer4 to ECP5 cells, and Yosys, which shares no code with it, proves the
    JSON a place-and-route tool would read equal to the source, from reset on."""
    out = OUT / "synth"
    out.mkdir(parents=True, exist_ok=True)
    source, netlist = out / "annealer4.v", out / "mapped.json"
    source.write_text(sl.emit_verilog(design(4, 1)))
    (out / "owaveform.json").write_text(json.dumps({"version": 1, "owaveform": "0.2.0", "files": ["annealer4.v"], "top": "annealer4"}))
    package = ROOT.parent / "owaveform" / "packages" / "project"
    what = "owaveform's netlist against its source"
    if not tools.need("yosys", what):
        return
    if not (package / "node_modules").exists():
        if tools.strict():
            raise SystemExit(f"ERROR: no owaveform installed beside sel2rtl, so this cannot be checked: {what}")
        print("synth: not checked (no owaveform installed beside sel2rtl)")
        tools.UNCHECKED.append(f"{what} (needs owaveform)")
        return
    said = subprocess.run(["node", "--import", "tsx", "src/cli.ts", str(out), "--synth", "--emit-json", str(netlist)],
                          cwd=package, capture_output=True, text=True)
    assert said.returncode == 0 and netlist.exists(), said.stdout + said.stderr
    print("synth: owaveform:", next(ln for ln in said.stdout.splitlines() if ln.startswith("SYNTH")))

    def proves(path):
        ran = subprocess.run(["yosys", "-p", PROVE.format(source=source, netlist=path, limit=LIMIT)], capture_output=True, text=True)
        if "Induction step proven: SUCCESS!" in ran.stdout and ran.returncode == 0:
            return True
        if "TIMEOUT" in ran.stdout + ran.stderr:
            raise SystemExit(f"ERROR: Yosys did not finish the proof in {LIMIT} seconds; nothing is shown either way")
        assert "proof did fail" in ran.stdout + ran.stderr, (ran.stdout + ran.stderr)[-1500:]
        return False
    assert proves(netlist), "owaveform's netlist is not the source"
    d = json.loads(netlist.read_text())
    cells = d["modules"]["annealer4"]["cells"]
    drives = {b: c for c in cells.values() if c["type"] == "TRELLIS_FF" for b in c["connections"]["DI"]}
    lut = next(c for c in cells.values() if c["type"] == "LUT4" and c["connections"]["Z"][0] in drives)
    init = lut["parameters"]["INIT"]
    lut["parameters"]["INIT"] = "".join("10"[int(b)] for b in init) if isinstance(init, str) else init ^ 0xFFFF
    bad = out / "bad.json"
    bad.write_text(json.dumps(d))
    assert not proves(bad), "an inverted LUT went unnoticed"
    print("synth: Yosys proves the netlist equal to the source, and notices one inverted LUT")


def view():
    """annealer4 as a picture: a bench with every spin on its own trace and the energy as a number,
    saved with its signal list as a session file that owaveform opens. The energies the bench
    prints in Icarus are held to the model's."""
    consts, streams, want = problem(4, 1, 2)
    (OUT / "rtl").mkdir(parents=True, exist_ok=True)
    text = sl.emit_verilog(design(4, 1))
    jr, jd = instance(4, 1)
    steps = len(want) - 1
    bench = gen_view.bench(streams, steps, jr, jd)
    path = OUT / "rtl" / "view.v"
    path.write_text(text + "\n" + bench)
    if tools.need("iverilog", "the energies in the picture"):
        subprocess.run(["iverilog", "-g2012", "-o", str(path.with_suffix(".vvp")), str(path)], check=True)
        said = subprocess.run(["vvp", str(path.with_suffix(".vvp"))], capture_output=True, text=True, check=True).stdout
        a, energies = model.Annealer(4, jr, jd), []
        for spins in want[1:]:
            a.s = np.array(spins, np.uint8)
            energies.append(int(a.energy()))
        assert [int(ln.split()[1]) for ln in said.splitlines() if ln.startswith("energy")] == energies
        print(f"view: the energy on screen is the model's at all {steps} clocks, {energies[0]} at the start, {energies[-1]} at the end")
    shown = ["clk", "rst", "start", "odd_turn", "chance", "random", "energy"] + [f"spin_{r}{c}" for r in range(4) for c in range(4)]
    session = {"displayed": shown, "collapsed": [], "radix": {"chance": "dec", "random": "hex", "energy": "signed"},
               "colors": {}, "order": {}, "markers": [], "view": {"x0": 0, "pps": 1, "yOff": 0, "fit": True}, "selected": "energy"}
    out = OUT / "annealer4.owave.json"
    out.write_text(json.dumps({"owaveform": 1, "source": path.read_text(), "cycles": 5 * steps + 20, "session": session}) + "\n")
    print(f"view: wrote {out.relative_to(ROOT)}; in owaveform: Open, Files...")


def design(n, seed):
    consts, streams, _ = problem(n, seed)
    c = {k: np.asarray(v).tolist() for k, v in consts.items()}
    return sl.read_function((HERE / "annealer.sel").read_text(), "anneal", list(streams), c, 20, 16, f"annealer{n}")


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
    parts = sys.argv[1:] or ["sel", "rtl", "synth", "view", "physics", "ground"]
    for p in parts:
        {"sel": sel_, "rtl": rtl, "physics": physics, "ground": ground, "exact": exact, "synth": synth, "view": view}[p]()
    tools.closing("annealer: " + ", ".join(parts) + " passed")
