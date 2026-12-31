"""What slice and derive must refuse, or get right, for any program.

    python3 sel2rtl/src/check_compiler.py

The example drivers hold particular builds. These checks hold rules that
no shipped build happens to exercise, each found by a review as a wrong
answer that nothing caught: a rewrite that changed the answer, a term
dropped from a derived gradient, a builtin standing in for the program's
own function, a constant wider than its declaration.
"""
import dataclasses
import pathlib
import random
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sel2rtl import derive, equiv, formal, schedule, tools  # noqa: E402
from sel2rtl import slice as sl            # noqa: E402

W, F = 24, 16


def read(src, streams, w=W, f=F):
    return sl.read_function(src, "f", streams, {}, w, f, "probe")


def refused(thunk, *needles):
    try:
        thunk()
    except sl.Refuse as e:
        assert all(n in str(e) for n in needles), str(e)
        return
    raise SystemExit(f"not refused: {needles}")


def build(src, data, out, w=W, f=F, bound=0.01, reg="y", **more):
    path = out / "probe.sel"
    path.write_text(src)
    sidecar = {"name": "probe", "function": "f", "streams": list(data),
               "format": {"width": w, "fraction": f},
               "float_check": {"call": f"f({', '.join(data)})",
                               "register": reg, "max_error": bound}, **more}
    return sl.build(path, sidecar, out, data)


def samples(rng, n, quiet, lo=-1.0, hi=1.0):
    """n samples in Q ticks' reach, the last `quiet` of them zero."""
    return [round(rng.uniform(lo, hi), 4) for _ in range(n - quiet)] \
        + [0.0] * quiet


# ---------------------------------------------------------------- rewrites
def random_term(rng, streams, regs, cuttable):
    """A product or a plain read, up to three steps back."""
    def stream():
        return f"{rng.choice(streams)}[t-{rng.randint(1, 4)}]"
    c = round(rng.uniform(-0.4, 0.4), 3)
    return rng.choice([
        f"({c}) * {stream()}",
        f"{stream()} * {stream()}" + ("" if cuttable else " * 0.25"),
        f"({c}) * {rng.choice(regs)}[t-1]",
        f"({c}) * {rng.choice(regs)}[t-1] * {stream()}",
        f"relu({stream()} - {rng.choice(regs)}[t-1]) * 0.25",
    ])


def random_program(rng, cuttable=False):
    """cuttable: no product of products, which the pipeline cut refuses,
    mostly from rest, and now and then a constant that breaks the delay."""
    lines = []
    for r in ("y", "z"):
        body = " + ".join(random_term(rng, ["a", "b"], ["y", "z"],
                                      cuttable)
                          for _ in range(rng.randint(1, 3)))
        if cuttable and rng.random() < 0.2:
            body += " + 0.125"
        lines.append(f"{r}[t: 0..N] = 0.25 * {r}[t-1] + {body}")
    base = ["0.5" if rng.random() < (0.1 if cuttable else 0.5) else "0"
            for _ in "yz"]
    return ("f(a, b) = y\n  where " + "\n        ".join(
        lines + [f"y[0] = {base[0]}", f"z[0] = {base[1]}"]) + "\n")


def interleaving(rng):
    """Each stream of an interleaved design is its own original run."""
    lagged = 0
    for _ in range(300):
        d = read(random_program(rng), ["a", "b"])
        lagged += bool(d.sdelay)
        C = rng.choice([2, 3, 4])
        di, _ = sl.interleave_rewrite(d, C)
        data = {s: samples(rng, 12 * C, 0) for s in "ab"}
        got = sl.reference_run(di, data)
        for c in range(C):
            j = (c + 1) % C
            own = {s: v[j::C] for s, v in data.items()}
            if c != C - 1:               # one silent tick comes first
                own = {s: [0.0] + v[:-1] for s, v in own.items()}
            want = sl.reference_run(d, own)
            for n in want:
                assert got[n][c::C] == want[n], (C, c, n, d.src)
    assert lagged > 200, lagged
    print(f"interleaving: 300 random programs, {lagged} of them reading two "
          "or more steps back, equal their separate runs")


def pipelining(rng, out):
    """Every register one clock late, or a refusal; and the true latency."""
    same = no = 0
    for _ in range(300):
        d = read(random_program(rng, cuttable=True), ["a", "b"])
        data = {s: samples(rng, 20, 0) for s in "ab"}
        try:
            dp, _ = sl.pipeline_rewrite(d, 2)
        except sl.Refuse:
            no += 1
            continue
        same += 1
        was, now = sl.reference_run(d, data), sl.reference_run(dp, data)
        for n in was:
            assert now[n][1:] == was[n][:-1], (n, d.src)
    assert same > 20 and no > 20, (same, no)

    offset = ("f(x) = y\n  where y[t: 0..N] = 0*y[t-1] + 0.5*x[t-1] + 1\n"
              "        y[0] = 0\n")
    data = {"x": [0.1, 0.2, 0.3, 0.0]}
    build("N = 3\n" + offset, data, out)
    refused(lambda: build("N = 3\n" + offset, data, out,
                          pipeline={"stages": 2}), "'y'", "one clock later")

    # y and z share x's multiply, and v sees x only through y
    d = read("f(x, u) = y\n  where y[t: 0..9] = 0*y[t-1] + 0.5*x[t-1]\n"
             "        z[t: 0..9] = 0*z[t-1] + 0.5*x[t-1] + u[t-1]\n"
             "        v[t: 0..9] = 0*v[t-1] + y[t-1]\n"
             "        y[0] = 0\n        z[0] = 0\n        v[0] = 0\n",
             ["x", "u"])
    dp, lat = sl.pipeline_rewrite(d, 2)
    assert lat == {"y": {"x": 2}, "z": {"x": 2, "u": 2}, "v": {"x": 3}}, lat
    for n, by in lat.items():            # and the machine agrees
        for s, clocks in by.items():
            pulse = {k: [1.0 if k == s else 0.0] + [0.0] * 5 for k in "xu"}
            seen = [t for t, v in enumerate(sl.reference_run(dp, pulse)[n])
                    if v]
            assert seen[0] + 1 == clocks, (n, s, seen)
    print(f"pipelining: {same} random programs arrive exactly one clock "
          f"late, {no} that would not are refused; a pulse on each input "
          "arrives when the report says")


# --------------------------------------------------------------- schedules
def enabled_retimes(out):
    """"enable": true with "pipeline" and with "interleave": the registers
    the rewrite adds are gated with the rest. Each build runs with en low
    on about half the clocks, its proof covers the hold, and a copy that
    ignores en is caught by both."""
    ex = pathlib.Path(__file__).resolve().parent.parent / "examples" / "slice"
    rng = random.Random(5)
    taps = [0.08, 0.15, 0.22, 0.26, 0.22, 0.15, 0.08, 0.03]
    fir = {"name": "en_fir_p", "function": "fir", "streams": ["x"],
           "constants": {"h": taps}, "format": {"width": 16, "fraction": 10},
           "float_check": {"call": "fir(x, {h})", "register": "y",
                           "max_error": 0.02},
           "pipeline": {"stages": 2}, "enable": True}
    n = 601
    books = [[rng.uniform(-0.4, 0.4) for _ in range(n)] for _ in range(4)]
    dx = [books[t % 2][t // 2] for t in range(2 * n)]
    dy = [0.6 * books[t % 2][t // 2] + 0.3 * books[2 + t % 2][t // 2] * 0.1
          for t in range(2 * n)]
    dx[-1] = dy[-1] = 0.0
    hedge = {"name": "en_bhedge_i2", "function": "track", "streams": ["dx", "dy"],
             "constants": {"lr": 0.3}, "format": {"width": 24, "fraction": 16},
             "float_check": {"call": "track(dx, dy, {lr})", "register": "b",
                             "max_error": 0.005},
             "interleave": 2, "enable": True}
    shown = []
    for prog, sc, data in (("fir.sel", fir, {"x": samples(rng, 301, 8)}),
                           ("bhedge.sel", hedge, {"dx": dx, "dy": dy})):
        name = sc["name"]
        plain = sl.build(ex / prog, {k: v for k, v in sc.items() if k != "enable"},
                         out, data)
        v0 = (out / f"{name}.v").read_text()
        rep = sl.build(ex / prog, sc, out, data)
        v = (out / f"{name}.v").read_text()
        assert "enable" in rep and rep["max_error_vs_sel"] == plain["max_error_vs_sel"]
        assert v.replace("  input en,\n", "").replace(
            "else if (en) begin", "else begin") == v0, name
        d = sl.read_design((ex / prog).read_text(), sc)
        if "pipeline" in sc:
            d, _ = sl.pipeline_rewrite(d, 2)
        else:
            d, _ = sl.interleave_rewrite(d, sc["interleave"])
        assert d.enable, "the rewrite dropped the enable"
        added = len(d.regs) + sum(d.sdelay.values()) + sum(d.rdelay.values())
        simulated = tools.icarus(name, out) is not None
        proved = tools.proof(equiv.prove_emitter(name, v, d), "proved")
        free = v.replace("else if (en) begin", "else begin")
        if simulated:
            (out / f"{name}.v").write_text(free)
            try:
                assert "MISMATCH" in tools.icarus(name, out, "RTL FAIL")
            finally:
                (out / f"{name}.v").write_text(v)
        if proved:
            r = equiv.prove_emitter(name, free, d)
            assert r["status"] == "FAILED" and "en is low" in r["verdict"], r
        shown.append(f"{name} ({added} registers)")
    print(f"clock enable with a rewrite: {' and '.join(shown)} step only "
          "when en is high; a copy that ignores en is caught twice")


def trace_files(out):
    """A build writes `<name>_traces.npz` beside its report: every register
    as real numbers, fixed and float, with a `_meta` that says how the
    entries line up with SEL. Checked against SEL's own answer at every
    index, for each of the three places the file is written, and for the
    two rewrites that move a register off SEL's clock."""
    import json
    import sel

    def load(rep):
        assert rep["traces"] == f"{rep['name']}_traces.npz"
        with np.load(out / rep["traces"], allow_pickle=False) as z:
            return json.loads(str(z["_meta"].item())), {k: z[k] for k in z.files
                                                        if k != "_meta"}

    # a recurrence: entry i is SEL's x[i], the initial value included
    src = ("N = 20\nacc(d) = x\n  where x[t: 0..N] = 0.9 * x[t-1] + 0.25 * d[t-1]\n"
           "        x[0] = -1.5\n")
    path = out / "acc_trace.sel"
    path.write_text(src)
    rng = random.Random(3)
    dd = samples(rng, 20, 0)
    sc = {"name": "acc_trace", "function": "acc", "streams": ["d"],
          "format": {"width": 16, "fraction": 10},
          "float_check": {"call": "acc(d)", "register": "x", "max_error": 0.01}}
    rep = sl.build(path, sc, out, {"d": dd})
    meta, z = load(rep)
    want = np.asarray(sel.Program(src, data={"d": dd}).eval("acc(d)"), dtype=float)
    assert meta["includes_initial"] and meta["clock_origin"] == 0
    assert meta["aligned_with_sel"] and meta["clocks_behind_sel"] == 0
    assert meta["format"] == "Q6.10" and meta["registers"] == ["x"]
    assert meta["added_registers"] == [] and "status" not in meta
    assert len(z["x"]) == len(z["float.x"]) == len(want) == 21
    assert z["x"][0] == z["float.x"][0] == -1.5
    assert float(np.max(np.abs(z["float.x"] - want))) < 1e-12
    worst = float(np.max(np.abs(z["x"] - want)))
    assert abs(worst - rep["max_error_vs_sel"]) < 1e-12 and worst < 0.01
    assert np.all(z["x"] * 1024 == np.round(z["x"] * 1024))

    # pipelined: the same register one clock late, and the file says so
    fsrc = ("N = 20\nfir(d) = y\n  where y[t: 0..N] = 0.0 * y[t-1] + 0.5 * d[t-1]"
            " + 0.25 * d[t-2] - 0.125 * d[t-3]\n        y[0] = 0\n")
    fpath = out / "fir_trace.sel"
    fpath.write_text(fsrc)
    fsc = {"name": "fir_trace", "function": "fir", "streams": ["d"],
           "format": {"width": 16, "fraction": 10},
           "float_check": {"call": "fir(d)", "register": "y", "max_error": 0.01}}
    fd = samples(rng, 21, 4)
    _, zf = load(sl.build(fpath, fsc, out, {"d": fd}))
    prep = sl.build(fpath, {**fsc, "name": "fir_trace_p",
                            "pipeline": {"stages": 2}}, out, {"d": fd})
    meta, zp = load(prep)
    assert not meta["aligned_with_sel"] and meta["clocks_behind_sel"] == 1
    assert meta["registers"] == ["y"] and meta["added_registers"], meta
    assert all(n in zp for n in meta["added_registers"])
    assert np.any(zf["y"] != 0) and np.array_equal(zp["y"][1:], zf["y"][:-1])

    # interleaved: no initial entry, and the number of books is named
    irep = sl.build(path, {**sc, "name": "acc_trace_i", "interleave": 2},
                    out, {"d": [v for v in dd for _ in range(2)]})
    meta, zi = load(irep)
    assert not meta["aligned_with_sel"] and meta["interleave"] == 2
    assert not meta["includes_initial"] and meta["clock_origin"] == 1
    assert len(zi["x"]) == meta["steps"] == 40

    # a map build: one entry a sample, no initial value
    mpath = out / "sq_trace.sel"
    mpath.write_text("f(xs) = y\n  where y[i] = xs[i] * xs[i] + 0.25\n")
    rows = [[0.5, -0.5, 1.0], [0.1, 0.2, 0.3], [-1.0, 0.75, 0.0]]
    mrep = sl.build(mpath, {"name": "sq_trace", "function": "f",
                            "map": {"input": "xs", "length": 3},
                            "streams": [{"name": "xs", "size": 3}],
                            "format": {"width": W, "fraction": F},
                            "float_check": {"call": "f(xs)", "max_error": 1e-3}},
                    out, {"xs": rows})
    # an eval build: the same
    epath = out / "ev_trace.sel"
    epath.write_text("g(x) = [x . x, x[0] - x[1]]\n")
    erows = [[0.5, -0.25], [1.0, 0.75], [-0.5, 0.5]]
    erep = sl.build(epath, {"name": "ev_trace",
                            "eval": {"expr": "g(x)", "output": "p"},
                            "streams": [{"name": "x", "size": 2}],
                            "format": {"width": W, "fraction": F},
                            "float_check": {"call": "g(x)", "max_error": 1e-3}},
                    out, {"x": erows})
    for r, p_, call, key, data in ((mrep, mpath, "f(xs)", "xs", rows),
                                   (erep, epath, "g(x)", "x", erows)):
        meta, zz = load(r)
        assert not meta["includes_initial"] and meta["clock_origin"] == 1
        assert meta["mode"] == r["mode"] and meta["steps"] == 3
        for k, row in enumerate(data):
            ans = np.asarray(sel.Program(p_.read_text(), data={key: row})
                             .eval(call), dtype=float).ravel()
            for j, n in enumerate(meta["registers"]):
                assert len(zz[n]) == len(zz[f"float.{n}"]) == 3, (n, len(zz[n]))
                assert abs(zz[n][k] - ans[j]) < 1e-3, (n, k)
                assert abs(zz[f"float.{n}"][k] - ans[j]) < 1e-3, (n, k)
    print("trace files: a recurrence is SEL's trajectory entry for entry; a "
          "pipelined one is named one clock late and an interleaved one "
          "unaligned; map and eval builds have one entry a sample")


def list_returns(out):
    """A function may return `[x, y]`, two registers. SEL then answers with
    one row a register, and the build's check against SEL reads the row of
    the register it names. Before, it read two samples of the wrong axis
    and passed on one of them. A check that would cover only part of a run
    is refused."""
    src = ("N = 39\n\nf(d) = [x, y]\n"
           "  where x[t: 0..N] = 0.5 * x[t-1] + d[t-1]\n"
           "        y[t: 0..N] = y[t-1] + 0.125 * x[t-1]\n"
           "        x[0] = 0\n        y[0] = 0.25\n")
    path = out / "pair.sel"
    path.write_text(src)
    rng = random.Random(9)
    dd = samples(rng, 40, 0)

    def go(reg, bound=0.01, data=None, text=src):
        path.write_text(text)
        return sl.build(path, {"name": "pair", "function": "f", "streams": ["d"],
                               "format": {"width": W, "fraction": F},
                               "float_check": {"call": "f(d)", "register": reg,
                                               "max_error": bound}},
                        out, data or {"d": dd})

    # the same descent in floats, written out here
    x, y, xs, ys = 0.0, 0.25, [], []
    for v in dd:
        x, y = 0.5 * x + v, y + 0.125 * x
        xs.append(x)
        ys.append(y)
    d = sl.read_function(src, "f", ["d"], {}, W, F, "pair")
    got = sl.reference_run(d, {"d": dd})
    for reg, ref in (("x", xs), ("y", ys)):
        rep = go(reg)
        mine = max(abs(g / (1 << F) - r) for g, r in zip(got[reg][:-1], ref))
        assert abs(rep["max_error_vs_sel"] - mine) < 1e-9, (reg, rep, mine)
        assert rep["max_error_vs_sel"] > 0
    # y against x's row would be far off: the bound is doing its work
    wrong = max(abs(g / (1 << F) - r) for g, r in zip(got["y"][:-1], xs))
    assert wrong > 0.1
    refused(lambda: go("y", text=src.replace("f(d) = [x, y]", "f(d) = [x]")),
            "'y' is not one 'f(d)' returns", "it returns x")
    # a run longer than SEL's trajectory is not passed on the part it covers
    refused(lambda: go("x", data={"d": dd + dd}), "has 40 entries",
            "ran 80 clocks", "would cover 39")
    print("a function that returns two registers is checked against SEL row "
          "by row, and a check that would cover part of a run is refused")


def root_unit():
    """The shared square root, with each way it could go wrong."""
    d = read("f(a) = y where y[0] = 0\n"
             "  y[t] = sqrt(a[t-1]*a[t-1] + 0.5) + a[t-1] / sqrt(a[t-2]*a[t-2] + 0.5)",
             ["a"], 18, 11)
    p = schedule.plan(d, {"multipliers": 1, "dividers": 1})
    v = sl.emit_scheduled(p)
    ok = equiv.prove_scheduled(d.name, v, p)
    if not tools.proof(ok, "proved"):
        return
    faults = {"never rounds up": ("? 18'd1 : 18'd0);", "? 18'd0 : 18'd0);"),
              "rounds a tie up": ("(rr > {1'b0, rq})", "(rr >= {1'b0, rq})"),
              "wrong trial": ("rq, 2'b01}", "rq, 2'b00}"),
              "wrong compare": ("rm >= rt", "rm > rt"),
              "root of a negative": ("(g > 18'sd0) ? g : 18'sd0;", "g;")}
    for what, (old, new) in faults.items():
        assert v.count(old) == 1, what
        bad = equiv.prove_scheduled(d.name, v.replace(old, new), p)
        assert bad["status"] == "FAILED", (what, bad)
    print(f"schedules: the square root unit is proved, and {len(faults)} "
          "faults planted in it are caught")


def pick_unit(out):
    """top on a scheduled build is one compare a clock: the same integers as
    the unrolled chain, ties included, in fewer clocks, proved; faults in the
    unit and in its rows are caught."""
    src = ("f(a, b) = y where y[0] = 0\n"
           "  y[t] = 0.25 * top([a[t-1], b[t-1], y[t-1], a[t-2] - b[t-1], 0.5,"
           " b[t-2]]) + 0.5 * a[t-1]")
    spec = {"multipliers": 1, "dividers": 1}
    d = read(src, ["a", "b"], 18, 11)
    p = schedule.plan(d, spec)
    schedule.check(p)
    assert p.picks == 1 and p.report()["pick_units"] == 1
    noted, sl.top_values = sl.top_values, lambda op: None
    try:
        chain = schedule.plan(d, spec)       # the same graph without the note
    finally:
        sl.top_values = noted
    assert not chain.picks and p.clocks < chain.clocks, (p.clocks, chain.clocks)

    T = 40
    rng = random.Random(20261222)
    data = {s_: [rng.randint(-3, 3) / 2 for _ in range(T)] for s_ in "ab"}
    for t in (5, 6, 7, 20):                  # ties: the first of equals wins
        data["b"][t] = data["a"][t]
    data["a"][11] = data["b"][11] = 0.5
    want = sl.reference_run(d, data)
    q = lambda v: sl._mask(sl._q(v, d.frac), d.width)  # noqa: E731
    ins = {s_: [q(v) for v in data[s_]] for s_ in "ab"}
    base = {n: q(b) for n, _, b in d.regs}
    for t in range(T):
        at = {}
        for kind, s_, j in p.sources:
            k = t - j
            at[(kind, s_, j)] = ((ins[s_][k] if k >= 0 else 0) if kind == "in"
                                 else want[s_][k - 1] if k > 0 else base[s_])
        assert schedule.step_ints(p, at) == [want[n][t] for n, _, _ in d.regs], t
    assert len({v for v in want["y"]}) > 6       # several positions win
    v = emit_bench(out, "pick1", p, want, data, T)
    tools.icarus("pick1", out)
    if not tools.proof(equiv.prove_scheduled("pick1", v, p), "proved"):
        return
    faults = {"the last of equal values wins": ("kd > 18'sd0", "kd >= 18'sd0"),
              "the position is not kept": ("      kidx <= kix;", "      kidx <= pv;"),
              "a later value always wins": ("else if (u_kg && kgt)", "else if (u_kg)"),
              "the first value is skipped": ("    if (u_kf) begin\n      kbest <= pv;",
                                             "    if (u_kf) begin\n      kbest <= 18'sd0;")}
    for what, (old, new) in faults.items():
        assert v.count(old) == 1, what
        bad = equiv.prove_scheduled("pick1", v.replace(old, new), p)
        assert bad["status"] == "FAILED", (what, bad)
    at = 0
    for name, bits in p.layout:              # one row names another position
        if name == "ki":
            break
        at += bits
    i = next(i for i, r in enumerate(p.rows) if p.decode(r)["kg"])
    wrong = dataclasses.replace(p, rows=list(p.rows))
    wrong.rows[i] ^= 1 << at
    bad = equiv.prove_scheduled("pick1", v, wrong)
    assert bad["status"] == "FAILED" and "does not compute" in bad["verdict"], bad
    print(f"schedules: top takes {p.clocks} clocks on the pick unit against "
          f"{chain.clocks} as a chain, the same integers, proved; "
          f"{len(faults) + 1} planted faults are caught")


def one_position(out):
    """docs/storyteller.md, step 1: the answer of a map may be read at one
    position. A small transformer (embedding as a table read, positions,
    causal attention, a relu layer, layer norm, readout) returning the
    logits at its last position gives the integers the all-positions build
    gives there, one clock a step and on a schedule, and builds less."""
    L, DM, DK, DH, V = 4, 4, 2, 8, 5
    rng = np.random.default_rng(20261221)
    r = lambda *sh: (rng.normal(size=sh) * (0.6 / np.sqrt(sh[-1]))).round(4).tolist()  # noqa: E731
    consts = {"Emt": r(DM, V), "P": r(L, DM), "Wq": r(DK, DM), "Wk": r(DK, DM),
              "Wv": r(DM, DM), "W1": r(DH, DM), "b1": r(DH), "W2": r(DM, DH),
              "b2": r(DM), "Wo": r(V, DM),
              "M": [[100.0 * (j > i) for j in range(L)] for i in range(L)]}
    body = f"""ln(z) = c * (mean(c * c) + 1e-4) ^ (0 - 0.5)
  where c = z - mean(z)

talk(cs) = y
  where h[i] = Emt onehot(cs[i][0], {V}) + P[i]
        z[i] = h[i] + E[j ~ %[j; sqrt({DK})] (M[i, j] - (Wq h[i]) . (Wk h[j]))] (Wv h[j])
        o[i] = z[i] + W2 relu(W1 z[i] + b1) + b2
"""
    data = {"cs": [[float(x) for x in rng.integers(0, V, L)] for _ in range(4)]}
    ints, clocks = {}, {}
    for tag, last in (("all", "y[i] = Wo ln(o[i])"), ("last", f"y = Wo ln(o[{L - 1}])"),
                      ("first", "y = Wo ln(o[0])")):
        (out / f"pos_{tag}.sel").write_text(body + "        " + last + "\n")
        for sched in (False, True):
            sc = {"name": f"pos_{tag}" + ("_s" if sched else ""), "function": "talk",
                  "streams": [{"name": "cs", "size": L}],
                  "map": {"input": "cs", "length": L, "dim": 1},
                  "format": {"width": 24, "fraction": 14}, "constants": consts,
                  "float_check": {"call": "talk(cs)", "register": "y", "max_error": 0.02}}
            if sched:
                sc["schedule"] = {"multipliers": 1, "dividers": 1}
            rep = sl.build(out / f"pos_{tag}.sel", sc, out, data)   # SEL, Icarus
            d = sl.read_design((out / f"pos_{tag}.sel").read_text(), sc)
            run = sl.reference_run(d, {f"cs__{i}": [row[i] for row in data["cs"]]
                                       for i in range(L)})
            ints[tag, sched] = run
            clocks[tag, sched] = (rep.get("schedule") or {}).get("clocks_per_step", 1)
    for sched in (False, True):
        for k in range(V):
            assert ints["last", sched][f"y__{k}"] == \
                ints["all", sched][f"y__{(L - 1) * V + k}"], (sched, k)
            assert ints["first", sched][f"y__{k}"] == ints["all", sched][f"y__{k}"]
        # the two positions are not the same numbers, so reading the wrong
        # one would show
        assert any(ints["last", sched][f"y__{k}"] != ints["first", sched][f"y__{k}"]
                   for k in range(V))
    # (the mask is a number, so position 0 still weighs every position:
    # both single positions cost about the same)
    assert max(clocks["first", True], clocks["last", True]) < 0.7 * clocks["all", True]
    print(f"maps: the answer at one position is the all-positions answer there, "
          f"bit for bit; on a schedule {clocks['last', True]} clocks for the last "
          f"position and {clocks['first', True]} for the first against "
          f"{clocks['all', True]} for all {L}")


def story(out):
    """docs/storyteller.md, step 2: a map inside a recurrence. A helper with
    per-position definitions, called from a recurrence, is a map over what
    it is handed, so a window of letters can slide: each step the small
    transformer reads the window, noise is added to its logits, the largest
    is the next letter, and that letter enters the window. The letters are
    SEL's, exactly, and Icarus agrees bit for bit."""
    L, DM, DK, DH, V, T = 4, 4, 2, 8, 5, 24
    rng = np.random.default_rng(20261222)
    r = lambda *sh: (rng.normal(size=sh) * (0.6 / np.sqrt(sh[-1]))).round(4).tolist()  # noqa: E731
    consts = {"Emt": r(DM, V), "P": r(L, DM), "Wq": r(DK, DM), "Wk": r(DK, DM),
              "Wv": r(DM, DM), "W1": r(DH, DM), "b1": r(DH), "W2": r(DM, DH),
              "b2": r(DM), "Wo": r(V, DM),
              "M": [[100.0 * (j > i) for j in range(L)] for i in range(L)]}
    shift = ", ".join([f"win[t-1][{i}]" for i in range(1, L)] + ["tok[t-1]"])
    src = f"""ln(z) = c * (mean(c * c) + 1e-4) ^ (0 - 0.5)
  where c = z - mean(z)

talk(cs) = y
  where h[i] = Emt onehot(cs[i], {V}) + P[i]
        z[i] = h[i] + E[j ~ %[j; sqrt({DK})] (M[i, j] - (Wq h[i]) . (Wk h[j]))] (Wv h[j])
        o[i] = z[i] + W2 relu(W1 z[i] + b1) + b2
        y = Wo ln(o[{L - 1}])

N = {T - 1}
story(g) = tok
  where win[t: 0..N] = [{shift}]
        win[0] = [0.0, 1.0, 2.0, 3.0]
        tok[t: 0..N] = 0.0 * tok[t-1] + top(talk(win[t-1]) + g[t-1])
        tok[0] = 0
"""
    (out / "story.sel").write_text(src)
    sc = {"name": "story", "function": "story", "streams": [{"name": "g", "size": V}],
          "format": {"width": 24, "fraction": 14}, "constants": consts,
          "float_check": {"call": "story(g)", "register": "tok", "max_error": 1e-9}}
    data = {"g": [(rng.gumbel(size=V) * 0.25).round(3).tolist() for _ in range(T)]}
    rep = sl.build(out / "story.sel", sc, out, data)       # SEL and Icarus
    assert rep["max_error_vs_sel"] == 0.0, rep
    d = sl.read_design(src, sc)
    toks = [v >> 14 for v in sl.reference_run(
        d, {f"g__{k}": [row[k] for row in data["g"]] for k in range(V)})["tok"]]
    assert len(set(toks[1:])) >= 3, toks                   # a story, not one letter
    # the noise decides some letters: without it the story is another one
    quiet = sl.reference_run(d, {f"g__{k}": [0.0] * T for k in range(V)})["tok"]
    assert [v >> 14 for v in quiet] != toks
    # and the window matters: the same noise from another start differs
    other = sl.read_design(src.replace("win[0] = [0.0, 1.0, 2.0, 3.0]",
                                       "win[0] = [4.0, 4.0, 0.0, 2.0]"), sc)
    assert [v >> 14 for v in sl.reference_run(
        other, {f"g__{k}": [row[k] for row in data["g"]] for k in range(V)})["tok"]] != toks
    # on a schedule: the embedding is a table read, one entry a clock
    from sel2rtl import equiv
    ss = dict(sc, name="story_s", schedule={"multipliers": 1, "dividers": 1})
    srep = sl.build(out / "story.sel", ss, out, data)
    assert srep["max_error_vs_sel"] == 0.0, srep
    proof = equiv.prove_build(out / "story.sel", ss, out)
    if not tools.proof(proof, "proved"):
        raise SystemExit(f"story: the scheduled build is not proved: {proof}")
    p = schedule.plan(sl.read_design(src, ss), ss["schedule"])
    v = (out / "story_s.v").read_text()
    ra = dict(p.layout)["rb"]
    faults = {"an entry of the table is another number":
              (f"      {ra}'d3: rov <= 24'sd{p.rom[3]};",
               f"      {ra}'d3: rov <= 24'sd{p.rom[3] + 1};"),
              "a read off the table is not 0":
              (f": {ra}'d0;\n    case (ri)", f": {ra}'d1;\n    case (ri)"),
              "the index rounds down, not toward zero":
              ("(g + 24'sd16383) : g) >>> 14;", "g : g) >>> 14;"),
              "the row's length is not checked":
              ("wire cok = !cg[23] && (cgu <", "wire cok = !cg[23] || (cgu <")}
    # the lanes' constants are a ROM too (docs/storyteller.md, 4a)
    yb = dict(p.layout)["ya0"]
    line = next(x for x in v.splitlines() if x.startswith(f"      {yb}'d1: wq0 <= "))
    faults["a weight is another number"] = (
        line + "\n", f"      {yb}'d1: wq0 <= 24'sd{abs(p.weights[1]) + 1};\n")
    assert len(p.weights) > 100 and "kv0" not in dict(p.layout)
    for what, (old, new) in faults.items():
        assert v.count(old) == 1, what
        bad = equiv.prove_scheduled("story_s", v.replace(old, new), p)
        assert bad["status"] == "FAILED", (what, bad)
    at = 0
    for name, bits in p.layout:              # a row names another weight
        if name == "ya0":
            break
        at += bits
    i = next(i for i, r in enumerate(p.rows[:-1])
             if p.decode(p.rows[i + 1])["kc0"] and p.decode(r)["ya0"] == 1)
    wrong = dataclasses.replace(p, rows=list(p.rows))
    wrong.rows[i] ^= 1 << at
    bad = equiv.prove_scheduled("story_s", v, wrong)
    assert bad["status"] == "FAILED" and "does not compute" in bad["verdict"], bad
    at = 0
    for name, bits in p.layout:              # a row reads another table row
        if name == "rb":
            break
        at += bits
    i = next(i for i, r in enumerate(p.rows) if p.decode(r)["rl"])
    wrong = dataclasses.replace(p, rows=list(p.rows))
    wrong.rows[i] ^= 1 << at
    bad = equiv.prove_scheduled("story_s", v, wrong)
    assert bad["status"] == "FAILED" and "does not compute" in bad["verdict"], bad
    print(f"a map inside a recurrence: {T} letters of a story from a sliding window, "
          f"SEL's letters exactly, bit-exact in Icarus ({''.join(str(t) for t in toks)}); "
          f"on a schedule the same letters in {srep['schedule']['clocks_per_step']} "
          f"clocks each, proved over {proof['questions']} questions; "
          f"{len(faults) + 2} planted faults are caught; "
          f"{len(p.weights)} weights are in a ROM of their own")


def series_depths(out):
    """The report counts the most multiplies a signal passes through in one
    clock, and says so in words from three up: the NURBS evaluator's 27
    multiplies sit five deep (field notes, 2026-12-22). Programs here have
    the depth they are written with; a register or a delay starts the
    count again; a scheduled build, one operation a clock, reports none."""
    rng = random.Random(6)
    data = {"x": samples(rng, 40, 4)}

    def depth(update, **more):
        src = (f"N = 39\n\nf(x) = y\n  where y[t: 0..N] = {update}\n"
               "        y[0] = 0\n")
        rep = build(src, data, out, bound=0.05, **more)
        return rep, rep.get("multiplies_in_series")

    for update, want in (
            ("0.5 * y[t-1] + x[t-1]", 1),
            ("0.5 * y[t-1] + 0.25 * x[t-1] + 0.125 * x[t-2] + 0.5 * x[t-3]", 1),
            ("0.5 * (0.5 * y[t-1] + x[t-1])", 2),
            ("0.5 * (0.5 * (0.5 * y[t-1] + x[t-1]) + x[t-1])", 3),
            ("0.5 * y[t-1] + x[t-1] * x[t-1] * x[t-1] * x[t-1] * x[t-1]", 4),
            ("0.5 * y[t-1] + (x[t-1] * x[t-1]) * (x[t-2] * x[t-2])", 2),
            ("0.0 * y[t-1] + x[t-1] + x[t-2]", 1)):
        rep, got = depth(update)
        assert got == want, (update, got, want)
        assert ("series_note" in rep) == (want >= 3), (update, rep)
        if want >= 3:
            assert f"through {want} multiplies" in rep["series_note"]
    rep, got = depth("0.5 * (0.5 * (0.5 * y[t-1] + x[t-1]) + x[t-1])",
                     schedule={"multipliers": 1, "dividers": 1})
    assert got is None and "series_note" not in rep and "schedule" in rep
    # two registers, each one multiply deep: the count is of one clock
    src = ("N = 39\n\nf(x) = y\n  where u[t: 0..N] = 0.5 * u[t-1] + x[t-1]\n"
           "        y[t: 0..N] = 0.5 * y[t-1] + 0.25 * u[t-1]\n        u[0] = 0\n        y[0] = 0\n")
    assert build(src, data, out, bound=0.05)["multiplies_in_series"] == 1
    print("the longest path: a build reports the most multiplies in series "
          "in one clock, in words from three up, and a scheduled build none")


def deep_memory(out):
    """docs/storyteller.md, step 3: a word of a schedule's memory is used
    again once the last operation that reads it has, and the memory may be
    deeper than one block RAM. 1,100 values that are all needed at once
    (v = relu(A x), then v . v) take more than 1,024 words and fewer than
    the 2,200 values the program makes; the build is SEL's answer, bit-exact
    in Icarus, and proved clock by clock."""
    from sel2rtl import equiv
    K = 1100
    rng = np.random.default_rng(20261223)
    (out / "deep.sel").write_text("f(x) = [v . v]\n  where v = relu(A x)\n")
    sc = {"name": "deep", "eval": {"expr": "f(x)", "output": "p"},
          "streams": [{"name": "x", "size": 2}],
          "format": {"width": 30, "fraction": 18},
          "constants": {"A": (rng.normal(size=(K, 2)) * 0.1).round(3).tolist()},
          "schedule": {"multipliers": 1, "dividers": 1},
          "float_check": {"call": "f(x)", "max_error": 1e-3}}
    data = {"x": [[0.5, -0.25], [1.0, 0.75], [-0.5, 0.5]]}
    rep = sl.build(out / "deep.sel", sc, out, data)
    words = rep["schedule"]["memory_words"]
    assert 1024 < words < 2 * K, words
    r = equiv.prove_build(out / "deep.sel", sc, out)
    if not tools.proof(r, "proved"):
        raise SystemExit(f"deep: the build is not proved: {r}")
    print(f"memory: {K} values needed at once, of the {2 * K} and more the program "
          f"makes, take {words} words; the build is proved over {r['clocks']} clocks")


def table_port(out):
    """docs/tables.md: a table that changes one column a step is a memory.
    Both learners `derive` writes for the parrot's objective build that
    way: the same integers as the registers they replace, every entry of
    the memory included, in Icarus and by proof; faults in the port and in
    its rows are caught; what does not qualify is refused by name."""
    V, T = 5, 48
    obj = f"loss = @[B: [{V}, {V}]] E (xent(B onehot(c, {V}), y))\nloss via "
    rng = random.Random(20261223)
    seq = [rng.randrange(V) for _ in range(T + 1)]
    data = {"c": [float(v) for v in seq[:-1]], "y": [float(v) for v in seq[1:]]}
    # off the table and between positions: SEL's onehot truncates toward 0
    for t, (c, y) in {4: (-1.0, 2.0), 9: (1.0, float(V)), 13: (0.5, -0.5),
                      21: (V + 1.0, 0.0), 30: (-0.75, 1.75)}.items():
        data["c"][t], data["y"][t] = c, y

    def learner(via, table, fmt):
        src = derive.derive_sgd(obj + via, ["c", "y"], T, "f")
        head = f"f(c, y) = {table}\n"
        assert src.count(head) == 1
        return src.replace(head, "f(c, y) = pred\n") + (
            f"        pred[t: 0..N] = 0.0 * pred[t-1] + "
            f"top({table}[t-1] onehot(c[t-1], {V}))\n        pred[0] = 0\n"), \
            {"name": "tp_" + table, "function": "f", "streams": ["c", "y"],
             "format": {"width": fmt[0], "fraction": fmt[1]}}

    def same_integers(d, p):
        want = sl.reference_run(d, data)
        q = lambda v: sl._mask(sl._q(v, d.frac), d.width)  # noqa: E731
        for t in range(T):
            at = {("in", s_, 0): q(data[s_][t]) for s_ in "cy"}
            for n, _, b in d.regs:
                at[("reg", n, 0)] = want[n][t - 1] if t else q(b)
            assert schedule.step_ints(p, at) == [want[n][t] for n, _, _ in d.regs], t
        return want

    lanes = {"multipliers": 1, "dividers": 1}
    shown = []
    for via, table, fmt in (("exact", "n", (18, 2)), ("sgd(0.0625)", "B", (18, 10))):
        src, sc = learner(via, table, fmt)
        d = sl.read_design(src, sc)
        p = schedule.plan(d, {**lanes, "tables": [table]})
        schedule.check(p)
        assert p.table == {"name": table, "k": V, "m": V}
        assert p.report()["table_words"] == V * V and len(p.plain()) == 1
        want = same_integers(d, p)
        assert len(set(want["pred"])) > 2 and max(
            want[f"{table}__{e}"][-1] for e in range(V * V)) > 0
        name = sc["name"]
        (out / f"{name}.v").write_text(sl.emit_scheduled(p))
        (out / f"{name}_tb.v").write_text(sl.emit_tb(
            d, {"pred": want["pred"]}, data, T, p.clocks,
            [want[f"{table}__{e}"][-1] for e in range(V * V)]))
        tools.icarus(name, out)
        v = (out / f"{name}.v").read_text()
        if not tools.proof(equiv.prove_scheduled(name, v, p), "proved"):
            return
        shown.append(f"{via.split('(')[0]} {p.clocks}")
        if via != "exact":
            # a row names the next row of the table: the rows are checked
            at = sum(b for n, b in p.layout[:[n for n, _ in p.layout].index("tr")])
            i = next(i for i, r in enumerate(p.rows)
                     if p.decode(r)["tk"] and p.decode(r)["tr"] == 2)
            wrong = dataclasses.replace(p, rows=list(p.rows))
            wrong.rows[i] ^= 1 << at
            bad = equiv.prove_scheduled(name, v, wrong)
            assert bad["status"] == "FAILED" and "does not compute" in bad["verdict"], bad
            continue
        # the counting rule touches one entry: its row is data too
        assert sum(p.decode(r)["tw"] for r in p.rows) == 1
        assert schedule.plan(d, lanes).clocks > 2 * p.clocks
        faults = {
            "a fetch from the next column": ("tq <= tbl[ta];", "tq <= tbl[ta + 5'd1];"),
            "a store to the next row": ("tbl[ta] <= g;", "tbl[ta + 5'd5] <= g;"),
            "a store that also changes a second entry": (
                "    if (u_tw && tv && !rst) tbl[ta] <= g;",
                "    if (u_tw && tv && !rst) tbl[ta] <= g;\n"
                "    if (u_tw && tv && !rst) tbl[ta ^ 5'd1] <= g;"),
            "a store off the table lands": ("if (u_tw && tv && !rst)", "if (u_tw && !rst)"),
            "a read off the table is not 0": ("fv = tv2 ? tq : 18'sd0;", "fv = tq;"),
            "the index is rounded down, not toward zero": (
                "tci = (((g < 18'sd0) ? (g + 18'sd3) : g) >>> 2);", "tci = (g >>> 2);"),
            "the row is not checked": ("&& (thi < 18'sd5)", "&& (thi < 18'sd6)"),
            "the memory does not start at zero": ("tj] = 18'sd0;", "tj] = 18'sd1;"),
            "rst clears nothing but lets a store land": ("tv && !rst)", "tv)")}
        for what, (old, new) in faults.items():
            assert v.count(old) == 1, what
            bad = equiv.prove_scheduled(name, v.replace(old, new), p)
            assert bad["status"] == "FAILED", (what, bad)
        i = next(i for i, r in enumerate(p.rows) if p.decode(r)["tw"])
        at = sum(b for n, b in p.layout[:[n for n, _ in p.layout].index("tw")])
        early = dataclasses.replace(p, rows=list(p.rows))
        early.rows[i] ^= 1 << at
        early.rows[i - 1] ^= 1 << at             # the store, one clock early
        bad = equiv.prove_scheduled(name, v, early)
        assert bad["status"] == "FAILED", bad
        # the memory itself, in simulation: one entry off by one
        tb = (out / f"{name}_tb.v").read_text()
        line = next(x for x in tb.splitlines() if "dut.tbl[7] !==" in x)
        (out / f"{name}_tb.v").write_text(tb.replace(
            line, line.replace("dut.tbl[7] !==", "(dut.tbl[7] + 18'sd1) !==")))
        try:
            tools.icarus(name, out)
        except Exception:
            pass
        else:
            raise SystemExit("a wrong table entry passed the bench")
        (out / f"{name}_tb.v").write_text(tb)

    src, sc = learner("exact", "n", (18, 2))
    upd = next(x for x in src.splitlines() if "n[t: 0..N]" in x)
    plan_ = lambda text, **more: schedule.plan(  # noqa: E731
        sl.read_design(text, sc), {**lanes, "tables": ["n"], **more})
    refused(lambda: plan_(src.replace(upd, upd + f" + (reshape(onehot(y[t-1], {V}), {V}, 1)"
                                            f" * reshape(onehot(y[t-1], {V}), 1, {V}))")),
            "qualifies when every entry", "one column")
    refused(lambda: plan_(src.replace(f"top(n[t-1] onehot(c[t-1], {V}))",
                                      f"top(n[t-1] (onehot(c[t-1], {V}) + onehot(y[t-1], {V})))")),
            "other than as a whole column")
    refused(lambda: plan_(src.replace("n[0] = [[0.0,", "n[0] = [[1.0,")),
            "must start at zero")
    refused(lambda: plan_(src, tables=["n", "pred"]), "one table in the first version")
    refused(lambda: plan_(src, tables=["zz"]), "not a matrix recurrence")
    refused(lambda: plan_(src, tables=[]), "list of recurrence names")
    refused(lambda: schedule._decoder(18, 11, 65), "65 positions does not fit")
    path = out / "tp_n.sel"
    path.write_text(src)
    refused(lambda: sl.build(path, {**sc, "schedule": {**lanes, "tables": ["n"]},
                                    "float_check": {"call": "f(c, y)", "register": "n__3",
                                                    "max_error": 1e-9}}, out, data),
            "is kept in a memory and is not an output")
    print(f"tables: both derived learners keep their table in a memory "
          f"(clocks a step: {', '.join(shown)}), the same integers as the "
          f"registers, proved; {len(faults) + 3} planted faults are caught "
          "and 8 misuses are refused by name")


def schedules(rng, out):
    """Any program on shared units gives the integers of its op graph: by the
    rows alone for every program, and for some as Verilog, in Icarus and by
    proof."""
    extra = [
        "a[t-1] / (b[t-2]*b[t-2] + 0.5)", "0.2 * exp(a[t-1] - z[t-1])",
        "0.1 * (b[t-1] > y[t-1])", "clip(a[t-2], -0.4, 0.4) * z[t-1]",
        "0.1 * max(a[t-1], z[t-1]) / (1 + abs(y[t-1]))",
        "0.2 * sqrt(a[t-1]*a[t-1] + 0.1)"]
    kinds, hardware = set(), []
    for i in range(200):
        body = random_program(rng).split("\n")
        for k in (2, 3):                 # the lines of y and z
            body[k - 1] += "".join(f" + {t}" for t in
                                   rng.sample(extra, rng.randint(0, 2)))
        d = read("\n".join(body), ["a", "b"], *rng.choice([(24, 16), (16, 10),
                                                           (18, 12)]))
        spec = {"multipliers": rng.randint(1, 4), "dividers": rng.randint(1, 3)}
        p = schedule.plan(d, spec)
        schedule.check(p)
        kinds |= {u for u in p.busy}
        T = 8
        data = {s: samples(rng, T, 0) for s in "ab"}
        want = sl.reference_run(d, data)
        q = lambda v: sl._mask(sl._q(v, d.frac), d.width)  # noqa: E731
        ins = {s: [q(v) for v in data[s]] for s in "ab"}
        base = {n: q(b) for n, _, b in d.regs}
        for t in range(T):
            at = {}
            for kind, s, j in p.sources:
                k = t - j
                at[(kind, s, j)] = (
                    (ins[s][k] if k >= 0 else 0) if kind == "in"
                    else want[s][k - 1] if k > 0 else base[s])
            got = schedule.step_ints(p, at)
            assert got == [want[n][t] for n, _, _ in d.regs], (i, t, d.src)
        if i % 20 == 0:
            hardware.append((p, emit_bench(out, f"s{i}", p, want, data, T)))
    assert kinds == {"multipliers", "dividers"}, kinds
    assert sum(p.roots for p, _ in hardware) > 1

    def judge(job):
        p, v = job
        tools.icarus(p.d.name, out)
        return equiv.prove_scheduled(p.d.name, v, p)
    with ThreadPoolExecutor(5) as pool:
        for r in pool.map(judge, hardware):
            tools.proof(r, "proved")
    print(f"schedules: 200 random programs on 1-4 lanes and 1-3 dividers "
          f"equal their op graph; {len(hardware)} of them as Verilog too")

    d = read("f(x) = y\n  where y[t: 0..9] = 0.5*y[t-1] + {}\n"
             "        y[0] = 0\n".format("sin(x[t-1])"), ["x"])
    ok = {"multipliers": 1, "dividers": 1}
    refused(lambda: schedule.plan(d, ok), "no unit for", "sin")
    d = read("f(x) = y\n  where y[t: 0..9] = 0.5*y[t-1] + x[t-1]\n"
             "        y[0] = 0\n", ["x"])
    for bad in (0, -1, 1.5, True, "2"):
        refused(lambda: schedule.plan(d, {**ok, "multipliers": bad}),
                "multipliers is", "whole number")
    refused(lambda: schedule.plan(d, {"multipliers": 1}), "exactly")
    refused(lambda: schedule.plan(d, {**ok, "adders": 1}), "exactly")
    # (600 values were too many when each kept a word for the whole step
    # and the memory held 1,024; words are reused now and it holds 4,096)
    big = sl.read_function(
        "f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + (+[k: 0..4199] exp(x[t-1]*c[k]))\n"
        "        y[0] = 0\n", "f", ["x"],
        {"c": [k / 10000 + 0.0001 for k in range(4200)]}, W, F, "probe")
    refused(lambda: schedule.plan(big, ok), "values at once", "memory holds 4096")
    src = ("N = 3\nf(x) = y\n  where y[t: 0..N] = 0*y[t-1] + 0.5*x[t-1]\n"
           "        y[0] = 0\n")
    x = {"x": [0.1, 0.2, 0.3, 0.0]}
    for other in ({"pipeline": {"stages": 2}}, {"interleave": 2}):
        refused(lambda: build(src, x, out, schedule=ok, **other),
                "schedule and", "cannot be combined")
    build(src, x, out, schedule=ok)
    tools.icarus("probe", out)
    print("schedules: sine, a full memory, bad counts, pipeline and "
          "interleave are refused by name")


def emit_bench(out, name, p, want, data, steps):
    p.d.name = name
    v = sl.emit_scheduled(p)
    (out / f"{name}.v").write_text(v)
    (out / f"{name}_tb.v").write_text(
        sl.emit_tb(p.d, want, data, steps, p.clocks))
    return v


# ----------------------------------------------------------- the arithmetic
def arithmetic(out):
    step = "f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + {}\n        y[0] = 0\n"
    for body in ("(x[t-1] > 0)", "exp(x[t-1])", "sin(x[t-1])"):
        src = step.format(body)
        refused(lambda: read(src, ["x"], 16, 15), "answers 1.0", "Q1.15")
        read(src, ["x"], 16, 14)
    print("1.0 from a comparison, exp or sin is refused where the word "
          "cannot hold it")

    # constants past 32 bits: F = 24, in Icarus
    n = 200
    build("N = 199\n" + step.format("exp(x[t-1])").replace("0..9", "0..N"),
          {"x": np.linspace(-15.9, 0.0, n).round(5).tolist()}, out, 32, 24)
    tools.icarus("probe", out)

    # the log of a softmax weight far below one LSB
    src = ("N = 19\nf(a, b) = y\n  where y[t: 0..N] = 0*y[t-1] + "
           "log(exp(a[t-1]) / (exp(a[t-1]) + exp(b[t-1])))\n"
           "        y[0] = 0\n")
    build(src, {"a": np.linspace(-15.0, -1.0, 20).round(3).tolist(),
                "b": [-0.5] * 19 + [0.0]}, out, 24, 12)
    tools.icarus("probe", out)
    print("the log of a softmax weight holds where the weight rounds to zero")

    src = ("f(x, u) = y\n  where y[t: 0..9] = 0.5*y[t-1] + 0.1*x[t-1]\n"
           "        q[t: 0..9] = 0*q[t-1] + x[t-1] / u[t-1]\n"
           "        y[0] = 0\n        q[0] = 0\n")
    ones = [1.0] * 10
    build(src, {"x": ones, "u": ones}, out)
    refused(lambda: build(src, {"x": ones, "u": ones[:6] + [0.0] + ones[:3]},
                          out), "'q'", "divides by zero at step 6")
    print("a zero divisor is refused in a register the sidecar never names")

    bad_clip = ("f(x) = y\n  where y[t: 0..9] = 0*y[t-1] + "
                "clip(x[t-1], 0.5, -0.5)\n        y[0] = 0\n")
    refused(lambda: read(bad_clip, ["x"]), "clip", "lower bound exceeds")
    prim_src = (
        "N = 19\n"
        "f(a, b) = y\n"
        "  where y[t: 0..N] = 0.25*y[t-1] + clip(a[t-1], -0.4, 0.4)"
        " + 0.2*min(a[t-1], b[t-1]) - 0.15*max(a[t-1], b[t-1])"
        " + 0.1*abs(b[t-1])\n"
        "        y[0] = 0\n"
    )
    xs_a = np.linspace(-0.9, 0.9, 20).round(4).tolist()
    xs_b = np.linspace(0.8, -0.8, 20).round(4).tolist()
    build(prim_src, {"a": xs_a, "b": xs_b}, out)
    tools.icarus("probe", out)
    print("clip, min, max and abs match SEL and Icarus; reversed clip bounds "
          "refuse by name")


# ------------------------------------------------- the program's own names
def own_names(out):
    for fn in ("sqrt", "mean", "norm", "sin", "exp", "relu", "abs", "min",
               "max", "clip"):
        args = ("x[t-1], -0.5, 0.5" if fn == "clip"
                else "x[t-1], 0.25" if fn in ("min", "max")
                else "x[t-1]")
        params = ("a, b, c" if fn == "clip"
                  else "a, b" if fn in ("min", "max")
                  else "a")
        src = (f"{fn}({params}) = 2*a\nf(x) = y\n  where y[t: 0..9] = "
               f"0*y[t-1] + x[t-1] + {fn}({args})\n        y[0] = 0\n")
        refused(lambda: read(src, ["x"]), f"'{fn}'", "itself")
    # in a map the program's helper is inlined, and SEL agrees
    path = out / "own.sel"
    path.write_text("exp(a) = 2*a\nf(xs) = y\n"
                    "  where y[i] = exp(xs[i]) + exp(0.25)\n")
    sl.build(path, {"name": "own", "function": "f",
                    "map": {"input": "xs", "length": 3},
                    "streams": [{"name": "xs", "size": 3}],
                    "format": {"width": W, "fraction": F},
                    "float_check": {"call": "f(xs)", "max_error": 1e-3}},
             out, {"xs": [[0.5, -0.5, 1.0], [0.1, 0.2, 0.3]]})
    print("a program's own sqrt, mean, norm, sin, exp, relu, abs, min, max "
          "or clip is never taken for the builtin")


# ------------------------------------------------------ derived gradients
def program_constants(out):
    """A constant the program defines at its top level is read from the
    program: the sidecar need not repeat it (field notes, 2026-12-22). One
    the sidecar does give replaces the program's, and the report says which.
    A derived file carries the constants it was derived with."""
    rng = random.Random(2)
    xs = samples(rng, 100, 0)
    ys = [round(0.5 * v, 4) for v in xs]
    src = derive.derive_sgd("fit = @[w: R] E ((w * x - y)^2 + lam * w^2)\n"
                            "fit via sgd(0.05)", ["x", "y"], 100, "learn",
                            constants={"lam": 0.25})
    assert "\nlam = 0.25\n" in src, src
    path = out / "ridge.sel"
    path.write_text(src)

    def go(**more):
        return sl.build(path, {"name": "ridge", "function": "learn",
                               "streams": ["x", "y"],
                               "format": {"width": 18, "fraction": 12},
                               "float_check": {"call": "learn(x, y)",
                                               "register": "w",
                                               "max_error": 0.01}, **more},
                        out, {"x": xs, "y": ys})

    def descent(lam):
        w = 0.0
        for xv, yv in zip(xs[:-1], ys[:-1]):
            w -= 0.05 * (2 * (w * xv - yv) * xv + 2 * lam * w)
        return w

    def last(consts):
        d = sl.read_design(src, {"name": "ridge", "function": "learn",
                                 "streams": ["x", "y"], "constants": consts,
                                 "format": {"width": 18, "fraction": 12}})
        return sl.reference_run(d, {"x": xs, "y": ys})["w"][-2] / 4096

    bare = go()
    assert bare["replaced_definitions"] == {}, bare
    assert abs(last({}) - descent(0.25)) < 0.01
    same = go(constants={"lam": 0.25})
    assert same["max_error_vs_sel"] == bare["max_error_vs_sel"]
    other = go(constants={"lam": 0.0})
    assert other["replaced_definitions"] == {"lam": 0.25}, other
    assert abs(last({"lam": 0.0}) - descent(0.0)) < 0.01
    assert abs(descent(0.0) - descent(0.25)) > 0.05
    print("a constant the program defines needs no sidecar entry; one the "
          "sidecar gives replaces it, and the report names it")


def gradients():
    """The derived step against a difference quotient of the objective,
    which SEL evaluates from the selection's own text."""
    at = {"w": 0.7, "v": [0.3, -0.4], "x": [0.5, 0.25], "x0": -0.6,
          "yt": 0.2}
    for obj in ("(w * x0 - yt)^2 + 0.1 * w^2",
                "(w * x0 - yt)^2\n  + 0.5 * relu(w)\n  - 0.25 * relu(w * x0)",
                "(w x0 - yt)^2 + 0.5 w",
                "(v . x + w - yt)^2 + 0.1 * w^2",
                "(w * (v . x) - yt)^2",
                # quotients: by a constant, by the unknown, the unknown on
                # both sides, and a rational fit (field notes, 2026-12-22)
                "(w / x0 - yt)^2",
                "(x0 / (2 + w) - yt)^2",
                "((w * x0 + 1) / (2 + w^2) - yt)^2",
                "((v . x) / (1.5 + w) - yt)^2 + 0.1 * w / (1 + w^2)",
                "(v / (1.5 + x)) . x - yt * w"):
        names = ["w"] + (["v"] if "v" in obj else [])
        decl = ", ".join("v: [2]" if n == "v" else "w: R" for n in names)
        src = derive.derive_sgd(
            f"loss = @[{decl}] E ({obj})\nloss via sgd(0.5)",
            ["x", "x0", "yt"], 3, "f", init={n: at[n] for n in names})
        flat = " ".join(obj.split())

        def loss(**kw):
            p = sl.sel.Program(f"val = {flat}", data={**at, **kw})
            return float(p.eval("val"))
        for n in names:
            # the step under test, read back out of the emitted program
            p = sl.sel.Program(src.replace(") = w\n", f") = {n}\n"),
                               data={k: [at[k]] * 3 for k in
                                     ("x", "x0", "yt")})
            got = np.ravel(np.asarray(p.eval("f(x, x0, yt)"))[1])
            here = np.ravel(at[n]).astype(float)
            for e in range(len(here)):
                h = np.zeros(len(here))
                h[e] = 1e-5
                up, dn = ((here + s * h).tolist() for s in (1, -1))
                if np.ndim(at[n]) == 0:
                    up, dn = up[0], dn[0]
                want = (loss(**{n: up}) - loss(**{n: dn})) / 2e-5
                slope = (here[e] - got[e]) / 0.5
                assert abs(slope - want) < 1e-6, (obj, n, e, slope, want)

    # symmetric quadratic form u . (P u) + box projection via pgd
    P2 = [[2.0, -0.5], [-0.5, 1.5]]
    u0 = [0.25, -0.3]
    q0 = [1.8, -1.7]
    src_pgd = derive.derive_sgd(
        "ctrl = @[u: [2]] E (0.5 * (u . (P u)) + q . u) "
        "st u >= -0.5, u <= 0.5\nctrl via pgd(0.25)",
        ["q"], 3, "f", init={"u": u0}, constants={"P": P2})
    p_pgd = sl.sel.Program(src_pgd, data={"q": [q0] * 3})
    got_pgd = np.asarray(p_pgd.eval("f(q)"))[1]
    want_pgd = np.clip(np.array(u0) - 0.25 * (np.array(P2) @ u0 + q0),
                       -0.5, 0.5)
    assert np.max(np.abs(got_pgd - want_pgd)) < 1e-12, (got_pgd, want_pgd)

    # separable QP + equality + two-sided capacity limit via dual_ascent
    da_consts = {
        "c2": [1.0, 2.0],
        "c1": [1.0, 2.0],
        "pmax": [1.0, 1.0],
        "ones": [1.0, 1.0],
        "D0": 1.2,
        "Hm": [[1.0, -0.5]],
        "fmax": [0.4],
    }
    src_da = derive.derive_sgd(
        "opf = @[g: [2]] E (c2 . (g^2) + c1 . g) "
        "st g >= 0.0, g <= pmax, g . ones = D0 + dload, abs(Hm g) <= fmax\n"
        "opf via dual_ascent(0.5, 0.5) cap 20.0",
        ["dload"], 201, "f", constants=da_consts)
    p_da = sl.sel.Program(src_da, data={"dload": [0.0] * 201})
    lam_da = float(np.asarray(p_da.eval("f(dload)"))[-1])
    # Exact KKT optimum: g1 - 0.5*g2 = 0.4 and g1 + g2 = 1.2 => g* = [2/3, 8/15]
    # Stationary: mc1 = 7/3 = lam - mu, mc2 = 62/15 = lam + 0.5*mu => lam* = 53/15
    assert abs(lam_da - (53.0 / 15.0)) < 1e-6, lam_da

    def d(text):
        return lambda: derive.derive_sgd(text, ["x0", "yt"], 4, "f")
    head, via = "loss = @[w: R] E ((w * x0 - yt)^2{})\n", "loss via sgd(0.1)"
    refused(lambda: derive.derive_sgd(
        "loss = @[v: [2], w: R] E (((v / (1.5 + w)) . x - yt)^2)\nloss via sgd(0.1)",
        ["x", "yt"], 4, "f"), "divides a vector by a number that holds an unknown")
    for term in (" + abs(w)", " + 0.1*exp(w)", "\n  + sin(w * x0)",
                 " + [1, w] . [1, 2]"):
        refused(d(head.format(term) + via), "mentions an unknown")
    refused(d(head.format("") + via + " batch 8"), "batch")
    refused(d(head.format("").rstrip() + " st w >= 0\n" + via), "constraints")
    refused(d(head.format("") + "k = 3\n" + via), "k = 3")
    refused(d("loss = @[w: [2]] E (w^2)\n" + via), "vector")
    refused(d(head.format("") + via + " start w: [1, 2]"), "shape")
    assert "w[0] = 3.0" in d(head.format("") + via + " start w: 3.0")()

    # cross-entropy over a table: the slope in the logits is
    # softmax - onehot, laid on the column the previous letter picks
    rng = np.random.default_rng(20261222)
    xe = "loss = @[B: [4, 4]] E (xent(B onehot(c, 4), y))\nloss via sgd(0.5)"
    for _ in range(3):
        B0, c, y = rng.normal(0, 1, (4, 4)), float(rng.integers(4)), float(rng.integers(4))
        src = derive.derive_sgd(xe, ["c", "y"], 3, "f", init={"B": B0.tolist()})
        got = np.asarray(sl.sel.Program(src, data={"c": [c] * 3, "y": [y] * 3})
                         .eval("f(c, y)"))[1]

        def xloss(B):
            return float(sl.sel.Program("val = xent(B onehot(c, 4), y)",
                                        data={"B": B, "c": c, "y": y}).eval("val"))
        for i in range(4):
            for j in range(4):
                h = np.zeros((4, 4))
                h[i, j] = 1e-5
                want = (xloss(B0 + h) - xloss(B0 - h)) / 2e-5
                assert abs((B0 - got)[i, j] / 0.5 - want) < 1e-6, (i, j)
    refused(lambda: derive.derive_sgd(
        "loss = @[B: [4, 4], w: R] E (xent(B onehot(c, 4), w))\nloss via sgd(0.5)",
        ["c"], 3, "f"), "label of xent")
    refused(lambda: derive.derive_sgd(
        "loss = @[v: [4]] E (xent(v, y))\nloss via sgd(0.5)", ["y"], 3, "f"),
        "logits of xent")

    # via exact: the counts it derives are the counts, and B = log n is
    # where the summed gradient vanishes -- measured with the step above
    V, T = 3, 240
    seq = rng.integers(0, V, T + 1)
    cs, ys = [float(v) for v in seq[:-1]], [float(v) for v in seq[1:]]
    ex = f"loss = @[B: [{V}, {V}]] E (xent(B onehot(c, {V}), y))\nloss via "
    src = derive.derive_sgd(ex + "exact", ["c", "y"], T + 1, "f")
    n = np.asarray(sl.sel.Program(src, data={"c": cs + [0.0], "y": ys + [0.0]})
                   .eval("f(c, y)"))[T]
    want = np.zeros((V, V))
    for c, y in zip(seq[:-1], seq[1:]):
        want[y, c] += 1
    assert (n == want).all() and n.min() > 0, n
    total = np.zeros((V, V))
    for j in range(V):
        for i in range(V):
            one = derive.derive_sgd(ex + "sgd(1.0)", ["c", "y"], 3, "f",
                                    init={"B": np.log(n).tolist()})
            after = np.asarray(sl.sel.Program(
                one, data={"c": [float(j)] * 3, "y": [float(i)] * 3}).eval("f(c, y)"))[1]
            total += n[i, j] * (np.log(n) - after)
    assert np.abs(total).max() < 1e-9 * T, np.abs(total).max()
    off = np.log(n) + np.eye(V) * 0.05           # not the minimiser: must show
    one = derive.derive_sgd(ex + "sgd(1.0)", ["c", "y"], 3, "f", init={"B": off.tolist()})
    moved = np.asarray(sl.sel.Program(one, data={"c": [0.0] * 3, "y": [0.0] * 3})
                       .eval("f(c, y)"))[1]
    assert np.abs(off - moved).max() > 1e-3
    refused(lambda: derive.derive_sgd(
        "loss = @[w: R] E ((w * x0 - yt)^2)\nloss via exact", ["x0", "yt"], 3, "f"),
        "no closed form")
    refused(lambda: derive.derive_sgd(ex + "exact", ["c", "y"], 3, "f",
                                      init={"B": np.zeros((V, V)).tolist()}), "no start")

    # an output: the derived machine returns a number worked out from its
    # state, here the letter its table ranks highest after c
    data = {"c": cs + [0.0], "y": ys + [0.0]}
    pick = ("pred", f"top(B onehot(c, {V}))")
    for solver in ("exact", "sgd(0.5)"):
        state = np.asarray(sl.sel.Program(
            derive.derive_sgd(ex + solver, ["c", "y"], T + 1, "f"),
            data=data).eval("f(c, y)"))
        pred = np.asarray(sl.sel.Program(
            derive.derive_sgd(ex + solver, ["c", "y"], T + 1, "f", output=pick),
            data=data).eval("f(c, y)"))
        want = [int(np.argmax(state[t - 1][:, int(cs[t - 1])])) for t in range(1, T + 1)]
        assert pred[1:].astype(int).tolist() == want, solver
        assert len(set(want)) > 1
    refused(lambda: derive.derive_sgd(ex + "exact", ["c", "y"], 3, "f",
                                      output=("pred", f"B onehot(c, {V})")),
            "only up to a constant per column")
    refused(lambda: derive.derive_sgd(ex + "exact", ["c", "y"], 3, "f",
                                      output=("c", f"top(B onehot(c, {V}))")),
            "already in use")
    refused(lambda: derive.derive_sgd(ex + "sgd(0.5)", ["c", "y"], 3, "f",
                                      output=("pred", "top(B onehot(c,")),
            "cannot read the output")
    print("derived steps match SEL's objective by difference quotient; an "
          "output is read from the state of the step before; what "
          "the deriver has no rule for is refused, not dropped")


# -------------------------------------- complete primitives, proofs & AD
def plain_objectives(out):
    """An objective that reads no stream has nothing to average over, and
    may be written without `E (...)`: Rosenbrock's valley, descended on the
    chip with no input but the clock (field notes, 2026-12-22)."""
    plain = "rosen = @[x: R, y: R] (1 - x)^2 + 10 (y - x^2)^2\nrosen via sgd(0.005)"
    meant = plain.replace("] (1 - x)^2 + 10 (y - x^2)^2", "] E ((1 - x)^2 + 10 (y - x^2)^2)")
    src = derive.derive_sgd(plain, [], 400, "descend")
    assert src == derive.derive_sgd(meant, [], 400, "descend")
    path = out / "rosen.sel"
    path.write_text(src)
    rep = sl.build(path, {"name": "rosen", "function": "descend", "streams": [],
                          "steps": 400, "format": {"width": 24, "fraction": 16},
                          "float_check": {"call": "descend()", "register": "x",
                                          "max_error": 0.01}}, out, {})
    assert rep["registers"] == ["x", "y"] and rep["steps"] == 400, rep
    tools.icarus("rosen", out)
    # the same descent, written out here
    x = y = 0.0
    for _ in range(400):
        gx = -2 * (1 - x) - 40 * x * (y - x * x)
        gy = 20 * (y - x * x)
        x, y = x - 0.005 * gx, y - 0.005 * gy
    d = sl.read_function(src, "descend", [], {}, 24, 16, "rosen")
    got = sl.reference_run(d, {}, 400)
    ex, ey = got["x"][-1] / 65536 - x, got["y"][-1] / 65536 - y
    assert 0.3 < x < 1 and abs(ex) < 0.01 and abs(ey) < 0.01, (x, y, ex, ey)
    refused(lambda: derive.derive_sgd("f = @[w: R] (w * x - 1)^2\nf via sgd(0.1)",
                                      ["x"], 50, "g"),
            "'f' has no `E (...)`", "reads no stream")
    print(f"an objective with no stream: derived without E, built with no "
          f"input, and after 400 clocks within {max(abs(ex), abs(ey)):.1g} "
          f"of the descent written out ({x:.3f}, {y:.3f})")


def several_unknowns(out):
    """A selection with several unknowns, each one number, derives to a
    function that returns them all: calling it from SEL gives every
    trajectory, and the build is checked against SEL on whichever register
    the sidecar names (field notes, 2026-12-22). With a vector among them
    the function returns the first, as before."""
    import sel
    sel_text = ("fit = @[w: R, b: R] E ((w * x + b - y)^2)\n"
                "fit via sgd(0.05)")
    src = derive.derive_sgd(sel_text, ["x", "y"], 300, "learn")
    assert "\nlearn(x, y) = [w, b]\n" in src, src
    rng = random.Random(4)
    xs = samples(rng, 300, 0)
    ys = [round(0.75 * v - 0.4 + rng.uniform(-0.01, 0.01), 4) for v in xs]
    w = b = 0.0
    ws, bs = [], []
    for xv, yv in zip(xs, ys):
        r = w * xv + b - yv
        w, b = w - 0.1 * r * xv, b - 0.1 * r
        ws.append(w)
        bs.append(b)
    assert abs(w - 0.75) < 0.05 and abs(b + 0.4) < 0.05, (w, b)
    path = out / "line.sel"
    path.write_text(src)
    ans = np.asarray(sel.Program(src, data={"x": xs, "y": ys}).eval("learn(x, y)"),
                     dtype=float)
    assert ans.shape == (2, 300)
    assert float(np.max(np.abs(ans[0][1:] - ws[:-1]))) < 1e-9
    assert float(np.max(np.abs(ans[1][1:] - bs[:-1]))) < 1e-9
    errs = {}
    for reg in ("w", "b"):
        rep = sl.build(path, {"name": "line", "function": "learn",
                              "streams": ["x", "y"],
                              "format": {"width": 24, "fraction": 16},
                              "float_check": {"call": "learn(x, y)",
                                              "register": reg,
                                              "max_error": 0.005}},
                       out, {"x": xs, "y": ys})
        errs[reg] = rep["max_error_vs_sel"]
        assert 0 < errs[reg] < 0.005 and rep["registers"] == ["w", "b"], rep
    tools.icarus("line", out)
    assert errs["w"] != errs["b"]
    mixed = derive.derive_sgd("fit = @[v: [2], b: R] E ((v . x + b - y)^2)\n"
                              "fit via sgd(0.05)", ["x", "y"], 50, "learn")
    assert "\nlearn(x, y) = v\n" in mixed, mixed
    one = derive.derive_sgd("fit = @[w: R] E ((w * x - y)^2)\nfit via sgd(0.05)",
                            ["x", "y"], 50, "learn")
    assert "\nlearn(x, y) = w\n" in one, one
    print(f"several unknowns: a slope and an intercept are both returned, "
          f"both are the descent written out, and the build holds each "
          f"within {max(errs.values()):.1g} of SEL")


def xent_real_vector(out):
    """`xent(B x, y)` with x a stream of real vectors, not a one-hot of a
    letter: a three-class classifier of points in the plane, learned on the
    chip (field notes, 2026-12-22). The derived step is the descent written
    out here, softmax less the label's one-hot, times the point."""
    import sel
    rng = random.Random(1)
    n = 200
    centres = [(0.6, 0.0), (-0.4, 0.5), (-0.4, -0.5)]
    pts, lab = [], []
    for _ in range(n):
        c = rng.randrange(3)
        pts.append([round(centres[c][0] + rng.uniform(-0.2, 0.2), 4),
                    round(centres[c][1] + rng.uniform(-0.2, 0.2), 4)])
        lab.append(c)
    src = derive.derive_sgd("loss = @[B: [3, 2]] E (xent(B x, y))\n"
                            "loss via sgd(0.5)", ["x", "y"], n, "learn")
    B = np.zeros((3, 2))
    hist = []
    for x, y in zip(pts, lab):
        z = B @ np.array(x)
        p_ = np.exp(z - z.max())
        p_ /= p_.sum()
        p_[y] -= 1
        B = B - 0.5 * np.outer(p_, x)
        hist.append(B.copy())
    hist = np.array(hist)
    ans = np.asarray(sel.Program(src, data={"x": pts, "y": lab})
                     .eval("learn(x, y)"), dtype=float)
    assert ans.shape == (n, 3, 2)
    assert float(np.max(np.abs(ans[1:] - hist[:-1]))) < 1e-9
    path = out / "classes.sel"
    path.write_text(src)
    rep = sl.build(path, {"name": "classes", "function": "learn",
                          "streams": [{"name": "x", "size": 2}, "y"],
                          "format": {"width": 24, "fraction": 16},
                          "float_check": {"call": "learn(x, y)",
                                          "register": "B__0",
                                          "max_error": 0.005}},
                   out, {"x": pts, "y": lab})
    assert 0 < rep["max_error_vs_sel"] < 0.005, rep
    tools.icarus("classes", out)
    d = sl.read_function(src, "learn", [{"name": "x", "size": 2}, "y"], {},
                         24, 16, "classes")
    got = sl.reference_run(d, sl._flatten_streams(
        [{"name": "x", "size": 2}, "y"], {"x": pts, "y": lab}))
    Bq = np.array([got[f"B__{i}"][-1] for i in range(6)]).reshape(3, 2) / 65536
    assert float(np.max(np.abs(Bq - hist[-1]))) < 0.005
    right = sum(int(np.argmax(Bq @ np.array(x))) == y for x, y in zip(pts, lab))
    assert right == n, right
    print(f"xent on a real vector: the derived step is the descent written "
          f"out, the build holds it within {rep['max_error_vs_sel']:.1g}, "
          f"and the weights on the chip place all {n} points")


def complete_primitives_and_ad(out):
    from sel2rtl import equiv, formal

    # 1. Full math & comparison battery vs SEL & Icarus (with planted bugs)
    math_src = (
        "N = 23\n"
        "f(a, b) = y\n"
        "  where y[t: 0..N] = 0.1 * y[t-1]\n"
        "                   + 0.15 * log(abs(a[t-1]) + 0.25) + 0.1 * exp(0.8 * a[t-1])\n"
        "                   + 0.2 * tanh(a[t-1]) + 0.2 * sigmoid(b[t-1])\n"
        "                   + 0.1 * softplus(a[t-1]) + 0.1 * cos(b[t-1])\n"
        "                   + 0.1 * atan2(a[t-1], abs(a[t-1]) + 0.25) + 0.1 * erf(b[t-1])\n"
        "                   + 0.1 * ((abs(a[t-1]) + 0.25) ^ (-1 / 2)) + 0.05 * sign(a[t-1])\n"
        "                   + 0.1 * select(a[t-1] > 0, log(abs(a[t-1]) + 0.25), -0.5)\n"
        "        y[0] = 0\n"
    )
    xs_a = np.linspace(-1.8, 1.8, 24).round(4).tolist()
    xs_b = np.linspace(1.6, -1.6, 24).round(4).tolist()
    build(math_src, {"a": xs_a, "b": xs_b}, out, w=24, f=16, bound=0.005,
          full_exp=True)
    tools.icarus("probe", out)
    vtxt = (out / "probe.v").read_text()
    assert "llut[" in vtxt and "EXPINVLN2" in vtxt
    tools.planted("probe", out, "wire signed [23:0] n_y = ",
                  "wire signed [23:0] n_y = 24'sd1 + ")

    # Unguarded non-positive log refuses by name; select short-circuits safely
    bad_log = ("f(x) = y\n  where y[t: 0..3] = 0*y[t-1] + log(x[t-1])\n"
               "        y[0] = 0\n")
    refused(lambda: build(bad_log, {"x": [1.0, 0.5, 0.0, 1.0]}, out),
            "log", "non-positive", "step 2")
    safe_log = ("f(x) = y\n  where y[t: 0..3] = 0*y[t-1] + "
                "select(x[t-1] > 0, log(x[t-1]), -1.0)\n        y[0] = 0\n")
    build(safe_log, {"x": [1.0, -0.5, 0.0, 2.0]}, out)
    tools.icarus("probe", out)

    # 2. zgate + floor + comparisons: bit-exact AND yosys/z3 proved AND formal proved
    zf_src = (
        "N = 15\n"
        "f(x, u) = y\n"
        "  where y[t: 0..N] = 0.25 * y[t-1] + floor(x[t-1])\n"
        "                   + select(x[t-1] >= u[t-1], 0.5, -0.25)\n"
        "                   + 0.125 * ((x[t-1] != u[t-1]) * 1.0)\n"
        "        y[0] = 0\n"
    )
    zf_path = out / "zf.sel"
    zf_path.write_text(zf_src)
    zf_sc = {
        "name": "zf_prove", "function": "f", "streams": ["x", "u"],
        "constants": {}, "format": {"width": 16, "fraction": 10},
        "float_check": {"call": "f(x, u)", "register": "y", "max_error": 0.005},
        "formal": {"bounds": {"x": [-2.0, 2.0], "u": [-2.0, 2.0]}},
    }
    sl.build(zf_path, zf_sc, out, {
        "x": np.linspace(-1.7, 1.9, 16).round(3).tolist(),
        "u": np.linspace(1.5, -1.5, 16).round(3).tolist(),
    })
    tools.icarus("zf_prove", out)
    d_zf = sl.read_function(zf_src, "f", ["x", "u"], {}, 16, 10, "zf_prove")
    eq_rep = equiv.prove_emitter("zf_prove", (out / "zf_prove.v").read_text(), d_zf)
    if tools.proof(eq_rep, "proved"):
        pass
    fm_rep = formal.prove(zf_path, zf_sc, {})
    assert fm_rep["status"] == "proved", fm_rep
    tools.planted("zf_prove", out, "{10{1'b0}}};", "{9'd0, 1'b1}};")
    v_zf = (out / "zf_prove.v").read_text()
    # the last gate: 0.5 let into the first one's -0.25 would change no bit of it
    zg_ln = [ln for ln in v_zf.splitlines() if re.match(r"  wire .*zg_\w+ = \(", ln)][-1]
    tools.planted("zf_prove", out, zg_ln, re.sub(r": (\d+'s?d)0;$", r": \g<1>1;", zg_ln))

    # Formal proof on positive-domain log vs non-positive-domain log refusal
    lg_path = out / "lg_f.sel"
    lg_path.write_text("f(x) = y\n  where y[t: 0..5] = 0.25*y[t-1] + 0.25*log(x[t-1])\n        y[0] = 0\n")
    lg_ok = formal.prove(lg_path, {
        "name": "lg_ok", "function": "f", "streams": ["x"], "constants": {},
        "format": {"width": 16, "fraction": 10},
        "formal": {"bounds": {"x": [0.5, 4.0]}},
    }, {})
    assert lg_ok["status"] == "proved", lg_ok
    lg_bad = formal.prove(lg_path, {
        "name": "lg_bad", "function": "f", "streams": ["x"], "constants": {},
        "format": {"width": 16, "fraction": 10},
        "formal": {"bounds": {"x": [0.0, 4.0]}},
    }, {})
    assert lg_bad["status"] == "unprovable" and "log's argument" in lg_bad["why"], lg_bad

    # 3. Exact Op-DAG AD ('[x], vector gradient, 2nd-order lap, u'', sg) + tensors
    ad_src = (
        "g(p) = '[p] ((1.0 - p[0])^2 + 2.5 * (p[1] - p[0]^2)^2 + 0.2 * (p[0] - sg(p[0]))^2)\n"
        "u(s) = sin(s) + 0.25 * s^3\n"
        "h(x, y) = exp(-0.5 * (x^2 + y^2))\n"
        "f(xs) = out\n"
        "  where out[i] = concat(g(xs[i]), [u''(xs[i, 0]), lap(h)(xs[i, 0], xs[i, 1]), "
        "logsumexp(sort(xs[i])), top(xs[i])])\n"
    )
    ad_path = out / "ad_map.sel"
    ad_path.write_text(ad_src)
    rng_ad = np.random.default_rng(77)
    ad_xs = rng_ad.uniform(-0.9, 0.9, (4, 3 * 2)).round(4).tolist()
    sl.build(ad_path, {
        "name": "ad_map", "function": "f",
        "map": {"input": "xs", "length": 3, "dim": 2},
        "streams": [{"name": "xs", "size": 6}],
        "format": {"width": 24, "fraction": 16},
        "float_check": {"call": "f(xs)", "max_error": 0.008},
    }, out, {"xs": ad_xs})
    tools.icarus("ad_map", out)
    print("log, full-domain exp, select/zgate, floor, trig/hyperbolic, atan2, "
          "erf, sort/top/logsumexp, and exact Op-DAG AD match SEL, Icarus, "
          "z3, and yosys")




def check_milestone2_constructs():
    """Milestone 2: stateless recurrence readout + _t counter, positional map
    recurrence, top-level coupled AD recurrence, solved 1D/2D Chebyshev
    witnesses with prelude derivatives, and solved Module pipelines."""
    import subprocess
    ex_root = pathlib.Path(sl.sel.__file__).resolve().parent.parent.parent / "examples" / "files"
    rng = np.random.default_rng(19)

    def _icarus(td, nm):
        vvp = td / f"{nm}.vvp"
        subprocess.run(["iverilog", "-g2005-sv", "-o", str(vvp),
                        str(td / f"{nm}.v"), str(td / f"{nm}_tb.v")], check=True)
        out = subprocess.run(["vvp", str(vvp)], capture_output=True, text=True, check=True).stdout
        assert "RTL OK:" in out, out

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)

        # 1. pll/pll.sel :: e(kp, ki) readout err[t] + _t counter + th[t] timefn
        rep = sl.build(ex_root / "pll/pll.sel", {
            "name": "m2_pll", "function": "e",
            "constants": {"T": 24, "kp": 0.3, "ki": 0.03},
            "streams": ["nz"],
            "format": {"width": 28, "fraction": 16},
            "float_check": {"call": "e(0.3, 0.03)", "register": "err", "max_error": 0.01},
        }, td, {"nz": rng.normal(0, 0.04, 24).round(4).tolist()})
        _icarus(td, "m2_pll")
        assert rep["max_error_vs_sel"] < 0.01

        # 2. Positional map recurrence (RNN) + rosetta.sel :: head(d)
        rnn_p = td / "m2_rnn.sel"
        rnn_p.write_text(
            "rnn(n, h) ? Wh[h, h], Wx[h, n] = \\xs. s\n"
            "  where s[t] = tanh(Wh s[t-1] + Wx xs[t]), s[0] = zeros(h)\n"
        )
        rep = sl.build(rnn_p, {
            "name": "m2_rnn", "function": "rnn",
            "map": {"length": 4, "dim": 3},
            "constants": {"n": 3, "h": 2,
                          "Wh": [[0.2, -0.1], [0.15, 0.25]],
                          "Wx": [[0.3, -0.2, 0.1], [-0.1, 0.25, 0.2]]},
            "streams": [{"name": "xs", "size": 12}],
            "format": {"width": 24, "fraction": 16},
            "float_check": {"call": "rnn(xs)", "max_error": 0.005},
        }, td, {"xs": rng.uniform(-0.5, 0.5, (2, 12)).round(4).tolist()})
        _icarus(td, "m2_rnn")

        rep = sl.build(ex_root / "rosetta.sel", {
            "name": "m2_head", "function": "head",
            "map": {"length": 4, "dim": 4, "input": "X"},
            "constants": {"d": 4,
                          "Wq": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist(),
                          "Wk": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist(),
                          "Wv": rng.uniform(-0.4, 0.4, (4, 4)).round(4).tolist()},
            "streams": [{"name": "X", "size": 16}],
            "format": {"width": 24, "fraction": 16},
            "float_check": {"call": "head(X)", "max_error": 0.005},
        }, td, {"X": rng.uniform(-0.5, 0.5, (2, 16)).round(4).tolist()})
        _icarus(td, "m2_head")

        # 3. optimizers/optimizers.sel :: xm top-level coupled recurrence with AD
        rep = sl.build(ex_root / "optimizers/optimizers.sel", {
            "name": "m2_opt", "function": "xm",
            "constants": {}, "streams": [], "steps": 10,
            "format": {"width": 44, "fraction": 24},
            "float_check": {"call": "xm", "register": "xm__0", "max_error": 0.05},
        }, td, {})
        _icarus(td, "m2_opt")

        # 4. curves/catenary.sel 1D Chebyshev BVP + allencahn.sel 2D Chebyshev PDE
        rep = sl.build(ex_root / "curves/catenary.sel", {
            "name": "m2_cat",
            "solve": {"target": "energy", "via": "lbfgs(20) disc v: cheb(8) quad 16",
                      "bind": "*", "allow_partial": True},
            "eval": {"expr": "[v(xp), v'(xp)]", "output": "y"},
            "streams": ["xp"],
            "format": {"width": 28, "fraction": 16},
            "float_check": {"call": "[v(xp), v'(xp)]", "max_error": 0.005},
        }, td, {"xp": [0.2, 0.5, 0.8]})
        _icarus(td, "m2_cat")

        rep = sl.build(ex_root / "allencahn/allencahn.sel", {
            "name": "m2_ac",
            "solve": {"target": "ac", "via": "lbfgs(15) disc v: cheb(5, 5) quad 6",
                      "bind": "*", "allow_partial": True},
            "eval": {"expr": "[v(xp, yp), dx(v)(xp, yp)]", "output": "y"},
            "streams": ["xp", "yp"],
            "format": {"width": 28, "fraction": 16},
            "float_check": {"call": "[v(xp, yp), dx(v)(xp, yp)]", "max_error": 0.005},
        }, td, {"xp": [-0.5, 0.3], "yp": [0.4, -0.2]})
        _icarus(td, "m2_ac")

        # 5. Solved Module pipeline (lin >> res >> lin) + flat >> lin
        mod_p = td / "m2_pipe.sel"
        mod_p.write_text(
            "Dtr = data(Xin, Yt)\n"
            "lin(n, m) ? W[m, n], b[m] = \\x. W x + b\n"
            "res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \\x. x + W2 relu(W1 x + b1) + b2\n"
            "net = flat >> lin(4, 6) >> res(6) >> lin(6, 2)\n"
            "fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2)\n"
            "fit via adam(0.02, 10) batch 8\n"
        )
        xin = rng.normal(0, 0.5, (16, 2, 2)).round(4).tolist()
        yt = rng.normal(0, 0.5, (16, 2)).round(4).tolist()
        rep = sl.build(mod_p, {
            "name": "m2_pipe",
            "solve": {"target": "fit", "data": ["Xin", "Yt"], "bind": "*", "allow_partial": True},
            "eval": {"expr": "net(xt)", "output": "y"},
            "streams": [{"name": "xt", "size": [2, 2]}],
            "format": {"width": 28, "fraction": 16},
            "float_check": {"call": "net(xt)", "max_error": 0.005},
        }, td, {"Xin": xin, "Yt": yt,
                "xt": rng.uniform(-0.5, 0.5, (3, 2, 2)).round(4).tolist()})
        _icarus(td, "m2_pipe")
    print("milestone 2 constructs OK (PLL readout, map RNN, Rosetta head, coupled AD recurrence, 1D/2D Chebyshev witnesses, solved Module pipeline)")


def scopes_and_slopes(out):
    """The nearest definition of a name is the one meant; a function smooth at
    0 has its slope there; and exp fills the word, in the proof as built."""
    def run(src, xs, w=16, f=10, **kw):
        d = sl.read_function(src, "f", ["x"], {}, w, f, "probe", **kw)
        got = sl.reference_run(d, {"x": list(xs)})
        return {k: [v / (1 << f) for v in vs] for k, vs in got.items()}

    body = ("f(x) = y\n  where y[0] = 0\n        z[0] = 0\n"
            "        y[t] = 0.5*y[t-1] + x[t-1] + 0*z[t-1]\n"
            "        z[t] = {} + 0*z[t-1]\n")
    xs = [1.0, 0.5, 0.25]
    for what, defs, term, k in (
            ("a parameter named t", "g(t) = 2*t\n", "g(x[t-1])", 2),
            ("a where name t", "g(a) = t where t = 2*a\n", "g(x[t-1])", 2),
            ("a constant named t", "t = 7\ng(a) = t*a\n", "g(x[t-1])", 7),
            ("a where constant over a top-level one",
             "k = 2\ng(a) = k*a where k = 5\n", "g(x[t-1])", 5),
            ("the same, through a function argument",
             "k = 2\nap(h, a) = h(a)\ng(a) = ap(\\u. k*u, a) where k = 5\n",
             "g(x[t-1])", 5)):
        assert run(defs + body.format(term), xs)["z"] == [k * x for x in xs], what
    assert run(body.format("t*x[t-1]"), xs)["z"] == [1.0, 1.0, 0.75]

    at0 = {"tanh(s)": 1.0, "sigmoid(s)": 0.25, "softplus(s)": 0.5,
           "erf(s)": 1.12838, "atan2(s, 1.0)": 1.0, "atan2(1.0, s)": -1.0}
    for expr, want in at0.items():
        got = run(f"u(s) = {expr}\nf(x) = y\n  where y[0] = 0\n"
                  "        y[t] = 0*y[t-1] + u'(x[t-1])\n", [0.0], 24, 16)
        assert abs(got["y"][0] - want) < 1e-3, (expr, got)

    grow = ("f(x) = y\n  where y[0] = 0\n"
            "        y[t] = 0.5*y[t-1] + exp(x[t-1])\n")
    top = [3.0, 3.2, 3.4]
    got = run(grow.replace("0.5*", "0*"), top, full_exp=True)["y"]
    assert all(abs(g - np.exp(x)) < 0.05 for g, x in zip(got, top)), got
    path = out / "grow.sel"
    path.write_text(grow)
    sc = {"name": "grow", "function": "f", "streams": ["x"],
          "format": {"width": 16, "fraction": 10}, "full_exp": True,
          "float_check": {"call": "f(x)", "register": "y", "max_error": 0.1}}
    sl.build(path, sc, out, {"x": [2.0, 2.5, 2.7, -1.0, -9.0]})
    tools.icarus("grow", out)
    for hi, status in ((2.0, "proved"), (8.0, "unprovable")):
        r = formal.prove(path, {**sc, "formal": {"bounds": {"x": [0.0, hi]}}}, {})
        assert r["status"] == status, r

    deep = "norm(norm(x[t-1] + 0.1*y[t-1]))"
    start = time.perf_counter()
    sl.read_function(f"f(x) = y\n  where y[0] = zeros(16)\n"
                     f"        z[0] = zeros(16)\n        y[t] = {deep}\n"
                     f"        z[t] = {deep}\n",
                     "f", [{"name": "x", "size": 16}], {}, 24, 16, "probe")
    assert time.perf_counter() - start < 5, "sharing walks every path again"
    print("names keep their scope, slopes at 0 are right, full-range exp fills "
          "the word and is proved as built")


def wide_picks(out):
    """A select's interval is its branches' hull, so top over many values
    is bounded, and a design whose every wire's interval fits is proved
    without asking z3. A truly overflowing word is still not proved, and
    two gates that can both be open still add."""
    rng = np.random.default_rng(20261220)
    Wm = rng.normal(0.0, 1.0, (48, 16))
    S = float(np.abs(Wm).sum(1).max())        # the largest |y| over x in [-1, 1]
    path = out / "pick.sel"
    path.write_text("pick(x) = concat(y, [top(y)])\n  where y = W x\n")
    f = 10
    sc = {"name": "pick", "eval": {"expr": "pick(x)", "output": "y"},
          "streams": [{"name": "x", "size": 16}],
          "float_check": {"call": "pick(x)", "max_error": 0.05},
          "formal": {"bounds": {"x": [-1.0, 1.0]}}}
    fits = int(np.ceil(np.log2(2 * S))) + 2 + f       # room for y_i - y_j too
    start = time.perf_counter()
    r = formal.prove(path, {**sc, "format": {"width": fits, "fraction": f}},
                     {"W": Wm.tolist()})
    assert r["status"] == "proved" and "interval" in r["claim"], r
    assert time.perf_counter() - start < 20, "intervals alone should be quick"
    small = rng.normal(0.0, 1.0, (6, 3))
    S6 = float(np.abs(small).sum(1).max())
    path.write_text("pick(x) = concat(y, [top(y)])\n  where y = W x\n")
    narrow = int(np.floor(np.log2(S6))) + 1 + f      # S6 does not fit
    r = formal.prove(path, {**sc, "streams": [{"name": "x", "size": 3}],
                            "format": {"width": narrow, "fraction": f}},
                     {"W": small.tolist()})
    assert r["status"] != "proved", r
    both = out / "both.sel"
    both.write_text("f(x) = y\n  where y[0] = 0\n"
                    "        y[t] = (select(x[t-1] > 0, x[t-1], 0)"
                    " + select(x[t-1] > 0.5, x[t-1], 0)) + 0*y[t-1]\n")
    sb = {"name": "both", "function": "f", "streams": ["x"],
          "format": {"width": 12, "fraction": 8},
          "float_check": {"call": "f(x)", "register": "y", "max_error": 0.05},
          "formal": {"bounds": {"x": [0.0, 7.0]}}}       # 7 fits, 14 does not
    r = formal.prove(both, sb, {})
    assert r["status"] == "unprovable", r
    # the register is always 0 in the reals, but 4x wraps inside the word:
    # a wire overflows where no register does
    both.write_text("f(x) = y\n  where y[0] = 0\n"
                    "        y[t] = relu(0 - 4*x[t-1]) + 0*y[t-1]\n")
    r = formal.prove(both, sb, {})
    assert r["status"] == "unprovable", r
    print("top over 48 values is proved by intervals alone; a narrow word, "
          "two open gates and a wrapping wire are not proved")


def table_reads(out):
    """A constant table applied to onehot(i, k) is a table read: a rom op
    per output and no multiplies, with onehot's meaning (0 off the table),
    bit-exact against SEL, proved by intervals and by yosys equivalence,
    and a wrong entry in the Verilog is caught. On a schedule it is the
    constant-table unit, the same integers, proved."""
    rng = np.random.default_rng(20261221)
    T = np.round(rng.uniform(-3.0, 3.0, (12, 20)) * 2048) / 2048   # on the Q.11 grid
    path = out / "tab.sel"
    path.write_text("pick(c) = concat(y, [top(y)])\n  where y = T onehot(c[0], 20)\n")
    f = 11
    sc = {"name": "tab", "eval": {"expr": "pick(c)", "output": "y"},
          "streams": [{"name": "c", "size": 1}],
          "format": {"width": 18, "fraction": f},
          "float_check": {"call": "pick(c)", "max_error": 1e-9},
          "formal": {"bounds": {"c": [-2.0, 23.0]}},
          "constants": {"T": T.tolist()}}
    # on and off the table, and fractional: SEL's onehot truncates toward 0
    cs = [float(c) for c in range(20)] + [20.0, -1.0, 23.0, 2.5, 19.75, -0.5, -1.5, 0.25]
    rep = sl.build(path, sc, out, {"c": [[c] for c in cs]})
    assert rep["max_error_vs_sel"] == 0.0, rep
    d = sl.read_design(path.read_text(), sc)
    assert sl.mul_count(d) == 0, sl.mul_count(d)
    ints = sl.reference_run(d, {sl._elem("c", 0): cs})
    for n, c in enumerate(cs):
        j = int(c) if 0 <= int(c) < 20 else None
        got = [ints[f"y__{r}"][n] for r in range(12)]
        want = [sl._mask(sl._q(T[r, j], f), 18) if j is not None else 0 for r in range(12)]
        assert got == want, (c, got, want)
    r = formal.prove(path, sc, sc["constants"])
    assert r["status"] == "proved", r
    v = (out / "tab.v").read_text()
    pe = equiv.prove_emitter("tab", v, d)
    assert pe["status"] == "proved", pe
    q = sl._mask(sl._q(T[0, 5], f), 18)
    old = "18'sd5: rom_"
    at = v.index(old)
    line = v[at:v.index("\n", at)]
    bad = line.rsplit("= ", 1)[0] + f"= 18'sd{(q + 1) % (1 << 17)};"
    assert equiv.prove_emitter("tab", v.replace(line, bad, 1), d)["status"] == "FAILED"
    # on a schedule (refused by name until 2026-12-21): the same integers on
    # and off the table, and the build proved, the ROM's contents with it
    ss = dict(sc, name="tab_s", schedule={"multipliers": 1, "dividers": 1})
    srep = sl.build(path, ss, out, {"c": [[c] for c in cs]})
    assert srep["max_error_vs_sel"] == 0.0, srep
    assert srep["schedule"]["constant_table_words"] == 1 + 12 * 20, srep
    ps = equiv.prove_build(path, ss, out)
    assert ps["status"] == "proved", ps
    # as many entries as the index reaches: 64 in Q7.11, proved; one more is
    # refused, as onehot(c, 65) is there for its constant 64.0
    def wide(k):
        sw = {**sc, "name": f"tab{k}", "constants": {"T": T[:3, :1].repeat(k, 1).tolist()},
              "float_check": {"call": "pick(c)", "max_error": 1e-9}}
        pw = out / f"tab{k}.sel"
        pw.write_text(f"pick(c) = T onehot(c[0], {k})\n")
        return sl.build(pw, sw, out, {"c": [[x] for x in (0.0, 63.0, -63.5, 63.5)]}), sw
    rep, sw = wide(64)
    assert rep["max_error_vs_sel"] == 0.0
    dw = sl.read_design((out / "tab64.sel").read_text(), sw)
    pw = equiv.prove_emitter("tab64", (out / "tab64.v").read_text(), dw)
    assert pw["status"] == "proved", pw
    refused(lambda: wide(65), "65 entries", "reaches only entry 63")
    # onehot itself, at the indices where truncation and exact match differ
    oh = out / "oh.sel"
    oh.write_text("g(c) = onehot(c[0], 4)\n")
    so = {"name": "oh", "eval": {"expr": "g(c)", "output": "y"},
          "streams": [{"name": "c", "size": 1}], "format": {"width": 12, "fraction": 6},
          "float_check": {"call": "g(c)", "max_error": 1e-9}}
    xs = [-1.5, -1.0, -0.5, 0.0, 0.5, 0.984375, 1.0, 2.5, 3.0, 3.984375, 4.0, 5.5]
    assert sl.build(oh, so, out, {"c": [[x] for x in xs]})["max_error_vs_sel"] == 0.0
    print("a table times onehot is a table read: no multiplies, 0 off the table, "
          "bit-exact, proved two ways; a wrong entry fails; on a schedule the same integers, proved")


def recurrences_without_bases(out):
    """A recurrence that reads before its first base case is refused by name.
    It used to recurse until Python stopped it: x[3] read x[2], ..., x[0],
    x[-1], x[-2] and so on. A definition that is not a recurrence may still
    be read at a negative index, which counts from the end as in SEL."""
    fmt = {"format": {"width": 32, "fraction": 16}}

    def go(name, src, expr, streams=(), data=None):
        path = out / f"{name}.sel"
        path.write_text(src)
        sc = {"name": name, **fmt, "eval": {"expr": expr, "output": "y"},
              "streams": list(streams), "float_check": {"call": expr, "max_error": 1e-3}}
        if not streams:
            sc["steps"] = 1
        return sl.build(path, sc, out, data or {})

    stream = (["c"], {"c": [1.0, 2.0]})
    refused = [
        ("nobase1", "x[t: 0..3] = x[t-1] + 1\ny = x[3]\n", "y", (), "needs a base case"),
        ("nobase2", "x[t: 0..3] = x[t-1] + c\n", "x[3]", stream, "needs a base case"),
        ("nobase3", "F[t: 0..6] = F[t-1] + F[t-2]\nF[0] = 0\ny = F[6]\n", "y", (),
         "further than its base cases reach"),
        ("nobase4", "f(a) = s[3]\n  where s[t: 0..3] = s[t-1] + s[t-2] + a\n        s[0] = a\n",
         "f(c)", stream, "further than its base cases reach"),
    ]
    for name, src, expr, st, why in refused:
        try:
            go(name, src, expr, *st)
        except sl.Refuse as e:
            assert why in str(e), (name, str(e))
        else:
            raise AssertionError(f"{name}: built a recurrence with no base case")
    built = [
        ("base1", "x[t: 0..3] = x[t-1] + 1\nx[0] = 2\ny = x[3]\n", "y", ()),
        ("base2", "F[t: 0..6] = F[t-1] + F[t-2]\nF[0] = 0\nF[1] = 1\ny = F[6]\n", "y", ()),
        ("fromend", "g[i: 0..4] = i^2\ny = g[-1]\n", "y", ()),
    ]
    for name, src, expr, st in built:
        rep = go(name, src, expr, *st)
        assert rep["max_error_vs_sel"] < 1e-3, (name, rep)
    print("recurrences: four that read before their first base case are refused by name; "
          "two with their base cases and a read from the end build and match SEL")


def new_language(out):
    """sel's additions of 21 Dec 2026 reach the compiler through sel itself:
    a function's domain in its type, via root, and acos and asin from the
    prelude. Each builds, within its bound of SEL and bit-exact in Icarus.
    The first case is a crash sel's flow example exposed: a helper that
    reads a recurrence at its argument, called in a constant of the program,
    was lowered with no clock in scope and raised KeyError('__t__')."""
    fmt = {"format": {"width": 28, "fraction": 16}}

    def go(name, src, sc, data):
        path = out / f"{name}.sel"
        path.write_text(src)
        return sl.build(path, {"name": name, **sc, **fmt}, out, data)

    e = "g0 * c[0]"
    rep = go("helptab", "K[a: 0..2, b: 0..2] = a + 2 b\n"
                        "W[t: 0..3] = 0.5 W[t-1] + [1, 0, 2]\nW[0] = [1, 2, 3]\n"
                        "v(t) = K W[t]\ng0 = v(3)\n",
             {"eval": {"expr": e, "output": "y"}, "streams": [{"name": "c", "size": 1}],
              "float_check": {"call": e, "max_error": 1e-3}}, {"c": [[0.5], [-1.25]]})
    assert rep["max_error_vs_sel"] < 1e-3, rep

    e = "[acos(xp), asin(xp), h(xp)]"
    xs = [-0.9, -0.3, 0.0, 0.5, 0.95]
    rep = go("invtrig", "h(x) = acos(x) + 2 asin(x)\n",
             {"eval": {"expr": e, "output": "y"}, "streams": ["xp"],
              "float_check": {"call": e, "max_error": 1e-3}}, {"xp": xs})
    assert rep["max_error_vs_sel"] < 1e-3, rep
    d = sl.read_design((out / "invtrig.sel").read_text(), {"name": "invtrig", **fmt,
                       "eval": {"expr": e, "output": "y"}, "streams": ["xp"]})
    ints = sl.reference_run(d, {"xp": xs})
    for n, x in enumerate(xs):                       # against the mathematics, not only SEL
        assert abs(ints["y__0"][n] / 65536 - np.arccos(x)) < 1e-3, (x, ints["y__0"][n])
        assert abs(ints["y__1"][n] / 65536 - np.arcsin(x)) < 1e-3, (x, ints["y__1"][n])

    e = "u(xp)"
    xs = [0.1, 1.0, 1.9]
    sc = {"solve": {"target": "r", "via": "root disc u: cheb(10)", "bind": "*"},
          "eval": {"expr": e, "output": "y"}, "streams": ["xp"],
          "float_check": {"call": e, "max_error": 1e-3}}
    rep = go("rootbvp", "r = @[u: 0..2 -> R] 0 st u'(t) = 0 - u(t), u(0) = 1\n", sc, {"xp": xs})
    assert rep["max_error_vs_sel"] < 1e-3, rep
    import sel
    w = sel.Program((out / "rootbvp.sel").read_text()).run("r", via="root disc u: cheb(10)")
    assert w.converged and "a root" in w.note, w.note
    for x in xs:                                     # the solved function is exp(-x) on 0..2
        assert abs(float(w["u"](x)) - np.exp(-x)) < 1e-6, x
    print("a helper reading a recurrence in a constant, acos and asin, and a via root solve on a typed "
          "domain build and match")


def where_blocks(out):
    """The names of a `where` block see each other whatever order they are
    written in, as in SEL. A name written before one it reads used to find
    the program's definition of that name instead: with a top-level k = 2,
    `where c = k + 1; k = 10` made c 3 and the build drifted 8 from SEL."""
    fmt = {"format": {"width": 32, "fraction": 16}}
    cases = [
        ("whr1", "k = 2.0\nf(x) = k x + c\n  where c = k + 1\n        k = 10.0\n", 21.0),
        ("whr2", "k = 2.0\nf(x) = c x\n  where c = d + 1\n        d = 2 e\n"
                 "        e = k\n        k = 10.0\n", 21.0),
        ("whr3", "f(x) = c x + s[2]\n  where c = d + 1\n        s[t: 0..2] = s[t-1] + d\n"
                 "        s[0] = d\n        d = 3.0\n", 13.0),
    ]
    for name, src, want in cases:
        path = out / f"{name}.sel"
        path.write_text(src)
        e = "f(xp)"
        rep = sl.build(path, {"name": name, **fmt, "eval": {"expr": e, "output": "y"},
                              "streams": ["xp"],
                              "float_check": {"call": e, "max_error": 1e-4}}, out, {"xp": [1.0, -0.5]})
        assert rep["max_error_vs_sel"] < 1e-4, (name, rep)
        import sel
        got = float(sel.Program(src).eval("f(1.0)"))
        assert abs(got - want) < 1e-12, (name, got, want)      # what SEL itself says
        tools.icarus(name, out)
    print("where blocks: a name written before one it reads sees it, as in SEL; "
          "three builds match SEL and run bit-exact")


def stalls(out):
    """A register whose update falls below one LSB stops while the float run
    goes on. The build passed its bound and said nothing (field notes,
    2026-12-22, Rosenbrock): now the report names the register and the clock."""
    def go(src, fn, n, w, f, bound=0.05):
        path = out / "stall.sel"
        path.write_text(src)
        sc = {"name": "stall", "function": fn, "streams": ["d"],
              "format": {"width": w, "fraction": f},
              "float_check": {"call": f"{fn}(d)", "register": "x",
                              "max_error": bound}}
        return sl.build(path, sc, out, {"d": [0.0] * n})

    rosen = """N = 4000

rosen(d) = x
  where x[t: 0..N] = x[t-1] - 0.008 * (0.0 * d[t-1] - 2 * (1 - x[t-1]) - 40 * x[t-1] * (y[t-1] - x[t-1] * x[t-1]))
        y[t: 0..N] = y[t-1] - 0.008 * (0.0 * d[t-1] + 20 * (y[t-1] - x[t-1] * x[t-1]))
        x[0] = -1
        y[0] = 1
"""
    rep = go(rosen, "rosen", 4000, 24, 16)
    st = rep["stalled"]
    assert set(st) == {"x", "y"}, st
    assert 1500 < st["x"]["last_change_clock"] < 2100, st
    assert st["x"]["float_moved_after_lsb"] > 50, st
    wide = go(rosen, "rosen", 4000, 32, 24)["stalled"]
    assert wide["x"]["last_change_clock"] > st["x"]["last_change_clock"], wide
    # a register that reaches its fixed point with the float run is not named:
    # x -> 1 by halving the gap, which both runs finish
    settle = """N = 200

settle(d) = x
  where x[t: 0..N] = x[t-1] + 0.5 * (1 - x[t-1]) + 0.0 * d[t-1]
        x[0] = 0
"""
    assert "stalled" not in go(settle, "settle", 200, 24, 16), "settled is not stalled"
    # the rule itself, on traces written by hand
    lsb = 1.0 / (1 << 16)
    moving = {"r": [5, 5, 5, 5]}
    assert sl.stalled_registers(moving, {"r": [0.0, lsb, 2 * lsb, 3 * lsb]}, 16) \
        == {"r": {"last_change_clock": 0, "clocks": 4,
                  "float_moved_after": 3 * lsb, "float_moved_after_lsb": 3.0}}
    assert sl.stalled_registers(moving, {"r": [0.0, lsb, lsb, 1.5 * lsb]}, 16) == {}
    assert sl.stalled_registers({"r": [5, 5, 5, 6]}, {"r": [0.0, 1.0, 2.0, 3.0]}, 16) == {}
    assert sl.stalled_registers(moving, {"r": [0.0, float("nan"), 0.0, 0.0]}, 16) == {}
    print("stalls: a register frozen below one LSB while the float run moves is named, "
          "with its clock; a settled one is not")


def trends(out):
    """One maximum hides a gap that is still widening when the run ends
    (field notes, 2026-12-22, the softmax learner). The report gives the gap
    by quarter of the run and names the registers where it grows."""
    def go(src, fn, n, data):
        path = out / "trend.sel"
        path.write_text(src)
        sc = {"name": "trend", "function": fn, "streams": ["d"],
              "format": {"width": 24, "fraction": 12},
              "float_check": {"call": f"{fn}(d)", "register": "x",
                              "max_error": 0.5}}
        return sl.build(path, sc, out, {"d": data})

    # 0.3 is not a Q12.12 number: every clock adds the same rounding error
    ramp = """N = 400

ramp(d) = x
  where x[t: 0..N] = x[t-1] + 0.3 * d[t-1]
        x[0] = 0
"""
    tr = go(ramp, "ramp", 400, [1.0] * 400)["error_trend"]
    qs = tr["max_error_vs_float_by_quarter"]["x"]
    assert tr["growing"] == ["x"], tr
    assert qs[0] < qs[1] < qs[2] < qs[3], qs
    assert abs(qs[3] / qs[0] - 4) < 0.1, qs       # linear: 100, 200, 300, 400
    # a leak forgets its rounding errors: the gap is bounded
    leak = """N = 400

leak(d) = x
  where x[t: 0..N] = 0.5 * x[t-1] + 0.3 * d[t-1]
        x[0] = 0
"""
    tr = go(leak, "leak", 400, [1.0] * 400)["error_trend"]
    assert tr["growing"] == [], tr
    assert len(tr["max_error_vs_float_by_quarter"]["x"]) == 4
    lsb = 1.0 / (1 << 12)
    flat = {"r": [0] * 8}
    assert sl.error_trend(flat, {"r": [0.0] * 6 + [5 * lsb] * 2}, 12)["growing"] == ["r"]
    assert sl.error_trend(flat, {"r": [0.0] * 6 + [3 * lsb] * 2}, 12)["growing"] == []
    assert sl.error_trend(flat, {"r": [3 * lsb] * 6 + [5 * lsb] * 2}, 12)["growing"] == []
    dip = [0.0, 0.0, 2 * lsb, 2 * lsb, lsb, lsb, 5 * lsb, 5 * lsb]
    assert sl.error_trend(flat, {"r": dip}, 12)["growing"] == []
    assert sl.error_trend({"r": [0] * 7}, {"r": [1.0] * 7}, 12) \
        == {"max_error_vs_float_by_quarter": {}, "growing": []}
    print("trends: the gap to the float run is reported by quarter; an accumulating "
          "rounding error is named as growing, a bounded one is not")
def shifted_indices(out):
    """The range of a bare index follows SEL's rule (sel.values.Probe): x[i+k]
    on an array of length n needs 0 <= i + k < n. slice used to read plain
    x[i] only and refuse `K[i]` beside `K[i+3]` as arrays that disagree, so a
    source SEL and sel2metal ran had to be rewritten for it (field notes,
    2026-12-22, the NURBS basis). Each program here is built and held to
    SEL's own answer."""
    import sel

    K = "K = [0, 0.25, 0.5, 0.75, 1.0, 1.25]\n"

    def go(src, call="f(u)"):
        path = out / "shift.sel"
        path.write_text(src)
        sc = {"name": "shift", "format": {"width": 24, "fraction": 14},
              "eval": {"expr": call, "output": "y"}, "streams": ["u"],
              "float_check": {"call": call, "max_error": 1e-3}}
        rep = sl.build(path, sc, out, {"u": [0.1, 0.35, 0.6, 0.85]})
        want = np.asarray(sel.Program(src, data={"u": 0.35}).eval(call)).ravel()
        return rep["register_words"], len(want)

    built = [
        # the shape of the NURBS basis: two lengths, shifts in both arrays
        (K + "A = [1, 2, 3, 4]\nB = [1, 2, 3]\n"
             "N1(u)[i] = (u - K[i]) * A[i] + K[i+2]\n"
             "N2(u)[i] = (u - K[i]) * B[i] * N1(u)[i] + (K[i+3] - u) * B[i] * N1(u)[i+1]\n"
             "f(u) = N2(u)\n", 3),
        (K + "g(u)[i] = (K[i+3] - K[i]) * u\nf(u) = g(u)\n", 3),
        (K + "f(u) = +[i] (K[1+i] - K[i]) * u\n", 1),
        # a range that comes only from another definition's own, read twice
        (K + "N1(u)[i] = (u - K[i]) + K[i+2]\n"
             "N2(u)[i] = N1(u)[i] + N1(u)[i+1]\nf(u) = N2(u)\n", 3),
        (K + "g(u)[i] = K[i] * u\nh(u)[i] = g(u)[i] + g(u)[i]\nf(u) = h(u)\n", 6),
    ]
    for src, n in built:
        words, sel_n = go(src)
        assert words == n == sel_n, (src, words, sel_n)
    refusals = [
        (K + "A = [1, 2, 3]\ng(u)[i] = K[i] * A[i] * u\nf(u) = g(u)\n",
         "its arrays disagree: 3 from 'A', 6 from 'K'"),
        (K + "g(u)[i] = (K[i] - K[i-1]) * u\nf(u) = g(u)\n",
         "is read at i-1, so its range starts at 1"),
        ("K = [0, 0.25, 0.5]\ng(u)[i] = (K[i+5] - K[i]) * u\nf(u) = g(u)\n",
         "has an empty range"),
    ]
    for src, why in refusals:
        refused(lambda: go(src), why)
        try:                         # SEL refuses each of them too
            sel.Program(src, data={"u": 0.35}).eval("f(u)")
        except sel.SelError:
            pass
        else:
            raise AssertionError(f"SEL runs what slice refuses: {src}")
    assert sl._index_range({6: "K"}, [(6, 3, "K")]) == (0, 3)
    assert sl._index_range({9: "a", 12: "K"}, [(12, 3, "K"), (10, 1, "N1")]) == (0, 9)
    assert sl._index_range({}, [(6, -1, "K"), (6, 1, "K")]) == (1, 5)
    assert sl._index_range({4: "a", 6: "K"}, []) == {4: "a", 6: "K"}
    print("shifted indices: five programs with x[i+k] take SEL's range and SEL's answer; "
          "three that SEL refuses are refused by name")
def rational_learner(out):
    """A derived step with a quotient in it is hardware like any other: the
    learner of w in x / (2 + w), derived, built, and held to SEL's run of the
    derived program. The truth is w = 0.5 and both get there."""
    rng = random.Random(7)
    n = 400
    x0 = [round(rng.uniform(0.2, 1.0), 4) for _ in range(n)]
    yt = [round(x / 2.5, 4) for x in x0]
    src = derive.derive_sgd(
        "loss = @[w: R] E ((x0 / (2 + w) - yt)^2)\nloss via sgd(2.0)",
        ["x0", "yt"], n, "f")
    path = out / "ratfit.sel"
    path.write_text(src)
    sc = {"name": "ratfit", "function": "f", "streams": ["x0", "yt"],
          "format": {"width": 24, "fraction": 16},
          "float_check": {"call": "f(x0, yt)", "register": "w",
                          "max_error": 0.002}}
    rep = sl.build(path, sc, out, {"x0": x0, "yt": yt})
    w = np.asarray(sl.sel.Program(src, data={"x0": x0, "yt": yt}).eval("f(x0, yt)"))
    assert abs(float(w[-1]) - 0.5) < 1e-3, float(w[-1])
    assert rep["max_error_vs_sel"] < 0.002, rep["max_error_vs_sel"]
    print("rational learner: the derived step of x / (2 + w) builds and learns "
          f"w = 0.5 (SEL {float(w[-1]):.4f}, hardware within "
          f"{rep['max_error_vs_sel']:.1e})")
def register_names(out):
    """A float_check register that the build does not have is refused with
    the names it does have. A matrix is flattened, so B: [2, 2] is B__0 to
    B__3, and a guess of B__0__0 used to get only "is not a register"
    (field notes, 2026-12-22)."""
    src = """N = 20

f(x) = B
  where B[t: 0..N] = B[t-1] + 0.01 * (reshape(x[t-1], 2, 1) * reshape(x[t-1], 1, 2))
        B[0] = [[0, 0], [0, 0]]
"""
    data = {"x": [[0.5, -0.25]] * 20}

    def go(reg):
        path = out / "names.sel"
        path.write_text(src)
        sc = {"name": "names", "function": "f",
              "streams": [{"name": "x", "size": 2}],
              "format": {"width": 24, "fraction": 16},
              "float_check": {"call": "f(x)", "register": reg,
                              "max_error": 0.01}}
        return sl.build(path, sc, out, data)

    for bad in ("B__0__0", "B", "w"):
        refused(lambda: go(bad), f"float_check register '{bad}' is not a register",
                "its registers are 'B__0' to 'B__3' (flattened row by row)")
    assert go("B__3")["max_error_vs_sel"] < 0.01
    assert sl.register_names(["w0", "w__0", "w__1", "th", "y__0"]) == \
        "'w0', 'w__0' to 'w__1' (flattened row by row), 'th', 'y__0'"
    assert sl.register_names([]) == "none"
    print("register names: a float_check register the build lacks is refused "
          "with the names it has")


def clock_enable(out):
    """"enable": true gives the module an `en` input. A step is taken only
    on a clock where it is high; on any other clock every register keeps
    its value, the delay lines included. The testbench lowers en on about
    half the clocks, and the proof has a case for it."""
    src = """N = 60

f(x) = y
  where y[t: 0..N] = 0.5 * y[t-1] + x[t-1] - 0.25 * x[t-3]
        y[0] = 0
"""
    rng = random.Random(7)
    data = {"x": samples(rng, 61, 2)}
    plain = build(src, data, out)
    v0 = (out / "probe.v").read_text()
    assert "input en" not in v0 and "enable" not in plain
    rep = build(src, data, out, enable=True)
    v = (out / "probe.v").read_text()
    assert "enable" in rep and "  input en,\n" in v
    assert v.replace("  input en,\n", "").replace("else if (en) begin", "else begin") == v0
    assert rep["max_error_vs_float"] == plain["max_error_vs_float"]
    d = sl.read_design(src, {"name": "probe", "function": "f", "streams": ["x"],
                             "format": {"width": W, "fraction": F}, "enable": True})
    assert d.enable and d.sdelay == {"x": 2}
    simulated = tools.icarus("probe", out) is not None
    proved = tools.proof(equiv.prove_emitter("probe", v, d), "proved")

    # en ignored altogether: the outputs move in a gap, and the proof fails
    free = v.replace("else if (en) begin", "else begin")
    # en on the output register only: nothing moves in a gap, but the delay
    # line has run on, so a later value is wrong
    part = free.replace("      r_y <= n_y;", "      if (en) r_y <= n_y;")
    assert len({v, free, part}) == 3
    for text, said in ((free, "MISMATCH an output moved while en was low"),
                       (part, "MISMATCH y at step")):
        if simulated:
            (out / "probe.v").write_text(text)
            try:
                got = tools.icarus("probe", out, "RTL FAIL")
            finally:
                (out / "probe.v").write_text(v)
            assert said in got, got
        if proved:
            r = equiv.prove_emitter("probe", text, d)
            assert r["status"] == "FAILED" and "en is low" in r["verdict"], r

    refused(lambda: build(src, data, out, enable="yes"), "true or false")
    refused(lambda: build(src, data, out, enable=True,
                          schedule={"multipliers": 1}), "enable and schedule")
    print("clock enable: a step only when en is high, bit-exact with en low "
          "on half the clocks; a module that ignores en, and one that holds "
          "its output but not its delay line, are each caught twice")


def assumed_ranges(out):
    """formal.assume: the range a helper's value stays in, promised by the
    sidecar where intervals cannot find it. `1 + a (a - 1)` is at least
    0.75; intervals say [-1, 3]. The proof is "proved, given"; in a small
    word it is checked on every input the promise allows; the build's
    samples are run against the promise; and a promise the bounds rule out,
    or a name the build does not call, is refused."""
    src = ("N = 59\nden(a) = 1 + a * (a - 1)\nf(x) = r\n"
           "  where r[t: 0..N] = 0.0 * r[t-1] + x[t-1] / den(x[t-1])\n"
           "        r[0] = 0\n")
    path = out / "given.sel"
    path.write_text(src)
    rng = random.Random(1)
    xs = samples(rng, 60, 0)

    def go(assume=None, data=None, w=18, f=10, inv=None):
        fb = {"bounds": {"x": [-1, 1]}}
        if assume is not None:
            fb["assume"] = assume
        if inv is not None:
            fb["invariant"] = inv
        return formal.prove(path, {"name": "given", "function": "f",
                                   "streams": ["x"],
                                   "format": {"width": w, "fraction": f},
                                   "formal": fb}, {}, data_example=data)

    r = go()
    assert r["status"] == "unprovable" and "[-1, 3]" in r["why"], r
    r = go({"den": [0.75, 3]})
    assert r["status"] == "proved" and r["assumed"] == {"den": [0.75, 3.0]}, r
    assert r["claim"].startswith("given 'den' in [0.75, 3], which the sidecar "
                                 "promises and nothing here proves"), r
    assert "assumed_checked_on" not in r
    r = go({"den": [0.75, 3]}, {"x": xs})
    assert r["status"] == "proved" and r["assumed_checked_on"], r
    # the samples are run against the promise: one of them breaks a tighter one
    r = go({"den": [0.9, 3]}, {"x": xs})
    assert r["status"] == "refused" and "samples break formal.assume" in r["why"]
    def den_q(x, f):
        a = sl._q(x, f)
        return (1 << f) + ((a * (a - (1 << f))) >> f)

    first = next(t for t, x in enumerate(xs) if den_q(x, 10) < sl._q(0.9, 10) + 1)
    assert f"at sample {first}," in r["why"], (first, r)
    r = go({"den": [5, 6]})
    assert r["status"] == "unprovable" and "holds no value" in r["why"], r
    r = go({"nope": [0.75, 3]})
    assert r["status"] == "refused" and "those it calls: den" in r["why"], r
    r = go({"den": [3, 0.75]})
    assert r["status"] == "refused" and "two numbers in order" in r["why"], r
    # with a declared box z3 is asked, and takes the promise as given
    r = go({"den": [0.75, 3]}, inv={"r": [-2, 2]})
    assert r["status"] == "proved" and "z3" in r["claim"] and r["assumed"], r
    # [-1, 1] is true of the program, but the encoding only bounds the
    # quotient by the promise, 1/0.75: neither proved nor broken
    r = go({"den": [0.75, 3]}, inv={"r": [-1, 1]})
    assert r["status"] == "unknown", r
    r = go({"den": [0.75, 3]}, inv={"r": [-0.5, 0.5]})
    assert r["status"] == "unprovable" and r["from_reset"], r

    # an 8-bit word, 3 fraction bits: every input, in exact integers
    w, f = 8, 3
    r = go({"den": [0.75, 3]}, w=w, f=f)
    assert r["status"] == "proved", r
    lo, hi = r["invariant"]["r"]
    lim = 1 << (w - 1)
    kept = left = 0
    for a in range(-(1 << f), (1 << f) + 1):
        prod = (a * (a - (1 << f))) >> f
        den = (1 << f) + prod
        assert -lim <= a - (1 << f) < lim and -lim <= prod < lim
        if not 6 <= den <= 24:          # outside the promise: not claimed
            left += 1
            continue
        kept += 1
        q = formal._tdiv(a << f, den)
        assert -lim <= q < lim and lo <= q <= hi, (a, den, q)
    assert kept > 10
    print(f"an assumed range: a helper's promised range proves a division "
          f"intervals cannot, says so, and holds on all {kept} inputs of a "
          f"small word that keep the promise ({left} do not); samples that "
          f"break it refuse the proof")


def divisions(out):
    """No overflow, with a division by a signal in the graph. A quotient
    has a range when its divisor's range leaves zero out, and the proof
    then goes on as for any other op; a divisor that can be zero is still
    not proved, with its range in the message (field notes, 2026-12-22)."""
    from sel2rtl import formal

    # the range claimed for a quotient is the range it takes: every pair in
    # two random intervals, against the claim
    rng = random.Random(11)
    f = 3
    dq = sl.read_function(
        "N = 9\n\nf(x, y) = r\n  where r[t: 0..N] = 0.0 * r[t-1] + x[t-1] / y[t-1]\n"
        "        r[0] = 0\n", "f", ["x", "y"], {}, 12, f, "dq")

    def find(op):
        if not isinstance(op, sl.Op):
            return None
        return op if op.kind == "div" else find(op.a) or find(op.b)

    quotient = find(dq.regs[0][1])
    for _ in range(300):
        a, b = sorted(rng.randint(-60, 60) for _ in range(2))
        c, e = sorted(rng.randint(-60, 60) for _ in range(2))
        side = formal._divisor_side(c, e)
        if c <= 0 <= e:
            assert side in ((1, e), (c, -1), None), (c, e, side)
            refused(lambda: formal._ival_ev(dq, {"x": (a, b), "y": (c, e)},
                                            {"r": (0, 0)})(quotient),
                    "division by a signal")
            if side is None:
                continue
        claim = formal._ival_ev(dq, {"x": (a, b), "y": (c, e)}, {"r": (0, 0)},
                                clamp_sqrt=True)(quotient)
        took = [formal._tdiv(x << f, y) for x in range(a, b + 1)
                for y in range(side[0], side[1] + 1)]
        assert claim == (min(took), max(took)), (a, b, c, e, claim)
    for num, den in ((7, 2), (-7, 2), (7, -2), (-7, -2), (0, 5), (6, 3)):
        assert formal._tdiv(num, den) == int(num / den), (num, den)

    def prove(body, bounds, w=16, f=10, invariant=None):
        path = out / "dv.sel"
        path.write_text(f"N = 20\n\nf(x, y) = r\n  where r[t: 0..N] = {body}\n"
                        "        r[0] = 0\n")
        fb = {"bounds": bounds}
        if invariant:
            fb["invariant"] = invariant
        sc = {"name": "dv", "function": "f", "streams": ["x", "y"],
              "format": {"width": w, "fraction": f}, "formal": fb}
        return formal.prove(path, sc, {})

    ratio = "0.0 * r[t-1] + x[t-1] / y[t-1]"
    for ybound in ([0.5, 2.0], [-2.0, -0.5]):
        r = prove(ratio, {"x": [-2.0, 2.0], "y": ybound})
        assert r["status"] == "proved" and r["invariant"]["r"] == [-4096, 4096], r
    # the same claim, by trying every pair the bounds allow in a small word
    r = prove(ratio, {"x": [-2.0, 2.0], "y": [0.5, 2.0]}, w=8, f=3)
    assert r["status"] == "proved", r
    lo, hi = r["invariant"]["r"]
    took = [formal._tdiv(x << 3, y) for x in range(-16, 17) for y in range(4, 17)]
    assert lo <= min(took) and max(took) <= hi < 128, (lo, hi, min(took), max(took))

    for ybound, said in (([-0.5, 2.0], "[-0.5, 2]"), ([0.0, 2.0], "[0, 2]")):
        r = prove(ratio, {"x": [-2.0, 2.0], "y": ybound})
        assert r["status"] == "unprovable", r
        assert "division by a signal" in r["why"] and said in r["why"], r
    # a quotient too large for the word is not proved either
    r = prove(ratio, {"x": [-2.0, 2.0], "y": [0.03125, 2.0]})
    assert r["status"] != "proved", r

    # a divisor made of a register: 1 + r^2 is at least 1 whatever r is
    r = prove("x[t-1] / (1.0 + r[t-1] * r[t-1]) + 0.0 * y[t-1]",
              {"x": [-2.0, 2.0], "y": [0.0, 1.0]})
    assert r["status"] == "proved", r

    # with a declared invariant z3 is asked. For a box the step leaves, a
    # run from reset that leaves it is found, in exact integers with the
    # division done; a box the step stays in proves
    leaky = "0.5 * r[t-1] + x[t-1] / y[t-1]"
    bounds = {"x": [-2.0, 2.0], "y": [0.5, 2.0]}
    r = prove(leaky, bounds, invariant={"r": [-5.0, 5.0]})
    assert r["status"] == "unprovable" and "not inductive" in r["why"], r
    assert r["from_reset"]["breaks"] == "r becomes -6, outside [-5, 5]", r
    assert r["from_reset"]["input"] == {"x": -2.0, "y": 0.5}, r
    r = prove(leaky, bounds, invariant={"r": [-8.0, 8.0]})
    assert r["status"] == "proved", r
    print("division: a quotient's range is the one it takes on every pair "
          "tried; a divisor away from zero proves, one that reaches zero is "
          "not proved by name, and a box too small is left by a run from reset")


def lookup_tables(out):
    """A sine, exp or log table is inside the equivalence proof: what the
    proof says of a table read is held to the integer reference on every word
    of a small format, and no planted table bug is proved."""
    rec = "f(x) = y\n  where y[t: 0..{n}] = {e}\n        y[0] = 0\n"
    kinds = {"sin": "0.25 * y[t-1] + sin(x[t-1])",
             "exp": "0.25 * y[t-1] + exp(x[t-1])",
             "expf": "0.25 * y[t-1] + exp(x[t-1])",
             "log": "0.25 * y[t-1] + log(x[t-1])"}

    def design(kind, w, f, n=4, expr=None):
        return sl.read_function(rec.format(n=n, e=expr or kinds[kind]), "f",
                                ["x"], {}, w, f, f"tab_{kind}",
                                full_exp=kind == "expf")
    if tools.need("yosys", "lookup tables: the proofs") is None:
        return
    formats = [(12, 8), (16, 10), (18, 12)]
    for kind in kinds:
        for w, f in formats:
            d = design(kind, w, f)
            r = equiv.prove_emitter(d.name, sl.emit_verilog(d), d)
            assert r["status"] == "proved" and r["tables"], (kind, w, f, r)

    # the graph the proof reads and the integers a build is held to: every
    # word of Q4.8, in Icarus
    for kind in kinds:
        lo = 1 if kind == "log" else -(1 << 11)
        xs = [v / 256 for v in range(lo, 1 << 11)]
        e = {"sin": "sin(x[t-1])", "log": "log(x[t-1])"}.get(kind, "exp(x[t-1])")
        d = design(kind, 12, 8, len(xs), "0 * y[t-1] + " + e)
        tr = sl.reference_run(d, {"x": xs}, len(xs))
        (out / f"{d.name}.v").write_text(sl.emit_verilog(d))
        (out / f"{d.name}_tb.v").write_text(
            sl.emit_tb(d, tr, {"x": xs}, len(xs), 0))
        tools.icarus(d.name, out)

    # planted: an entry in each table, the index, the rounding, a late write
    tried = 0
    for kind, table in (("sin", "slut"), ("exp", "elut"), ("expf", "elut"),
                        ("log", "llut"), ("log", "lscale")):
        d = design(kind, 16, 10)
        v = sl.emit_verilog(d)
        words = equiv._tables(d)[table]
        # the first entry, one inside and the last: no sample need read them
        at = [len(words) // 3, len(words) - 1] + [0] * (min(words) != words[0])
        bugs = []
        for i in at:
            m = re.search(rf"{table}\[{i}\] ?= ?(-?[\w']+);", v)
            assert m, (table, i)
            now = m[1]
            new = str(int(now) + 1) if re.fullmatch(r"-?\d+", now) else now + " + 1"
            bugs.append((f"entry {i}", v[:m.start(1)] + new + v[m.end(1):]))
        bugs.append(("a clock writes it", v.replace(
            "posedge clk) begin", f"posedge clk) begin\n    {table}[in_x] <= in_x;")))
        for what, bad in bugs:
            assert bad != v
            r = equiv.prove_emitter(d.name, bad, d)
            assert r["status"] == "FAILED" and table in r["verdict"], (table, what, r)
            tried += 1
    # and in how a table is read, each at an edge a run could miss
    for kind, old, new in (
            ("sin", "a[29:20]", "a[28:19]"),
            ("exp", "EXPH = 64'sd524288", "EXPH = 64'sd524287"),
            ("exp", "s < 0) ? 13'd0", "s < 0) ? 13'd1"),
            ("expf", "{16{1'b0}}, 1'b1}", "{16{1'b0}}, 1'b0}"),
            ("expf", ">= 64'sd16) ? 16'sd0", ">= 64'sd16) ? 16'sd1"),
            ("log", "[14] ? 8'd14", "[14] ? 8'd13"),
            ("log", "<= 16'sd0) ? 16'sd0", "<= 16'sd0) ? 16'sd1")):
        d = design(kind, 16, 10)
        v = sl.emit_verilog(d)
        assert v.count(old) == 1, (kind, old)
        r = equiv.prove_emitter(d.name, v.replace(old, new), d)
        assert r["status"] == "FAILED", (kind, old, r)
        tried += 1
    # an index past the table, on a wire yosys exports as a slice of another:
    # the proof may assume nothing of such a wire. The same slice, right, proves
    for kind, table, wire, wide, past in (
            ("exp", "elut", "[12:0] e_2i", 20, ("13'd4096 :", "13'd4097 :")),
            ("log", "lscale", "[7:0] ln_2p", 12, ("8'd14", "8'd15"))):
        d = design(kind, 16, 10)
        v = sl.emit_verilog(d)
        line = next(x for x in v.splitlines() if f"wire {wire} = " in x)
        name, value = wire.split()[1], line.split(" = ", 1)[1]
        for (old, new), status in ((("", ""), "proved"), (past, "FAILED")):
            assert old in value, (wire, old)
            r = equiv.prove_emitter(d.name, v.replace(line, (
                f"  wire [{wide - 1}:0] wide = {value.replace(old, new)}\n"
                f"  wire {wire} = wide[{wire[1:wire.index(':')]}:0];")), d)
            assert r["status"] == status, (table, status, r)
        tried += 1
        # two names for one wire, and an index that is no more than an input
        r = equiv.prove_emitter(d.name, v.replace(line, line.replace(name, "one") + (
            f"\n  wire {wire} = one;")), d)
        assert r["status"] == "proved", (table, r)
        r = equiv.prove_emitter(d.name, v.replace(
            line, f"  wire {wire} = in_x[{wire[1:wire.index(':')]}:0];"), d)
        assert r["status"] == "FAILED", (table, r)
        tried += 1
    # a table whose entry leads to its own index: yosys gives no relation for
    # one cell that feeds itself, so each read has a copy, proved like the first
    for expr, table in (("sin(sin(x[t-1]))", "slut"), ("sin(x[t-1] * sin(x[t-1]))", "slut"),
                        ("exp(exp(x[t-1]) - 2)", "elut"), ("log(log(x[t-1]))", "llut"),
                        ("log(log(x[t-1]))", "lscale")):
        d = design("sin", 16, 10, expr=f"0.25 * y[t-1] + {expr}")
        v = sl.emit_verilog(d)
        at = 12 if table == "lscale" else 700
        bad, n = re.subn(rf"\b{table}\[{at}\]=(-?)(\d+);",
                         lambda m: f"{table}[{at}]={m[1]}{int(m[2]) + 1};", v)
        assert n == 1, (expr, table)
        for text, status in ((v, "proved"), (bad, "FAILED"),
                             (v.replace("posedge clk) begin", (
                                 f"posedge clk) begin\n    {table}[in_x] <= in_x;")), "FAILED")):
            r = equiv.prove_emitter(d.name, text, d)
            assert r["status"] == status, (expr, table, status, r)
        tried += 2
    # a loop of the Verilog's own has no relation at all: said, not raised
    d = design("sin", 16, 10, expr="0.25 * y[t-1] + sin(sin(x[t-1]))")
    v = sl.emit_verilog(d)
    first, last = re.findall(r"wire (?:signed )?\[15:0\] (s_\d+) = slut", v)
    line = next(x for x in v.splitlines() if f" {first}i = " in x)
    r = equiv.prove_emitter(d.name, v.replace(
        line, f"  wire [9:0] {first}i = {last}[9:0];"), d)
    assert r["status"] == "gap" and "loop" in r["why"], r
    # a register on another edge is one step with the rest to yosys
    d = design("sin", 16, 10)
    r = equiv.prove_emitter(d.name, sl.emit_verilog(d).replace(
        "always @(posedge clk)", "reg late;\n  always @(posedge in_x[0]) late <= rst;\n"
        "  always @(posedge clk)"), d)
    assert r["status"] == "FAILED" and "edge" in r["verdict"], r

    # a scheduled build: the table between steps, and what a clock may assume
    d = design("exp", 16, 10, expr="0.5 * y[t-1] + exp(x[t-1])")
    p = schedule.plan(d, {"multipliers": 1, "dividers": 1})
    v = sl.emit_scheduled(p)
    r = equiv.prove_scheduled(d.name, v, p)
    assert r["status"] == "proved" and r["tables"] == {"elut": 4097}, r
    for old, new in (("    if (u_we)", "    if (rst) elut[ix] <= in_x;\n    if (u_we)"),
                     ("13'd4096 :", "13'd4097 :"), ("elut[4096]=1024;", "elut[4096]=1025;")):
        assert v.count(old) == 1, old
        r = equiv.prove_scheduled(d.name, v.replace(old, new), p)
        assert r["status"] == "FAILED", (new, r)
        tried += 1
    # the rows are compared in canonical forms: were a rule of theirs wrong,
    # here x * 0.5 is x, no clock may take it for granted
    right = schedule.Syms.mul
    schedule.Syms.mul = lambda self, a, b: (
        b if self.value(a) == 1 << 9 else a if self.value(b) == 1 << 9 else right(self, a, b))
    try:
        r = equiv.prove_scheduled(d.name, v, p)
    finally:
        schedule.Syms.mul = right
    assert r["status"] == "FAILED" and "two forms" in r["verdict"], r
    tried += 1
    print(f"lookup tables: sin, exp, full-range exp and log proved in "
          f"{len(formats)} formats, held to the reference on every Q4.8 word; "
          f"{tried} planted bugs fail the proof")

    # a solver that gives up has not said yes, and has not said no
    d = design("sin", 12, 8)
    d.enable = True
    v = sl.emit_verilog(d)
    honest = equiv._z3
    for n in range(3):                  # the enable, next-state, reset question
        asked = []

        def slow(text, seconds=300):
            for i, sign in enumerate((f"(not (|{d.name}_n en| s))",
                                      f"(and (not (|{d.name}_n rst| s)) (|{d.name}_n en| s))",
                                      f"(assert (|{d.name}_n rst| s))")):
                if sign in text:
                    asked.append(i)
                    if i == n:
                        return ["timeout"]
            return honest(text, seconds)
        equiv._z3 = slow
        try:
            r = equiv.prove_emitter(d.name, v, d)
        finally:
            equiv._z3 = honest
        assert n in asked and r["status"] == "unknown", (n, r)
        assert "timeout" in r["verdict"], r
    assert equiv._answer(["(error \"line 3: unknown constant\")", "unsat"]) != "unsat"
    assert equiv._answer([]) not in ("sat", "unsat")
    print("a question z3 gives up on is 'unknown', whichever it is; an error "
          "line is never an answer")


def cell_ceilings():
    """example_fmax holds each build's area: what CI measured passes, one
    block more fails by name, and so does a tenth more logic and one."""
    import example_fmax as fx
    keys = ("mult18", "block_rams", "luts", "ffs")
    for cells in (fx.CELLS, fx.LOGIC_CELLS):
        for b, counts in cells.items():
            e = dict(zip(keys, counts))
            assert fx.over_ceiling(b, e, cells) == [], b
            for k, n, what in (("mult18", e["mult18"] + 1, "MULT18X18D"),
                               ("block_rams", e["block_rams"] + 1, "DP16KD"),
                               ("luts", int(e["luts"] * 1.1) + 1, "logic cells"),
                               ("ffs", int(e["ffs"] * 1.1) + 1, "flip-flops")):
                bad = fx.over_ceiling(b, {**e, k: n}, cells)
                assert len(bad) == 1 and b in bad[0] and what in bad[0], bad
    print(f"cell ceilings: {len(fx.CELLS)} builds and {len(fx.LOGIC_CELLS)} "
          "without multiplier blocks; one block over is named")


def nothing_kept(out):
    """A refused build leaves no file that could be taken for a checked one,
    and a check that cannot say how far off an answer is has not passed."""
    d = out / "kept"
    xs = [0.5, -0.25, 0.75, 0.0]
    fmt = {"format": {"width": 16, "fraction": 10}}

    def check(call, reg="y"):
        return {"call": call, "register": reg, "max_error": 0.05}
    rec = ("T = 3\nf(x, a) = y\n  where y[t: 0..T] = a * y[t-1] + x[t-1]\n"
           "        y[0] = 0\n")
    # each `call` asks sel another question than the one the hardware
    # answers, so only sel's own answer shows the difference
    drifts = [
        ("rec", rec, {"function": "f", "streams": ["x"], "constants": {"a": 0.5},
                      "float_check": check("f(x, 0.25)")}, {"x": xs}),
        ("ev", "g(x) = 0.5 * x\nh(x) = 0.25 * x\n",
         {"eval": {"expr": "g(x)", "output": "y"}, "streams": ["x"],
          "float_check": check("h(x)")}, {"x": xs}),
        ("map", "g(xs) = y\n  where y[i] = 0.5 * xs[i]\n"
         "h(xs) = y\n  where y[i] = 0.25 * xs[i]\n",
         {"function": "g", "map": {"input": "xs", "length": 3}, "streams":
          [{"name": "xs", "size": 3}], "float_check": check("h(xs)")},
         {"xs": [[0.5, 0.5, 0.5]]})]
    for name, src, side, data in drifts:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / f"{name}.sel").write_text(src)
        refused(lambda: sl.build(d / f"{name}.sel", {"name": name, **fmt, **side},
                                 d / "o", data), "drifts", "SEL's own answer")
        left = sorted(p.name for p in (d / "o").glob("*"))
        assert not left, f"{name}: refused, and left {left}"

    # a pipelined build writes one file more, into a folder it makes itself
    (d / "pipe.sel").write_text(
        "f(x) = y\n  where y[t: 0..3] = x[t-1] * x[t-1]\n        y[0] = 0\n")
    sl.build(d / "pipe.sel", {
        "name": "pipe", **fmt, "function": "f", "streams": ["x"],
        "pipeline": {"stages": 2}, "float_check": check("f(x)")},
        d / "piped", {"x": xs})
    assert {"pipe.v", "pipe_tb.v", "pipe_retimed.sel"} <= {
        p.name for p in (d / "piped").glob("*")}

    # no number from sel is not agreement
    for name, src, side, data in (
            ("ev", "g(x) = 0.5 * x\nh(x) = 0.5 * x + (exp(1000.0) - exp(1000.0))\n",
             drifts[1][2], {"x": xs}),
            ("map", "g(xs) = y\n  where y[i] = 0.5 * xs[i]\n"
             "h(xs) = y\n  where y[i] = 0.5 * xs[i] + (exp(1000.0) - exp(1000.0))\n",
             drifts[2][2], {"xs": [[0.5, 0.5, 0.5]]})):
        (d / f"{name}.sel").write_text(src)
        refused(lambda: sl.build(d / f"{name}.sel", {"name": name, **fmt, **side},
                                 d / "o", data), "drifts nan")

    # nor is one a word can hold
    for a, bad, what in ((0.5, float("nan"), "stream 'x' reaches nan"),
                         (0.5, float("inf"), "stream 'x' reaches inf"),
                         (float("nan"), 0.0, "constant 'a' = nan")):
        (d / "rec.sel").write_text(rec)
        refused(lambda: sl.build(d / "rec.sel", {
            "name": "rec", **fmt, **drifts[0][2], "constants": {"a": a},
            "float_check": check("f(x, {a})")}, d / "o",
            {"x": [1.0, bad, 0.5, 0.0]}), what, "does not fit")

    # a word of whole numbers has no half to round a product with
    (d / "w.sel").write_text("g(x) = x * x\n")
    refused(lambda: sl.build(d / "w.sel", {
        "name": "w", "format": {"width": 16, "fraction": 0},
        "eval": {"expr": "g(x)", "output": "y"}, "streams": ["x"],
        "float_check": check("g(x)")}, d / "o", {"x": [1.0, 3.0]}), "fraction")
    print("refused builds: nothing is written, for a recurrence, an "
          "eval and a map; a nan from sel is a refusal")


def random_streams(out):
    """rng, rngstep, rngunit: each build is held to SEL's own stream, exactly.
    The output adds draws up and starts over, so nothing here rounds."""
    n, T = 40, {"constants": {"T": 40}}
    v = {"v": [1.0, 0.0, 0.0, 1.0] * (n // 4)}
    stream = "  x[t: 0..T] = rngstep(x[t-1])\n"
    use = "  y[t: 0..T] = {} + select(v[t-1] > 0, y[t-1], 0)\n  y[0] = 0\n"
    programs = {
        "one state": stream + "  x[0] = rng(3, 4)[2]\n" + use.format("rngunit(x[t-1])"),
        "a vector of them": stream + "  x[0] = rng(9, 5)\n"
                            + use.format("rngunit(x[t-1])[4] - rngunit(x[t-1])[0]"),
        "one that waits": "  x[t: 0..T] = select(v[t-1] > 0, rngstep(x[t-1]), x[t-1])\n"
                          "  x[0] = rng(3, 1)[0]\n" + use.format("rngunit(x[t-1])"),
        "two steps a clock": "  x[t: 0..T] = rngstep(rngstep(x[t-1]))\n  x[0] = rng(3, 1)[0]\n"
                             + use.format("rngunit(rngstep(x[t-1]))"),
    }
    heads = "f(v) = y\n  where"
    for what, body in programs.items():
        for w, f in ((20, 16), (24, 18), (40, 24)):
            if w - f < 7:                    # T, a constant, has to fit the word
                src, more = (heads + body[1:]).replace("0..T", f"0..{n}"), {}
            else:
                src, more = heads + body[1:], T
            r = build(src, v, out, w=w, f=f, bound=0.0, **more)
            assert r["max_error_vs_sel"] == 0.0, (what, w, f)
            if (w, f) == (24, 18):
                tools.icarus("probe", out)
                d = sl.read_function(src, "f", ["v"], {}, w, f, "probe")
                got = equiv.prove_emitter("probe", (out / "probe.v").read_text(), d)
                if tools.proof(got, "proved"):
                    bad = (out / "probe.v").read_text().replace(">> 17", ">> 18", 1)
                    assert equiv.prove_emitter("probe", bad, d)["status"] == "FAILED", what

    x0 = "  x[0] = rng(3, 1)[0]\n"
    y = use.format("rngunit(x[t-1])")
    for body, *why in (
            ("  x[t] = rngstep(x[t-1])\n" + x0 + use.format("x[t-1]"), "no other arithmetic"),
            ("  x[t] = rngstep(x[t-1]) + 1\n" + x0 + y, "no other arithmetic"),
            ("  x[t] = rngunit(x[t-1])\n" + x0 + y, "must stay an rng state"),
            ("  x[t] = rngstep(x[t-1])\n  x[0] = 1\n" + y, "takes a state from rng(seed, n)")):
        refused(lambda: read(heads + body[1:], ["v"]), *why)
    fine = heads + (stream + x0 + y)[1:].replace("0..T", f"0..{n}")
    refused(lambda: read(fine, ["v"], 16, 12), "at least 16 fraction bits")
    refused(lambda: build(fine, v, out, schedule={"multipliers": 1, "dividers": 1}), "no unit for 'rng")
    refused(lambda: build(fine, v, out, pipeline={"stages": 2}), "does not yet carry a random stream")
    print("random streams: SEL's own bits at three widths, proved, and refused by name elsewhere")


def bit_registers(out):
    """A register proved to hold only 0 or 1 is kept as one bit; every other
    one keeps its word, a register that looks like a bit but is not among
    them. The prover does not read the compiler's claim, so it is the judge:
    a register narrowed without a reason fails there."""
    n = 40
    data = {"v": [0.75, -0.5, 1.0, 0.0, -1.0] * (n // 5) + [0.0] * 4,
            "u": [1.0, 0.0, 0.0, 1.0] * (n // 4) + [0.0] * 4}
    head = f"N = {n + 3}\n\nf(v, u) = y\n  where "

    def program(*lines):
        return head + "\n        ".join(lines) + "\n"

    def bits(src, w=W, f=F):
        return sl.one_bit_registers(read(src, ["v", "u"], w, f))

    y, z = "y[t: 0..N] = ", "z[t: 0..N] = "

    def fresh(name, value):
        """`value` as a recurrence, which SEL wants to read an earlier step."""
        return f"{name}[t: 0..N] = select({name}[t-1] > 9, 0, {value})"
    kept = {                                 # what the program is: its one-bit registers
        "a comparison": ([fresh("y", "v[t-1] > 0"), "y[0] = 0"], "y"),
        "one that starts at 1 and flips": ([y + "1 - y[t-1]", "y[0] = 1"], "y"),
        "one that waits": ([y + "select(v[t-1] > 0, u[t-1] > 0, y[t-1])", "y[0] = 0"], "y"),
        "a difference of bits": ([y + "abs((v[t-1] > 0) - y[t-1])", "y[0] = 0"], "y"),
        "a product": ([fresh("y", "(v[t-1] > 0) * z[t-1]"), fresh("z", "1 - y[t-1]"), "y[0] = 0", "z[0] = 1"], "yz"),
        "beside a word": ([y + "0.5 * y[t-1] + z[t-1]", fresh("z", "y[t-1] < 0.5"), "y[0] = 0", "z[0] = 0"], "z"),
    }
    for what, (lines, names) in kept.items():
        src = program(*lines)
        assert bits(src) == set(names), (what, bits(src))
        for more in ({}, {"enable": True}):
            rep = build(src, data, out, bound=0.001, **more)
            assert rep["one_bit_registers"] == sorted(names), what
            v = (out / "probe.v").read_text()
            for name in names:
                assert f"  reg b_{name};" in v and f"output signed [{W - 1}:0] r_{name}" in v, what
            tools.icarus("probe", out)
            d = read(src, ["v", "u"])
            d.enable = bool(more)
            if tools.proof(equiv.prove_emitter("probe", v, d), "proved"):
                name = names[-1]
                for old, bad in ((f"b_{name} <= n_{name}[{F}];", f"b_{name} <= n_{name}[{F - 1}];"),
                                 (f"b_{name} <= 1'b", f"b_{name} <= ~1'b")):
                    assert old in v, (what, old)
                    got = equiv.prove_emitter("probe", v.replace(old, bad, 1), d)
                    assert got["status"] == "FAILED", (what, bad)

    # interleaved, each register is also read some clocks late: bits as well
    d, _ = sl.interleave_rewrite(read(program(*kept["a product"][0]), ["v", "u"]), 3)
    v = sl.emit_verilog(d)
    assert d.rdelay["z"] == 2 and "  reg bd_z_2;" in v and "reg signed" not in v
    if tools.proof(equiv.prove_emitter("probe", v, d), "proved"):
        for old, bad in (("bd_z_2 <= bd_z_1;", "bd_z_2 <= b_z;"), ("bd_z_2 <= 1'b1;", "bd_z_2 <= 1'b0;")):
            assert old in v, old
            assert equiv.prove_emitter("probe", v.replace(old, bad), d)["status"] == "FAILED", bad
    build(program(*kept["a product"][0]), {k: x[:42] for k, x in data.items()}, out, interleave=3)
    tools.icarus("probe", out)

    words = {                                # none of these may be narrowed
        "a half": [fresh("y", "select(v[t-1] > 0, 0.5, 0)"), "y[0] = 0"],
        "a fraction between 0 and 1": [fresh("y", "min(relu(v[t-1]), 1)"), "y[0] = 0"],
        "a count": [y + "y[t-1] + (v[t-1] > 0)", "y[0] = 0"],
        "a sum of two bits": [fresh("y", "1.0 * (v[t-1] > 0) + 1.0 * (u[t-1] > 0)"), "y[0] = 0"],
        "a signed difference": [fresh("y", "1.0 * (v[t-1] > 0) - 1.0 * (u[t-1] > 0)"), "y[0] = 0"],
        "a bit that starts at a half": [fresh("y", "v[t-1] > 0"), "y[0] = 0.5"],
        "a bit that starts at 2": [fresh("y", "v[t-1] > 0"), "y[0] = 2"],
        "an input that is 0 or 1 in the data only": [fresh("y", "u[t-1]"), "y[0] = 0"],
        "a copy of a word": [fresh("y", "z[t-1]"), z + "0.5 * z[t-1] + u[t-1]", "y[0] = 0", "z[0] = 0"],
        "a loop that lets a word in": [fresh("y", "z[t-1]"), fresh("z", "select(v[t-1] > 0, y[t-1], u[t-1])"),
                                       "y[0] = 0", "z[0] = 1"],
        # 0 or 1 in truth, but only because both terms read the same bits
        "exclusive or, by arithmetic": [y + "y[t-1] + (v[t-1] > 0) - 2 * y[t-1] * (v[t-1] > 0)", "y[0] = 0"],
    }
    true_claim = "exclusive or, by arithmetic"
    prove = sl.one_bit_registers
    for what, lines in words.items():
        src = program(*lines)
        assert not bits(src), (what, bits(src))
        rep = build(src, data, out, bound=0.001)
        v = (out / "probe.v").read_text()
        assert "one_bit_registers" not in rep and "  reg b_" not in v, what
        d = read(src, ["v", "u"])
        if not tools.proof(equiv.prove_emitter("probe", v, d), "proved"):
            continue
        try:                                 # narrowed all the same
            sl.one_bit_registers = lambda _: {"y"}
            forced = sl.emit_verilog(d)
        finally:
            sl.one_bit_registers = prove
        got = equiv.prove_emitter("probe", forced, d)
        assert got["status"] == ("proved" if what == true_claim else "FAILED"), (what, got)

    # select(c, 1, 1) on a raw word: the lowest word is its own negation, so
    # both branches pass and the machine answers 2
    src = program(y + "select(v[t-1], 1, 1)", "y[0] = 0")
    low = -float(1 << (W - F - 1))
    got = sl.reference_run(read(src, ["v", "u"]), {"v": [1.0, low], "u": [0.0, 0.0]})["y"]
    assert got == [1 << F, 2 << F] and not bits(src), got
    # a word with no integer bit does not hold 1
    assert not bits(program(y + "0 * v[t-1]", "y[0] = 0"), 16, 15)

    # any program: a register called a bit is one, on inputs at the word's ends too
    rng, some, none = random.Random(20261228), 0, 0
    ends = [low, -low - 2.0 ** -F, 0.0, 1.0, 2.0 ** -F, -(2.0 ** -F), 0.5]
    for k in range(400):
        def term(depth):
            if depth == 0:
                return rng.choice(["y[t-1]", "z[t-1]", "(v[t-1] > 0)", "(u[t-1] > y[t-1])",
                                   "0", "1", "v[t-1]", "0.5"][:rng.choice([6, 6, 8])])
            a, b, c = (term(depth - 1) for _ in range(3))
            return rng.choice([f"select({a} > 0, {b}, {c})", f"select({a}, {b}, {c})", f"abs({a} - {b})",
                               f"({a} * {b})", f"(1 - {a})", f"relu({a} - {b})", f"(({a} + {b}) > 1)"])
        src = program(y + term(2), z + term(1), f"y[0] = {rng.choice('01')}", f"z[0] = {rng.choice('01')}")
        d = read(src, ["v", "u"])
        found = sl.one_bit_registers(d)
        some, none = some + len(found), none + 2 - len(found)
        got = sl.reference_run(d, {s: [rng.choice(ends) for _ in range(30)] for s in "vu"})
        for name in found:
            assert set(got[name]) <= {0, 1 << F}, (name, src)
        if k % 20 == 0:
            tools.proof(equiv.prove_emitter("probe", sl.emit_verilog(d), d), "proved")
    assert min(some, none) > 100, (some, none)
    print(f"one-bit registers: {len(kept)} kinds kept as a bit and {len(words)} kept as a word, proved on "
          f"the Verilog, which fails for a register narrowed wrongly; in 400 random programs, {some} bits and {none} words")


def narrow_wires(out):
    """A wire proved to hold few values is built on the bits those need, and a
    select proved to open one branch joins them without carries. Everything
    else is built as if the compiler had never looked. The prover does not
    read the compiler's claim, so a wire narrowed wrongly fails there."""
    n = 40
    data = {"v": [0.75, -0.5, 1.0, 0.0, -1.0] * (n // 5) + [0.0] * 4,
            "u": [1.0, 0.0, 0.0, 1.0] * (n // 4) + [0.0] * 4}
    look, lane, values = sl.wire_values, sl._lane, sl._values

    def program(term, base="0"):
        return (f"N = {n + 3}\n\nf(v, u) = y\n  where y[t: 0..N] = 0.5 * y[t-1] + {term}\n"
                f"        y[0] = {base}\n")

    def emit(d, **claims):
        """The Verilog of `d` with some of the compiler's own reasoning replaced."""
        try:
            for name, claim in claims.items():
                setattr(sl, name, claim)
            return sl.emit_verilog(d)
        finally:
            sl.wire_values, sl._lane, sl._values = look, lane, values

    def cut_down(v):
        """The widths of the wires in `v` that are narrower than a word."""
        return [int(k or 0) + 1 for k in re.findall(r"^  wire (?:\[(\d+):0\] )?\w+_\d+b = ", v, re.M)]

    def blind(d, bits):
        return lambda op: None

    def short(values, w):                    # one bit fewer than the values need
        got = lane(values, w)
        return got and (got[0] - 1, *got[1:]) if got and got[0] > got[1] else got

    V, U = "(v[t-1] > 0)", "(u[t-1] > 0)"
    narrow = {                               # a term: the bits of its widest narrow wire
        f"0.25 * (1.0 * {V} + 1.0 * {U})": 2,                       # a count: 0, 1, 2
        f"0.25 * (1.0 * {V} - 1.0 * {U})": 2,                       # -1, 0, 1
        f"0.25 * relu(1.0 * {V} - 1.0 * {U})": 2,
        f"0.25 * abs(1.0 * {V} - 1.0 * {U})": 2,
        f"0.25 * (3 * {V} - 5 * {U})": 4,                           # down to -5
        f"0.25 * floor(0.5 * {V} + 0.5 * {U})": 2,                  # 0, 0.5, 1
        f"0.25 * ((1.0 * {V} + 1.0 * {U}) * (1.0 * {V} - 2.0 * {U}))": 3,             # down to -4
        f"0.25 * (127 * {V} + 1.0 * {U})": 8,                       # 128 is past the word: -128
        f"select({V}, v[t-1], u[t-1])": 1,
    }
    for term, most in narrow.items():
        src = program(term)
        for more in ({}, {"enable": True}):
            build(src, data, out, bound=99.0, **more)    # one wraps on purpose
            v = (out / "probe.v").read_text()
            d = read(src, ["v", "u"])
            d.enable = bool(more)
            sizes = cut_down(v)
            assert sizes and max(sizes) == most, (term, sizes)
            assert v != emit(d, wire_values=blind), term
            tools.icarus("probe", out)
            tools.proof(equiv.prove_emitter("probe", v, d), "proved")
        if most > 1 and tools.proof(equiv.prove_emitter("probe", emit(d), d), "proved"):
            assert equiv.prove_emitter("probe", emit(d, _lane=short), d)["status"] == "FAILED", term

    # a gate into wide products: the proof has to know the gate before the
    # product, or it compares two multipliers of different shapes and stalls
    d = read(program("0.25 * v[t-1] * (u[t-1] * (1.0 * (v[t-1] > u[t-1])))"), ["v", "u"])
    assert cut_down(emit(d))
    tools.proof(equiv.prove_emitter("probe", emit(d), d), "proved")

    # one branch open: an OR. On a raw word both can open, so the sum stays
    assert " | " in emit(read(program(f"select({V}, v[t-1], u[t-1])"), ["v", "u"]))
    raw = read(program("select(v[t-1], u[t-1], v[t-1])"), ["v", "u"])
    assert " | " not in emit(raw)

    full = {                                 # no value is known: byte for byte the plain build
        "inputs": "0.25 * v[t-1] + u[t-1]",
        "an input that is 0 or 1 in the data only": "u[t-1]",
        "a product of words": "0.25 * v[t-1] * u[t-1]",
        "a floor": "floor(v[t-1])",
        "relu of a word": "0.25 * relu(v[t-1])",
        "the size of a word": "0.25 * abs(v[t-1])",
        "a quotient": "0.25 * (v[t-1] / 3)",
    }
    for what, term in full.items():
        d = read(program(term), ["v", "u"])
        assert emit(d) == emit(d, wire_values=blind) and not cut_down(emit(d)), what
        tools.proof(equiv.prove_emitter("probe", emit(d), d), "proved")
    # more values than are followed: the total of five weighted bits is a word
    five = " + ".join(f"{2.0 ** -k} * (v[t-1] > {k / 8})" for k in range(1, 6))
    d = read(program(f"0.25 * ({five})"), ["v", "u"])
    text = emit(d)
    assert sorted(cut_down(text))[-3:] == [2, 3, 4] and re.search(rf"signed \[{W - 1}:0\] q_\d+ = q_\d+ \+ p_\d+;", text), text
    tools.proof(equiv.prove_emitter("probe", text, d), "proved")

    # a claim that is false: a word called a bit, in a sum, a select and a comparison
    def liar(op, *rest):
        return {0, 1 << F} if op.kind == "in" and op.a == "v" else values(op, *rest)
    for term in ("0.25 * (v[t-1] + 1)", "select(v[t-1], u[t-1], 1)", "0.25 * (v[t-1] > 0)",
                 "0.25 * relu(v[t-1])", "0.25 * -v[t-1]"):
        d = read(program(term), ["v", "u"])
        wrong = emit(d, _values=liar)
        assert wrong != emit(d), term
        if tools.proof(equiv.prove_emitter("probe", emit(d), d), "proved"):
            got = equiv.prove_emitter("probe", wrong, d)
            assert got["status"] == "FAILED", (term, got)
    # and an OR where both branches can open
    d = read(program(f"select({V}, v[t-1], u[t-1])"), ["v", "u"])
    good = emit(d)
    if tools.proof(equiv.prove_emitter("probe", good, d), "proved"):
        gate = re.search(r"wire \w+b = q_\d+\[\d+\];|\(q_\d+\[\d+\]\) \?", good)
        assert gate, good
        both = good.replace(gate[0], "(1'b1) ?", 1)
        assert equiv.prove_emitter("probe", both, d)["status"] == "FAILED"

    # any program: what is emitted is the program
    rng, some = random.Random(20261229), 0
    for k in range(60):
        def term(depth):
            if depth == 0:
                return rng.choice([V, U, "(v[t-1] > y[t-1])", "0.5", "1", "3", "v[t-1]"])
            a, b, c = (term(depth - 1) for _ in range(3))
            return rng.choice([f"select({a} > 0, {b}, {c})", f"select({a}, {b}, {c})", f"abs({a} - {b})",
                               f"(1.0 * {a} + {b})", f"({a} * {rng.choice(['0.5', '3', '-1'])})", f"(1 - {a})",
                               f"relu({a} - {b})", f"floor({a} + {b})", f"(({a} + {b}) > 1)"])
        d = read(program(term(3)), ["v", "u"])
        text = emit(d)
        some += bool(cut_down(text))
        tools.proof(equiv.prove_emitter("probe", text, d), "proved")
    assert some > 40, some
    print(f"narrow wires: {len(narrow)} kinds built on the bits they need, {len(full)} left as they were, "
          f"and 60 random programs, {some} of them narrowed, proved on the Verilog, which fails for a wire narrowed wrongly")


def integrals(out):
    """int[...] is SEL's Gauss-Legendre rule: same default order, the
    sidecar's quad when one is given, and an integral variable that hides
    an outer index of the same name."""
    import sel

    fmt = {"format": {"width": 48, "fraction": 24}}

    def go(name, src, expr, bound=1e-6, **eval_extra):
        path = out / f"{name}.sel"
        path.write_text(src)
        sidecar = {"name": name, **fmt, "eval": {"expr": expr, "output": "y", **eval_extra},
                   "streams": [], "steps": 1,
                   "float_check": {"call": expr, "max_error": bound}}
        return sl.build(path, sidecar, out, {})

    # SEL's default is 64 points on one axis. The Runge integrand is the
    # case a 16-point rule misses by about 2e-3.
    runge = "r = int[x: -1..1] 1 / (1 + 25 * x^2)\n"
    want = float(sel.Program(runge).eval("r"))
    rep = go("qrunge", runge, "r")
    assert abs(rep["max_error_vs_sel"]) < 1e-6, rep
    d = sl.read_design(runge, {"name": "qrunge", **fmt, "eval": "r", "streams": []})
    got = sl.float_run(d, {}, 1)["y"][0]
    assert abs(got - want) < 1e-12, (got, want)
    tools.icarus("qrunge", out)

    # A coarser sidecar rule is the rule SEL is asked for as well.
    from sel.parser import parse_expr
    p16 = sel.Program(runge)
    with p16.ev.mode(quad=16):
        want16 = float(np.asarray(p16.ev.value(p16.ev.eval(parse_expr("r"), p16.scope))))
    rep = go("q16", runge, "r", bound=1e-4, quad=16)
    d16 = sl.read_design(runge, {"name": "q16", **fmt,
                                 "eval": {"expr": "r", "quad": 16}, "streams": []})
    got16 = sl.float_run(d16, {}, 1)["y"][0]
    assert abs(got16 - want16) < 1e-12, (got16, want16)
    assert abs(got16 - want) > 1e-4, (got16, want)     # the coarse rule really is coarser
    tools.icarus("q16", out)

    # An outer index of the same name must not hide the quadrature node.
    shadow = "r = +[x: 0..2] (int[x: 0..1] x)\n"
    assert abs(float(sel.Program(shadow).eval("r")) - 1.5) < 1e-12
    rep = go("qshadow", shadow, "r")
    d = sl.read_design(shadow, {"name": "qshadow", **fmt, "eval": "r", "streams": []})
    assert abs(sl.float_run(d, {}, 1)["y"][0] - 1.5) < 1e-12
    tools.icarus("qshadow", out)

    prod = "r = *[x: 1..2] (int[x: 0..1] x)\n"
    assert abs(float(sel.Program(prod).eval("r")) - 0.25) < 1e-12
    go("qprod", prod, "r")
    tools.icarus("qprod", out)

    # Nested integrals, a 2-D box, and a smooth conformance integrand.
    nest = "r = int[x: 0..1] int[y: 0..2] x * y\n"
    go("qnest", nest, "r")
    box = "r = int[x: 0..1, y: 0..1] x * y\n"
    go("qbox", box, "r")
    sine = "r = int[x: 0..pi] sin(x)\n"
    go("qsine", sine, "r", bound=1e-5)
    tools.icarus("qsine", out)

    refused(lambda: sl.read_design(
        runge, {"name": "q0", **fmt, "eval": {"expr": "r", "quad": 0},
                "streams": []}), "quad", "positive")
    refused(lambda: sl.read_design(
        runge, {"name": "qm", **fmt, "eval": {"expr": "r", "quad": -3},
                "streams": []}), "quad", "positive")

    # A recurrence that integrates uses the same default as SEL.
    rec = ("f(u) = y\n"
           "  where y[t: 0..1] = 0 * y[t-1] + "
           "(int[x: -1..1] 1 / (1 + 25 * x^2)) * u[t-1]\n"
           "        y[0] = 0\n")
    path = out / "qrec.sel"
    path.write_text(rec)
    sl.build(path, {"name": "qrec", "function": "f", "streams": ["u"], **fmt,
                    "float_check": {"call": "f(u)", "register": "y",
                                    "max_error": 1e-6}},
             out, {"u": [1.0, 1.0]})
    tools.icarus("qrec", out)
    print("integrals: SEL's Gauss-Legendre order, a sidecar quad, a shadowed "
          "index, nested and box rules, and a refused non-positive count")


def main():
    check_milestone2_constructs()
    cell_ceilings()
    with tempfile.TemporaryDirectory() as td:
        random_streams(pathlib.Path(td))
        bit_registers(pathlib.Path(td))
        narrow_wires(pathlib.Path(td))
    rng = random.Random(20261219)
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        interleaving(rng)
        list_returns(out)
        pipelining(rng, out)
        enabled_retimes(out)
        scopes_and_slopes(out)
        wide_picks(out)
        table_reads(out)
        new_language(out)
        where_blocks(out)
        root_unit()
        pick_unit(out)
        table_port(out)
        one_position(out)
        story(out)
        series_depths(out)
        deep_memory(out)
        schedules(random.Random(20261220), out)
        arithmetic(out)
        own_names(out)
        recurrences_without_bases(out)
        program_constants(out)
        gradients()
        plain_objectives(out)
        xent_real_vector(out)
        several_unknowns(out)
        complete_primitives_and_ad(out)
        stalls(out)
        trends(out)
        shifted_indices(out)
        rational_learner(out)
        register_names(out)
        clock_enable(out)
        trace_files(out)
        divisions(out)
        assumed_ranges(out)
        lookup_tables(out)
        nothing_kept(out)
        integrals(out)
    print("\nthe compiler's rules hold on programs no example ships")


if __name__ == "__main__":
    main()
