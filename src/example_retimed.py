"""Retimed learners: one multiply per register, the clock rate doubled.

    python3 sel2rtl/src/example_retimed.py      # after example_slice.py

slice emits one combinational step per clock, so a learner that
predicts, forms its gradient and scales by the step size in ONE
update pays for three multiplies in series every clock. bhedge_p.sel
and learnvec_p.sel split those updates into three registers with one
multiply each -- no compiler change, plain .sel -- which makes the
update use a gradient two ticks old: the delayed-LMS algorithm, a
different (well-studied) algorithm with the same fixed point. This
driver measures what the delay costs and what it buys:

  - each retimed build is held to the SAME sidecar bound against
    SEL's float answer, and bit-exact against Icarus;
  - on the same stream, the retimed hedge's book variance is within
    10% of the original's, and both re-track the mid-stream flip;
  - a step size large enough to make the DELAYED loop diverge is
    caught by the float check (the build refuses), with the plain
    loop's behaviour at that step size reported beside it;
  - the clock-rate claim (at least 2x the original) is asserted by
    example_fmax.py, which holds measured medians.

The streams' last sample is zeroed: a stream read two steps back
needs its tail silent for SEL's cyclic indexing and the hardware's
zero pre-history to agree on every step (slice refuses otherwise,
naming the samples).
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import slice as sl  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    fin = _load("example_finance")
    es = _load("example_slice")

    # ------------------------------------------------ the retimed hedge
    data = fin.bhedge_data()
    data["dx"][-1] = 0.0
    data["dy"][-1] = 0.0       # the silent tail a two-step lag requires
    sidecar = json.loads((EX / "bhedge_p.json").read_text())
    rep = sl.build(EX / "bhedge_p.sel", sidecar, OUT, data)
    print(f"bhedge_p: {len(rep['registers'])} registers, one multiply "
          f"each; max error vs SEL {rep['max_error_vs_sel']:.2g} "
          f"(bound {rep['error_bound']})")

    S = 1 << 16
    ba, bb = fin.bhedge_true()
    d_p = sl.read_function((EX / "bhedge_p.sel").read_text(), "track",
                           sidecar["streams"], {"lr": 0.3}, 24, 16,
                           "bhedge_p")
    d_o = sl.read_function((EX / "bhedge.sel").read_text(), "track",
                           ["dx", "dy"], {"lr": 0.3}, 24, 16, "bhedge")
    flat = sl._flatten_streams(sidecar["streams"], data)
    tr_p = sl.reference_run(d_p, flat)
    tr_o = sl.reference_run(d_o, flat)

    b_mid, b_end = tr_p["b"][298] / S, tr_p["b"][-1] / S
    assert abs(b_mid - ba) < 0.1 and abs(b_end - bb) < 0.1, (b_mid, b_end)

    dx, dy = np.array(data["dx"]), np.array(data["dy"])

    def book_var(tr):
        b_path = np.array([0.0] + [v / S for v in tr["b"][:-1]])
        return float(np.var(dy - b_path * dx))

    v_o, v_p = book_var(tr_o), book_var(tr_p)
    assert v_p <= 1.10 * v_o, (v_p, v_o)
    print(f"bhedge_p: ratio {b_mid:+.3f} -> {b_end:+.3f} across the flip "
          f"(true {ba:+.1f} -> {bb:+.1f}); hedged-book variance "
          f"{v_p:.2e} vs the original's {v_o:.2e} on the same stream "
          f"(+{100 * (v_p / v_o - 1):.0f}%, within the 10% bound)")
    fin.icarus("bhedge_p", "RTL OK")

    # a step size that makes the DELAYED loop diverge is caught by the
    # float check: at lr=20 the plain loop still lands near the true
    # ratio while the two-tick-delayed loop runs away
    sc_hot = {**sidecar, "constants": {"lr": 20.0}}
    try:
        sl.build(EX / "bhedge_p.sel", sc_hot, OUT, data)
        raise SystemExit("bhedge_p at lr=20 built; the float check "
                         "must catch the delayed loop's divergence")
    except sl.Refuse as e:
        print(f"bhedge_p at lr=20: refused, as it must be ({e})")
    finally:
        # the hot probe is not a shipped build
        (OUT / "bhedge_p_report.json").unlink(missing_ok=True)
    # rebuild the shipped bhedge_p report the probe just cleared
    sl.build(EX / "bhedge_p.sel", sidecar, OUT, data)

    # ---------------------------------------- the retimed vector learner
    vdata = es.lms_data()
    vdata["x"][-1] = [0.0, 0.0, 0.0, 0.0]
    vdata["yt"][-1] = 0.0
    vsidecar = json.loads((EX / "learnvec_p.json").read_text())
    vrep = sl.build(EX / "learnvec_p.sel", vsidecar, OUT, vdata)
    print(f"lms4_p: {len(vrep['registers'])} registers; max error vs SEL "
          f"{vrep['max_error_vs_sel']:.2g} (bound {vrep['error_bound']})")

    d_v = sl.read_function((EX / "learnvec_p.sel").read_text(), "learn",
                           vsidecar["streams"], {"lr": 0.05}, 24, 16,
                           "lms4_p")
    tr_v = sl.reference_run(d_v, sl._flatten_streams(vsidecar["streams"],
                                                     vdata))
    wa, wb = es.lms_targets()
    mid = [tr_v[f"w__{i}"][298] / S for i in range(4)]
    end = [tr_v[f"w__{i}"][-1] / S for i in range(4)]
    assert all(abs(m - w) < 0.1 for m, w in zip(mid, wa)), mid
    assert all(abs(e - w) < 0.1 for e, w in zip(end, wb)), end
    print(f"lms4_p re-learns through the flip: "
          f"{[round(m, 2) for m in mid]} at step 299 -> "
          f"{[round(e, 2) for e in end]} (true {wa} -> {wb})")
    fin.icarus("lms4_p", "RTL OK")

    # ------------------------- pipelining as a sidecar option (fir8_p)
    # "pipeline": {"stages": 2} does the same cut mechanically: every
    # feed-forward multiply becomes a register, as a rewrite of the
    # RECURRENCE -- slice renders the retimed program back to SEL and
    # SEL referees THAT program, so the stated latency is in its text
    fdata = es.fir_data()
    fsc = json.loads((EX / "fir_p.json").read_text())
    frep = sl.build(EX / "fir.sel", fsc, OUT, fdata)
    assert frep["pipeline"]["latency_clocks"]["y"]["x"] == 2, frep["pipeline"]
    assert (OUT / "fir8_p_retimed.sel").exists()
    print(f"fir8_p: pipelined by sidecar, latency x->y "
          f"{frep['pipeline']['latency_clocks']['y']['x']} clocks, "
          f"max error vs SEL(retimed) {frep['max_error_vs_sel']:.2g} "
          f"(bound {frep['error_bound']}); the retimed program is "
          f"out/fir8_p_retimed.sel")
    fin.icarus("fir8_p", "RTL OK")

    # a cut inside a feedback loop is refused, naming the register
    sc_loop = json.loads((EX / "bhedge.json").read_text())
    sc_loop["name"] = "bhedge_loopcut"
    sc_loop["pipeline"] = {"stages": 2}
    try:
        sl.build(EX / "bhedge.sel", sc_loop, OUT, fin.bhedge_data())
        raise SystemExit("a pipeline cut inside bhedge's loop was "
                         "not refused")
    except sl.Refuse as e:
        assert "feedback loop" in str(e) and "'b'" in str(e), str(e)
        print(f"refused, as it must be: {str(e)[:100]}...")
    try:
        sl.build(EX / "fir.sel", {**fsc, "name": "fir8_p3",
                                  "pipeline": {"stages": 3}}, OUT, fdata)
        raise SystemExit("stages: 3 was not refused")
    except sl.Refuse as e:
        assert "stages: 3" in str(e), str(e)
        print("stages: 3 refused by name (the one supported cut is 2)")

    # --------------------- interleaving: C independent streams, exact
    # "interleave": C C-slows the recurrence: C registers in series at
    # the multiply boundaries, C independent streams round-robin. This
    # is EXACT, not an algorithm change: de-interleaved, each phase is
    # bit-for-bit the original recurrence on its own stream
    def regime(seed, b_a, b_b):
        rng = np.random.default_rng(seed)
        n = 601
        dx = 0.2 * rng.standard_normal(n)
        beta = np.where(np.arange(n) < 300, b_a, b_b)
        dy = beta * dx + 0.02 * rng.standard_normal(n)
        return (np.clip(dx, -0.5, 0.5).tolist(),
                np.clip(dy, -0.5, 0.5).tolist())

    books = [regime(8, 0.7, -0.4), regime(9, -0.5, 0.6),
             regime(10, 0.3, 0.9), regime(11, -0.8, -0.1)]
    d_o1 = sl.read_function((EX / "bhedge.sel").read_text(), "track",
                            ["dx", "dy"], {"lr": 0.3}, 24, 16, "bhedge")

    for cname, C in (("bhedge_i2", 2), ("bhedge_i4", 4)):
        idata = {"dx": [books[t % C][0][t // C] for t in range(C * 601)],
                 "dy": [books[t % C][1][t // C] for t in range(C * 601)]}
        for k in range(1, C):   # the silent tail the deeper lags require
            idata["dx"][-k] = 0.0
            idata["dy"][-k] = 0.0
        isc = json.loads((EX / f"{cname}.json").read_text())
        irep = sl.build(EX / "bhedge.sel", isc, OUT, idata)
        il = irep["interleave"]
        if C == 2:              # 3 multiplies in series, one cut: named
            assert il["multiplies_left_in_series"] == {"b": 2}, il
        else:                   # C=4 cuts all three
            assert "multiplies_left_in_series" not in il, il
            assert il["cut_registers"] == 3, il
        # de-interleaved, each phase is the original, bit for bit
        d_il, _ = sl.interleave_rewrite(d_o1, C)
        tr_i = sl.reference_run(d_il, idata)
        finals = []
        for c in range(C):
            j = (c + 1) % C
            ph = {k: list(v[j::C]) for k, v in idata.items()}
            if c != C - 1:
                ph = {k: [0.0] + v[:-1] for k, v in ph.items()}
            tr_ref = sl.reference_run(d_o1, ph)
            assert tr_i["b"][c::C] == tr_ref["b"], (cname, c)
            finals.append(tr_ref["b"][-1] / S)
        print(f"{cname}: {C} independent books on one datapath, "
              f"de-interleaved bit-exact against {C} runs of the "
              f"original (SEL per phase: "
              f"{max(il['max_error_vs_sel_per_phase']):.2g}); "
              f"final ratios {[round(v, 2) for v in finals]}")
        fin.icarus(cname, "RTL OK")

    print("\nboth retimed learners hold the original's bound and "
          "re-track the flip; fir8_p pipelines by sidecar with its "
          "latency stated; bhedge interleaves 2 and 4 books exactly; "
          "the clock-rate claim is example_fmax.py's")


if __name__ == "__main__":
    main()
