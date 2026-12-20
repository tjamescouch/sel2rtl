"""The transformer block from SEL source, against the one written by hand
(THESIS.md T1).

    python3 sel2rtl/src/example_block.py       # first: trains the weights
    python3 sel2rtl/src/example_block_sel.py

examples/slice/block4.sel composes attention, layer norm, a relu MLP and a
readout. slice builds it with the weights example_block.py trained, and the
answers are held to SEL's and to the hand-written block4's, both within the
one bound in the sidecar.

It builds the same program a second time on shared units (THESIS.md T6): the
same integers on two multipliers and two dividers, small enough for the board.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EX = HERE.parent / "examples" / "slice"
OUT = HERE.parent / "out"
sys.path.insert(0, str(HERE))

from sel2rtl import equiv, formal, tools           # noqa: E402
from sel2rtl import slice as sl            # noqa: E402

NAME = "block4_sel"
SHARED = {"multipliers": 2, "dividers": 2}


def scheduled(sc, data, want):
    """The same block on shared units, held to the one-clock build's
    integers, in Icarus and by proof."""
    name = "block4_s"
    sc = {**sc, "name": name, "schedule": SHARED}
    rep = sl.build(EX / "block4.sel", sc, OUT, data)
    at = rep["schedule"]
    d = sl.read_design((EX / "block4.sel").read_text(), sc)
    got = sl.reference_run(d, sl._flatten_streams(sc["streams"], data))
    assert (np.array([got[n] for n, _, _ in d.regs]).T == want).all()
    tools.icarus(name, OUT)
    print(f"{name}: the same integers as the one-clock build, on "
          f"{at['multipliers']} multipliers, {at['dividers']} dividers and "
          f"{at['square_root_units']} square root unit, "
          f"{at['clocks_per_step']} clocks a step")
    # what the board is asked and must answer, in its own integers
    (OUT / f"{name}_ref.json").write_text(json.dumps({
        "frac": d.frac,
        "packets": [{"in": [sl._q(v, d.frac) for v in x],
                     "out": [int(v) for v in y]}
                    for x, y in zip(data["xs"][:2], want[:2])],
        # the last six sequences, for render_block.py
        "tests": want[-6:].tolist()}))
    r = equiv.prove_build(EX / "block4.sel", sc, OUT)
    if tools.proof(r, "proved"):
        assert "exp table" in r["gap"], r
        print(f"{name}: proved, {r['questions']} questions; "
              f"named gap: {r['gap']}")
    tools.planted(name, OUT, "(a0 + t0)", "a0")
    tools.planted(name, OUT, "rm >= rt", "rm > rt")
    tools.planted(name, OUT, "if (u_cm) begin", "if (u_cm | u_oe) begin")
    one = sl._exp_lut(d.frac)[sl.EXPN]       # the named gap: simulation sees it
    tools.planted(name, OUT, f"elut[{sl.EXPN}]={one};",
                  f"elut[{sl.EXPN}]={one + 1};")


def main():
    path = OUT / "block4_ref.json"
    ref = json.loads(path.read_text()) if path.exists() else {}
    if "sweep" not in ref:
        raise SystemExit("run example_block.py first: it trains the weights")
    w = {k: np.array(v) for k, v in ref["weights"].items()}
    sc = json.loads((EX / "block4.json").read_text())
    # example_block.py multiplies rows from the left, SEL columns from the right
    sc["constants"] = {
        "Wq": w["Uq"].T.tolist(), "Wk": w["Wk"].tolist(),
        "Wv": w["Uv"].T.tolist(), "W1": w["U1"].T.tolist(),
        "W2": w["U2"].T.tolist(), "wr": w["wr"].tolist()}
    X = np.array(ref["sweep"]["features"])
    data = {"xs": X.reshape(len(X), -1).tolist()}
    rep = sl.build(EX / "block4.sel", sc, OUT, data)
    bound = rep["error_bound"]
    print(f"{NAME}: {len(X)} sequences, max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {bound}), "
          f"{rep['multipliers_or_tables']} mul/table sites")

    f = sc["format"]["fraction"]
    d = sl.read_map_function((EX / "block4.sel").read_text(), sc["function"],
                             sc["map"], sc["constants"],
                             sc["format"]["width"], f, NAME)

    def answers(design, run):
        got = run(design, sl._flatten_streams(sc["streams"], data))
        return np.array([got[n] for n, _, _ in design.regs]).T

    ints = answers(d, sl.reference_run)
    mine = ints / (1 << f)
    hand = np.array(ref["sweep"]["outs"]) / (1 << ref["frac"])
    numpy_float = np.array(ref["sweep"]["float"])

    def held(got, what):
        gap = float(np.abs(got - hand).max())
        assert gap <= bound, f"{what}: {gap:.3g} from int_block, bound {bound}"
        return gap

    gap = held(mine, NAME)
    print(f"{NAME}: {gap:.2g} from the hand-written integer model on the "
          f"same sequences (bound {bound}); that model is "
          f"{np.abs(hand - numpy_float).max():.2g} from its float answer")
    # SEL's program and example_block.py's numpy are the same function
    same = float(np.abs(answers(d, sl.float_run) - numpy_float).max())
    assert same < 1e-9, same

    # the comparison can fail: a block without its layer norm, its MLP or
    # its attention is not this block
    src = (EX / "block4.sel").read_text()
    for what, old, new in (
            ("no layer norm", "relu(W1 ln(z[i]))", "relu(W1 z[i])"),
            ("no MLP", "z[i] + W2 relu(W1 ln(z[i]))", "z[i]"),
            ("scores not scaled", "sqrt(3)", "1")):
        assert src.count(old) == 1, old
        bad = sl.read_map_function(src.replace(old, new), sc["function"],
                                   sc["map"], sc["constants"],
                                   sc["format"]["width"], f, NAME)
        try:
            held(answers(bad, sl.reference_run) / (1 << f), what)
        except AssertionError as e:
            print(f"planted: {e}")
        else:
            raise SystemExit(f"a wrong block passed: {what}")

    tools.icarus(NAME, OUT)
    one = sl._exp_lut(f)[sl.EXPN]
    tools.planted(NAME, OUT, f"elut[{sl.EXPN}]={one};",
                  f"elut[{sl.EXPN}]={one + 1};")
    r = equiv.prove_emitter(NAME, (OUT / f"{NAME}.v").read_text(), d)
    if tools.proof(r, "gap"):
        assert "exp" in r["why"], r
        print(f"{NAME}: equivalence gap named, not silent: {r['why'][:58]}...")
    # int_block's sums are proved to fit; this build's are not, and say why
    over = formal.prove(EX / "block4.sel", {
        **sc, "formal": {"bounds": {"xs": [-1.0, 1.0]}}}, sc["constants"])
    assert over["status"] == "unprovable", over
    assert "division by a signal" in over["why"], over
    print(f"{NAME}: no-overflow is not proved: {over['why'][:62]}...")

    scheduled(sc, data, ints)
    tools.closing("the transformer block compiles from source; SEL and the "
                  "hand-written integer model both agree "
                  "with it")


if __name__ == "__main__":
    main()
