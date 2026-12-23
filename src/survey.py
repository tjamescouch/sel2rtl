"""survey: run slice's frontend over every .sel file in sel's own
examples corpus and report, function by function, what lowers to a
fixed-point op graph and what is refused -- by name.

    python3 sel2rtl/src/survey.py          # rewrites docs/slice_survey.md

This is the honest form of "arbitrary SEL programs": not a claim, a
generated table. A row that compiles means the STRUCTURE lowers (the
recurrence, its ops, its indexing); building real hardware still needs
a sidecar (word format, streams, data) and the referee checks a build
runs. For a map those can be guessed too, so a map counts as compiling
only when slice.build accepts it: random weights and inputs, with SEL's
own answer within 0.01 on every output. Parameters are guessed by usage -- indexed ones become streams,
bare ones become constants -- so a refusal can name the guess, not the
program; the table says which.
"""
import collections
import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_sel_examples as corpus  # noqa: E402
import example_fmax as fmax  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402
import sel  # noqa: E402
import sel.nodes as N  # noqa: E402
from sel.parser import parse  # noqa: E402

SEL_ROOT = pathlib.Path(sel.__file__).resolve().parent.parent.parent
EXAMPLES = SEL_ROOT / "examples" / "files"


def _uses_index(fn, pname):
    """Is parameter pname ever read as pname[...] inside fn's where/body?"""
    hit = [False]

    def walk(e):
        if e is None or isinstance(e, (str, float, int)):
            return
        if isinstance(e, N.Index) and isinstance(e.base, N.Name) \
                and e.base.id == pname:
            hit[0] = True
        for f in getattr(e, "__dataclass_fields__", {}):
            v = getattr(e, f)
            if isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
            else:
                walk(v)

    walk(fn.body)
    for d in fn.where or []:
        walk(d.body)
    return hit[0]


def candidates(src):
    """(function, has_recurrence) pairs: functions whose where-block
    holds at least one BindIn-indexed definition."""
    mod = parse(src)
    out = []
    for d in mod:
        if getattr(d, "params", None) is None or not getattr(d, "where", None):
            continue
        rec = any(dd.index and isinstance(dd.index[0], (N.BindIn, N.Name))
                  for dd in d.where if dd.index is not None
                  and dd.params is None)
        if rec:
            out.append(d)
    return out


def _is_token_seq(fn, seq_param):
    """Does fn use `seq_param[...]` as an index into another table `Tbl[seq_param[...]]`?"""
    hit = [False]

    def walk(e):
        if e is None or isinstance(e, (str, float, int)):
            return
        if isinstance(e, N.Index):
            for a in e.args:
                if (isinstance(a, N.Index) and isinstance(a.base, N.Name)
                        and a.base.id == seq_param):
                    hit[0] = True
        for f in getattr(e, "__dataclass_fields__", {}):
            v = getattr(e, f)
            if isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
            else:
                walk(v)

    walk(fn.body)
    for d in fn.where or []:
        walk(d.body)
    return hit[0]


def build_map(src, fn_name, length, consts, bound=0.01,
              seq_param="xs", dim=4, is_tokens=False):
    """slice.build on guessed data: three clocks of random sequences, the
    program's own text as SEL's side. Returns the report, or refuses."""
    rng = np.random.default_rng(1)
    if is_tokens or dim is None:
        xs = rng.integers(0, 4, (3, length))
        map_spec = {"length": length, "input": seq_param}
        sz = length
    else:
        xs = rng.uniform(-1, 1, (3, length * dim)).round(4)
        map_spec = {"length": length, "dim": dim, "input": seq_param}
        sz = length * dim
    sidecar = {"name": "probe", "function": fn_name, "constants": consts,
               "map": map_spec,
               "streams": [{"name": seq_param, "size": sz}],
               "format": {"width": 24, "fraction": 16},
               "float_check": {"call": f"{fn_name}({seq_param})",
                               "max_error": bound}}
    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "probe.sel"
        path.write_text(src)
        return sl.build(path, sidecar, pathlib.Path(td),
                        {seq_param: xs.tolist()})


def _map_guess(fn, src, modc_L):
    """Guessed sidecar for a map attempt: sizes 4, random learned
    matrices with their declared shapes, the sequence length capped at 12
    when the program's own L is above 24 (and 4 when absent), and 4 wide."""
    import sel.nodes as NN
    rng = np.random.default_rng(0)
    consts = {}
    modc_all = sl._module_consts(parse(src))
    if isinstance(fn, NN.Module):
        for p in fn.params:
            up = modc_all.get(p.upper())
            consts[p] = (float(up) if isinstance(up, (int, float)) and 1 <= up <= 16
                         else 4.0)
        for t in fn.decls:
            shape = getattr(t, "shape", None) or \
                    getattr(getattr(t, "type", None), "shape", None)
            dims = []
            if isinstance(shape, tuple):
                for dx in shape:
                    v = sl._fold(dx, {k: ("const", v) for k, v in
                                      consts.items()}, {}, {})
                    if v is None or v != int(v):
                        return None
                    dims.append(int(v))
            if len(dims) == 4:
                consts[t.name] = rng.uniform(-0.25, 0.25, dims).round(4).tolist()
            elif len(dims) == 3:
                consts[t.name] = rng.uniform(-0.35, 0.35, dims).round(4).tolist()
            elif len(dims) == 2:
                consts[t.name] = rng.uniform(-0.5, 0.5, dims).round(4).tolist()
            elif len(dims) == 1:
                consts[t.name] = rng.uniform(-0.5, 0.5, dims).round(4).tolist()
            else:
                return None
    if modc_L is not None:
        consts.setdefault("L", float(modc_L))
    return consts


def classify(msg):
    """Fold a refusal message onto its construct, for the summary."""
    for key, label in [
        ("cannot compile the call to", "an uncompiled function"),
        ("cannot compile '", "an uncompiled operator"),
        ("cannot compile a ", "an uncompiled node"),
        ("cannot compile the lag", "a non-constant lag"),
        ("division by a stream", "division by a signal"),
        ("carry the vector whole", "an indexed family"),
        ("indexes; a recurrence carries", "an indexed family"),
        ("has no base case", "a same-step helper"),
        ("used without an index", "a whole-array read"),
        ("shape mismatch", "a shape mismatch"),
        ("neither a stream nor a constant", "a parameter guess"),
        ("unknown name", "a name outside the function"),
        ("does not fold", "a non-constant bound or index"),
        ("only simple name", "computed indexing"),
        ("takes one index", "element indexing"),
        ("samples the input being applied", "a same-step sample"),
        ("refers to the value being computed", "a same-step read"),
        ("sum's body must be scalar", "a vector-bodied sum"),
        ("needs a lo..hi range", "an inferred range"),
        ("must be a constant", "a non-constant base case"),
        ("must fold to constants", "a non-constant base case"),
        ("must be [0] = value", "a shifted base case"),
        ("must share one time index", "two time indexes"),
        ("only indexed definitions", "a plain helper definition"),
        ("is a helper function", "a plain helper definition"),
        ("must be indexed by one position", "a multi-index family"),
        ("must be a constant matrix or vector", "a learned-parameter guess"),
        ("must be a sidecar constant", "a size-parameter guess"),
        ("positional definitions", "no positional answer"),
        ("only a sum over one", "a multi-index sum"),
        ("only a constant matrix", "a function application"),
        ("is a scalar constant and cannot be indexed", "a parameter guess"),
    ]:
        if key in msg:
            return label
    return "other"


def unplaced():
    """The fmax builds whose reports carry no full clock-rate result. A
    rebuild writes a fresh report, so an old figure cannot outlive the
    design it was measured on."""
    missing = []
    for b in fmax.BUILDS:
        path = HERE.parent / "out" / f"{b}_report.json"
        parts = {} if not path.exists() else \
            json.loads(path.read_text()).get("fpga", {}).get("parts", {})
        if not all(
                label in parts and (
                    parts[label].get("fits") is False
                    or len(parts[label]["mhz_per_seed"]) == len(fmax.SEEDS))
                for _, label in fmax.PARTS):
            missing.append(b)
    return missing


def main():
    missing = unplaced()
    if missing:
        raise SystemExit(
            "no clock rate for " + ", ".join(missing) + ": the table would "
            "lose its figures. Run the build drivers, then "
            "src/example_fmax.py, then this; nothing was written")
    corpus.ensure_example_data()
    rows = []
    counts = collections.Counter()
    files = sorted(EXAMPLES.rglob("*.sel"))
    for f in files:
        src = f.read_text()
        try:
            fns = candidates(src)
        except Exception as e:  # noqa: BLE001 -- a parse error is a row
            rows.append((f, "(parse)", f"parse error: {e}"))
            counts["a parse error"] += 1
            continue
        for fn in fns:
            streams = [p for p in fn.params if _uses_index(fn, p)]
            consts = {p: 0.5 for p in fn.params if p not in streams}
            try:
                d = sl.read_function(src, fn.name, streams, consts,
                                     24, 16, "probe")
                rows.append((f, fn.name,
                             f"lowers: {len(d.regs)} register(s), "
                             f"{sl.mul_count(d)} multiplier/table site(s); "
                             "not built, for want of its data"))
                counts["lowers, not built"] += 1
            except sl.Refuse as e:
                # a function that is not a recurrence may be a MAP over
                # positions (THESIS.md T1): try the map frontend with
                # the same guessing spirit before taking the refusal
                import sel.nodes as NN
                lam = getattr(fn, "body", None)
                mappable = (isinstance(fn, NN.Module)
                            and isinstance(lam, NN.Lambda)
                            and len(lam.params) == 1) or \
                           (not isinstance(fn, NN.Module)
                            and fn.params is not None
                            and len(fn.params) == 1)
                done = False
                if mappable:
                    try:
                        seq_p = lam.params[0] if isinstance(fn, NN.Module) else fn.params[0]
                        tok = _is_token_seq(fn, seq_p)
                        dm_g = None if tok else 4
                        modc = sl._module_consts(parse(src))
                        Lg = modc.get("L", 4)
                        Lg = (12 if int(Lg) > 24 else int(Lg)) if not isinstance(Lg, list) else 4
                        g = _map_guess(fn, src, Lg)
                        if g is not None:
                            mspec = {"length": Lg, "input": seq_p}
                            if dm_g is not None:
                                mspec["dim"] = dm_g
                            dmap = sl.read_map_function(
                                src, fn.name, mspec, g, 24, 16, "probe")
                            rep = build_map(src, fn.name, Lg, g,
                                            seq_param=seq_p, dim=dm_g,
                                            is_tokens=tok)
                            rows.append((f, fn.name,
                                         f"compiles (map): "
                                         f"length {Lg}, "
                                         f"{len(dmap.regs)} register(s), "
                                         f"{sl.mul_count(dmap)} "
                                         "multiplier/table site(s); built, "
                                         f"{rep['max_error_vs_sel']:.1g} "
                                         "from SEL"))
                            counts["compiles"] += 1
                            done = True
                    except sl.Refuse as e2:
                        # both refusals are real: the recurrence one and
                        # the map one -- name whichever is sharper, and
                        # keep the other in the row
                        rows.append((f, fn.name,
                                     f"refused: {e2} (as a recurrence: "
                                     f"{e})"))
                        counts[classify(str(e2))] += 1
                        done = True
                if not done:
                    rows.append((f, fn.name, f"refused: {e}"))
                    counts[classify(str(e))] += 1
            except Exception as e:  # noqa: BLE001 -- surveys never crash
                rows.append((f, fn.name, f"error: {type(e).__name__}: {e}"))
                counts["an internal error"] += 1

    total = sum(counts.values())
    lines = [
        "# slice over sel's examples corpus",
        "",
        "Generated by `src/survey.py` -- run it to regenerate; do not edit.",
        "",
        f"Every function with a recurrence in `sel/examples/files` "
        f"({len(files)} files), fed to slice's frontend with its "
        "parameters guessed by usage (indexed -> stream, bare -> "
        "constant 0.5). **A `compiles` row is a build**: random weights and "
        "inputs at Q8.16, every output register within 0.01 of SEL's own "
        "answer. A map row gives the length it was built at, which replaces the "
        "file's own `L`. A `lowers` row reaches the fixed-point op graph only. A refusal names "
        "the first construct slice cannot vouch for -- sometimes that "
        "construct is the parameter guess, not the program.",
        "",
        "`src/check_sel_examples.py` is a different count: "
        f"{corpus.corpus_note(corpus.build_specs())}.",
        "",
        f"## Summary ({total} functions)",
        "",
        "| outcome | functions |",
        "|---|---|",
    ]
    for key, n in counts.most_common():
        lines.append(f"| {key} | {n} |")
    lines += [
        "",
        "## Every function",
        "",
        "| file | function | outcome |",
        "|---|---|---|",
    ]
    for f, fname, msg in rows:
        rel = f.relative_to(EXAMPLES)
        msg = msg.replace("|", "\\|")
        if len(msg) > 140:
            msg = msg[:137] + "..."
        lines.append(f"| {rel} | {fname} | {msg} |")
    # ---- what DOES compile, as built: the shipped corpus's reports
    reports = sorted((HERE.parent / "out").glob("*_report.json"))
    lines += [
        "",
        "## The shipped corpus, as built",
        "",
        "`src/example_slice.py` builds these from .sel + sidecar alone "
        "(reports read from `out/`; every build is held to the integer "
        "reference bit-for-bit in Icarus and to SEL's own float answer). "
        "Clock rates are register-to-register medians of three "
        "place-and-route seeds from `src/example_fmax.py` (yosys "
        "synth_ecp5 + nextpnr-ecp5, LFE5U-25F speed 6 / LFE5U-85F "
        "speed 8), which CI holds to committed floors; a build that "
        "does not fit a part says so by name, and one that is not "
        "clock-rate bound is not placed (--):",
        "",
        "| build | mode | format | steps | registers | mul/table sites "
        "| max error vs SEL | MULT18X18D | MHz 25F-6 | MHz 85F-8 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def _mhz(j, label):
        # clock rate from example_fmax.py's "fpga" key: the median of
        # three place-and-route seeds, or the named does-not-fit
        e = j.get("fpga", {}).get("parts", {}).get(label)
        if e is None:
            return "--"
        if not e.get("fits", True):
            return "does not fit"
        return f"{e['median_mhz']:.0f}"

    for r in reports:
        j = json.loads(r.read_text())
        mult = j.get("fpga", {}).get("parts", {}).get("85F-8", {})
        lines.append(
            f"| {j['name']} | {j['mode']} | Q{j['width'] - j['fraction']}."
            f"{j['fraction']} | {j['steps']} | "
            f"{j.get('register_words', len(j['registers']))} | "
            f"{j['multipliers_or_tables']} | {j['max_error_vs_sel']:.2g} | "
            f"{mult.get('mult18', '--')} | {_mhz(j, '25F-6')} | "
            f"{_mhz(j, '85F-8')} |")
    if not reports:
        lines.append("| (run example_slice.py first) | | | | | | |")

    out = HERE.parent / "docs" / "slice_survey.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"{total} functions surveyed; "
          f"{counts['compiles']} compile; wrote {out.relative_to(HERE.parent)}")
    for key, n in counts.most_common(8):
        print(f"  {key}: {n}")


if __name__ == "__main__":
    main()
