"""schedule: run one op graph over a few shared units in many clocks.

docs/schedules.md is the design. `plan` gives every operation a unit and a
clock and packs the answer into one ROM row per clock; slice.py writes the
machine that obeys those rows. Nothing here writes Verilog.

`clock` is the machine itself, one clock of it, over any arithmetic:
  - Ints: the integer simulator;
  - Syms: canonical forms, which `check` compares with the op graph. The rows
    are all it reads, so it does not trust the planner;
  - equiv.prove_scheduled reads the Syms run clock by clock and asks z3
    whether the emitted Verilog does the same.
"""
from __future__ import annotations

import collections
import dataclasses
import heapq

from . import slice as sl

CMP = {"relu": 0, "step": 1, "floor": 2, "zgate": 3}
MAX_WORDS = 1024                 # one ECP5 block RAM is 1024 words of 18 bits


# ------------------------------------------------------------- the ROM row
def fields(lanes: int, dividers: int, w: int, ab: int, sb: int, lb: int,
           ob: int, roots: int = 0, kb: int = 0) -> list[tuple[str, int]]:
    """(name, bits) of one row, lowest bits first. A row acts during one
    clock; an operation's fields sit in the rows its pipeline stages reach."""
    out = []
    for k in range(lanes):
        out += [(f"xa{k}", ab), (f"ya{k}", ab),        # read addresses
                (f"kc{k}", 1), (f"kv{k}", w),          # next clock: y is kv
                (f"pl{k}", 1), (f"sg{k}", 1), (f"fr{k}", 1)]
        #        plain term    subtract it   first term: clock after that
    out += [("pa", ab), ("qa", ab), ("co", 2)]         # the other units' reads
    out += [(f"ds{i}", 1) for i in range(dividers)]    # divider i starts
    out += [("rs", 1)] * roots                         # the root unit starts
    if kb:                       # the pick unit: its read, then next clock
        out += [("ka", ab), ("kf", 1), ("kg", 1), ("ki", kb)]
        #                   first value  a later one, at position ki
    out += [("we", 1), ("wa", ab), ("ws", sb), ("ls", lb),
            ("oe", 1), ("oi", ob), ("cm", 1)]
    return out


def _bits(n: int) -> int:
    return max(1, (n - 1).bit_length())


@dataclasses.dataclass
class Plan:
    d: object                    # the Design
    lanes: int
    dividers: int
    rows: list                   # one int per clock
    layout: list                 # fields(...)
    sources: list                # ("in" | "reg", name, delay), by ls
    words: int                   # memory words in use
    ab: int
    busy: dict                   # unit -> share of clocks in use
    roots: int = 0               # 1 when the program takes square roots
    picks: int = 0               # 1 when the program takes a top

    @property
    def clocks(self) -> int:
        """From the clock that takes `start` to the one that shows `done`."""
        return len(self.rows) + 2

    def report(self) -> dict:
        return {"multipliers": self.lanes, "dividers": self.dividers,
                "clocks_per_step": self.clocks, "memory_words": self.words,
                **({"square_root_units": 1} if self.roots else {}),
                **({"pick_units": 1} if self.picks else {}),
                "rom_bits": len(self.rows) * sum(b for _, b in self.layout),
                "share_of_clocks_busy": self.busy}

    def decode(self, row: int) -> dict:
        out = {}
        for name, bits in self.layout:
            out[name] = row & ((1 << bits) - 1)
            row >>= bits
        return out

    def div_clocks(self) -> int:
        return self.d.width + self.d.frac

    def root_clocks(self) -> int:
        """One bit of the root a clock: x << F has at most w + F - 1 bits."""
        return (self.d.width + self.d.frac) // 2

    # write-select codes
    def sel(self, unit: str, k: int = 0) -> int:
        return {"lane": k, "div": self.lanes + k,
                "tab": self.lanes + self.dividers,
                "cmp": self.lanes + self.dividers + 1,
                "load": self.lanes + self.dividers + 2,
                "root": self.lanes + self.dividers + 3,
                "pick": self.lanes + self.dividers + 4}[unit]


# ------------------------------------------------------- graph -> operations
class _Node:
    __slots__ = ("kind", "a", "b")

    def __init__(self, kind, a=None, b=None):
        self.kind, self.a, self.b = kind, a, b


_HANDLED = {"const", "in", "reg", "add", "sub", "mul", "neg", "exp", "div",
            "sqrt",
            *CMP}


def _share(d) -> list:
    """The registers' next values as a graph in which equal subtrees are one
    node, so each value is computed once."""
    w, f = d.width, d.frac
    table, memo, tops = {}, {}, {}

    def go(op):
        if not isinstance(op, sl.Op):
            return op
        if id(op) in memo:
            return memo[id(op)]
        if op.kind not in _HANDLED:
            raise sl.Refuse(f"a scheduled build has no unit for '{op.kind}' "
                            "yet; remove \"schedule\" to build it unrolled")
        if op.kind == "const":
            key = ("const", sl._mask(sl._q(op.a, f), w), None)
            node = key
        elif op.kind in ("in", "reg"):
            key = (op.kind, op.a, op.b or 0)
            node = key
        else:
            a, b = go(op.a), go(op.b)
            node = (op.kind, a, b)
            key = (op.kind, id(a) if isinstance(a, _Node) else a,
                   id(b) if isinstance(b, _Node) else b)
        if key not in table:
            table[key] = _Node(*node)
        memo[id(op)] = table[key]
        among = sl.top_values(op)
        if among is not None and table[key] not in tops:
            tops[table[key]] = [go(v) for v in among]
        return memo[id(op)]

    regs = [(n, go(op)) for n, op, _ in d.regs]
    return regs, tops


def _kids(n):
    return [x for x in (n.a, n.b) if isinstance(x, _Node)]


def _operations(d):
    """(ops, outputs, sources). ops: node -> (unit, terms or operands). A lane
    operation is a list of (sign, y, x): y alone, or x * y; y may be an int
    constant, and everything else is a node held in memory."""
    w, f = d.width, d.frac
    regs, tops = _share(d)
    uses, seen, stack = collections.Counter(), set(), []
    for _, n in regs:
        uses[n] += 1
        stack.append(n)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        for k in _kids(n):
            uses[k] += 1
            stack.append(k)

    ops, held, sources = {}, {}, []

    def hold(v: int):
        """A constant that a unit reads from memory."""
        if v not in held:
            held[v] = _Node("const", v)
            ops[held[v]] = ("lane", [(1, v, None)])
        return held[v]

    def word(n):
        return hold(n.a) if n.kind == "const" else n

    def terms(n, sign, root):
        if n in tops:
            return [(sign, n, None)]
        if n.kind in ("add", "sub", "neg") and (root or uses[n] == 1):
            if n.kind == "neg":
                return terms(n.a, -sign, False)
            return (terms(n.a, sign, False)
                    + terms(n.b, sign if n.kind == "add" else -sign, False))
        if n.kind == "mul" and (root or uses[n] == 1):
            a, b = n.a, n.b
            if a.kind == "const":
                a, b = b, a
            if a.kind == "const":
                v = sl._mask((a.a * b.a + (1 << (f - 1))) >> f, w)
                return [(sign, v, None)]
            return [(sign, b.a if b.kind == "const" else b, a)]
        return [(sign, n.a if n.kind == "const" else n, None)]

    todo = [n for _, n in regs]
    while todo:
        n = todo.pop()
        if n in ops or n.kind == "const":
            continue
        if n.kind in ("in", "reg"):
            src = (n.kind, n.a, n.b)
            if src not in sources:
                sources.append(src)
            ops[n] = ("load", src)
            continue
        if n in tops:
            ops[n] = ("pick", [word(k) for k in tops[n]])
            todo += ops[n][1]
            continue
        if n.kind in ("add", "sub", "neg", "mul"):
            ts = terms(n, 1, True)
            ops[n] = ("lane", ts)
            todo += [x for _, y, x in ts if x is not None]
            todo += [y for _, y, _ in ts if isinstance(y, _Node)]
        else:
            unit = {"div": "div", "exp": "tab", "sqrt": "root"}.get(n.kind, "cmp")
            args = [word(k) for k in _kids(n)]
            ops[n] = (unit, args)
            todo += args

    # a register that is an input, a constant, or the same value as another
    # register still needs a write of its own
    outs, taken = [], set()
    for name, n in regs:
        if n.kind in ("in", "reg", "const") or n in taken:
            copy = _Node("copy", n)
            ops[copy] = ("lane", [(1, n.a if n.kind == "const" else n, None)])
            n = copy
        taken.add(n)
        outs.append((name, n))
    return ops, outs, sources


def _needs(op):
    unit, what = op
    if unit == "load":
        return set()
    if unit == "lane":
        return ({x for _, _, x in what if x is not None}
                | {y for _, y, _ in what if isinstance(y, _Node)})
    return set(what)


def _count(spec, key):
    v = spec.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise sl.Refuse(f"schedule: {key} is {v!r}, not a whole number >= 1")
    return v


def plan(d, spec: dict) -> Plan:
    """Longest path first: at each clock every free unit takes the ready
    operation with the most work still behind it."""
    if not isinstance(spec, dict) or set(spec) != {"multipliers", "dividers"}:
        raise sl.Refuse('schedule takes exactly "multipliers" and "dividers"')
    N, D = _count(spec, "multipliers"), _count(spec, "dividers")
    w = d.width
    n_div = w + d.frac
    ops, outs, sources = _operations(d)
    if not any(u == "div" for u, _ in ops.values()):
        D = 0                    # no divide in the program: build none
    roots = int(any(u == "root" for u, _ in ops.values()))
    picks = int(any(u == "pick" for u, _ in ops.values()))
    words = len(ops)
    if words > MAX_WORDS:
        raise sl.Refuse(f"this schedule keeps {words} values and the memory "
                        f"holds {MAX_WORDS}")

    # rows from the one that reads the last operand to the one that writes
    wait = {"lane": 3, "tab": 3, "cmp": 2, "div": n_div + 2, "load": 0,
            "root": (w + d.frac) // 2 + 2, "pick": 2}
    order = {n: i for i, n in enumerate(ops)}
    needs = {n: _needs(op) for n, op in ops.items()}
    succ = collections.defaultdict(list)
    for n, ds in needs.items():
        for x in ds:
            succ[x].append(n)
    size = {n: len(op[1]) if op[0] in ("lane", "pick") else 1
            for n, op in ops.items()}

    left = {n: len(succ[n]) for n in ops}
    behind, ready = {}, [n for n in ops if left[n] == 0]
    while ready:
        n = ready.pop()
        behind[n] = (size[n] + wait[ops[n][0]]
                     + max((behind[s] for s in succ[n]), default=0))
        for x in needs[n]:
            left[x] -= 1
            if left[x] == 0:
                ready.append(x)
    assert len(behind) == len(ops), "the op graph has a cycle"

    queue = collections.defaultdict(list)        # unit -> ready operations
    pend = {n: len(needs[n]) for n in ops}
    arrive = collections.defaultdict(list)       # row -> operations now ready

    def push(n):
        heapq.heappush(queue[ops[n][0]], (-behind[n], order[n], n))

    for n in ops:
        if pend[n] == 0:
            push(n)
    writes, start, unit_of = {}, {}, {}
    # a divider or the root unit holds its result until the port is free
    lane_free, free = [0] * N, {"div": [0] * D, "root": [0] * roots}
    pick_free = 0

    def place(n, t, k, at):
        assert at not in writes
        writes[at], start[n], unit_of[n] = n, t, k
        for s in succ[n]:
            pend[s] -= 1
            ready_at[s] = max(ready_at[s], at + 1)
            if pend[s] == 0:
                arrive[ready_at[s]].append(s)

    ready_at = collections.Counter()

    def take(unit, t):
        """The most urgent ready operation whose write finds the port free."""
        skipped, got = [], None
        while queue[unit]:
            e = heapq.heappop(queue[unit])
            if t + size[e[2]] - 1 + wait[unit] not in writes:
                got = e
                break
            skipped.append(e)
        for e in skipped:
            heapq.heappush(queue[unit], e)
        return got

    t, placed = 0, 0
    while placed < len(ops):
        for n in arrive.pop(t, ()):
            push(n)
        for k in range(N):
            if lane_free[k] <= t and (e := take("lane", t)):
                n = e[2]
                place(n, t, k, t + size[n] - 1 + wait["lane"])
                lane_free[k] = t + size[n]
                placed += 1
        # the pick unit has a read port of its own, one value a clock
        if picks and pick_free <= t and (e := take("pick", t)):
            n = e[2]
            place(n, t, 0, t + size[n] - 1 + wait["pick"])
            pick_free = t + size[n]
            placed += 1
        # the other units share one pair of read ports: one start per clock
        best = None
        for unit in ("div", "root", "tab", "cmp"):
            if unit in free and not any(x <= t for x in free[unit]):
                continue
            if unit in free:
                e = heapq.heappop(queue[unit]) if queue[unit] else None
            else:
                e = take(unit, t)
            if e and (best is None or e < best[1]):
                if best:
                    heapq.heappush(queue[best[0]], best[1])
                best = (unit, e)
            elif e:
                heapq.heappush(queue[unit], e)
        if best:
            unit, (_, _, n) = best
            k, at = 0, t + wait[unit]
            if unit in free:
                k = next(i for i, x in enumerate(free[unit]) if x <= t)
                while at in writes:
                    at += 1
                free[unit][k] = at
            place(n, t, k, at)
            placed += 1
        if queue["load"] and t not in writes:
            n = heapq.heappop(queue["load"])[2]
            place(n, t, 0, t)
            placed += 1
        t += 1

    total = max(writes) + 2                      # the last row commits
    ab, sb = _bits(words), _bits(N + D + (5 if picks else 3 + roots))
    lb, ob = _bits(len(sources) or 1), _bits(len(outs))
    kb = _bits(max((size[n] for n in ops if ops[n][0] == "pick"),
                   default=1)) if picks else 0
    if kb > w:
        raise sl.Refuse(f"top over more than {1 << w} values does not fit "
                        f"a {w}-bit word")
    layout = fields(N, D, w, ab, sb, lb, ob, roots, kb)
    p = Plan(d, N, D, [], layout, sources, words, ab, {}, roots, picks)
    rows = [collections.defaultdict(int) for _ in range(total)]
    out_ix = {n: i for i, (_, n) in enumerate(outs)}
    for at, n in writes.items():
        unit, what = ops[n]
        s, k, r = start[n], unit_of[n], rows
        r[at].update(we=1, wa=order[n], ws=p.sel(unit, k))
        if n in out_ix:
            r[at].update(oe=1, oi=out_ix[n])
        if unit == "load":
            r[at]["ls"] = sources.index(what)
        elif unit == "pick":
            for i, v in enumerate(what):
                r[s + i]["ka"] = order[v]
                r[s + i + 1]["kf" if i == 0 else "kg"] = 1
                r[s + i + 1]["ki"] = i
        elif unit == "lane":
            for i, (sign, y, x) in enumerate(what):
                if x is not None:
                    r[s + i][f"xa{k}"] = order[x]
                if isinstance(y, int):
                    r[s + i + 1][f"kc{k}"] = 1
                    r[s + i + 1][f"kv{k}"] = y & ((1 << w) - 1)
                else:
                    r[s + i][f"ya{k}"] = order[y]
                r[s + i + 2][f"pl{k}"] = int(x is None)
                r[s + i + 2][f"sg{k}"] = int(sign < 0)
                r[s + i + 2][f"fr{k}"] = int(i == 0)
        else:
            r[s]["pa"] = order[what[0]]
            if len(what) > 1:
                r[s]["qa"] = order[what[1]]
            if unit == "div":
                r[s + 1][f"ds{k}"] = 1
            elif unit == "root":
                r[s + 1]["rs"] = 1
            elif unit == "cmp":
                r[s + 1]["co"] = CMP[n.kind]
    rows[-1]["cm"] = 1
    for r in rows:
        v, at = 0, 0
        for name, bits in layout:
            assert 0 <= r[name] < (1 << bits), (name, r[name])
            v |= r[name] << at
            at += bits
        p.rows.append(v)
    p.busy = {"multipliers": round(sum(size[n] for n in ops
                                       if ops[n][0] == "lane")
                                   / (N * total), 3)}
    if D:
        p.busy["dividers"] = round(
            (n_div + 2) * sum(1 for u, _ in ops.values() if u == "div")
            / (D * total), 3)
    return p


# ---------------------------------------------------------------- arithmetic
class Ints:
    """The reference's own integer operations."""

    def __init__(self, d, at=None):
        self.w, self.f = d.width, d.frac
        self.lut = sl._exp_lut(self.f)
        self.at = at or {}       # source -> its value this step

    def const(self, v):
        return v

    def src(self, s):
        return self.at[s]

    def add(self, a, b):
        return sl._mask(a + b, self.w)

    def sub(self, a, b):
        return sl._mask(a - b, self.w)

    def mul(self, a, b):
        return sl._mask((a * b + (1 << (self.f - 1))) >> self.f, self.w)

    def relu(self, a):
        return a if a > 0 else 0

    def step(self, a):
        return (1 << self.f) if a > 0 else 0

    def floor(self, a):
        return sl._mask((a >> self.f) << self.f, self.w)

    def zgate(self, a, b):
        return 0 if a == 0 else b

    def exp(self, a):
        t = a - sl._q(sl.EXPLO, self.f)
        return self.lut[0 if t < 0 else sl._exp_idx(t, self.f)]

    def sqrt(self, a):
        return sl._sqrt_q(a, self.f)

    def div(self, a, b):
        if b == 0:
            return 0
        q = abs(a << self.f) // abs(b)
        return sl._mask(q if (a >= 0) == (b >= 0) else -q, self.w)


class Syms(Ints):
    """The same operations on canonical forms. A form is a small int naming
    one entry of `table`: a sum of atoms with coefficients mod 2^w plus a
    constant, or one atom. Addition wraps, so reordering a sum is exact; a
    product is an atom, because rounding does not distribute over addition."""

    def __init__(self, d):
        super().__init__(d)
        self.table, self.ids = [], {}

    def _id(self, form):
        if form not in self.ids:
            self.ids[form] = len(self.table)
            self.table.append(form)
        return self.ids[form]

    def _sum(self, parts, k):
        m = 1 << self.w
        parts = tuple(sorted((a, c % m) for a, c in parts.items() if c % m))
        k %= m
        if not k and len(parts) == 1 and parts[0][1] == 1:
            return parts[0][0]
        return self._id(("sum", parts, k))

    def _open(self, i):
        form = self.table[i]
        if form[0] == "sum":
            return dict(form[1]), form[2]
        return {i: 1}, 0

    def value(self, i):
        """The integer a form stands for, when it is a constant."""
        form = self.table[i]
        if form[0] == "sum" and not form[1]:
            return sl._mask(form[2], self.w)
        return None

    def _combine(self, a, b, s):
        pa, ka = self._open(a)
        pb, kb = self._open(b)
        for x, c in pb.items():
            pa[x] = pa.get(x, 0) + s * c
        return self._sum(pa, ka + s * kb)

    def const(self, v):
        return self._id(("sum", (), v % (1 << self.w)))

    def src(self, s):
        return self._id(("src", s))

    def add(self, a, b):
        return self._combine(a, b, 1)

    def sub(self, a, b):
        return self._combine(a, b, -1)

    def mul(self, a, b):
        va, vb = self.value(a), self.value(b)
        if va is not None and vb is not None:
            return self.const(super().mul(va, vb))
        return self._id(("mul", min(a, b), max(a, b)))

    def relu(self, a):
        return self._id(("relu", a))

    def step(self, a):
        va = self.value(a)
        if va is not None:
            return self.const(super().step(va))
        return self._id(("step", a))

    def floor(self, a):
        return self._id(("floor", a))

    def zgate(self, a, b):
        va = self.value(a)
        if self.value(b) == 0 or va == 0:
            return self.const(0)             # zero either way
        if va is not None:
            return b
        return self._id(("zgate", a, b))

    def exp(self, a):
        return self._id(("exp", a))

    def sqrt(self, a):
        return self._id(("sqrt", a))

    def div(self, a, b):
        return self._id(("div", a, b))


# --------------------------------------------------------------- the machine
def idle(p: Plan) -> dict:
    """Every register of the datapath; None is a value nobody may use."""
    return {"x": [None] * p.lanes, "y": [None] * p.lanes,
            "p": [None] * p.lanes, "y2": [None] * p.lanes,
            "acc": [None] * p.lanes, "P": None, "Q": None, "cmp": None,
            "ix": None, "tab": None, "div": [None] * p.dividers,
            "root": None, "pv": None, "pk": None,
            "mem": {}, "o": {}}


def link(A, best, idx, x, i: int):
    """One link of top's chain, as slice lowers it: x at position i takes
    the place when it exceeds the best so far. Written in the chain's own
    operations, so the forms it makes are the chain's forms."""
    gt = A.step(A.sub(x, best))
    nz = A.add(A.step(gt), A.step(A.sub(A.const(0), gt)))
    z = A.sub(A.const(sl._mask(sl._q(1.0, A.f), A.w)), nz)
    at = A.const(sl._mask(sl._q(float(i), A.f), A.w))
    return (A.add(A.zgate(gt, x), A.zgate(z, best)),
            A.add(A.zgate(gt, at), A.zgate(z, idx)))


def clock(p: Plan, s: dict, u: dict, A) -> dict:
    """One clock: the registers after it, from those before it and row u."""
    none = lambda g, *v: None if any(x is None for x in v) else g(*v)  # noqa: E731
    n = {k: list(v) if isinstance(v, list) else v for k, v in s.items()}
    mem = s["mem"]
    for k in range(p.lanes):
        n["x"][k], n["y"][k] = mem.get(u[f"xa{k}"]), mem.get(u[f"ya{k}"])
        y = (A.const(sl._mask(u[f"kv{k}"], p.d.width)) if u[f"kc{k}"]
             else s["y"][k])
        n["p"][k] = none(lambda a, b: (a, b), s["x"][k], y)
        n["y2"][k] = y
        t = (s["y2"][k] if u[f"pl{k}"]
             else none(lambda ab: A.mul(*ab), s["p"][k]))
        base = A.const(0) if u[f"fr{k}"] else s["acc"][k]
        n["acc"][k] = none(A.sub if u[f"sg{k}"] else A.add, base, t)
    n["P"], n["Q"] = mem.get(u["pa"]), mem.get(u["qa"])
    n["cmp"] = [lambda: none(A.relu, s["P"]), lambda: none(A.step, s["P"]),
                lambda: none(A.floor, s["P"]),
                lambda: none(A.zgate, s["P"], s["Q"])][u["co"]]()
    n["ix"] = s["P"]
    n["tab"] = none(A.exp, s["ix"])
    last = p.div_clocks()
    for i in range(p.dividers):
        was = s["div"][i]        # (a, b, bits done)
        if u[f"ds{i}"]:
            n["div"][i] = none(lambda a, b: (a, b, 0), s["P"], s["Q"])
        elif was and was[2] < last:
            n["div"][i] = (*was[:2], was[2] + 1)
    if p.picks:
        n["pv"] = mem.get(u["ka"])
        if u["kf"]:
            n["pk"] = none(lambda v: (v, A.const(0)), s["pv"])
        elif u["kg"]:
            n["pk"] = none(lambda v, bk: link(A, *bk, v, u["ki"]),
                           s["pv"], s["pk"])
    was = s["root"]              # (a, bits done)
    if p.roots and u["rs"]:
        n["root"] = none(lambda a: (a, 0), s["P"])
    elif was and was[1] < p.root_clocks():
        n["root"] = (was[0], was[1] + 1)
    if u["we"] or u["oe"]:
        ws = u["ws"]
        if ws < p.lanes:
            v = s["acc"][ws]
        elif ws < p.lanes + p.dividers:
            was = s["div"][ws - p.lanes]
            v = A.div(*was[:2]) if was and was[2] == last else None
        elif p.roots and ws == p.sel("root"):
            was = s["root"]
            v = (A.sqrt(was[0]) if was and was[1] == p.root_clocks()
                 else None)
        elif p.picks and ws == p.sel("pick"):
            v = s["pk"][1] if s["pk"] else None
        else:
            v = {p.sel("tab"): s["tab"], p.sel("cmp"): s["cmp"],
                 p.sel("load"): A.src(p.sources[u["ls"]])
                 if p.sources else None}[ws]
        if v is None:
            raise AssertionError("a row writes a result that is not there")
        if u["we"]:
            n["mem"] = {**mem, u["wa"]: v}
        if u["oe"]:
            n["o"] = {**s["o"], u["oi"]: v}
    return n


def run(p: Plan, A):
    """The datapath before every row and after the last: len(rows) + 1."""
    s = idle(p)
    yield s
    for r in p.rows:
        s = clock(p, s, p.decode(r), A)
        yield s


def step_ints(p: Plan, values: dict) -> list:
    """One program step in integers, by the rows alone."""
    for s in run(p, Ints(p.d, values)):
        pass
    return [s["o"][i] for i in range(len(p.d.regs))]


def check(p: Plan) -> None:
    """The rows compute the op graph: equal canonical forms, for every input
    and every register value at once."""
    A = Syms(p.d)
    for s in run(p, A):
        pass
    memo = {}

    def form(op):
        if id(op) in memo:
            return memo[id(op)]
        k = op.kind
        if k == "const":
            v = A.const(sl._mask(sl._q(op.a, A.f), A.w))
        elif k in ("in", "reg"):
            v = A.src((k, op.a, op.b or 0))
        elif k == "neg":
            v = A.sub(A.const(0), form(op.a))
        elif k in ("relu", "step", "floor", "exp", "sqrt"):
            v = getattr(A, k)(form(op.a))
        else:
            v = getattr(A, k)(form(op.a), form(op.b))
        memo[id(op)] = v
        return v

    for i, (name, op, _) in enumerate(p.d.regs):
        if s["o"].get(i) != form(op):
            raise AssertionError(f"the schedule does not compute '{name}'")
    if not p.decode(p.rows[-1])["cm"] or any(
            p.decode(r)["cm"] for r in p.rows[:-1]):
        raise AssertionError("the registers must change on the last row only")
