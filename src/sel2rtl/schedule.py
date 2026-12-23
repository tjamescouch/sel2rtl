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
MAX_WORDS = 4096                 # four ECP5 block RAMs of 1024 words a read port


# ------------------------------------------------------------- the ROM row
def fields(lanes: int, dividers: int, w: int, ab: int, sb: int, lb: int,
           ob: int, roots: int = 0, kb: int = 0,
           tb: int = 0, rom: tuple = (),
           kb2: int = 0) -> list[tuple[str, int]]:
    """(name, bits) of one row, lowest bits first. A row acts during one
    clock; an operation's fields sit in the rows its pipeline stages reach."""
    out = []
    for k in range(lanes):
        # read addresses; ya is a word of the memory, or of the weights
        out += [(f"xa{k}", ab), (f"ya{k}", max(ab, kb2)),
                (f"kc{k}", 1),                   # next clock: y is the weight
                (f"pl{k}", 1), (f"sg{k}", 1), (f"fr{k}", 1)]
        #        plain term    subtract it   first term: clock after that
    out += [("pa", ab), ("qa", ab), ("co", 2)]         # the other units' reads
    out += [(f"ds{i}", 1) for i in range(dividers)]    # divider i starts
    out += [("rs", 1)] * roots                         # the root unit starts
    if kb:                       # the pick unit: its read, then next clock
        out += [("ka", ab), ("kf", 1), ("kg", 1), ("ki", kb)]
        #                   first value  a later one, at position ki
    if tb:                       # the table port, a clock after its reads
        out += [("tk", 1), ("td", 1), ("tr", tb),  # keep the address: the
                #  row is the word on the second port, or the number tr
                ("tg", 1), ("tw", 1)]  # then read the entry, or write it
    if rom:                      # a constant table: where its row starts,
        out += [("rb", rom[0]), ("rl", rom[1])]        # and how long it is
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
    table: dict = None           # name, k, m, base: state kept in a memory
    rom: tuple = ()              # constant tables end to end; word 0 is 0
    weights: tuple = ()          # the constants the lanes multiply and add

    def plain(self) -> list:
        """The registers that are registers: every one outside the table."""
        if not self.table:
            return self.d.regs
        return [r for r in self.d.regs if self.entry(r[0]) is None]

    def tbits(self) -> int:
        """The width of the table's address."""
        return _bits(self.table["k"] * self.table["m"])

    def entry(self, reg: str):
        """Which entry of the table a register is, or None."""
        t = self.table
        if t and reg.startswith(t["name"] + "__"):
            return int(reg[len(t["name"]) + 2:])
        return None

    @property
    def clocks(self) -> int:
        """From the clock that takes `start` to the one that shows `done`."""
        return len(self.rows) + 2

    def report(self) -> dict:
        return {"multipliers": self.lanes, "dividers": self.dividers,
                "clocks_per_step": self.clocks, "memory_words": self.words,
                **({"square_root_units": 1} if self.roots else {}),
                **({"pick_units": 1} if self.picks else {}),
                **({"table_words": self.table["k"] * self.table["m"]}
                   if self.table else {}),
                **({"constant_table_words": len(self.rom)} if self.rom else {}),
                **({"weight_words": len(self.weights)} if self.weights else {}),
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
                "pick": self.lanes + self.dividers + 4,
                "fetch": self.lanes + self.dividers + 5,
                "rom": self.lanes + self.dividers + 6}[unit]


# ------------------------------------------------------- graph -> operations
class _Node:
    __slots__ = ("kind", "a", "b")

    def __init__(self, kind, a=None, b=None):
        self.kind, self.a, self.b = kind, a, b


_HANDLED = {"const", "in", "reg", "add", "sub", "mul", "neg", "exp", "div",
            "sqrt", "rom",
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

    def mk(kind, a=None, b=None):
        """The one node of this kind over these, made if it is new."""
        key = (kind, id(a) if isinstance(a, _Node) else a,
               id(b) if isinstance(b, _Node) else b)
        if key not in table:
            table[key] = _Node(kind, a, b)
        return table[key]

    regs = [(n, go(op)) for n, op, _ in d.regs]
    return regs, tops, mk


def _tables(d, name: str, regs, tops, mk):
    """docs/tables.md: the matrix recurrence `name` as a memory. Its reads
    become fetches and its writes stores; what does not qualify is refused
    by name. Nothing here is trusted: `check` compares what the rows make
    of this with the op graph, entry by entry."""
    w, f = d.width, d.frac
    q = lambda v: sl._mask(sl._q(float(v), f), w)  # noqa: E731
    one, pre = q(1), name + "__"
    ents = [(n, node) for n, node in regs if n.startswith(pre)]
    E = len(ents)
    if not E or [n for n, _ in ents] != [f"{pre}{e}" for e in range(E)]:
        raise sl.Refuse(f"tables: '{name}' is not a matrix recurrence of "
                        "this program")
    if any(n in d.rdelay for n, _ in ents):
        raise sl.Refuse(f"the table '{name}' is read more than one step back")
    whole = {q(j): j for j in range(1, (((1 << (w - 1)) - 1) >> f) + 1)}
    mine = {id(mk("reg", n, 0)): e for e, (n, _) in enumerate(ents)}

    def entry(n):
        """(x, j) when n is entry j of onehot(x, ...) as slice lowers it."""
        if not isinstance(n, _Node) or n.kind != "zgate" or n.b.kind != "step":
            return None
        up, lo = n.b.a, n.a
        if not (up.kind == "sub" and up.a.kind == "const" and up.a.a in whole):
            return None
        x, j = up.b, whole[up.a.a] - 1
        if j == 0:
            ok = (lo.kind == "step" and lo.a.kind == "sub" and lo.a.a is x
                  and lo.a.b.kind == "const" and lo.a.b.a == q(-1))
        else:
            c = lo.b.a if lo.kind == "sub" and lo.b.kind == "step" else None
            ok = (c is not None and lo.a.kind == "const" and lo.a.a == one
                  and c.kind == "sub" and c.a.kind == "const"
                  and c.a.a == q(j) and c.b is x)
        return (x, j) if ok else None

    def factor(n):
        """(the other factor, an onehot entry) of a product, or None."""
        if isinstance(n, _Node) and n.kind == "mul":
            for other, o in ((n.a, n.b), (n.b, n.a)):
                e = entry(o)
                if e:
                    return other, e
        return None

    def split(n):
        """(amount, onehot entry, constant factor or None) of a change."""
        got = factor(n)
        if got:
            return (*got, None)
        if n.kind == "mul":
            for c, rest in ((n.a, n.b), (n.b, n.a)):
                got = factor(rest) if c.kind == "const" else None
                if got:
                    return (*got, c)
        return None

    no = (f"the table '{name}' qualifies when every entry is its old value "
          "plus or minus a change in one column, `... * onehot(c, m)`; ")
    wr = []                      # per entry: None, or (sign, amount, x, j, c)
    for n, node in ents:
        me = mk("reg", n, 0)
        if node is me:
            wr.append(None)
            continue
        if node.kind in ("add", "sub") and node.a is me:
            sign, change = (1 if node.kind == "add" else -1), node.b
        elif node.kind == "add" and node.b is me:
            sign, change = 1, node.a
        else:
            raise sl.Refuse(no + f"'{n}' is not written that way")
        got = split(change)
        if not got:
            raise sl.Refuse(no + f"'{n}' is not written that way")
        wr.append((sign, got[0], *got[1], got[2]))
    live = [x for x in wr if x]
    if not live:
        raise sl.Refuse(f"the table '{name}' is never written: a constant "
                        "table is a ROM, which a schedule does not build yet")
    m = max(x[3] for x in live) + 1
    if E % m or any(x and x[3] != e % m for e, x in enumerate(wr)) \
            or len({id(x[2]) for x in live}) != 1:
        raise sl.Refuse(f"the table '{name}' is written at more than one "
                        "column in a step")
    k, x = E // m, live[0][2]
    rows = []                    # per row: None, or (sign, amount, c)
    for i in range(k):
        r = wr[i * m:(i + 1) * m]
        if all(v is None for v in r):
            rows.append(None)
            continue
        if any(v is None for v in r) or len(
                {(v[0], id(v[1]), id(v[4])) for v in r}) != 1:
            raise sl.Refuse(no + f"row {i} changes by column")
        rows.append((r[0][0], r[0][1], r[0][4]))

    def read(n):
        """(row, x) when n is `name onehot(x, m)` at one row."""
        ts, todo = [], [n]
        while todo:
            t = todo.pop()
            if t.kind == "add" and (m > 1 or t is not n):
                todo += [t.a, t.b]
            else:
                ts.append(t)
            if len(ts) + len(todo) > m:
                return None
        if len(ts) != m:
            return None
        seen, at = set(), None
        for t in ts:
            got = factor(t)
            if not got or id(got[0]) not in mine:
                return None
            i, j = divmod(mine[id(got[0])], m)
            if got[1][1] != j or (at and (at[0] != i or at[1] is not got[1][0])):
                return None
            at = (i, got[1][0])
            seen.add(j)
        return at if len(seen) == m else None

    memo = {}

    def rw(n):
        if not isinstance(n, _Node):
            return n
        if id(n) in memo:
            return memo[id(n)]
        got = read(n) if n.kind in ("add", "mul") else None
        if got:
            out = mk("tget", got[0], rw(got[1]))
        elif id(n) in mine:
            raise sl.Refuse(f"the table '{name}' is read other than as a "
                            f"whole column, `{name} onehot(c, {m})`")
        elif n.kind in ("const", "in", "reg"):
            out = n
        else:
            out = mk(n.kind, rw(n.a), rw(n.b))
        memo[id(n)] = out
        return out

    def amount(u, c):
        if u is None:            # the change is the constant, or one
            return c if c is not None else mk("const", one)
        return mk("mul", c, rw(u)) if c is not None else rw(u)

    # a change that is itself `v * onehot(y, k)` down the rows touches one
    # entry: its row comes from the data too
    by_row = None
    if all(rows):
        found = []
        for i, (sign, u, c) in enumerate(rows):
            e, v = entry(u), None
            if e is None and factor(u):
                v, e = factor(u)
            if e is None or e[1] != i:
                break
            found.append((sign, e[0], v, c))
        if len(found) == k and len({(s_, id(y), id(v), id(c))
                                    for s_, y, v, c in found}) == 1:
            by_row = found[0]
    stores, xr = [], rw(x)
    if by_row:
        sign, y, v, c = by_row
        yr = rw(y)
        stores.append((yr, xr, mk("add" if sign > 0 else "sub",
                                  mk("tget", yr, xr), amount(v, c))))
    else:
        for i, r in enumerate(rows):
            if r:
                stores.append((i, xr, mk("add" if r[0] > 0 else "sub",
                                         mk("tget", i, xr),
                                         amount(r[1], r[2]))))
    plain = [(n, rw(node)) for n, node in regs if not n.startswith(pre)]
    tops = {rw(n): [rw(v) for v in vs] for n, vs in tops.items()}
    base = [q(b) for n, _, b in d.regs if n.startswith(pre)]
    if any(base):
        raise sl.Refuse(f"the table '{name}' must start at zero in the "
                        "first version")
    return plain, tops, stores, {"name": name, "k": k, "m": m}


def _kids(n):
    return [x for x in (n.a, n.b) if isinstance(x, _Node)]


def _operations(d, table=None):
    """(ops, outputs, sources, table). ops: node -> (unit, terms or operands). A lane
    operation is a list of (sign, y, x): y alone, or x * y; y may be an int
    constant, and everything else is a node held in memory."""
    w, f = d.width, d.frac
    regs, tops, mk = _share(d)
    stores, tb = [], None
    if table:
        regs, tops, stores, tb = _tables(d, table, regs, tops, mk)
    uses, seen, stack = collections.Counter(), set(), []
    for n in [n for _, n in regs] + [
            x for st in stores for x in st if isinstance(x, _Node)]:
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

    todo = [n for _, n in regs] + [
        x for st in stores for x in st if isinstance(x, _Node)]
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
        if n.kind == "tget":     # the column's word, then the row's if any
            ops[n] = ("fetch", [word(n.b)] + (
                [word(n.a)] if isinstance(n.a, _Node) else []))
            todo += ops[n][1]
            continue
        if n.kind in ("add", "sub", "neg", "mul"):
            ts = terms(n, 1, True)
            ops[n] = ("lane", ts)
            todo += [x for _, y, x in ts if x is not None]
            todo += [y for _, y, _ in ts if isinstance(y, _Node)]
        else:
            unit = {"div": "div", "exp": "tab", "sqrt": "root",
                    "rom": "rom"}.get(n.kind, "cmp")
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
    # stores last: they keep no word of the step's memory
    for row, x, v in stores:
        what = [word(x), word(v)] + ([word(row)] if isinstance(row, _Node)
                                     else [])
        ops[_Node("store", None if isinstance(row, _Node) else row)] = (
            "store", what)
    return ops, outs, sources, tb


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
    if not isinstance(spec, dict) \
            or set(spec) - {"tables"} != {"multipliers", "dividers"}:
        raise sl.Refuse('schedule takes exactly "multipliers" and "dividers"'
                        ', and "tables" if state is kept in a memory')
    N, D = _count(spec, "multipliers"), _count(spec, "dividers")
    names = spec.get("tables", [])
    if not isinstance(names, list) or not all(isinstance(x, str)
                                              for x in names) \
            or ("tables" in spec and not names):
        raise sl.Refuse("schedule: tables is a list of recurrence names")
    if len(names) > 1:
        raise sl.Refuse("schedule: one table in the first version, and "
                        f"{len(names)} are named")
    w = d.width
    n_div = w + d.frac
    ops, outs, sources, tb = _operations(d, names[0] if names else None)
    kept = [n for n in ops if ops[n][0] == "store"]
    fetched = {n for n in ops if ops[n][0] == "fetch"}
    if tb:
        _decoder(w, d.frac, max(tb["k"], tb["m"]))
        if _bits(tb["k"] * tb["m"]) > w:
            raise sl.Refuse(f"a table of {tb['k'] * tb['m']} entries needs "
                            f"an address wider than the {w}-bit word")
    if not any(u == "div" for u, _ in ops.values()):
        D = 0                    # no divide in the program: build none
    roots = int(any(u == "root" for u, _ in ops.values()))
    picks = int(any(u == "pick" for u, _ in ops.values()))

    # rows from the one that reads the last operand to the one that writes
    wait = {"lane": 3, "tab": 3, "rom": 3, "cmp": 2, "div": n_div + 2, "load": 0,
            "root": (w + d.frac) // 2 + 2, "pick": 2, "fetch": 3, "store": 2}
    order = {n: i for i, n in enumerate(ops)}
    # a store waits for every fetch: fetches read the table as it was when
    # the step began
    needs = {n: _needs(op) | (fetched if op[0] == "store" else set())
             for n, op in ops.items()}
    succ = collections.defaultdict(list)
    for n, ds in needs.items():
        for x in ds:
            succ[x].append(n)
    size = {n: len(op[1]) if op[0] in ("lane", "pick") else 1
            for n, op in ops.items()}

    # a pick or a sum reads its i-th operand i clocks after it starts, so it
    # may start that much before the operand is written (the second pass
    # below uses this, and the sweep when asked)
    lead = {}
    for n, (unit, what) in ops.items():
        if unit in ("pick", "lane"):
            for i, term in enumerate(what):
                for x in ((term,) if unit == "pick" else term[1:]):
                    if isinstance(x, _Node):
                        lead.setdefault((n, x), i)

    # the order the program computes things in: operands before the
    # operation, in the order it reads them
    rank = {}
    for root in [n for _, n in outs] + list(ops):
        st = [(root, 0)]
        while st:
            n, i = st.pop()
            if n in rank or n not in ops:
                continue
            unit, what = ops[n]
            kids = ([v for _, y, x in what for v in (x, y)] if unit == "lane"
                    else list(what) if unit != "load" else [])
            kids = [v for v in kids if isinstance(v, _Node)] + sorted(
                needs[n], key=order.get)
            if i < len(kids):
                st.append((n, i + 1))
                if kids[i] not in rank:
                    st.append((kids[i], 0))
            else:
                rank[n] = len(rank)

    def length(writes, start):
        return max(max(writes) + 2,              # the last row commits
                   max((start[n] + 3 for n in kept), default=0))

    def attempt(early, in_order=False):
        """One schedule. With early, the sweep counts an operand a pick or a
        sum reads late as less urgent, and lets the reader start before it.
        With in_order, the ready operation that comes first in the program
        goes first, not the one with the most work behind it."""
        left = {n: len(succ[n]) for n in ops}
        behind, ready = {}, [n for n in ops if left[n] == 0]
        while ready:
            n = ready.pop()
            behind[n] = (size[n] + wait[ops[n][0]]
                         + max((behind[s] - (lead.get((s, n), 0) if early else 0)
                                for s in succ[n]), default=0))
            for x in needs[n]:
                left[x] -= 1
                if left[x] == 0:
                    ready.append(x)
        assert len(behind) == len(ops), "the op graph has a cycle"

        queue = collections.defaultdict(list)        # unit -> ready operations
        pend = {n: len(needs[n]) for n in ops}
        arrive = collections.defaultdict(list)       # row -> operations now ready

        def push(n):
            heapq.heappush(queue[ops[n][0]], (
                rank[n] if in_order else -behind[n], order[n], n))

        for n in ops:
            if pend[n] == 0:
                push(n)
        writes, start, unit_of = {}, {}, {}
        # a divider or the root unit holds its result until the port is free
        lane_free, free = [0] * N, {"div": [0] * D, "root": [0] * roots}
        pick_free = port_free = 0

        def place(n, t, k, at):
            assert at not in writes
            writes[at], start[n], unit_of[n] = n, t, k
            for s in succ[n]:
                pend[s] -= 1
                ready_at[s] = max(ready_at[s], at + 1
                                  - (lead.get((s, n), 0) if early else 0))
                if pend[s] == 0:
                    arrive[max(ready_at[s], t + 1)].append(s)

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
            for unit in ("div", "root", "tab", "rom", "cmp", "fetch", "store"):
                if t < port_free:    # a store reads its value a clock later
                    break
                if unit in free and not any(x <= t for x in free[unit]):
                    continue
                if unit in free or unit == "store":
                    e = heapq.heappop(queue[unit]) if queue[unit] else None
                else:
                    e = take(unit, t)
                if e and (best is None or e < best[1]):
                    if best:
                        heapq.heappush(queue[best[0]], best[1])
                    best = (unit, e)
                elif e:
                    heapq.heappush(queue[unit], e)
            if best and best[0] == "store":
                start[best[1][2]], port_free = t, t + 2
                placed += 1
            elif best:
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

        # second pass, same order, same units: each operation moves to the
        # earliest clock its operands and its unit allow. The sweep above
        # releases an operation only when its last operand is placed, so a pick
        # after 65 fetches waited for all of them though it reads one a clock.
        swept = (writes, start, dict(unit_of))
        first = sorted(ops, key=lambda n: (start[n], order[n]))
        writes, done, new = {}, {}, {}
        lane_free, pick_free = [0] * N, 0
        free = {"div": [0] * D, "root": [0] * roots}
        port = set()                                 # clocks the shared ports start a read
        for n in first:
            unit, k = ops[n][0], unit_of.get(n, 0)
            t = max((done[x] + 1 - lead.get((n, x), 0) for x in needs[n]), default=0)
            t = max(t, 0)
            if unit == "load":
                while t in writes:
                    t += 1
                at = t
            elif unit == "lane":
                t = max(t, lane_free[k])
                while t + size[n] - 1 + wait[unit] in writes:
                    t += 1
                at, lane_free[k] = t + size[n] - 1 + wait[unit], t + size[n]
            elif unit == "pick":
                t = max(t, pick_free)
                while t + size[n] - 1 + wait[unit] in writes:
                    t += 1
                at, pick_free = t + size[n] - 1 + wait[unit], t + size[n]
            elif unit == "store":
                while t in port or t + 1 in port:
                    t += 1
                port |= {t, t + 1}
                new[n], done[n] = t, t + wait[unit]
                continue
            elif unit in free:
                t = max(t, free[unit][k])
                while t in port:
                    t += 1
                at = t + wait[unit]
                while at in writes:
                    at += 1
                free[unit][k] = at
                port.add(t)
            else:                                    # tab, cmp, fetch
                while t in port or t + wait[unit] in writes:
                    t += 1
                at = t + wait[unit]
                port.add(t)
            writes[at], new[n], done[n] = n, t, at
        start = new
        # moving one operation earlier can take the clock another wrote in, so
        # the second pass is kept only where it is the shorter
        if length(writes, start) >= length(*swept[:2]):
            writes, start, unit_of = swept

        return writes, start, unit_of

    # three schedules, the shortest kept; the first is the sweep alone, as
    # it always was, so no build gets longer. The third takes the program's
    # own order, which is the shortest for a long chain of matrix products
    writes, start, unit_of = min(
        (attempt(False), attempt(True), attempt(False, True)),
        key=lambda r: length(r[0], r[1]))
    total = length(writes, start)

    # a word of the memory is free again once the last operation that reads
    # it has: each value takes the lowest word free when it is written
    last = {n: at for at, n in writes.items()}
    for n, (unit, what) in ops.items():
        s = start[n]
        if unit == "lane":
            reads = [(v, s + i) for i, (_, y, x) in enumerate(what) for v in (x, y)]
        elif unit == "pick":
            reads = [(v, s + i) for i, v in enumerate(what)]
        elif unit == "load":
            reads = []
        elif unit == "store":
            reads = [(what[0], s), (what[1], s + 1)] + [(v, s) for v in what[2:]]
        else:
            reads = [(v, s) for v in what]
        for v, at in reads:
            if isinstance(v, _Node) and v in last:
                last[v] = max(last[v], at)
    # The values a sum or a pick reads one after another (a vector) get
    # neighbouring words in the order they are read, so that its rows differ
    # only by addresses that go up by one (docs/storyteller.md, 4a). The
    # longest readers choose first; a value is in one vector at most.
    born = {n: at for at, n in writes.items()}
    cands = []
    for n, (unit, what) in ops.items():
        if unit == "lane":
            cands += [(n, [x for _, _, x in what]), (n, [y for _, y, _ in what])]
        elif unit == "pick":
            cands.append((n, list(what)))
    block_of, blocks = {}, []
    for n, vs in sorted(cands, key=lambda c: (-len(c[1]), start[c[0]], order[c[0]])):
        vs = [v for v in vs if isinstance(v, _Node) and v in born]
        if len(vs) > 1 and len(set(vs)) == len(vs) and not any(
                v in block_of for v in vs):
            for v in vs:
                block_of[v] = len(blocks)
            blocks.append(vs)
    for n in born:
        if n not in block_of:
            blocks.append([n])
    # each block takes the lowest run of words free from its first write to
    # its last read
    blocks.sort(key=lambda vs: min(born[v] for v in vs))
    def _pack(blks):
        a_map, u_list = {}, []
        for vs in blks:
            at, k, a, run = min(born[v] for v in vs), len(vs), 0, 0
            while run < k:
                if a == len(u_list):
                    u_list.append(-1)
                run = run + 1 if u_list[a] < at else 0
                a += 1
            end = max(last[v] for v in vs)
            for i, v in enumerate(vs):
                a_map[v] = a - k + i
                u_list[a - k + i] = end
        return a_map, u_list

    addr, until = _pack(blocks)
    if len(until) > MAX_WORDS:
        addr, until = _pack([(v,) for vs in blocks for v in vs])
    words = max(len(until), 1)
    if words > MAX_WORDS:
        raise sl.Refuse(f"this schedule keeps {words} values at once and the "
                        f"memory holds {MAX_WORDS}")
    # at least 128 words, so that a small memory is still a block RAM: yosys
    # builds a smaller one from LUTs, about 1,000 of them for block4
    ab = max(_bits(words), 7)
    # constant tables, end to end in one ROM. Word 0 is 0, where a read off
    # its table lands; equal rows are kept once
    rom, rom_at = [0], {}
    for n, (unit, _) in ops.items():
        if unit == "rom":
            row = tuple(sl._mask(sl._q(c, d.frac), w) for c in n.b)
            if row not in rom_at:
                rom_at[row] = len(rom)
                rom += row
            rom_at[n] = (rom_at[row], len(row))
    if _bits(len(rom)) > w:
        raise sl.Refuse(f"constant tables of {len(rom)} entries need an "
                        f"address wider than the {w}-bit word")
    # the lanes' constants, in a ROM of their own. The constants a sum
    # multiplies by sit side by side in the order it reads them (a row of a
    # matrix), and equal runs are kept once: the row is there once however
    # many positions use it. A constant that is added (a bias) is a run of
    # its own, so that it does not make the row beside it a different one
    def runs(what):
        """(first term, constants) for each run of a lane operation."""
        out = []
        for i, (_, y, x) in enumerate(what):
            if not isinstance(y, int):
                continue
            if (x is not None and out and out[-1][2] and
                    out[-1][0] + len(out[-1][1]) == i):
                out[-1][1].append(y)
            else:
                out.append((i, [y], x is not None))
        return [(i, tuple(ys), prod) for i, ys, prod in out]

    # in the order the program computes things, the rows of matrices first
    # and the added constants after them, so that the rows of one matrix
    # are neighbours whatever is added between them
    weights, weights_at = [], {}
    for want in (True, False):
        for n in sorted((n for n in ops if ops[n][0] == "lane"),
                        key=lambda n: rank[n]):
            for _, run, prod in runs(ops[n][1]):
                if prod == want and run not in weights_at:
                    weights_at[run] = len(weights)
                    weights += run
    sb = _bits(N + D + (7 if rom_at else 6 if tb else 5 if picks
                        else 3 + roots))
    lb, ob = _bits(len(sources) or 1), _bits(len(outs))
    kb = _bits(max((size[n] for n in ops if ops[n][0] == "pick"),
                   default=1)) if picks else 0
    if kb > w:
        raise sl.Refuse(f"top over more than {1 << w} values does not fit "
                        f"a {w}-bit word")
    layout = fields(N, D, w, ab, sb, lb, ob, roots, kb,
                    _bits(tb["k"]) if tb else 0,
                    (_bits(len(rom)), _bits(1 + max(
                        v[1] for k, v in rom_at.items()
                        if isinstance(k, _Node)))) if rom_at else (),
                    _bits(len(weights)) if weights else 0)
    p = Plan(d, N, D, [], layout, sources, words, ab, {}, roots, picks, tb,
             tuple(rom) if rom_at else (), tuple(weights))
    rows = [collections.defaultdict(int) for _ in range(total)]
    out_ix = {n: i for i, (_, n) in enumerate(outs)}
    for at, n in writes.items():
        unit, what = ops[n]
        s, k, r = start[n], unit_of[n], rows
        r[at].update(we=1, wa=addr[n], ws=p.sel(unit, k))
        if n in out_ix:
            r[at].update(oe=1, oi=out_ix[n])
        if unit == "load":
            r[at]["ls"] = sources.index(what)
        elif unit == "fetch":
            r[s]["pa"] = addr[what[0]]
            if len(what) > 1:
                r[s]["qa"] = addr[what[1]]
            r[s + 1].update(tk=1, td=int(len(what) > 1),
                            tr=0 if len(what) > 1 else n.a)
            r[s + 2]["tg"] = 1
        elif unit == "pick":
            for i, v in enumerate(what):
                r[s + i]["ka"] = addr[v]
                r[s + i + 1]["kf" if i == 0 else "kg"] = 1
                r[s + i + 1]["ki"] = i
        elif unit == "lane":
            wat = {i + j: weights_at[run] + j for i, run, _ in runs(what)
                   for j in range(len(run))}
            for i, (sign, y, x) in enumerate(what):
                if x is not None:
                    r[s + i][f"xa{k}"] = addr[x]
                if isinstance(y, int):
                    r[s + i + 1][f"kc{k}"] = 1
                    r[s + i][f"ya{k}"] = wat[i]
                else:
                    r[s + i][f"ya{k}"] = addr[y]
                r[s + i + 2][f"pl{k}"] = int(x is None)
                r[s + i + 2][f"sg{k}"] = int(sign < 0)
                r[s + i + 2][f"fr{k}"] = int(i == 0)
        else:
            r[s]["pa"] = addr[what[0]]
            if len(what) > 1:
                r[s]["qa"] = addr[what[1]]
            if unit == "div":
                r[s + 1][f"ds{k}"] = 1
            elif unit == "root":
                r[s + 1]["rs"] = 1
            elif unit == "cmp":
                r[s + 1]["co"] = CMP[n.kind]
            elif unit == "rom":
                r[s + 1]["rb"], r[s + 1]["rl"] = rom_at[n]
    for n in kept:               # its two indices, then its value
        s, what = start[n], ops[n][1]
        rows[s]["pa"] = addr[what[0]]
        if len(what) > 2:
            rows[s]["qa"] = addr[what[2]]
        rows[s + 1].update(tk=1, td=int(len(what) > 2),
                           tr=0 if len(what) > 2 else n.a, pa=addr[what[1]])
        rows[s + 2]["tw"] = 1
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

    def rom(self, a, row):
        """Entry trunc(a) of a constant table, or 0 off it."""
        i = sl._trunc_q(a, self.f)
        return row[i] if 0 <= i < len(row) else 0

    def div(self, a, b):
        if b == 0:
            return 0
        q = abs(a << self.f) // abs(b)
        return sl._mask(q if (a >= 0) == (b >= 0) else -q, self.w)

    def taddr(self, tb, row, col, data: bool):
        """Where the table port points: (row, column), on the table or off."""
        return (sl._trunc_q(row, self.f) if data else row,
                sl._trunc_q(col, self.f))

    def tfetch(self, tb, at):
        """The entry there as the step began, or 0 off the table."""
        r, c = at
        if 0 <= r < tb["k"] and 0 <= c < tb["m"]:
            return self.at[("reg", f"{tb['name']}__{r * tb['m'] + c}", 0)]
        return 0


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
        if va == 0 or vb == 0:
            return self.const(0)             # exact: half an LSB rounds to 0
        if (1 << self.f) in (va, vb):
            return b if vb is None else a    # exact: x * 1.0 is x
        return self._id(("mul", min(a, b), max(a, b)))

    def taddr(self, tb, row, col, data: bool):
        return (("f", row) if data else row, col)

    def tfetch(self, tb, at):
        return self._id(("tget", at))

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

    def rom(self, a, row):
        va = self.value(a)
        if va is not None:
            return self.const(super().rom(va, row))
        return self._id(("rom", a, row))

    def div(self, a, b):
        return self._id(("div", a, b))


# --------------------------------------------------------------- the machine
def idle(p: Plan) -> dict:
    """Every register of the datapath; None is a value nobody may use."""
    return {"x": [None] * p.lanes, "y": [None] * p.lanes,
            "p": [None] * p.lanes, "y2": [None] * p.lanes,
            "acc": [None] * p.lanes, "kq": [None] * p.lanes, "P": None, "Q": None, "cmp": None,
            "ix": None, "tab": None, "ri": None, "rv": None,
            "div": [None] * p.dividers,
            "root": None, "pv": None, "pk": None,
            "ta": None, "tq": None, "tb": (),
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
        at = u[f"ya{k}"]            # the weight there, if there is one
        n["kq"][k] = p.weights[at] if at < len(p.weights) else None
        y = (A.const(sl._mask(s["kq"][k], p.d.width))
             if u[f"kc{k}"] and s["kq"][k] is not None else
             None if u[f"kc{k}"] else s["y"][k])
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
    if p.rom:                    # the address a clock, the entry the next
        n["ri"] = None if s["P"] is None or not u["rl"] else (
            s["P"], p.rom[u["rb"]:u["rb"] + u["rl"]], u["rb"])
        n["rv"] = none(lambda at: A.rom(at[0], at[1]), s["ri"])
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
    if p.table:
        if u["tk"]:
            n["ta"] = None if s["P"] is None or (
                u["td"] and s["Q"] is None) else A.taddr(
                p.table, s["Q"] if u["td"] else u["tr"], s["P"], bool(u["td"]))
        if u["tg"]:
            if s["tb"]:
                raise AssertionError("a row fetches after a store")
            n["tq"] = s["ta"]
        if u["tw"]:
            if s["ta"] is None or s["P"] is None:
                raise AssertionError("a row stores what is not there")
            n["tb"] = s["tb"] + ((s["ta"], s["P"]),)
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
        elif p.table and ws == p.sel("fetch"):
            v = None if s["tq"] is None else A.tfetch(p.table, s["tq"])
        elif p.rom and ws == p.sel("rom"):
            v = s["rv"]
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
    A = Ints(p.d, values)
    for s in run(p, A):
        pass
    if not p.table:
        return [s["o"][i] for i in range(len(p.d.regs))]
    tb, new, out, i = p.table, {}, [], 0
    for at, v in s["tb"]:
        if 0 <= at[0] < tb["k"] and 0 <= at[1] < tb["m"]:
            new[at[0] * tb["m"] + at[1]] = v
    for name, _, _ in p.d.regs:
        e = p.entry(name)
        if e is None:
            out.append(s["o"][i])
            i += 1
        else:
            out.append(new.get(e, values[("reg", name, 0)]))
    return out


_DECODED = set()


def _decoder(w: int, f: int, K: int) -> None:
    """The table port finds a column by truncating the index; the op graph
    finds it by onehot's compares. They agree for every word: tried on all
    of them, once per format."""
    if (w, f, K) in _DECODED:
        return
    import numpy as np
    one, lim = 1 << f, 1 << (w - 1)
    no = sl.Refuse(f"onehot over {K} positions does not fit "
                   f"Q{w - f}.{f}, so a table of that size cannot be indexed")
    if K * one >= lim or f >= w - 1 or w > 26:
        raise no
    wrap = lambda a: ((a + lim) & ((1 << w) - 1)) - lim  # noqa: E731
    step = lambda a: np.where(a > 0, one, 0)  # noqa: E731
    for lo in range(-lim, lim, 1 << 20):
        x = np.arange(lo, min(lo + (1 << 20), lim), dtype=np.int64)
        t = np.where(x >= 0, x >> f, -((-x) >> f))
        for j in range(K):
            low = (step(wrap(x + one)) if j == 0
                   else wrap(one - step(wrap(j * one - x))))
            oh = np.where(low == 0, 0, step(wrap((j + 1) * one - x)))
            if not np.array_equal(oh, np.where(t == j, one, 0)):
                raise no
    _DECODED.add((w, f, K))


def _entry_form(A, x, j: int):
    """Entry j of onehot(x, ...) in the operations slice lowers it to."""
    c = lambda v: A.const(sl._mask(sl._q(float(v), A.f), A.w))  # noqa: E731
    lo = (A.step(A.sub(x, c(-1))) if j == 0
          else A.sub(c(1), A.step(A.sub(c(j), x))))
    return A.zgate(lo, A.step(A.sub(c(j + 1), x)))


def _check_table(p: Plan, A, s, form) -> None:
    """A table build against the op graph, where every entry is a register.

    An index either truncates to one position of its onehot or to none, so
    a step is one of finitely many cases (_decoder is why). In each, every
    onehot entry is 1 or 0 and every fetch is one old entry or 0; both
    sides are rewritten that way, exactly, and must be equal: the plain
    registers, every entry a store reaches, and every entry whose equation
    holds a onehot that is 1. The others are compared in the case where no
    index is on the table, whose rewriting of them is the same."""
    import itertools
    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    tb, d = p.table, p.d
    k, m, name = tb["k"], tb["m"], tb["name"]
    plain = p.plain()
    g_plain = [form(op) for _, op, _ in plain]
    g_tab = [form(op) for n, op, _ in d.regs if p.entry(n) is not None]
    size = {}
    for at in [t[1] for t in A.table if t[0] == "tget"] + [
            at for at, _ in s["tb"]]:
        size[at[1]] = max(size.get(at[1], 0), m)
        if isinstance(at[0], tuple):
            size[at[0][1]] = max(size.get(at[0][1], 0), k)
    names = sorted(size)
    entry = {}
    same_pairs = []
    for x in names:
        for j in range(size[x]):
            ef = _entry_form(A, x, j)
            if ef in entry:
                same_pairs.append((entry[ef], (x, j)))
            else:
                entry[ef] = (x, j)
    one, case = 1 << A.f, {}

    def where(at):
        r = case[at[0][1]] if isinstance(at[0], tuple) else at[0]
        c = case[at[1]]
        return None if r is None or c is None or r >= k or c >= m \
            else r * m + c

    seen = {}

    def turns(i):
        """The onehot entries and fetches a form's value turns on."""
        if i not in seen:
            t = A.table[i]
            if i in entry or t[0] == "tget":
                seen[i] = (i,)
            elif t[0] == "src":
                seen[i] = ()
            else:
                kids = [a for a, _ in t[1]] if t[0] == "sum" else \
                    t[1:2] if t[0] == "rom" else t[1:]
                seen[i] = tuple(sorted({x for a in kids for x in turns(a)}))
        return seen[i]

    def now(i):
        return case[entry[i][0]] == entry[i][1] if i in entry \
            else where(A.table[i][1])

    memo = {}

    def under(i):
        on = turns(i)
        if not on:
            return i
        key = (i, tuple(now(x) for x in on))
        if key not in memo:
            t = A.table[i]
            if i in entry:
                out = A.const(one if now(i) else 0)
            elif t[0] == "tget":
                at = now(i)
                out = A.const(0) if at is None else A.src(
                    ("reg", f"{name}__{at}", 0))
            elif t[0] == "sum":
                out = A.const(t[2])
                for a, c in t[1]:
                    out = A._combine(out, under(a), c)
            elif t[0] == "rom":
                out = A.rom(under(t[1]), t[2])
            else:
                out = getattr(A, t[0])(*[under(a) for a in t[1:]])
            memo[key] = out
        return memo[key]

    touched = collections.defaultdict(list)
    for e, g in enumerate(g_tab):
        for x in turns(g):
            touched[x].append(e)
    lit = {v: i for i, v in entry.items()}
    for combo in itertools.product(*[[None, *range(size[x])] for x in names]):
        case.clear()
        case.update(zip(names, combo))
        if any((case[x1] == j1) != (case[x2] == j2)
               for (x1, j1), (x2, j2) in same_pairs):
            continue
        for i, (reg, _, _) in enumerate(plain):
            got = s["o"].get(i)
            if got is None or under(got) != under(g_plain[i]):
                raise AssertionError(f"the schedule does not compute '{reg}'")
        new = {}
        for at, v in s["tb"]:
            e = where(at)
            if e is not None:
                if e in new:
                    raise AssertionError("two stores reach one entry")
                new[e] = under(v)
        if all(c is None for c in combo):
            look = range(len(g_tab))
        else:
            look = set(new)
            for x, j in case.items():
                if j is not None:
                    look.update(touched[lit[(x, j)]])
        for e in look:
            old = A.src(("reg", f"{name}__{e}", 0))
            if new.get(e, old) != under(g_tab[e]):
                raise AssertionError(
                    f"the schedule does not compute '{name}__{e}'")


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
        elif k == "rom":
            v = A.rom(form(op.a), tuple(
                sl._mask(sl._q(c, A.f), A.w) for c in op.b))
        else:
            v = getattr(A, k)(form(op.a), form(op.b))
        memo[id(op)] = v
        return v

    if p.table:
        _check_table(p, A, s, form)
    for i, (name, op, _) in enumerate(() if p.table else p.d.regs):
        if s["o"].get(i) != form(op):
            raise AssertionError(f"the schedule does not compute '{name}'")
    if not p.decode(p.rows[-1])["cm"] or any(
            p.decode(r)["cm"] for r in p.rows[:-1]):
        raise AssertionError("the registers must change on the last row only")
