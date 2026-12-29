# Origin: written by Claude Opus 5.6, 2026-12-28, as the bit-exact reference for annealer.sel.
"""Integer reference for the spin annealer. One call to clock-level code here is one clock there.

N x N torus, spins 0/1 (1 = up), couplings +1/-1 stored as a bit (1 = -1).
jr[i] joins site i to its right neighbour, jd[i] to the one below.
E = -sum J s s = 2M - 2*sat, where sat counts satisfied bonds out of 2M.
"""
import math
import numpy as np

MASK = 0xFFFFFFFF


def step32(x):
    x = x ^ ((x << np.uint32(13)))
    x = x ^ (x >> np.uint32(17))
    return x ^ (x << np.uint32(5))


def _step(x):
    x ^= (x << 13) & MASK
    x ^= x >> 17
    return x ^ ((x << 5) & MASK)


def _apply(cols, v):
    out, k = 0, 0
    while v:
        if v & 1:
            out ^= cols[k]
        v >>= 1
        k += 1
    return out


def seeds(count, seed=7):
    """sel's rng(seed, count), from its GUIDE: state k is the seed after (k+1) J
    steps, J the largest number up to (2^32-1)/(count+1) coprime to 2^32-1."""
    cycle = 2**32 - 1
    e = cycle // (count + 1)
    while math.gcd(e, cycle) != 1:
        e -= 1
    cols, jump = [_step(1 << k) for k in range(32)], [1 << k for k in range(32)]
    while e:
        if e & 1:
            jump = [_apply(cols, c) for c in jump]
        cols = [_apply(cols, c) for c in cols]
        e >>= 1
    out = [seed]
    for _ in range(count):
        out.append(_apply(jump, out[-1]))
    return out[1:]


def thresholds(betas):
    """16-bit chance of going AGAINST a field of size 2 and 4 at each temperature."""
    f = lambda b, h: round(65536 / (1 + math.exp(2 * b * h)))
    return [(f(b, 2), f(b, 4)) for b in betas]


def default_betas(levels=64, lo=0.1, hi=3.0):
    return [lo + (hi - lo) * k / (levels - 1) for k in range(levels)]


class Annealer:
    def __init__(self, n, jr, jd, table=None, seed=7):
        assert n % 2 == 0 and n >= 4
        self.n, m = n, n * n
        self.jr, self.jd = np.asarray(jr, np.uint8), np.asarray(jd, np.uint8)
        self.table = table or thresholds(default_betas())
        i = np.arange(m)
        r, q = i // n, i % n
        self.R, self.L = r * n + (q + 1) % n, r * n + (q - 1) % n
        self.D, self.U = ((r + 1) % n) * n + q, ((r - 1) % n) * n + q
        self.even = i[(r + q) % 2 == 0]
        self.odd = self.R[self.even]           # generator k serves even[k] and the spin to its right
        self.x = np.array(seeds(m // 2, seed), np.uint32)
        self.s = np.zeros(m, np.uint8)
        self.trace = None

    def _tick(self):
        self.x = step32(self.x)
        if self.trace is not None:
            self.trace.append(self.s.copy())

    def init(self):
        self.s[self.even] = (self.x >> 31) & 1
        self.s[self.odd] = (self.x >> 30) & 1
        self._tick()

    def half(self, idx, q2, q4):
        s = self.s
        c = ((s[self.R[idx]] ^ self.jr[idx]) + (s[self.L[idx]] ^ self.jr[self.L[idx]])
             + (s[self.D[idx]] ^ self.jd[idx]) + (s[self.U[idx]] ^ self.jd[self.U[idx]]))
        thr = np.array([q4, q2, 32768, q2, q4])[c]
        s[idx] = (c >= 2) ^ ((self.x >> 16) < thr)
        self._tick()

    def sweep(self, q2, q4):
        self.half(self.even, q2, q4)
        self.half(self.odd, q2, q4)

    def sat(self):
        s = self.s
        return int((1 ^ s ^ s[self.R] ^ self.jr).sum()) + int((1 ^ s ^ s[self.D] ^ self.jd).sum())

    def energy(self, sat=None):
        return 2 * self.n**2 - 2 * (self.sat() if sat is None else sat)

    def solve(self, runs, sweeps):
        best, self.all = (-1, None, None), []
        for run in range(runs):
            self.init()
            for q2, q4 in self.table:
                for _ in range(sweeps):
                    self.sweep(q2, q4)
            v = self.sat()
            self.all.append(self.energy(v))
            if v > best[0]:
                best = (v, self.s.copy(), run)
        return best
