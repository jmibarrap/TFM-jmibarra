"""exact24 shared code: valid universe (canonical members), scoring, streaming exact ranks."""
import os, sys, math, itertools, pickle
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in ("reach24", "sieve24"): sys.path.insert(0, os.path.join(S1, p))
POOL = sorted({Fr(p, q) for q in (1, 2) for p in range(-4, 5)}); PIDX = {r: i for i, r in enumerate(POOL)}
MS = list(itertools.combinations_with_replacement(range(len(POOL)), 4))
NAT = {PIDX[Fr(k)] for k in (1, 2, 3, 4)}
PRIMES = [p for p in range(2, 200) if all(p % q for q in range(2, int(p ** 0.5) + 1))]

def monic(ms):
    c = [Fr(1)]
    for i in ms:
        r = POOL[i]; nc = [Fr(0)] * (len(c) + 1)
        for j, x in enumerate(c): nc[j + 1] += x; nc[j] -= x * r
        c = nc
    return c                                                     # ascending, length 5
MONIC = [monic(m) for m in MS]

def load93():
    return np.array(pickle.load(open(os.path.join(S1, "predict24", "stepX.pkl"), "rb"))["remaining"], np.int64)

class Universe:
    def __init__(self, tr):
        self.vals = [sorted(set(tr[:, k].tolist())) for k in (2, 1, 0, 7)]          # a2, a1, a0, b4
        self.dv = [{v: i for i, v in enumerate(s)} for s in self.vals]
        A = [(i2, i1, i0) for i2, a2 in enumerate(self.vals[0]) for i1, a1 in enumerate(self.vals[1]) if -a2 < a1 <= a2 for i0 in range(len(self.vals[2]))]
        self.A = np.array(A, np.int64)
        self.Av = np.column_stack([np.array(self.vals[2])[self.A[:, 2]], np.array(self.vals[1])[self.A[:, 1]], np.array(self.vals[0])[self.A[:, 0]]])   # a0 a1 a2
        self.ga = np.gcd.reduce(np.abs(self.Av), axis=1)
        B = []; Bv = []; nat = 0; nonint = 0
        for ib, b4 in enumerate(self.vals[3]):
            for im, ms in enumerate(MS):
                if any(i in NAT for i in ms): nat += 1; continue
                c = [b4 * x for x in MONIC[im]]
                if any(x.denominator != 1 for x in c): nonint += 1; continue
                B.append((ib, im)); Bv.append([int(x) for x in c])
        self.B = np.array(B, np.int64); self.Bv = np.array(Bv, np.int64); self.gb = np.gcd.reduce(np.abs(self.Bv), axis=1)
        self.n_a_all = len(self.vals[0]) * len(self.vals[1]) * len(self.vals[2]); self.nat, self.nonint = nat, nonint
    def blocks(self, size=200):
        for s in range(0, len(self.A), size): yield s, min(s + size, len(self.A))
    def block(self, s, e):
        """valid members of a-part rows s..e x all b-parts: returns (ai, bi) index arrays"""
        ga = self.ga[s:e]; bad = np.zeros((e - s, len(self.B)), bool)
        for p in PRIMES:
            if p > ga.max(): break
            bad |= (ga % p == 0)[:, None] & (self.gb % (p * p) == 0)[None, :]
        ai, bi = np.nonzero(~bad); return ai + s, bi
    def size(self):
        return sum(len(self.block(s, e)[0]) for s, e in self.blocks())
    def codes(self, ai, bi):
        ms = np.array(MS)[self.B[bi, 1]]
        return np.column_stack([self.A[ai, 0], self.A[ai, 1], self.A[ai, 2], self.B[bi, 0], ms])
    def vectors(self, ai, bi):
        return np.column_stack([self.Av[ai], self.Bv[bi]])                       # a0 a1 a2 b0..b4
    def encode(self, rows):
        """class rows (canonical vectors) -> codes if the class is a member, else None"""
        import rc
        out = []
        for r in rows:
            rr = rc.roots_of(list(r[3:])); roots = sorted(x for x, m in rr.items() for _ in range(m)) if rr else None
            ok = roots is not None and all(x in PIDX for x in roots) and all(int(r[k]) in self.dv[j] for j, k in enumerate((2, 1, 0, 7)))
            out.append([self.dv[j][int(r[k])] for j, k in enumerate((2, 1, 0, 7))] + [PIDX[x] for x in roots] if ok else None)
        return out

def is_sq(x): x = np.asarray(x, np.int64); r = np.floor(np.sqrt(np.maximum(x, 0)) + 0.5).astype(np.int64); return (x >= 0) & (r * r == x)
def r_score(vec):
    rule = is_sq(vec[:, 2] ** 2 + 4 * vec[:, 7]).astype(float); return 1e9 * rule - np.abs(vec).max(1).astype(float)

class Ranker:
    """streaming exact rank fractions of fixed thresholds"""
    def __init__(self, thr): self.t = np.asarray(thr, float); self.gt = np.zeros(len(self.t)); self.eq = np.zeros(len(self.t)); self.n = 0
    def add(self, s):
        s = np.sort(s); self.n += len(s)
        hi = np.searchsorted(s, self.t, side="right"); lo = np.searchsorted(s, self.t, side="left")
        self.gt += len(s) - hi; self.eq += hi - lo
    def frac(self): return (self.gt + 0.5 * self.eq) / self.n
