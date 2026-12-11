"""space24 shared definitions: spaces (development old / tail rule, U+ tail rule), exact size counting, membership filters."""
import os, sys, math, itertools, collections
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in (os.path.join(S1, "exact24"), os.path.join(S1, "reach24"), S1): sys.path.insert(0, p)
import xlib as X
PRIMES = [p for p in range(2, 600) if all(p % q for q in range(2, int(p ** 0.5) + 1))]
QPLUS = sorted({Fr(p, q) for q in (1, 2) for p in range(-8, 9)})

def monic(roots):
    c = [Fr(1)]
    for r in roots:
        nc = [Fr(0)] * (len(c) + 1)
        for j, x in enumerate(c): nc[j + 1] += x; nc[j] -= x * r
        c = nc
    return c

class Space:
    def __init__(self, name, pool, a2s, a1rule, a0s, b4s, tail):
        self.name, self.pool, self.tail = name, list(pool), tail
        self.a2s, self.a0s, self.b4s = list(a2s), list(a0s), [b for b in b4s if b != 0]
        self.a1rule = a1rule                     # function a2 -> allowed a1 values
        self.pidx = {r: i for i, r in enumerate(self.pool)}
        self.MS = list(itertools.combinations_with_replacement(range(len(self.pool)), 4))
        self.msinfo = []                         # per multiset: (allowed, D, monic numerators, gM, has natural root, largest natural root)
        for ms in self.MS:
            roots = [self.pool[i] for i in ms]; m = monic(roots); D = 1
            for x in m: D = math.lcm(D, x.denominator)
            M = [int(x * D) for x in m]; gM = math.gcd(*M)
            nat = [int(r) for r in roots if r.denominator == 1 and r >= 1]
            self.msinfo.append((tail or not nat, D, M, gM, bool(nat), max(nat) if nat else 0))
    def a_parts(self):
        out = []
        for a2 in self.a2s:
            for a1 in self.a1rule(a2):
                for a0 in self.a0s: out.append((a0, a1, a2))
        return np.array(out, np.int64)
    def ga_counts(self):
        A = self.a_parts(); g = np.gcd.reduce(np.abs(A), axis=1); u, c = np.unique(g, return_counts=True); return dict(zip(u.tolist(), c.tolist())), len(A)
    def gb_counts(self):
        cnt = collections.Counter(); b4 = np.array(self.b4s, np.int64); nb = 0
        for ok, D, M, gM, nat, mx in self.msinfo:
            if not ok: continue
            sel = b4[b4 % D == 0]; nb += len(sel)
            u, c = np.unique(np.abs(sel) // D * gM, return_counts=True)
            for x, y in zip(u.tolist(), c.tolist()): cnt[x] += y
        return cnt, nb
    def size(self):
        ca, na = self.ga_counts(); cb, nb = self.gb_counts(); tot = 0
        for ga, x in ca.items():
            ps = [p for p in PRIMES if ga % p == 0]
            for gb, y in cb.items():
                if not any(gb % (p * p) == 0 for p in ps): tot += x * y
        return tot, na, nb
    def filters(self, r):
        """why a canonical class row (a0, a1, a2, b0..b4) is not a member ([] = member)"""
        import rc
        a0, a1, a2, b0, b1, b2, b3, b4 = (int(x) for x in r); out = []
        if a2 not in self.a2s: out.append("a2 range")
        if a1 not in self.a1rule(a2): out.append("a1 range/canonical")
        if a0 not in self.a0s: out.append("a0 range")
        if b4 not in self.b4s: out.append("b4 range")
        rr = rc.roots_of([b0, b1, b2, b3, b4]); roots = sorted(x for x, m in rr.items() for _ in range(m)) if rr else None
        if roots is None or len(roots) != 4: out.append("b does not split over Q"); return out
        if any(x not in self.pidx for x in roots): out.append("root outside pool")
        elif not self.tail and any(x.denominator == 1 and x >= 1 for x in roots): out.append("natural root of b")
        ga = math.gcd(a0, a1, a2); gb = math.gcd(b0, b1, b2, b3, b4)
        if any(ga % p == 0 and gb % (p * p) == 0 for p in PRIMES if p <= ga): out.append("primitive scale")
        return out

def dev(tail):
    U = X.Universe(X.load93()); a1v = set(U.vals[1])
    return Space("development " + ("tail rule" if tail else "old rule"), X.POOL, U.vals[0], lambda a2: [a for a in sorted(a1v) if -a2 < a <= a2], U.vals[2], U.vals[3], tail)

def uplus():
    return Space("U+ tail rule", QPLUS, range(1, 57), lambda a2: list(range(-a2 + 1, a2 + 1)), range(-256, 257), range(-288, 289), True)
