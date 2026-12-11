"""Builds the replay census of the (1,2) box K = 8 (legacy E05 corrected labels) for the MITM-RF replay test.
Box: (a0, a1, b0, b1, b2), a0, b0, b1 in -8..8, a1 in 1..8, b2 in -8..8 without 0 (the legacy KProblem(8) box).
find = corrected identity label (legacy_v2/pro/relabel_K8.npz, kind == 2). invalid = b has a root at a natural number n >= 1.
class = deflation (triage_lib.deflate_all) -> irreducible normal form (any shift, scaling, sign) -> R(n) merge up to |k| <= 6
(rkey copied from step1/final/exploratory_triage.py; the reference library there is NOT loaded).
Writes census_K8.npz. Read-only on every input."""
import os, sys, math
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); LEG = os.path.join(S1, "..", "legacy_v2", "pro")
sys.path.insert(0, S1); import triage_lib as T

def pgcd(p, q):
    p = T.trim(list(p)); q = T.trim(list(q))
    while len(q) > 1 or q[0] != 0:
        # p mod q
        r = list(p)
        while len(r) >= len(q) and not (len(r) == 1 and r[0] == 0):
            f = r[-1] / q[-1]; sh = len(r) - len(q)
            for i in range(len(q)): r[sh + i] -= f * q[i]
            r = T.trim(r[:-1]) if len(r) > 1 else [Fr(0)]
            if len(r) == 1 and r[0] == 0: break
        p, q = q, (r if r else [Fr(0)])
    lead = p[-1]; return [x / lead for x in p]

def rkey(a, b, k=0):
    num = T.pshift([Fr(x) for x in b], k); den = T.pmul(T.pshift([Fr(x) for x in a], k), T.pshift([Fr(x) for x in a], k - 1))
    g = pgcd(num, den)
    if len(g) > 1: num = T.pdivide(num, g); den = T.pdivide(den, g)
    lead = den[-1]; return (tuple(x / lead for x in num), tuple(x / lead for x in den))

K = 8
SIZES = [2 * K + 1, K, 2 * K + 1, 2 * K + 1, 2 * K]          # a0, a1, b0, b1, b2 (legacy index domains)
PV = np.r_[np.arange(-K, 0), np.arange(1, K + 1)]

def all_vectors():
    S = int(np.prod(SIZES)); X = np.stack(np.unravel_index(np.arange(S), SIZES), 1)
    V = np.column_stack([X[:, 0] - K, X[:, 1] + 1, X[:, 2] - K, X[:, 3] - K, PV[X[:, 4]]]).astype(np.int64)
    return V

def natural_root(V):
    b0, b1, b2 = V[:, 2], V[:, 3], V[:, 4]; bad = np.zeros(len(V), bool)
    for n in range(1, 4 * K + 2): bad |= (b0 + b1 * n + b2 * n * n) == 0
    return bad

def main():
    d = np.load(os.path.join(LEG, "relabel_K8.npz"))
    V = all_vectors(); S = len(V)
    H = np.zeros(S, bool); H[d["cand"][d["kind"] == 2]] = True
    const = np.full(S, -1); const[d["cand"][d["kind"] == 2]] = d["const"][d["kind"] == 2]
    inv = natural_root(V)
    assert not (H & inv).any()
    hits = np.nonzero(H)[0]
    irr = {}; ab = {}
    for h in hits:
        a = [int(V[h, 0]), int(V[h, 1])]; b = [int(V[h, 2]), int(V[h, 3]), int(V[h, 4])]
        ai, bi, _ = T.deflate_all(a, b); nf, _ = T.normal_form(ai, bi)
        irr[h] = nf; ab.setdefault(nf, (ai, bi))
    ids = {nf: i for i, nf in enumerate(sorted(ab, key=str))}
    parent = list(range(len(ids)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    base = {}
    for nf, (ai, bi) in ab.items(): base.setdefault(rkey(ai, bi), []).append(ids[nf])
    merges = 0
    for nf, (ai, bi) in ab.items():
        for k in range(-6, 7):
            for j in base.get(rkey(ai, bi, k), []):
                if find(j) != find(ids[nf]): parent[find(j)] = find(ids[nf]); merges += 1
    roots = sorted({find(i) for i in range(len(ids))}); rid = {r: i for i, r in enumerate(roots)}
    cls = np.full(S, -1, np.int32)
    for h in hits: cls[h] = rid[find(ids[irr[h]])]
    np.savez_compressed(os.path.join(HERE, "census_K8.npz"), V=V, H=H, cls=cls, inv=inv, const=const)
    print(f"K={K} box {S} vectors | invalid (natural root of b) {inv.sum()} | valid {S - inv.sum()} | finds {H.sum()} | "
          f"irreducible normal forms {len(ids)} | R(n) merges {merges} | classes {len(roots)}")
    sz = np.bincount(cls[cls >= 0]); print("class sizes: min", sz.min(), "median", int(np.median(sz)), "max", sz.max(), "| singletons", int((sz == 1).sum()))

if __name__ == "__main__": main()
