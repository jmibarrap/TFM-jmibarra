"""height24 evaluator (PREREG.md): exact integer convergents, 40-digit value, relations [L*C, L, C, 1] with bound 1e6 by PSLQ (reference) or exact LLL,
confirmation at 100 digits. Frozen files are only imported (tail_labels for the constants)."""
import os, sys, math
from fractions import Fraction as Fr
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__)); LEG = os.path.join(HERE, "..", "..", "legacy_v2", "pro")
sys.path.insert(0, LEG)
import tail_labels as tl
NAMES = list(tl.LIB); BOUND = 10 ** 6
_CONST = {}
def consts(dps):
    if dps not in _CONST:
        with mp.workdps(dps): _CONST[dps] = [+tl.LIB[n]() for n in NAMES]
    return _CONST[dps]

def ev(c, n):
    s = 0
    for x in reversed(c): s = s * n + x
    return s

def value(vec, digits, maxdepth):
    """returns (p, q, depth) with |p_n/q_n - p_2n/q_2n| < 10^-(digits+2) relative, or None"""
    a, b = vec[:3], vec[3:]
    p0, p1 = 1, ev(a, 0); q0, q1 = 0, 1; n = 0; prev = None; target = 64
    while target <= maxdepth:
        while n < target:
            n += 1; an, bn = ev(a, n), ev(b, n)
            p0, p1 = p1, an * p1 + bn * p0; q0, q1 = q1, an * q1 + bn * q0
        if q1 == 0: return None
        if prev is not None:
            pp, qq = prev
            if abs(pp * q1 - p1 * qq) * 10 ** (digits + 2) < max(abs(p1 * qq), abs(q1 * qq)): return p1, q1, n
        prev = (p1, q1); target *= 2
    return None

def pslq_relations(L, dps=45):
    out = []
    if L == 0: return out          # deviation D2: a zero limit cannot give a counted relation (the constant cannot appear); PSLQ rejects zero entries
    with mp.workdps(dps):
        for name, C in zip(NAMES, consts(dps)):
            rel = mp.pslq([L * C, L, C, mp.mpf(1)], tol=mp.mpf(10) ** -35, maxcoeff=BOUND, maxsteps=10000)
            if rel is None: continue
            r, s, mp_, mq = (int(x) for x in rel); p, q = -mp_, -mq
            if (r, s) != (0, 0) and p * s - q * r != 0: out.append((name, norm((r, s, -p, -q))))
    return out

def norm(t):
    g = 0
    for x in t: g = math.gcd(g, abs(x))
    t = tuple(x // g for x in t)
    first = next(x for x in t if x != 0)
    return t if first > 0 else tuple(-x for x in t)

# ---------------------------------------------------------------- exact integer LLL (delta 0.99) on 4 x 5 lattices
def lll(B, delta=Fr(99, 100)):
    B = [list(r) for r in B]; n = len(B)
    def dot(u, v): return sum(x * y for x, y in zip(u, v))
    def gs(B):
        Bs = []; mu = [[Fr(0)] * n for _ in range(n)]
        for i in range(n):
            v = [Fr(x) for x in B[i]]
            for j in range(i):
                mu[i][j] = Fr(dot(B[i], Bs[j])) / dot(Bs[j], Bs[j]) if dot(Bs[j], Bs[j]) else Fr(0)
                v = [x - mu[i][j] * y for x, y in zip(v, Bs[j])]
            Bs.append(v)
        return Bs, mu
    Bs, mu = gs(B); k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                B[k] = [x - q * y for x, y in zip(B[k], B[j])]; Bs, mu = gs(B)
        if dot(Bs[k], Bs[k]) >= (delta - mu[k][k - 1] ** 2) * dot(Bs[k - 1], Bs[k - 1]): k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]; Bs, mu = gs(B); k = max(k - 1, 1)
    return B

def lll_relations(L, dps=45, scale_digits=38):
    out = []
    if L == 0: return out
    with mp.workdps(dps):
        M = mp.mpf(10) ** scale_digits
        for name, C in zip(NAMES, consts(dps)):
            v = [L * C, L, C, mp.mpf(1)]; col = [int(mp.nint(M * x)) for x in v]
            B = [[1 if i == j else 0 for j in range(4)] + [col[i]] for i in range(4)]
            R = lll(B)
            for row in R[:2]:
                x = row[:4]
                if max(abs(t) for t in x) > BOUND or all(t == 0 for t in x): continue
                if abs(sum(t * y for t, y in zip(x, v))) > mp.mpf(10) ** -35 * max(1, abs(L)) * 10: continue
                r, s, p_, q_ = x; p, q = -p_, -q_
                if (r, s) != (0, 0) and p * s - q * r != 0: out.append((name, norm(tuple(x)))); break
    return out

def confirm(vec, rel_name, rel):
    v = value(vec, 100, 16384)
    if v is None: return "unconfirmed"
    p, q, _ = v
    with mp.workdps(110):
        L = mp.mpf(p) / q; C = consts(110)[NAMES.index(rel_name)]
        res = rel[0] * L * C + rel[1] * L + rel[2] * C + rel[3]
        return "confirmed" if abs(res) < mp.mpf(10) ** -90 * max(1, abs(L)) else "refuted"

def evaluate(vec, method="pslq"):
    v = value(vec, 40, 4096)
    if v is None: return dict(status="unresolved")
    p, q, d = v
    with mp.workdps(45): L = mp.mpf(p) / q
    rels = pslq_relations(L) if method == "pslq" else lll_relations(L)
    conf = [(n, r, confirm(vec, n, r)) for n, r in rels]
    return dict(status="ok", depth=d, rels=conf)
