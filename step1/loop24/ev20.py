"""loop24 evaluator (PREREG.md): tail rule; value to 60 digits; flint LLL relations [L*C, L, C, 1] over 20 constants, bound 1e8,
lattice scale 1e56 at 65 digits, residual 1e-50; 100-digit confirmation."""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in (os.path.join(S1, "height24"), os.path.join(S1, "reach24"), S1): sys.path.insert(0, p)
import mpmath as mp
import hev, v3_grammar as VG
NAMES = VG.NAMES[:VG.NLIB] + ["Lchi3", "pi_sqrt3", "ln2_sq", "log1sqrt2_sqrt2"]
BOUND = 10 ** 8; DIG = 60; DPS = 65; SCALE = 56; TOL = 50; _C = {}

def const(name):
    if name in VG.NAMES[:VG.NLIB]: return VG.const(VG.NAMES.index(name))
    if name == "Lchi3": return (mp.zeta(2, mp.mpf(1) / 3) - mp.zeta(2, mp.mpf(2) / 3)) / 9
    if name == "pi_sqrt3": return mp.pi * mp.sqrt(3)
    if name == "ln2_sq": return mp.log(2) ** 2
    if name == "log1sqrt2_sqrt2": return mp.log(1 + mp.sqrt(2)) / mp.sqrt(2)

def consts(dps):
    if dps not in _C:
        with mp.workdps(dps + 10): _C[dps] = [+const(n) for n in NAMES]
    return _C[dps]

def shift(c, k):
    out = [0] * len(c)
    for i, ci in enumerate(c):
        for j in range(i + 1): out[j] += ci * math.comb(i, j) * k ** (i - j)
    return out

def tail_n0(vec):
    import rc
    rr = rc.roots_of(list(vec[3:])) or {}
    nat = [int(x) for x in rr if x.denominator == 1 and x >= 1]
    return max(nat) + 1 if nat else 0

def tail(vec):
    n0 = tail_n0(vec); return (tuple(shift(list(vec[:3]), n0) + shift(list(vec[3:]), n0)) if n0 else tuple(vec)), n0

def relations(L):
    import flint
    out = []
    with mp.workdps(DPS):
        if L == 0 or abs(L) < mp.mpf(10) ** -(DIG - 5): return out
        M = mp.mpf(10) ** SCALE
        for name, C in zip(NAMES, consts(DPS)):
            v = [L * C, L, C, mp.mpf(1)]; col = [int(mp.nint(M * x)) for x in v]
            B = flint.fmpz_mat([[1 if i == j else 0 for j in range(4)] + [col[i]] for i in range(4)]).lll(delta=0.99)
            for i in range(2):
                x = [int(B[i, j]) for j in range(4)]
                if max(abs(t) for t in x) > BOUND or all(t == 0 for t in x): continue
                if abs(sum(t * y for t, y in zip(x, v))) > mp.mpf(10) ** -TOL * max(1, abs(L)): continue
                r, s, p_, q_ = x
                if (r, s) != (0, 0) and (-p_) * s - (-q_) * r != 0: out.append((name, hev.norm(tuple(x)))); break
    return out

def confirm(w, name, rel):
    v = hev.value(w, 100, 16384)
    if v is None: return "unconfirmed"
    with mp.workdps(110):
        L = mp.mpf(v[0]) / v[1]; C = consts(110)[NAMES.index(name)]
        res = rel[0] * L * C + rel[1] * L + rel[2] * C + rel[3]
        return "confirmed" if abs(res) < mp.mpf(10) ** -90 * max(1, abs(L)) else "refuted"

def evaluate(vec):
    w, n0 = tail(vec); v = hev.value(w, DIG, 8192)
    if v is None: return dict(status="unresolved", n0=n0)
    with mp.workdps(DPS): L = mp.mpf(v[0]) / v[1]
    return dict(status="ok", n0=n0, rels=[(n, r, confirm(w, n, r)) for n, r in relations(L)])
