"""FREEZE_V3 signals (limit-free, exact integer recurrences, no constants table), structure features and the arithmetic label.
Recurrence: p_{-1}=1, p_0=a(0), q_{-1}=0, q_0=1, w_n = a(n) w_{n-1} + b(n) w_{n-2}, exact Python integers, depth N = 256.
Depths: A at n in (32,64,128,256); B at n in (16,32,64,128) (uses C_{2n}); C at n in (64,128,256)."""
import math
from fractions import Fraction as Fr
import numpy as np

N = 256
DEPTHS = (16, 32, 64, 128, 256)
A_DEPTHS = (32, 64, 128, 256)
B_DEPTHS = (16, 32, 64, 128)
C_DEPTHS = (64, 128, 256)

def _horner(c, n):
    r = 0
    for x in reversed(c): r = r * n + x
    return r

import time
def signals(a, b, da, tm=None):
    """a, b: integer coefficient lists (ascending). Returns dict with flags and signals; a failed estimate is None (missing), never 0."""
    t0 = time.perf_counter()
    out = dict(flag=None, A_cls=None, A_slope=None, A_slope_nlogn=None, B_delta=None, B_delta_raw=None, C_kappa=None, C_eta=None, C_eta_raw=None)
    p_prev, p = 1, a[0]; q_prev, q = 0, 1
    P = {}; Q = {}; QP = {}
    sumlogb = 0.0; SLB = {}
    for n in range(1, N + 1):
        an = _horner(a, n); bn = _horner(b, n)
        if bn == 0: out["flag"] = "terminating"; return out
        p_prev, p = p, an * p + bn * p_prev
        q_prev, q = q, an * q + bn * q_prev
        sumlogb += math.log(abs(bn))
        if n in P_NEEDED:
            P[n] = p; Q[n] = q; QP[n] = q_prev; SLB[n] = sumlogb
    t1 = time.perf_counter()
    for n in DEPTHS:
        if Q[n] == 0: out["flag"] = out["flag"] or "q_zero"
    # ---- A: log Delta_n = sum_k log|b(k)| - log|q_n| - log|q_{n-1}|
    L = {}
    for n in A_DEPTHS:
        if Q[n] != 0 and QP[n] != 0: L[n] = SLB[n] - math.log(abs(Q[n])) - math.log(abs(QP[n]))
    if len(L) < 4: out["A_cls"] = "indeterminate"
    else:
        s1 = (L[128] - L[64]) / 64.0; s2 = (L[256] - L[128]) / 128.0
        t2 = (L[256] - L[128]) / (256 * math.log(256) - 128 * math.log(128))
        out["A_slope"] = s2; out["A_slope_nlogn"] = t2
        if s1 < -0.05 and s2 < -0.05: out["A_cls"] = "rapid"
        elif L[256] < L[64] - 2.0 and s2 < 0: out["A_cls"] = "slow"
        else: out["A_cls"] = "oscillatory"
    t2 = time.perf_counter()
    # ---- B
    d = {}
    for n in B_DEPTHS:
        if Q[n] == 0 or Q[2 * n] == 0: continue
        G = math.gcd(abs(P[n]), abs(Q[n])); Qn = abs(Q[n]) // G
        if Qn <= 1: continue
        num = abs(P[2 * n] * Q[n] - P[n] * Q[2 * n])
        if num == 0: continue
        loge = math.log(num) - math.log(abs(Q[2 * n])) - math.log(abs(Q[n]))
        d[n] = -loge / math.log(Qn) - 1.0
    if 64 in d and 128 in d:
        out["B_delta_raw"] = d[128]
        if abs(d[128] - d[64]) <= 0.1 + 0.1 * abs(d[128]): out["B_delta"] = d[128]
    t3 = time.perf_counter()
    # ---- C
    eta = {}
    for n in C_DEPTHS:
        if Q[n] == 0: continue
        G = math.gcd(abs(P[n]), abs(Q[n]))
        lg = math.log(G)
        lf = math.lgamma(n + 1)
        if n == 256: out["C_kappa"] = lg / lf
        eta[n] = (lg - da * lf) / n
    if 128 in eta and 256 in eta:
        out["C_eta_raw"] = eta[256]
        if abs(eta[256] - eta[128]) <= 0.1 * (1 + abs(eta[256])): out["C_eta"] = eta[256]
    if tm is not None:
        t4 = time.perf_counter(); tm["rec"] = tm.get("rec", 0) + t1 - t0; tm["A"] = tm.get("A", 0) + t2 - t1; tm["B"] = tm.get("B", 0) + t3 - t2; tm["C"] = tm.get("C", 0) + t4 - t3; tm["n"] = tm.get("n", 0) + 1
    return out

P_NEEDED = set(DEPTHS) | {2 * n for n in B_DEPTHS}
P_NEEDED = P_NEEDED | set(A_DEPTHS) | set(C_DEPTHS)

PRIMARY = {"neg": ("B_delta", +1), "zero": ("C_eta", +1), "pos": ("A_slope", -1)}   # (field, sign): the rank value is sign*field, larger is better; missing is worst
def rank_value(sig, regime, da=None):
    f, sg = PRIMARY[regime]
    v = sig[f]
    if v is None: return -np.inf
    if regime == "pos" and sig["A_cls"] not in ("rapid", "slow"): return -np.inf
    if regime == "zero" and da == 0: return -np.inf      # D1: eta is not comparable for deg a = 0 (log G / n, exactly 0 when G = 1)
    return sg * v

def cutoff(rv):
    """D1: 90th percentile of the rank values; if more than 12% of the sample lies at or above it (ties), the cut-off is the smallest rank value strictly above the tied value; if fewer than 10% are defined, the smallest defined value."""
    rv = np.asarray(rv); fin = np.isfinite(rv)
    if fin.mean() <= 0.10: return float(rv[fin].min()) if fin.any() else float("inf")
    thr = float(np.quantile(rv, 0.90))
    if (rv >= thr).mean() > 0.12:
        above = rv[rv > thr]
        thr = float(above.min()) if len(above) else float("inf")
    return thr

# ------------------------------------------------------------------ structure (recorded, not signals)
def _divisors(n):
    n = abs(n); return [d for d in range(1, n + 1) if n % d == 0] if n else [1]

def rational_roots(c):
    """exact rational roots with multiplicity of the integer polynomial c (ascending); returns (list of (root Fraction, multiplicity), degree)"""
    c = [int(x) for x in c]
    while len(c) > 1 and c[-1] == 0: c.pop()
    deg = len(c) - 1; roots = []
    m0 = 0
    while len(c) > 1 and c[0] == 0: c = c[1:]; m0 += 1
    if m0: roots.append((Fr(0), m0))
    if len(c) > 1:
        lead, cons = c[-1], c[0]
        cand = set()
        for p_ in _divisors(cons):
            for q_ in _divisors(lead):
                cand.add(Fr(p_, q_)); cand.add(Fr(-p_, q_))
        cur = [Fr(x) for x in c]
        for r in sorted(cand):
            m = 0
            while len(cur) > 1:
                v = Fr(0)
                for x in reversed(cur): v = v * r + x
                if v != 0: break
                # synthetic division by (x - r)
                new = [Fr(0)] * (len(cur) - 1); acc = Fr(0)
                for i in range(len(cur) - 1, 0, -1): acc = acc * r + cur[i]; new[i - 1] = acc
                cur = new; m += 1
            if m: roots.append((r, m))
    return roots, deg

def factor_pattern(c):
    """('roots', multiplicity pattern) and whether the polynomial factors over Q (rational root, or a quartic splitting into two integer quadratics, checked numerically)"""
    roots, deg = rational_roots(c)
    nrat = sum(m for _, m in roots)
    pat = tuple(sorted((m for _, m in roots), reverse=True))
    splits = nrat > 0 and deg >= 2
    if not splits and deg == 4:
        cc = [int(x) for x in c]
        rts = np.roots(cc[::-1]); lead = abs(cc[-1])
        for i in range(4):
            for j in range(i + 1, 4):
                s = rts[i] + rts[j]; pr = rts[i] * rts[j]
                for l1 in _divisors(lead):
                    if all(abs(x.imag) < 1e-9 and abs(l1 * x.real - round(l1 * x.real)) < 1e-7 for x in (s, pr)): splits = True
    return dict(deg=deg, nrat=nrat, pattern=pat, factors=bool(splits))

def structure(a, b):
    return dict(a=factor_pattern(a), b=factor_pattern(b))

# ------------------------------------------------------------------ arithmetic label (legacy test D_k, genroots.py / deg36.py: w_k / D_k integer for k <= 60)
def _primes(m): return [x for x in range(2, m + 1) if all(x % r for r in range(2, int(x ** .5) + 1))]
def _vp(x, p):
    x = abs(x); v = 0
    while x and x % p == 0: x //= p; v += 1
    return v

def arithmetic_label(a, b, da, db, M=60):
    """Legacy integrality test. Hypotheses: balanced (db = 2 da); b(n) = -B prod_i (c_i n - d_i) with every root of b rational with denominator c_i in {1, 2}, integer roots <= 0, d_i/c_i real roots counted with multiplicity (db roots);
    a any integer polynomial of degree da. Inside the hypotheses: 'integral' if w_k / D_k is an integer for k = 1..M (w_k = p_{k-1}), else 'not integral'. Outside: 'not applicable' (never 'false').
    D_k = prod_p p^{ceil(e_p(k))}, e_p(k) = 1/2 sum_i sum_{j<=k, c_i j != d_i} (v_p(c_i j - d_i) - v_p(c_i))."""
    if db != 2 * da: return "not applicable"
    roots, deg = rational_roots(b)
    if sum(m for _, m in roots) != db: return "not applicable"
    rl = []
    for r, m in roots:
        if r.denominator not in (1, 2): return "not applicable"
        if r.denominator == 1 and r > 0: return "not applicable"
        rl += [r] * m
    if db == 0: return "integral"
    cs = [(r.numerator, r.denominator) for r in rl]            # factor (c n - d) with root d/c
    primes = _primes(2 * M + 40)
    cur = {}
    p_prev, p = 1, a[0]                                          # p_{-1}, p_0 ; w_1 = p_0 ...
    ws = {0: 1, 1: a[0]}
    w0, w1 = 1, a[0]
    for k in range(1, M + 1):
        for d_, c_ in cs:
            val = c_ * k - d_
            if val == 0: continue
            for pr in primes:
                if pr > abs(val): break
                v = _vp(val, pr)
                if v: cur[pr] = cur.get(pr, Fr(0)) + Fr(v, 2)
            if c_ == 2: cur[2] = cur.get(2, Fr(0)) - Fr(1, 2)
        Dk = 1
        for pr, e in cur.items():
            if e > 0: Dk *= pr ** (-((-e.numerator) // e.denominator))
        if w1 % Dk: return "not integral"
        w0, w1 = w1, _horner(a, k) * w1 + (_horner(b, k)) * w0
    return "integral"
