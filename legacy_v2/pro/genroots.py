"""Stage-B space (design, FROZEN_CONFIG_14.md): a(n) = A n^2 + A1 n + lam,  b(n) = -B * prod_i (c_i n - d_i), root set = multiset of 4 roots r_i = d_i/c_i from {0, -1, -2, -3} U {+-1/2, +-3/2, +-5/2}
containing the root 0 (decoupling start s = 0; integer shifts are factored out by requiring the LARGEST INTEGER root to be 0, so b(k) != 0 for every k >= 1 and the PCF never terminates;
half-integer roots never vanish at an integer), c_i = 1 for integer roots, 2 for half-integers.
Natural normalisation: D_k = prod_{j<=k} prod_i sqrt(|j - r_i|)  (skipping zero factors); the PCF is INTEGRAL iff w_k / D_k is an integer for all k, where w_0 = 1, w_1 = lam,
w_(k+1) = a(k) w_k + b(k) w_(k-1), i.e. v_p(w_k) >= ceil(e_p(k)) with e_p(k) = 1/2 sum_i sum_{j<=k} [v_p(c_i j - d_i) - v_p(c_i)]  (j with c_i j = d_i skipped).
For roots (0,0,0,0) this is Zagier's (k!)^2."""
import itertools, math
from fractions import Fraction as F
import numpy as np

GRID = [F(m) for m in (0, -1, -2, -3)] + [F(m, 2) for m in (-5, -3, -1, 1, 3, 5)]
ROOTSETS = sorted({tuple(sorted(s + (F(0),))) for s in itertools.combinations_with_replacement(GRID, 3)})


def cd(r): return (r.numerator, r.denominator)             # root d/c -> factor (c n - d)


def vp(x, p):
    x = abs(x); v = 0
    while x and x % p == 0: x //= p; v += 1
    return v


def primes_upto(m):
    return [q for q in range(2, m + 1) if all(q % r for r in range(2, int(q ** .5) + 1))]


def e_table(roots, K):
    """list over k=0..K of {p: ceil(e_p(k))} (only p with positive value)."""
    cur = {}; out = [dict()]
    for j in range(1, K + 1):
        for r in roots:
            d, c = cd(r)
            val = c * j - d
            if val == 0: continue
            for p in primes_upto(abs(val)):
                v = vp(val, p)
                if v: cur[p] = cur.get(p, F(0)) + F(v, 2)
            if c == 2: cur[2] = cur.get(2, F(0)) - F(1, 2)
        out.append({p: -((-e.numerator) // e.denominator) for p, e in cur.items() if e > 0})
    return out


def Dstar(roots, K):
    return [math.prod(p ** v for p, v in t.items()) for t in e_table(roots, K)]


def integral_depth(A, A1, lam, B, roots, M=60, tab=None):
    """first k (>= 2) at which w_k / D_k fails to be an integer; M + 1 if none up to M."""
    tab = tab or Dstar(roots, M)
    bf = [(F(-B) if False else None)]
    w0, w1 = 1, lam
    cs = [cd(r) for r in roots]
    if w1 % tab[1]: return 1
    for k in range(1, M):
        bk = -B
        for d, c in cs: bk *= (c * k - d)
        w0, w1 = w1, (A * k * k + A1 * k + lam) * w1 + bk * w0
        if w1 % tab[k + 1]: return k + 1
    return M + 1


def b_lead(B, roots): return -B * math.prod(cd(r)[1] for r in roots)
