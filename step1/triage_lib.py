"""Exact tools for the novelty triage (N1): rational polynomials, normal form under index shifts of any size, equivalence-transformation deflation, convergents."""
import math
from fractions import Fraction as Fr
from math import gcd
import v3_signals as S

def trim(c):
    c = list(c)
    while len(c) > 1 and c[-1] == 0: c.pop()
    return c
def padd(a, b):
    n = max(len(a), len(b)); return trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])
def pmul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): out[i + j] += x * y
    return trim(out)
def pshift(c, k):
    """c(n + k) for Fraction k"""
    out = [Fr(0)] * len(c)
    for i, ci in enumerate(c):
        for j in range(i + 1): out[j] += Fr(ci) * math.comb(i, j) * Fr(k) ** (i - j)
    return trim(out)
def pdivide(num, den):
    """exact polynomial division over Q; returns quotient or None"""
    num = [Fr(x) for x in num]; den = trim([Fr(x) for x in den])
    if len(num) < len(den): return None
    q = [Fr(0)] * (len(num) - len(den) + 1); rem = num[:]
    for i in range(len(q) - 1, -1, -1):
        c = rem[i + len(den) - 1] / den[-1]; q[i] = c
        for j, d in enumerate(den): rem[i + j] -= c * d
    if any(x != 0 for x in rem): return None
    return trim(q)
def peval(c, n):
    r = Fr(0)
    for x in reversed(c): r = r * n + x
    return r
def integerise(a, b):
    """(a, b) rational polynomials -> integer (ai, bi) with value scaled by a positive rational f: value(ai, bi) = f * value(a, b); returns (ai, bi, f)"""
    from math import lcm
    def sd(d):
        k = 1; n = d; p = 2
        while p * p <= n:
            e = 0
            while n % p == 0: n //= p; e += 1
            if e: k *= p ** ((e + 1) // 2)
            p += 1
        if n > 1: k *= n
        return k
    c = 1
    for x in a: c = lcm(c, Fr(x).denominator)
    for x in b: c = lcm(c, sd(Fr(x).denominator))
    ai = [int(Fr(x) * c) for x in a]; bi = [int(Fr(x) * c * c) for x in b]
    ga = 0
    for x in ai: ga = gcd(ga, abs(x))
    gb = 0
    for x in bi: gb = gcd(gb, abs(x))
    g = 1
    if ga > 1 and gb > 0:
        n = ga; p = 2
        while p * p <= n:
            if n % p == 0:
                e = 0
                while n % p == 0: n //= p; e += 1
                gbe = 0; t = gb
                while t % p == 0: t //= p; gbe += 1
                g *= p ** min(e, gbe // 2)
            p += 1
        if n > 1 and gb % (n * n) == 0: g *= n
    return [x // g for x in ai], [x // (g * g) for x in bi], Fr(c, g)

def normal_form(a, b):
    """normal form under index shifts of ANY (rational) size, integer scaling and sign. Returns (key, kstar) where key = (da, ai, bi) and kstar the rational shift used.
    Two formulas are related by an INTEGER shift (plus scaling/sign) iff the keys are equal and the difference of the kstar is an integer."""
    a = trim([Fr(x) for x in a]); b = trim([Fr(x) for x in b]); da, db = len(a) - 1, len(b) - 1
    if da >= 1 and a[da] != 0: k = -a[da - 1] / (da * a[da])
    elif db >= 1 and b[db] != 0: k = -b[db - 1] / (db * b[db])
    else: k = Fr(0)
    a_s, b_s = pshift(a, k), pshift(b, k)
    ai, bi, f = integerise(a_s, b_s)
    lead = ai[-1]
    if lead < 0: ai = [-x for x in ai]
    return (da, tuple(ai), tuple(bi)), k

def conv_ints(a, b, N):
    """exact convergents p_n/q_n n = 0..N as normalised (p, q) tuples; None for terminating"""
    pp, p, qp, q = 1, a[0], 0, 1; out = [(a[0], 1)]
    for n in range(1, N + 1):
        an = sum(int(x) * n ** i for i, x in enumerate(a)); bn = sum(int(x) * n ** i for i, x in enumerate(b))
        if bn == 0: return None
        pp, p = p, an * p + bn * pp; qp, q = q, an * q + bn * qp
        g = gcd(abs(p), abs(q)) or 1; out.append((p // g * (1 if q > 0 else -1), abs(q) // g))
        if q == 0: return None
    return out
def conv_fracs(a, b, N):
    pp, p, qp, q = Fr(1), Fr(a[0]), Fr(0), Fr(1); out = [Fr(a[0])]
    for n in range(1, N + 1):
        an = peval([Fr(x) for x in a], n); bn = peval([Fr(x) for x in b], n)
        pp, p = p, an * p + bn * pp; qp, q = q, an * q + bn * qp
        if q == 0: return None
        out.append(p / q)
    return out

def _divisors(n):
    n = abs(int(n))
    if n == 0: return [1]
    f = {}; m = n; p = 2
    while p * p <= m:
        while m % p == 0: f[p] = f.get(p, 0) + 1; m //= p
        p += 1 if p == 2 else 2
        if p > 2_000_000: return None
    if m > 1: f[m] = f.get(m, 0) + 1
    ds = [1]
    for pr, e in f.items(): ds = [d * pr ** i for d in ds for i in range(e + 1)]
    return ds
LIMIT = 10 ** 14
def int_roots_poly(c):
    """rational roots (with multiplicity) of a rational polynomial as a dict root -> multiplicity; {} if the integer coefficients are too large to factor quickly"""
    c = trim([Fr(x) for x in c])
    from math import lcm
    den = 1
    for x in c: den = lcm(den, x.denominator)
    ci = [int(x * den) for x in c]
    if len(ci) == 1: return {}
    roots = {}; m0 = 0
    while len(ci) > 1 and ci[0] == 0: ci = ci[1:]; m0 += 1
    if m0: roots[Fr(0)] = m0
    if len(ci) > 1:
        lead, cons = ci[-1], ci[0]
        if abs(lead) > LIMIT or abs(cons) > LIMIT: return roots
        dp, dq = _divisors(cons), _divisors(lead)
        if dp is None or dq is None: return roots
        cand = set()
        for p_ in dp:
            for q_ in dq: cand.add(Fr(p_, q_)); cand.add(Fr(-p_, q_))
        cur = [Fr(x) for x in ci]
        for r in sorted(cand):
            m = 0
            while len(cur) > 1:
                v = Fr(0)
                for x in reversed(cur): v = v * r + x
                if v != 0: break
                new = [Fr(0)] * (len(cur) - 1); acc = Fr(0)
                for i in range(len(cur) - 1, 0, -1): acc = acc * r + cur[i]; new[i - 1] = acc
                cur = new; m += 1
            if m: roots[r] = m
    return roots

def deflate_once(a, b, nterms=50):
    """try one equivalence-transformation reduction: a'(n) = c(n) a1(n), b'(n) = c(n) c(n-1) b1(n), c(n) = n - rho. Needs rho a rational root of a (after an integer index shift making rho not a non-negative integer) and rho, rho+1 roots of b.
    Returns None or dict(a1, b1, rho, k, cert) where a1, b1 are the Fraction polynomials of the reduced formula (after the shift k), cert = exact check of 50 convergents."""
    a = trim([Fr(x) for x in a]); b = trim([Fr(x) for x in b])
    if len(a) < 2 or len(b) < 3: return None
    ra = int_roots_poly(a); rb = int_roots_poly(b)
    for rho in sorted(ra):
        if rho in rb and (rho + 1) in rb:
            k = Fr(0)
            if rho.denominator == 1 and rho >= 0: k = rho + 1
            ak, bk = pshift(a, k), pshift(b, k); rho2 = rho - k
            # require b_k(n) != 0 for integers n >= 1 and c(n) != 0 for n >= 0
            if any(peval(bk, n) == 0 for n in range(1, 40)): continue
            cpoly = [-rho2, Fr(1)]; c1 = [-rho2 - 1, Fr(1)]
            a1 = pdivide(ak, cpoly); b1 = pdivide(bk, pmul(cpoly, c1))
            if a1 is None or b1 is None: continue
            c0 = peval(cpoly, 0)
            if c0 == 0: continue
            # exact certificate: convergents of (a_k, b_k) = c0 * convergents of (a1', b1) with a1'(0) = a_k(0)/c0 (here a1(0) = ak(0)/c(0) automatically since a1 = ak / c)
            Cf = conv_fracs(ak, bk, nterms); C1 = conv_fracs(a1, b1, nterms)
            if Cf is None or C1 is None: continue
            ok = all(Cf[n] == c0 * C1[n] for n in range(nterms + 1))
            if not ok: continue
            return dict(a1=a1, b1=b1, rho=rho, k=k, c0=c0, cert=True)
    return None

def deflate_all(a, b):
    """repeated deflation; returns (a_irr, b_irr (Fractions), chain list of (rho, k))"""
    chain = []; a = trim([Fr(x) for x in a]); b = trim([Fr(x) for x in b])
    for _ in range(6):
        r = deflate_once(a, b)
        if r is None: break
        chain.append((str(r["rho"]), str(r["k"]))); a, b = r["a1"], r["b1"]
    return a, b, chain
