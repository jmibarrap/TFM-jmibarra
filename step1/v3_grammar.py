"""G1 constants grammar v2 (replaces the G0 grammar; G0 was cancelled, so nothing frozen is changed after the fact; logged in G1_TUNING_LOG.md).
Constants: 12 G0 library constants + exp(pi/2) (non-trivial), quadratic surds sqrt2,3,5,6,7,13 (trivial), rationals (trivial).
Table: full Moebius (pC+q)/(rC+s) at heights <= 12 (library) / 8 (surds); plus the 3-integer families q/(rC+s) [p=0] and pC/(rC+s) [q=0] at heights <= 64 for pi, pi2, e, catalan and <= 24 for the other library constants.
Stored as .npy (memory mapped by workers): v3_vals.npy (float64 sorted), v3_lab.npy (int16: ci,p,q,r,s)."""
import numpy as np, mpmath as mp

NAMES = ["pi", "pi2", "e", "e2", "ln2", "ln3", "gamma", "catalan", "zeta3", "gauss", "lemn", "asinh1", "exp(pi/2)", "cot1", "besselI1I0_2", "besselK1K0_half",
         "sqrt2", "sqrt3", "sqrt5", "sqrt6", "sqrt7", "sqrt13", "rational"]
NLIB = 16
def is_trivial(ci): return ci >= NLIB

def const(ci):
    n = NAMES[ci]; mp.mp.dps = max(mp.mp.dps, 30)
    if n == "pi": return mp.pi
    if n == "pi2": return mp.pi ** 2
    if n == "e": return mp.e
    if n == "e2": return mp.e ** 2
    if n == "ln2": return mp.log(2)
    if n == "ln3": return mp.log(3)
    if n == "gamma": return mp.euler
    if n == "catalan": return mp.catalan
    if n == "zeta3": return mp.zeta(3)
    if n == "gauss": return 1 / mp.agm(1, mp.sqrt(2))
    if n == "lemn": return 2 * mp.pi / mp.agm(1, mp.sqrt(2))
    if n == "asinh1": return mp.asinh(1)
    if n == "exp(pi/2)": return mp.exp(mp.pi / 2)
    if n == "cot1": return 1 / mp.tan(1)
    if n == "besselI1I0_2": return mp.besseli(1, 2) / mp.besseli(0, 2)
    if n == "besselK1K0_half": return mp.besselk(1, mp.mpf(1) / 2) / mp.besselk(0, mp.mpf(1) / 2)
    if n.startswith("sqrt"): return mp.sqrt(int(n[4:]))
    return mp.mpf(0)

def build():
    mp.mp.dps = 40
    vals = []; labs = []
    def push(ci, P, Q, R, S, c):
        den = R * c + S
        ok = np.abs(den) > 1e-9
        P, Q, R, S, den = P[ok], Q[ok], R[ok], S[ok], den[ok]
        v = (P * c + Q) / den
        ok = np.abs(v) < 1e4
        vals.append(v[ok]); labs.append(np.stack([np.full(ok.sum(), ci), P[ok], Q[ok], R[ok], S[ok]], 1).astype(np.int16))
    def full(ci, H):
        c = float(const(ci)); r = np.arange(-H, H + 1)
        P, Q, R, S = [x.ravel() for x in np.meshgrid(r, r, r, r, indexing="ij")]
        g = np.gcd(np.gcd(np.abs(P), np.abs(Q)), np.gcd(np.abs(R), np.abs(S)))
        ok = (g == 1) & (P * S - Q * R != 0) & ((R > 0) | ((R == 0) & (S > 0)))
        push(ci, P[ok], Q[ok], R[ok], S[ok], c)
    def fam(ci, H, which):
        c = float(const(ci)); r = np.arange(-H, H + 1)
        A, B, Cc = [x.ravel() for x in np.meshgrid(r, r, r, indexing="ij")]   # (q, r, s) for p = 0 ; (p, r, s) for q = 0
        if which == "p0": P = np.zeros_like(A); Q = A; R = B; S = Cc
        else: P = A; Q = np.zeros_like(A); R = B; S = Cc
        g = np.gcd(np.gcd(np.abs(P), np.abs(Q)), np.gcd(np.abs(R), np.abs(S)))
        ok = (g == 1) & (P * S - Q * R != 0) & ((R > 0) | ((R == 0) & (S > 0))) & (np.maximum.reduce([np.abs(P), np.abs(Q), np.abs(R), np.abs(S)]) > 12)
        push(ci, P[ok], Q[ok], R[ok], S[ok], c)
    big = {"pi", "pi2", "e", "catalan"}
    for ci in range(NLIB):
        full(ci, 12)
        fam(ci, 64 if NAMES[ci] in big else 24, "p0"); fam(ci, 64 if NAMES[ci] in big else 24, "q0")
    for ci in range(NLIB, NLIB + 6): full(ci, 8)
    pr = np.arange(-60, 61); Pp, Qq = np.meshgrid(pr, np.arange(1, 61), indexing="ij"); Pp, Qq = Pp.ravel(), Qq.ravel()
    ok = np.gcd(np.abs(Pp), Qq) == 1
    vals.append((Pp[ok] / Qq[ok]).astype(np.float64))
    labs.append(np.stack([np.full(ok.sum(), len(NAMES) - 1), Pp[ok], np.zeros(ok.sum(), int), np.zeros(ok.sum(), int), Qq[ok]], 1).astype(np.int16))
    v = np.concatenate(vals); lab = np.concatenate(labs)
    o = np.argsort(v, kind="stable")
    np.save("v3_vals.npy", v[o]); np.save("v3_lab.npy", lab[o])
    print("table entries", len(v), "bytes", v.nbytes + lab.nbytes)

if __name__ == "__main__":
    build()

# ---- narrow original grammar (the G0 grammar of legacy_v2): 12 library constants (indices 0..11) with full Moebius height <= 12, surds sqrt2,3,5,6,7 (indices 16..20) height <= 8, rationals |p|,q <= 60.
# A verified widened-grammar match is tagged `narrow` when its normalised label lies in this subset.
def narrow_ok(label):
    ci, p, q, r, s = label
    h = max(abs(p), abs(q), abs(r), abs(s))
    if ci < 12: return h <= 12
    if 16 <= ci <= 20: return h <= 8
    if NAMES[ci] == "rational": return abs(p) <= 60 and 1 <= s <= 60 and q == 0 and r == 0
    return False
