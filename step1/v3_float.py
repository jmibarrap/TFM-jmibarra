"""G0 evaluator (G0_FREEZE.md): adaptive-depth float64 convergents for every exact degree pair, outcome classification, float matching against Moebius images of a constants table.
Outcomes: 0 terminating/degenerate (b(n) = 0 for some n >= 1), 1 division by zero or non-finite (a convergent denominator vanishes / overflow), 2 convergent (settled between depths),
3 convergent after Richardson extrapolation (two independent triples of depths agree), 4 indeterminate at the cap (depth 2048)."""
import math, itertools
import numpy as np

DEPTHS = (64, 128, 256, 512, 1024, 2048)
CAP = DEPTHS[-1]
SETTLE = 1e-12

def decode(da, db, K, idx):
    """flat index -> coefficient arrays a[0..da], b[0..db] (int64); leading coefficients non-zero"""
    rad = [2 * K] + [2 * K + 1] * da + [2 * K] + [2 * K + 1] * db
    digs = []
    r = idx.copy()
    for R in reversed(rad):
        digs.append(r % R); r //= R
    digs = digs[::-1]
    def lead(d): return np.where(d < K, d - K, d - K + 1)
    a = [None] * (da + 1); b = [None] * (db + 1)
    a[da] = lead(digs[0]).astype(np.int64)
    for i in range(da): a[da - 1 - i] = (digs[1 + i] - K).astype(np.int64)
    b[db] = lead(digs[1 + da]).astype(np.int64)
    for i in range(db): b[db - 1 - i] = (digs[2 + da + i] - K).astype(np.int64)
    return a, b

def total_candidates(da, db, K): return (2 * K) ** 2 * (2 * K + 1) ** (da + db)

def peval(c, n):
    r = c[-1].astype(np.float64) if isinstance(c[-1], np.ndarray) else float(c[-1])
    for ci in reversed(c[:-1]): r = r * n + ci
    return r

def evaluate(da, db, K, idx):
    """returns dict of arrays over idx: code, L, tol, steps"""
    a, b = decode(da, db, K, idx)
    return evaluate_coeffs(da, db, a, b)

def evaluate_coeffs(da, db, a, b, K=None):
    """a, b: lists of int64 arrays (ascending coefficients, one array per slot); K bounds the integer roots of b (default: max |b_0|)"""
    m = len(a[0])
    if K is None: K = int(max(np.abs(b[0]).max(), 1))
    code = np.full(m, -1, np.int8); L = np.full(m, np.nan); tol = np.full(m, np.nan); steps = np.zeros(m, np.int64)
    # terminating: b(n) = 0 for some n in 1..K  (integer roots of b divide b0, |b0| <= K)
    term = np.zeros(m, bool)
    for n in range(1, K + 1):
        v = b[db].copy()
        for ci in reversed(b[:-1]): v = v * n + ci
        term |= (v == 0)
    code[term] = 0
    alive = np.nonzero(~term)[0]
    A = [x[alive].astype(np.float64) for x in a]; Bc = [x[alive].astype(np.float64) for x in b]
    pp = np.ones(len(alive)); p = A[0].copy(); qp = np.zeros(len(alive)); q = np.ones(len(alive))
    rec = {}
    n_cur = 0; small_q = np.zeros(len(alive), bool)
    ids = alive
    for stage, (d0, d1) in enumerate(zip((0,) + DEPTHS[:-1], DEPTHS)):
        for n in range(n_cur + 1, d1 + 1):
            an = peval(A, float(n)); bn = peval(Bc, float(n))
            pn = an * p + bn * pp; qn = an * q + bn * qp
            s = np.maximum(np.abs(pn), np.abs(qn)); s[s == 0] = 1.0
            pp, qp = p / s, q / s; p, q = pn / s, qn / s
            if n <= 40:
                small_q |= (np.abs(q) <= 1e-14 * np.maximum(np.abs(p), 1e-300))
            if n in DEPTHS:
                with np.errstate(all="ignore"): rec[n] = p / q
        n_cur = d1
        steps[ids] = d1
        if d1 in (128, 512, 2048):
            prev = {128: 64, 512: 256, 2048: 1024}[d1]
            with np.errstate(all="ignore"):
                cur, old = rec[d1], rec[prev]
                bad = ~np.isfinite(cur) | ~np.isfinite(old) | small_q
                scale = np.maximum(1.0, np.abs(cur))
                settled = (~bad) & (np.abs(cur - old) < SETTLE * scale)
            if d1 == 2048:
                # Richardson on the last depths: triples (512,1024,2048) and (256,512,1024)
                with np.errstate(all="ignore"):
                    def rich(x0, x1, x2):
                        rho = (x0 - x1) / (x1 - x2)
                        ok = np.isfinite(rho) & (rho > 1.2) & (rho < 5000)
                        return np.where(ok, x2 - (x1 - x2) / (rho - 1), np.nan)
                    r1 = rich(rec[512], rec[1024], rec[2048]); r0 = rich(rec[256], rec[512], rec[1024])
                    agree = np.abs(r1 - r0)
                    extr = (~bad) & (~settled) & np.isfinite(agree) & (agree < 1e-9 * np.maximum(1.0, np.abs(r1)))
                code[ids[settled]] = 2; L[ids[settled]] = rec[d1][settled]; tol[ids[settled]] = 3e-10 * scale[settled]
                code[ids[extr]] = 3; L[ids[extr]] = r1[extr]; tol[ids[extr]] = np.maximum(3e-9, 10 * agree[extr] / np.maximum(1, np.abs(r1[extr]))) * np.maximum(1, np.abs(r1[extr]))
                code[ids[bad & ~settled]] = 1
                # v2 (G1 tuning T1): higher-order Richardson, S_n = S + sum_{j=1..m} c_j n^-j on the six depths; m = 5 vs m = 4 (last five depths) must agree to 1e-9
                rest0 = (~bad) & (~settled) & (~extr)
                extr2 = np.zeros(len(ids), bool)
                if rest0.any():
                    ii = np.nonzero(rest0)[0]
                    ns_ = np.array(DEPTHS, float)
                    Y = np.stack([rec[d][ii] for d in DEPTHS], 1)
                    def polyrich(cols, m):
                        M = np.concatenate([np.ones((len(cols), 1)), (1.0 / ns_[cols])[:, None] ** np.arange(1, m + 1)[None, :]], 1)
                        return np.linalg.solve(M, Y[:, cols].T).T[:, 0] if False else (np.linalg.inv(M) @ Y[:, cols].T)[0]
                    with np.errstate(all="ignore"):
                        S5 = polyrich(list(range(6)), 5); S4 = polyrich(list(range(1, 6)), 4)
                        ag = np.abs(S5 - S4)
                        okp = np.isfinite(S5) & np.isfinite(ag) & (ag < 1e-9 * np.maximum(1.0, np.abs(S5)))
                    jj = ii[okp]
                    extr2[jj] = True
                    code[ids[jj]] = 3; L[ids[jj]] = S5[okp]
                    tol[ids[jj]] = np.maximum(3e-9, 10 * ag[okp] / np.maximum(1, np.abs(S5[okp]))) * np.maximum(1, np.abs(S5[okp]))
                rest = ~(settled | extr | bad | extr2)
                code[ids[rest]] = 4
                keep = np.zeros(len(ids), bool)
            else:
                code[ids[settled]] = 2; L[ids[settled]] = cur[settled]; tol[ids[settled]] = 3e-10 * scale[settled]
                dead = bad & ~settled
                code[ids[dead]] = 1
                keep = ~(settled | dead)
            if keep.any() or d1 == 2048:
                pass
            if d1 != 2048:
                ids = ids[keep]
                A = [x[keep] for x in A]; Bc = [x[keep] for x in Bc]
                pp, p, qp, q = pp[keep], p[keep], qp[keep], q[keep]; small_q = small_q[keep]
                for k in list(rec): rec[k] = rec[k][keep]
                if len(ids) == 0: break
    code[code == -1] = 4
    return dict(code=code, L=L, tol=tol, steps=steps, a=a, b=b)

def build_table(H=12, Hs=8):
    """sorted float table of Moebius images (p C + q)/(r C + s), gcd 1, r > 0 or (r = 0, s > 0); constants: 12 library, 5 quadratic surds, rationals"""
    import mpmath as mp
    mp.mp.dps = 40
    lib = [("pi", mp.pi), ("pi2", mp.pi ** 2), ("e", mp.e), ("e2", mp.e ** 2), ("ln2", mp.log(2)), ("ln3", mp.log(3)), ("gamma", mp.euler), ("catalan", mp.catalan),
           ("zeta3", mp.zeta(3)), ("gauss", 1 / mp.agm(1, mp.sqrt(2))), ("lemn", 2 * mp.pi / mp.agm(1, mp.sqrt(2))), ("asinh1", mp.asinh(1))]
    surd = [("sqrt2", mp.sqrt(2)), ("sqrt3", mp.sqrt(3)), ("sqrt5", mp.sqrt(5)), ("sqrt6", mp.sqrt(6)), ("sqrt7", mp.sqrt(7))]
    names = [n for n, _ in lib] + [n for n, _ in surd] + ["rational"]
    vals = []; labels = []
    def add(ci, c, Hh):
        r = np.arange(-Hh, Hh + 1)
        P, Q, R, S = np.meshgrid(r, r, r, r, indexing="ij")
        P, Q, R, S = P.ravel(), Q.ravel(), R.ravel(), S.ravel()
        g = np.gcd(np.gcd(np.abs(P), np.abs(Q)), np.gcd(np.abs(R), np.abs(S)))
        ok = (g == 1) & (P * S - Q * R != 0) & ((R > 0) | ((R == 0) & (S > 0)))
        P, Q, R, S = P[ok], Q[ok], R[ok], S[ok]
        den = R * c + S
        ok = np.abs(den) > 1e-9
        P, Q, R, S, den = P[ok], Q[ok], R[ok], S[ok], den[ok]
        v = (P * c + Q) / den
        ok = np.abs(v) < 1e4
        vals.append(v[ok]); labels.append(np.stack([np.full(ok.sum(), ci), P[ok], Q[ok], R[ok], S[ok]], 1))
    for ci, (n, c) in enumerate(lib): add(ci, float(c), H)
    for j, (n, c) in enumerate(surd): add(len(lib) + j, float(c), Hs)
    # rationals p/q as (p*1 + 0)/(0*1 + q): constant 'rational' with c = 0 is degenerate; add directly
    pr = np.arange(-60, 61); Pp, Qq = np.meshgrid(pr, np.arange(1, 61), indexing="ij"); Pp, Qq = Pp.ravel(), Qq.ravel()
    ok = np.gcd(np.abs(Pp), Qq) == 1
    vals.append((Pp[ok] / Qq[ok]).astype(np.float64)); labels.append(np.stack([np.full(ok.sum(), len(lib) + len(surd)), Pp[ok], np.zeros(ok.sum(), int), np.zeros(ok.sum(), int), Qq[ok]], 1))
    v = np.concatenate(vals); lab = np.concatenate(labels).astype(np.int32)
    o = np.argsort(v, kind="stable")
    return v[o], lab[o], names

def window_hits(L, tol, vals):
    lo = np.searchsorted(vals, L - tol); hi = np.searchsorted(vals, L + tol)
    return lo, hi
