"""predict24 shared code: support, models (pgmpy BDeu + K2 tables inside EDAspy BN, sampled by EDAspy relabelled), vectorised canonical form,
splitting b-parts (rule), arms U / MI / M / R / RMI."""
import os, sys, math, pickle, time, warnings, logging, itertools
warnings.filterwarnings("ignore"); logging.getLogger("pgmpy").setLevel(logging.ERROR)
import numpy as np, pandas as pd
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
sys.path.insert(0, S1)
import triage_lib as T
from EDAspy.optimization.custom.probabilistic_models import BN, UniCategorical
from pgmpy.estimators import HillClimbSearch, BDeuScore, BayesianEstimator
from pgmpy.models import BayesianNetwork
NAMES = ["a0", "a1", "a2", "b0", "b1", "b2", "b3", "b4"]; VARS = [str(i) for i in range(8)]

def support(X):
    return [np.array(sorted(set(int(v) for v in X[:, i])), np.int64) for i in range(8)]

class Model:
    """kind 'MI' (independent, add-one) or 'M' (BDeu ESS 10 structure, K2 = add-one tables); sampled with EDAspy's BN.sample / UniCategorical.sample on ranks"""
    def __init__(self, kind, X, S):
        self.kind, self.S = kind, S
        R = np.stack([np.searchsorted(S[i], X[:, i].astype(np.int64)) for i in range(8)], 1)
        if kind == "MI":
            self.m = UniCategorical(VARS)
            self.m.prob_table = {VARS[i]: {k: (np.sum(R[:, i] == k) + 1) / (len(R) + len(S[i])) for k in range(len(S[i]))} for i in range(8)}
            self.arcs = []
        else:
            d = pd.DataFrame(R, columns=VARS).astype(pd.CategoricalDtype(categories=None))
            d = pd.DataFrame({v: pd.Categorical(R[:, i], categories=list(range(len(S[i])))) for i, v in enumerate(VARS)})
            dag = HillClimbSearch(d).estimate(scoring_method=BDeuScore(d, equivalent_sample_size=10), max_iter=1000, show_progress=False)
            bn = BayesianNetwork(); bn.add_nodes_from(VARS); bn.add_edges_from(dag.edges())
            bn.fit(d, estimator=BayesianEstimator, prior_type="K2", state_names={v: list(range(len(S[i]))) for i, v in enumerate(VARS)})
            self.m = BN(VARS); self.m.pm = bn
            self.arcs = [(NAMES[int(a)], NAMES[int(b)]) for a, b in bn.edges()]
    def sample(self, n):
        Rk = np.asarray(self.m.sample(n)).astype(np.int64)
        return np.stack([self.S[i][Rk[:, i]] for i in range(8)], 1)

def uniform(S, n, rng): return np.stack([S[i][rng.integers(0, len(S[i]), n)] for i in range(8)], 1)

# ------------------------------------------------------------------ canonical form (vectorised, exact int64)
def canon_vec(V):
    V = V.astype(np.int64).copy()
    neg = V[:, 2] < 0; V[neg, 0:3] *= -1
    a0, a1, a2 = V[:, 0], V[:, 1], V[:, 2]
    k = np.floor_divide(a2 - a1, 2 * a2)
    na0 = a0 + a1 * k + a2 * k * k; na1 = a1 + 2 * a2 * k
    b = [V[:, 3 + i] for i in range(5)]
    nb = [sum(b[i] * math.comb(i, j) * k ** (i - j) for i in range(j, 5)) for j in range(5)]
    ga = np.gcd.reduce(np.abs(np.stack([na0, na1, a2], 1)), axis=1); gb = np.gcd.reduce(np.abs(np.stack(nb, 1)), axis=1)
    c = np.ones(len(V), np.int64)
    for cc in range(2, int(ga.max()) + 1 if len(ga) else 2):
        ok = (ga % cc == 0) & (gb % (cc * cc) == 0); c[ok] = cc
    return np.stack([na0 // c, na1 // c, a2 // c] + [x // (c * c) for x in nb], 1)

def keys(V):  # hashable row keys
    return [tuple(r) for r in V.tolist()]

# ------------------------------------------------------------------ rule: rational characteristic roots + b splits over Q
def is_sq(x):
    x = np.asarray(x, np.int64); r = np.floor(np.sqrt(np.maximum(x, 0)) + 0.5).astype(np.int64)
    return (x >= 0) & (r * r == x)

def splits_exact(b):
    r = T.int_roots_poly([Fr(int(x)) for x in b]); return sum(r.values()) == 4

def splitting_bparts(Sb, log=print):
    """all (b0..b4) in the product of the b supports that split over Q. Numerical screen (companion eigenvalues) then exact check."""
    S0, S1_, S2, S3, S4 = Sb; out = []; t0 = time.time()
    G = np.array(list(itertools.product(S1_, S2, S3, S4)), np.int64)          # b1 b2 b3 b4
    for bi, b0 in enumerate(S0):
        B = np.column_stack([np.full(len(G), b0), G])
        C = np.zeros((len(B), 4, 4)); C[:, 1:, :3] = np.eye(3)
        C[:, :, 3] = -B[:, :4] / B[:, 4:5]
        ev = np.linalg.eigvals(C)
        real = np.all(np.abs(ev.imag) < 1e-3 * (1 + np.abs(ev.real)), 1)
        cand = np.nonzero(real)[0]
        if len(cand):
            # rational screen: each root r times some divisor q of |b4| close to an integer
            b4 = np.abs(B[cand, 4]); R = ev[cand].real; ok = np.ones(len(cand), bool)
            qmax = int(b4.max()); good = np.zeros((len(cand), 4), bool)
            for q in range(1, qmax + 1):
                d = (b4 % q == 0)[:, None]
                good |= d & (np.abs(R * q - np.round(R * q)) < 1e-3 * (1 + np.abs(R * q)))
            cand = cand[good.all(1)]
            for c in cand:
                if splits_exact(B[c]): out.append(B[c].copy())
        if bi % 10 == 0: log(f"  b0 {bi + 1}/{len(S0)}: splitting so far {len(out)} ({time.time() - t0:.0f}s)")
    return np.array(out, np.int64).reshape(-1, 5)

def rule_mask(V, split_set):
    ok = is_sq(V[:, 2] ** 2 + 4 * V[:, 7])
    bk = [tuple(r) for r in V[:, 3:8].tolist()]
    return ok & np.array([k in split_set for k in bk])

def rule_list_R(S, Bsplit, limit):
    """R: rule candidates in S, ordered by max |coef|, then sum |coef|, then lexicographic; first `limit`"""
    A = np.array(list(itertools.product(S[0], S[1], S[2])), np.int64)          # a0 a1 a2
    ma, sa = np.abs(A).max(1), np.abs(A).sum(1); mb, sb = np.abs(Bsplit).max(1), np.abs(Bsplit).sum(1)
    hs = np.unique(np.r_[ma, mb]); out = []
    for h in hs:                                                               # grow the height until `limit` candidates exist
        ia = np.nonzero(ma <= h)[0]; ib = np.nonzero(mb <= h)[0]
        cnt = 0; parts = []
        for j in ib:
            sel = ia[is_sq(A[ia, 2] ** 2 + 4 * Bsplit[j, 4])]
            if len(sel): parts.append(np.column_stack([A[sel], np.repeat(Bsplit[j][None], len(sel), 0)])); cnt += len(sel)
        if cnt >= limit or h == hs[-1]:
            V = np.concatenate(parts) if parts else np.zeros((0, 8), np.int64)
            o = np.lexsort(tuple(V[:, ::-1].T) + (np.abs(V).sum(1), np.abs(V).max(1)))
            return V[o[:limit]]
    return np.zeros((0, 8), np.int64)

def rmi_sampler(mi, Bsplit, rng):
    """independent marginals restricted to the rule: b-part from the splitting list with weight prod of MI marginals, a-part from MI marginals,
    accepted when a2^2 + 4 b4 is a square. Returns a function n -> rows."""
    P = mi.m.prob_table; S = mi.S
    w = np.ones(len(Bsplit))
    for j in range(5):
        idx = np.searchsorted(S[3 + j], Bsplit[:, j]); w *= np.array([P[VARS[3 + j]][int(k)] for k in idx])
    w /= w.sum()
    pa = [np.array([P[VARS[i]][k] for k in range(len(S[i]))]) for i in range(3)]
    def draw(n):
        out = []
        while sum(len(o) for o in out) < n:
            m = 4 * n; bi = rng.choice(len(Bsplit), size=m, p=w)
            A = np.stack([S[i][rng.choice(len(S[i]), size=m, p=pa[i])] for i in range(3)], 1)
            ok = is_sq(A[:, 2] ** 2 + 4 * Bsplit[bi, 4]); out.append(np.column_stack([A[ok], Bsplit[bi[ok]]]))
        return np.concatenate(out)[:n]
    return draw

def run_stochastic(draw, budgets, hidden, batch=100000, cap=20_000_000):
    """draws until max(budgets) distinct or cap calls; returns hidden classes proposed at each budget, distinct, calls"""
    seen = set(); first = {}; calls = 0; hid = set(hidden); B = max(budgets)
    while len(seen) < B and calls < cap:
        V = draw(batch); calls += len(V)
        newrows = []
        for r in V.tolist():
            t = tuple(r)
            if t not in seen:
                seen.add(t); newrows.append(r)
                if len(seen) >= B: break
        if newrows:
            Cn = canon_vec(np.array(newrows, np.int64)); base = len(seen) - len(newrows)
            for i, c in enumerate(Cn.tolist()):
                c = tuple(c)
                if c in hid and c not in first: first[c] = base + i + 1
    return {b: sum(1 for v in first.values() if v <= b) for b in budgets}, len(seen), calls

def run_ordered(V, budgets, hidden):
    hid = set(hidden); C = canon_vec(V) if len(V) else V; first = {}
    for i, c in enumerate(keys(C)):
        if c in hid and c not in first: first[c] = i + 1
    return {b: sum(1 for v in first.values() if v <= b) for b in budgets}, len(V)
