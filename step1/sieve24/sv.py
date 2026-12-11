"""sieve24 (PREREG.md, commit d9621be). python sv.py (ev24 python) -> results.txt, results.pkl"""
import os, sys, math, itertools, pickle, time, warnings, logging
from fractions import Fraction as Fr
warnings.filterwarnings("ignore"); logging.getLogger("pgmpy").setLevel(logging.ERROR)
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in ("reach24", "learn_known", "predict24"): sys.path.insert(0, os.path.join(S1, p))
import rc
from EDAspy.optimization.custom.probabilistic_models import BN, UniCategorical
from pgmpy.estimators import HillClimbSearch, BDeuScore, BayesianEstimator
from pgmpy.models import BayesianNetwork
KEEP = [1e-4, 1e-3, 1e-2, 1e-1]; NS = 10_000_000

def fit_mi(C, dom):
    m = UniCategorical([str(i) for i in range(len(dom))])
    m.prob_table = {str(i): {k: (np.sum(C[:, i] == k) + 1) / (len(C) + dom[i]) for k in range(dom[i])} for i in range(len(dom))}
    lp = [np.log(np.array([m.prob_table[str(i)][k] for k in range(dom[i])])) for i in range(len(dom))]
    return m, (lambda X: sum(lp[i][X[:, i]] for i in range(len(dom))))

def fit_m(C, dom, names):
    V = [str(i) for i in range(len(dom))]
    d = pd.DataFrame({v: pd.Categorical(C[:, i], categories=list(range(dom[i]))) for i, v in enumerate(V)})
    dag = HillClimbSearch(d).estimate(scoring_method=BDeuScore(d, equivalent_sample_size=10), max_iter=1000, show_progress=False)
    bn = BayesianNetwork(); bn.add_nodes_from(V); bn.add_edges_from(dag.edges())
    bn.fit(d, estimator=BayesianEstimator, prior_type="K2", state_names={v: list(range(dom[i])) for i, v in enumerate(V)})
    m = BN(V); m.pm = bn
    tabs = []
    for v in V:
        cpd = bn.get_cpds(v); ev = cpd.variables[1:]
        assert all(cpd.state_names[x] == list(range(dom[int(x)])) for x in [v] + ev)
        tabs.append((int(v), [int(e) for e in ev], np.log(cpd.values.reshape([dom[int(v)]] + [dom[int(e)] for e in ev]))))
    def score(X):
        s = np.zeros(len(X))
        for v, ev, T in tabs: s += T[(X[:, v],) + tuple(X[:, e] for e in ev)]
        return s
    return m, score, [(names[int(a)], names[int(b)]) for a, b in bn.edges()]

def rank_fraction(s_univ, s_h):
    s_sorted = np.sort(s_univ); n = len(s_sorted)
    above = n - np.searchsorted(s_sorted, s_h, side="right"); eq = np.searchsorted(s_sorted, s_h, side="right") - np.searchsorted(s_sorted, s_h, side="left")
    return (above + 0.5 * eq) / n

def is_sq(x): x = np.asarray(x, np.int64); r = np.floor(np.sqrt(np.maximum(x, 0)) + 0.5).astype(np.int64); return (x >= 0) & (r * r == x)

def summarise(rf, label, usize, L):
    out = {}
    for s, v in rf.items():
        v = np.sort(np.array(v)); n = len(v); rec = [float(np.mean(v <= k)) for k in KEEP]
        s50 = v[math.ceil(0.5 * n) - 1]; s80 = v[math.ceil(0.8 * n) - 1]; out[s] = dict(recall=rec, S50=float(s50), S80=float(s80))
        L.append(f"  {s:4s} recall@0.01% {rec[0]:.3f} @0.1% {rec[1]:.3f} @1% {rec[2]:.3f} @10% {rec[3]:.3f} | S50 {s50:.2e} ({s50 * usize:.3g} cand.) | S80 {s80:.2e} ({s80 * usize:.3g} cand.)")
    return out

def run24(L):
    X = np.array(pickle.load(open(os.path.join(S1, "predict24", "stepX.pkl"), "rb"))["remaining"], np.int64)
    POOL = sorted({Fr(p, q) for q in (1, 2) for p in range(-4, 5)}); pidx = {r: i for i, r in enumerate(POOL)}
    MS = list(itertools.combinations_with_replacement(range(len(POOL)), 4)); MSa = np.array(MS)
    monic = []
    for ms in MS:
        c = [Fr(1)]
        for i in ms:
            r = POOL[i]; nc = [Fr(0)] * (len(c) + 1)
            for j, x in enumerate(c): nc[j + 1] += x; nc[j] -= x * r
            c = nc
        monic.append(max(abs(float(x)) for x in c))
    monic = np.array(monic)
    folds = np.random.default_rng(2).permutation(93) % 5; rf = {s: [] for s in ("U", "R", "MI", "M", "RMI")}; arcs = []; sizes = []; ninside = 0; dropped = 0
    names = ["a2", "a1", "a0", "b4", "r1", "r2", "r3", "r4"]
    def enc(rows, doms_vals):
        """class rows -> codes (a2, a1, a0, b4, r1..r4) or None if outside"""
        out = []
        for r in rows:
            rr = rc.roots_of(list(r[3:]))
            roots = sorted(x for x, m in rr.items() for _ in range(m)) if rr else None
            if roots is None or any(x not in pidx for x in roots) or any(int(r[k]) not in doms_vals[j] for j, k in enumerate((2, 1, 0, 7))): out.append(None); continue
            out.append([doms_vals[j][int(r[k])] for j, k in enumerate((2, 1, 0, 7))] + [pidx[x] for x in roots])
        return out
    for f in range(5):
        tr, te = X[folds != f], X[folds == f]
        vals = [sorted(set(tr[:, k].tolist())) for k in (2, 1, 0, 7)]; dv = [{v: i for i, v in enumerate(s)} for s in vals]
        dom = [len(s) for s in vals] + [len(POOL)] * 4; usize = math.prod(dom[:4]) * len(MS); sizes.append(usize)
        Ctr = [c for c in enc(tr, dv) if c is not None]; dropped += len(tr) - len(Ctr); Ctr = np.array(Ctr, np.int64)
        H = [c for c in enc(te, dv) if c is not None]; ninside += len(H)
        if not H: continue
        H = np.array(H, np.int64)
        rng = np.random.default_rng(100 + f)
        Sx = np.column_stack([rng.integers(0, dom[j], NS) for j in range(4)] + [MSa[rng.integers(0, len(MS), NS)]])
        A = [np.array(v, np.int64) for v in vals]
        def rule_score(Z, mi_s=None):
            a2, a1, a0, b4 = (A[j][Z[:, j]] for j in range(4))
            rule = is_sq(a2 * a2 + 4 * b4).astype(float)
            msi = np.array([MS.index(tuple(r)) for r in Z[:, 4:].tolist()]) if len(Z) < 1000 else None
            return rule, a0, a1, a2, b4, msi
        # monic max per sampled multiset: sampled via index, recompute index for hidden
        ms_index = {m: i for i, m in enumerate(MS)}
        def maxabs(Z):
            idx = np.array([ms_index[tuple(r)] for r in Z[:, 4:].tolist()]) if len(Z) < NS else None
            return idx
        si = rng  # noqa
        samp_ms = None
        # recompute sampled multiset indices cheaply: regenerate with same rng stream is not possible; encode multisets to index via lookup on tuples
        key = Sx[:, 4] * 13 ** 3 + Sx[:, 5] * 13 ** 2 + Sx[:, 6] * 13 + Sx[:, 7]
        lut = np.zeros(13 ** 4, np.int64)
        for i, m in enumerate(MS): lut[m[0] * 13 ** 3 + m[1] * 13 ** 2 + m[2] * 13 + m[3]] = i
        ms_s = lut[key]; hk = H[:, 4] * 13 ** 3 + H[:, 5] * 13 ** 2 + H[:, 6] * 13 + H[:, 7]; ms_h = lut[hk]
        def R(Z, msi):
            a2, a1, a0, b4 = (A[j][Z[:, j]] for j in range(4))
            rule = is_sq(a2 * a2 + 4 * b4).astype(float); mx = np.maximum.reduce([np.abs(a0), np.abs(a1), np.abs(a2), np.abs(b4) * monic[msi], np.abs(b4)]).astype(float)
            return rule, mx
        _, mi_score = fit_mi(Ctr, dom); _, m_score, a = fit_m(Ctr, dom, names); arcs.append(a)
        ru_s, mx_s = R(Sx, ms_s); ru_h, mx_h = R(H, ms_h)
        mi_s, mi_h = mi_score(Sx), mi_score(H)
        rf["U"] += list(np.random.default_rng(7 + f).random(len(H)))
        rf["R"] += list(rank_fraction(1e9 * ru_s - mx_s, 1e9 * ru_h - mx_h))
        rf["MI"] += list(rank_fraction(mi_s, mi_h))
        rf["M"] += list(rank_fraction(m_score(Sx), m_score(H)))
        rf["RMI"] += list(rank_fraction(1e6 * ru_s + mi_s, 1e6 * ru_h + mi_h))
        print(f"fold {f}: universe {usize:.3g}, training rows {len(Ctr)}, hidden inside {len(H)}, M arcs {a}", flush=True)
    L.append(f"(2,4): hidden classes inside the universe {ninside} of 93; training classes outside the universe (left out of fitting) {dropped} over folds; mean universe size {np.mean(sizes):.3g}")
    L.append(f"  M arcs per fold: {arcs}")
    return summarise(rf, "(2,4)", np.mean(sizes), L), arcs

def run12(L):
    d = np.load(os.path.join(S1, "mitm_eda", "census_K8.npz")); V, INV = d["V"], d["inv"]; U = V[~INV]
    import lk
    Hh = lk.hits179()[:, [1, 0, 4, 3, 2]]                               # box order a0 a1 b0 b1 b2
    DOMV = [list(range(-8, 9)), list(range(1, 9)), list(range(-8, 9)), list(range(-8, 9)), [v for v in range(-8, 9) if v]]
    dv = [{v: i for i, v in enumerate(s)} for s in DOMV]; dom = [len(s) for s in DOMV]
    code = lambda W: np.stack([np.array([dv[j][int(x)] for x in W[:, j]]) for j in range(5)], 1)
    Cu = code(U); Ch = code(Hh); names = ["a0", "a1", "b0", "b1", "b2"]
    rule = lambda W: (is_sq(W[:, 1] ** 2 + 4 * W[:, 4]) & is_sq(W[:, 3] ** 2 - 4 * W[:, 2] * W[:, 4])).astype(float)
    mx = lambda W: np.abs(W).max(1).astype(float)
    sR_u = 1e9 * rule(U) - mx(U)
    folds = np.random.default_rng(2).permutation(179) % 5; rf = {s: [] for s in ("U", "R", "MI", "M")}; arcs = []
    for f in range(5):
        tr, te = Ch[folds != f], Ch[folds == f]; Wte = Hh[folds == f]
        _, mi_score = fit_mi(tr, dom); _, m_score, a = fit_m(tr, dom, names); arcs.append(a)
        rf["U"] += list(np.random.default_rng(7 + f).random(len(te)))
        rf["R"] += list(rank_fraction(sR_u, 1e9 * rule(Wte) - mx(Wte)))
        rf["MI"] += list(rank_fraction(mi_score(Cu), mi_score(te)))
        rf["M"] += list(rank_fraction(m_score(Cu), m_score(te)))
    L.append(f"\n(1,2) box: universe {len(U)} valid candidates (exact ranks); 179 hidden over folds; M arcs per fold: {arcs}")
    return summarise(rf, "(1,2)", len(U), L), arcs

if __name__ == "__main__":
    t0 = time.time(); L = []
    r24, a24 = run24(L); r12, a12 = run12(L)
    sv = min(r24["M"]["S50"], r24["MI"]["S50"]) <= 0.01
    L.append(f"\nSV (S50 of M or MI <= 1% of the universe, (2,4)): {'HOLDS' if sv else 'FAILS'} (M {r24['M']['S50']:.3g}, MI {r24['MI']['S50']:.3g})")
    L.append(f"run time {time.time() - t0:.0f}s")
    pickle.dump(dict(r24=r24, r12=r12, arcs24=a24, arcs12=a12, sv=sv), open(os.path.join(HERE, "results.pkl"), "wb"))
    open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
