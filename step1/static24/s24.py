"""static24 (PREREG.md, commit 3f27e2e). python s24.py  (ev24 python) -> results.pkl, results.txt"""
import os, sys, math, itertools, collections, pickle, time, warnings, logging
from fractions import Fraction as Fr
warnings.filterwarnings("ignore"); logging.getLogger("pgmpy").setLevel(logging.ERROR)
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); LEG = os.path.join(S1, "..", "legacy_v2", "pro")
sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "archive_eda")); sys.path.insert(0, LEG)
import triage_lib as T
import ae_b
from genroots import ROOTSETS
from EDAspy.optimization.custom.probabilistic_models import BN
from pgmpy.estimators import HillClimbSearch, BDeuScore
R1N = ["a0", "a1", "a2", "b0", "b1", "b2", "b3", "b4"]; R2N = ["u1", "u0", "e3", "e2", "e1", "e0", "r4"]
T2PAIRS = {frozenset(p) for p in [("u1", "u0")] + [(u, e) for u in ("u1", "u0") for e in ("e3", "e2", "e1", "e0")]}

# ------------------------------------------------------------------ canonical form and representations
def canon(a, b):
    a, b = [int(x) for x in a], [int(x) for x in b]
    if a[2] < 0: a = [-x for x in a]
    a2, a1 = a[2], a[1]
    k = math.floor((a2 - a1) / (2 * a2))                    # largest k with a1 + 2 a2 k <= a2; then > -a2 automatically
    while a1 + 2 * a2 * k > a2: k -= 1
    while a1 + 2 * a2 * k <= -a2: k += 1
    a = [int(x) for x in T.pshift([Fr(x) for x in a], k)]; b = [int(x) for x in T.pshift([Fr(x) for x in b], k)]
    a = (a + [0, 0, 0])[:3]; b = (b + [0] * 5)[:5]
    ga = 0
    for x in a: ga = math.gcd(ga, abs(x))
    gb = 0
    for x in b: gb = math.gcd(gb, abs(x))
    c = max(cc for cc in range(1, ga + 1) if ga % cc == 0 and gb % (cc * cc) == 0)
    return tuple(x // c for x in a) + tuple(x // (c * c) for x in b)

def r2(v):
    a0, a1, a2, b0, b1, b2, b3, b4 = v
    return (Fr(a1, a2), Fr(a0, a2), Fr(b3, b4), Fr(b2, b4), Fr(b1, b4), Fr(b0, b4), Fr(b4, a2 * a2))

def hits():
    import csv
    rows = [r for r in csv.DictReader(open(os.path.join(LEG, "formula_audit_table.csv"), encoding="utf-8")) if r["degree"] == "(2,4)" and r["kind"] in ("K", "E", "F", "F'", "N")]
    out = []
    for r in rows:
        a, b = ae_b.parse_poly(r["a"], 2), ae_b.parse_poly(r["b"], 4)
        ai, bi, chain = T.deflate_all(a, b)
        if chain or len(T.trim(list(ai))) != 3 or len(T.trim(list(bi))) != 5: continue
        out.append(dict(v=canon(a, b), stage="exhaustive scan, Stage B" in r["origins"], eda="(2,4) EDA" in r["origins"]))
    return out

def control_e08(n):
    rng = np.random.default_rng(11); out = []
    while len(out) < n:
        a2, a1, a0, s = int(rng.integers(1, 13)), int(rng.integers(-24, 25)), int(rng.integers(-24, 25)), int(rng.choice([-1, 1]))
        f = [(int(rng.integers(1, 5)), int(rng.integers(-6, 7))) for _ in range(4)]
        if any(q > 0 and q % p == 0 for p, q in f) or a2 * a2 + 4 * s * math.prod(p for p, _ in f) < 0: continue
        b = [s]
        for p, q in f:
            nb = [0] * (len(b) + 1)
            for j, c in enumerate(b): nb[j + 1] += c * p; nb[j] -= c * q
            b = nb
        out.append(canon([a0, a1, a2], b))
    return out

def control_stageB(n):
    rng = np.random.default_rng(12); out = []
    while len(out) < n:
        rs = ROOTSETS[int(rng.integers(0, len(ROOTSETS)))]
        A, A1, lam, B = int(rng.integers(1, 36)), int(rng.integers(-72, 72)), int(rng.integers(-54, 54)), int(rng.integers(-180, 180))
        if B == 0: continue
        b = [-B]
        for r in rs:
            c, d = r.denominator, r.numerator                  # factor (c n - d)
            nb = [0] * (len(b) + 1)
            for j, x in enumerate(b): nb[j + 1] += x * c; nb[j] -= x * d
            b = nb
        out.append(canon([lam, A1, A], b))
    return out

# ------------------------------------------------------------------ statistics
def codes(X):
    return np.stack([pd.factorize(pd.Series([str(x) for x in X[:, i]]))[0] for i in range(X.shape[1])], 1)
def mi_codes(x, y):
    n = len(x); j = x.astype(np.int64) * (y.max() + 1) + y
    _, cj = np.unique(j, return_counts=True); _, cx = np.unique(x, return_counts=True); _, cy = np.unique(y, return_counts=True)
    hx = -(cx / n * np.log(cx / n)).sum(); hy = -(cy / n * np.log(cy / n)).sum(); hj = -(cj / n * np.log(cj / n)).sum()
    return hx + hy - hj
def mi_table(C, names, rng, nsh=1000):
    out = {}
    for i, j in itertools.combinations(range(C.shape[1]), 2):
        x, y = C[:, i], C[:, j]
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2: out[(names[i], names[j])] = dict(mi=0.0, null=0.0, exc=0.0, p=1.0); continue
        r = mi_codes(x, y); null = np.array([mi_codes(x, rng.permutation(y)) for _ in range(nsh)])
        out[(names[i], names[j])] = dict(mi=float(r), null=float(null.mean()), exc=float(r - null.mean()), p=float((1 + (null >= r).sum()) / (nsh + 1)))
    return out
def spearman_table(F, names, rng, nsh=1000):
    out = {}
    for i, j in itertools.combinations(range(F.shape[1]), 2):
        x, y = F[:, i], F[:, j]
        if np.ptp(x) == 0 or np.ptp(y) == 0: out[(names[i], names[j])] = dict(rho=0.0, p=1.0); continue
        rx, ry = stats.rankdata(x), stats.rankdata(y); r = np.corrcoef(rx, ry)[0, 1]
        null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(nsh)])
        out[(names[i], names[j])] = dict(rho=float(r), p=float((1 + (np.abs(null) >= abs(r)).sum()) / (nsh + 1)))
    return out

def arcs_of(C, names, score):
    cols = [i for i in range(C.shape[1]) if len(np.unique(C[:, i])) > 1]
    R = np.stack([np.unique(C[:, i], return_inverse=True)[1] for i in cols], 1)
    if score == "BIC":
        m = BN([str(k) for k in range(len(cols))]); m.learn(R); e = m.print_structure()
    else:
        d = pd.DataFrame(R, columns=[str(k) for k in range(len(cols))], dtype="category")
        e = HillClimbSearch(d).estimate(scoring_method=BDeuScore(d, equivalent_sample_size=10), max_iter=1000, show_progress=False).edges()
    return [(names[cols[int(a)]], names[cols[int(b)]]) for a, b in e]

def heldout(C, names, score):
    nv = [len(np.unique(C[:, i])) for i in range(C.shape[1])]
    folds = np.random.default_rng(2).permutation(len(C)) % 5; li, ln = np.zeros(len(C)), np.zeros(len(C)); fa = []
    def ll(tr, te, edges):
        pa = {i: [] for i in range(len(names))}
        for a, b in edges: pa[names.index(b)].append(names.index(a))
        out = np.zeros(len(te))
        for i in range(len(names)):
            P = pa[i]; cj = collections.Counter(tuple(r[P]) + (r[i],) for r in tr); cp = collections.Counter(tuple(r[P]) for r in tr)
            for t, r in enumerate(te): out[t] += math.log((cj[tuple(r[P]) + (r[i],)] + 1) / (cp[tuple(r[P])] + nv[i]))
        return out
    for f in range(5):
        tr, te = C[folds != f], C[folds == f]; e = arcs_of(tr, names, score); fa.append(e)
        li[folds == f] = ll(tr, te, []); ln[folds == f] = ll(tr, te, e)
    d = ln - li; s = d.std(ddof=1); h = stats.t.ppf(0.975, len(d) - 1) * s / math.sqrt(len(d)) if s > 0 else 0.0
    return dict(ind=float(li.mean()), net=float(ln.mean()), diff=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), fold_arcs=fa)

def is_rat_square(q):
    if q < 0: return False
    q = Fr(q); return math.isqrt(q.numerator) ** 2 == q.numerator and math.isqrt(q.denominator) ** 2 == q.denominator

def analyse(name, V, rep, with_bn=True, nsh=1000):
    X = np.array(V, dtype=object); names = R1N if rep == "R1" else R2N
    if rep == "R2": X = np.array([r2(v) for v in V], dtype=object)
    C = codes(X); rng = np.random.default_rng(1)
    res = dict(name=name, rep=rep, n=len(V), values={names[i]: int(len(np.unique(C[:, i]))) for i in range(len(names))})
    res["mi"] = mi_table(C, names, rng, nsh)
    if rep == "R2":
        F = np.array([[float(x) for x in row] for row in X]); res["spearman"] = spearman_table(F, names, np.random.default_rng(1), nsh)
        r4 = collections.Counter(X[:, 6].tolist()); top = r4.most_common(10)
        res["r4_top"] = [(str(k), c) for k, c in top]; res["r4_top_share"] = sum(c for _, c in top) / len(V)
        res["r4_ratsq_share"] = float(np.mean([is_rat_square(1 + 4 * q) for q in X[:, 6]]))
    if with_bn:
        res["arcs_BIC"] = arcs_of(C, names, "BIC"); res["arcs_BDeu"] = arcs_of(C, names, "BDeu")
        res["cv_BIC"] = heldout(C, names, "BIC"); res["cv_BDeu"] = heldout(C, names, "BDeu")
    res["_X"] = X; res["_C"] = C
    return res

def control_exceedance(ctrl_C, n, i, j, reps=100, nsh=200):
    rng = np.random.default_rng(3); ex = []
    for _ in range(reps):
        sub = ctrl_C[rng.choice(len(ctrl_C), size=n, replace=False)]; x, y = sub[:, i], sub[:, j]
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2: ex.append(0.0); continue
        r = mi_codes(x, y); ex.append(r - np.mean([mi_codes(x, rng.permutation(y)) for _ in range(nsh)]))
    return float(np.percentile(ex, 99))

def fmt(res):
    L = [f"\n[{res['rep']}] {res['name']}: n = {res['n']}; values per variable: {res['values']}"]
    for (a, b), d in sorted(res["mi"].items(), key=lambda kv: -kv[1]["exc"]):
        s = res.get("spearman", {}).get((a, b)); L.append(f"   {a}-{b}: MI {d['mi']:.3f} excess {d['exc']:+.3f} p={d['p']:.4f}" + (f" | Spearman {s['rho']:+.3f} p={s['p']:.4f}" if s else ""))
    if "r4_top" in res: L.append(f"   r4 top 10: {res['r4_top']} -> share {res['r4_top_share']:.3f}; share with 1+4 r4 a rational square {res['r4_ratsq_share']:.3f}")
    if "arcs_BIC" in res:
        L.append(f"   arcs BIC: {res['arcs_BIC']}; arcs BDeu (ESS 10): {res['arcs_BDeu']}")
        for sc in ("BIC", "BDeu"):
            c = res[f"cv_{sc}"]; L.append(f"   held-out ({sc} structures): independent {c['ind']:.3f}, network {c['net']:.3f}, diff {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]")
    return L

if __name__ == "__main__":
    t0 = time.time(); H = hits()
    sub = {"all": sorted({h["v"] for h in H}), "Stage-B scan": sorted({h["v"] for h in H if h["stage"]}), "EDA-run": sorted({h["v"] for h in H if h["eda"]})}
    ctrl = {"Stage-B scan": control_stageB(10000), "EDA-run": control_e08(10000)}
    L = [f"hits: {len(H)} irreducible rows -> canonical forms: " + ", ".join(f"{k} {len(v)}" for k, v in sub.items()), f"controls: Stage-B {len(ctrl['Stage-B scan'])}, E08 {len(ctrl['EDA-run'])} (canonical, possibly repeated)"]
    out = {}
    for rep in ("R1", "R2"):
        for k, V in sub.items():
            r = analyse(k, V, rep); out[(rep, k)] = r; L += fmt(r); print(f"{rep} {k} done {time.time() - t0:.0f}s", flush=True)
        for k, V in ctrl.items():
            r = analyse(f"CONTROL {k}", V, rep, with_bn=(rep == "R2")); out[(rep, "CONTROL " + k)] = r; L += fmt(r); print(f"{rep} control {k} done {time.time() - t0:.0f}s", flush=True)
    # T1
    a = out[("R1", "all")]; t1_arc = any(set(e) == {"a2", "b4"} for e in a["arcs_BIC"]); t1 = t1_arc and a["cv_BIC"]["lo"] > 0
    L.append(f"\nT1: BIC arc a2-b4 on R1 'all': {t1_arc}; held-out diff {a['cv_BIC']['diff']:+.3f} [{a['cv_BIC']['lo']:+.3f}, {a['cv_BIC']['hi']:+.3f}] -> T1 {'HOLDS' if t1 else 'FAILS'}")
    # T2
    alpha = 0.05 / 21; t2_pairs = []
    for pair in sorted(T2PAIRS, key=lambda s: sorted(s)):
        ok = True; det = []
        for k in ("Stage-B scan", "EDA-run"):
            h = out[("R2", k)]; c = out[("R2", "CONTROL " + k)]
            key = next(kk for kk in h["mi"] if frozenset(kk) == pair); d = h["mi"][key]
            sig = d["p"] <= alpha
            i, j = R2N.index(key[0]), R2N.index(key[1])
            thr = control_exceedance(c["_C"], h["n"], i, j) if sig else float("nan")
            clear = sig and d["exc"] > thr
            det.append(f"{k}: excess {d['exc']:+.3f} p={d['p']:.4f} sig={sig} control-99% {thr:+.3f} clear={clear}")
            ok &= clear
            if clear: det[-1] += f" top pairs {collections.Counter(zip(h['_X'][:, i].tolist(), h['_X'][:, j].tolist())).most_common(10)}"
        L.append(f"T2 pair {sorted(pair)}: " + " | ".join(det) + f" -> {'PASS' if ok else '-'}")
        if ok: t2_pairs.append(sorted(pair))
    L.append(f"T2 {'HOLDS' if t2_pairs else 'FAILS'}: {t2_pairs}")
    L.append(f"run time {time.time() - t0:.0f}s")
    for r in out.values(): r.pop("_X", None); r.pop("_C", None)
    pickle.dump(dict(out=out, t1=t1, t2=t2_pairs), open(os.path.join(HERE, "results.pkl"), "wb"))
    open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
