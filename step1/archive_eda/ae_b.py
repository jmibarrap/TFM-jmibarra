"""archive_eda step B (PREREG.md, commit 90b184a): static structure at (2,4) on the audit's identified classes. No search.
python ae_b.py   (ev24 python) -> stepB.pkl, stepB.txt"""
import os, sys, csv, re, math, itertools, collections, pickle, time, warnings, logging
warnings.filterwarnings("ignore"); logging.getLogger("pgmpy").setLevel(logging.ERROR)
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); LEG = os.path.join(S1, "..", "legacy_v2", "pro")
sys.path.insert(0, S1); import triage_lib as T
from EDAspy.optimization.custom.probabilistic_models import BN
NAMES = ["a0", "a1", "a2", "b0", "b1", "b2", "b3", "b4"]

def parse_poly(s, deg):
    s = s.replace(" ", "").replace("-", "+-"); c = [0] * (deg + 1)
    for t in s.split("+"):
        if not t: continue
        coef, var, _, pw = re.fullmatch(r"(-?\d*)\*?(n(\^(\d+))?)?", t).groups()
        if var is None: c[0] += int(coef)
        else: c[int(pw) if pw else 1] += -1 if coef == "-" else (1 if coef in ("", None) else int(coef))
    return c

def load():
    rows = [r for r in csv.DictReader(open(os.path.join(LEG, "formula_audit_table.csv"), encoding="utf-8")) if r["degree"] == "(2,4)" and r["kind"] in ("K", "E", "F", "F'", "N")]
    out = []; red = 0
    for r in rows:
        a, b = parse_poly(r["a"], 2), parse_poly(r["b"], 4)
        ai, bi, chain = T.deflate_all(a, b)
        if chain or len(T.trim(list(ai))) != 3 or len(T.trim(list(bi))) != 5: red += 1; continue
        (da, A, B), _ = T.normal_form(a, b)
        out.append(dict(vec=tuple(int(x) for x in A) + tuple(int(x) for x in B), stage="exhaustive scan, Stage B" in r["origins"], eda="(2,4) EDA" in r["origins"], const=r["ident"]))
    return rows, out, red

def mi(x, y):
    n = len(x); cx = collections.Counter(x); cy = collections.Counter(y); cxy = collections.Counter(zip(x, y))
    return sum(c / n * math.log(c * n / (cx[a] * cy[b])) for (a, b), c in cxy.items())

def fit_bn(X, cols):
    """EDAspy BN on the non-constant columns, relabelled to dense ranks; returns arcs as names"""
    R = np.stack([np.searchsorted(np.unique(X[:, c]), X[:, c]) for c in cols], 1)
    m = BN([str(i) for i in range(len(cols))]); m.learn(R)
    return [(NAMES[cols[int(a)]], NAMES[cols[int(b)]]) for a, b in m.print_structure()]

def loglik(train, test, edges, dom):
    pa = {i: [] for i in range(8)}
    for a, b in edges: pa[NAMES.index(b)].append(NAMES.index(a))
    out = np.zeros(len(test))
    for i in range(8):
        P = pa[i]; cj = collections.Counter(tuple(r[P]) + (r[i],) for r in train); cp = collections.Counter(tuple(r[P]) for r in train)
        for t, r in enumerate(test): out[t] += math.log((cj[tuple(r[P]) + (r[i],)] + 1) / (cp[tuple(r[P])] + dom[i]))
    return out

def analyse(name, X):
    res = dict(name=name, n=len(X)); L = [f"\nSUBSET {name}: {len(X)} irreducible classes (distinct normal forms)"]
    if len(X) < 5: L.append("  too few classes to analyse"); return res, L
    nv = [len(set(X[:, i])) for i in range(8)]; res["values"] = dict(zip(NAMES, nv))
    L.append("  distinct values per coefficient: " + ", ".join(f"{n_}={v}" for n_, v in zip(NAMES, nv)))
    rng = np.random.default_rng(1); mis = []
    for i, j in itertools.combinations(range(8), 2):
        x, y = X[:, i].tolist(), X[:, j].tolist(); r = mi(x, y)
        if nv[i] == 1 or nv[j] == 1: mis.append(dict(pair=f"{NAMES[i]}-{NAMES[j]}", mi=0.0, null=0.0, p=1.0, top=None)); continue
        null = [mi(x, rng.permutation(X[:, j]).tolist()) for _ in range(1000)]; p = (1 + sum(v >= r for v in null)) / 1001
        top = collections.Counter(zip(x, y)).most_common(10) if p <= 0.001 else None
        mis.append(dict(pair=f"{NAMES[i]}-{NAMES[j]}", mi=r, null=float(np.mean(null)), p=p, top=top))
    mis.sort(key=lambda d: -d["mi"]); res["mi"] = mis
    L.append("  mutual information (nats; shuffle mean; p):")
    for d in mis: L.append(f"    {d['pair']}: {d['mi']:.3f} ({d['null']:.3f}) p={d['p']:.4f}" + (f"   top pairs {d['top']}" if d["top"] else ""))
    cols = [i for i in range(8) if nv[i] > 1]
    np.random.seed(0); arcs = fit_bn(X, cols); res["arcs"] = arcs; L.append(f"  BN arcs (EDAspy, relabelled, constant columns left out: {[NAMES[i] for i in range(8) if nv[i] == 1]}): {arcs}")
    folds = np.random.default_rng(2).permutation(len(X)) % 5; li, ln = np.zeros(len(X)), np.zeros(len(X)); fa = []
    for f in range(5):
        tr, te = X[folds != f], X[folds == f]; e = fit_bn(tr, [i for i in range(8) if len(set(tr[:, i])) > 1]); fa.append(e)
        li[folds == f] = loglik(tr, te, [], nv); ln[folds == f] = loglik(tr, te, e, nv)
    d = ln - li; h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    res["cv"] = dict(ind=float(li.mean()), net=float(ln.mean()), diff=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), fold_arcs=fa)
    L.append(f"  5-fold held-out log-likelihood per class: independent {li.mean():.3f}, network {ln.mean():.3f}, difference {d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]; arcs per fold {fa}")
    return res, L

if __name__ == "__main__":
    t0 = time.time(); rows, items, red = load()
    L = [f"audit (2,4) identified rows {len(rows)}; reduced by deflation (excluded) {red}; irreducible {len(items)}"]
    subsets = {"all": items, "Stage-B scan": [x for x in items if x["stage"]], "EDA-run": [x for x in items if x["eda"]]}
    out = dict(n_rows=len(rows), reduced=red)
    for name, its in subsets.items():
        vecs = sorted({x["vec"] for x in its}); L.append(f"{name}: {len(its)} rows -> {len(vecs)} distinct normal forms")
        X = np.array(vecs, np.int64) if vecs else np.zeros((0, 8), np.int64)
        r, l = analyse(name, X); out[name] = r; L += l
    L.append("\nnon-hit control: not possible (E08 stored only its hits; main24_results.json keeps hits per run)")
    L.append(f"run time {time.time() - t0:.0f}s")
    pickle.dump(out, open(os.path.join(HERE, "stepB.pkl"), "wb")); open(os.path.join(HERE, "stepB.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
