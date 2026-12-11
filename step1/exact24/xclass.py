"""exact24 steps 2 (classification), 3 (sieve scores on what was found). python xclass.py (ev24 python) -> classify.pkl, step23.txt"""
import os, sys, csv, math, time, pickle, collections
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); LEG = os.path.join(S1, "..", "legacy_v2", "pro")
for p in (HERE, S1, os.path.join(S1, "predict24"), os.path.join(S1, "mitm_eda"), os.path.join(S1, "archive_eda"), LEG): sys.path.insert(0, p)
import triage_lib as T
import census as CEN
import xlib as X, xstep1 as XS
import mpmath as mp

def pslq_check(vec):
    """census method (legacy relabel.py) at (2,4): 100 digits, algebraic screen, [L*C, L, C, 1] over the 12 tail_labels constants (all tried)"""
    import tail_labels as tl
    from pcf_evaluation import PCFEvaluator, Status
    ev = PCFEvaluator(2, 4, precision=100, guard=20, max_depth=8192); rec = ev.evaluate(list(vec))
    if rec.status is not Status.CONVERGED: return dict(status="not converged")
    TOL = mp.mpf(10) ** -80
    with mp.workdps(120):
        L = rec.limit
        if mp.pslq([mp.mpf(1), L, L * L], tol=TOL, maxcoeff=10 ** 18, maxsteps=200000) is not None: return dict(status="algebraic", value=mp.nstr(L, 30))
        for name in tl.LIB:
            C = tl.LIB[name]()
            rel = mp.pslq([L * C, L, C, mp.mpf(1)], tol=TOL, maxcoeff=10 ** 10, maxsteps=200000)
            if rel is not None:
                r, s, p, q = rel[0], rel[1], -rel[2], -rel[3]
                if (r != 0 or s != 0) and p * s - q * r != 0: return dict(status="identity", const=name, rel=[int(x) for x in rel], value=mp.nstr(L, 30))
    return dict(status="no relation", value=mp.nstr(L, 30))

def clean(c):
    c = list(c)
    while len(c) > 1 and c[-1] == 0: c.pop()
    return c

def class_key(a, b):
    ai, bi, ch = T.deflate_all(a, b); nf, _ = T.normal_form(ai, bi); return nf, (ai, bi), ch

def audit_keys():
    nfs = set(); rks = set()
    for r in csv.DictReader(open(os.path.join(LEG, "formula_audit_table.csv"), encoding="utf-8")):
        da, db = (int(x) for x in r["degree"].strip("()").split(","))
        import ae_b
        a, b = clean(ae_b.parse_poly(r["a"], da)), clean(ae_b.parse_poly(r["b"], db))
        try:
            nf, (ai, bi), _ = class_key(a, b); nfs.add(nf); rks.add(CEN.rkey(ai, bi))
        except Exception: pass
    return nfs, rks

if __name__ == "__main__":
    t0 = time.time(); H = pickle.load(open(os.path.join(HERE, "hits.pkl"), "rb"))["hits"]; L = []
    import px
    nfs, rks = audit_keys(); out = []
    for h in H:
        v = h["vec"]; a, b = list(v[:3]), list(v[3:])
        chk = pslq_check(v)
        nf, (ai, bi), ch = class_key(a, b)
        in_audit = nf in nfs or any(CEN.rkey(ai, bi, k) in rks for k in range(-6, 7))
        marks = px.copy_marks(a, b, 0); copy = bool(ch) or any(marks.values())
        cat = "audit" if in_audit else ("copy" if copy else "candidate")
        out.append(dict(vec=v, grammar=h["labels"], pslq=chk, key=nf, chain=ch, marks=marks, category=cat))
    cnt = collections.Counter(o["category"] for o in out); pc = collections.Counter(o["pslq"]["status"] for o in out)
    L.append(f"STEP 2: verified 37,603,695 members; strict identity hits {len(H)}; census PSLQ check: {dict(pc)}")
    L.append(f"  classification: {dict(cnt)}")
    cands = [o for o in out if o["category"] == "candidate"]; ck = collections.defaultdict(list)
    for o in cands: ck[o["key"]].append(o)
    L.append(f"  candidate new genuine classes: {len(ck)} (from {len(cands)} hits)")
    # step 3
    D = X.load93(); U = X.Universe(D); trc = np.array([e for e in U.encode(D) if e is not None], np.int64)
    mi, m, arcs = XS.models(U, trc)
    hv = np.array([o["vec"] for o in out], np.int64); enc = U.encode(hv); assert all(e is not None for e in enc), "a hit is not a universe member"
    C = np.array(enc, np.int64); r = X.r_score(hv); s_mi = mi(C)
    hs = {"R": r, "MI": s_mi, "M": m(C), "RMI": 1e6 * (r > 0) + s_mi}
    R = {s: X.Ranker(hs[s]) for s in hs}
    for s_, e_ in U.blocks():
        ai, bi = U.block(s_, e_); sc = XS.scores(U, ai, bi, mi, m)
        for s in R: R[s].add(sc[s])
    rf = {s: R[s].frac() for s in R}; rf["U"] = np.random.default_rng(99).random(len(out))
    for o, i in zip(out, range(len(out))): o["rank"] = {s: float(rf[s][i]) for s in rf}
    L.append(f"\nSTEP 3: sieves fitted on the {len(trc)} known classes that are universe members; network arcs {arcs}")
    def table(sel, label):
        L.append(f"  {label}:")
        for s in ("U", "R", "MI", "M", "RMI"):
            v = np.sort(np.array(sel[s])); n = len(v)
            if n == 0: L.append(f"    {s}: none"); continue
            rec = [float(np.mean(v <= k)) for k in X_KEEP]; s50 = v[math.ceil(0.5 * n) - 1]
            L.append(f"    {s:4s} n={n} recall@0.01% {rec[0]:.3f} @0.1% {rec[1]:.3f} @1% {rec[2]:.3f} @10% {rec[3]:.3f} | S50 {s50:.2e} ({s50 * 37603695:.3g} cand.)")
    X_KEEP = [1e-4, 1e-3, 1e-2, 1e-1]
    best = {s: [min(o["rank"][s] for o in grp) for grp in ck.values()] for s in ("U", "R", "MI", "M", "RMI")}
    table(best, "candidate new genuine classes (best-ranked member)")
    table({s: [o["rank"][s] for o in out] for s in ("U", "R", "MI", "M", "RMI")}, "all verified hits")
    L.append(f"run time {time.time() - t0:.0f}s")
    pickle.dump(dict(out=out, cand_classes={str(k): v for k, v in ck.items()}, arcs=arcs), open(os.path.join(HERE, "classify.pkl"), "wb"))
    open(os.path.join(HERE, "step23.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
