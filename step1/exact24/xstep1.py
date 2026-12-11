"""exact24 step 1 (held-out recount on the valid universe, exact streaming ranks). python xstep1.py (ev24 python) -> step1.txt, step1.pkl"""
import os, sys, math, time, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import xlib as X
import sv                                                     # sieve24 models (fit_mi, fit_m), unchanged
KEEP = [1e-4, 1e-3, 1e-2, 1e-1]; NAMES = ["a2", "a1", "a0", "b4", "r1", "r2", "r3", "r4"]

def models(U, train_codes):
    dom = [len(v) for v in U.vals] + [len(X.POOL)] * 4
    _, mi = sv.fit_mi(train_codes, dom); _, m, arcs = sv.fit_m(train_codes, dom, NAMES)
    return mi, m, arcs

def scores(U, ai, bi, mi, m):
    C = U.codes(ai, bi); V = U.vectors(ai, bi); r = X.r_score(V); s_mi = mi(C)
    return {"R": r, "MI": s_mi, "M": m(C), "RMI": 1e6 * (r > 0) + s_mi}   # r > 0 iff rule holds (1e9 offset dominates)

def hid_scores(U, rows, mi, m):
    enc = U.encode(rows); keep = [i for i, e in enumerate(enc) if e is not None]
    if not keep: return keep, None
    C = np.array([enc[i] for i in keep], np.int64); V = np.array([rows[i] for i in keep], np.int64)[:, [0, 1, 2, 3, 4, 5, 6, 7]]
    r = X.r_score(V); s_mi = mi(C); return keep, {"R": r, "MI": s_mi, "M": m(C), "RMI": 1e6 * (r > 0) + s_mi}

def summarise(rf, usize, L):
    out = {}
    for s, v in rf.items():
        v = np.sort(np.array(v)); n = len(v); rec = [float(np.mean(v <= k)) for k in KEEP]
        s50 = v[math.ceil(0.5 * n) - 1]; s80 = v[math.ceil(0.8 * n) - 1]; out[s] = dict(recall=rec, S50=float(s50), S80=float(s80), n=n)
        L.append(f"  {s:4s} recall@0.01% {rec[0]:.3f} @0.1% {rec[1]:.3f} @1% {rec[2]:.3f} @10% {rec[3]:.3f} | S50 {s50:.2e} ({s50 * usize:.3g} cand.) | S80 {s80:.2e} ({s80 * usize:.3g} cand.)")
    return out

if __name__ == "__main__":
    t0 = time.time(); D = X.load93(); folds = np.random.default_rng(2).permutation(93) % 5
    rf = {s: [] for s in ("U", "R", "MI", "M", "RMI")}; L = []; sizes = []; arcs_all = []
    for f in range(5):
        tr, te = D[folds != f], D[folds == f]; U = X.Universe(tr)
        trc = np.array([e for e in U.encode(tr) if e is not None], np.int64)
        mi, m, arcs = models(U, trc); arcs_all.append(arcs)
        keep, hs = hid_scores(U, te, mi, m)
        size = 0; R = {s: X.Ranker(hs[s]) for s in hs} if hs else {}
        for s_, e_ in U.blocks():
            ai, bi = U.block(s_, e_); size += len(ai)
            if hs:
                sc = scores(U, ai, bi, mi, m)
                for s in R: R[s].add(sc[s])
        sizes.append(size); noncanon = (U.n_a_all - len(U.A)) * len(U.B)
        if hs:
            for s in R: rf[s] += list(R[s].frac())
            rf["U"] += list(np.random.default_rng(7 + f).random(len(keep)))
        L.append(f"fold {f}: valid universe {size:,} (a-parts {len(U.A)} canonical of {U.n_a_all}; b-parts {len(U.B)}; non-canonical a-part members excluded about {noncanon:,}); training members {len(trc)}; hidden members {len(keep)}; arcs {arcs}")
        print(L[-1], f"({time.time() - t0:.0f}s)", flush=True)
    L.append(f"\nSTEP 1 pooled over folds: hidden classes in the valid universe {len(rf['M'])} of 93; mean valid universe {np.mean(sizes):.3g}")
    res = summarise(rf, np.mean(sizes), L)
    Ua = X.Universe(D); L.append(f"\nall-93 valid universe: {Ua.size():,} members (a-parts {len(Ua.A)} of {Ua.n_a_all}; b-parts {len(Ua.B)}; excluded multisets with a natural root {Ua.nat}, non-integer b {Ua.nonint})")
    L.append(f"run time {time.time() - t0:.0f}s")
    pickle.dump(dict(res=res, sizes=sizes, arcs=arcs_all, rf=rf), open(os.path.join(HERE, "step1.pkl"), "wb"))
    open(os.path.join(HERE, "step1.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
