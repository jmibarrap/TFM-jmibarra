"""height24 amendment 2: top-slice test.
python top.py select            (ev24) -> slices.npz (ordered top-5% member indices per sieve), union.npz (vectors, convergent flag)
python top.py evaluate [W]      (ev24) -> evals/part_*.pkl (hev results for convergent union candidates; resumable)
python top.py report            (ev24) -> top.txt, top.pkl"""
import os, sys, time, glob, pickle, math, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in (HERE, os.path.join(S1, "exact24"), S1): sys.path.insert(0, p)
NU = 37_603_695; K = [round(0.001 * NU), round(0.01 * NU), round(0.05 * NU)]
SIEVES = ["U", "R", "MI", "M", "RMI"]

def select():
    import xlib as X, xstep1 as XS
    t0 = time.time(); D = X.load93(); U = X.Universe(D)
    trc = np.array([e for e in U.encode(D) if e is not None], np.int64); mi, m, arcs = XS.models(U, trc)
    AI, BI = [], []
    for s, e in U.blocks():
        ai, bi = U.block(s, e); AI.append(ai.astype(np.int32)); BI.append(bi.astype(np.int32))
    AI = np.concatenate(AI); BI = np.concatenate(BI); assert len(AI) == NU
    tie = np.random.default_rng(32).random(NU)
    top = {"U": np.random.default_rng(31).permutation(NU)[:K[2]]}
    for s in ("R", "MI", "M", "RMI"):
        sc = np.empty(NU); pos = 0
        for b0 in range(0, NU, 2_000_000):
            ai, bi = AI[b0:b0 + 2_000_000].astype(np.int64), BI[b0:b0 + 2_000_000].astype(np.int64)
            sc[b0:b0 + len(ai)] = XS.scores(U, ai, bi, mi, m)[s]
        top[s] = np.lexsort((tie, -sc))[:K[2]]; print(f"{s} selected ({time.time() - t0:.0f}s)", flush=True)
    uni = np.unique(np.concatenate(list(top.values())))
    V = U.vectors(AI[uni].astype(np.int64), BI[uni].astype(np.int64))
    cwd = os.getcwd(); os.chdir(S1); import v3_float as G; code = np.empty(len(V), np.int8)
    for c0 in range(0, len(V), 200_000):
        W = V[c0:c0 + 200_000]; code[c0:c0 + len(W)] = np.asarray(G.evaluate_coeffs(2, 4, [W[:, i] for i in range(3)], [W[:, 3 + i] for i in range(5)], K=1)["code"])
    os.chdir(cwd)
    np.savez_compressed(os.path.join(HERE, "slices.npz"), **{k: v for k, v in top.items()})
    np.savez_compressed(os.path.join(HERE, "union.npz"), idx=uni, V=V, code=code)
    print(f"union {len(uni):,} candidates; convergent {int(np.isin(code, (2, 3)).sum()):,}; arcs {arcs}; {time.time() - t0:.0f}s")

def _work(args):
    import hev
    k, rows, ids = args; out = []
    for v, i in zip(rows, ids):
        try: r = hev.evaluate(tuple(int(x) for x in v), "pslq")
        except Exception as ex: out.append((int(i), tuple(int(x) for x in v), "error: " + repr(ex)[:200])); continue
        if r["status"] == "ok" and r["rels"]: out.append((int(i), tuple(int(x) for x in v), r["rels"]))
        elif r["status"] != "ok": out.append((int(i), None, "unresolved"))
    pickle.dump(dict(chunk=k, n=len(rows), found=out), open(os.path.join(HERE, "evals", f"part_{k:05d}.pkl"), "wb"))
    return k, len(rows)

def evaluate(W):
    from multiprocessing import Pool
    d = dict(np.load(os.path.join(HERE, "union.npz"))); conv = np.nonzero(np.isin(d["code"], (2, 3)))[0]
    os.makedirs(os.path.join(HERE, "evals"), exist_ok=True)
    done = {int(os.path.basename(f)[5:10]) for f in glob.glob(os.path.join(HERE, "evals", "part_*.pkl"))}
    CH = 5000; jobs = [(k, d["V"][conv[s:s + CH]], d["idx"][conv[s:s + CH]]) for k, s in enumerate(range(0, len(conv), CH)) if k not in done]
    t0 = time.time(); n = 0
    with Pool(W) as p:
        for j, (k, m) in enumerate(p.imap_unordered(_work, jobs)):
            n += m
            if j % 20 == 0: print(f"  {j + 1}/{len(jobs)} chunks, {n:,} candidates ({time.time() - t0:.0f}s)", flush=True)
    print(f"evaluated {n:,} in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "select": select()
    elif mode == "evaluate": evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 14)

# ------------------------------------------------------------------ report (classification, counts per sieve and slice)
BIG64 = {"pi", "pi2", "e", "catalan"}
def small_height(name, rel):
    r, s, x3, x4 = rel; p, q = -x3, -x4
    if max(abs(r), abs(s), abs(p), abs(q)) <= 12: return True
    cap = 64 if name in BIG64 else 24
    if (p == 0 or q == 0) and max(abs(r), abs(s), abs(p), abs(q)) <= cap: return True
    return False

def report():
    import xclass, px
    t0 = time.time(); sl = np.load(os.path.join(HERE, "slices.npz")); d = np.load(os.path.join(HERE, "union.npz"))
    conv_idx = set(d["idx"][np.isin(d["code"], (2, 3))].tolist())
    found = {}; unres = 0; nev = 0; errs = []
    for f in sorted(glob.glob(os.path.join(HERE, "evals", "part_*.pkl"))):
        P = pickle.load(open(f, "rb")); nev += P["n"]
        for i, v, r in P["found"]:
            if r == "unresolved": unres += 1; continue
            if isinstance(r, str) and r.startswith("error"): errs.append((i, v, r)); continue
            conf = [(n, x) for n, x, c in r if c == "confirmed"]
            if conf: found[i] = (v, conf)
    nfs, rks = xclass.audit_keys(); cls = {}; info = {}
    for i, (v, conf) in found.items():
        a, b = list(v[:3]), list(v[3:]); nf, (ai, bi), ch = xclass.class_key(a, b)
        in_audit = nf in nfs or any(xclass.CEN.rkey(ai, bi, k) in rks for k in range(-6, 7))
        marks = px.copy_marks(a, b, 0); copy = bool(ch) or any(marks.values())
        if in_audit: cat = "audit"
        elif copy: cat = "copy"
        else: cat = "small" if any(small_height(n, x) for n, x in conf) else "large"
        info[i] = dict(vec=v, rels=conf, cat=cat, key=nf)
    L = [f"evaluated {nev:,} convergent union candidates; unresolved at 40 digits {unres:,}; evaluator errors {len(errs)}; confirmed identities {len(info):,}",
         f"  by category (candidates): {dict(collections.Counter(x['cat'] for x in info.values()))}"]
    res = {}
    for s in SIEVES:
        order = sl[s]; res[s] = {}
        for k, lab in zip(K, ("0.1%", "1%", "5%")):
            ids = [int(i) for i in order[:k]]; hit = [info[i] for i in ids if i in info]
            byc = {c: len({str(h["key"]) for h in hit if h["cat"] == c}) for c in ("large", "small", "audit", "copy")}
            ncopy = sum(h["cat"] == "copy" for h in hit)
            res[s][lab] = dict(classes=byc, hits=len(hit), copy_share=(ncopy / len(hit)) if hit else None)
        conv_order = [int(i) for i in order if int(i) in conv_idx]
        first = next((j + 1 for j, i in enumerate(conv_order) if i in info and info[i]["cat"] == "large"), None)
        res[s]["first_large"] = first
        L.append(f"  {s:4s} " + " | ".join(f"{lab}: large {res[s][lab]['classes']['large']}, small {res[s][lab]['classes']['small']}, audit {res[s][lab]['classes']['audit']}, copy {res[s][lab]['classes']['copy']} (hits {res[s][lab]['hits']}, copy share {res[s][lab]['copy_share'] if res[s][lab]['copy_share'] is None else round(res[s][lab]['copy_share'], 3)})" for lab in ("0.1%", "1%", "5%")) + f" | verifications to first large-height find: {first}")
    from scipy.stats import binomtest
    xm, xu = res["M"]["1%"]["classes"]["large"], res["U"]["1%"]["classes"]["large"]
    pmu = binomtest(xm, xm + xu, 0.5, alternative="greater").pvalue if xm + xu > 0 else 1.0
    L.append(f"\nPRIMARY (large-height classes in the top 1%): " + ", ".join(f"{s} {res[s]['1%']['classes']['large']}" for s in SIEVES))
    for lab, sh in (("0.1%", 0.001), ("1%", 0.01), ("5%", 0.05)):
        L.append(f"  estimated large-height classes in the universe from U at {lab}: {res['U'][lab]['classes']['large'] / sh:.0f}")
    if max(res[s]["1%"]["classes"]["large"] for s in SIEVES) < 5: L.append("DECISION: every sieve finds fewer than 5 at 1% -> counts only, no claim")
    else:
        L.append(f"DECISION: M > U exact one-sided Poisson (binomial) p = {pmu:.4f} -> {'sieve transfers to unseen heights' if pmu <= 0.05 else 'not shown'}; "
                 f"M > MI: {xm > res['MI']['1%']['classes']['large']}; M >= RMI: {xm >= res['RMI']['1%']['classes']['large']}")
    large = {}
    for i, x in info.items():
        if x["cat"] == "large": large.setdefault(str(x["key"]), (i, x))
    L.append(f"\nLARGE-HEIGHT CLASSES ({len(large)}), one representative each (novelty not yet checked):")
    for k, (i, x) in sorted(large.items(), key=lambda kv: kv[1][1]["vec"]):
        a0, a1, a2, b0, b1, b2, b3, b4 = x["vec"]
        L.append(f"  a = {a2}n^2 + {a1}n + {a0}; b = {b4}n^4 + {b3}n^3 + {b2}n^2 + {b1}n + {b0}; relations {x['rels']}")
    L.append(f"report time {time.time() - t0:.0f}s")
    pickle.dump(dict(res=res, info=info, large=large), open(os.path.join(HERE, "top.pkl"), "wb"))
    open(os.path.join(HERE, "top.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__" and sys.argv[1] == "report": report()
