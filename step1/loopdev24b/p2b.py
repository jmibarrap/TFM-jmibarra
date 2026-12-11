"""loopdev24b (PREREG.md): loopdev24 part 2 with the true (2,4) class rule. Arms S-MI, S-M, L-MI, L-M.
python p2b.py step0 | run [W]
python p2.py [W] (ev24 python) -> p2.txt, p2.pkl, p2_state.pkl (resumable per arm), cache.pkl (hev results, shared)"""
import os, sys, time, pickle, math, itertools, collections
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); H24 = os.path.join(S1, "height24"); LD = os.path.join(S1, "loopdev24")
for p in (H24, os.path.join(S1, "exact24"), S1, LD): sys.path.insert(0, p)
TRUE = ("audit", "small", "large")
STRICT = os.environ.get("LD_LENIENT") is None
NU = 37_603_695; K5 = 1_880_185; BUDGET = 1_000_000; OUT = HERE
if os.environ.get("LD_TEST"): BUDGET = 2_000; OUT = os.environ["LD_TEST"]
if os.environ.get("LD_OUT"): OUT = os.environ["LD_OUT"]
ARMS = os.environ.get("LD_ARMS", "S-MI,L-MI,S-M,L-M").split(",")
STATE = os.path.join(OUT, "p2_state.pkl"); CACHE = os.path.join(OUT, "cache.pkl")

# ------------------------------------------------------------------ verification (worker side)
def flint_evaluate(vec):
    """hev.evaluate with the relation step replaced by the flint LLL (loopdev24/p3.py); amended rule: a zero limit gives no relation"""
    import hev, p3, mpmath as mp
    v = hev.value(vec, 40, 4096)
    if v is None: return dict(status="unresolved")
    p, q, d = v
    with mp.workdps(45): L = mp.mpf(p) / q
    rels = [] if L == 0 or abs(L) < mp.mpf(10) ** -40 else p3.flint_relations(L)
    return dict(status="ok", depth=d, rels=[(n, r, hev.confirm(vec, n, r)) for n, r in rels])

def _work(args):
    import hev
    out = []
    for i, v in args:
        t = time.process_time()
        try: r = flint_evaluate(tuple(int(x) for x in v)) if os.environ.get("LD_EVAL") == "flint" else hev.evaluate(tuple(int(x) for x in v), "pslq")
        except Exception as ex: r = dict(status="error", err=repr(ex)[:200])
        dt = time.process_time() - t
        if r["status"] == "ok":
            conf = [(n, x) for n, x, c in r["rels"] if c == "confirmed"]
            out.append((int(i), ("found", conf) if conf else ("none",), dt))
        else: out.append((int(i), (r["status"],), dt))
    return out

# ------------------------------------------------------------------ classification (height24 top.report logic)
class Classifier:
    def __init__(self):
        import xclass, px, top
        self.xc, self.px, self.top = xclass, px, top
        self.nfs, self.rks = xclass.audit_keys()
    def classify(self, v, conf):
        a, b = list(v[:3]), list(v[3:]); nf, (ai, bi), ch = self.xc.class_key(a, b)
        in_audit = nf in self.nfs or any(self.xc.CEN.rkey(ai, bi, k) in self.rks for k in range(-6, 7))
        marks = self.px.copy_marks(a, b, 0)
        da, db = extra_deflate(ai, bi)
        copy = bool(ch) or any(marks.values())
        if (da, db) != (2, 4): cat = "lower"
        elif STRICT and copy: cat = "copy"                             # advisor decision 3: strict, any copy mark excludes (from now on)
        elif in_audit: cat = "audit"                                   # loopdev24 precedence: audit before copy
        elif copy: cat = "copy"
        else: cat = "small" if any(self.top.small_height(n, x) for n, x in conf) else "large"
        return cat, nf, (ai, bi)
    def ident(self, v):
        a, b = list(v[:3]), list(v[3:]); nf, (ai, bi), _ = self.xc.class_key(a, b)
        return nf, self.xc.CEN.rkey(ai, bi), (ai, bi)

def extra_deflate(a, b):
    """PREREG class rule: after the triage deflation, deflate by any linear g(n) = n - rho with a(rho) = b(rho) = b(rho+1) = 0; return final degrees"""
    import triage_lib as T
    a = T.trim([Fr(x) for x in a]); b = T.trim([Fr(x) for x in b])
    for _ in range(6):
        if len(a) < 2 or len(b) < 3: break
        ra = T.int_roots_poly(a); rb = T.int_roots_poly(b); done = False
        for rho in sorted(ra):
            if rho in rb and (rho + 1) in rb:
                c = [-rho, Fr(1)]; c1 = [-rho - 1, Fr(1)]
                a1 = T.pdivide(a, c); b1 = T.pdivide(b, T.pmul(c, c1))
                if a1 is not None and b1 is not None: a, b = T.trim(a1), T.trim(b1); done = True; break
        if not done: break
    return len(a) - 1, len(b) - 1

class KeySet:
    """class identity: same normal form, or R(n) key match under shifts |k| <= 6 (as the audit check)"""
    def __init__(self, CL): self.CL = CL; self.nf = set(); self.rk = set()
    def add(self, nf, rk): self.nf.add(nf); self.rk.add(rk)
    def has(self, nf, aibi):
        return nf in self.nf or any(self.CL.xc.CEN.rkey(aibi[0], aibi[1], k) in self.rk for k in range(-6, 7))

# ------------------------------------------------------------------ post hoc labels
def euler_split(v):
    import rc
    a = [Fr(x) for x in v[:3]]; b = list(v[3:]); rr = rc.roots_of(b)
    if not rr: return False
    roots = [x for x, m in rr.items() for _ in range(m)]
    if len(roots) != 4: return False
    a2, b4 = int(v[2]), int(v[7]); d = a2 * a2 + 4 * b4
    if d < 0 or math.isqrt(d) ** 2 != d: return False
    s = math.isqrt(d); cs = {(Fr(a2 + s, 2), Fr(a2 - s, 2)), (Fr(a2 - s, 2), Fr(a2 + s, 2))}
    def poly_at(c, rs, n):
        out = c
        for r in rs: out *= (n - r)
        return out
    for S in itertools.combinations(range(4), 2):
        r1 = [roots[i] for i in S]; r2 = [roots[i] for i in range(4) if i not in S]
        for c1, c2 in cs:
            if c1 * c2 != -b4: continue
            if all(poly_at(c1, r1, n) + poly_at(c2, r2, n + 1) == a[0] + a[1] * n + a[2] * n * n for n in (0, 1, 2, 5)): return True
    return False

def posthoc(v):
    a0, a1, a2, b0, b1, b2, b3, b4 = v
    if (a0, a1, a2) == (1, 3, 3) and (b0, b1, b2, b4) == (0, 0, 0, -2): return "Catalan line"
    if euler_split(v): return "Euler-type split"
    if (a2, b4) == (7, 8): return "(a2, b4) = (7, 8)"
    return "other"

# ------------------------------------------------------------------ main
def main(W):
    import xlib as X, xstep1 as XS
    from multiprocessing import Pool
    T0 = time.time(); CL = Classifier()
    D = X.load93(); U = X.Universe(D); enc = U.encode(D); mem = [i for i, e in enumerate(enc) if e is not None]
    T61 = np.array([enc[i] for i in mem], np.int64)
    AI, BI = [], []
    for s, e in U.blocks():
        ai, bi = U.block(s, e); AI.append(ai.astype(np.int32)); BI.append(bi.astype(np.int32))
    AI = np.concatenate(AI); BI = np.concatenate(BI); assert len(AI) == NU
    CODES = np.empty((NU, 8), np.int16)
    for c0 in range(0, NU, 2_000_000): CODES[c0:c0 + 2_000_000] = U.codes(AI[c0:c0 + 2_000_000].astype(np.int64), BI[c0:c0 + 2_000_000].astype(np.int64))
    tie = np.random.default_rng(32).random(NU)
    print(f"universe and codes ready ({time.time() - T0:.0f}s)", flush=True)
    sl = dict(np.load(os.path.join(H24, "slices.npz"))); top = pickle.load(open(os.path.join(H24, "top.pkl"), "rb")); info = top["info"]
    # cache: status per member (0 unknown, 1 not convergent, 2 convergent no relation, 3 found, 4 unresolved/error) + found relations
    if os.path.exists(CACHE): C = pickle.load(open(CACHE, "rb"))
    else:
        un = dict(np.load(os.path.join(H24, "union.npz"))); st = np.zeros(NU, np.int8)
        conv = np.isin(un["code"], (2, 3)); st[un["idx"][~conv]] = 1; st[un["idx"][conv]] = 2
        rel = {}
        for i, x in info.items(): st[i] = 3; rel[i] = (x["vec"], x["rels"])
        C = dict(st=st, rel=rel, cpu=[])
        if os.environ.get("LD_NOCACHE"):                      # evaluator check: only the arms' start sets V0 keep height24's results
            keep = np.zeros(NU, bool)
            for a_ in ARMS: keep[sl[a_.split("-")[1]]] = True
            st[~keep] = 0; C["rel"] = {i: r for i, r in rel.items() if keep[i]}; rel = C["rel"]
    st, rel = C["st"], C["rel"]
    S = pickle.load(open(STATE, "rb")) if os.path.exists(STATE) else {}
    train_ids = [CL.ident(tuple(int(x) for x in D[i])) for i in mem]

    def score(model_fn):
        out = np.empty(NU)
        for c0 in range(0, NU, 2_000_000): out[c0:c0 + 2_000_000] = model_fn(CODES[c0:c0 + 2_000_000].astype(np.int64))
        return out

    def fit(X_, Tc):
        mi, m, arcs = XS.models(U, Tc); return (mi if X_ == "MI" else m), arcs

    H24_ARCS = [("a2", "b4"), ("a2", "a0"), ("a1", "a0"), ("b4", "a0"), ("r1", "r2"), ("r2", "a0"), ("r4", "r3")]
    def fit_m_fixed(Tc):
        """deviation D1: height24's network structure (arcs as recorded in exact24/step23.txt), parameters fitted exactly as sv.fit_m"""
        import pandas as pd, sv
        from pgmpy.models import BayesianNetwork
        from pgmpy.estimators import BayesianEstimator
        dom = [len(v) for v in U.vals] + [len(X.POOL)] * 4; NM = XS.NAMES; Vn = [str(i) for i in range(len(dom))]
        d = pd.DataFrame({v: pd.Categorical(Tc[:, i], categories=list(range(dom[i]))) for i, v in enumerate(Vn)})
        bn = BayesianNetwork(); bn.add_nodes_from(Vn); bn.add_edges_from([(str(NM.index(a)), str(NM.index(b))) for a, b in H24_ARCS])
        bn.fit(d, estimator=BayesianEstimator, prior_type="K2", state_names={v: list(range(dom[i])) for i, v in enumerate(Vn)})
        tabs = []
        for v in Vn:
            cpd = bn.get_cpds(v); ev = cpd.variables[1:]
            tabs.append((int(v), [int(e) for e in ev], np.log(cpd.values.reshape([dom[int(v)]] + [dom[int(e)] for e in ev]))))
        def sc(Xc):
            s = np.zeros(len(Xc))
            for v, ev, Tt in tabs: s += Tt[(Xc[:, v],) + tuple(Xc[:, e] for e in ev)]
            return s
        return sc, H24_ARCS

    def verify(idx):
        """screen + hev for members idx (array of global indices) in order; updates cache; returns per-member status, cpu charged"""
        idx = np.asarray(idx, np.int64); new = idx[st[idx] == 0]
        if len(new):
            V = U.vectors(AI[new].astype(np.int64), BI[new].astype(np.int64))
            cwd = os.getcwd(); os.chdir(S1); import v3_float as G
            code = np.empty(len(V), np.int8)
            for c0 in range(0, len(V), 200_000):
                Wv = V[c0:c0 + 200_000]; code[c0:c0 + len(Wv)] = np.asarray(G.evaluate_coeffs(2, 4, [Wv[:, i] for i in range(3)], [Wv[:, 3 + i] for i in range(5)], K=1)["code"])
            os.chdir(cwd)
            cv = np.isin(code, (2, 3)); st[new[~cv]] = 1
            todo = [(int(i), V[j]) for j, i in enumerate(new) if cv[j]]
            jobs = [todo[k:k + 500] for k in range(0, len(todo), 500)]
            with Pool(W) as p:
                for res in p.imap_unordered(_work, jobs):
                    for i, r, dt in res:
                        C["cpu"].append(dt)
                        if r[0] == "found": st[i] = 3; rel[i] = (tuple(int(x) for x in U.vectors(np.array([AI[i]], np.int64), np.array([BI[i]], np.int64))[0]), r[1])
                        elif r[0] == "none": st[i] = 2
                        else: st[i] = 4
            pickle.dump(C, open(CACHE + ".tmp", "wb")); os.replace(CACHE + ".tmp", CACHE)
        return len(new)

    def top_unverified(sc, verified, k):
        s = sc.copy(); s[verified] = -np.inf
        cand = np.argpartition(-s, k)[:k]; thr = s[cand].min()
        above = np.nonzero(s > thr)[0]; eq = np.nonzero(s == thr)[0]
        eq = eq[np.argsort(tie[eq])][:k - len(above)]
        sel = np.concatenate([above, eq]); return sel[np.lexsort((tie[sel], -s[sel]))]

    for X_ in ("MI", "M"):
        V0 = sl[X_]; F0 = [(int(i), info[int(i)]) for i in V0 if int(i) in info]
        # ---------------- static
        arm = f"S-{X_}"
        if arm not in S and arm in ARMS:
            t = time.process_time(); f, arcs = fit(X_, T61) if X_ == "MI" else fit_m_fixed(T61); sc = score(f); order = np.lexsort((tie, -sc)); tfr = time.process_time() - t
            assert np.array_equal(order[:K5], V0), "height24 order not reproduced"
            ext = order[K5:K5 + BUDGET]; del order, sc
            cpu0 = len(C["cpu"]); nnew = 0
            for b0 in range(0, BUDGET, BUDGET // 10):
                nnew += verify(ext[b0:b0 + BUDGET // 10]); print(f"  {arm}: {b0 + BUDGET // 10:,} verified ({time.time() - T0:.0f}s)", flush=True)
            S[arm] = dict(seq=ext, gens=[(0, BUDGET)], fit_rank_cpu=tfr, verify_cpu=sum(C["cpu"][cpu0:]), n_new_eval=nnew, train_added=[])
            pickle.dump(S, open(STATE, "wb"))
        # ---------------- loop
        arm = f"L-{X_}"
        if arm not in S and arm in ARMS:
            verified = np.zeros(NU, bool); verified[V0] = True
            Tc = [tuple(r) for r in T61]; tks = KeySet(CL)
            for nf, rk, _ in train_ids: tks.add(nf, rk)
            found = KeySet(CL); seq = []; gens = []; fr_cpu = 0.0; vcpu = 0.0; added = []; nnew = 0
            def absorb(ids):
                for i in ids:
                    i = int(i)
                    if st[i] != 3: continue
                    v, conf = rel[i]; cat, nf, aibi = CL.classify(v, conf); rk = CL.xc.CEN.rkey(*aibi)
                    if cat in TRUE and not tks.has(nf, aibi):
                        Tc.append(tuple(int(x) for x in CODES[i])); tks.add(nf, rk); added.append((len(seq), i, cat))
                    found.add(nf, rk)
            absorb(V0)
            G_, B_ = 10, BUDGET // 10
            g = 0
            while g < G_:
                t = time.process_time(); tw = time.time(); f, arcs = fit(X_, np.array(Tc, np.int64)); sc = score(f)
                sel = top_unverified(sc, verified, B_); del sc
                rk_wall = time.time() - tw; fr_cpu += time.process_time() - t
                if g == 0 and rk_wall > 300 and G_ == 10:
                    G_, B_ = 5, BUDGET // 5; S.setdefault("switch", []).append((arm, rk_wall)); print(f"  {arm}: ranking took {rk_wall:.0f}s > 300 s -> 5 generations of 200,000", flush=True)
                    t = time.process_time(); sc = score(f); sel = top_unverified(sc, verified, B_); del sc; fr_cpu += time.process_time() - t
                cpu0 = len(C["cpu"]); nnew += verify(sel); vcpu += sum(C["cpu"][cpu0:])
                verified[sel] = True; gens.append((len(seq), len(sel), len(Tc), arcs, rk_wall)); seq += [int(i) for i in sel]
                absorb(sel); g += 1
                print(f"  {arm}: generation {g}/{G_} done, training {len(Tc)}, ranking {rk_wall:.0f}s ({time.time() - T0:.0f}s)", flush=True)
            S[arm] = dict(seq=np.array(seq, np.int64), gens=gens, fit_rank_cpu=fr_cpu, verify_cpu=vcpu, n_new_eval=nnew, train_added=added)
            pickle.dump(S, open(STATE, "wb"))
    if set(ARMS) == {"S-MI", "L-MI", "S-M", "L-M"}: report(CL, S, C, info, sl, train_ids, T0)

def report(CL, S, C, info, sl, train_ids, T0, name="p2b"):
    from scipy.stats import binomtest
    st, rel = C["st"], C["rel"]; mcpu = float(np.mean(C["cpu"])) if C["cpu"] else 0.047
    L = [f"loopdev24 part 2: loop against static on the development space; budget {BUDGET:,} members per arm; mean measured hev CPU per convergent candidate {mcpu:.4f} s"]
    if "switch" in S: L.append(f"  ranking-time switch: {S['switch']}")
    out = {}; listing = []
    for X_ in ("MI", "M"):
        V0 = sl[X_]
        for arm in (f"S-{X_}", f"L-{X_}"):
            A = S[arm]; tks = KeySet(CL)
            for nf, rk, _ in train_ids: tks.add(nf, rk)
            found = KeySet(CL)
            for i in V0:
                i = int(i)
                if st[i] == 3: _, nf, aibi = CL.classify(*rel[i]); found.add(nf, CL.xc.CEN.rkey(*aibi))
            # training additions happen at the recorded positions (loop arms only)
            adds = sorted(A["train_added"]); ai_ = 0
            new = []; hits = 0; copies = 0; conv = 0; lower_hits = 0; lower_cls = 0; lower_found = KeySet(CL)
            for pos, i in enumerate(A["seq"]):
                i = int(i)
                while ai_ < len(adds) and adds[ai_][0] <= pos:
                    j = adds[ai_][1]; _, nf, aibi = CL.classify(*rel[j]); tks.add(nf, CL.xc.CEN.rkey(*aibi)); ai_ += 1
                if st[i] in (2, 3, 4): conv += 1
                if st[i] != 3: continue
                v, conf = rel[i]; cat, nf, aibi = CL.classify(v, conf); hits += 1; copies += cat == "copy"; lower_hits += cat == "lower"
                if cat == "lower" and not lower_found.has(nf, aibi): lower_cls += 1; lower_found.add(nf, CL.xc.CEN.rkey(*aibi))
                if cat in TRUE and not tks.has(nf, aibi) and not found.has(nf, aibi):
                    new.append(dict(pos=pos + 1, conv_pos=conv, gen=pos // (BUDGET // len(A["gens"]) if arm.startswith("L") else BUDGET // 10) + 1, cat=cat, vec=v, rels=conf, label=posthoc(v), idx=i))
                found.add(nf, CL.xc.CEN.rkey(*aibi))
            ncand_conv = conv
            # cost (PREREG): every convergent member verified by the arm is charged the mean measured hev CPU of this run
            cpu_total = A["fit_rank_cpu"] + mcpu * ncand_conv
            per_gen = collections.Counter(x["gen"] for x in new)
            out[arm] = dict(lower_hits=lower_hits, lower_classes=lower_cls, new=new, hits=hits, copies=copies, conv=ncand_conv, cpu=cpu_total, fit_rank_cpu=A["fit_rank_cpu"], per_gen=dict(per_gen), gens=A["gens"])
            cats = collections.Counter(x["cat"] for x in new)
            first = new[0]["pos"] if new else None
            L.append(f"\n{arm}: lower-degree hits {lower_hits} ({lower_cls} classes); new TRUE (2,4) classes {len(new)} (large {cats['large']}, small {cats['small']}, audit {cats['audit']}); confirmed hits {hits}, copy share {copies / hits if hits else None}; "
                     f"members to first new find {first}; convergent verified {ncand_conv:,}; CPU fit+rank {A['fit_rank_cpu']:.0f} s, verify (charged at mean) {mcpu * ncand_conv:.0f} s, "
                     f"per find {cpu_total / len(new) if new else float('inf'):.0f} s; per {'generation' if arm.startswith('L') else '100,000 slice'} {[per_gen.get(g, 0) for g in range(1, (len(A['gens']) if arm.startswith('L') else 10) + 1)]}")
            if arm.startswith("L"): L.append(f"  generations (start position, size, training size, arcs, ranking wall s): {[(g[0], g[1], g[2], round(g[4])) for g in A['gens']]}; training additions {len(A['train_added'])}")
            for x in new: listing.append((arm, x))
    Ls = len(out["L-MI"]["new"]) + len(out["L-M"]["new"]); Ss = len(out["S-MI"]["new"]) + len(out["S-M"]["new"])
    L.append(f"\nPRIMARY: pooled loop L = {Ls}, pooled static S = {Ss}")
    if Ls + Ss < 3: L.append("DECISION: fewer than 3 new classes in all four arms -> counts only, no claim")
    else:
        p = binomtest(Ls, Ls + Ss, 0.5, alternative="greater").pvalue
        L.append(f"DECISION: exact one-sided conditional binomial p = {p:.4f} -> {'the loop helps' if p <= 0.05 and Ls > Ss else 'not shown'}")
    L.append(f"\nNEW CLASSES (post hoc labels; nothing is called new; for the advisor's literature check):")
    for arm, x in listing:
        a0, a1, a2, b0, b1, b2, b3, b4 = x["vec"]
        L.append(f"  {arm} pos {x['pos']:,} [{x['cat']}, {x['label']}]: a = {a2}n^2 + {a1}n + {a0}; b = {b4}n^4 + {b3}n^3 + {b2}n^2 + {b1}n + {b0}; {x['rels']}")
    L.append(f"run time {time.time() - T0:.0f}s")
    pickle.dump(dict(out=out, S={k: {kk: vv for kk, vv in v.items() if kk != 'seq'} for k, v in S.items() if k != 'switch'}), open(os.path.join(OUT, name + ".pkl"), "wb"))
    open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

def step0():
    """rescore loopdev24 part 2 under the class rule: its state and cache, no new evaluation"""
    import xlib as X
    T0 = time.time(); CL = Classifier(); D = X.load93(); U = X.Universe(D); enc = U.encode(D)
    mem = [i for i, e in enumerate(enc) if e is not None]; train_ids = [CL.ident(tuple(int(x) for x in D[i])) for i in mem]
    sl = dict(np.load(os.path.join(H24, "slices.npz"))); info = pickle.load(open(os.path.join(H24, "top.pkl"), "rb"))["info"]
    S = pickle.load(open(os.path.join(LD, "p2_state.pkl"), "rb")); C = pickle.load(open(os.path.join(LD, "cache.pkl"), "rb"))
    report(CL, S, C, info, sl, train_ids, T0, name="step0" + ("_strict" if STRICT else ""))

def restate1():
    """step 1 restated (rescore of its runs; training as run, i.e. under the lenient reading)"""
    import xlib as X
    T0 = time.time(); CL = Classifier(); D = X.load93(); U = X.Universe(D); enc = U.encode(D)
    mem = [i for i, e in enumerate(enc) if e is not None]; train_ids = [CL.ident(tuple(int(x) for x in D[i])) for i in mem]
    sl = dict(np.load(os.path.join(H24, "slices.npz"))); info = pickle.load(open(os.path.join(H24, "top.pkl"), "rb"))["info"]
    S = pickle.load(open(os.path.join(HERE, "p2_state.pkl"), "rb")); C = pickle.load(open(os.path.join(HERE, "cache.pkl"), "rb"))
    report(CL, S, C, info, sl, train_ids, T0, name="step1_restated_" + ("strict" if STRICT else "lenient"))

if __name__ == "__main__":
    if sys.argv[1] == "step0": step0()
    elif sys.argv[1] == "restate1": restate1()
    else:
        if not os.path.exists(CACHE) and not os.environ.get("LD_NOCACHE"):
            import shutil; shutil.copy(os.path.join(LD, "cache.pkl"), CACHE)
        main(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
