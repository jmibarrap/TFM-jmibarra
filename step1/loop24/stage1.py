"""loop24 stage 1 (PREREG.md): pilot on the development universe with the tail rule. Arms U, LIST, N, S-M, L-MI, L-M.
PYTHONHASHSEED=0 python stage1.py run [W] -> state1/ (resumable per run), cache1.npz/.pkl ; python stage1.py report -> stage1.txt, stage1.pkl"""
import os, sys, time, pickle, math, itertools, collections, warnings, logging
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); logging.getLogger("pgmpy").setLevel(logging.ERROR)
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in (os.path.join(S1, "space24"), os.path.join(S1, "loopdev24b"), os.path.join(S1, "loopdev24"), os.path.join(S1, "height24"), os.path.join(S1, "exact24"), os.path.join(S1, "reach24"), S1, HERE): sys.path.insert(0, p)
BUDGET, G = 3_000_000, 100_000; NGEN = BUDGET // G; CAP = 200
STATE = os.path.join(HERE, "state1"); CACHE = os.path.join(HERE, "cache1.pkl")
if os.environ.get("LD1_TEST"):
    BUDGET, G = 20_000, 2_000; NGEN = BUDGET // G; STATE = os.path.join(os.environ["LD1_TEST"], "state1"); CACHE = os.path.join(os.environ["LD1_TEST"], "cache1.pkl")
NAMES = ["a2", "a1", "a0", "b4", "r1", "r2", "r3", "r4"]

# ------------------------------------------------------------------ space (development universe, tail rule)
class Dev:
    def __init__(self):
        import space as SP, xlib as X
        S = SP.dev(True); U = X.Universe(X.load93())
        self.v2, self.v1, self.v0, self.vb = [np.array(v, np.int64) for v in U.vals]; self.pool = S.pool; self.pid = S.pidx
        self.DOM = [len(self.v2), len(self.v1), len(self.v0), len(self.vb)] + [len(self.pool)] * 4
        n2, n1, n0 = self.DOM[:3]; self.aidx = np.full((n2, n1, n0), -1, np.int64); A = []
        for i2 in range(n2):
            for i1 in range(n1):
                if -self.v2[i2] < self.v1[i1] <= self.v2[i2]:
                    for i0 in range(n0): self.aidx[i2, i1, i0] = len(A); A.append((self.v0[i0], self.v1[i1], self.v2[i2]))
        self.A = np.array(A, np.int64); self.ga = np.gcd.reduce(np.abs(self.A), axis=1)
        NP = len(self.pool); self.msid = np.full((NP,) * 4, -1, np.int64); self.MS = S.MS
        for k, ms in enumerate(S.MS): self.msid[ms] = k
        self.MD = np.array([x[1] for x in S.msinfo]); self.MM = np.array([x[2] for x in S.msinfo], object); self.MG = np.array([x[3] for x in S.msinfo])
        self.MSR = np.array([float(max(abs(self.pool[i]) for i in ms)) for ms in S.MS])
        self.bidx = np.full((len(S.MS), len(self.vb)), -1, np.int64); B = []
        for k in range(len(S.MS)):
            for ib, b4 in enumerate(self.vb):
                if b4 % self.MD[k] == 0: self.bidx[k, ib] = len(B); B.append((k, ib))
        self.B = np.array(B, np.int64); self.gb = np.abs(self.vb[self.B[:, 1]]) // self.MD[self.B[:, 0]] * self.MG[self.B[:, 0]]
        self.NA, self.NB = len(self.A), len(self.B)
        self.MMi = np.array([list(m) for m in self.MM], np.int64)
        self.N0 = np.array([max([int(self.pool[i]) for i in ms if self.pool[i].denominator == 1 and self.pool[i] >= 1], default=-1) + 1 for ms in S.MS], np.int64)
        self.SH = {}
        for k in range(0, 10):
            Sm = np.zeros((5, 5), np.int64)
            for i in range(5):
                for j in range(i + 1): Sm[j, i] = math.comb(i, j) * k ** (i - j)
            self.SH[k] = Sm
    def vectors(self, keys):
        """vectorised: keys -> (n x 8) original vectors and tail-shifted vectors (a0 a1 a2 b0..b4)"""
        keys = np.asarray(keys, np.int64); a, b = keys // self.NB, keys % self.NB; A = self.A[a]; ms, ib = self.B[b, 0], self.B[b, 1]
        Bv = (self.vb[ib] // self.MD[ms])[:, None] * self.MMi[ms]; V = np.concatenate([A, Bv], 1); W = V.copy(); n0 = self.N0[ms]
        for k in np.unique(n0):
            if k == 0: continue
            sel = n0 == k; W[sel, :3] = V[sel, :3] @ self.SH[k][:3, :3].T; W[sel, 3:] = V[sel, 3:] @ self.SH[k].T
        return V, W
    def keys(self, Z):
        """codes (n x 8, roots any order) -> (valid mask, key, sorted codes)"""
        Z = Z.copy(); Z[:, 4:] = np.sort(Z[:, 4:], axis=1)
        a = self.aidx[Z[:, 0], Z[:, 1], Z[:, 2]]; ms = self.msid[Z[:, 4], Z[:, 5], Z[:, 6], Z[:, 7]]; b = self.bidx[ms, Z[:, 3]]
        ok = (a >= 0) & (b >= 0); ga = np.where(ok, self.ga[np.maximum(a, 0)], 1); gb = np.where(ok, self.gb[np.maximum(b, 0)], 1)
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]:
            ok &= ~((ga % p == 0) & (gb % (p * p) == 0))
        return ok, np.where(ok, a * self.NB + b, -1), Z
    def vector(self, key):
        a, b = divmod(int(key), self.NB); k, ib = self.B[b]; a0, a1, a2 = (int(x) for x in self.A[a]); b4 = int(self.vb[ib])
        return (a0, a1, a2) + tuple(b4 * int(m) // int(self.MD[k]) for m in self.MM[k])
    def codes(self, keys):
        keys = np.asarray(keys, np.int64); a, b = keys // self.NB, keys % self.NB; A = self.A[a]; Bk = self.B[b]
        out = np.empty((len(keys), 8), np.int64)
        out[:, 0] = np.searchsorted(self.v2, A[:, 2]); out[:, 1] = np.searchsorted(self.v1, A[:, 1]); out[:, 2] = np.searchsorted(self.v0, A[:, 0]); out[:, 3] = Bk[:, 1]
        out[:, 4:] = np.array(self.MS, np.int64)[Bk[:, 0]]; return out
    def code(self, key):
        a, b = divmod(int(key), self.NB); k, ib = self.B[b]; a0, a1, a2 = self.A[a]
        return [int(np.nonzero(self.v2 == a2)[0][0]), int(np.nonzero(self.v1 == a1)[0][0]), int(np.nonzero(self.v0 == a0)[0][0]), int(ib)] + list(self.MS[k])
    def encode(self, row):
        import rc
        r = [int(x) for x in row]; rr = rc.roots_of(r[3:]); roots = sorted(x for x, m in rr.items() for _ in range(m))
        return [int(np.nonzero(self.v2 == r[2])[0][0]), int(np.nonzero(self.v1 == r[1])[0][0]), int(np.nonzero(self.v0 == r[0])[0][0]), int(np.nonzero(self.vb == r[7])[0][0])] + [self.pid[x] for x in roots]

# ------------------------------------------------------------------ models
class Sampler:
    def __init__(self, C, parents, DOM):
        self.DOM, self.par = DOM, parents; self.order = []; done = set()
        while len(self.order) < 8:
            for v in range(8):
                if v not in done and all(p in done for p in parents[v]): self.order.append(v); done.add(v)
        self.tab = {}
        for v in range(8):
            r = DOM[v]; pa = parents[v]; q = math.prod(DOM[p] for p in pa) if pa else 1; alpha = 10.0 / (q * r)
            keys = self.key(C, pa); T = {}
            for k in np.unique(keys):
                cnt = np.bincount(C[keys == k, v], minlength=r).astype(float); T[int(k)] = np.cumsum((cnt + alpha) / (cnt.sum() + r * alpha))
            self.tab[v] = T
    def key(self, X_, pa):
        k = np.zeros(len(X_), np.int64)
        for p in pa: k = k * self.DOM[p] + X_[:, p]
        return k
    def sample(self, n, rng):
        out = np.zeros((n, 8), np.int64)
        for v in self.order:
            keys = self.key(out, self.par[v]); col = rng.integers(0, self.DOM[v], n); u = rng.random(n)
            for k, cp in self.tab[v].items():
                sel = keys == k
                if sel.any(): col[sel] = np.minimum(np.searchsorted(cp, u[sel] * cp[-1]), self.DOM[v] - 1)
            out[:, v] = col
        return out

def fit(kind, C, DOM):
    if kind == "MI": return Sampler(C, {v: [] for v in range(8)}, DOM), []
    from pgmpy.estimators import HillClimbSearch, BDeuScore
    from pgmpy.models import BayesianNetwork
    from EDAspy.optimization.custom.probabilistic_models import BN
    d = pd.DataFrame({str(i): pd.Categorical(C[:, i], categories=list(range(DOM[i]))) for i in range(8)})
    dag = HillClimbSearch(d).estimate(scoring_method=BDeuScore(d, equivalent_sample_size=10), max_iter=1000, show_progress=False)
    holder = BN([str(i) for i in range(8)]); holder.pm = BayesianNetwork(); holder.pm.add_nodes_from([str(i) for i in range(8)]); holder.pm.add_edges_from(dag.edges())
    par = {v: sorted(int(u) for u, w in dag.edges() if int(w) == v) for v in range(8)}
    return Sampler(C, par, DOM), [(NAMES[int(u)], NAMES[int(w)]) for u, w in dag.edges()]

# ------------------------------------------------------------------ evaluation (workers)
def _work(rows):
    import ev20
    out = []
    for key, v in rows:
        t = time.process_time()
        try: r = ev20.evaluate(v)
        except Exception as ex: r = dict(status="error", err=repr(ex)[:120])
        dt = time.process_time() - t
        if r["status"] == "ok":
            conf = [(n, x) for n, x, c in r["rels"] if c == "confirmed"]; out.append((key, 3 if conf else 2, conf, dt))
        else: out.append((key, 4, None, dt))
    return out

class Evaluator:
    def __init__(self, SPC, pool):
        self.S, self.pool = SPC, pool
        if os.path.exists(CACHE): self.C = pickle.load(open(CACHE, "rb"))
        else: self.C = dict(st=np.zeros(SPC.NA * SPC.NB, np.int8), rel={}, cpu=[])
    def run(self, keys):
        st = self.C["st"]; new = keys[st[keys] == 0]
        if len(new):
            V, W = self.S.vectors(new)
            cwd = os.getcwd(); os.chdir(S1); import v3_float as GF
            code = np.empty(len(W), np.int8)
            for c0 in range(0, len(W), 200_000):
                w = W[c0:c0 + 200_000].astype(float)
                code[c0:c0 + len(w)] = np.asarray(GF.evaluate_coeffs(2, 4, [w[:, i] for i in range(3)], [w[:, 3 + i] for i in range(5)], K=1)["code"])
            os.chdir(cwd); cv = np.isin(code, (2, 3)); st[new[~cv]] = 1
            todo = [(int(k), tuple(int(x) for x in V[j])) for j, k in enumerate(new) if cv[j]]
            for res in self.pool.imap_unordered(_work, [todo[i:i + 400] for i in range(0, len(todo), 400)]):
                for k, s, conf, dt in res:
                    st[k] = s; self.C["cpu"].append(dt)
                    if s == 3: self.C["rel"][k] = conf
        return len(new)
    def save(self): pickle.dump(self.C, open(CACHE + ".tmp", "wb")); os.replace(CACHE + ".tmp", CACHE)

# ------------------------------------------------------------------ scoring of finds
class Judge:
    def __init__(self, SPC, setup):
        import p2b, xlib as X
        self.CL = p2b.Classifier(); self.p2b = p2b; self.S = SPC; D = X.load93(); self.D = D
        self.k93 = p2b.KeySet(self.CL); self.idk = {}
        for i in range(93):
            nf, rk, aibi = self.CL.ident(tuple(int(x) for x in D[i])); self.k93.add(nf, rk); self.idk[i] = (nf, rk)
        self.fold = setup["folds"]["stage1"]["fold"]; self.members = setup["folds"]["stage1"]["members"]
        self.memo = {}
    def hidden(self, f): return [i for i, k in self.fold.items() if k == f]
    def training(self, f): return [i for i in self.members if self.fold.get(i, -1) != f]
    def classify(self, key, conf):
        if key in self.memo: return self.memo[key]
        v = self.S.vector(key); cat, nf, aibi = self.CL.classify(v, conf); rk = self.CL.xc.CEN.rkey(*aibi)
        true24 = cat in ("audit", "small", "large"); known = [i for i in range(93) if self.idk[i][0] == nf] or [i for i in range(93) if self.k93.has(nf, aibi) and self._match(i, aibi)]
        out = dict(v=v, cat=cat, nf=nf, rk=rk, true24=true24, known=known[0] if known else None, in93=self.k93.has(nf, aibi), label=self.p2b.posthoc(v), consts=sorted({n for n, _ in conf}), conf=conf)
        self.memo[key] = out; return out
    def _match(self, i, aibi):
        nf, rk = self.idk[i]; return any(self.CL.xc.CEN.rkey(aibi[0], aibi[1], k) == rk for k in range(-6, 7))
    def kind(self, info, f):
        if not info["true24"]: return None
        if info["known"] is not None and self.fold.get(info["known"], -1) == f: return "a"
        if not info["in93"] and info["cat"] != "audit": return "b"
        return None

# ------------------------------------------------------------------ arms
def gen_list(SPC, n):
    """LIST: small values first: s = max(a2, |a1|, |a0|, |b4|), then largest |root|, then (a2, a1, a0, b4, multiset id)"""
    amax = np.abs(SPC.A).max(1); bmax = np.abs(SPC.vb[SPC.B[:, 1]]); levels = np.unique(np.concatenate([amax, bmax])); out = []; got = 0
    for s in levels:
        ai = np.nonzero(amax <= s)[0]; bi = np.nonzero(bmax <= s)[0]
        a2 = ai[amax[ai] == s]; b2 = bi[bmax[bi] == s]; lo = ai[amax[ai] < s]
        pairs = [np.stack(np.meshgrid(a2, bi, indexing="ij"), -1).reshape(-1, 2), np.stack(np.meshgrid(lo, b2, indexing="ij"), -1).reshape(-1, 2)]
        P = np.concatenate(pairs); ga = SPC.ga[P[:, 0]]; gb = SPC.gb[P[:, 1]]; ok = np.ones(len(P), bool)
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]: ok &= ~((ga % p == 0) & (gb % (p * p) == 0))
        P = P[ok]; A = SPC.A[P[:, 0]]; Bk = SPC.B[P[:, 1]]
        order = np.lexsort((Bk[:, 0], SPC.vb[Bk[:, 1]], A[:, 0], A[:, 1], A[:, 2], SPC.MSR[Bk[:, 0]]))
        out.append(P[order, 0] * SPC.NB + P[order, 1]); got += len(P)
        if got >= n: break
    return np.concatenate(out)[:n]

def gen_uniform(SPC, n, rng):
    seen = np.zeros(SPC.NA * SPC.NB, bool); out = []; got = 0
    while got < n:
        a = rng.integers(0, SPC.NA, 2 * n); b = rng.integers(0, SPC.NB, 2 * n); ga, gb = SPC.ga[a], SPC.gb[b]; ok = np.ones(len(a), bool)
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]: ok &= ~((ga % p == 0) & (gb % (p * p) == 0))
        k = (a * SPC.NB + b)[ok]; k = k[~seen[k]]; _, first = np.unique(k, return_index=True); k = k[np.sort(first)][: n - got]; seen[k] = True; out.append(k); got += len(k)
    return np.concatenate(out)

def gen_nearest(SPC, T, n, rng):
    """N: candidates by increasing Hamming distance to the training codes T (n x 8, sorted roots); exact distance after re-sorting"""
    T = np.asarray(T, np.int64); cand = []
    for d in (1, 2, 3, 4):
        for t in T:
            for pos in itertools.combinations(range(8), d):
                grids = np.meshgrid(*[np.array([x for x in range(SPC.DOM[p]) if x != t[p]]) for p in pos], indexing="ij")
                Z = np.repeat(t[None, :], grids[0].size, 0)
                for j, p in enumerate(pos): Z[:, p] = grids[j].ravel()
                ok, key, _ = SPC.keys(Z); cand.append(key[ok])
        allk = np.unique(np.concatenate(cand))
        if len(allk) >= n: break
    tk = SPC.keys(T)[1]; allk = np.setdiff1d(allk, tk)
    codes = SPC.codes(allk)
    dist = np.full(len(allk), 99); cnt = np.zeros(len(allk), np.int64)
    for t in T:
        dd = (codes != t[None, :]).sum(1); better = dd < dist; same = dd == dist
        cnt[better] = 1; cnt[same] += 1; dist = np.minimum(dist, dd)
    order = np.lexsort((rng.random(len(allk)), -cnt, dist))
    return allk[order][:n], np.bincount(dist[order][:n], minlength=6), d

def run_arm(name, f, SPC, EV, J, setup, pool):
    path = os.path.join(STATE, f"{name}_f{f}.pkl")
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    t0 = time.time(); cpu_fit = 0.0; seq = []; gens = []; capped = None; arcs = []
    rng = np.random.default_rng(1000 * max(f, 0) + ["U", "LIST", "N", "S-M", "L-MI", "L-M"].index(name))
    T = [SPC.encode(J.D[i]) for i in (J.training(f) if f >= 0 else J.members)]
    if name in ("U", "LIST", "N"):
        t = time.process_time()
        if name == "U": order = gen_uniform(SPC, BUDGET, rng); extra = None
        elif name == "LIST": order = gen_list(SPC, BUDGET); extra = None
        else: order, extra, dmax = gen_nearest(SPC, T, BUDGET, rng); print(f"  N f{f}: {len(order):,} candidates, generated to distance {dmax}, distances {extra.tolist()}", flush=True)
        cpu_fit += time.process_time() - t
        for g in range(NGEN):
            ks = order[g * G:(g + 1) * G]; EV.run(ks); seq.append(ks); gens.append(dict(n=len(ks)))
            print(f"  {name} f{f}: generation {g + 1}/{NGEN} ({time.time() - t0:.0f}s)", flush=True)
        res = dict(seq=np.concatenate(seq), gens=gens, extra=None if extra is None else extra.tolist())
    else:
        kind = "MI" if name == "L-MI" else "M"; done = np.zeros(SPC.NA * SPC.NB, bool); Tc = [list(x) for x in T]; added = []
        model = None
        for g in range(NGEN):
            t = time.process_time()
            if model is None or name != "S-M": model, arcs = fit(kind, np.array(Tc, np.int64), SPC.DOM)
            got = []; ngot = 0; draws = 0; rep = 0
            while ngot < G:
                Z = model.sample(200_000, rng); draws += len(Z); ok, key, _ = SPC.keys(Z); k = key[ok]
                fresh = ~done[k]; rep += int((~fresh).sum()); k = k[fresh]; _, first = np.unique(k, return_index=True); k = k[np.sort(first)][: G - ngot]
                done[k] = True; got.append(k); ngot += len(k)
                if draws >= CAP * G: capped = g + 1; break
            ks = np.concatenate(got) if got else np.zeros(0, np.int64); cpu_fit += time.process_time() - t
            EV.run(ks); seq.append(ks); gens.append(dict(n=len(ks), draws=draws, repeats=rep, arcs=arcs, train=len(Tc)))
            if name != "S-M":
                for k in ks:
                    k = int(k)
                    if EV.C["st"][k] == 3:
                        info = J.classify(k, EV.C["rel"][k])
                        if J.kind(info, f): Tc.append(SPC.code(k)); added.append((g, k))
            print(f"  {name} f{f}: generation {g + 1}/{NGEN}, new {len(ks):,}, draws {draws:,}, training {len(Tc)}, arcs {len(arcs)} ({time.time() - t0:.0f}s)", flush=True)
            if capped: break
        res = dict(seq=np.concatenate(seq), gens=gens, capped=capped, added=added)
    res.update(fit_cpu=cpu_fit, wall=time.time() - t0); EV.save()
    pickle.dump(res, open(path, "wb")); return res

def run(W):
    from multiprocessing import Pool
    os.makedirs(STATE, exist_ok=True); setup = pickle.load(open(os.path.join(HERE, "setup.pkl"), "rb"))
    SPC = Dev(); print(f"space: {SPC.NA:,} a-parts x {SPC.NB:,} b-parts", flush=True)
    J = Judge(SPC, setup)
    with Pool(W) as pool:
        EV = Evaluator(SPC, pool)
        run_arm("U", -1, SPC, EV, J, setup, pool); run_arm("LIST", -1, SPC, EV, J, setup, pool)
        for f in range(5):
            for name in ("N", "S-M", "L-MI", "L-M"): run_arm(name, f, SPC, EV, J, setup, pool)
    report()

def report():
    setup = pickle.load(open(os.path.join(HERE, "setup.pkl"), "rb")); SPC = Dev(); J = Judge(SPC, setup); C = pickle.load(open(CACHE, "rb"))
    mcpu = float(np.mean(C["cpu"])) if C["cpu"] else 0.0014; L = [f"loop24 stage 1 (pilot, development universe with the tail rule): budget {BUDGET:,}, G {G:,}; mean evaluator CPU per convergent candidate {mcpu:.4f} s"]
    tab = {}; blist = []
    for name in ("U", "LIST", "N", "S-M", "L-MI", "L-M"):
        for f in range(5):
            path = os.path.join(STATE, f"{name}_f{-1 if name in ('U', 'LIST') else f}.pkl"); R = pickle.load(open(path, "rb")); seq = R["seq"]
            st = C["st"][seq]; hits = np.nonzero(st == 3)[0]; seen = set(); fa = []; fb = []
            for j in hits:
                k = int(seq[j]); info = J.classify(k, C["rel"][k]); kd = J.kind(info, f); idk = (info["nf"])
                if kd and idk not in seen:
                    seen.add(idk); (fa if kd == "a" else fb).append((j + 1, info))
            conv = int(np.isin(st, (2, 3, 4)).sum()); nfinds = len(fa) + len(fb)
            pg = collections.Counter((j - 1) // G + 1 for j, _ in fa); pgb = collections.Counter((j - 1) // G + 1 for j, _ in fb)
            first = min([j for j, _ in fa + fb], default=None); cpu = R["fit_cpu"] + mcpu * conv
            draws = sum(g.get("draws", 0) for g in R["gens"]); reps = sum(g.get("repeats", 0) for g in R["gens"])
            tab[(name, f)] = dict(a=len(fa), b=len(fb), first=first, cpu=cpu, n=len(seq), capped=R.get("capped"), draws=draws, repeats=reps,
                                  per_gen_a=[pg.get(g, 0) for g in range(1, NGEN + 1)], per_gen_b=[pgb.get(g, 0) for g in range(1, NGEN + 1)],
                                  consts=dict(collections.Counter(c for _, x in fa + fb for c in x["consts"])), labels=dict(collections.Counter(x["label"] for _, x in fa + fb)),
                                  hidden=len(J.hidden(f)))
            for j, x in fb: blist.append((name, f, j, x))
    for name in ("U", "LIST", "N", "S-M", "L-MI", "L-M"):
        L.append(f"\n{name}:")
        for f in range(5):
            t = tab[(name, f)]
            L.append(f"  fold {f}: hidden found (a) {t['a']}/{t['hidden']}, kind (b) {t['b']}; evaluations {t['n']:,}{' (draw cap hit at generation ' + str(t['capped']) + ')' if t['capped'] else ''}; first find {t['first']}; "
                     f"draws {t['draws']:,} (repeats rejected {t['repeats']:,}); CPU per find {t['cpu'] / max(t['a'] + t['b'], 1):,.0f} s; constants {t['consts']}; labels {t['labels']}")
            L.append(f"    per generation (a): {t['per_gen_a']}")
            if t['b']: L.append(f"    per generation (b): {t['per_gen_b']}")
        L.append(f"  POOLED: hidden found {sum(tab[(name, f)]['a'] for f in range(5))} of {sum(tab[(name, f)]['hidden'] for f in range(5))}; kind (b) {sum(tab[(name, f)]['b'] for f in range(5))}")
    L.append("\nKIND (b) CLASSES (post hoc labels; nothing is called new):")
    for name, f, j, x in blist:
        a0, a1, a2, b0, b1, b2, b3, b4 = x["v"]
        L.append(f"  {name} fold {f} at {j:,} [{x['cat']}, {x['label']}]: a = {a2}n^2 + {a1}n + {a0}; b = {b4}n^4 + {b3}n^3 + {b2}n^2 + {b1}n + {b0}; {x['conf']}")
    pickle.dump(dict(tab=tab, blist=[(a, b, c, {k: v for k, v in x.items() if k != 'rk'}) for a, b, c, x in blist]), open(os.path.join(os.environ.get("LD1_TEST", HERE), "stage1.pkl"), "wb"))
    open(os.path.join(os.environ.get("LD1_TEST", HERE), "stage1.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
    else: report()
