"""reach24 (PREREG.md, commit 841d004): reachability counts. python rc.py (ev24 python) -> results.txt, results.pkl"""
import os, sys, math, itertools, pickle, time, collections
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "predict24")); sys.path.insert(0, os.path.join(S1, "learn_known"))
import triage_lib as T
import pylib as P
CAP = 50_000_000

def canon12(V):
    V = V.astype(np.int64).copy(); neg = V[:, 1] < 0; V[neg, 0:2] *= -1
    a0, a1 = V[:, 0], V[:, 1]; k = np.floor_divide(a1 - 2 * a0, 2 * a1)
    na0 = a0 + a1 * k; b = [V[:, 2 + i] for i in range(3)]
    nb = [sum(b[i] * math.comb(i, j) * k ** (i - j) for i in range(j, 3)) for j in range(3)]
    ga = np.gcd.reduce(np.abs(np.stack([na0, a1], 1)), axis=1); gb = np.gcd.reduce(np.abs(np.stack(nb, 1)), axis=1)
    c = np.ones(len(V), np.int64)
    for cc in range(2, int(ga.max()) + 1):
        ok = (ga % cc == 0) & (gb % (cc * cc) == 0); c[ok] = cc
    return np.stack([na0 // c, a1 // c] + [x // (c * c) for x in nb], 1)

def data():
    X24 = np.array(pickle.load(open(os.path.join(S1, "predict24", "stepX.pkl"), "rb"))["remaining"], np.int64)
    import lk
    H = lk.hits179()                                   # (a1, a0, b2, b1, b0)
    X12 = canon12(H[:, [1, 0, 4, 3, 2]])
    assert len({tuple(r) for r in X12.tolist()}) == 179
    return {"D24": (X24, 2, 4, P.canon_vec), "D12": (X12, 1, 2, canon12)}

def reached(cands, canon, hidden):
    if len(cands) == 0: return set()
    out = set(); hid = set(hidden)
    for i in range(0, len(cands), 2_000_000):
        for t in map(tuple, canon(cands[i:i + 2_000_000]).tolist()):
            if t in hid: out.add(t)
    return out

def K1(tr, S):
    parts = []
    for i in range(tr.shape[1]):
        R = np.repeat(tr, len(S[i]), 0); R[:, i] = np.tile(S[i], len(tr)); parts.append(R)
    return np.concatenate(parts)

def K2_iter(tr, S):
    for i, j in itertools.combinations(range(tr.shape[1]), 2):
        g = np.array(list(itertools.product(S[i], S[j])), np.int64)
        R = np.repeat(tr, len(g), 0); R[:, i] = np.tile(g[:, 0], len(tr)); R[:, j] = np.tile(g[:, 1], len(tr)); yield R

def greedy_blocks(tr):
    N = len(tr); nodes = [(i,) for i in range(tr.shape[1])]
    def bic(node):
        c = collections.Counter(map(tuple, tr[:, list(node)].tolist()))
        ll = sum(v * math.log(v / N) for v in c.values()); return -ll + 0.5 * math.log(N) * (len(c) - 1)
    while True:
        best = None
        for x, y in itertools.combinations(range(len(nodes)), 2):
            d = bic(tuple(sorted(nodes[x] + nodes[y]))) - bic(nodes[x]) - bic(nodes[y])
            if d < -1e-9 and (best is None or d < best[0]): best = (d, x, y)
        if best is None: return nodes
        _, x, y = best; new = tuple(sorted(nodes[x] + nodes[y])); nodes = [n for k, n in enumerate(nodes) if k not in (x, y)] + [new]

def block_cands(tr, blocks):
    vals = [sorted(set(map(tuple, tr[:, list(b)].tolist()))) for b in blocks]
    size = math.prod(len(v) for v in vals)
    return vals, size

def block_enum(vals, blocks, dim):
    out = []
    for combo in itertools.product(*vals):
        r = [0] * dim
        for b, v in zip(blocks, combo):
            for k, x in zip(b, v): r[k] = x
        out.append(r)
    return np.array(out, np.int64)

def block_member(hidden, vals, blocks):
    sets = [set(v) for v in vals]
    return {h for h in hidden if all(tuple(h[k] for k in b) in s for b, s in zip(blocks, sets))}

def roots_of(b):
    r = T.int_roots_poly([Fr(int(x)) for x in b]); return r if sum(r.values()) == len(b) - 1 else None

def RT(tr, te, da, db):
    Sa = [set(tr[:, i].tolist()) for i in range(da + 1)]; lead = set(tr[:, -1].tolist()); pool = set()
    for r in tr:
        rr = roots_of(r[da + 1:])
        if rr: pool |= set(rr)
    size = math.prod(len(s) for s in Sa) * len(lead) * math.comb(len(pool) + db - 1, db)
    inside = []
    for h in te:
        if not all(h[i] in Sa[i] for i in range(da + 1)) or h[-1] not in lead: continue
        rr = roots_of(h[da + 1:])
        if rr and all(r in pool for r in rr): inside.append(tuple(h))
    return size, set(inside), len(pool)

if __name__ == "__main__":
    t0 = time.time(); out = {}; L = []
    for name, (X, da, db, canon) in data().items():
        n = len(X); folds = np.random.default_rng(2).permutation(n) % 5; tot = collections.defaultdict(int); blocks_log = []
        for f in range(5):
            tr, te = X[folds != f], X[folds == f]; S = P.support(tr) if name == "D24" else [np.array(sorted(set(tr[:, i].tolist())), np.int64) for i in range(tr.shape[1])]
            hidden = [tuple(r) for r in te.tolist()]
            tot["C0"] += sum(all(h[i] in set(S[i].tolist()) for i in range(len(h))) for h in hidden)
            c = K1(tr, S); tot["K1_c"] += len(c); tot["K1"] += len(reached(c, canon, hidden))
            n2 = sum(len(tr) * len(S[i]) * len(S[j]) for i, j in itertools.combinations(range(tr.shape[1]), 2))
            if n2 <= CAP:
                r2 = set()
                for c in K2_iter(tr, S): r2 |= reached(c, canon, hidden)
                tot["K2_c"] += n2; tot["K2"] += len(r2)
            else:
                tot["K2_c"] += n2; tot["K2_hamming"] += sum(any((np.array(h) != t).sum() <= 2 for t in tr) for h in hidden); tot["K2_capped"] = 1
            bl = greedy_blocks(tr); vals, size = block_cands(tr, bl); names = (["a0", "a1", "a2", "b0", "b1", "b2", "b3", "b4"] if da == 2 else ["a0", "a1", "b0", "b1", "b2"])
            blocks_log.append([[names[k] for k in b] for b in bl if len(b) > 1])
            tot["B1_c"] += size
            if size <= CAP: tot["B1"] += len(reached(block_enum(vals, bl, tr.shape[1]), canon, hidden))
            else: tot["B1"] += len(block_member(hidden, vals, bl)); tot["B1_member"] = 1
            b2 = [tuple(range(da + 1)), tuple(range(da + 1, da + db + 2))]; vals2, size2 = block_cands(tr, b2); tot["B2_c"] += size2
            tot["B2"] += len(reached(block_enum(vals2, b2, tr.shape[1]), canon, hidden))
            sz, ins, npool = RT(tr, te, da, db); tot["RT_c"] += sz; tot["RT"] += len(ins); tot["RT_pool"] += npool
        out[name] = dict(tot=dict(tot), blocks=blocks_log, n=n)
        rate = lambda k: 1000 * tot[k] / tot[k + "_c"] if tot.get(k + "_c") else float("nan")
        L.append(f"\n{name}: {n} classes, 5 folds")
        L.append(f"  C0 (all values seen): {tot['C0']}")
        L.append(f"  K1 one coefficient redrawn: candidates {tot['K1_c']:,}, reached {tot['K1']}, per 1,000 {rate('K1'):.3f}")
        if tot.get("K2_capped"): L.append(f"  K2 (over cap {tot['K2_c']:,}): hidden within Hamming distance 2 of a training class: {tot['K2_hamming']}")
        else: L.append(f"  K2 two coefficients redrawn: candidates {tot['K2_c']:,}, reached {tot['K2']}, per 1,000 {rate('K2'):.4f}")
        L.append(f"  B1 learned blocks: candidates {tot['B1_c']:,}, reached {tot['B1']}{' (membership lower bound)' if tot.get('B1_member') else ''}, per 1,000 {rate('B1'):.2e}; merged blocks per fold {blocks_log}")
        L.append(f"  B2 blocks a x b: candidates {tot['B2_c']:,}, reached {tot['B2']}, per 1,000 {rate('B2'):.3f}")
        L.append(f"  RT roots (hinted): candidate set size {tot['RT_c']:,} (root pools summed {tot['RT_pool']}), hidden inside {tot['RT']}")
    L.append(f"\nrule in predict24 (D24): 10 at 10^4 (1.0 per 1,000), 19 at 10^5 (0.19), 25 at 10^6 (0.025)\nrun time {time.time() - t0:.0f}s")
    pickle.dump(out, open(os.path.join(HERE, "results.pkl"), "wb")); open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
