"""Tail-level canonical labels. A tail = coefficient vector without a0; its limit with a0 = 0
is L0, and every a0 gives L0 + a0 (same Moebius class). So we identify L0 once, with an
extended constant library, instead of relying on the per-vector labels (height cap + a0 shifts).

    python tail_labels.py run Da Db K da db [workers]   # block with exact degrees (da, db)
Output: tails_D{Da}{Db}_K{K}_d{da}{db}.json
"""
import json, sys
from multiprocessing import Pool, cpu_count
import numpy as np
import mpmath as mp
import scan_table as st
from pcf_evaluation import PCFEvaluator, Status

HEIGHT = 1000
LIB = {
    "pi": lambda: mp.pi, "pi2": lambda: mp.pi ** 2, "e": lambda: mp.e, "e2": lambda: mp.e ** 2,
    "ln2": lambda: mp.log(2), "ln3": lambda: mp.log(3), "gamma": lambda: mp.euler,
    "catalan": lambda: mp.catalan, "zeta3": lambda: mp.zeta(3),
    "gauss": lambda: 1 / mp.agm(1, mp.sqrt(2)), "lemn": lambda: 2 * mp.pi / mp.agm(1, mp.sqrt(2)),
    "asinh1": lambda: mp.asinh(1),
}
_ev = None


def _init(Da, Db):
    global _ev
    _ev = PCFEvaluator(Da, Db, alg_height=HEIGHT)


def label(vec):
    rec = _ev.evaluate(vec)
    out = {"vec": vec, "status": rec.status.value, "const": [], "limcls": rec.limit_class}
    if rec.status is Status.CONVERGED:
        _ev.screen(rec)
        out["limcls"] = rec.limit_class
        if rec.limit_class == "CANDIDATE":
            for r in _ev.identify(rec, library=LIB, height=HEIGHT):
                if _ev.verify(rec, r, library=LIB):
                    out["const"].append([r.constant, int(r.p), int(r.q), int(r.r), int(r.s)])
    _ev._cache.clear()
    return out


def block_tails(Da, Db, K, da, db):
    L = Da + Db + 2
    t = st.load(Da, Db, K, HEIGHT)
    idx = t["idx"]
    V = np.stack([(idx // ((2 * K + 1) ** (L - 1 - i))) % (2 * K + 1) - K for i in range(L)], 1)

    def deg(M):
        d = np.full(len(M), -1)
        for i in range(M.shape[1]):
            d[M[:, i] != 0] = i
        return d
    m = (t["status"] == 0) & (deg(V[:, :Da + 1]) == da) & (deg(V[:, Da + 1:]) == db) & (V[:, 0] == 0)
    return [list(map(int, v)) for v in V[m]]


if __name__ == "__main__":
    Da, Db, K, da, db = [int(x) for x in sys.argv[2:7]]
    w = int(sys.argv[7]) if len(sys.argv) > 7 else cpu_count()
    vecs = block_tails(Da, Db, K, da, db)
    print(len(vecs), "tails (a0=0, converged)", flush=True)
    with Pool(w, initializer=_init, initargs=(Da, Db)) as p:
        res = p.map(label, vecs, chunksize=50)
    json.dump(res, open(f"tails_D{Da}{Db}_K{K}_d{da}{db}.json", "w"))
    hit = [r for r in res if r["const"]]
    import collections
    print("tails with a relation:", len(hit), "of", len(res))
    print("by constant:", collections.Counter(c[0] for r in hit for c in r["const"]))
