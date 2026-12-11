"""Exhaustive, parallel, resumable labelling of a coefficient box.

Every vector in [-K, K]^(Da+Db+2) gets one row (graded columns + hit label).
Output dir: table_D{Da}{Db}_K{K}_H{H}/chunk_XXXXXX.npz (+ hits_XXXXXX.jsonl).
A chunk is done when its .npz exists, so an interrupted run resumes by rerunning.

    python scan_table.py run   Da Db K [H=1000] [chunk=5000] [workers=all]
    python scan_table.py load  Da Db K [H=1000]      # summary of what is on disk
"""
import hashlib, json, math, os, sys, time
from multiprocessing import Pool, cpu_count
import numpy as np
import mpmath as mp
from pcf_evaluation import PCFEvaluator, Status, DEFAULT_LIBRARY

STATUS = [s.value for s in Status]
LIMCLS = ["unscreened", "CANDIDATE", "ALGEBRAIC_LE2", "OUT_OF_RANGE"]
CONSTS = ["none"] + list(DEFAULT_LIBRARY)

DTYPE = np.dtype([
    ("idx", "i8"), ("status", "i1"), ("limcls", "i1"),
    ("depth", "i4"),               # depth at which evaluation stopped
    ("agree", "f4"),               # digits shared by the last two checkpoints (capped)
    ("limit", "f8"),               # nan unless converged
    ("logk", "f8"), ("logq", "f8"),  # log|k_n| and log of reduced denominator at last checkpoint
    ("gcdslope", "f4"),            # (logk - logq) / depth : GCD growth per step
    ("delta", "f4"),               # delta estimate (converged only), see below
    ("fp", "u8"),                  # fingerprint hash: same value => same inflation class
    ("nrel", "i1"), ("const", "i1"), ("verified", "i1"),   # hits
    ("cost", "f4"),
])


def decode(idx, L, K):
    base, v = 2 * K + 1, [0] * L
    for i in range(L - 1, -1, -1):
        idx, r = divmod(idx, base)
        v[i] = r - K
    return v


_ctx = {}


def _init(Da, Db, K, H, outdir, chunk):
    _ctx.update(Da=Da, Db=Db, K=K, H=H, out=outdir, chunk=chunk, L=Da + Db + 2,
                ev=PCFEvaluator(Da, Db, alg_height=H))


def row_of(ev, idx, v, H, hits):
    rec = ev.evaluate(v)
    row = np.zeros((), dtype=DTYPE)
    row["idx"], row["status"] = idx, STATUS.index(rec.status.value)
    row["depth"], row["agree"] = rec.depth_used, min(rec.agreement_digits, 9999.0)
    row["limit"] = float("nan")
    row["delta"] = float("nan")
    row["fp"] = int(hashlib.sha1(repr(rec.fingerprint).encode()).hexdigest()[:16], 16)
    if rec.log_k:
        n = max(rec.log_k)
        row["logk"], row["logq"] = rec.log_k[n], rec.log_qtilde[n]
        row["gcdslope"] = (rec.log_k[n] - rec.log_qtilde[n]) / n
        prev = n // 2
        if rec.status is Status.CONVERGED and prev in rec.log_qtilde and rec.log_qtilde[prev] > 0:
            # |L - p/q| ~ q^-(1+delta), error taken from the gap between checkpoints
            row["delta"] = rec.agreement_digits * math.log(10) / rec.log_qtilde[prev] - 1
    if rec.status is Status.CONVERGED:
        row["limit"] = float(rec.limit)
        ev.screen(rec)
        row["limcls"] = LIMCLS.index(rec.limit_class)
        if rec.limit_class == "CANDIDATE":
            rels = ev.identify(rec, height=H)
            row["nrel"] = len(rels)
            for r in rels:
                ok = bool(ev.verify(rec, r))
                hits.append({"idx": idx, "vector": list(v), "constant": r.constant,
                             "p": int(r.p), "q": int(r.q), "r": int(r.r), "s": int(r.s),
                             "height": int(r.height), "verified": ok})
            if rels:
                row["const"] = CONSTS.index(rels[0].constant)
                row["verified"] = int(any(h["verified"] for h in hits[-len(rels):]))
    row["cost"] = rec.cost_s
    return row


def work(cid):
    c = _ctx
    path = os.path.join(c["out"], f"chunk_{cid:06d}.npz")
    if os.path.exists(path):
        return cid, 0.0
    t0 = time.perf_counter()
    total = (2 * c["K"] + 1) ** c["L"]
    lo, hi = cid * c["chunk"], min(total, (cid + 1) * c["chunk"])
    rows, hits = [], []
    for idx in range(lo, hi):
        rows.append(row_of(c["ev"], idx, decode(idx, c["L"], c["K"]), c["H"], hits))
        c["ev"]._cache.clear()                      # keep memory flat
    hp = os.path.join(c["out"], f"hits_{cid:06d}.jsonl")
    with open(hp, "w") as f:
        for h in hits:
            f.write(json.dumps(h) + "\n")
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, rows=np.array(rows, dtype=DTYPE))
    os.replace(tmp, path)
    return cid, time.perf_counter() - t0


def outdir_of(Da, Db, K, H):
    return f"table_D{Da}{Db}_K{K}_H{H}"


def run(Da, Db, K, H=1000, chunk=5000, workers=None):
    out = outdir_of(Da, Db, K, H)
    os.makedirs(out, exist_ok=True)
    total = (2 * K + 1) ** (Da + Db + 2)
    nchunk = -(-total // chunk)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"Da": Da, "Db": Db, "K": K, "H": H, "chunk": chunk, "total": total,
                   "status": STATUS, "limcls": LIMCLS, "consts": CONSTS,
                   "evaluator": {"precision": 50, "guard": 10}}, f)
    todo = [i for i in range(nchunk) if not os.path.exists(os.path.join(out, f"chunk_{i:06d}.npz"))]
    print(f"{total} vectors, {nchunk} chunks, {len(todo)} to do", flush=True)
    t0, done = time.time(), 0
    with Pool(workers or cpu_count(), initializer=_init,
              initargs=(Da, Db, K, H, out, chunk)) as pool:
        for cid, dt in pool.imap_unordered(work, todo):
            done += 1
            if done % max(1, len(todo) // 50) == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{done}/{len(todo)} chunks  {el/60:.1f} min  eta {el/done*(len(todo)-done)/60:.1f} min",
                      flush=True)


def load(Da, Db, K, H=1000):
    out = outdir_of(Da, Db, K, H)
    parts = [np.load(os.path.join(out, f))["rows"] for f in sorted(os.listdir(out))
             if f.startswith("chunk_") and f.endswith(".npz") and ".tmp" not in f]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=DTYPE)


def load_hits(Da, Db, K, H=1000):
    out = outdir_of(Da, Db, K, H)
    hits = []
    for f in sorted(os.listdir(out)):
        if f.startswith("hits_"):
            with open(os.path.join(out, f)) as fh:
                hits += [json.loads(line) for line in fh]
    return hits


def summary(Da, Db, K, H=1000):
    t = load(Da, Db, K, H)
    print(f"{len(t)} rows")
    for i, s in enumerate(STATUS):
        print(f"  {s:14s} {int((t['status'] == i).sum())}")
    conv = t["status"] == STATUS.index("converged")
    for i, s in enumerate(LIMCLS):
        print(f"  limit {s:14s} {int((t['limcls'][conv] == i).sum())}")
    print("  distinct fingerprints:", len(np.unique(t["fp"])))
    hit = t["nrel"] > 0
    print("  vectors with a relation:", int(hit.sum()),
          "| distinct classes:", len(np.unique(t["fp"][hit])),
          "| verified:", int((t["verified"] > 0).sum()))
    print("  total cpu s:", round(float(t["cost"].sum()), 1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = [int(x) for x in sys.argv[2:]]
    if cmd == "run":
        run(*a)
    elif cmd == "load":
        summary(*a)
