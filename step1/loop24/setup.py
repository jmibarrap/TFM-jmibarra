"""loop24 setup (PREREG): evaluator cost, the 4 space24 misses, recognition of member classes in each stage's space, folds. -> setup.txt, setup.pkl"""
import os, sys, time, pickle, collections, random
import numpy as np, mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE)
for p in (os.path.join(S1, "space24"), os.path.join(S1, "exact24"), S1): sys.path.insert(0, p)
import ev20, space as SP, xlib as X
D = X.load93(); P = pickle.load(open(os.path.join(S1, "predict24", "stepX.pkl"), "rb")); LAB = [k["const"] for k in P["keep"]]
CMAP = {"pi": "pi", "pi^2": "pi2", "catalan": "catalan", "ln2": "ln2", "ln3": "ln3", "lemniscate": "lemn", "gauss": "gauss", "e": "e", "zeta3": "zeta3",
        "L(chi_-3,2)": "Lchi3", "pi*sqrt3": "pi_sqrt3", "ln2^2": "ln2_sq", "C:log(1+sqrt(2))/sqrt(2)": "log1sqrt2_sqrt2"}
L = [f"loop24 setup: evaluator {len(ev20.NAMES)} constants {ev20.NAMES}; bound 1e{len(str(ev20.BOUND)) - 1}; value {ev20.DIG} digits, lattice 1e{ev20.SCALE} at {ev20.DPS} dps, residual 1e-{ev20.TOL}"]
rec = {}; cpu = []
for i in range(93):
    t = time.process_time(); r = ev20.evaluate(tuple(int(x) for x in D[i])); cpu.append(time.process_time() - t)
    conf = [(n, x) for n, x, c in r.get("rels", []) if c == "confirmed"]; want = CMAP.get(LAB[i])
    rec[i] = dict(label=LAB[i], want=want, conf=conf, ok=want is not None and any(n == want for n, _ in conf), n0=r.get("n0"), status=r["status"])
for i in (1, 2, 19, 35): L.append(f"  space24 miss class {i} [{LAB[i]}]: recovered {rec[i]['ok']} {rec[i]['conf']}")
L.append(f"  recognised (all 93, labelled constant confirmed): {sum(x['ok'] for x in rec.values())}; not recognised by label: {dict(collections.Counter(x['label'] for x in rec.values() if not x['ok']))}")
tval = []
for i in range(93):
    w, _ = ev20.tail(tuple(int(x) for x in D[i])); t = time.process_time(); ev20.hev.value(w, ev20.DIG, 8192); tval.append(time.process_time() - t)
random.seed(0); mp.mp.dps = ev20.DPS
reals = [mp.mpf(random.randint(10 ** 64, 10 ** 65)) / 10 ** 64 * random.choice([-1, 1]) * mp.mpf(10) ** random.randint(-1, 2) for _ in range(1000)]
t = time.process_time(); nrel = sum(len(ev20.relations(x)) for x in reals); trel = (time.process_time() - t) / len(reals)
L.append(f"  cost: value (60 digits) {np.mean(tval):.4f} s on the 93; relation step (20 constants, bound 1e8) {trel:.4f} s per candidate without relation (1,000 pseudo-random reals; relations {nrel}); total about {np.mean(tval) + trel:.4f} CPU-s")
folds = {}
for name, S in (("stage1", SP.dev(True)), ("stage2", SP.uplus())):
    mem = [i for i in range(93) if not S.filters(D[i])]; recm = [i for i in mem if rec[i]["ok"]]; unrec = [i for i in mem if not rec[i]["ok"]]
    f = np.random.default_rng(0).permutation(len(recm)) % 5
    folds[name] = dict(members=mem, recognised=recm, unrecognised=unrec, fold={i: int(k) for i, k in zip(recm, f)})
    L.append(f"  {name} ({S.name}): members {len(mem)}; recognised {len(recm)} (hidden across 5 folds, sizes {np.bincount(f, minlength=5).tolist()}); unrecognised members always in training {len(unrec)} {dict(collections.Counter(LAB[i] for i in unrec))}")
pickle.dump(dict(rec=rec, folds=folds, tval=tval, trel=trel), open(os.path.join(HERE, "setup.pkl"), "wb"))
open(os.path.join(HERE, "setup.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
