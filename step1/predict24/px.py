"""predict24 step X (copy check, information only). python px.py -> stepX.pkl, stepX.txt, classes.pkl (remaining classes for step Y)"""
import os, sys, csv, math, pickle, collections, time
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.dirname(HERE); LEG = os.path.join(S1, "..", "legacy_v2", "pro")
sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "static24")); sys.path.insert(0, os.path.join(S1, "archive_eda"))
import triage_lib as T
import ae_b
from s24 import canon

def ev(c, x): return sum(Fr(ci) * Fr(x) ** i for i, ci in enumerate(c))
def rat_roots(c):
    c = [int(x) for x in c]
    try: return sorted(set(T.int_roots_poly([Fr(x) for x in c])))
    except Exception: return []

def copy_marks(a, b, o):
    m = dict(deflation=False, near=False, m1=False, m2=False, m3=False)
    if T.deflate_once(a, b) is not None: m["deflation"] = True
    ra, rb = rat_roots(a), rat_roots(b); rbs = set(rb)
    for r in ra:
        if r in rbs or (r + 1) in rbs: m["near"] = True
    for r in rb:
        A = lambda k: ev(a, r + k + o); B = lambda k: ev(b, r + k + o)
        if (r + 1) in rbs and A(0) == 0: m["m1"] = True
        if (r + 2) in rbs and A(0) * A(1) + B(1) == 0: m["m2"] = True
        if (r + 3) in rbs and A(0) * A(1) * A(2) + A(2) * B(1) + A(0) * B(2) == 0: m["m3"] = True
    return m

def m1_only(a, b, o):
    rb = rat_roots(b); s = set(rb)
    return any((r + 1) in s and ev(a, r + o) == 0 for r in rb)

if __name__ == "__main__":
    t0 = time.time()
    rows = [r for r in csv.DictReader(open(os.path.join(LEG, "formula_audit_table.csv"), encoding="utf-8")) if r["degree"] == "(2,4)" and r["kind"] in ("K", "E", "F", "F'", "N")]
    defl, irr = [], []
    for r in rows:
        a, b = ae_b.parse_poly(r["a"], 2), ae_b.parse_poly(r["b"], 4)
        ai, bi, chain = T.deflate_all(a, b)
        if chain or len(T.trim(list(ai))) != 3 or len(T.trim(list(bi))) != 5: defl.append((a, b))
        else: irr.append(dict(a=a, b=b, v=canon(a, b), stage="exhaustive scan, Stage B" in r["origins"], eda="(2,4) EDA" in r["origins"], const=r["ident"]))
    L = [f"audit identified (2,4) rows {len(rows)}: deflatable {len(defl)}, irreducible {len(irr)}"]
    cal = {o: sum(m1_only(a, b, o) for a, b in defl) / len(defl) for o in (-1, 0, 1)}
    o = max(cal, key=cal.get); dev = cal[o] < 0.9
    if dev: o = 0
    L.append(f"offset calibration on {len(defl)} deflatable classes (share satisfying m = 1): {cal} -> offset {o}" + (" (below 90%: deviation, o = 0 used)" if dev else ""))
    cnt = collections.Counter(); keep = []; marks = []
    for x in irr:
        a, b = x["v"][:3], x["v"][3:]
        m = copy_marks(list(a), list(b), o); marks.append(m); x["marks"] = m
        for k, v in m.items(): cnt[k] += v
        if not any(m.values()): keep.append(x)
    L.append(f"irreducible classes marked per criterion: {dict(cnt)}; marked by any {len(irr) - len(keep)}; remaining {len(keep)}")
    # T2 patterns
    def pat(v):
        a0, a1, a2 = v[:3]; u1, u0 = Fr(a1, a2), Fr(a0, a2); p = []
        if u0 == u1: p.append("u0=u1")
        if u1 == 0 and u0 < 0: p.append("a ~ n^2-k^2")
        if u1 == 1: p.append("u1=1 (symmetric)")
        return p
    for P in ("u0=u1", "a ~ n^2-k^2", "u1=1 (symmetric)"):
        for src in ("all", "stage", "eda"):
            cl = [x for x in irr if P in pat(x["v"]) and (src == "all" or x[src])]
            if not cl: L.append(f"  pattern {P} [{src}]: 0 classes"); continue
            cp = sum(any(x["marks"].values()) for x in cl); sy = sum("u1=1 (symmetric)" in pat(x["v"]) for x in cl)
            r4 = collections.Counter(str(Fr(x["v"][7], x["v"][2] ** 2)) for x in cl)
            L.append(f"  pattern {P} [{src}]: {len(cl)} classes; explained by copies {cp / len(cl):.3f}; by the symmetry {sy / len(cl):.3f}; r4 values {dict(r4.most_common(6))}")
    L.append(f"run time {time.time() - t0:.0f}s")
    pickle.dump(dict(offset=o, calibration=cal, counts=dict(cnt), n_irr=len(irr), remaining=[x["v"] for x in keep], keep=keep, irr=irr), open(os.path.join(HERE, "stepX.pkl"), "wb"))
    open(os.path.join(HERE, "stepX.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
