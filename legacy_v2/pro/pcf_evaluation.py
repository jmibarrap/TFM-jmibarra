"""PCF evaluator draft. Vector layout (ascending): [a_0..a_Da, b_0..b_Db]."""
from __future__ import annotations
import itertools, math, time
from dataclasses import dataclass, field
from enum import Enum
from functools import reduce
from math import gcd
from typing import Callable, Dict, List, Optional, Tuple
import mpmath as mp


class Status(Enum):
    CONVERGED = "converged"
    NOT_CONVERGED = "not_converged"   # includes slow convergence; see agreement_digits
    TERMINATING = "terminating"       # b(n) = 0 for some n >= 1 -> rational value
    DEGENERATE = "degenerate"         # k_n = 0 at a checkpoint
    INVALID = "invalid"               # b identically zero


@dataclass
class PCFRecord:
    vector: Tuple[int, ...]
    status: Status
    depth_used: int = 0
    agreement_digits: float = 0.0
    limit: Optional[mp.mpf] = None
    limit_class: str = "unscreened"   # CANDIDATE / ALGEBRAIC_LE2 / OUT_OF_RANGE
    log_qtilde: Dict[int, float] = field(default_factory=dict)  # n -> log reduced denominator
    log_k: Dict[int, float] = field(default_factory=dict)       # n -> log |k_n| (unreduced)
    fingerprint: Tuple = ()           # first reduced convergents, for deduplication
    cost_s: float = 0.0


@dataclass
class Relation:                       # L = (p*C + q) / (r*C + s)
    constant: str
    p: int
    q: int
    r: int
    s: int
    height: int


DEFAULT_LIBRARY: Dict[str, Callable[[], mp.mpf]] = {   # TODO: decide the real library
    "pi": lambda: mp.pi, "e": lambda: mp.e, "ln2": lambda: mp.log(2),
    "gamma": lambda: mp.euler, "catalan": lambda: mp.catalan, "zeta3": lambda: mp.zeta(3),
}


def poly(coeffs, n):                  # ascending coefficients, Horner
    r = 0
    for c in reversed(coeffs):
        r = r * n + c
    return r


def split(vector, Da, Db):
    if len(vector) != Da + Db + 2:
        raise ValueError("vector length must be Da + Db + 2")
    return list(vector[:Da + 1]), list(vector[Da + 1:])


def iter_hk(a, b):
    """Yield (n, h_n, k_n, b(n)) with h_n = a_n h_{n-1} + b_n h_{n-2}; b(0) is None."""
    h_prev, h = 1, poly(a, 0)
    k_prev, k = 0, 1
    yield 0, h, k, None
    n = 0
    while True:
        n += 1
        an, bn = poly(a, n), poly(b, n)
        h_prev, h = h, an * h + bn * h_prev
        k_prev, k = k, an * k + bn * k_prev
        yield n, h, k, bn


def reduced_pair(h, k):
    g = gcd(h, k)
    if g == 0:
        return h, k
    h, k = h // g, k // g
    return (-h, -k) if k < 0 else (h, k)


def agreement_digits(c1, c2):
    """Exact test of how many digits two convergents (h, k) share."""
    (h1, k1), (h2, k2) = c1, c2
    num, den = abs(h1 * k2 - h2 * k1), abs(k1 * k2)
    if num == 0:
        return float("inf")
    return math.log10(den) - math.log10(num)    # math.log handles huge ints


class PCFEvaluator:
    def __init__(self, Da, Db, precision=50, guard=10, first_checkpoint=32,
                 max_depth=1024, fp_len=20, lim_range=(1e-6, 1e6), alg_height=1000):
        self.Da, self.Db, self.P, self.guard = Da, Db, precision, guard
        cps, c = [], first_checkpoint
        while c <= max_depth:
            cps.append(c)
            c *= 2
        self.checkpoints, self._cp_set = cps, set(cps)
        self.max_depth = cps[-1]
        self.fp_len, self.lim_range, self.alg_height = fp_len, lim_range, alg_height
        self._cache: Dict[Tuple[int, ...], PCFRecord] = {}
        self.n_unique = 0

    # ---- stage 1: exact evaluation (no fitness, no PSLQ) ----
    def evaluate(self, vector) -> PCFRecord:
        key = tuple(int(x) for x in vector)
        if key in self._cache:
            return self._cache[key]
        self.n_unique += 1
        t0 = time.perf_counter()
        a, b = split(key, self.Da, self.Db)
        rec = PCFRecord(vector=key, status=Status.NOT_CONVERGED)
        if not any(b):
            rec.status = Status.INVALID
        else:
            self._run(rec, a, b)
        rec.cost_s = time.perf_counter() - t0
        self._cache[key] = rec
        return rec

    def _run(self, rec, a, b):
        fp, prev = [], None
        for n, h, k, bn in iter_hk(a, b):
            if n >= 1 and bn == 0:
                rec.status = Status.TERMINATING
                break
            if n <= self.fp_len:
                fp.append(reduced_pair(h, k))
            if n in self._cp_set:
                if k == 0:
                    rec.status = Status.DEGENERATE
                    break
                _, k_red = reduced_pair(h, k)
                rec.log_k[n] = math.log(abs(k))
                rec.log_qtilde[n] = math.log(k_red) if k_red > 1 else 0.0
                if prev is not None:
                    rec.agreement_digits = agreement_digits(prev, (h, k))
                    rec.depth_used = n
                    if rec.agreement_digits >= self.P:
                        rec.status = Status.CONVERGED
                        with mp.workdps(self.P + self.guard):
                            rec.limit = mp.mpf(h) / mp.mpf(k)
                        break
                prev = (h, k)
            if n >= self.max_depth:
                break
        rec.fingerprint = tuple(fp)

    # ---- stage 2: cheap filters ----
    def screen(self, rec: PCFRecord) -> PCFRecord:
        if rec.status is not Status.CONVERGED:
            return rec
        L, (lo, hi) = rec.limit, self.lim_range
        if not (lo < abs(L) < hi):
            rec.limit_class = "OUT_OF_RANGE"
            return rec
        with mp.workdps(self.P + self.guard):
            rel = mp.pslq([mp.mpf(1), L, L * L], tol=mp.mpf(10) ** -(self.P - self.guard),
                          maxcoeff=self.alg_height, maxsteps=10_000)
        rec.limit_class = "ALGEBRAIC_LE2" if rel else "CANDIDATE"   # rational or quadratic
        return rec

    # ---- stage 3: PSLQ against the library: r*L*C + s*L - p*C - q = 0 ----
    def identify(self, rec: PCFRecord, library=DEFAULT_LIBRARY, height=50) -> List[Relation]:
        if rec.status is not Status.CONVERGED or rec.limit_class != "CANDIDATE":
            return []
        out, L = [], rec.limit
        with mp.workdps(self.P + self.guard):
            for name, make in library.items():
                C = make()
                rel = mp.pslq([L * C, L, C, mp.mpf(1)], tol=mp.mpf(10) ** -(self.P - self.guard),
                              maxcoeff=height, maxsteps=10_000)
                if rel is None:
                    continue
                r, s, p, q = rel[0], rel[1], -rel[2], -rel[3]
                if (r == 0 and s == 0) or p * s - q * r == 0:
                    continue
                out.append(Relation(name, p, q, r, s, max(abs(x) for x in rel)))
        return out

    # ---- stage 4: independent re-check at higher precision and depth ----
    def verify(self, rec: PCFRecord, rel: Relation, library=DEFAULT_LIBRARY) -> bool:
        hi = PCFEvaluator(self.Da, self.Db, precision=2 * self.P, guard=self.guard,
                          first_checkpoint=self.checkpoints[0], max_depth=2 * self.max_depth)
        r2 = hi.evaluate(rec.vector)
        if r2.status is not Status.CONVERGED:
            return False
        with mp.workdps(hi.P + hi.guard):
            C, L = library[rel.constant](), r2.limit
            resid = abs(rel.r * L * C + rel.s * L - rel.p * C - rel.q)
            return resid < mp.mpf(10) ** -(hi.P - hi.guard)


def _selftest():
    ev = PCFEvaluator(Da=2, Db=2)
    with mp.workdps(60):
        target = 1 + 4 / mp.pi                      # Brouncker: a(n)=2, b(n)=(2n-1)^2
        bro = ev.evaluate([2, 0, 0, 1, -4, 4])
        assert bro.status is Status.NOT_CONVERGED   # slow class, by design
        assert bro.agreement_digits < 10
        pts = {n: (h, k) for n, h, k, _ in itertools.islice(iter_hk([2, 0, 0], [1, -4, 4]), 2001)
               if n in (500, 2000)}
        err = lambda n: abs(mp.mpf(pts[n][0]) / mp.mpf(pts[n][1]) - target)
        assert err(2000) < err(500)                 # approaches 1 + 4/pi...
        assert err(2000) > mp.mpf(10) ** -10        # ...but slowly
    v = [[2, 0, 0, 1, 0, 0], [2, 2, 0, 0, 1, 1], [2, 4, 0, -1, 0, 4]]
    assert len({ev.evaluate(x).fingerprint for x in v}) == 1       # same inflation class
    rec = ev.screen(ev.evaluate([1, 1, 0, 1, 1, 0]))               # e - 1
    assert any(r.constant == "e" for r in ev.identify(rec))
    seq = list(itertools.islice(iter_hk([2, 2, 0], [0, 1, 1]), 12))  # determinant identity
    prod = 1
    for (_, h0, k0, _), (n, h1, k1, bn) in zip(seq, seq[1:]):
        prod *= bn
        assert h1 * k0 - h0 * k1 == (-1) ** (n - 1) * prod
    mul = lambda p, q: [sum(p[i] * q[n - i] for i in range(len(p)) if 0 <= n - i < len(q))
                        for n in range(len(p) + len(q) - 1)]
    b = reduce(mul, [[4], [0, 1], [0, 1], [1, 2], [1, 2], [-4, 5], [6, 5]])
    chal = PCFEvaluator(Da=3, Db=6).evaluate([-42, -301, -484, -220] + b)
    with mp.workdps(60):
        assert chal.status is Status.CONVERGED
        assert abs(chal.limit - 6 / (3 - mp.pi)) < mp.mpf(10) ** -40
    print("selftest passed")


if __name__ == "__main__":
    _selftest()