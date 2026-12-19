"""search(filter=...) with few ids allowed, and ids too large for a bitmap: the answer equals a scan made here
with numpy; ids in any order, twice, not in the index, as a set / list / array; the time does not grow with
the rows that are not allowed; insert() and then search(): the new row is found and the exact tables are kept.
Run: python test_few_ids.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec import KciVec
fails = 0
def check(ok, what):
    global fails; print(("ok   " if ok else "FAIL ") + what); fails += not ok
rng = np.random.default_rng(5); N, D = 30000, 64
X = rng.normal(size=(N, D)).astype(np.float32); Q = rng.normal(size=(30, D)).astype(np.float32)
U = X / np.linalg.norm(X, axis=1, keepdims=True)
for name, ids in (("row numbers", np.arange(N, dtype=np.uint64)), ("ids above 2**60", np.arange(N, dtype=np.uint64) * 10**9 + 2**60), ("ids far apart", np.arange(N, dtype=np.uint64) * 4000)):
    kv = KciVec(D, rerank=100); kv.add_many(ids, X); kv.build()
    for m in (1, 7, 300, 3000, 20000):
        bad = 0
        for j, q in enumerate(Q):
            rows = rng.choice(N, m, replace=False); allow = ids[rows]
            f = [allow, [int(i) for i in allow], set(int(i) for i in allow), np.concatenate([allow, allow[:3], ids[:0], np.array([ids[-1] + np.uint64(5)], np.uint64)])][j % 4]
            s = U[rows] @ (q / np.linalg.norm(q)); want = np.sort(s)[::-1][:10]; got = kv.search(q, k=10, filter=f)
            bad += len(got) != min(10, m) or not np.allclose([x[1] for x in got], want, atol=2e-6) or not {x[0] for x in got} <= {int(i) for i in allow}
        check(bad == 0, f"{name}, {m} allowed: the true answer for {len(Q)} questions ({bad} wrong)")
    check(kv.search(Q[0], filter=[]) == [] and kv.search(Q[0], filter=[int(ids[-1]) + 9]) == [], f"{name}: none allowed, or an id that is not there: no answer")
    allow = ids[rng.choice(N, 100, replace=False)]
    def med(fn): return float(np.median([(lambda t: (fn(q), time.perf_counter() - t)[1])(time.perf_counter()) for q in np.tile(Q, (3, 1))]))
    a, b = med(lambda q: kv.search(q, k=10, filter=allow)), med(lambda q: kv.search(q, k=10))
    check(a < b, f"{name}: 100 allowed {a * 1e3:.3f} ms, no filter {b * 1e3:.3f} ms")
kv = KciVec(D, rerank=100); kv.add_many(np.arange(N), X); kv.build(); kv.search(Q[0]); t0 = med(lambda q: kv.search(q)); ts = []; found = 0
for i in range(40):
    v = rng.normal(size=D).astype(np.float32); kv.insert(N + i, v); t = time.perf_counter(); g = kv.search(v); ts.append(time.perf_counter() - t); found += g[0][0] == N + i
check(found == 40, "insert(), then search(): the new row comes first, 40 of 40")
check(np.median(ts) < 4 * t0, f"... and takes {np.median(ts) * 1e3:.3f} ms (before any insert: {t0 * 1e3:.3f} ms)")
print("ALL OK" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
