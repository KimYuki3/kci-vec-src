"""Indexes whose floats were turned into halves (half_floats) or cut to search-only (search_only): search_exact()
and search() with nothing given miss no row of the halves / floats. An index without floats (rerank=0) says
that its exact answer is not. Run: python test_half_exact.py"""
import sys, warnings
import numpy as np
import kci_vec

fails = 0
def check(name, ok, info=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + ("  " + info if info else ""))
    fails += 0 if ok else 1

rng = np.random.default_rng(7)
N, D, K = 6000, 64, 10
P = rng.normal(size=(8, D)).astype(np.float32)
X = (rng.normal(size=(N, 8)).astype(np.float32) @ P + 0.3 * rng.normal(size=(N, D)).astype(np.float32))
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = X[rng.choice(N, 40, replace=False)] + 0.05 * rng.normal(size=(40, D)).astype(np.float32)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
H = X.astype(np.float16).astype(np.float64)                   # what the halves hold

def truth(R, q):
    s = R @ q.astype(np.float64); o = np.argsort(-s, kind="stable")[:K]; return s, s[o[-1]]

def all_in(res, s, kth, tol):
    return len(res) == K and all(s[i] >= kth - tol for i, _ in res)

# halves: every answer is among the true 10 of the halves (within float rounding of the 10th)
ix = kci_vec.KciVec(dim=D, rerank=200); ix.add_many(np.arange(N, dtype=np.int64), X); ix.build(); ix.half_floats()
for fn in ("search_exact", "search"):
    bad = 0
    for q in Q:
        s, kth = truth(H, q); bad += not all_in(getattr(ix, fn)(q, K), s, kth, 1e-5)
    check("half_floats: %s finds the true 10 of the halves" % fn, bad == 0, "%d of %d questions with a miss" % (bad, len(Q)))
ix.close()

# search-only (floats kept): search_exact answers, on the floats
ix = kci_vec.KciVec(dim=D, rerank=200); ix.add_many(np.arange(N, dtype=np.int64), X); ix.build(); ix.build_qg(); ix.search_only()
bad = 0
for q in Q:
    s, kth = truth(X.astype(np.float64), q); bad += not all_in(ix.search_exact(q, K), s, kth, 1e-6)
check("search_only: search_exact finds the true 10 (before: [])", bad == 0, "%d of %d" % (bad, len(Q)))
ix.close()

# no floats: search_exact still answers, and says once that it is not exact
ix = kci_vec.KciVec(dim=D, rerank=0); ix.add_many(np.arange(N, dtype=np.int64), X); ix.build()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r1 = ix.search_exact(Q[0], K); r2 = ix.search_exact(Q[1], K)
said = [x for x in w if "keeps no floats" in str(x.message)]
check("rerank=0: search_exact answers and warns once", len(r1) == K and len(r2) == K and len(said) == 1, "%d warnings" % len(said))
ix2 = kci_vec.KciVec(dim=D, rerank=0); ix2.add_many(np.arange(N, dtype=np.int64), X); ix2.build(); ix2.exact_cells_floats = 1000
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r1 = ix2.search(Q[0], K); r2 = ix2.search(Q[1], K)
said = [x for x in w if "keeps no floats" in str(x.message)]
check("rerank=0, through the graph: search() warns once", len(r1) == K and len(r2) == K and len(said) == 1, "%d warnings" % len(said))
ix2.close()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    Xd = X.astype(np.float64); err = 0.0; got = {"search": 0, "search_exact": 0}
    for q in Q:
        s, kth = truth(Xd, q)
        for fn in got:
            res = getattr(ix, fn)(q, K); got[fn] += sum(s[i] >= kth - 1e-6 for i, _ in res)
            err = max(err, max(abs(sc - s[i]) for i, sc in res))
rec = {f: got[f] / (len(Q) * K) for f in got}
check("rerank=0: scores are cosines", err < 0.01, "largest error %.4f" % err)
check("rerank=0: search() and search_exact() find >= 0.95 of the true 10", min(rec.values()) >= 0.95,
      "search %.4f, search_exact %.4f" % (rec["search"], rec["search_exact"]))
ix.close()

ix = kci_vec.KciVec(dim=D, rerank=0); ix.exact_cells = 0; ix.add_many(np.arange(N, dtype=np.int64), X)
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); ix.build()
check("rerank=0: build() calibrates", ix.calibrated_recall is not None and ix.default_ef() >= 200,
      "ef %d, recall %s" % (ix.default_ef(), ix.calibrated_recall))
ix.close()

# an empty index answers [] (no rows), not an error
ix = kci_vec.KciVec(dim=D, rerank=200)
check("empty index: [] (not an error)", ix.search_exact(Q[0], K) == [])
ix.close()

print("ALL OK" if fails == 0 else "%d FAILED" % fails)
sys.exit(1 if fails else 0)
