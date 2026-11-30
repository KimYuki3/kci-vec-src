"""score_exact(): a vector given from outside gets the score search_exact() gives its stored copy, so the two
copies tie (merging rows kept elsewhere, e.g. waiting to be indexed, with an answer of the index)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kci_vec import KciVec

fails = 0
def check(name, ok, note=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name, note)
    fails += 0 if ok else 1

rng = np.random.default_rng(11)
N, D = 3000, 40
for metric in ("cosine", "l2", "ip"):
    X = rng.standard_normal((N, D)).astype(np.float32) * (rng.uniform(0.8, 1.2, (N, 1)).astype(np.float32) if metric == "ip" else 1)
    v = KciVec(dim=D, metric=metric)
    v.add_many(np.arange(N, dtype=np.int64), X); v.build()
    bad = 0; tie = True
    for qi in range(20):
        q = X[qi * 97] + 0.05 * rng.standard_normal(D).astype(np.float32)
        r = v.search_exact(q, k=30)
        ids = np.array([i for i, _ in r]); sc = np.array([s for _, s in r], dtype=np.float32)
        es = v.score_exact(q, X[ids])
        bad += int((es != sc).sum())
        own = v.score_exact(X[qi * 97], X[qi * 97][None, :])[0]
        top = v.search_exact(X[qi * 97], k=1)[0]
        tie = tie and top[0] == qi * 97 and np.float32(top[1]) == own
    check(f"{metric}: 20 questions x 30 rows, scored from outside = search_exact", bad == 0, f"({bad} differ)")
    check(f"{metric}: a row's copy from outside ties with the row itself", tie)
    nan = v.score_exact(X[0], np.full((1, D), np.nan, dtype=np.float32))
    check(f"{metric}: a vector with NaN gets NaN", bool(np.isnan(nan[0])))
print("ALL OK" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
