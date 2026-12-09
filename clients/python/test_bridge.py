"""bridge() and the searcher switches set_rerank_band / set_qg_slack / set_qg_stop through Python.
    python clients/python/test_bridge.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kci_vec import KciVec

fails = 0
def check(name, ok, note=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name, note)
    fails += 0 if ok else 1

def refused(f, *a):
    try:
        f(*a)
    except (ValueError, RuntimeError):
        return True
    return False

rng = np.random.default_rng(5)
N, D, K = 20000, 48, 20
C_ = rng.standard_normal((200, D)).astype(np.float32)
X = (C_[rng.integers(0, 200, N)] + 0.6 * rng.standard_normal((N, D))).astype(np.float32)
# questions of another kind than the rows: their own directions, mixed with a little of a row
W = rng.standard_normal((D, D)).astype(np.float32)
def ask(n):
    return (rng.standard_normal((n, D)).astype(np.float32) @ W * 0.5 + X[rng.integers(0, N, n)] * 0.4).astype(np.float32)
QL, QT = ask(4000), ask(200)

v = KciVec(dim=D)
v.add_many(np.arange(N, dtype=np.int64), X)
v.build()
truth = lambda Q: np.array([[i for i, _ in v.search_exact(q, k=K)] for q in Q], dtype=np.uint64)
AL, AT = truth(QL), truth(QT)

def recall(ef):
    hit = 0
    for q, a in zip(QT, AT):
        r = v.search(q, k=K, ef=ef, rerank_n=ef, method="graph")       # rerank_n: the walk is at least that wide
        hit += len(set(i for i, _ in r) & set(int(x) for x in a))
    return hit / (len(QT) * K)

v.build_qg(dims_per_code=2); v.set_qg_exact(True)
r0 = recall(K)
check("bridge: a negative width is refused", refused(v.bridge, QL, AL, K, -1))
check("bridge: answers of another length than the queries are refused", refused(v.bridge, QL, AL[:10]))
n = v.bridge(QL, AL, k=K, ef=0, per_node=0, passes=2)
check("bridge: edges were added at the default width", n > 0, f"({n})")
n2 = v.bridge(QL, AL, k=K, ef=6, per_node=0, passes=1)
check("bridge: a width below k is accepted", n2 >= 0, f"({n2})")
v.build_qg(dims_per_code=2); v.set_qg_exact(True)
r1 = recall(K)
check("bridge: recall at ef = k is not lower than before", r1 >= r0 - 0.005, f"({r0:.4f} -> {r1:.4f})")

check("set_rerank_band: 65 and -1 are refused", refused(v.set_rerank_band, 65) and refused(v.set_rerank_band, -1))
check("set_qg_slack: 0.2 and -0.1 are refused", refused(v.set_qg_slack, 0.2) and refused(v.set_qg_slack, -0.1))
check("set_qg_stop: 5000 and -1 are refused", refused(v.set_qg_stop, 5000) and refused(v.set_qg_stop, -1))
full = recall(2 * K)
v.set_rerank_band(8); rb = recall(2 * K)
check("set_rerank_band(8): recall within 0.02 of the full pass", rb >= full - 0.02, f"({full:.4f} -> {rb:.4f})")
r = v.search(QT[0], k=K, ef=2 * K, rerank_n=2 * K, method="graph")
check("set_rerank_band(8): k answers, best first", len(r) == K and all(r[i][1] >= r[i + 1][1] - 1e-6 for i in range(K - 1)))
v.set_rerank_band(0)
check("set_rerank_band(0): the full pass is back", recall(2 * K) == full)
v.set_qg_slack(0.01); rs = recall(2 * K)
check("set_qg_slack(0.01): recall not lower", rs >= full - 0.002, f"({full:.4f} -> {rs:.4f})")
v.set_qg_slack(0)
check("set_qg_slack(0): as before", recall(2 * K) == full)
narrow = recall(K)
v.set_qg_stop(K); rst = recall(2 * K)
r = v.search(QT[0], k=K, ef=2 * K, rerank_n=2 * K, method="graph")
check("set_qg_stop(k): k answers, recall between the walk at ef = k and the full walk", len(r) == K and narrow - 0.02 <= rst <= full + 0.002, f"({narrow:.4f} <= {rst:.4f} <= {full:.4f})")
v.set_qg_stop(2 * K)
check("set_qg_stop(n >= ef): no effect", recall(2 * K) == full)
v.set_qg_stop(0)
check("set_qg_stop(0): the full walk is back", recall(2 * K) == full)
print("ALL OK" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
