"""The defaults favour the right answer: KciVec(dim) keeps the floats and re-ranks on them, and a small index is
answered by brute force, with a filter too.
Run: KCI_VEC_LIB=.../libkci_vec.so python test_defaults.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from kci_vec import KciVec

rng = np.random.default_rng(7)
def truth(X, Q, metric, k):
    out = []
    Xd = X.astype(np.float64)
    if metric == "cosine": Xd = Xd / np.linalg.norm(Xd, axis=1, keepdims=True)
    for q in Q.astype(np.float64):
        s = -(Xd @ q) if metric == "cosine" else ((Xd - q) ** 2).sum(1)
        out.append(np.argsort(s, kind="stable")[:k].tolist())
    return out
def ids(hits): return [i for i, _ in hits]
ok = True
def check(name, cond, extra=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name + (" " + extra if extra else "")); ok = ok and bool(cond)

N, D, K = 30000, 64, 20                       # random points in 64 dims: the graph misses some of the true top 20
X = rng.normal(size=(N, D)).astype(np.float32); Q = rng.normal(size=(200, D)).astype(np.float32)
for metric in ("cosine", "l2"):
    gt = truth(X, Q, metric, K)
    v = KciVec(dim=D, metric=metric)          # nothing else given
    v.add_many(np.arange(N, dtype=np.int64), X); v.build()
    check(f"{metric}: KciVec(dim) keeps the floats", v.rerank == 200 and v.lib.kci_vec_has_floats(v._v) == 1)
    got = [ids(v.search(q, k=K)) for q in Q]
    check(f"{metric}: a small index answers exactly (every query, in order)", got == gt,
          f"({sum(a == b for a, b in zip(got, gt))} of {len(Q)})")
    # the score is the metric's own: cosine, or squared distance
    q = Q[0]; i, s = v.search(q, k=1)[0]
    want = float(X[i] @ q / np.linalg.norm(X[i]) / np.linalg.norm(q)) if metric == "cosine" else float(((X[i] - q) ** 2).sum())
    check(f"{metric}: its score is the {metric} value", abs(s - want) <= 1e-3 * max(1.0, abs(want)), f"({s:.5f} vs {want:.5f})")
    # the index's own search is still there, and it is the one that misses
    g = [ids(v.search(q, k=K, method="graph")) for q in Q]
    rec_g = np.mean([len(set(a) & set(b)) for a, b in zip(g, gt)]) / K
    v.exact_cells = 0
    g0 = [ids(v.search(q, k=K)) for q in Q]
    check(f"{metric}: method='graph' and exact_cells=0 give the graph's answer", g == g0 and 0.9 < rec_g < 1.0, f"(recall {rec_g:.4f})")
    v.exact_cells = N * D - 1                 # one number too many: the graph
    check(f"{metric}: above exact_cells the graph answers", [ids(v.search(q, k=K)) for q in Q] == g)
    v.exact_cells = N * D
    check(f"{metric}: at exact_cells, exact", [ids(v.search(q, k=K)) for q in Q] == gt)
    # with a filter the small index is exact too: the true top-k among the ids that pass, also when the
    # filter leaves few (1 id in 500: the graph's filtered search may not find all of them); a set works as a callable does
    def truth_f(q, keep, k):
        idx = np.array([i for i in range(N) if keep(i)]); Xd = X[idx].astype(np.float64)
        if metric == "cosine": s = -((Xd / np.linalg.norm(Xd, axis=1, keepdims=True)) @ q.astype(np.float64))
        else: s = ((Xd - q.astype(np.float64)) ** 2).sum(1)
        return idx[np.argsort(s, kind="stable")[:k]].tolist()
    even = [ids(v.search(q, k=K, filter=lambda i: i % 2 == 0)) for q in Q[:60]]
    check(f"{metric}: with a filter the answer is exact", even == [truth_f(q, lambda i: i % 2 == 0, K) for q in Q[:60]])
    rare = [ids(v.search(q, k=K, filter=lambda i: i % 500 == 7)) for q in Q[:60]]
    check(f"{metric}: a filter that leaves 60 ids: exact", rare == [truth_f(q, lambda i: i % 500 == 7, K) for q in Q[:60]])
    allowed = {5, 17, 4242}
    check(f"{metric}: a set of 3 allowed ids gives those 3", sorted(ids(v.search(Q[1], k=K, filter=allowed))) == sorted(allowed))
    check(f"{metric}: nothing passes -> []", v.search(Q[1], k=K, filter=lambda i: False) == [])
    check(f"{metric}: method='graph' keeps the graph's filtered search", all(i % 2 == 0 for i, _ in v.search(Q[1], k=K, filter=lambda i: i % 2 == 0, method="graph")))
    dead = gt[2][0]; v.delete(dead)
    after = ids(v.search(Q[2], k=K))
    check(f"{metric}: a deleted id is gone, the rest is still exact", dead not in after and after[:K - 1] == gt[2][1:])

# rerank=0 is the small index: no floats, the int8 search as before, and no brute force (it would rank by int8)
v = KciVec(dim=D, rerank=0); v.add_many(np.arange(N, dtype=np.int64), X); v.build()
gt = truth(X, Q, "cosine", K)
r0 = np.mean([len(set(ids(v.search(q, k=K))) & set(b)) for q, b in zip(Q, gt)]) / K
check("rerank=0: no floats, the int8 search", v.lib.kci_vec_has_floats(v._v) == 0 and not v._small_exact() and 0.5 < r0 < 1.0, f"(recall {r0:.4f})")

# inner product keeps the index's search (and the default re-rank)
v = KciVec(dim=D, metric="ip"); v.add_many(np.arange(N, dtype=np.int64), X); v.build()
gi = [np.argsort(-(X @ q), kind="stable")[:K].tolist() for q in Q]
check("ip: a small index is answered by brute force, numpy's order", v._small_exact() and all(ids(v.search(q, k=K)) == g for q, g in zip(Q, gi)))

N2, D2 = 60000, 200                          # 12 M numbers
X2 = rng.normal(size=(N2, D2)).astype(np.float32); Q2 = rng.normal(size=(40, D2)).astype(np.float32)
v = KciVec(dim=D2); v.add_many(np.arange(N2, dtype=np.int64), X2); v.build()
g2 = truth(X2, Q2, "cosine", K)
check("12 M numbers: answered exactly by default", v._small_exact() and v.lib.kci_vec_exact_by_proof(v._v) == 1
      and [ids(v.search(q, k=K)) for q in Q2] == g2)
check("12 M numbers: method='graph' still gives the graph's answer", [ids(v.search(q, k=K, method="graph")) for q in Q2] != g2)
check("12 M numbers, no strong directions: build() made no short rows", v.exact_short_m == 0 and v.exact_short_share is not None
      and v.exact_short_share < 0.8, f"(share {v.exact_short_share})")
share = v.exact_short()                     # short rows first: the same answers
check("12 M numbers: exact_short() keeps the answers", 0.0 < share <= 1.0 and [ids(v.search(q, k=K)) for q in Q2] == g2, f"(share {share:.3f})")
import tempfile
p2 = os.path.join(tempfile.mkdtemp(), "s.kvec"); m2 = v.exact_short_m; v.save(p2, key=b"k")
w = KciVec.load(p2, key=b"k")
check("12 M numbers: save / load keeps the short rows", m2 == D2 // 4 and w.exact_short_m == m2
      and [ids(w.search(q, k=K)) for q in Q2] == g2, f"(m {m2}, loaded {w.exact_short_m})")
del w; os.remove(p2)
v.exact_short(-1)
check("12 M numbers: exact_short(-1) drops them", v.exact_short_m == 0)
v.exact_cells = 10_000_000
check("12 M numbers: exact_cells = 10 M gives the graph as before", not v._small_exact())
del v, X2
N3, D3 = 60000, 256
P3 = rng.normal(size=(32, D3)).astype(np.float32)
X3 = (rng.normal(size=(N3, 32)).astype(np.float32) @ P3 + 0.05 * rng.normal(size=(N3, D3)).astype(np.float32))
Q3 = (rng.normal(size=(40, 32)).astype(np.float32) @ P3 + 0.05 * rng.normal(size=(40, D3)).astype(np.float32))
for metric in ("cosine", "l2"):
    g3 = truth(X3, Q3, metric, K)
    v = KciVec(dim=D3, metric=metric); v.add_many(np.arange(N3, dtype=np.int64), X3); v.build()
    check(f"{metric}, few directions: build() made the short rows and the answers are exact", v.exact_short_m > 0
          and v.exact_short_share >= 0.8 and [ids(v.search(q, k=K)) for q in Q3] == g3, f"(share {v.exact_short_share:.3f}, m {v.exact_short_m})")
    v = KciVec(dim=D3, metric=metric); v.auto_exact_short = 0; v.add_many(np.arange(N3, dtype=np.int64), X3); v.build()
    check(f"{metric}, few directions: auto_exact_short = 0 makes none", v.exact_short_m == 0 and [ids(v.search(q, k=K)) for q in Q3] == g3)
    import tempfile
    p3 = os.path.join(tempfile.mkdtemp(), "n.kvec"); v.save(p3, key=b"k")
    w = KciVec.load(p3, key=b"k")
    check(f"{metric}, few directions: load() of a file without short rows makes them", w.exact_short_m > 0 and w.exact_short_share >= 0.8
          and [ids(w.search(q, k=K)) for q in Q3] == g3, f"(share {w.exact_short_share:.3f}, m {w.exact_short_m})")
    w = KciVec.load(p3, key=b"k", exact_short=0)
    check(f"{metric}, few directions: load(exact_short=0) leaves the index as the file has it", w.exact_short_m == 0
          and [ids(w.search(q, k=K)) for q in Q3] == g3)
    del w; os.remove(p3)
del v, X3
N4, D4 = 110000, 384
P4 = rng.normal(size=(48, D4)).astype(np.float32)
X4 = (rng.normal(size=(N4, 48)).astype(np.float32) @ P4 + 0.3 * rng.normal(size=(N4, D4)).astype(np.float32))
Q4 = (rng.normal(size=(30, 48)).astype(np.float32) @ P4 + 0.3 * rng.normal(size=(30, D4)).astype(np.float32))
g4 = truth(X4, Q4, "cosine", K)
v = KciVec(dim=D4); v.add_many(np.arange(N4, dtype=np.int64), X4); v.build()
check("42 M numbers: answered exactly by default", v.exact_cells is None and v._small_exact()
      and [ids(v.search(q, k=K)) for q in Q4] == g4, f"(short rows m {v.exact_short_m}, share {v.exact_short_share})")
check("42 M numbers: build() still calibrated the graph's width", v.calibrated_recall is not None, f"(ef {v.default_ef()})")
ge = [ids(v.search(q, k=K, ef=10)) for q in Q4]
check("42 M numbers: an ef given is answered by the graph", ge == [ids(v.search(q, k=K, ef=10, method='graph')) for q in Q4] and ge != g4)
v.exact_cells = 40_000_000
check("42 M numbers: exact_cells = 40 M gives the graph as before", not v._small_exact())
del v, X4

# a saved small index: load() finds the floats in the file and answers exactly too
import tempfile
v = KciVec(dim=D); v.add_many(np.arange(N, dtype=np.int64), X); v.build()
p = os.path.join(tempfile.mkdtemp(), "t.kvec"); v.save(p, key=b"k")
w = KciVec.load(p, key=b"k")
check("load: a small saved index answers exactly", [ids(w.search(q, k=K)) for q in Q] == gt)

print("ALL OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
