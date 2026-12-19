"""The defaults favour the right answer: KciVec(dim) keeps the floats and re-ranks on them, and a small index is
answered by brute force, with a filter too.
Run: KCI_VEC_LIB=.../libkci_vec.so python test_defaults.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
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

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    v = KciVec(dim=D, rerank=0); v.add_many(np.arange(N, dtype=np.int64), X); v.build()
    gt = truth(X, Q, "cosine", K)
    r0 = np.mean([len(set(ids(v.search(q, k=K))) & set(b)) for q, b in zip(Q, gt)]) / K
    rg = np.mean([len(set(ids(v.search(q, k=K, method="graph", ef=100))) & set(b)) for q, b in zip(Q, gt)]) / K
check("rerank=0: no floats, every row scanned, not below the graph", v.lib.kci_vec_has_floats(v._v) == 0 and v._small_exact()
      and rg <= r0 < 1.0, f"(scan {r0:.4f}, graph ef 100 {rg:.4f})")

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
N3, D3 = 90000, 256
P3 = rng.normal(size=(32, D3)).astype(np.float32)
X3 = (rng.normal(size=(N3, 32)).astype(np.float32) @ P3 + 0.05 * rng.normal(size=(N3, D3)).astype(np.float32))
Q3 = (rng.normal(size=(40, 32)).astype(np.float32) @ P3 + 0.05 * rng.normal(size=(40, D3)).astype(np.float32))
for metric in ("cosine", "l2", "ip"):
    g3 = [np.argsort(-(X3 @ q), kind="stable")[:K].tolist() for q in Q3] if metric == "ip" else truth(X3, Q3, metric, K)
    v = KciVec(dim=D3, metric=metric); v.add_many(np.arange(N3, dtype=np.int64), X3); v.build()
    check(f"{metric}, few directions: build() made the short rows and the answers are exact", v.exact_short_m > 0
          and [ids(v.search(q, k=K)) for q in Q3] == g3, f"(share {v.exact_short_share:.3f}, m {v.exact_short_m})")
    v = KciVec(dim=D3, metric=metric); v.auto_exact_short = 0; v.add_many(np.arange(N3, dtype=np.int64), X3); v.build()
    check(f"{metric}, few directions: auto_exact_short = 0 makes none", v.exact_short_m == 0 and [ids(v.search(q, k=K)) for q in Q3] == g3)
    import tempfile
    p3 = os.path.join(tempfile.mkdtemp(), "n.kvec"); v.save(p3, key=b"k")
    w = KciVec.load(p3, key=b"k")
    check(f"{metric}, few directions: load() of a file without short rows makes them", w.exact_short_m > 0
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

Xb = rng.standard_normal((5000, 8)).astype(np.float32)
vb = KciVec(dim=8); vb.add_many(np.arange(5000), Xb); vb.build()
qb = rng.standard_normal(8).astype(np.float32)
Xbn = Xb.astype(np.float64) / np.linalg.norm(Xb.astype(np.float64), axis=1, keepdims=True); sb = Xbn @ qb.astype(np.float64)
def all_in_order(res): return sorted(ids(res)) == list(range(5000)) and all(sb[a] >= sb[c] - 1e-6 for a, c in zip(ids(res), ids(res)[1:]))
rb = vb.search(qb, k=5000); re_ = vb.search_exact(qb, k=5000)
check("k 5,000 of 5,000 rows: search() gives every row in order", all_in_order(rb), f"({len(rb)} rows)")
check("k 5,000 of 5,000 rows: search_exact() too", all_in_order(re_), f"({len(re_)} rows)")
vb.close()

for metric in ("cosine", "l2"):
    Xs = rng.standard_normal((1000, 16)).astype(np.float32); Ys = rng.standard_normal((300, 16)).astype(np.float32)
    qs = rng.standard_normal(16).astype(np.float32)
    v1 = KciVec(dim=16, metric=metric); v1.add_many(np.arange(1000), Xs)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r1 = v1.search(qs, k=K)
    check(f"{metric}: search() before build() builds, warns and answers exactly",
          ids(r1) == truth(Xs, qs[None, :], metric, K)[0] and any("built the index" in str(x.message) for x in wl), f"({len(r1)} rows)")
    v1.add_many(np.arange(1000, 1300), Ys)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); r2 = v1.search(qs, k=K)
    check(f"{metric}: add_many() after build(): the next search() builds again and finds the new rows too",
          ids(r2) == truth(np.vstack([Xs, Ys]), qs[None, :], metric, K)[0] and any("built the index" in str(x.message) for x in wl), f"({len(r2)} rows)")
    v1.close()

v1 = KciVec(dim=16); v1.add_many(np.arange(1000), rng.standard_normal((1000, 16)).astype(np.float32)); v1.build()
qs = rng.standard_normal(16).astype(np.float32)
def refused(f):
    try: f(); return False
    except ValueError: return True
for name, bad in (("15 numbers", qs[:15]), ("17 numbers", np.append(qs, 1.0)), ("a NaN", np.where(np.arange(16) == 3, np.nan, qs)),
                  ("an infinity", np.where(np.arange(16) == 3, np.inf, qs))):
    check(f"a query of {name} is refused by search() and search_exact()",
          refused(lambda: v1.search(bad, k=K)) and refused(lambda: v1.search_exact(bad, k=K)))
check("a (1, dim) query and a list are still taken", len(v1.search(qs[None, :], k=K)) == K and len(v1.search(qs.tolist(), k=K)) == K)
v1.close()
check("search() after close() is refused", refused(lambda: v1.search(qs, k=K)))

v1 = KciVec(dim=16); v1.add_many(np.arange(100), rng.standard_normal((100, 16)).astype(np.float32))
check("add() of 15 numbers on 16 dims is refused", refused(lambda: v1.add(500, np.ones(15, np.float32))))
try: v1.insert(501, np.ones(16, np.float32)); msg = ""
except RuntimeError as e: msg = str(e)
check("insert() before build() says to build first", "not built" in msg, f"({msg[:60]!r})")
v1.build()
check("insert() of 17 numbers on 16 dims is refused", refused(lambda: v1.insert(502, np.ones(17, np.float32))))
check("insert() of 16 numbers after build() works", v1.insert(503, np.ones(16, np.float32)) > 0)
v1.close()

import tempfile as _tf
v1 = KciVec(dim=16); v1.add_many(np.arange(300), rng.standard_normal((300, 16)).astype(np.float32)); v1.build()
dd = _tf.mkdtemp()
try: v1.save(os.path.join(dd, "no", "a.kv")); raised = False
except RuntimeError: raised = True
check("save() into a folder that does not exist raises", raised)
check("save() / load() with a str key", v1.save(os.path.join(dd, "s.kv"), key="pass") and
      KciVec.load(os.path.join(dd, "s.kv"), key=b"pass").search(np.ones(16, np.float32), k=1) == v1.search(np.ones(16, np.float32), k=1))
v1.save(os.path.join(dd, "plain.kv"))
try: KciVec.load(os.path.join(dd, "plain.kv"), key=b"pass"); refused_plain = False
except RuntimeError as e: refused_plain = "not encrypted" in str(e)
check("load() with a key refuses a file written without one", refused_plain)
try: KciVec.load(os.path.join(dd, "missing.kv"), key=b"pass"); said = ""
except RuntimeError as e: said = str(e)
check("load() of a missing file with a key says load failed (not 'not encrypted')", "not encrypted" not in said and "load failed" in said, f"({said[:50]!r})")
v1.close()

Xi = rng.standard_normal((50, 8)).astype(np.float32)
for name, f in (("add(-5)", lambda: KciVec(dim=8).add(-5, Xi[0])), ("add(2**64)", lambda: KciVec(dim=8).add(2 ** 64, Xi[0])),
                ("add(0.5)", lambda: KciVec(dim=8).add(0.5, Xi[0])), ("add_many with -7", lambda: KciVec(dim=8).add_many(np.arange(50) - 7, Xi)),
                ("add_many 49 ids for 50 rows", lambda: KciVec(dim=8).add_many(np.arange(49), Xi)),
                ("add_many 51 ids for 50 rows", lambda: KciVec(dim=8).add_many(np.arange(51), Xi)),
                ("add_many l2 rows longer than max_norm", lambda: KciVec(dim=8, metric="l2", max_norm=1.0).add_many(np.arange(50), Xi))):
    check(f"{name} is refused", refused(f))
v1 = KciVec(dim=8); big = np.arange(50, dtype=np.uint64); big[7] = 2 ** 64 - 1; v1.add_many(big, Xi); v1.add(60.0, Xi[8] * 2); v1.build()
check("ids up to 2**64 - 1 and a whole float id are kept as given",
      v1.search(Xi[7], k=1)[0][0] == 2 ** 64 - 1 and 60 in [i for i, _ in v1.search(Xi[8], k=2)])
v1.close()

v1 = KciVec(dim=8); v1.add_many(np.arange(50), Xi); v1.build()
for name, f in (("search(k=-1)", lambda: v1.search(Xi[0], k=-1)), ("search(k=2.7)", lambda: v1.search(Xi[0], k=2.7)),
                ("search_exact(k=-3)", lambda: v1.search_exact(Xi[0], k=-3)), ("search_many(k=-1)", lambda: v1.search_many(Xi[:2], k=-1)),
                ("search(k=True)", lambda: v1.search(Xi[0], k=True))):
    check(f"{name} is refused", refused(f))
check("k=0 gives [], k=3.0 and np.int64(3) give 3", v1.search(Xi[0], k=0) == [] and len(v1.search(Xi[0], k=3.0)) == 3
      and len(v1.search(Xi[0], k=np.int64(3))) == 3)
v1.close()
for name in ("build", "compact"):
    check(f"{name}() after close() is refused", refused(lambda: getattr(v1, name)()))
check("reserve() after close() is refused", refused(lambda: v1.reserve(10)))
for name, f in (("search", lambda: v1.search(Xi[0])), ("search_exact", lambda: v1.search_exact(Xi[0])), ("add", lambda: v1.add(99, Xi[0])),
                ("add_many", lambda: v1.add_many([98], Xi[:1])), ("insert", lambda: v1.insert(97, Xi[0])), ("delete", lambda: v1.delete(1)),
                ("save", lambda: v1.save(os.path.join(dd, "closed.kv")))):
    check(f"{name}() after close() is refused", refused(f))

v1 = KciVec(dim=8); v1.add_many(np.arange(50), Xi); v1.build()
mask = np.zeros(50, bool); mask[20:30] = True
for name, flt in (("a True / False mask", mask), ("[3.5]", [3.5]), ("{3.5}", {3.5}), ('["3"]', ["3"]), ("[-1, 3]", [-1, 3]), ("[2**64]", [2 ** 64])):
    check(f"filter={name} is refused", refused(lambda: v1.search(Xi[0], k=3, filter=flt)))
check("filter [3, 5] / {3, 5} / range / [3.0, 5.0] / np.flatnonzero(mask) give those ids",
      all(sorted(ids(v1.search(Xi[0], k=5, filter=f))) == [3, 5] for f in ([3, 5], {3, 5}, range(3, 6, 2), [3.0, 5.0]))
      and sorted(ids(v1.search(Xi[25], k=10, filter=np.flatnonzero(mask)))) == list(range(20, 30)))
big = set(range(0, 2_000_000, 2)); _t0 = time.perf_counter(); got = ids(v1.search(Xi[1], k=50, filter=big)); _dt = time.perf_counter() - _t0
check("a set of 1,000,000 ids: the even ids, at once", sorted(got) == list(range(0, 50, 2)) and _dt < 1.0, f"({_dt * 1e3:.0f} ms)")
from kci_vec.hybrid import BM25Index, hybrid_search
bm = BM25Index()
for i in range(50): bm.add(i, f"word{i % 7} common")
check("hybrid_search(filter=[0, 2]) keeps both sides to 0 and 2",
      sorted(h[0] for h in hybrid_search(v1, bm, Xi[30], "word3 common", k=5, filter=[0, 2])) == [0, 2])
v1.close()

import warnings
rgd = np.random.default_rng(5); Xd = rgd.standard_normal((300, 16)).astype(np.float32)
vd = KciVec(dim=16); vd.add_many(np.arange(200), Xd[:200]); vd.build(); vd.add_many(np.arange(200, 300), Xd[200:])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    d1 = vd.delete(7); d2 = vd.delete(250); d3 = vd.delete(7); d4 = vd.delete(10 ** 6)
    got = {i for i, _ in vd.search_exact(Xd[7], k=300)}
check("delete() after add_many() on a built index removes the row; again, or an absent id: False",
      (d1, d2, d3, d4) == (True, True, False, False) and 7 not in got and 250 not in got and len(got) == 298,
      f"({d1}, {d2}, {d3}, {d4}, {len(got)} rows)")
vd.close()

rgl = np.random.default_rng(6); Xl = rgl.standard_normal((20000, 64)).astype(np.float32)
Ql = (Xl[:40] + 0.3 * rgl.standard_normal((40, 64))).astype(np.float32)
vl = KciVec(dim=64, metric="l2", rerank=200); vl.add_many(np.arange(20000), Xl); vl.build_lists(); vl.exact_cells_floats = 100_000
Xl64 = Xl.astype(np.float64); miss_l = 0
for q in Ql:
    dl = ((Xl64 - q.astype(np.float64)) ** 2).sum(1); want = set(np.argsort(dl, kind="stable")[:10].tolist())
    miss_l += len(want - set(ids(vl.search(q, k=10))))
miss_p = sum(len(set(np.argsort(((Xl64 - q.astype(np.float64)) ** 2).sum(1), kind="stable")[:10].tolist())
                 - set(ids(vl.search(q, k=10, nprobe=1, method="lists")))) for q in Ql)
check("build_lists() + search(): no true row missed above exact_cells_floats; method='lists': the lists' own answer",
      miss_l == 0 and miss_p > 0, f"(missed {miss_l}, lists nprobe 1: {miss_p})")
vl2 = KciVec(dim=64, metric="l2", rerank=200); vl2.add_many(np.arange(20000), Xl); vl2.build_lists(nprobe=1); vl2.exact_cells_floats = 100_000
miss_n = sum(len(set(np.argsort(((Xl64 - q.astype(np.float64)) ** 2).sum(1), kind="stable")[:10].tolist())
                 - set(ids(vl2.search(q, k=10)))) for q in Ql)
check("build_lists(nprobe=1): search() then uses the lists", miss_n == miss_p, f"(missed {miss_n}, {miss_p} with method='lists')")
vl2.close(); vl.close()

Xz = np.random.default_rng(7).standard_normal((50, 8)).astype(np.float32); zres = {}
for mz in ("cosine", "l2", "ip"):
    vz = KciVec(dim=8, metric=mz); vz.add_many(np.arange(50), Xz); vz.build()
    try: zres[mz] = len(vz.search(np.zeros(8, np.float32), k=3))
    except ValueError as e: zres[mz] = "refused" if "all zeros" in str(e) else str(e)
    vz.close()
check("an all-zero query: cosine refuses it, l2 and ip answer", zres == {"cosine": "refused", "l2": 3, "ip": 3}, f"({zres})")

print("ALL OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
