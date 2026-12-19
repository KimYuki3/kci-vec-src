"""build(graph=False): no graph, the same answers from search() with nothing else given, through insert / delete
/ forget / compact / save / load; what needs the graph is refused in words. python test_build_exact.py"""
import os, tempfile, warnings
import numpy as np
from kci_vec import KciVec
fails = 0
def check(what, ok, more=""):
    global fails; fails += not ok; print(("ok   " if ok else "FAIL ") + what, more)
def refused(what, fn, kind=Exception):
    try: fn()
    except kind as e: check(what, True, f"({type(e).__name__}: {str(e)[:70]})"); return
    check(what, False, "(not refused)")
rng = np.random.default_rng(5); K = 10
for metric, N, D in (("cosine", 90000, 256), ("l2", 20000, 64), ("ip", 20000, 64), ("cosine", 500, 16)):
    P = rng.normal(size=(24, D)); mk = lambda n: (rng.normal(size=(n, 24)) @ P + 0.3 * rng.normal(size=(n, D))).astype(np.float32)
    X = mk(N + 50); Q = mk(30); w = f"{metric} {N} x {D}: "
    def truth(keep, n):
        out = []; Z = X[:n].astype(np.float64); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True) if metric == "cosine" else Z
        for q in Q.astype(np.float64):
            s = ((Z - q) ** 2).sum(1) if metric == "l2" else -(Z @ q); s[~keep[:n]] = np.inf; out.append(np.argsort(s, kind="stable")[:K].tolist())
        return out
    ids = lambda v, **k: [[i for i, _ in v.search(q, k=K, **k)] for q in Q]
    v = KciVec(D, metric=metric); v.add_many(np.arange(N), X[:N]); s = v.build(graph=False); keep = np.ones(N + 50, bool)
    check(w + "the true 10 best", ids(v) == truth(keep, N), f"(build {s:.2f} s, short rows m {v.exact_short_m})")
    check(w + "is_built, not for the graph", v.is_built() and v._no_graph())
    check(w + "an ef given: still exact", ids(v, ef=10) == truth(keep, N))
    odd = np.arange(N + 50) % 2 == 1
    check(w + "with a filter", ids(v, filter=np.flatnonzero(odd[:N])) == truth(odd, N))
    check(w + "with a function as the filter", ids(v, filter=lambda i: i % 2 == 1) == truth(odd, N))
    refused(w + "method='graph' is refused", lambda: v.search(Q[0], method="graph"), RuntimeError)
    refused(w + "build_qg() is refused", lambda: v.build_qg()); refused(w + "calibrate() is refused", lambda: v.calibrate()); refused(w + "choose_method() is refused", lambda: v.choose_method())
    refused(w + "save_image() is refused", lambda: v.save_image(os.path.join(tempfile.gettempdir(), "x.img")))
    for i in range(50): v.insert(N + i, X[N + i])
    for i in range(0, N, 7): v.delete(i); keep[i] = False
    check(w + "after 50 inserts and the deletes", ids(v) == truth(keep, N + 50))
    v.forget(list(range(1, 40))); keep[1:40] = False
    check(w + "after forget", ids(v) == truth(keep, N + 50))
    p = os.path.join(tempfile.mkdtemp(), "a.kvec"); v.save(p, key="k"); r = KciVec.load(p, key="k")
    check(w + "save and load, encrypted", r._no_graph() and ids(r) == truth(keep, N + 50)); refused(w + "a wrong key is refused", lambda: KciVec.load(p, key="x"), RuntimeError)
    os.remove(p)
    if N <= 20000:
        a, b, c = v.knn_graph(k=3); check(w + "knn_graph() is exact", len(a) == keep.sum() and a[0] not in b[0])
        v.compact(); check(w + "after compact", ids(v) == truth(keep, N + 50) and v._no_graph())
        r.add(999999, Q[0])
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); h = r.search(Q[0], k=1)
        check(w + "add() and then search(): built again, without the graph", r._no_graph() and len(ws) == 1 and (metric == "ip" or h[0][0] == 999999))
        v.build(); check(w + "build() makes the graph", not v._no_graph() and len(v.search(Q[0], method="graph")) == K and ids(v) == truth(keep, N + 50))
        v.build(graph=False); check(w + "and back", v._no_graph() and ids(v) == truth(keep, N + 50))
v = KciVec(8, rerank=0); v.add_many(np.arange(20), rng.normal(size=(20, 8)).astype(np.float32)); refused("rerank=0 (no floats) is refused", lambda: v.build(graph=False), RuntimeError)
refused("fast and graph=False together are refused", lambda: v.build(fast=True, graph=False), ValueError)
print("ALL OK" if not fails else f"{fails} FAILED"); raise SystemExit(bool(fails))
