"""The nearest neighbours of every row: KciVec.knn_graph, kci_vec.neighbors.knn_graph, KciVecTransformer .
    KCI_VEC_LIB=/path/libkci_vec.so python clients/python/test_knn_graph.py
Checked against numpy brute force for cosine, l2 and ip; the scikit-learn part runs when scikit-learn is there
(compared with sklearn.neighbors.KNeighborsTransformer), and says so when it is not."""
import os, sys, pickle, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec import KciVec
from kci_vec.neighbors import knn_graph, KciVecTransformer

fails = 0
def check(cond, msg):
    global fails
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond: fails += 1

def raises(exc, fn, msg):
    try:
        fn()
    except exc:
        check(True, msg)
    except Exception as e:
        check(False, f"{msg} (raised {type(e).__name__}: {e})")
    else:
        check(False, msg + " (nothing raised)")

rng = np.random.default_rng(7)
def data(n, d, unit):
    c = rng.standard_normal((40, d)).astype(np.float32)
    X = c[rng.integers(0, 40, n)] + 0.7 * rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    if not unit:
        X *= rng.uniform(0.7, 1.3, (n, 1)).astype(np.float32)
    return np.ascontiguousarray(X)

def truth(X, metric):
    """scores [n, n] as the index gives them, the row itself made the worst"""
    Xd = X.astype(np.float64)
    if metric == "l2":
        s = ((Xd[:, None, :] - Xd[None, :, :]) ** 2).sum(-1); np.fill_diagonal(s, np.inf)
    else:
        s = Xd @ Xd.T; np.fill_diagonal(s, -np.inf)
    return s

def share(S, own, nb, k, metric, live=None):
    """the share of returned neighbours that are among the true k best by score (ties allowed)"""
    hit = 0
    for line, i in enumerate(own):
        row = S[i] if live is None else np.where(live, S[i], np.inf if metric == "l2" else -np.inf)
        kth = np.sort(row)[k - 1] if metric == "l2" else -np.sort(-row)[k - 1]
        got = row[nb[line]]
        hit += int((got <= kth + 1e-4).sum() if metric == "l2" else (got >= kth - 1e-4).sum())
    return hit / (len(own) * k)

# ---- KciVec.knn_graph ----
N, D, K = 1500, 32, 10
for metric in ("cosine", "l2", "ip"):
    X = data(N, D, metric == "cosine"); ids = np.arange(N, dtype=np.int64) * 10 + 5
    S = truth(X, metric)
    v = KciVec(D, metric=metric, rerank=400 if metric == "ip" else 200)
    v.add_many(ids, X); v.build()
    own, nb, sc = v.knn_graph(k=K, exact=True)
    rows = (own - 5) // 10
    check(len(own) == N and sorted(own.tolist()) == ids.tolist(), f"{metric}: one line per id")
    check(not (nb == own[:, None]).any() and (nb >= 0).all(), f"{metric}: no id is its own neighbour")
    check(share(S, rows, (nb - 5) // 10, K, metric) == 1.0, f"{metric} exact: every neighbour is among the true {K}")
    ts = np.take_along_axis(S[rows], (nb - 5) // 10, axis=1)
    check(np.allclose(sc, ts, rtol=2e-4, atol=2e-4), f"{metric} exact: the scores are those of brute force")
    order = np.diff(sc, axis=1)
    check((order >= -1e-6).all() if metric == "l2" else (order <= 1e-6).all(), f"{metric} exact: best first")
    own2, nb2, sc2 = v.knn_graph(k=K)                       # small: the default is the exact answer
    check((own2 == own).all() and (nb2 == nb).all(), f"{metric}: the default on a small index is the exact answer")
    own3, nb3, sc3 = v.knn_graph(k=K, exact=False)
    r = share(S, (own3 - 5) // 10, (nb3 - 5) // 10, K, metric)
    check(r >= 0.97, f"{metric} graph: {r:.4f} of the true {K}")
    own4, nb4, _ = v.knn_graph(k=K, exact=False, ef=400, threads=1)
    check((own4 == own3).all() and share(S, (own4 - 5) // 10, (nb4 - 5) // 10, K, metric) >= r - 1e-9, f"{metric} graph: ef 400 on 1 thread")
    # deleted ids
    gone = ids[::25]
    for g in gone.tolist(): v.delete(g)
    live = np.ones(N, bool); live[::25] = False
    own5, nb5, _ = v.knn_graph(k=K, exact=True)
    check(len(own5) == N - len(gone) and not np.isin(own5, gone).any() and not np.isin(nb5, gone).any(), f"{metric}: deleted ids are gone from the lines")
    check(share(S, (own5 - 5) // 10, (nb5 - 5) // 10, K, metric, live) == 1.0, f"{metric} exact after delete: every neighbour is among the true {K}")
    if metric == "cosine":
        raises(ValueError, lambda: v.knn_graph(k=0), "k = 0 is refused")
        raises(ValueError, lambda: v.knn_graph(k=-1), "k = -1 is refused")
        raises(ValueError, lambda: v.knn_graph(k=2.5), "k = 2.5 is refused")
        raises(ValueError, lambda: v.knn_graph(k=K, ef=0), "ef = 0 is refused")
        raises(ValueError, lambda: v.knn_graph(k=K, ef=40000), "ef = 40000 is refused")
        v.close()
        raises(ValueError, lambda: v.knn_graph(k=K), "a closed index is refused")
    else:
        v.close()

# fewer ids than k: -1 and -inf / +inf
for metric in ("cosine", "l2"):
    X = data(4, 8, True); v = KciVec(8, metric=metric); v.add_many([1, 2, 3, 4], X); v.build()
    own, nb, sc = v.knn_graph(k=6)
    pad = np.inf if metric == "l2" else -np.inf
    check(nb.shape == (4, 6) and ((nb >= 0).sum(1) == 3).all() and (nb[:, 3:] == -1).all() and (sc[:, 3:] == pad).all(), f"{metric}: 4 ids, k 6: 3 neighbours, then -1 and {pad}")
    v.close()
e = KciVec(8); own, nb, sc = e.knn_graph(k=3)
check(own.shape == (0,) and nb.shape == (0, 3) and sc.shape == (0, 3), "an empty index gives no lines"); e.close()

# no floats: the graph answers, exact is refused
X = data(1000, 32, True); v = KciVec(32, rerank=0); v.add_many(np.arange(1000), X); v.build()
own, nb, _ = v.knn_graph(k=K)
r = share(truth(X, "cosine"), own, nb, K, "cosine")
check(r >= 0.85, f"no floats (rerank=0): the graph on the 1-byte rows, {r:.4f} of the true {K}")
raises(ValueError, lambda: v.knn_graph(k=K, exact=True), "no floats: exact=True is refused")
v.close()
# the lists only: the graph is not there
v = KciVec(32); v.add_many(np.arange(1000), X); v.build_lists(nlist=16)
raises(RuntimeError, lambda: v.knn_graph(k=K, exact=False), "lists only: exact=False is refused")
own, nb, _ = v.knn_graph(k=K, exact=True)
check(share(truth(X, "cosine"), own, nb, K, "cosine") == 1.0, "lists only: exact=True answers")
v.close()

# ---- kci_vec.neighbors.knn_graph ----
N = 1200
for metric in ("cosine", "euclidean", "sqeuclidean"):
    X = data(N, 24, metric == "cosine")
    S = truth(X, "cosine" if metric == "cosine" else "l2")
    Dm = 1 - S if metric == "cosine" else (np.sqrt(S) if metric == "euclidean" else S)
    np.fill_diagonal(Dm, np.inf)
    ti = np.argsort(Dm, axis=1)[:, :K]; td = np.take_along_axis(Dm, ti, axis=1)
    for exact in (True, False):
        ind, dist = knn_graph(X, k=K, metric=metric, exact=exact)
        ok = np.abs(dist - td).max() < 2e-3 if exact else (np.abs(dist - td) < 2e-3).mean() >= 0.97
        check(ind.shape == (N, K) and ind.dtype == np.int64 and dist.dtype == np.float32 and ok,
              f"neighbors.knn_graph {metric} exact={exact}: the distances of brute force")
        check(not (ind == np.arange(N)[:, None]).any() and (np.diff(dist, axis=1) >= -1e-6).all(), f"neighbors.knn_graph {metric} exact={exact}: no row itself, nearest first")
    ind, dist = knn_graph(X, k=K, metric=metric, include_self=True)
    check((ind[:, 0] == np.arange(N)).all() and (dist[:, 0] == 0).all() and np.abs(dist[:, 1:] - td[:, :K - 1]).max() < 2e-3,
          f"neighbors.knn_graph {metric} include_self: the row first, then its {K - 1} nearest")

# rows that are copies of each other: each other's nearest, distance 0
X = data(300, 16, True); X2 = np.concatenate([X, X[:50], X[:50]])
for exact in (True, False):
    ind, dist = knn_graph(X2, k=5, exact=exact)
    a = np.arange(50)
    twins = np.stack([np.sort(np.stack([a + 300, a + 350], 1), 1), np.sort(np.stack([a, a + 350], 1), 1), np.sort(np.stack([a, a + 300], 1), 1)])
    got = np.stack([np.sort(ind[a, :2], 1), np.sort(ind[a + 300, :2], 1), np.sort(ind[a + 350, :2], 1)])
    check(ind.shape == (400, 5) and (got == twins).all() and np.abs(dist[np.r_[a, a + 300, a + 350], :2]).max() < 1e-3,
          f"copies of a row (exact={exact}): the 2 copies are the 2 nearest, distance 0")
raises(ValueError, lambda: knn_graph(X, k=300), "k = the number of rows is refused")
raises(ValueError, lambda: knn_graph(X, k=0), "k = 0 is refused")
raises(ValueError, lambda: knn_graph(X, k=5, metric="manhattan"), "an unknown metric is refused")
raises(ValueError, lambda: knn_graph(X[0], k=5), "a single vector is refused")
check(knn_graph(X, k=300, include_self=True)[0].shape == (300, 300), "include_self: k = the number of rows")

# ---- scikit-learn ----
try:
    import sklearn
    from sklearn.base import clone
    from sklearn.neighbors import KNeighborsTransformer
    from sklearn.manifold import Isomap
    from sklearn.pipeline import make_pipeline
except ImportError:
    print("skip scikit-learn is not installed: KciVecTransformer not tested")
else:
    X = data(800, 20, False); Y = data(60, 20, False); k = 7
    for metric in ("euclidean", "cosine"):
        for exact in (True, False):
            ref = KNeighborsTransformer(n_neighbors=k, mode="distance", metric=metric, algorithm="brute")
            A = ref.fit_transform(X.astype(np.float64)); t = KciVecTransformer(n_neighbors=k, metric=metric, exact=exact)
            B = t.fit_transform(X)
            da = np.sort(A.toarray(), axis=1)[:, -k:]; db = np.sort(B.toarray(), axis=1)[:, -k:]
            check(B.shape == A.shape and B.nnz == A.nnz == 800 * (k + 1) and (np.abs(da - db) < 2e-3).mean() >= (1.0 if exact else 0.97),
                  f"KciVecTransformer {metric} exact={exact}: fit_transform as KNeighborsTransformer ({B.nnz} entries)")
            check((B.indices.reshape(800, k + 1)[:, 0] == np.arange(800)).all(), f"KciVecTransformer {metric} exact={exact}: each row's first entry is itself")
            A2 = ref.transform(Y.astype(np.float64)); B2 = t.transform(Y)
            da = np.sort(A2.toarray(), axis=1)[:, -(k + 1):]; db = np.sort(B2.toarray(), axis=1)[:, -(k + 1):]
            check(B2.shape == A2.shape == (60, 800) and np.abs(da - db).max() < 2e-3, f"KciVecTransformer {metric} exact={exact}: transform of new rows")
    t = KciVecTransformer(n_neighbors=k, metric="euclidean")
    c = clone(t); check(c.get_params() == t.get_params(), "KciVecTransformer: clone keeps the settings")
    t.fit(X); u = pickle.loads(pickle.dumps(t))
    raises(RuntimeError, lambda: u.transform(Y), "KciVecTransformer: a pickled copy has no index and says so")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emb = make_pipeline(KciVecTransformer(n_neighbors=10, metric="euclidean"), Isomap(n_neighbors=10, metric="precomputed")).fit_transform(X)
        ref = Isomap(n_neighbors=10).fit_transform(X.astype(np.float64))
    # the same neighbours give the same embedding, up to the sign of each axis
    same = min(np.abs(emb - ref * s).max() for s in (np.array([1, 1]), np.array([1, -1]), np.array([-1, 1]), np.array([-1, -1])))
    check(emb.shape == (800, 2) and same < 1e-2 * np.abs(ref).max(), f"Isomap on KciVecTransformer: the embedding of plain Isomap (largest difference {same:.2e})")
    raises(ValueError, lambda: KciVecTransformer(n_neighbors=800).fit(X), "KciVecTransformer: n_neighbors = the number of rows is refused")
    raises(ValueError, lambda: KciVecTransformer(metric="manhattan").fit(X), "KciVecTransformer: an unknown metric is refused")

rngL = np.random.default_rng(11)
for scale in (1.0, 1000.0, 1e-3):
    XL = (rngL.standard_normal((400, 32)) * scale).astype(np.float32)
    XL[1] = XL[0]; XL[7] = XL[0]; XL[300] = XL[299]
    D2 = ((XL.astype(np.float64)[:, None, :] - XL.astype(np.float64)[None, :, :]) ** 2).sum(-1); np.fill_diagonal(D2, np.inf)
    for metric in ("euclidean", "sqeuclidean", "cosine"):
        ind, dist = knn_graph(XL, k=5, metric=metric)
        if metric == "cosine":
            U = XL.astype(np.float64) / np.linalg.norm(XL.astype(np.float64), axis=1, keepdims=True); R = 1.0 - U @ U.T; np.fill_diagonal(R, np.inf)
        else:
            R = D2 if metric == "sqeuclidean" else np.sqrt(D2)
        want = np.sort(R, axis=1)[:, :5]
        tol = 1e-5 * max(float(want.max()), 1e-30) if metric != "cosine" else 2e-6
        check(dist[0, 0] <= (0.0 if metric != "cosine" else 1e-7) and dist[0, 1] <= (0.0 if metric != "cosine" else 1e-7) and set(ind[0, :2].tolist()) == {1, 7}
              and dist[299, 0] <= (0.0 if metric != "cosine" else 1e-7) and ind[299, 0] == 300,
              f"rows x {scale:g}, {metric}: identical rows are at distance 0 ({dist[0, 0]:.3g}, {dist[0, 1]:.3g})")
        check(np.abs(dist - want).max() <= tol and (np.diff(dist, axis=1) >= 0).all(),
              f"rows x {scale:g}, {metric}: the distances are the rows' own, nearest first (largest difference {np.abs(dist - want).max():.3g})")

print("test_knn_graph.py: %d FAILED" % fails if fails else "test_knn_graph.py: all OK")
sys.exit(1 if fails else 0)
