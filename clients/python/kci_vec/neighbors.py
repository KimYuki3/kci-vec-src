"""kci_vec.neighbors — the nearest neighbours of every row of a matrix, in one call.

For what needs "who is close to whom" for all rows at once: clustering, UMAP / t-SNE, finding near-duplicates.

    import numpy as np
    from kci_vec.neighbors import knn_graph
    X = np.random.rand(10000, 64).astype(np.float32)
    indices, distances = knn_graph(X, k=15)            # [n, 15] each: row numbers of X, nearest first

With scikit-learn (pip install scikit-learn), as a step of a pipeline, where KNeighborsTransformer would go:

    from kci_vec.neighbors import KciVecTransformer
    from sklearn.manifold import Isomap
    from sklearn.pipeline import make_pipeline
    emb = make_pipeline(KciVecTransformer(n_neighbors=15, metric="euclidean"),
                        Isomap(n_neighbors=15, metric="precomputed")).fit_transform(X)

Distances: "cosine" = 1 - cosine, "euclidean" (also "l2"), "sqeuclidean" = the squared one. Smaller = nearer.
For inner product, or for ids of your own, use KciVec.knn_graph (it returns the index's scores)."""
import numpy as np

from . import KciVec

try:                                    # scikit-learn is optional: only KciVecTransformer needs it
    from sklearn.base import BaseEstimator, TransformerMixin
    _SKLEARN = True
except ImportError:                     # pragma: no cover
    class BaseEstimator: pass      # two different stand-ins: the same class twice as a base is a TypeError at import
    class TransformerMixin: pass
    _SKLEARN = False

_METRICS = {"cosine": "cosine", "euclidean": "l2", "l2": "l2", "sqeuclidean": "l2"}


def _matrix(X, what):
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError(f"{what}: X must be an array (n, dim), not {X.shape}")
    return X


def _metric(metric, what):
    if metric not in _METRICS:
        raise ValueError(f"{what}: metric must be one of {sorted(_METRICS)}, not {metric!r} "
                         "(inner product: KciVec(dim, metric='ip').knn_graph)")
    return _METRICS[metric]


def _dist(metric, scores):
    """the index's scores as distances, smaller = nearer"""
    if metric == "cosine":
        return np.maximum(1.0 - scores, 0.0).astype(np.float32)
    if metric == "sqeuclidean":
        return np.maximum(scores, 0.0).astype(np.float32)
    return np.sqrt(np.maximum(scores, 0.0)).astype(np.float32)


def _redo(X, Q, ind, dist, metric, first=0):
    """The distances of Q[i] to the rows X[ind[i]] computed again from the rows themselves in float64, and each line
    put in that order (columns from `first` on)."""
    l2 = metric != "cosine"
    for a in range(0, len(ind), 2048):
        idx = ind[a:a + 2048, first:]
        A = X[idx].astype(np.float64); q = Q[a:a + 2048].astype(np.float64)[:, None, :]
        if l2:
            d = ((A - q) ** 2).sum(axis=2)
            if metric != "sqeuclidean": d = np.sqrt(d)
        else:
            na = np.sqrt((A * A).sum(axis=2)); nq = np.sqrt((q * q).sum(axis=2))
            den = na * nq
            d = np.where(den > 0, 1.0 - (A * q).sum(axis=2) / np.where(den > 0, den, 1.0), dist[a:a + 2048, first:])   # a row of zeros: as the index said
            d = np.maximum(d, 0.0)
        o = np.argsort(d, axis=1, kind="stable")
        ind[a:a + 2048, first:] = np.take_along_axis(idx, o, axis=1)
        dist[a:a + 2048, first:] = np.take_along_axis(d, o, axis=1).astype(np.float32)


def _index(X, metric, M, efc, threads):
    v = KciVec(X.shape[1], M=M, efc=efc, rerank=200, metric=_METRICS[metric], dedup=True)
    try:
        v.add_many(np.arange(len(X), dtype=np.int64), X)
        v.build(threads=threads)
    except Exception:
        v.close()
        raise
    return v


def _graph(v, X, k, metric, exact, ef, threads, include_self):
    """(indices, distances) [n, k] in the order of the rows; with include_self the row itself is the first column"""
    n = len(X)
    kk = k - 1 if include_self else k
    ind = np.empty((n, k), dtype=np.int64); dist = np.empty((n, k), dtype=np.float32)
    if include_self:
        ind[:, 0] = np.arange(n); dist[:, 0] = 0.0
    if kk > 0:
        own, nb, sc = v.knn_graph(k=kk, exact=exact, ef=ef, threads=threads)
        if len(own) != n or (nb < 0).any():
            raise RuntimeError("knn_graph: the index did not answer for every row")
        ind[own, k - kk:] = nb; dist[own, k - kk:] = _dist(metric, sc)
        _redo(X, X, ind, dist, metric, first=k - kk)
    return ind, dist


def knn_graph(X, k=15, metric="cosine", exact=None, include_self=False, ef=None, threads=0, M=16, efc=200):
    """The k nearest rows of every row of X. Returns (indices, distances), int64 and float32 arrays [n, k]:
    indices[i] are the row numbers of the k rows nearest to row i, nearest first, distances[i] how far they are.
    metric: "cosine" (1 - cosine), "euclidean" / "l2", "sqeuclidean".
    exact: True = no neighbour is missed (the time grows with the square of the rows), False = through the graph,
    None (default) = exact while rows x rows x dim <= 20,000,000,000,000 (440,000 rows of 100 dims: minutes
    on 8 cores), else the graph at ef 3200, which misses a few (see KciVec.knn_graph).
    include_self=True: the row itself is the first of its k (distance 0), as scikit-learn, PyNNDescent's
    neighbor_graph and UMAP's precomputed_knn count them. Rows that are exact copies of each other are each other's
    nearest neighbours (distance 0). ef: the width of the graph search (None = 3200, or what a build calibrated when wider).
    threads: 0 = all cores. k must be below the number of rows (at most it, with include_self)."""
    X = _matrix(X, "knn_graph"); _metric(metric, "knn_graph")
    n = len(X)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"knn_graph: k must be a whole number, 1 or more, not {k!r}")
    if k > (n if include_self else n - 1):
        raise ValueError(f"knn_graph: k = {k} is more than the other rows there are ({n} rows)")
    v = _index(X, metric, M, efc, threads)
    try:
        return _graph(v, X, int(k), metric, exact, ef, threads, include_self)
    finally:
        v.close()


class KciVecTransformer(BaseEstimator, TransformerMixin):
    """The neighbours of every row as a sparse distance matrix, for scikit-learn estimators that take
    metric="precomputed" (Isomap, TSNE, DBSCAN, SpectralClustering ...): goes where
    sklearn.neighbors.KNeighborsTransformer(mode="distance") would. As there, each row holds n_neighbors + 1
    entries: fit_transform counts the row itself (distance 0) as the first.
    metric: "cosine", "euclidean" / "l2", "sqeuclidean". exact / ef / threads: as knn_graph.
    transform(X) on rows that were not fitted asks the index for each (the default search: no row is missed).
    Needs scikit-learn and scipy."""

    def __init__(self, n_neighbors=5, metric="euclidean", exact=None, ef=None, threads=0, M=16, efc=200):
        if not _SKLEARN:
            raise ImportError("KciVecTransformer needs scikit-learn (pip install scikit-learn); "
                              "kci_vec.neighbors.knn_graph works without it")
        self.n_neighbors = n_neighbors; self.metric = metric; self.exact = exact; self.ef = ef
        self.threads = threads; self.M = M; self.efc = efc

    def _check(self, X, what):
        X = _matrix(X, what); _metric(self.metric, what)
        if isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, (int, np.integer)) or self.n_neighbors < 1:
            raise ValueError(f"{what}: n_neighbors must be a whole number, 1 or more, not {self.n_neighbors!r}")
        return X

    def _csr(self, ind, dist, ncols):
        from scipy.sparse import csr_matrix
        n, k = ind.shape
        return csr_matrix((dist.ravel(), ind.ravel(), np.arange(0, n * k + 1, k)), shape=(n, ncols))

    def _fit(self, X):
        X = self._check(X, "KciVecTransformer.fit")
        if self.n_neighbors + 1 > len(X):
            raise ValueError(f"KciVecTransformer: n_neighbors = {self.n_neighbors} needs more than {len(X)} rows")
        old = getattr(self, "index_", None)
        if old is not None:
            old.close()
        self.index_ = _index(X, self.metric, self.M, self.efc, self.threads)
        self.n_samples_fit_ = len(X); self.n_features_in_ = X.shape[1]; self._fit_X = X     # the rows: distances are computed from them
        return X

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def fit_transform(self, X, y=None):
        X = self._fit(X)
        ind, dist = _graph(self.index_, X, self.n_neighbors + 1, self.metric, self.exact, self.ef, self.threads, True)
        return self._csr(ind, dist, len(X))

    def transform(self, X):
        if getattr(self, "index_", None) is None:
            raise RuntimeError("KciVecTransformer: fit first")
        X = self._check(X, "KciVecTransformer.transform")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"KciVecTransformer.transform: X has {X.shape[1]} columns, the fitted rows {self.n_features_in_}")
        ids, sc = self.index_.search_many(X, k=self.n_neighbors + 1)
        if (ids < 0).any():
            raise RuntimeError("KciVecTransformer.transform: the index returned fewer neighbours than asked")
        dist = _dist(self.metric, sc)
        _redo(self._fit_X, X, ids, dist, self.metric)
        return self._csr(ids, dist, self.n_samples_fit_)

    def __getstate__(self):             # the index is a C object: it is left out of a pickle / a clone; fit again
        d = dict(self.__dict__); d.pop("index_", None); d.pop("_fit_X", None)
        return d
