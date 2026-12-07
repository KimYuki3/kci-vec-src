"""kci_vec.faiss — code written for faiss runs on kci-vec by changing the import.

    from kci_vec import faiss            # was: import faiss
    index = faiss.IndexFlatIP(384)
    index.add(vectors)                   # float32 [n, 384]
    D, I = index.search(queries, 10)     # scores and row numbers, [nq, 10] each, as faiss returns them

Every search returns the exact top k (the answer of faiss' flat indexes), whatever index type the code asks for:
IndexHNSWFlat and IndexIVFFlat are taken too, and answer like IndexFlat (their tuning settings are accepted and not
used). train() is accepted and does nothing.

What is here: IndexFlat / IndexFlatL2 / IndexFlatIP, IndexHNSWFlat, IndexIVFFlat, IndexIDMap / IndexIDMap2, the
functions add, add_with_ids (IndexIDMap, IndexIVFFlat), search, remove_ids (ids, IDSelectorBatch or IDSelectorRange),
reconstruct, reconstruct_n, reset, train, ntotal, d, is_trained, metric_type; normalize_L2, write_index, read_index,
omp_set_num_threads, METRIC_L2, METRIC_INNER_PRODUCT. Not here: range_search, compressed indexes (PQ, SQ),
GPU indexes; asking for them raises NotImplementedError or AttributeError.

As in faiss: L2 scores are squared distances (smaller = nearer), inner-product scores are larger = nearer; where fewer
than k rows exist, I is -1 and D is the largest float32 (L2) or its negative (inner product); a flat index numbers its
rows 0 .. ntotal - 1, and remove_ids renumbers the rows after the removed ones.
write_index writes kci-vec's own file (.npz), which faiss cannot read and which read_index here reads back.
The vectors are kept once by this layer and once inside the index (about 2x the memory of faiss' flat index)."""
import numpy as np

from ._store import Rows

METRIC_INNER_PRODUCT = 0
METRIC_L2 = 1
_FMAX = float(np.finfo(np.float32).max)


def _metric(m):
    if m in (METRIC_L2, "l2", "L2"): return METRIC_L2
    if m in (METRIC_INNER_PRODUCT, "ip", "IP"): return METRIC_INNER_PRODUCT
    raise NotImplementedError(f"kci_vec.faiss: metric {m!r} (only METRIC_L2 and METRIC_INNER_PRODUCT)")


def _mat(x, d, what):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim == 1 and a.size == d: a = a[None, :]
    if a.ndim != 2 or a.shape[1] != d:
        raise ValueError(f"{what}: expected an array [n, {d}], got shape {tuple(np.shape(x))}")
    return a


class IDSelectorBatch:
    def __init__(self, ids, *rest):
        # faiss' Python form takes the array; the C form IDSelectorBatch(n, pointer) is not supported
        self.ids = set(int(i) for i in np.asarray(ids).reshape(-1))
    def is_member(self, i): return int(i) in self.ids


class IDSelectorRange:
    def __init__(self, imin, imax): self.imin, self.imax = int(imin), int(imax)
    def is_member(self, i): return self.imin <= int(i) < self.imax


class Index:
    """The flat index (exact search). The other index types below are this one under their faiss names."""
    _with_ids = False

    def __init__(self, d, metric=METRIC_L2):
        self.d = int(d)
        if self.d <= 0: raise ValueError("kci_vec.faiss: d must be > 0")
        self.metric_type = _metric(metric)
        self._rows = Rows(self.d, "l2" if self.metric_type == METRIC_L2 else "ip")
        self._order = []          # inner numbers in the order faiss numbers the rows (flat) ...
        self._ext = {}            # ... or inner number -> the caller's id (with ids)
        self._pos = None          # inner number -> row number, made when a search needs it

    # ---- the faiss attributes
    @property
    def ntotal(self): return len(self._rows)
    is_trained = True
    verbose = False
    def train(self, x): _mat(x, self.d, "train")      # nothing to learn: every search is exact

    # ---- adding
    def add(self, x):
        x = _mat(x, self.d, "add")
        if self._with_ids:
            if isinstance(self, IndexIDMap):
                raise RuntimeError("add does not make sense with IndexIDMap, use add_with_ids")
            self._put(x, np.arange(self.ntotal, self.ntotal + len(x), dtype=np.int64))   # as faiss' IVF: ntotal, ntotal + 1, ...
            return
        self._order.extend(self._rows.put(x)); self._pos = None

    def add_with_ids(self, x, ids):
        if not self._with_ids:
            raise RuntimeError("add_with_ids not implemented for this type of index (wrap it: faiss.IndexIDMap(index))")
        x = _mat(x, self.d, "add_with_ids")
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if len(ids) != len(x): raise ValueError("add_with_ids: one id per vector")
        self._put(x, ids)

    def _put(self, x, ids):
        for i, e in zip(self._rows.put(x), ids.tolist()): self._ext[i] = e

    # ---- searching
    def search(self, x, k, D=None, I=None, params=None, **kw):
        x = _mat(x, self.d, "search"); k = int(k)
        if k <= 0: raise ValueError("search: k must be > 0")
        nq = len(x)
        Dout = np.full((nq, k), _FMAX if self.metric_type == METRIC_L2 else -_FMAX, dtype=np.float32)
        Iout = np.full((nq, k), -1, dtype=np.int64)
        hits = self._rows.search(x, k)
        name = self._name()
        for r, h in enumerate(hits):
            for c, (i, s) in enumerate(h):
                Iout[r, c] = name(i); Dout[r, c] = s
        if D is not None: D[...] = Dout
        if I is not None: I[...] = Iout
        return Dout, Iout

    def _name(self):
        if self._with_ids: return self._ext.__getitem__
        if self._pos is None: self._pos = {i: p for p, i in enumerate(self._order)}
        return self._pos.__getitem__

    def range_search(self, *a, **kw):
        raise NotImplementedError("kci_vec.faiss: range_search is not available; use search with a k large enough")

    # ---- reading back, removing
    def _inner_of(self, key):
        key = int(key)
        if self._with_ids:
            for i, e in self._ext.items():
                if e == key: return i
            raise RuntimeError(f"reconstruct: id {key} not found")
        if not 0 <= key < len(self._order): raise RuntimeError(f"reconstruct: key {key} out of range")
        return self._order[key]

    def reconstruct(self, key, x=None):
        v = self._rows.vec[self._inner_of(key)].copy()
        if x is not None: x[...] = v
        return v

    def reconstruct_n(self, i0=0, ni=None, x=None):
        if self._with_ids: raise RuntimeError("reconstruct_n: not for an index with ids of its own (use reconstruct)")
        ni = self.ntotal - int(i0) if ni is None else int(ni)
        out = np.stack([self._rows.vec[i] for i in self._order[int(i0):int(i0) + ni]]) if ni > 0 else np.zeros((0, self.d), np.float32)
        if x is not None: x[...] = out
        return out

    def remove_ids(self, sel):
        if not hasattr(sel, "is_member"): sel = IDSelectorBatch(sel)
        if self._with_ids:
            gone = [i for i, e in self._ext.items() if sel.is_member(e)]
            for i in gone: del self._ext[i]
        else:
            gone = [i for p, i in enumerate(self._order) if sel.is_member(p)]
            if gone:
                g = set(gone); self._order = [i for i in self._order if i not in g]; self._pos = None
        return self._rows.drop(gone)

    def reset(self):
        self._rows.clear(); self._order = []; self._ext = {}; self._pos = None

    def __len__(self): return self.ntotal

    # ---- the file (write_index / read_index)
    def _state(self):
        if self._with_ids:
            inner = list(self._ext.keys()); ext = np.array([self._ext[i] for i in inner], dtype=np.int64)
        else:
            inner = list(self._order); ext = np.zeros(0, dtype=np.int64)
        X = np.stack([self._rows.vec[i] for i in inner]) if inner else np.zeros((0, self.d), np.float32)
        return dict(kind=np.array(type(self).__name__), d=np.int64(self.d), metric=np.int64(self.metric_type), X=X, ids=ext)


class IndexFlat(Index):
    pass


class IndexFlatL2(Index):
    def __init__(self, d): super().__init__(d, METRIC_L2)


class IndexFlatIP(Index):
    def __init__(self, d): super().__init__(d, METRIC_INNER_PRODUCT)


class IndexHNSWFlat(Index):
    """Answers exactly, like IndexFlat; M and the hnsw settings are accepted and not used."""
    def __init__(self, d, M=32, metric=METRIC_L2):
        super().__init__(d, metric)
        self.hnsw = type("HNSW", (), {"efSearch": 16, "efConstruction": 40, "M": M})()


class IndexIVFFlat(Index):
    """Answers exactly, like IndexFlat; the quantizer, nlist and nprobe are accepted and not used. Takes add_with_ids
    as faiss' IVF indexes do."""
    _with_ids = True

    def __init__(self, quantizer, d, nlist=100, metric=METRIC_L2):
        super().__init__(d, metric)
        self.quantizer, self.nlist, self.nprobe = quantizer, int(nlist), 1


class IndexIDMap(Index):
    """Ids of your own (int64) for the rows of an empty index, as faiss.IndexIDMap(index)."""
    _with_ids = True

    def __init__(self, index):
        if not isinstance(index, Index): raise TypeError("IndexIDMap: give an index made by kci_vec.faiss")
        if index.ntotal: raise RuntimeError("IndexIDMap: the index must be empty")
        super().__init__(index.d, index.metric_type)
        self.index = index


IndexIDMap2 = IndexIDMap


def normalize_L2(x):
    """Scale each row of x (float32 [n, d], changed in place) to length 1, as faiss.normalize_L2."""
    if not (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous):
        raise TypeError("normalize_L2: x must be a C-contiguous float32 numpy array (it is changed in place)")
    a = x.reshape(len(x), -1) if x.ndim > 1 else x[None, :]
    n = np.linalg.norm(a, axis=1, keepdims=True); n[n == 0] = 1
    a /= n


def write_index(index, fname):
    """Write the index to fname (kci-vec's own .npz file: vectors, ids and the index type; not readable by faiss)."""
    if not isinstance(index, Index): raise TypeError("write_index: give an index made by kci_vec.faiss")
    with open(fname, "wb") as f: np.savez(f, **index._state())


def read_index(fname, *flags):
    """Read a file written by write_index."""
    with np.load(fname, allow_pickle=False) as z:
        kind, d, metric, X, ids = str(z["kind"]), int(z["d"]), int(z["metric"]), z["X"], z["ids"]
    cls = {c.__name__: c for c in (IndexFlat, IndexFlatL2, IndexFlatIP, IndexHNSWFlat, IndexIVFFlat, IndexIDMap)}.get(kind)
    if cls is None: raise RuntimeError(f"read_index: {fname} is not a kci_vec.faiss file")
    if cls is IndexIDMap: ix = IndexIDMap(Index(d, metric))
    elif cls is IndexIVFFlat: ix = IndexIVFFlat(None, d, metric=metric)
    elif cls in (IndexFlatL2, IndexFlatIP): ix = cls(d)
    else: ix = cls(d, metric=metric)
    if len(X):
        if ix._with_ids: ix._put(X, ids)
        else: ix.add(X)
    return ix


def omp_set_num_threads(n):
    """Accepted for compatibility; a batch of queries is searched on all cores."""


def omp_get_max_threads():
    import os
    return os.cpu_count() or 1
