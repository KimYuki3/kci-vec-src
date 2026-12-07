"""The rows behind kci_vec.faiss and kci_vec.chroma: vectors kept by an inner number, changes gathered and put into a
KciVec just before the next search, and every search answered exactly (the KciVec default: no row missed).

faiss and Chroma let you add and delete at any time and search at once, where a KciVec wants add_many() + build()
before it searches. Here adds and deletes wait in a queue; the next search applies them (insert / delete on a built
index, a fresh build when there are many). The build is build(fast=True): the exact answer does not depend on it."""
import os, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from . import KciVec

_REBUILD_SHARE = 0.25          # more queued changes than this share of the rows: build again rather than insert one by one


class Rows:
    """Vectors under inner numbers (0, 1, 2, ... never reused), searched exactly. metric: "cosine", "l2" or "ip"."""

    def __init__(self, dim, metric):
        if metric not in ("cosine", "l2", "ip"): raise ValueError(f"metric must be 'cosine', 'l2' or 'ip', not {metric!r}")
        self.dim, self.metric = int(dim), metric
        self.vec = {}                  # inner number -> float32 vector (the copy faiss' reconstruct and Chroma's include need)
        self.next = 0
        self._kv = None; self._in = set()          # the KciVec and the numbers that are in it
        self._lock = threading.Lock()

    def __len__(self): return len(self.vec)

    def put(self, mat):
        """new rows; returns their inner numbers"""
        mat = np.ascontiguousarray(mat, dtype=np.float32)
        if mat.ndim == 1: mat = mat[None, :]
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise ValueError(f"the vectors must have {self.dim} numbers each, not shape {tuple(mat.shape)}")
        if not np.isfinite(mat).all(): raise ValueError("a vector holds NaN or an infinite number")
        ids = list(range(self.next, self.next + len(mat))); self.next += len(mat)
        for i, row in zip(ids, mat): self.vec[i] = row.copy()
        return ids

    def drop(self, ids):
        n = 0
        for i in ids:
            if self.vec.pop(i, None) is not None: n += 1
        return n

    def clear(self):
        self.vec.clear(); self._close()

    def _close(self):
        if self._kv is not None: self._kv.close()
        self._kv = None; self._in = set()

    def _sync(self):
        """put the queued changes into the KciVec (under the lock)"""
        live = self.vec.keys()
        if self._kv is not None and self._in == live: return
        add = [i for i in live if i not in self._in] if self._kv is not None else None
        gone = [i for i in self._in if i not in self.vec] if self._kv is not None else None
        if add is not None and len(add) + len(gone) <= _REBUILD_SHARE * max(len(self._in), 1):
            try:
                for i in gone: self._kv.delete(i); self._in.discard(i)
                for i in add: self._kv.insert(i, self.vec[i]); self._in.add(i)
                return
            except RuntimeError:
                pass                    # l2 / ip: a vector longer (or much shorter) than the index takes: build again
        self._close()
        if not self.vec: return
        ids = np.fromiter(self.vec.keys(), dtype=np.uint64, count=len(self.vec))
        kv = KciVec(self.dim, metric=self.metric)
        kv.add_many(ids, np.stack([self.vec[int(i)] for i in ids]))
        kv.build(fast=True)
        self._kv, self._in = kv, set(self.vec.keys())

    def search(self, queries, k, allowed=None):
        """exact top k for each row of queries: a list of [(inner number, score)], best first.
        Scores as KciVec gives them: cosine similarity, squared L2 distance, inner product.
        allowed: None, or the inner numbers that may be answered."""
        Q = np.ascontiguousarray(queries, dtype=np.float32)
        if Q.ndim == 1: Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] != self.dim:
            raise ValueError(f"the queries must have {self.dim} numbers each, not shape {tuple(Q.shape)}")
        with self._lock:
            self._sync()
            kv = self._kv
        if kv is None or k <= 0 or (allowed is not None and len(allowed) == 0): return [[] for _ in Q]
        k = min(int(k), len(self.vec))
        flt = None if allowed is None else np.fromiter(allowed, dtype=np.uint64, count=len(allowed))
        one = lambda q: kv.search(q, k=k, filter=flt)
        if len(Q) < 4: return [one(q) for q in Q]
        with ThreadPoolExecutor(max_workers=min(len(Q), os.cpu_count() or 1)) as ex:   # several threads may search one KciVec
            return list(ex.map(one, Q))
