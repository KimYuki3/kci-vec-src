"""kci_vec.llamaindex — KCI-Vec as a LlamaIndex vector store.

    from llama_index.core import VectorStoreIndex, StorageContext
    from kci_vec.llamaindex import KciVecVectorStore

    store = KciVecVectorStore()                                    # KciVecVectorStore(key="a passphrase"): encrypted when saved
    index = VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store), embed_model=embed_model)
    index.as_retriever(similarity_top_k=3).retrieve("something to drink")
    store.persist("my_store")                                      # a folder
    store = KciVecVectorStore.from_persist_path("my_store")        # then VectorStoreIndex.from_vector_store(store, embed_model=...)

Needs the package llama-index-core. Everything stays in this process: LlamaIndex makes the vectors with your
embed_model, this store keeps them with the texts and the metadata (a kci_vec.text.TextIndex made with
dense="vectors") and answers the nearest by cosine, larger = nearer.

- metadata values: strings, numbers, True / False, None (what LlamaIndex calls flat metadata).
- filters: MetadataFilters with ==, !=, >, >=, <, <=, in, nin, any, all, contains, text_match (as contains: the
  letters as written), is_empty, joined by and / or / not. text_match_insensitive is refused.
- query modes: the default one (the nearest by the embedding) and "mmr" (answers that are not all alike) are
  answered by every store. A store made with KciVecVectorStore(words=True) also keeps the words of the texts and
  answers "hybrid" (embedding and words together) and "text_search" / "sparse" (words only). The other modes are
  refused by name.
- "mmr": of the nearest candidates, similarity_top_k are chosen one by one, near the question and unlike those
  already chosen. mmr_threshold (0 to 1, default 0.5; 1 = the plain order), mmr_prefetch_factor (default 4:
  4 x similarity_top_k candidates) or mmr_prefetch_k come through vector_store_kwargs. The scores are the
  similarities to the question (not the MMR values), in the order chosen.
- words=True: "hybrid" merges the two orders, alpha (0 to 1, default 0.5) the weight of the embedding (1 = the
  embedding only, 0 = the words only); the scores are then those of the merge, not similarities. The words are
  matched as written (BM25; nothing is downloaded). lang ("ja", the default, or "en") is the language the word
  side is set up for. A store made without words=True refuses these modes and says how to make one.
- persist() writes a folder, not one file, and not through fsspec.
"""
try:
    from llama_index.core.bridge.pydantic import PrivateAttr
    from llama_index.core.schema import MetadataMode
    from llama_index.core.vector_stores.types import (BasePydanticVectorStore, FilterCondition, FilterOperator, MetadataFilters,
                                                      VectorStoreQueryMode, VectorStoreQueryResult)
    from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict
except ImportError as e:                                    # said once, with what to do
    raise ImportError("kci_vec.llamaindex needs the package llama-index-core: pip install llama-index-core") from e
import ctypes as C
import threading

import numpy as np

from .text import TextIndex, Vectors
from .where import matcher

_CMP = {FilterOperator.GT: "$gt", FilterOperator.GTE: "$gte", FilterOperator.LT: "$lt", FilterOperator.LTE: "$lte", FilterOperator.NE: "$ne",
        FilterOperator.IN: "$in", FilterOperator.NIN: "$nin", FilterOperator.ANY: "$in", FilterOperator.CONTAINS: "$contains",
        FilterOperator.TEXT_MATCH: "$contains"}


def _where(filters):
    """MetadataFilters -> a condition for kci_vec.where (None when there is nothing to ask)"""
    if filters is None: return None
    parts = []
    for f in filters.filters:
        if isinstance(f, MetadataFilters):
            c = _where(f)
            if c is not None: parts.append(c)
            continue
        op = f.operator
        if op == FilterOperator.EQ: parts.append({f.key: f.value})
        elif op == FilterOperator.IS_EMPTY: parts.append({f.key: {"$exists": False}})
        elif op == FilterOperator.ALL:
            if not isinstance(f.value, list) or not f.value: raise ValueError(f"filter on {f.key!r}: 'all' needs a list of values")
            parts.append({"$and": [{f.key: v} for v in f.value]})
        elif op in _CMP: parts.append({f.key: {_CMP[op]: f.value}})
        else: raise ValueError(f"filter on {f.key!r}: the operator {getattr(op, 'value', op)!r} is not answered by this store")
    if not parts: return None
    cond = filters.condition or FilterCondition.AND
    if cond == FilterCondition.OR: return {"$or": parts} if len(parts) > 1 else parts[0]
    both = {"$and": parts} if len(parts) > 1 else parts[0]
    return {"$not": both} if cond == FilterCondition.NOT else both


class KciVecVectorStore(BasePydanticVectorStore):
    """A LlamaIndex vector store kept by KCI-Vec. See the module text."""
    stores_text: bool = True
    is_embedding_query: bool = True
    _index: object = PrivateAttr()
    _key: object = PrivateAttr()
    _rowmap: object = PrivateAttr(default=None)             # (engine, its count, {row id -> place}) for _vectors
    _words: object = PrivateAttr(default=False)
    _lang: object = PrivateAttr(default="ja")
    _lock: object = PrivateAttr(default=None)               # one search at a time while the weight of the merge is set

    def __init__(self, key=None, index=None, words=False, lang="ja", **kwargs):
        super().__init__(**kwargs)
        self._key = key; self._lock = threading.Lock()
        if index is not None: words, lang = index.mode == "hybrid", index.lang
        self._words = bool(words); self._lang = lang
        self._index = index if index is not None else self._new()

    def _new(self):
        if not self._words: return TextIndex(mode="dense", dense="vectors", verbose=False)
        return TextIndex(self._lang, mode="hybrid", dense="vectors", sparse="bm25", verbose=False)

    def _search(self, text, q, k, ids, w):
        """w: the weight of the embedding in the merge (1 = it alone, 0 = the words alone)"""
        ix = self._index
        if not self._words: return ix.search(vector=q, k=k, filter=ids)
        with self._lock:
            was = ix.w_dense; ix.w_dense = float(w)
            try: return ix.search(text or "", vector=q, k=k, filter=ids)
            finally: ix.w_dense = was

    @classmethod
    def class_name(cls): return "KciVecVectorStore"

    @property
    def client(self): return self._index                    # the kci_vec.text.TextIndex underneath

    def __len__(self): return len(self._index)

    # an empty store is still a store: StorageContext.from_defaults(vector_store=store) takes "store or its own", and an
    # empty one (len 0) counted as none, so LlamaIndex quietly used its own store instead
    def __bool__(self): return True

    # ---- adding
    def add(self, nodes, **kwargs):
        nodes = list(nodes)
        if not nodes: return []
        last = {n.node_id: j for j, n in enumerate(nodes)}  # a node given twice in one call: the last one stays
        nodes = [nodes[j] for j in sorted(last.values())]
        vecs, texts, fields = [], [], []
        for n in nodes:
            e = n.embedding
            if e is None: raise ValueError(f"add: node {n.node_id!r} has no embedding (LlamaIndex makes it with the embed_model before it calls the store)")
            vecs.append(e); texts.append(n.get_content(metadata_mode=MetadataMode.NONE) or "")
            fields.append(node_to_metadata_dict(n, remove_text=True, flat_metadata=True))
        try: mat = np.asarray(vecs, dtype=np.float32)
        except ValueError as e: raise ValueError("add: the embeddings are not all of one length") from e
        self._index.add(texts, ids=[n.node_id for n in nodes], vectors=mat, fields=fields, replace=True)
        return [n.node_id for n in nodes]

    # ---- reading and taking out
    def _ids(self, node_ids=None, filters=None, doc_ids=None):
        """the ids that pass, or None when nothing narrows"""
        ix = self._index; out = None
        if node_ids is not None: out = [i for i in dict.fromkeys(node_ids) if i in ix._num]
        cond = _where(filters)
        if doc_ids is not None:
            d = {"ref_doc_id": {"$in": list(doc_ids)}}; cond = d if cond is None else {"$and": [cond, d]}
        if cond is not None and len(ix):
            try: got = set(ix._name[int(x)] for x in ix._where(None, cond))
            except ValueError:                              # a field no node has (ref_doc_id of nodes without a source): asked of every record
                ok = matcher(cond); got = set(nm for d, nm in ix._name.items() if ok(ix.fields.get(d, {})))
            out = [i for i in (out if out is not None else ix.ids()) if i in got]
        return out

    def _node(self, id):
        text, fields = self._index.get(id)
        node = metadata_dict_to_node(dict(fields), text=text or "")
        return node

    def get_nodes(self, node_ids=None, filters=None):
        if not len(self._index): return []
        ids = self._ids(node_ids, filters)
        return [self._node(i) for i in (ids if ids is not None else self._index.ids())]

    def delete(self, ref_doc_id, **delete_kwargs):
        """Remove every node that came from the document ref_doc_id."""
        if not len(self._index): return
        for i in self._ids(doc_ids=[ref_doc_id]) or []: self._index.delete(i)

    def delete_nodes(self, node_ids=None, filters=None, **delete_kwargs):
        if node_ids is None and filters is None: raise ValueError("delete_nodes: give node_ids or filters (clear() removes everything)")
        if not len(self._index): return
        for i in self._ids(node_ids, filters) or []: self._index.delete(i)

    def clear(self):
        self._index = self._new()

    # ---- searching
    def _vectors(self, ids):
        """the stored vectors of these node ids, one row each, length 1 (the store answers by cosine)"""
        ix = self._index; v = ix.vec; lib = v.lib
        if not hasattr(lib, "kci_vec_row_id") or not hasattr(lib, "kci_vec_get_float"):
            raise RuntimeError("the mode 'mmr' needs a libkci_vec that gives stored vectors back; rebuild it from the current kci_vec.c")
        f32p = C.POINTER(C.c_float)
        lib.kci_vec_row_id.restype = C.c_uint64; lib.kci_vec_row_id.argtypes = [C.c_void_p, C.c_uint32]
        lib.kci_vec_get_float.restype = C.c_int; lib.kci_vec_get_float.argtypes = [C.c_void_p, C.c_uint32, f32p]
        rows = [ix._doc_rows[ix._num[i]][0] for i in ids]
        out = np.zeros((len(rows), v.dim), dtype=np.float32)
        for attempt in (0, 1):                               # the places move when the index is built again: read once more then
            m = self._rowmap; n = int(v.count)
            if attempt or m is None or m[0] is not v or m[1] != n:
                m = (v, n, {int(lib.kci_vec_row_id(v._v, i)): i for i in range(n)}); self._rowmap = m
            where = [m[2].get(int(r), -1) for r in rows]
            if all(w >= 0 and lib.kci_vec_row_id(v._v, w) == r for w, r in zip(where, rows)): break
        else: raise RuntimeError("the mode 'mmr': a stored vector was not found in the index")
        for j, w in enumerate(where):
            if lib.kci_vec_get_float(v._v, w, out[j].ctypes.data_as(f32p)) != 0: raise RuntimeError("the mode 'mmr': a stored vector could not be read")
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)

    def query(self, query, **kwargs):
        mode = query.mode; mmr = mode == VectorStoreQueryMode.MMR; w = 1.0
        M = VectorStoreQueryMode; said = getattr(mode, "value", mode)
        if mode in (M.HYBRID, M.TEXT_SEARCH, M.SPARSE):
            if not self._words:
                raise ValueError(f"query: the mode {said!r} needs the words of the texts: make the store with KciVecVectorStore(words=True) and add the nodes to it")
            if not isinstance(query.query_str, str) or not query.query_str.strip(): raise ValueError(f"query: the mode {said!r} needs query_str (the question as text)")
            w = 0.0
            if mode == M.HYBRID:
                w = 0.5 if query.alpha is None else float(query.alpha)
                if not 0.0 <= w <= 1.0: raise ValueError("query: alpha must be between 0 and 1")
        elif mode != M.DEFAULT and not mmr:
            raise ValueError(f"query: the mode {said!r} is not answered by this store ('default', 'mmr'; with words=True also 'hybrid', 'text_search', 'sparse')")
        if mmr:
            lam = kwargs.get("mmr_threshold"); lam = 0.5 if lam is None else float(lam)
            if not 0.0 <= lam <= 1.0: raise ValueError("query: mmr_threshold must be between 0 and 1")
            fac = kwargs.get("mmr_prefetch_factor"); fac = 4.0 if fac is None else float(fac); pk = kwargs.get("mmr_prefetch_k")
            if not fac >= 1.0 or (pk is not None and int(pk) < 1): raise ValueError("query: mmr_prefetch_factor must be 1 or more, mmr_prefetch_k 1 or more")
        if query.query_embedding is None and w > 0.0: raise ValueError("query: no query_embedding (LlamaIndex makes it with the embed_model)")
        ix = self._index; k = int(query.similarity_top_k)
        if not len(ix) or k <= 0: return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        ids = self._ids(query.node_ids or None, query.filters, query.doc_ids or None)   # a retriever sends node_ids=[] for "not given"
        if ids is not None and not ids: return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        if query.query_embedding is None:                   # the words alone: the embedding's side is not read, any direction does
            q = np.zeros(ix.vec.dim, dtype=np.float32); q[0] = 1.0
        else: q = np.asarray(query.query_embedding, dtype=np.float32).reshape(-1)
        if mmr:
            hits = self._search(query.query_str, q, max(k, int(pk) if pk is not None else int(np.ceil(k * fac))), ids, 1.0)
            if len(hits) > 1:
                m = self._vectors([h.id for h in hits]); near = m @ (q / max(float(np.linalg.norm(q)), 1e-30))
                chosen = [0]; rest = list(range(1, len(hits))); alike = m @ m[0]          # alike: the nearest chosen one, per candidate
                while rest and len(chosen) < k:
                    j = max(rest, key=lambda i: (lam * near[i] - (1.0 - lam) * alike[i], -i))
                    chosen.append(j); rest.remove(j); alike = np.maximum(alike, m @ m[j])
                hits = [hits[j] for j in chosen]
            hits = hits[:k]
        else:
            hits = self._search(query.query_str, q, k, ids, w)
        return VectorStoreQueryResult(nodes=[metadata_dict_to_node(dict(h.fields), text=h.text or "") for h in hits],
                                      similarities=[float(h.score) for h in hits], ids=[h.id for h in hits])

    # ---- keeping
    def persist(self, persist_path, fs=None):
        """Write the store into the folder persist_path (encrypted when the store was made with key=). An empty store
        writes nothing."""
        if fs is not None: raise ValueError("persist: this store writes a local folder (fs= is not used)")
        if len(self._index): self._index.save(persist_path, key=self._key)

    @classmethod
    def from_persist_path(cls, persist_path, key=None):
        """Open a saved store. key: the passphrase it was saved with (a wrong one is refused)."""
        ix = TextIndex.load(persist_path, key=key, verbose=False)
        if not isinstance(ix._dense_fn, Vectors) or ix.mode not in ("dense", "hybrid") or (len(ix) and not ix._name):
            raise RuntimeError(f"from_persist_path: {persist_path} was not saved by KciVecVectorStore")
        return cls(key=key, index=ix)
