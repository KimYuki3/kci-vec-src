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
- query modes: the default one (the nearest by the embedding) is answered; the others ("mmr", "hybrid" ...) are
  refused by name.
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

    def __init__(self, key=None, index=None, **kwargs):
        super().__init__(**kwargs)
        self._key = key
        self._index = index if index is not None else TextIndex(mode="dense", dense="vectors", verbose=False)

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
        self._index = TextIndex(mode="dense", dense="vectors", verbose=False)

    # ---- searching
    def query(self, query, **kwargs):
        mode = query.mode
        if mode != VectorStoreQueryMode.DEFAULT:
            raise ValueError(f"query: the mode {getattr(mode, 'value', mode)!r} is not answered by this store (only the default mode is)")
        if query.query_embedding is None: raise ValueError("query: no query_embedding (LlamaIndex makes it with the embed_model)")
        ix = self._index; k = int(query.similarity_top_k)
        if not len(ix) or k <= 0: return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        ids = self._ids(query.node_ids or None, query.filters, query.doc_ids or None)   # a retriever sends node_ids=[] for "not given"
        if ids is not None and not ids: return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        q = np.asarray(query.query_embedding, dtype=np.float32).reshape(-1)
        hits = ix.search(vector=q, k=k, filter=ids)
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
        if not isinstance(ix._dense_fn, Vectors) or ix.mode != "dense" or (len(ix) and not ix._name):
            raise RuntimeError(f"from_persist_path: {persist_path} was not saved by KciVecVectorStore")
        return cls(key=key, index=ix)
