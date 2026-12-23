"""sqlite_kcivec.llamaindex — sqlite-kcivec as a LlamaIndex vector store.

    from sqlite_kcivec.llamaindex import SQLiteKcivecVectorStore
    store = SQLiteKcivecVectorStore(db_file="my.db", table="nodes")
    index = VectorStoreIndex.from_documents(docs, storage_context=StorageContext.from_defaults(vector_store=store))
    index.as_query_engine(filters=MetadataFilters(filters=[MetadataFilter(key="kind", value="fruit")]))
    later:  index = VectorStoreIndex.from_vector_store(SQLiteKcivecVectorStore(db_file="my.db", table="nodes"))

Needs llama-index-core. The nodes (text, metadata, vector) are in the SQLite database; there is nothing to persist().

- similarity: distance="cosine" (default): 1 - the cosine distance. "l2": 1 / (1 + the distance). Larger = nearer.
- filters: == != > >= < <= in nin any all contains is_empty, with the conditions and / or / not, nested.
  The answer is the similarity_top_k nearest among the nodes that pass.
- modes: the default one and "mmr". Others (the word-based ones) are refused.
- forget=True, key="...", store.command("save-index"): as in sqlite_kcivec.langchain.
"""
try:
    from llama_index.core.bridge.pydantic import PrivateAttr
    from llama_index.core.schema import MetadataMode
    from llama_index.core.vector_stores.types import (BasePydanticVectorStore, FilterCondition, FilterOperator, MetadataFilters,
                                                      VectorStoreQueryMode, VectorStoreQueryResult)
    from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict
except ImportError as e:
    raise ImportError("sqlite_kcivec.llamaindex needs the package llama-index-core: pip install llama-index-core") from e
import numpy as np

from ._docs import DocTable, connect

_CMP = {FilterOperator.NE: "$ne", FilterOperator.GT: "$gt", FilterOperator.GTE: "$gte", FilterOperator.LT: "$lt", FilterOperator.LTE: "$lte",
        FilterOperator.IN: "$in", FilterOperator.NIN: "$nin", FilterOperator.ANY: "$in"}


def _where(filters):
    """MetadataFilters as the condition dict of sqlite_kcivec._docs.where; None when there is nothing to ask."""
    if filters is None: return None
    parts = []
    for f in filters.filters:
        if isinstance(f, MetadataFilters):
            c = _where(f)
            if c is not None: parts.append(c)
            continue
        op = f.operator
        if op in (FilterOperator.EQ, FilterOperator.CONTAINS): parts.append({f.key: f.value})
        elif op == FilterOperator.IS_EMPTY: parts.append({"$or": [{f.key: {"$exists": False}}, {f.key: None}]})
        elif op == FilterOperator.ALL:
            if not isinstance(f.value, list) or not f.value: raise ValueError("filter on %r: 'all' needs a list of values" % f.key)
            parts.append({"$and": [{f.key: v} for v in f.value]})
        elif op in _CMP: parts.append({f.key: {_CMP[op]: f.value}})
        else: raise ValueError("filter on %r: the operator %r is not answered by this store" % (f.key, getattr(op, "value", op)))
    if not parts: return None
    cond = filters.condition or FilterCondition.AND
    if cond == FilterCondition.OR: return {"$or": parts} if len(parts) > 1 else parts[0]
    both = {"$and": parts} if len(parts) > 1 else parts[0]
    return {"$not": both} if cond == FilterCondition.NOT else both


class SQLiteKcivecVectorStore(BasePydanticVectorStore):
    """A LlamaIndex vector store in a SQLite database, searched by sqlite-kcivec. See the module text."""
    stores_text: bool = True
    is_embedding_query: bool = True
    _docs: object = PrivateAttr()
    _connection: object = PrivateAttr()

    def __init__(self, db_file="vec.db", table="llamaindex", connection=None, distance="cosine", forget=False, key=None, **kwargs):
        super().__init__(**kwargs)
        self._connection = connection if connection is not None else connect(db_file, check_same_thread=False)
        self._docs = DocTable(self._connection, table, metric=distance, forget=forget, key=key)

    @classmethod
    def class_name(cls): return "SQLiteKcivecVectorStore"

    @property
    def client(self): return self._connection

    def __len__(self): return self._docs.count()

    def __bool__(self): return True                          # an empty store is still a store ("store or default" in LlamaIndex)

    # ---- adding
    def add(self, nodes, **kwargs):
        rows = []
        for n in nodes:
            e = n.embedding
            if e is None: raise ValueError("add: node %r has no embedding (LlamaIndex makes it with the embed_model before it calls the store)" % n.node_id)
            meta = node_to_metadata_dict(n, remove_text=True, flat_metadata=False)
            rows.append((n.node_id, n.get_content(metadata_mode=MetadataMode.NONE) or "", meta, list(e), n.ref_doc_id))
        return self._docs.add(rows)

    # ---- reading and taking out
    @staticmethod
    def _node(text, meta):
        return metadata_dict_to_node(dict(meta), text=text or "")

    def get_nodes(self, node_ids=None, filters=None):
        return [self._node(t, m) for _, t, m, _, _ in self._docs.get(ids=node_ids, cond=_where(filters))]

    def delete(self, ref_doc_id, **delete_kwargs):
        """Remove every node that came from the document ref_doc_id."""
        self._docs.delete(refs=[ref_doc_id])

    def delete_nodes(self, node_ids=None, filters=None, **delete_kwargs):
        if node_ids is None and filters is None: raise ValueError("delete_nodes: give node_ids or filters (clear() removes everything)")
        self._docs.delete(ids=node_ids, cond=_where(filters))

    def clear(self):
        self._docs.delete()

    # ---- searching
    def _sim(self, d):
        return 1.0 - d if self._docs.metric == "cosine" else 1.0 / (1.0 + d)

    def query(self, query, **kwargs):
        mode = query.mode; mmr = mode == VectorStoreQueryMode.MMR
        if mode != VectorStoreQueryMode.DEFAULT and not mmr:
            raise ValueError("query: the mode %r is not answered by this store (default and mmr are)" % getattr(mode, "value", mode))
        if query.query_embedding is None: raise ValueError("query: no query_embedding")
        q = list(query.query_embedding); k = int(query.similarity_top_k)
        fetch = k
        if mmr: fetch = max(k, int(kwargs.get("mmr_prefetch_k") or k * float(kwargs.get("mmr_prefetch_factor") or 4.0)))
        # an empty list means "not narrowed": VectorStoreIndex passes node_ids=[] when nothing was asked
        rows = self._docs.search(q, fetch, cond=_where(query.filters), ids=query.node_ids or None, refs=query.doc_ids or None, vectors=mmr)
        if mmr and rows:
            lam = query.mmr_threshold if query.mmr_threshold is not None else kwargs.get("mmr_threshold")
            rows = [rows[j] for j in _mmr(np.asarray(q, dtype=np.float32), [r[5] for r in rows], k, 0.5 if lam is None else float(lam))]
        return VectorStoreQueryResult(nodes=[self._node(r[1], r[2]) for r in rows], similarities=[self._sim(r[4]) for r in rows], ids=[r[0] for r in rows])

    def persist(self, persist_path=None, fs=None):
        """Nothing to do: every change is in the SQLite database already."""

    def command(self, what):
        self._docs.command(what)


def _mmr(q, vecs, k, lam):
    """k of the rows, each the best of  lam * (cosine with the question) - (1 - lam) * (largest cosine with one already picked)"""
    V = np.asarray(vecs, dtype=np.float32); V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-30)
    qn = q / max(float(np.linalg.norm(q)), 1e-30); rel = V @ qn
    picked = []; left = list(range(len(V)))
    while left and len(picked) < k:
        if not picked: j = max(left, key=lambda i: rel[i])
        else:
            far = (V[left] @ V[picked].T).max(axis=1)
            j = left[int(np.argmax(lam * rel[left] - (1.0 - lam) * far))]
        picked.append(j); left.remove(j)
    return picked
