"""sqlite_kcivec.langchain — sqlite-kcivec as a LangChain vector store.

    from sqlite_kcivec.langchain import SQLiteKcivec          # was: from langchain_community.vectorstores import SQLiteVec
    store = SQLiteKcivec.from_texts(["red apples", "green tea"], embedding, metadatas=[{"kind": "fruit"}, {"kind": "drink"}],
                                    table="docs", db_file="my.db")
    store.similarity_search("something to drink", k=1)
    store.similarity_search("apples", k=3, filter={"kind": "fruit"})
    store.delete(ids)
    retriever = store.as_retriever(search_kwargs={"k": 4})

The arguments of SQLiteVec (table, connection, embedding, db_file) are taken in the same order. Needs langchain-core.
Texts, metadata and vectors are in the SQLite database db_file; nothing else is written.

- ids are strings (given with ids=, else made up). A text added under an id that is there already replaces the old one.
- filter: a dict over the metadata: {"kind": "fruit"}, {"page": {"$gte": 3}}, {"tag": {"$in": ["a", "b"]}},
  {"$or": [...]}, {"$and": [...]}, {"$not": {...}}, {"field": {"$exists": True}}. A field that holds a list passes
  when one of its members does. The answer is the k nearest among the texts that pass.
- scores of similarity_search_with_score: the distance (smaller = nearer), as SQLiteVec gives it. distance="l2"
  (default) or "cosine", fixed when the first text is added.
- forget=True: what a delete or a replace took out is left in no file of the database ('forget=on').
- key="...": the saved index file next to the database is encrypted (kcivec_key). The database file itself is not.
- store.command("save-index") / "build-graph" / "build-graph-small" / "ef=N": the extension's commands for this table.
"""
import threading

try:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import VectorStore
    from langchain_core.vectorstores.utils import maximal_marginal_relevance
except ImportError as e:
    raise ImportError("sqlite_kcivec.langchain needs the package langchain-core: pip install langchain-core") from e
import numpy as np

from ._docs import DocTable, connect


class SQLiteKcivec(VectorStore):
    """A LangChain vector store in a SQLite database, searched by sqlite-kcivec. See the module text."""

    def __init__(self, table, connection, embedding, db_file="vec.db", *, distance="l2", forget=False, key=None):
        if connection is None: connection = self.create_connection(db_file)
        self._connection = connection; self._table = table; self._embedding = embedding
        self._docs = DocTable(connection, table, metric=distance, forget=forget, key=key)

    @staticmethod
    def create_connection(db_file):
        return connect(db_file, check_same_thread=False)

    @property
    def embeddings(self): return self._embedding

    def __len__(self): return self._docs.count()

    def __bool__(self): return True

    # ---- adding
    def _add(self, texts, vectors, metadatas, ids):
        texts = list(texts); n = len(texts)
        if metadatas is None: metadatas = [{} for _ in texts]
        metadatas = list(metadatas)
        if len(metadatas) != n: raise ValueError("add: %d texts and %d metadatas" % (n, len(metadatas)))
        if ids is not None:
            ids = list(ids)
            if len(ids) != n: raise ValueError("add: %d texts and %d ids" % (n, len(ids)))
        if len(vectors) != n: raise ValueError("add: %d texts and %d vectors" % (n, len(vectors)))
        return self._docs.add((ids[i] if ids is not None else None, texts[i], dict(metadatas[i] or {}), vectors[i], None) for i in range(n))

    def add_texts(self, texts, metadatas=None, *, ids=None, **kwargs):
        texts = list(texts)
        if not texts: return []
        return self._add(texts, self._embedding.embed_documents(texts), metadatas, ids)

    def add_embeddings(self, text_embeddings, metadatas=None, ids=None, **kwargs):
        """[(text, vector), ...] that you already have: the embedding is not called for them."""
        pairs = list(text_embeddings)
        if not pairs: return []
        return self._add([t for t, _ in pairs], [list(v) for _, v in pairs], metadatas, ids)

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, table="langchain", db_file="vec.db", *, ids=None, connection=None, **kwargs):
        store = cls(table=table, connection=connection, embedding=embedding, db_file=db_file, **kwargs)
        store.add_texts(texts, metadatas, ids=ids)
        return store

    @classmethod
    def from_embeddings(cls, text_embeddings, embedding, metadatas=None, table="langchain", db_file="vec.db", *, ids=None, connection=None, **kwargs):
        store = cls(table=table, connection=connection, embedding=embedding, db_file=db_file, **kwargs)
        store.add_embeddings(text_embeddings, metadatas, ids=ids)
        return store

    # ---- reading and taking out
    def delete(self, ids=None, *, filter=None, **kwargs):
        """Delete by ids, by a filter, or both. Nothing given: nothing is deleted (None is returned)."""
        if ids is None and filter is None: return None
        self._docs.delete(ids=ids, cond=filter)
        return True

    def get_by_ids(self, ids, /):
        return [Document(id=i, page_content=t, metadata=m) for i, t, m, _, _ in self._docs.get(ids=list(ids))]

    # ---- searching
    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, **kwargs):
        rows = self._docs.search(list(embedding), k, cond=filter)
        return [(Document(id=i, page_content=t, metadata=m), d) for i, t, m, _, d, _ in rows]

    def similarity_search_with_score(self, query, k=4, filter=None, **kwargs):
        return self.similarity_search_with_score_by_vector(self._embedding.embed_query(query), k=k, filter=filter)

    def similarity_search_by_vector(self, embedding, k=4, filter=None, **kwargs):
        return [doc for doc, _ in self.similarity_search_with_score_by_vector(embedding, k=k, filter=filter)]

    def similarity_search(self, query, k=4, filter=None, **kwargs):
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, filter=filter)]

    def max_marginal_relevance_search_by_vector(self, embedding, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs):
        rows = self._docs.search(list(embedding), max(int(fetch_k), int(k)), cond=filter, vectors=True)
        if not rows: return []
        pick = maximal_marginal_relevance(np.asarray(embedding, dtype=np.float32), [r[5] for r in rows], lambda_mult=lambda_mult, k=k)
        return [Document(id=rows[j][0], page_content=rows[j][1], metadata=rows[j][2]) for j in pick]

    def max_marginal_relevance_search(self, query, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs):
        return self.max_marginal_relevance_search_by_vector(self._embedding.embed_query(query), k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, filter=filter)

    def _select_relevance_score_fn(self):
        if self._docs.metric == "cosine": return lambda d: 1.0 - d
        return lambda d: 1.0 / (1.0 + d)

    def command(self, what):
        self._docs.command(what)
