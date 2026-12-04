"""kci_vec.langchain — KCI-Vec as a LangChain vector store.

    from kci_vec.langchain import KciVecStore
    store = KciVecStore.from_texts(["red apples", "green tea"], embedding, metadatas=[{"kind": "fruit"}, {"kind": "drink"}])
    store.similarity_search("something to drink", k=1)                    # [Document(...)]
    store.similarity_search("apples", k=3, filter={"kind": "fruit"})     # a condition on the metadata (kci_vec.where)
    store.save_local("my_store", key="a passphrase")                      # texts, metadata and ids are encrypted
    store = KciVecStore.load_local("my_store", embedding, key="a passphrase")
    retriever = store.as_retriever(search_kwargs={"k": 4})

embedding: any LangChain Embeddings object (embed_documents / embed_query). Needs the package langchain-core.
Everything stays in this process; the store is a kci_vec.text.TextIndex that uses your embedding for the meaning.

- ids are strings. A text added under an id that is already there replaces the old one (LangChain's convention).
- metadata values: strings, numbers, True / False, None, or a list of those (what a condition can ask for). Anything
  else (a dict inside a dict, a date object) is refused when the text is added, with the name of the field.
- filter: a dict is a condition on the metadata ({"kind": "fruit"}, {"page": {"$gte": 3}}, see kci_vec.where);
  a function gets the metadata dict of a text and answers True / False.
- scores: the cosine of the angle between the question and the text, larger = nearer.
- similarity_search_by_vector(vector, k) asks with a vector of your own. max_marginal_relevance_search
  (and as_retriever(search_type="mmr")) picks k of the fetch_k nearest so that they are not all alike; for that the
  fetch_k texts are given to embed_documents once more per question (the store does not hand its vectors back).
- add_embeddings([(text, vector), ...]) / from_embeddings(...) put in vectors you already have: the
  embedding is not called for them (it is still what a question in words goes through).
"""
import threading, uuid

try:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import VectorStore
except ImportError as e:                                    # said once, with what to do
    raise ImportError("kci_vec.langchain needs the package langchain-core: pip install langchain-core") from e
import numpy as np

from .text import TextIndex


class _Embed:
    """a LangChain Embeddings object as the function TextIndex asks for: (texts, is_query) -> one row per text"""
    name = "langchain-embeddings"

    def __init__(self, embedding):
        self.embedding = embedding; self.ready = None       # ready: text -> vector made ahead of an add
        self.asked = threading.local()                      # asked.q: the question's vector, when the caller brought it

    def __call__(self, texts, is_query):
        q = getattr(self.asked, "q", None)
        if is_query and q is not None: return q[None, :]
        if not is_query and self.ready is not None and all(t in self.ready for t in texts):
            return np.asarray([self.ready[t] for t in texts], dtype=np.float32)
        rows = [self.embedding.embed_query(t) for t in texts] if is_query else self.embedding.embed_documents(list(texts))
        out = np.asarray(rows, dtype=np.float32)
        if out.ndim != 2 or len(out) != len(texts): raise ValueError("the embedding must return one vector per text")
        return out


class KciVecStore(VectorStore):
    """A LangChain VectorStore kept by KCI-Vec. See the module text."""

    def __init__(self, embedding, *, index=None):
        if not hasattr(embedding, "embed_documents") or not hasattr(embedding, "embed_query"):
            raise TypeError("KciVecStore: embedding must be a LangChain Embeddings object (embed_documents, embed_query)")
        self._embedding = embedding
        self.index = index if index is not None else TextIndex("custom", mode="dense", dense=_Embed(embedding), verbose=False)

    @property
    def embeddings(self): return self._embedding

    def __len__(self): return len(self.index)

    def __bool__(self): return True

    # ---- adding
    def add_texts(self, texts, metadatas=None, *, ids=None, **kwargs):
        return self._add("add_texts", texts, metadatas, ids, None)

    def _add(self, what, texts, metadatas, ids, given):
        if isinstance(texts, str): raise TypeError(f"{what}: texts must be a list of strings, not one string")
        if isinstance(ids, str): raise TypeError(f"{what}: ids must be a list, not one string")
        texts = list(texts)
        if any(not isinstance(t, str) for t in texts): raise TypeError(f"{what}: every text must be a string")
        if metadatas is not None:
            metadatas = list(metadatas)
            if len(metadatas) != len(texts): raise ValueError(f"{what}: {len(metadatas)} metadatas for {len(texts)} texts")
        if ids is not None:
            ids = list(ids)
            if len(ids) != len(texts): raise ValueError(f"{what}: {len(ids)} ids for {len(texts)} texts")
        ids = [str(i) if i is not None and i != "" else str(uuid.uuid4()) for i in (ids if ids is not None else [None] * len(texts))]
        last = {i: j for j, i in enumerate(ids)}                 # an id given twice in one call: the last one stays
        keep = sorted(last.values())
        if not keep: return []
        # The vectors are made first: when the embedding fails (a network error), nothing in the store has changed yet.
        # The same id replaces, so otherwise the old texts would already be gone. (Texts the index cuts into parts are
        # embedded inside add(); this store's index does not cut.)
        fn = self.index._dense_fn
        if given is None:
            todo = list(dict.fromkeys(texts[j] for j in keep))
            vecs = fn(todo, False) if isinstance(fn, _Embed) else None
            groups = [(keep, dict(zip(todo, vecs)) if vecs is not None else None)]
        else:                                                    # the caller's vectors; one text with two vectors goes in two calls
            if not isinstance(fn, _Embed): raise RuntimeError(f"{what}: this store was not made by KciVecStore")
            groups = []
            for j in keep:
                if not groups or (texts[j] in groups[-1][1] and not np.array_equal(groups[-1][1][texts[j]], given[j])): groups.append(([], {}))
                groups[-1][0].append(j); groups[-1][1][texts[j]] = given[j]
        for part, ready in groups:
            try:
                if ready is not None: fn.ready = ready
                self.index.add([texts[j] for j in part], ids=[ids[j] for j in part],
                               fields=[(metadatas[j] or None) for j in part] if metadatas is not None else None, replace=True)
            finally:
                if ready is not None: fn.ready = None
        return ids

    def add_embeddings(self, text_embeddings, metadatas=None, ids=None, **kwargs):
        """text_embeddings: (text, vector) pairs. The embedding is not called. Returns the ids."""
        pairs = list(text_embeddings)
        if any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in pairs): raise TypeError("add_embeddings: give (text, vector) pairs")
        if not pairs: return []
        try: given = np.asarray([p[1] for p in pairs], dtype=np.float32)
        except (ValueError, TypeError): raise ValueError("add_embeddings: every vector must be numbers, all of one length") from None
        if given.ndim != 2 or given.shape[1] == 0: raise ValueError("add_embeddings: every vector must be numbers, all of one length")
        if not np.isfinite(given).all(): raise ValueError("add_embeddings: a vector holds NaN or an infinite number")
        dim = getattr(self.index.vec, "dim", None)
        if dim is not None and given.shape[1] != dim: raise ValueError(f"add_embeddings: the vectors have {given.shape[1]} numbers, the store's have {dim}")
        return self._add("add_embeddings", [p[0] for p in pairs], metadatas, ids, given)

    @classmethod
    def from_embeddings(cls, text_embeddings, embedding, metadatas=None, ids=None, **kwargs):
        store = cls(embedding)
        store.add_embeddings(text_embeddings, metadatas, ids=ids)
        return store

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, *, ids=None, **kwargs):
        store = cls(embedding)
        store.add_texts(texts, metadatas, ids=ids)
        return store

    # ---- taking out
    def delete(self, ids=None, **kwargs):
        """Remove the texts with these ids. True when every one of them was there. ids=None is refused (it would mean
        everything in some stores, nothing in others)."""
        if ids is None: raise ValueError("delete: give the ids to remove")
        if isinstance(ids, str): raise TypeError("delete: ids must be a list, not one string")
        gone = [self.index.delete(str(i)) for i in ids]
        return all(gone)

    def get_by_ids(self, ids, /):
        out = []
        for i in ids:
            try: text, fields = self.index.get(str(i))
            except (KeyError, ValueError): continue
            out.append(Document(page_content=text or "", metadata=fields, id=str(i)))
        return out

    # ---- searching
    def _filter(self, filter):
        if filter is None: return {}
        if isinstance(filter, dict): return {"where": filter} if filter else {}
        if callable(filter):
            fields = self.index.fields; num = self.index._num; nothing = {}
            return {"filter": lambda i: bool(filter(dict(fields.get(num[i], nothing))))}
        raise TypeError("filter must be a dict (a condition on the metadata) or a function of the metadata")

    def similarity_search_with_score(self, query, k=4, filter=None, **kwargs):
        """[(Document, score)], best first; score = cosine, larger = nearer."""
        if not len(self.index): return []
        hits = self.index.search(query, k=k, **self._filter(filter))
        return [(Document(page_content=h.text or "", metadata=dict(h.fields), id=h.id), float(h.score)) for h in hits]

    def _vec(self, embedding, what):
        v = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if v.size == 0 or not np.isfinite(v).all(): raise ValueError(f"{what}: the vector is empty or holds NaN / an infinite number")
        return v

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, **kwargs):
        """As similarity_search_with_score, the question given as its vector."""
        v = self._vec(embedding, "similarity_search_by_vector")
        if not len(self.index): return []
        fn = self.index._dense_fn; fn.asked.q = v
        try: hits = self.index.search("", k=k, **self._filter(filter))
        finally: fn.asked.q = None
        return [(Document(page_content=h.text or "", metadata=dict(h.fields), id=h.id), float(h.score)) for h in hits]

    def similarity_search_by_vector(self, embedding, k=4, filter=None, **kwargs):
        return [d for d, _ in self.similarity_search_with_score_by_vector(embedding, k=k, filter=filter)]

    def max_marginal_relevance_search_by_vector(self, embedding, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs):
        """k of the fetch_k nearest texts, chosen one by one: near the question, and unlike those already chosen.
        lambda_mult 1 = only nearness (the plain order), 0 = only variety. The first is always the nearest."""
        if not 0.0 <= float(lambda_mult) <= 1.0: raise ValueError("lambda_mult must be between 0 and 1")
        q = self._vec(embedding, "max_marginal_relevance_search")
        got = self.similarity_search_with_score_by_vector(q, k=max(int(fetch_k), int(k)), filter=filter)
        if len(got) <= 1 or k <= 0: return [d for d, _ in got[:max(int(k), 0)]]
        # the store does not give its vectors back: the candidates are embedded once more
        m = np.asarray(self._embedding.embed_documents([d.page_content for d, _ in got]), dtype=np.float32)
        if m.ndim != 2 or len(m) != len(got): raise ValueError("the embedding must return one vector per text")
        m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-30)
        near = m @ (q / max(float(np.linalg.norm(q)), 1e-30)); lam = float(lambda_mult)
        chosen = [0]; rest = list(range(1, len(got))); alike = m @ m[0]      # alike: the nearest chosen one, per candidate
        while rest and len(chosen) < k:
            j = max(rest, key=lambda i: (lam * near[i] - (1.0 - lam) * alike[i], -i))
            chosen.append(j); rest.remove(j); alike = np.maximum(alike, m @ m[j])
        return [got[j][0] for j in chosen]

    def max_marginal_relevance_search(self, query, k=4, fetch_k=20, lambda_mult=0.5, filter=None, **kwargs):
        return self.max_marginal_relevance_search_by_vector(self._embedding.embed_query(query), k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, filter=filter)

    def similarity_search(self, query, k=4, filter=None, **kwargs):
        return [d for d, _ in self.similarity_search_with_score(query, k=k, filter=filter)]

    def _select_relevance_score_fn(self):
        return lambda s: max(0.0, min(1.0, float(s)))           # a cosine: below 0 counts as not relevant

    # ---- keeping
    def save_local(self, path, key=None):
        """Write the store into the folder `path`. key (a passphrase): the vectors, the texts, the metadata and the ids
        are encrypted."""
        self.index.save(path, key=key)

    @classmethod
    def load_local(cls, path, embedding, key=None):
        """Open a saved store. embedding: the same model it was made with. key: the passphrase (a wrong one is refused)."""
        store = cls(embedding, index=False)
        store.index = TextIndex.load(path, key=key, dense=_Embed(embedding), verbose=False)
        if store.index.mode != "dense" or (len(store.index) and not store.index._name):
            raise RuntimeError(f"load_local: {path} was not saved by KciVecStore")
        return store
