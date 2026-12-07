"""kci_vec.chroma — code written for Chroma (chromadb) runs on kci-vec by changing the import.

    from kci_vec import chroma as chromadb             # was: import chromadb
    client = chromadb.PersistentClient(path="./db")    # or chromadb.Client() / EphemeralClient() in memory
    col = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
    col.add(ids=["a", "b"], embeddings=[[...], [...]], documents=["...", "..."], metadatas=[{"year": 2024}, None])
    res = col.query(query_embeddings=[[...]], n_results=10, where={"year": {"$gte": 2020}})
    res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0]

Every query returns the exact n_results nearest (no row is missed), where Chroma's own index searches approximately.
Answers come in Chroma's shapes: one list per query; distances as Chroma gives them ("l2": squared distance, the
default space; "cosine": 1 - cosine similarity; "ip": 1 - inner product).

What is here: Client / EphemeralClient / PersistentClient; create_collection, get_collection, get_or_create_collection,
delete_collection, list_collections, count_collections, reset, heartbeat; on a collection add, upsert, update, query,
get, delete, count, peek, modify, with where (metadata: $eq $ne $gt $gte $lt $lte $in $nin $contains $and $or) and
where_document ($contains $not_contains $regex $not_regex $and $or). Not here: HttpClient (no server), images,
uris and data loaders, the full-text and sparse indexes of Chroma Cloud.

Texts without vectors (documents= or query_texts= alone) need an embedding function: pass one
(embedding_function=..., any callable that turns a list of texts into a list of vectors, as in Chroma). With none,
the model Chroma uses by default (all-MiniLM-L6-v2) is loaded through transformers (pip install torch transformers;
downloaded once).

PersistentClient writes every change to its folder as it is made (a log per collection, rewritten whole when it
grows to twice the live rows), so a later PersistentClient on the same folder finds the collections as they were.
The folder is kci-vec's own; it cannot be opened by chromadb, nor can chromadb's folder be opened here. One process
at a time per folder."""
import base64, json, os, re, shutil, time, warnings
import numpy as np

from ._store import Rows
from . import where as _wh


class ChromaError(Exception): pass
class NotFoundError(ChromaError, ValueError): pass
class InvalidArgumentError(ChromaError, ValueError): pass
class DuplicateIDError(InvalidArgumentError): pass
class UniqueConstraintError(ChromaError, ValueError): pass
InvalidCollectionException = NotFoundError


class Settings:
    """Accepted for compatibility (Chroma's settings, such as anonymized_telemetry or allow_reset); not used."""
    def __init__(self, **kw): self.__dict__.update(kw)


_NAME = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9._-]{1,510})[a-zA-Z0-9]$")
_SPACES = {"l2": "l2", "cosine": "cosine", "ip": "ip"}
_ALL_INCLUDE = ("documents", "metadatas", "embeddings", "distances", "uris", "data")


def _check_name(name):
    if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
        raise InvalidArgumentError(f"Expected a name containing 3-512 characters from [a-zA-Z0-9._-], starting and ending "
                                   f"with a character in [a-zA-Z0-9]. Got: {name}")


def _space(metadata, configuration):
    sp = None
    if configuration:
        h = configuration.get("hnsw") or configuration.get("spann") or {}
        sp = h.get("space")
    if sp is None and metadata: sp = metadata.get("hnsw:space")
    sp = sp or "l2"
    if sp not in _SPACES: raise InvalidArgumentError(f"space must be 'l2', 'cosine' or 'ip', not {sp!r}")
    return sp


def _list(x, what):
    if x is None: return None
    if isinstance(x, (str, dict)): return [x]
    return list(x)


class _DefaultEmbedding:
    """all-MiniLM-L6-v2, as Chroma's default (mean of the token vectors, length 1), loaded on first use."""
    _model = None

    def __call__(self, input):
        if _DefaultEmbedding._model is None:
            try:
                from .text import HFDense
                _DefaultEmbedding._model = HFDense("sentence-transformers/all-MiniLM-L6-v2", max_tokens=256)
            except ImportError as e:
                raise ValueError("kci_vec.chroma: texts without vectors need an embedding function. Pass "
                                 "embedding_function=... (a callable: list of texts -> list of vectors), give embeddings=, "
                                 "or pip install torch transformers for the default model (all-MiniLM-L6-v2)") from e
        return _DefaultEmbedding._model(list(input), False)


def _embed(fn, texts, query):
    f = getattr(fn, "embed_query", None) if query else None
    out = f(input=texts) if f is not None else fn(texts)
    return np.asarray([np.asarray(v, dtype=np.float32).reshape(-1) for v in out], dtype=np.float32)


def _doc_matcher(cond):
    """where_document -> a function text -> bool"""
    if not isinstance(cond, dict) or len(cond) != 1:
        raise InvalidArgumentError(f"where_document must be a dict with one operator, such as {{'$contains': 'word'}}, not {cond!r}")
    (op, v), = cond.items()
    if op in ("$and", "$or"):
        if not isinstance(v, list) or not v: raise InvalidArgumentError(f"where_document: {op} needs a list of conditions")
        parts = [_doc_matcher(c) for c in v]
        return (lambda t: all(p(t) for p in parts)) if op == "$and" else (lambda t: any(p(t) for p in parts))
    if not isinstance(v, str): raise InvalidArgumentError(f"where_document: {op} needs a string")
    if op == "$contains": return lambda t: t is not None and v in t
    if op == "$not_contains": return lambda t: t is None or v not in t
    if op in ("$regex", "$not_regex"):
        rx = re.compile(v)
        return (lambda t: t is not None and rx.search(t) is not None) if op == "$regex" else (lambda t: t is None or rx.search(t) is None)
    raise InvalidArgumentError(f"where_document: unknown operator {op!r}")


def _meta_ok(m, what):
    if m is None: return None
    if not isinstance(m, dict): raise InvalidArgumentError(f"{what}: a metadata must be a dict or None, not {m!r}")
    try: _wh.check_fields(m, what)
    except ValueError as e: raise InvalidArgumentError(str(e)) from None
    return dict(m) if m else None


class Collection:
    def __init__(self, client, name, metadata, configuration, embedding_function, space, dim=None):
        self._client, self.name, self.metadata = client, name, metadata
        self.configuration_json = {"hnsw": {"space": space}, **({} if not configuration else {k: v for k, v in configuration.items() if k != "hnsw"})}
        self._ef = embedding_function
        self.space = space
        self._rows = None if dim is None else Rows(dim, space)
        self._num = {}                 # id -> inner number
        self._id = {}                  # inner number -> id
        self._doc, self._meta = {}, {}
        self._ver, self._wver, self._wcache = 0, 0, {}      # a change counter and the rows each condition lets through
        self.id = name

    # ---- vectors in
    def _vectors(self, embeddings, documents, n, what):
        if embeddings is not None:
            if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1: embeddings = embeddings[None, :]
            X = np.asarray([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings], dtype=np.float32) if not isinstance(embeddings, np.ndarray) else np.asarray(embeddings, dtype=np.float32)
        elif documents is not None:
            X = _embed(self._ef or _DefaultEmbedding(), documents, False)
        else:
            raise InvalidArgumentError(f"{what}: give embeddings or documents")
        if X.ndim != 2 or len(X) != n: raise InvalidArgumentError(f"{what}: one embedding per id ({n} ids, got {len(X)})")
        if self._rows is None: self._rows = Rows(X.shape[1], self.space)
        if X.shape[1] != self._rows.dim:
            raise InvalidArgumentError(f"Collection expecting embedding with dimension of {self._rows.dim}, got {X.shape[1]}")
        return X

    def _prep(self, ids, embeddings, metadatas, documents, what, need_vectors=True):
        ids = _list(ids, what)
        if not ids: raise InvalidArgumentError(f"{what}: give at least one id")
        if not all(isinstance(i, str) and i for i in ids): raise InvalidArgumentError(f"{what}: ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise DuplicateIDError(f"Expected IDs to be unique, found duplicates of: {', '.join(dup[:5])}")
        metadatas, documents = _list(metadatas, what), _list(documents, what)
        for name, x in (("metadatas", metadatas), ("documents", documents)):
            if x is not None and len(x) != len(ids): raise InvalidArgumentError(f"{what}: one entry of {name} per id")
        if documents is not None and not all(d is None or isinstance(d, str) for d in documents):
            raise InvalidArgumentError(f"{what}: documents must be strings")
        if metadatas is not None: metadatas = [_meta_ok(m, what) for m in metadatas]
        X = self._vectors(embeddings, documents, len(ids), what) if need_vectors else None
        return ids, X, metadatas, documents

    def _store(self, ids, X, metadatas, documents):
        self._ver += 1
        nums = self._rows.put(X)
        for j, (i, d) in enumerate(zip(ids, nums)):
            self._num[i] = d; self._id[d] = i
            self._doc[d] = documents[j] if documents is not None else None
            self._meta[d] = metadatas[j] if metadatas is not None else None

    def _remove(self, ids):
        self._ver += 1
        nums = [self._num.pop(i) for i in ids if i in self._num]
        for d in nums:
            del self._id[d]; self._doc.pop(d, None); self._meta.pop(d, None)
        if nums: self._rows.drop(nums)
        return nums

    def add(self, ids, embeddings=None, metadatas=None, documents=None, images=None, uris=None):
        ids, X, metadatas, documents = self._prep(ids, embeddings, metadatas, documents, "add")
        new = [j for j, i in enumerate(ids) if i not in self._num]
        if len(new) < len(ids):
            warnings.warn(f"Add of existing embedding ID: {[i for i in ids if i in self._num][0]} (skipped, as Chroma does)", stacklevel=2)
        if not new: return
        pick = lambda lst: None if lst is None else [lst[j] for j in new]
        args = ([ids[j] for j in new], X[new], pick(metadatas), pick(documents))
        self._store(*args); self._client._log(self, "put", *args)

    def upsert(self, ids, embeddings=None, metadatas=None, documents=None, images=None, uris=None):
        ids, X, metadatas, documents = self._prep(ids, embeddings, metadatas, documents, "upsert")
        self._remove(ids); self._store(ids, X, metadatas, documents)
        self._client._log(self, "put", ids, X, metadatas, documents)

    def update(self, ids, embeddings=None, metadatas=None, documents=None, images=None, uris=None):
        """Change rows that are there: the vector (given, or made from new documents), the document, and the metadata
        (keys given are set, a key given as None is taken away, the other keys stay)."""
        ids = _list(ids, "update")
        missing = [i for i in (ids or []) if i not in self._num]
        if missing: raise InvalidArgumentError(f"update: no row has the id {missing[0]!r}")
        ids, X, metadatas, documents = self._prep(ids, embeddings, metadatas, documents, "update",
                                                  need_vectors=embeddings is not None or documents is not None)
        olds = [self._num[i] for i in ids]
        X = X if X is not None else np.stack([self._rows.vec[d] for d in olds])
        docs = [documents[j] if documents is not None else self._doc[d] for j, d in enumerate(olds)]
        metas = []
        for j, d in enumerate(olds):
            m = dict(self._meta[d] or {})
            if metadatas is not None and metadatas[j] is not None:
                for k, v in metadatas[j].items():
                    if v is None: m.pop(k, None)
                    else: m[k] = v
            metas.append(m or None)
        self.upsert(ids, X, metas, docs)

    def count(self): return len(self._num)

    # ---- choosing rows
    def _allowed(self, ids, where, where_document):
        # the rows a condition lets through are kept until the next change
        key = None
        if ids is None:
            try: key = json.dumps([where, where_document], sort_keys=True)
            except (TypeError, ValueError): key = None
            if key is not None and self._wcache.get(key) is not None and self._wver == self._ver: return self._wcache[key]
        got = self._allowed_now(ids, where, where_document)
        if key is not None:
            if self._wver != self._ver or len(self._wcache) >= 64: self._wcache, self._wver = {}, self._ver
            self._wcache[key] = got
        return got

    def _allowed_now(self, ids, where, where_document):
        if ids is not None:
            cand = [self._num[i] for i in _list(ids, "ids") if i in self._num]
        else:
            cand = sorted(self._id)
        if where:
            try: ok = _wh.matcher(where)
            except ValueError as e: raise InvalidArgumentError(str(e)) from None
            cand = [d for d in cand if ok(self._meta[d] or {})]
        if where_document:
            okd = _doc_matcher(where_document)
            cand = [d for d in cand if okd(self._doc[d])]
        return cand

    def _pack(self, nums, include, dist=None):
        out = {"ids": [self._id[d] for d in nums]}
        out["documents"] = [self._doc[d] for d in nums] if "documents" in include else None
        out["metadatas"] = [self._meta[d] for d in nums] if "metadatas" in include else None
        out["embeddings"] = (np.stack([self._rows.vec[d] for d in nums]) if nums else np.zeros((0, self._rows.dim if self._rows else 0), np.float32)) if "embeddings" in include else None
        out["uris"] = [None] * len(nums) if "uris" in include else None
        out["data"] = None
        if dist is not None: out["distances"] = dist if "distances" in include else None
        return out

    def get(self, ids=None, where=None, limit=None, offset=None, where_document=None, include=("metadatas", "documents")):
        include = list(include)
        nums = self._allowed(ids, where, where_document)
        off = int(offset or 0); nums = nums[off:] if limit is None else nums[off:off + int(limit)]
        out = self._pack(nums, include); out["included"] = include
        return out

    def peek(self, limit=10):
        return self.get(limit=limit, include=["embeddings", "documents", "metadatas"])

    def query(self, query_embeddings=None, query_texts=None, n_results=10, where=None, where_document=None,
              include=("metadatas", "documents", "distances"), ids=None, query_images=None, query_uris=None):
        include = list(include)
        if query_embeddings is not None:
            Q = query_embeddings
            if isinstance(Q, np.ndarray): Q = Q[None, :] if Q.ndim == 1 else Q
            elif len(Q) and np.ndim(Q[0]) == 0: Q = [Q]
            Q = np.asarray([np.asarray(q, dtype=np.float32).reshape(-1) for q in Q], dtype=np.float32)
        elif query_texts is not None:
            Q = _embed(self._ef or _DefaultEmbedding(), _list(query_texts, "query_texts"), True)
        else:
            raise InvalidArgumentError("query: give query_embeddings or query_texts")
        res = {k: [] for k in ("ids", "embeddings", "documents", "uris", "data", "metadatas", "distances")}
        res["included"] = include
        if self._rows is not None and Q.shape[1] != self._rows.dim:
            raise InvalidArgumentError(f"Collection expecting embedding with dimension of {self._rows.dim}, got {Q.shape[1]}")
        n_results = int(n_results)
        if n_results <= 0: raise InvalidArgumentError("n_results must be a positive integer")
        allowed = None if (ids is None and not where and not where_document) else self._allowed(ids, where, where_document)
        hits = self._rows.search(Q, n_results, allowed) if self._rows is not None and self.count() else [[] for _ in Q]
        for h in hits:
            nums = [d for d, _ in h]
            if self.space == "cosine": dist = [1.0 - s for _, s in h]
            elif self.space == "ip": dist = [1.0 - s for _, s in h]
            else: dist = [float(s) for _, s in h]
            p = self._pack(nums, include, dist)
            for k in ("ids", "embeddings", "documents", "uris", "data", "metadatas", "distances"):
                res[k].append(p.get(k))
        for k in ("embeddings", "documents", "uris", "data", "metadatas", "distances"):
            if all(x is None for x in res[k]): res[k] = None
        return res

    def delete(self, ids=None, where=None, where_document=None):
        if ids is None and not where and not where_document: raise InvalidArgumentError("delete: give ids, where or where_document")
        nums = self._allowed(ids, where, where_document)
        gone = [self._id[d] for d in nums]
        if gone:
            self._remove(gone); self._client._log(self, "del", gone)

    def modify(self, name=None, metadata=None, configuration=None):
        if metadata is not None:
            if "hnsw:space" in metadata and _space(metadata, None) != self.space:
                raise InvalidArgumentError("modify: the distance (hnsw:space) of a collection cannot be changed")
            self.metadata = metadata
        if name is not None and name != self.name: self._client._rename(self, name)
        self._client._save_head(self)

    def __len__(self): return self.count()
    def __repr__(self): return f"Collection(name={self.name!r}, count={self.count()}, space={self.space!r}, exact search)"


class Client:
    """Collections in memory (Chroma's Client() / EphemeralClient()). PersistentClient keeps them in a folder."""

    def __init__(self, settings=None, tenant=None, database=None, path=None, **kw):
        self._cols = {}
        self._path = None if path is None else os.path.abspath(path)
        if self._path is not None:
            os.makedirs(self._path, exist_ok=True)
            for nm in sorted(os.listdir(self._path)):
                if os.path.isfile(os.path.join(self._path, nm, "collection.json")): self._load(nm)

    # ---- collections
    def create_collection(self, name, configuration=None, metadata=None, embedding_function=None, data_loader=None, get_or_create=False):
        _check_name(name)
        if name in self._cols:
            if get_or_create: return self.get_collection(name, embedding_function)
            raise UniqueConstraintError(f"Collection {name} already exists")
        col = Collection(self, name, metadata, configuration, embedding_function, _space(metadata, configuration))
        self._cols[name] = col; self._save_head(col)
        return col

    def get_collection(self, name, embedding_function=None, data_loader=None):
        col = self._cols.get(name)
        if col is None: raise NotFoundError(f"Collection [{name}] does not exist")
        if embedding_function is not None: col._ef = embedding_function
        return col

    def get_or_create_collection(self, name, configuration=None, metadata=None, embedding_function=None, data_loader=None):
        return self.create_collection(name, configuration, metadata, embedding_function, data_loader, get_or_create=True)

    def delete_collection(self, name):
        if name not in self._cols: raise NotFoundError(f"Collection [{name}] does not exist")
        col = self._cols.pop(name)
        if col._rows is not None: col._rows.clear()
        if self._path is not None: shutil.rmtree(os.path.join(self._path, name), ignore_errors=True)

    def list_collections(self, limit=None, offset=None):
        cols = [self._cols[n] for n in sorted(self._cols)]
        off = int(offset or 0)
        return cols[off:] if limit is None else cols[off:off + int(limit)]

    def count_collections(self): return len(self._cols)

    def reset(self):
        for n in list(self._cols): self.delete_collection(n)
        return True

    def heartbeat(self): return time.time_ns()
    def get_version(self): return "kci-vec"

    # ---- the folder (PersistentClient)
    def _dir(self, col): return os.path.join(self._path, col.name)

    def _save_head(self, col):
        if self._path is None: return
        os.makedirs(self._dir(col), exist_ok=True)
        head = {"name": col.name, "metadata": col.metadata, "space": col.space,
                "dim": None if col._rows is None else col._rows.dim, "configuration": col.configuration_json}
        tmp = os.path.join(self._dir(col), "collection.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f: json.dump(head, f, ensure_ascii=False)
        os.replace(tmp, os.path.join(self._dir(col), "collection.json"))

    def _rename(self, col, new):
        _check_name(new)
        if new in self._cols: raise UniqueConstraintError(f"Collection {new} already exists")
        old = col.name
        if self._path is not None: os.replace(self._dir(col), os.path.join(self._path, new))
        del self._cols[old]; col.name = new; col.id = new; self._cols[new] = col

    @staticmethod
    def _line(op, ids, X=None, metadatas=None, documents=None):
        rec = {"op": op, "ids": list(ids)}
        if op == "put":
            rec["dim"] = int(X.shape[1])
            rec["vec"] = base64.b64encode(np.ascontiguousarray(X, dtype="<f4").tobytes()).decode("ascii")
            rec["metadatas"], rec["documents"] = metadatas, documents
        return json.dumps(rec, ensure_ascii=False) + "\n"

    def _log(self, col, op, ids, X=None, metadatas=None, documents=None):
        if self._path is None: return
        if col._logged_dim is None and col._rows is not None:      # the first rows: the head learns the vectors' length
            self._save_head(col); col._logged_dim = col._rows.dim
        path = os.path.join(self._dir(col), "rows.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(self._line(op, ids, X, metadatas, documents)); f.flush()
        col._log_rows += len(ids)
        if col._log_rows > 2 * max(col.count(), 1000): self._compact(col)

    def _compact(self, col):
        """rewrite the log as one record of the live rows (written beside, then put in its place)"""
        d = self._dir(col); tmp = os.path.join(d, "rows.log.tmp")
        nums = sorted(col._id)
        with open(tmp, "w", encoding="utf-8") as f:
            for b in range(0, len(nums), 10000):
                part = nums[b:b + 10000]
                f.write(self._line("put", [col._id[n] for n in part], np.stack([col._rows.vec[n] for n in part]),
                                   [col._meta[n] for n in part], [col._doc[n] for n in part]))
        os.replace(tmp, os.path.join(d, "rows.log")); col._log_rows = len(nums)

    def _load(self, name):
        d = os.path.join(self._path, name)
        with open(os.path.join(d, "collection.json"), encoding="utf-8") as f: head = json.load(f)
        col = Collection(self, head["name"], head.get("metadata"), None, None, head["space"], head.get("dim"))
        col.configuration_json = head.get("configuration") or col.configuration_json
        col._logged_dim = head.get("dim"); n = 0
        lp = os.path.join(d, "rows.log")
        if os.path.exists(lp):
            with open(lp, encoding="utf-8") as f:
                lines = f.read().split("\n")
            for j, line in enumerate(lines):
                if not line: continue
                try: rec = json.loads(line)
                except ValueError:
                    if j >= len(lines) - 2: break           # a last line cut short (the process stopped while writing)
                    raise RuntimeError(f"kci_vec.chroma: {lp} is damaged at line {j + 1}") from None
                n += len(rec["ids"])
                if rec["op"] == "put":
                    X = np.frombuffer(base64.b64decode(rec["vec"]), dtype="<f4").reshape(len(rec["ids"]), rec["dim"]).astype(np.float32)
                    if col._rows is None: col._rows = Rows(rec["dim"], col.space)
                    col._remove(rec["ids"]); col._store(rec["ids"], X, rec.get("metadatas"), rec.get("documents"))
                else:
                    col._remove(rec["ids"])
        col._log_rows = n
        self._cols[name] = col


Collection._logged_dim = None
Collection._log_rows = 0


def EphemeralClient(settings=None, tenant=None, database=None, **kw):
    return Client(settings=settings)


def PersistentClient(path="./chroma", settings=None, tenant=None, database=None, **kw):
    return Client(settings=settings, path=path)


def HttpClient(*a, **kw):
    raise NotImplementedError("kci_vec.chroma runs in your process; there is no server to connect to (use PersistentClient)")
