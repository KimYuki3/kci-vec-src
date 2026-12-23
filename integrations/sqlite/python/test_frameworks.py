"""The LangChain and LlamaIndex stores of sqlite-kcivec: python test_frameworks.py [texts] [dim]
Needs langchain-core and llama-index-core; with langchain-community and sqlite-vec also compares with SQLiteVec."""
import glob, hashlib, json, os, sys, tempfile, zlib
import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 600; D = int(sys.argv[2]) if len(sys.argv) > 2 else 48
ok = 0
def check(name, cond):
    global ok
    if not cond: print("FAIL", name); sys.exit(1)
    ok += 1; print("ok  ", name)
def refused(f, exc=ValueError):
    try: f(); return False
    except exc: return True

def vec(text):                                               # a fixed vector per text: words pull it, so near texts are near
    v = np.zeros(D, dtype=np.float32)
    for w in text.split():
        r = np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)); v += r.standard_normal(D).astype(np.float32)
    return v
WORDS = ["apple", "tea", "river", "stone", "cloud", "engine", "paper", "violin", "salt", "garden", "winter", "copper", "lamp", "harbor", "moss", "signal"]
rng = np.random.default_rng(11)
TEXTS = [" ".join(rng.choice(WORDS, size=int(rng.integers(3, 7)))) + " n%d" % i for i in range(N)]
METAS = [{"kind": ["fruit", "drink", "tool"][i % 3], "page": i % 17, "tags": ["t%d" % (i % 4), "u%d" % (i % 5)], "ok": i % 2 == 0, "note": None if i % 7 == 0 else "x%d" % (i % 7)} for i in range(N)]
for i in range(0, N, 11): del METAS[i]["note"]
X = np.stack([vec(t) for t in TEXTS])
QS = ["apple tea river", "engine copper signal", "winter garden moss", "violin paper", "salt harbor lamp stone"]

def match(m, cond):                                          # the conditions, in plain Python
    for key, val in cond.items():
        if key == "$and":
            if not all(match(m, c) for c in val): return False
        elif key == "$or":
            if not any(match(m, c) for c in val): return False
        elif key == "$not":
            if match(m, val): return False
        else:
            has = key in m; x = m.get(key); mem = (x if isinstance(x, list) else [x]) if has else []
            same = lambda a, b: a is b if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None else (type(a) in (int, float)) == (type(b) in (int, float)) and a == b
            ops = val if isinstance(val, dict) else {"$eq": val}
            for op, v in ops.items():
                if op == "$eq": r = any(same(y, v) for y in mem)
                elif op == "$ne": r = not any(same(y, v) for y in mem)
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    r = has and not isinstance(x, (bool, list)) and x is not None and (type(x) in (int, float)) == (type(v) in (int, float)) and {"$gt": x > v, "$gte": x >= v, "$lt": x < v, "$lte": x <= v}[op] if has and not isinstance(x, (bool, list)) and x is not None and (type(x) in (int, float)) == (type(v) in (int, float)) else False
                elif op == "$in": r = any(same(y, w) for y in mem for w in v)
                elif op == "$nin": r = not any(same(y, w) for y in mem for w in v)
                elif op == "$exists": r = has == bool(v)
                if not r: return False
    return True
def truth(q, k, cond=None, metric="l2", live=None):
    idx = [i for i in (live if live is not None else range(N)) if cond is None or match(METAS[i], cond)]
    if not idx: return []
    A = X[idx]
    d = np.sqrt(((A - q) ** 2).sum(1)) if metric == "l2" else 1 - (A @ q) / (np.linalg.norm(A, axis=1) * np.linalg.norm(q))
    o = np.argsort(d, kind="stable")[:k]; return [(idx[j], float(d[j])) for j in o]
CONDS = [{"kind": "fruit"}, {"page": {"$gte": 12}}, {"page": {"$gt": 3, "$lt": 6}}, {"tags": "t2"}, {"tags": {"$in": ["t1", "u3"]}}, {"kind": {"$nin": ["tool", "drink"]}},
         {"ok": True}, {"ok": False}, {"note": None}, {"note": {"$exists": False}}, {"note": {"$exists": True}}, {"note": {"$ne": "x3"}},
         {"$or": [{"kind": "drink"}, {"page": 0}]}, {"$and": [{"kind": "tool"}, {"ok": True}, {"page": {"$lte": 9}}]}, {"$not": {"kind": "fruit"}},
         {"kind": "fruit", "page": {"$in": [1, 2, 3]}}, {"page": 99}, {"missing": "x"}, {"page": {"$gt": "a"}}, {"page": "3"}]

# ---------------------------------------------------------------- LangChain
from langchain_core.embeddings import Embeddings
from sqlite_kcivec.langchain import SQLiteKcivec
class Emb(Embeddings):
    calls = 0
    def embed_documents(self, texts): Emb.calls += 1; return [vec(t).tolist() for t in texts]
    def embed_query(self, text): return vec(text).tolist()
emb = Emb(); tmp = tempfile.mkdtemp()
for metric in ("l2", "cosine"):
    p = os.path.join(tmp, "lc_%s.db" % metric)
    st = SQLiteKcivec.from_texts(TEXTS, emb, metadatas=METAS, table="docs", db_file=p, ids=["n%d" % i for i in range(N)], distance=metric)
    good = len(st) == N
    for q in QS:
        qv = vec(q); got = st.similarity_search_with_score(q, k=10); tr = truth(qv, 10, metric=metric)
        good = good and [d.id for d, _ in got] == ["n%d" % i for i, _ in tr] and np.allclose([s for _, s in got], [d for _, d in tr], atol=2e-3)
        good = good and all(d.page_content == TEXTS[int(d.id[1:])] and d.metadata == METAS[int(d.id[1:])] for d, _ in got)
    check("langchain %s: from_texts, the 10 nearest with their distances, texts and metadata are those of a full scan" % metric, good)
    good = True; n_empty = 0
    for cond in CONDS:
        for q in QS[:3]:
            qv = vec(q); got = st.similarity_search_with_score_by_vector(qv.tolist(), k=8, filter=cond); tr = truth(qv, 8, cond, metric)
            n_empty += not tr
            if len(got) != len(tr) or not np.allclose([s for _, s in got], [d for _, d in tr], atol=2e-3) or not all(match(d.metadata, cond) for d, _ in got):
                good = False; print("   differs:", cond, [d.id for d, _ in got], tr)
    check("langchain %s: %d conditions (equal, ranges, lists, True / False, None, missing, $in $nin $or $and $not): the nearest among the texts that pass; %d questions with no text passing answer nothing" % (metric, len(CONDS), n_empty), good and n_empty >= 6)
    st._connection.close()
    st = SQLiteKcivec("docs", None, emb, db_file=p)        # opened again: the distance is read from the table
    got = st.similarity_search_with_score(QS[0], k=5); tr = truth(vec(QS[0]), 5, metric=metric)
    check("langchain %s: the database opened again answers the same" % metric, [d.id for d, _ in got] == ["n%d" % i for i, _ in tr] and st._docs.metric == metric and len(st) == N)
    st._connection.close()

p = os.path.join(tmp, "lc2.db"); st = SQLiteKcivec("t", None, emb, db_file=p)
check("langchain: an empty store answers nothing, is still a store, and deletes nothing", st.similarity_search("apple", k=3) == [] and bool(st) and len(st) == 0 and st.delete(["x"]) is True and st.delete() is None and st.get_by_ids(["x"]) == [])
ids = st.add_texts(TEXTS[:50], METAS[:50]); live = list(range(50))
check("langchain: add_texts without ids returns 50 new ids; get_by_ids gives them back in the order asked", len(set(ids)) == 50 and [d.page_content for d in st.get_by_ids([ids[7], "none", ids[2]])] == [TEXTS[7], TEXTS[2]])
st.delete(ids[:10]); live = live[10:]; got = st.similarity_search_with_score(QS[1], k=10); tr = truth(vec(QS[1]), 10, live=live)
check("langchain: after delete(ids) the deleted texts are not answered and the rest are", [d.page_content for d, _ in got] == [TEXTS[i] for i, _ in tr] and len(st) == 40)
st.delete(filter={"kind": "tool"}); live = [i for i in live if METAS[i]["kind"] != "tool"]; got = st.similarity_search(QS[1], k=10)
check("langchain: delete(filter=) takes out the texts that pass", [d.page_content for d in got] == [TEXTS[i] for i, _ in truth(vec(QS[1]), 10, live=live)] and len(st) == len(live))
rid = ids[live[0]]; st.add_texts(["apple tea river exactly"], [{"kind": "new"}], ids=[rid]); got = st.similarity_search_with_score("apple tea river exactly", k=1)
check("langchain: a text added under an id that is there replaces the old one", got[0][0].id == rid and got[0][0].metadata == {"kind": "new"} and got[0][1] < 1e-3 and len(st) == len(live))
c0 = Emb.calls; st.add_embeddings([("made elsewhere", vec("violin paper").tolist())], [{"kind": "ext"}], ids=["e1"])
check("langchain: add_embeddings does not call the embedding and the text is found by its vector", Emb.calls == c0 and st.similarity_search("violin paper", k=1)[0].id == "e1")
mm = st.max_marginal_relevance_search(QS[0], k=4, fetch_k=12); near = [d.id for d in st.similarity_search(QS[0], k=12)]
check("langchain: max_marginal_relevance_search gives 4 different texts out of the 12 nearest, the nearest first", len(set(d.id for d in mm)) == 4 and all(d.id in near for d in mm) and mm[0].id == near[0])
rs = st.similarity_search_with_relevance_scores(QS[0], k=3); rt = st.as_retriever(search_kwargs={"k": 2, "filter": {"kind": "fruit"}}).invoke(QS[0])
check("langchain: relevance scores are in (0, 1] and fall with the distance; as_retriever takes k and a filter", all(0 < s <= 1 for _, s in rs) and rs[0][1] >= rs[-1][1] and len(rt) == 2 and all(d.metadata["kind"] == "fruit" for d in rt))
check("langchain: refused: a table name with a quote, a filter with an unknown operator, a list as a value, metadatas of another length, a vector of another length",
      refused(lambda: SQLiteKcivec('a"b', None, emb, db_file=p)) and refused(lambda: st.similarity_search("x", filter={"page": {"$regex": "a"}})) and refused(lambda: st.similarity_search("x", filter={"page": [1, 2]}))
      and refused(lambda: st.add_texts(["a", "b"], [{}])) and refused(lambda: st.add_embeddings([("a", [1.0, 2.0])])) and len(st.similarity_search("x", k=2, filter={})) == 2
      and refused(lambda: st.similarity_search("x", filter={'a"b': 1})) and refused(lambda: st.similarity_search("x", filter={"$nor": []})))
st.command("build-graph"); got = st.similarity_search_with_score(QS[2], k=5, filter={"kind": "fruit"})
check("langchain: command('build-graph'), then a condition still answers only texts that pass", len(got) > 0 and all(d.metadata["kind"] == "fruit" for d, _ in got))
st._connection.close()

# forget and key
marker = "ZXQJWVKPLM-secret-%d" % N; p = os.path.join(tmp, "lc3.db")
st = SQLiteKcivec.from_texts(TEXTS[:200] + [marker], emb, metadatas=METAS[:200] + [{"who": marker}], table="t", db_file=p, ids=["n%d" % i for i in range(201)], forget=True, key="a passphrase")
st.command("save-index"); f0 = glob.glob(p + "-kcivec-*"); raw = open(f0[0], "rb").read() if f0 else b""
st.delete(["n200"]); st._connection.close()
blob_gone = np.asarray(vec(marker), dtype=np.float32).tobytes()
files = [f for f in glob.glob(p + "*")]; left = [f for f in files if marker.encode() in open(f, "rb").read() or blob_gone in open(f, "rb").read()]
check("langchain forget=True, key=: the saved index file is encrypted (it does not compress: %.3f); after delete() neither the text, the metadata nor the vector is in any file (%d files read)" % (len(zlib.compress(raw)) / max(len(raw), 1), len(files)),
      len(f0) == 1 and len(zlib.compress(raw)) / len(raw) > 0.98 and left == [] and len(files) >= 1)

# the same answers as SQLiteVec (when it is installed)
try:
    import warnings; warnings.simplefilter("ignore")
    from langchain_community.vectorstores import SQLiteVec
    sv = SQLiteVec.from_texts(TEXTS, emb, metadatas=METAS, table="docs", db_file=os.path.join(tmp, "sv.db"))
    kv = SQLiteKcivec.from_texts(TEXTS, emb, metadatas=METAS, table="docs", db_file=os.path.join(tmp, "kv.db"))
    same = True
    for q in QS:
        a = sv.similarity_search_with_score(q, k=10); b = kv.similarity_search_with_score(q, k=10)
        same = same and [d.page_content for d, _ in a] == [d.page_content for d, _ in b] and np.allclose([s for _, s in a], [s for _, s in b], atol=2e-3) and [d.metadata for d, _ in a] == [d.metadata for d, _ in b]
    check("langchain: the same texts, metadata and distances as SQLiteVec of langchain-community over the same %d texts" % N, same)
    sv._connection.close(); kv._connection.close()
except ImportError as e: print("   (no comparison with SQLiteVec: %s)" % e)

# ---------------------------------------------------------------- LlamaIndex
from llama_index.core import StorageContext, VectorStoreIndex, Document as LDoc
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters, FilterOperator as FO, FilterCondition as FC, VectorStoreQuery, VectorStoreQueryMode
from sqlite_kcivec.llamaindex import SQLiteKcivecVectorStore
class LEmb(BaseEmbedding):
    def _get_query_embedding(self, q): return vec(q).tolist()
    def _get_text_embedding(self, t): return vec(t).tolist()
    async def _aget_query_embedding(self, q): return vec(q).tolist()
def nodes(rng_):
    out = []
    for i in rng_:
        n = TextNode(text=TEXTS[i], id_="n%d" % i, metadata=dict(METAS[i]), embedding=X[i].tolist())
        n.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id="doc%d" % (i // 10)); out.append(n)
    return out
p = os.path.join(tmp, "li.db"); vs = SQLiteKcivecVectorStore(db_file=p, table="nodes")
check("llamaindex: an empty store answers nothing and is still a store", bool(vs) and len(vs) == 0 and vs.query(VectorStoreQuery(query_embedding=vec("apple").tolist(), similarity_top_k=3)).ids == [] and vs.get_nodes() == [])
got = vs.add(nodes(range(N)))
good = got == ["n%d" % i for i in range(N)] and len(vs) == N
for q in QS:
    qv = vec(q); r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=10)); tr = truth(qv, 10, metric="cosine")
    good = good and r.ids == ["n%d" % i for i, _ in tr] and np.allclose(r.similarities, [1 - d for _, d in tr], atol=2e-3)
    good = good and all(n.node_id == i and n.get_content() == TEXTS[int(i[1:])] and n.metadata == METAS[int(i[1:])] and n.ref_doc_id == "doc%d" % (int(i[1:]) // 10) for n, i in zip(r.nodes, r.ids))
check("llamaindex: add, then the 10 nearest with their similarities; the nodes come back with text, metadata and their source document", good)
F = lambda key, value, op=FO.EQ: MetadataFilter(key=key, value=value, operator=op)
LF = [(MetadataFilters(filters=[F("kind", "fruit")]), {"kind": "fruit"}),
      (MetadataFilters(filters=[F("page", 12, FO.GTE), F("kind", "tool")]), {"$and": [{"page": {"$gte": 12}}, {"kind": "tool"}]}),
      (MetadataFilters(filters=[F("kind", "drink"), F("page", 0)], condition=FC.OR), {"$or": [{"kind": "drink"}, {"page": 0}]}),
      (MetadataFilters(filters=[F("kind", ["tool", "drink"], FO.NIN)]), {"kind": {"$nin": ["tool", "drink"]}}),
      (MetadataFilters(filters=[F("tags", "t2", FO.CONTAINS)]), {"tags": "t2"}),
      (MetadataFilters(filters=[F("tags", ["t1", "u3"], FO.ANY)]), {"tags": {"$in": ["t1", "u3"]}}),
      (MetadataFilters(filters=[F("tags", ["t1", "u3"], FO.ALL)]), {"$and": [{"tags": "t1"}, {"tags": "u3"}]}),
      (MetadataFilters(filters=[F("note", None, FO.IS_EMPTY)]), {"$or": [{"note": {"$exists": False}}, {"note": None}]}),
      (MetadataFilters(filters=[F("kind", "fruit")], condition=FC.NOT), {"$not": {"kind": "fruit"}}),
      (MetadataFilters(filters=[F("page", 5, FO.LT), MetadataFilters(filters=[F("kind", "tool"), F("tags", "u2", FO.CONTAINS)], condition=FC.OR)]), {"$and": [{"page": {"$lt": 5}}, {"$or": [{"kind": "tool"}, {"tags": "u2"}]}]}),
      (MetadataFilters(filters=[F("page", 3, FO.NE)]), {"page": {"$ne": 3}}), (MetadataFilters(filters=[F("page", 99)]), {"page": 99})]
good = True
for lf, cond in LF:
    for q in QS[:3]:
        qv = vec(q); r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=8, filters=lf)); tr = truth(qv, 8, cond, "cosine")
        if len(r.ids) != len(tr) or not np.allclose(r.similarities, [1 - d for _, d in tr], atol=2e-3) or not all(match(n.metadata, cond) for n in r.nodes): good = False; print("   differs:", cond, r.ids, tr)
check("llamaindex: %d filters (== != >= < in nin any all contains is_empty, and / or / not, nested): the nearest among the nodes that pass" % len(LF), good)
qv = vec(QS[0]); r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=5, node_ids=["n%d" % i for i in range(30)])); r2 = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=5, doc_ids=["doc3", "doc4"]))
check("llamaindex: node_ids and doc_ids narrow the search", r.ids == ["n%d" % i for i, _ in truth(qv, 5, metric="cosine", live=range(30))] and r2.ids == ["n%d" % i for i, _ in truth(qv, 5, metric="cosine", live=range(30, 50))])
g = vs.get_nodes(node_ids=["n5", "nope", "n2"]); g2 = vs.get_nodes(filters=MetadataFilters(filters=[F("page", 16)]))
check("llamaindex: get_nodes by ids (in the order asked) and by filters", [n.node_id for n in g] == ["n5", "n2"] and sorted(n.node_id for n in g2) == sorted("n%d" % i for i in range(N) if i % 17 == 16))
vs.delete("doc0"); vs.delete_nodes(node_ids=["n10", "n11"]); vs.delete_nodes(filters=MetadataFilters(filters=[F("page", 16)]))
live = [i for i in range(N) if i >= 12 and i % 17 != 16]; r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=10))
check("llamaindex: delete(ref_doc_id), delete_nodes(node_ids), delete_nodes(filters): %d nodes left, the answers are those of the rest" % len(live), len(vs) == len(live) and r.ids == ["n%d" % i for i, _ in truth(qv, 10, metric="cosine", live=live)])
r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=4, mode=VectorStoreQueryMode.MMR), mmr_prefetch_k=12); near = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=12)).ids
check("llamaindex: the mode mmr gives 4 different nodes out of the 12 nearest, the nearest first; the word-based modes and delete_nodes() with nothing are refused",
      len(set(r.ids)) == 4 and all(i in near for i in r.ids) and r.ids[0] == near[0] and refused(lambda: vs.query(VectorStoreQuery(query_embedding=qv.tolist(), mode=VectorStoreQueryMode.HYBRID))) and refused(lambda: vs.delete_nodes())
      and refused(lambda: vs.add([TextNode(text="x", id_="q")])))
vs.client.close(); vs = SQLiteKcivecVectorStore(db_file=p, table="nodes")
r = vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=10))
check("llamaindex: the database opened again answers the same", r.ids == ["n%d" % i for i, _ in truth(qv, 10, metric="cosine", live=live)])
vs.clear(); check("llamaindex: clear() empties the store", len(vs) == 0 and vs.query(VectorStoreQuery(query_embedding=qv.tolist(), similarity_top_k=3)).ids == []); vs.client.close()
# through VectorStoreIndex, the way a program uses it
p = os.path.join(tmp, "li2.db"); vs = SQLiteKcivecVectorStore(db_file=p, table="nodes")
docs = [LDoc(text=TEXTS[i], metadata={"kind": METAS[i]["kind"], "page": METAS[i]["page"]}, id_="d%d" % i, excluded_embed_metadata_keys=["kind", "page"]) for i in range(60)]
index = VectorStoreIndex.from_documents(docs, storage_context=StorageContext.from_defaults(vector_store=vs), embed_model=LEmb(), transformations=[])
ret = index.as_retriever(similarity_top_k=5).retrieve(QS[0]); tr = truth(vec(QS[0]), 5, metric="cosine", live=range(60))
ret2 = index.as_retriever(similarity_top_k=5, filters=MetadataFilters(filters=[F("kind", "drink")])).retrieve(QS[0])
check("llamaindex: VectorStoreIndex.from_documents over the store, as_retriever with and without filters", len(vs) == 60 and [n.node.get_content() for n in ret] == [TEXTS[i] for i, _ in tr] and len(ret2) == 5 and all(n.node.metadata["kind"] == "drink" for n in ret2))
index.delete_ref_doc("d%d" % tr[0][0], delete_from_docstore=True); vs.client.close()
index2 = VectorStoreIndex.from_vector_store(SQLiteKcivecVectorStore(db_file=p, table="nodes"), embed_model=LEmb()); ret = index2.as_retriever(similarity_top_k=4).retrieve(QS[0])
check("llamaindex: delete_ref_doc removes the document's node; from_vector_store over the database opened again answers the rest", [n.node.get_content() for n in ret] == [TEXTS[i] for i, _ in tr[1:5]])
print("ALL OK (%d checks, %d texts x %d)" % (ok, N, D))
