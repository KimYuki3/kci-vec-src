"""kci_vec.llamaindex.KciVecVectorStore with a toy embedding. Skipped when llama-index-core is not installed.

    KCI_VEC_LIB=... KCI_SPARSE_LIB=... python test_llamaindex.py"""
import os, shutil, sys, tempfile, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.core.schema import Document, TextNode, NodeRelationship, RelatedNodeInfo
    from llama_index.core.vector_stores.types import (FilterCondition, FilterOperator, MetadataFilter, MetadataFilters, VectorStoreQuery,
                                                      VectorStoreQueryMode)
except ImportError:
    print("test_llamaindex.py: skipped (llama-index-core is not installed)")
    sys.exit(0)
from kci_vec.llamaindex import KciVecVectorStore

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += not ok


def refused(fn, what, word=None, exc=(ValueError, TypeError, RuntimeError)):
    try:
        fn(); check(False, what + " (was not refused)")
    except exc as e:
        check(word is None or word in str(e), what + ("" if word is None or word in str(e) else f" (message: {e})"))


def vec(t):
    v = np.zeros(96, dtype=np.float32)
    for w in t.lower().replace(",", " ").replace(".", " ").split(): v[zlib.crc32(w.encode()) % 96] += 1.0
    return v.tolist()


class Words(BaseEmbedding):
    """a text as the bag of its words, each word a fixed slot of 96: texts that share words are near"""
    def _get_text_embedding(self, text): return vec(text)
    def _get_query_embedding(self, query): return vec(query)
    async def _aget_query_embedding(self, query): return vec(query)


def node(id, text, doc=None, **meta):
    n = TextNode(id_=id, text=text, metadata=meta, embedding=vec(text))
    if doc: n.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc)
    return n


def F(*fs, condition=FilterCondition.AND): return MetadataFilters(filters=list(fs), condition=condition)
def f(key, value, op=FilterOperator.EQ): return MetadataFilter(key=key, value=value, operator=op)
def ask(store, text, k=3, **kw): return store.query(VectorStoreQuery(query_embedding=vec(text), similarity_top_k=k, **kw))


# ---- the store by itself
s = KciVecVectorStore()
check(ask(s, "apples").ids == [] and s.get_nodes() == [] and len(s) == 0, "an empty store answers nothing")
s.delete("nothing"); s.delete_nodes(node_ids=["x"])
nodes = [node("a", "red apples and green apples", "fruit.txt", kind="fruit", page=1, tags="x"),
         node("b", "green tea and black tea", "drink.txt", kind="drink", page=2),
         node("c", "black coffee, hot coffee", "drink.txt", kind="drink", page=3),
         node("d", "apple pie with red apples", "fruit.txt", kind="dish", page=4, note=None)]
check(s.add(nodes) == ["a", "b", "c", "d"] and len(s) == 4, "add: the node ids come back")
r = ask(s, "red apples", k=2)
check(r.ids[0] in ("a", "d") and set(r.ids) == {"a", "d"} and r.similarities[0] >= r.similarities[1] > 0.3 and r.nodes[0].node_id == r.ids[0], f"query: the nearest two, best first ({r.ids})")
n = [x for x in r.nodes if x.node_id == "a"][0]
check(n.get_content() == "red apples and green apples" and n.metadata == {"kind": "fruit", "page": 1, "tags": "x"} and n.ref_doc_id == "fruit.txt", "a node comes back with its text, metadata and source")
check(ask(s, "tea", k=9, filters=F(f("kind", "drink"))).ids == ["b", "c"], "filter ==")
check(set(ask(s, "tea", k=9, filters=F(f("page", 2, FilterOperator.GTE), f("page", 4, FilterOperator.LT))).ids) == {"b", "c"}, "filters >= and <, joined by and")
check(set(ask(s, "tea", k=9, filters=F(f("kind", "fruit"), f("page", 4), condition=FilterCondition.OR)).ids) == {"a", "d"}, "joined by or")
check(set(ask(s, "tea", k=9, filters=F(f("kind", "drink"), condition=FilterCondition.NOT)).ids) == {"a", "d"}, "not")
check(set(ask(s, "tea", k=9, filters=F(f("kind", ["fruit", "dish"], FilterOperator.IN))).ids) == {"a", "d"} and set(ask(s, "tea", k=9, filters=F(f("kind", ["fruit", "dish"], FilterOperator.NIN))).ids) == {"b", "c"}, "in, nin")
check(set(ask(s, "tea", k=9, filters=F(f("kind", "drink", FilterOperator.NE))).ids) == {"a", "d"} and ask(s, "tea", k=9, filters=F(f("kind", "rin", FilterOperator.CONTAINS))).ids != [] and set(ask(s, "tea", k=9, filters=F(f("kind", "rui", FilterOperator.TEXT_MATCH))).ids) == {"a"}, "!=, contains, text_match")
check(set(ask(s, "tea", k=9, filters=F(f("tags", None, FilterOperator.IS_EMPTY))).ids) == {"b", "c", "d"}, "is_empty: the nodes without the field")
check(set(ask(s, "tea", k=9, filters=F(F(f("kind", "drink"), f("page", 3)), f("kind", "fruit"), condition=FilterCondition.OR)).ids) == {"a", "c"}, "filters inside filters")
check(ask(s, "tea", k=9, filters=F(f("owner", "nobody"))).ids == [], "a field no node has: nothing passes")
refused(lambda: ask(s, "tea", filters=F(f("kind", "DRINK", FilterOperator.TEXT_MATCH_INSENSITIVE))), "text_match_insensitive is refused by name", "text_match_insensitive")
check(ask(s, "apples", k=9, node_ids=["b", "d", "zzz"]).ids == ["d", "b"], "node_ids narrow the answer")
check(len(ask(s, "apples", k=9, node_ids=[], doc_ids=[]).ids) == 4 and ask(s, "apples", k=9, node_ids=["zzz"]).ids == [], "empty node_ids / doc_ids mean not given (a retriever sends []); ids that are not there answer nothing")
check(set(ask(s, "apples", k=9, doc_ids=["drink.txt"]).ids) == {"b", "c"} and ask(s, "apples", k=9, doc_ids=["none.txt"]).ids == [], "doc_ids narrow the answer")
refused(lambda: s.query(VectorStoreQuery(query_embedding=vec("x"), mode=VectorStoreQueryMode.HYBRID, query_str="x")), "the mode hybrid is refused by name", "hybrid")
refused(lambda: s.query(VectorStoreQuery(query_str="x")), "a query without an embedding is refused", "query_embedding")
refused(lambda: s.query(VectorStoreQuery(query_embedding=[1.0, 2.0])), "an embedding of another length is refused")
refused(lambda: s.add([TextNode(id_="e", text="no vector")]), "a node without an embedding is refused", "embedding")
refused(lambda: s.add([node("e", "nested", extra={"a": 1})]), "metadata that is not flat is refused")
check(len(s) == 4, "the refused calls added nothing")
check([x.node_id for x in s.get_nodes(node_ids=["c", "a", "zzz"])] == ["c", "a"] and {x.node_id for x in s.get_nodes(filters=F(f("kind", "drink")))} == {"b", "c"} and len(s.get_nodes()) == 4, "get_nodes by ids, by filters, all")
s.add([node("a", "yellow bananas", "fruit.txt", kind="fruit", page=9)])
check(len(s) == 4 and ask(s, "yellow bananas", k=1).ids == ["a"] and s.get_nodes(node_ids=["a"])[0].metadata["page"] == 9 and ask(s, "red apples", k=1).ids == ["d"], "a node added again replaces the old one")
s.delete("drink.txt"); check(len(s) == 2 and {x.node_id for x in s.get_nodes()} == {"a", "d"}, "delete(ref_doc_id) removes the document's nodes")
s.add(nodes[1:3]); s.delete_nodes(node_ids=["b"]); s.delete_nodes(filters=F(f("page", 3)))
check({x.node_id for x in s.get_nodes()} == {"a", "d"}, "delete_nodes by ids and by filters")
refused(lambda: s.delete_nodes(), "delete_nodes without anything is refused", "clear")
plain = KciVecVectorStore(); plain.add([TextNode(id_="p1", text="no source, no metadata", embedding=vec("no source"))])
check(ask(plain, "no source", doc_ids=["x"]).ids == [] and ask(plain, "no source").nodes[0].metadata == {} and (plain.delete("x") is None) and len(plain) == 1, "nodes without a source or metadata")

# ---- through LlamaIndex: VectorStoreIndex, a retriever, documents cut into nodes
emb = Words()
docs = [Document(text="Paid leave is ten days after six months. Ask your manager three days ahead.", metadata={"dept": "hr"}, id_="leave"),
        Document(text="Expense reports close at the end of the month. Keep every receipt.", metadata={"dept": "finance"}, id_="expense"),
        Document(text="Meeting rooms are booked in the calendar for two hours at most.", metadata={"dept": "office"}, id_="rooms")]
vs = KciVecVectorStore(key="合言葉 one")
index = VectorStoreIndex.from_documents(docs, storage_context=StorageContext.from_defaults(vector_store=vs), embed_model=emb)
got = index.as_retriever(similarity_top_k=2).retrieve("paid leave days")
check(len(vs) == 3 and got[0].node.ref_doc_id == "leave" and "Paid leave" in got[0].node.get_content() and got[0].score > got[1].score, f"VectorStoreIndex.from_documents + retriever ({got[0].node.ref_doc_id}, {got[0].score:.3f})")
got = index.as_retriever(similarity_top_k=3, filters=F(f("dept", "finance"))).retrieve("paid leave days")
check([g.node.ref_doc_id for g in got] == ["expense"], "the retriever's filters")
index.delete_ref_doc("rooms"); check(len(vs) == 2 and all(g.node.ref_doc_id != "rooms" for g in index.as_retriever(similarity_top_k=3).retrieve("meeting rooms")), "index.delete_ref_doc")
index.insert(Document(text="The parking lot opens at seven.", metadata={"dept": "office"}, id_="parking"))
check(index.as_retriever(similarity_top_k=1).retrieve("parking lot")[0].node.ref_doc_id == "parking", "index.insert")
many = [Document(text=t, id_=f"m{i}") for i, t in enumerate(["red apples and green apples", "green tea and black tea", "black coffee, hot coffee", "apple pie with red apples",
        "a ship sails the green sea", "the sea is cold in winter", "winter tea warms the hands", "hot pie on a cold day", "a red ship and a black ship", "coffee and pie for two"])]
ours = VectorStoreIndex.from_documents(many, storage_context=StorageContext.from_defaults(vector_store=KciVecVectorStore()), embed_model=emb)
theirs = VectorStoreIndex.from_documents(many, embed_model=emb)
same = 0; gap = 0.0; asked = ["red apples", "black tea", "a cold sea in winter", "hot coffee and pie", "green ship"]
for q in asked:
    x = [(g.node.ref_doc_id, g.score) for g in ours.as_retriever(similarity_top_k=4).retrieve(q)]; y = [(g.node.ref_doc_id, g.score) for g in theirs.as_retriever(similarity_top_k=4).retrieve(q)]
    gap = max([gap] + [abs(u[1] - v[1]) for u, v in zip(x, y)])
    same += len(x) == len(y) and all(u[0] == v[0] or abs(u[1] - v[1]) < 1e-6 for u, v in zip(x, y))     # a tie may come in either order
check(same == len(asked) and gap < 1e-4, f"the same answers and scores as LlamaIndex's own store ({same} of {len(asked)} questions, largest score gap {gap:.1e})")

# ---- persist and open again
d = tempfile.mkdtemp()
try:
    p = os.path.join(d, "store"); vs.persist(p)
    raw = b"".join(open(os.path.join(p, n), "rb").read() for n in os.listdir(p) if n != "meta.json")
    check(b"Paid leave" not in raw and b"finance" not in raw and b"expense" not in raw, "persist with a key: texts, metadata and ids are not readable in the folder")
    back = KciVecVectorStore.from_persist_path(p, key="合言葉 one")
    i2 = VectorStoreIndex.from_vector_store(back, embed_model=emb)
    a = [(g.node.node_id, round(g.score, 5)) for g in index.as_retriever(similarity_top_k=3).retrieve("receipts and expense reports")]
    b = [(g.node.node_id, round(g.score, 5)) for g in i2.as_retriever(similarity_top_k=3).retrieve("receipts and expense reports")]
    check(a == b and len(back) == 3 and a[0][1] > 0.3, "opened again: the same answers")
    i2.insert(Document(text="Laptops are replaced every four years.", id_="laptop")); check(len(back) == 4 and i2.as_retriever(similarity_top_k=1).retrieve("laptops replaced")[0].node.ref_doc_id == "laptop", "and takes more documents")
    refused(lambda: KciVecVectorStore.from_persist_path(p), "without the key: refused", "key")
    refused(lambda: KciVecVectorStore.from_persist_path(p, key="wrong"), "a wrong key: refused")
    p2 = os.path.join(d, "plain"); s.persist(p2); b2 = KciVecVectorStore.from_persist_path(p2)
    check({x.node_id for x in b2.get_nodes()} == {"a", "d"} and ask(b2, "yellow bananas", k=1).ids == ["a"], "persist without a key and open again")
    p3 = os.path.join(d, "empty"); KciVecVectorStore().persist(p3); check(not os.path.exists(p3), "an empty store writes nothing")
    from kci_vec.text import TextIndex
    t = TextIndex(mode="sparse", sparse="bm25", verbose=False); t.add(["some words"]); p4 = os.path.join(d, "other"); t.save(p4)
    refused(lambda: KciVecVectorStore.from_persist_path(p4), "a folder of another kind of index is refused", "not saved by")
    refused(lambda: s.persist(p2, fs=object()), "persist through fsspec is refused", "fs=")
finally:
    shutil.rmtree(d, ignore_errors=True)
s.clear(); check(len(s) == 0 and ask(s, "apples").ids == [], "clear")

def vec2(t):
    """vec with a little of its own for every text: no two texts are equally near anything (ties would be chosen in any order)"""
    return (np.array(vec(t), dtype=np.float32) + 0.05 * np.random.default_rng(zlib.crc32(t.encode())).random(96, dtype=np.float32)).tolist()
class Words2(Words):
    def _get_text_embedding(self, text): return vec2(text)
    def _get_query_embedding(self, query): return vec2(query)
    async def _aget_query_embedding(self, query): return vec2(query)
def node2(id, text, **meta): return TextNode(id_=id, text=text, metadata=meta, embedding=vec2(text))
def ask2(store, text, k=3, **kw): return store.query(VectorStoreQuery(query_embedding=vec2(text), similarity_top_k=k, **kw))
def mmr_ref(texts, q, k, lam, fetch):
    """the same choice worked out here from the vectors given: the fetch nearest, then one by one"""
    m = np.array([vec2(t) for t in texts.values()], dtype=np.float64); m /= np.linalg.norm(m, axis=1, keepdims=True)
    qv = np.array(vec2(q), dtype=np.float64); qv /= np.linalg.norm(qv); near = m @ qv; names = list(texts)
    cand = sorted(range(len(names)), key=lambda i: -near[i])[:fetch]; chosen = [cand[0]]; rest = cand[1:]
    while rest and len(chosen) < k:
        j = max(rest, key=lambda i: lam * near[i] - (1 - lam) * max(m[i] @ m[c] for c in chosen)); chosen.append(j); rest.remove(j)
    return [names[i] for i in chosen], [float(near[i]) for i in chosen]
def mmr(store, text, k=3, **kw): return store.query(VectorStoreQuery(query_embedding=vec2(text), similarity_top_k=k, mode=VectorStoreQueryMode.MMR), **kw)
T = {"a1": "red apples from the north orchard", "a2": "red apples from the south orchard", "a3": "red apples from the east orchard",
     "p": "apple pie baked with red apples and sugar", "j": "apple juice pressed in autumn", "t": "green tea and black tea", "c": "hot black coffee"}
rng = np.random.default_rng(5)
for i in range(60): T[f"x{i}"] = " ".join(rng.choice(["red", "apples", "pie", "tea", "juice", "orchard", "sugar", "north", "river", "stone", "cloud", "paper", "wheel", "lamp"], size=5).tolist()) + f" w{i}"
m = KciVecVectorStore(); m.add([node2(i, t, kind="x" if i.startswith("x") else "named") for i, t in T.items()])
plain3 = ask2(m, "red apples from the orchard", k=3).ids
check(set(plain3) == {"a1", "a2", "a3"}, f"the plain order answers three texts that are nearly the same ({plain3})")
r = mmr(m, "red apples from the orchard", k=3, mmr_threshold=0.3)
check(r.ids[0] == plain3[0] and len(set(r.ids) & {"a1", "a2", "a3"}) < 3 and len(r.ids) == 3, f"mmr: the nearest first, then not all three of them ({r.ids})")
bad = 0
for q in ("red apples orchard", "apple pie sugar", "black tea", "river stone cloud", "juice in autumn"):
    for k, lam, kw, fetch in ((3, 0.3, {}, 12), (5, 0.5, {}, 20), (4, 0.0, {"mmr_prefetch_k": 9}, 9), (4, 0.7, {"mmr_prefetch_factor": 2}, 8), (6, 1.0, {}, 24)):
        got = mmr(m, q, k=k, mmr_threshold=lam, **kw); want, sims = mmr_ref(T, q, k, lam, fetch)
        if got.ids != want or not np.allclose(got.similarities, sims, atol=2e-3): bad += 1; print("  ", q, k, lam, got.ids, want)
check(bad == 0, f"mmr: the same choice and scores as worked out from the vectors, 25 questions and settings ({bad} differ)")
check(mmr(m, "red apples orchard", k=5, mmr_threshold=1.0).ids == ask2(m, "red apples orchard", k=5).ids, "mmr_threshold 1 is the plain order")
check(mmr(m, "red apples orchard", k=5).ids == mmr_ref(T, "red apples orchard", 5, 0.5, 20)[0], "without mmr_threshold: 0.5")
got = m.query(VectorStoreQuery(query_embedding=vec2("red apples"), similarity_top_k=4, mode=VectorStoreQueryMode.MMR, filters=F(f("kind", "named"))), mmr_threshold=0.2).ids
check(len(got) == 4 and all(not i.startswith("x") for i in got), f"mmr with filters: only nodes that pass ({got})")
check(len(mmr(m, "red apples", k=500).ids) == len(T) and mmr(m, "red apples", k=1).ids == ask2(m, "red apples", k=1).ids, "mmr: k above the number of nodes, k = 1")
refused(lambda: mmr(m, "x", mmr_threshold=1.5), "mmr_threshold above 1 is refused", "mmr_threshold")
refused(lambda: mmr(m, "x", mmr_prefetch_factor=0.5), "mmr_prefetch_factor below 1 is refused", "mmr_prefetch")
for i in ("a2", "x3", "x40"): del T[i]
m.delete_nodes(node_ids=["a2", "x3", "x40"]); T["new"] = "red apples kept in a cold cellar"; m.add([node2("new", T["new"], kind="named")])
T["a1"] = "red apples sold at the market"; m.add([node2("a1", T["a1"], kind="named")])
bad = 0
for q in ("red apples orchard", "apple pie sugar", "black tea", "cold cellar market"):
    got = mmr(m, q, k=4, mmr_threshold=0.4); want, sims = mmr_ref(T, q, 4, 0.4, 16)
    if got.ids != want or not np.allclose(got.similarities, sims, atol=2e-3): bad += 1; print("  ", q, got.ids, want)
check(bad == 0, f"mmr after nodes were deleted, added and replaced: still the same choice ({bad} differ)")
d = tempfile.mkdtemp(prefix="kv_li_mmr_")
try:
    m.persist(os.path.join(d, "s")); m2 = KciVecVectorStore.from_persist_path(os.path.join(d, "s"))
    check(mmr(m2, "red apples orchard", k=4, mmr_threshold=0.4).ids == mmr(m, "red apples orchard", k=4, mmr_threshold=0.4).ids, "mmr on a store opened again")
finally:
    shutil.rmtree(d, ignore_errors=True)
ix = VectorStoreIndex.from_vector_store(m, embed_model=Words2())
got = [g.node.node_id for g in ix.as_retriever(similarity_top_k=4, vector_store_query_mode="mmr", vector_store_kwargs={"mmr_threshold": 0.4}).retrieve("red apples orchard")]
check(got == mmr_ref(T, "red apples orchard", 4, 0.4, 16)[0], f"as_retriever(vector_store_query_mode='mmr') ({got})")

def hy(store, text, k=3, mode=VectorStoreQueryMode.HYBRID, emb=True, q=None, **kw):
    return store.query(VectorStoreQuery(query_embedding=vec(q or text) if emb else None, query_str=text, similarity_top_k=k, mode=mode, **kw))
H = {"apple": ("red apples from the orchard", "fruit"), "part": ("spare part number KX-204B, see the invoice", "office"), "tea": ("green tea and black tea", "drink"),
     "leave": ("有給休暇は入社半年後に10日付与されます", "office"), "coffee": ("hot black coffee in the morning", "drink"), "pie": ("apple pie with sugar", "fruit")}
for lang in ("ja", "en"):
    w = KciVecVectorStore(words=True, lang=lang); w.add([node(i, t, kind=kd) for i, (t, kd) in H.items()])
    plain = KciVecVectorStore(); plain.add([node(i, t, kind=kd) for i, (t, kd) in H.items()])
    a, b = ask(w, "black tea", k=4), ask(plain, "black tea", k=4)
    check(a.ids == b.ids and np.allclose(a.similarities, b.similarities, atol=1e-5), f"[{lang}] words=True, the default mode: the same answers and scores as a store without the words")
    check(hy(w, "KX-204B", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["part"] and hy(w, "KX-204B", k=1, mode=VectorStoreQueryMode.SPARSE).ids == ["part"], f"[{lang}] text_search / sparse: found by the word as written, with or without an embedding")
    check(hy(w, "有給休暇", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["leave"], f"[{lang}] text_search: Japanese words")
    r = hy(w, "KX-204B", k=3, q="black tea")                 # the words say "part", the embedding says "tea"
    check(set(r.ids[:2]) == {"part", "tea"} and len(r.ids) == 3, f"[{lang}] hybrid: the best of the words and the best of the embedding lead ({r.ids})")
    check(hy(w, "KX-204B", k=3, q="black tea", alpha=1.0).ids == ask(w, "black tea", k=3).ids, f"[{lang}] hybrid, alpha 1: the embedding alone")
    check(hy(w, "KX-204B", k=3, q="black tea", alpha=0.0).ids == hy(w, "KX-204B", k=3, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids, f"[{lang}] hybrid, alpha 0: the words alone")
    check(hy(w, "KX-204B", k=3, q="black tea", filters=F(f("kind", "drink"))).ids[0] == "tea" and "part" not in hy(w, "KX-204B", k=3, q="black tea", filters=F(f("kind", "drink"))).ids, f"[{lang}] hybrid with filters")
    check(w.client.w_dense == 0.4, f"[{lang}] the weight inside is as it was after the calls")
    got = w.query(VectorStoreQuery(query_embedding=vec("red apples orchard"), similarity_top_k=2, mode=VectorStoreQueryMode.MMR), mmr_threshold=0.5).ids
    check(got[0] == "apple" and len(got) == 2, f"[{lang}] mmr on a store with the words ({got})")
    refused(lambda: hy(w, "x", alpha=1.5), f"[{lang}] alpha above 1 is refused", "alpha")
    refused(lambda: w.query(VectorStoreQuery(query_embedding=vec("x"), mode=VectorStoreQueryMode.HYBRID)), f"[{lang}] hybrid without query_str is refused", "query_str")
    refused(lambda: hy(w, "tea", emb=False), f"[{lang}] hybrid without an embedding is refused", "query_embedding")
    refused(lambda: w.query(VectorStoreQuery(query_embedding=vec("x"), query_str="x", mode=VectorStoreQueryMode.SEMANTIC_HYBRID)), f"[{lang}] the mode semantic_hybrid is refused by name", "semantic_hybrid")
    refused(lambda: hy(plain, "tea"), f"[{lang}] a store without the words refuses hybrid and says how to make one", "words=True")
    w.add([node("part", "spare part number ZZ-9, see the invoice", kind="office")]); w.delete_nodes(node_ids=["coffee"])
    check(hy(w, "KX-204B", k=3, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == [] and hy(w, "ZZ-9", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["part"]
          and "coffee" not in hy(w, "coffee", k=6, q="hot black coffee").ids, f"[{lang}] a node replaced or deleted: its old words are gone")
    d = tempfile.mkdtemp(prefix="kv_li_hy_")
    try:
        w.persist(os.path.join(d, "s")); raw = b"".join(open(os.path.join(d, "s", x), "rb").read() for x in os.listdir(os.path.join(d, "s")))
        w2 = KciVecVectorStore.from_persist_path(os.path.join(d, "s"))
        check(hy(w2, "ZZ-9", k=3, q="black tea").ids == hy(w, "ZZ-9", k=3, q="black tea").ids and hy(w2, "有給休暇", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["leave"], f"[{lang}] a store with the words, saved and opened again: the same answers")
        w2.add([node("new", "a brand new stapler", kind="office")]); check(hy(w2, "stapler", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["new"], f"[{lang}] and takes more nodes")
        w2.clear(); w2.add([node("only", "one lonely lighthouse")]); check(hy(w2, "lighthouse", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["only"], f"[{lang}] clear() keeps the kind of the store")
        k = KciVecVectorStore(words=True, lang=lang, key="a key"); k.add([node(i, t, kind=kd) for i, (t, kd) in H.items()]); k.persist(os.path.join(d, "k"))
        raw = b"".join(open(os.path.join(d, "k", x), "rb").read() for x in os.listdir(os.path.join(d, "k")))
        check(b"KX-204B" not in raw and b"orchard" not in raw and "有給".encode() not in raw, f"[{lang}] with a key: the texts and words are not readable in the folder")
        check(hy(KciVecVectorStore.from_persist_path(os.path.join(d, "k"), key="a key"), "KX-204B", k=1, mode=VectorStoreQueryMode.TEXT_SEARCH, emb=False).ids == ["part"], f"[{lang}] and opens with the key")
    finally:
        shutil.rmtree(d, ignore_errors=True)
w = KciVecVectorStore(words=True, lang="en")
ix = VectorStoreIndex([TextNode(id_=i, text=t) for i, (t, kd) in H.items()], storage_context=StorageContext.from_defaults(vector_store=w), embed_model=Words())
got = [g.node.node_id for g in ix.as_retriever(similarity_top_k=2, vector_store_query_mode="hybrid", alpha=0.5).retrieve("KX-204B invoice")]
check(got[0] == "part", f"as_retriever(vector_store_query_mode='hybrid') ({got})")
got = [g.node.node_id for g in ix.as_retriever(similarity_top_k=1, vector_store_query_mode="text_search").retrieve("KX-204B")]
check(got == ["part"], f"as_retriever(vector_store_query_mode='text_search') ({got})")

print("test_llamaindex.py: " + ("all OK" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
