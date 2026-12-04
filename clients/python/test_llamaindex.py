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
refused(lambda: s.query(VectorStoreQuery(query_embedding=vec("x"), mode=VectorStoreQueryMode.MMR)), "the mode mmr is refused by name", "mmr")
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

print("test_llamaindex.py: " + ("all OK" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
