"""kci_vec.langchain.KciVecStore with a toy embedding. Skipped when langchain-core is not installed.

    KCI_VEC_LIB=... KCI_SPARSE_LIB=... python test_langchain.py"""
import os, shutil, sys, tempfile, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
except ImportError:
    print("test_langchain.py: skipped (langchain-core is not installed)")
    sys.exit(0)
from kci_vec.langchain import KciVecStore

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += not ok


def refused(fn, what, word=None, exc=(ValueError, TypeError)):
    try:
        fn(); check(False, what + " (was not refused)")
    except exc as e:
        check(word is None or word in str(e), what + ("" if word is None or word in str(e) else f" (message: {e})"))


class Words(Embeddings):
    """a text as the bag of its words, each word a fixed slot of 96: texts that share words are near"""
    calls = 0

    def _one(self, t):
        v = np.zeros(96, dtype=np.float32)
        for w in t.lower().replace(",", " ").replace(".", " ").split(): v[zlib.crc32(w.encode()) % 96] += 1.0
        return v.tolist()

    def embed_documents(self, texts): Words.calls += 1; return [self._one(t) for t in texts]

    def embed_query(self, text): return self._one(text)


emb = Words()
texts = ["red apples in the market", "green tea from the hills", "a ship crossing the sea", "apples baked in a pie", "tea with milk and sugar"]
metas = [{"kind": "fruit", "page": 1}, {"kind": "drink", "page": 2}, {"kind": "travel", "page": 3, "tags": ["sea", "ship"]}, {"kind": "fruit", "page": 4}, {"kind": "drink", "page": 5}]

s = KciVecStore.from_texts(texts, emb, metadatas=metas, ids=["a", "b", "c", "d", "e"])
check(len(s) == 5 and s.embeddings is emb, "from_texts")
d = s.similarity_search("green tea hills", k=1)
check(len(d) == 1 and isinstance(d[0], Document) and d[0].page_content == texts[1] and d[0].metadata == metas[1] and d[0].id == "b", "similarity_search: a Document with its text, metadata and id")
ws = s.similarity_search_with_score("red apples in the market", k=5)
check(ws[0][0].id == "a" and abs(ws[0][1] - 1.0) < 0.02 and all(ws[i][1] >= ws[i + 1][1] for i in range(4)) and ws[-1][1] < 0.5, f"with_score: the same text scores 1, best first ({[round(x, 2) for _, x in ws]})")
check([x.id for x in s.similarity_search("apples tea", k=5, filter={"kind": "drink"})] and {x.id for x in s.similarity_search("apples tea", k=5, filter={"kind": "drink"})} == {"b", "e"}, "filter as a condition on the metadata")
check({x.id for x in s.similarity_search("apples tea ship", k=5, filter={"page": {"$gte": 3}, "kind": {"$ne": "drink"}})} == {"c", "d"}, "a range and $ne")
check({x.id for x in s.similarity_search("apples tea ship", k=5, filter={"tags": "ship"})} == {"c"}, "a list in the metadata matches by its items")
check({x.id for x in s.similarity_search("apples tea ship", k=5, filter=lambda m: m.get("page", 0) % 2 == 1)} == {"a", "c", "e"}, "filter as a function of the metadata")
refused(lambda: s.similarity_search("apples", filter={"knd": "fruit"}), "a mistyped metadata name is said", "'kind'")
refused(lambda: s.similarity_search("apples", filter="kind=fruit"), "a filter that is neither a dict nor a function")
rs = s.similarity_search_with_relevance_scores("red apples in the market", k=2)
check(rs[0][0].id == "a" and 0.0 <= rs[1][1] <= rs[0][1] <= 1.0, "relevance scores lie in 0..1")
r = s.as_retriever(search_kwargs={"k": 2, "filter": {"kind": "fruit"}})
check({x.id for x in r.invoke("apples")} == {"a", "d"}, "as_retriever, with a filter")

# ids: made when not given; the same id replaces
new = s.add_texts(["coffee beans roasted dark"], [{"kind": "drink", "page": 6}])
check(len(new) == 1 and len(new[0]) >= 32 and len(s) == 6 and s.similarity_search("coffee beans", k=1)[0].id == new[0], "an id is made when none is given")
s.add_texts(["green tea, second flush"], [{"kind": "drink", "page": 20}], ids=["b"])
g = s.get_by_ids(["b", "nobody", "a"])
check(len(s) == 6 and [x.id for x in g] == ["b", "a"] and g[0].page_content == "green tea, second flush" and g[0].metadata == {"kind": "drink", "page": 20}, "the same id replaces the text and its metadata; get_by_ids skips an unknown id")
check(s.add_texts(["x one", "x two"], ids=["dup", "dup"]) == ["dup", "dup"] and s.get_by_ids(["dup"])[0].page_content == "x two" and len(s) == 7, "an id given twice in one call: the last text stays")
docs = [Document(page_content="honey from the mountain", metadata={"kind": "food"}, id="h"), Document(page_content="salt from the sea", metadata={})]
got = s.add_documents(docs)
check(got[0] == "h" and len(got) == 2 and len(s) == 9 and s.get_by_ids([got[1]])[0].metadata == {}, "add_documents: ids of the documents are kept, others made")
check(s.delete(["dup", "h"]) is True and s.delete(["h"]) is False and len(s) == 7 and s.get_by_ids(["h"]) == [], "delete: True when all were there")
refused(lambda: s.delete(), "delete without ids")
refused(lambda: s.add_texts(["x"], [{"when": {"y": 2026}}]), "metadata that a condition cannot ask for is refused, with its name", "when")
refused(lambda: s.add_texts(["x", "y"], [{"a": 1}]), "one metadata for two texts")
refused(lambda: s.add_texts(["x", "y"], ids=["only"]), "one id for two texts")
refused(lambda: KciVecStore(object()), "an embedding without embed_documents")
check(len(s) == 7, "the refused calls added nothing")
check(KciVecStore(emb).similarity_search("anything") == [] and s.add_texts([]) == [], "an empty store answers nothing; adding nothing is fine")

# the embedding fails (a network error): the store is as it was, also the texts the call would have replaced
class Away(Words):
    down = False
    def embed_documents(self, texts):
        if Away.down: raise ConnectionError("the embedding service is away")
        return super().embed_documents(texts)
aw = Away(); f = KciVecStore.from_texts(["red apples", "green tea"], aw, ids=["a", "b"], metadatas=[{"n": 1}, {"n": 2}])
Away.down = True
try: f.add_texts(["new apples", "a new one"], ids=["a", "c"]); went = True
except ConnectionError: went = False
Away.down = False
check(not went and len(f) == 2 and f.get_by_ids(["a"])[0].page_content == "red apples" and f.get_by_ids(["a"])[0].metadata == {"n": 1} and f.similarity_search("red apples", k=1)[0].id == "a",
      "a failing embedding leaves the store unchanged (the text to be replaced is still there)")
f.add_texts(["new apples", "a new one"], ids=["a", "c"]); check(len(f) == 3 and f.get_by_ids(["a"])[0].page_content == "new apples", "and the same call goes through afterwards")
refused(lambda: f.delete("abc"), "delete with one string instead of a list")
refused(lambda: f.add_texts("hello"), "add_texts with one string instead of a list")
check(len(f) == 3, "both left the store as it was")

mm = KciVecStore.from_texts(["red apples red apples", "red apples red apples pie", "red apples red apples tart", "green tea leaves", "red wine"], Words(),
                            ids=["a1", "a2", "a3", "tea", "wine"], metadatas=[{"n": 1}, {"n": 2}, {"n": 3}, {"n": 4}, {"n": 5}])
qv = Words().embed_query("red apples")
byv = mm.similarity_search_with_score_by_vector(qv, k=3); byq = mm.similarity_search_with_score("red apples", k=3)
check([d.id for d, _ in byv] == [d.id for d, _ in byq] and all(abs(a[1] - b[1]) < 1e-6 for a, b in zip(byv, byq)) and byv[0][0].id == "a1" and byv[0][0].metadata == {"n": 1},
      "similarity_search_by_vector: the same answers and scores as the question in words")
check([d.id for d in mm.similarity_search_by_vector(np.asarray(qv), k=2, filter={"n": {"$gte": 4}})] == ["wine", "tea"],
      "by vector with a filter")
check([d.id for d in mm.similarity_search("green tea", k=1)] == ["tea"], "a question in words after one by vector is its own question")
plain = [d.id for d in mm.similarity_search("red apples", k=3)]
mmr = [d.id for d in mm.max_marginal_relevance_search("red apples", k=3, fetch_k=5, lambda_mult=0.3)]
check(plain[0] == "a1" and set(plain) == {"a1", "a2", "a3"}, f"plain order: the three alike texts ({plain})")
check(mmr[0] == "a1" and "wine" in mmr and len(set(mmr)) == 3, f"MMR: the nearest first, then one that is unlike it ({mmr})")
check([d.id for d in mm.max_marginal_relevance_search("red apples", k=3, fetch_k=5, lambda_mult=1.0)] == plain, "lambda_mult 1 is the plain order")
check([d.id for d in mm.max_marginal_relevance_search("red apples", k=2, fetch_k=5, filter={"n": {"$lte": 3}})][0] == "a1" and len(mm.max_marginal_relevance_search("red apples", k=9, fetch_k=2)) == 5, "MMR with a filter; k above fetch_k and above the store")
r = mm.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 5, "lambda_mult": 0.3}).invoke("red apples")
check([d.id for d in r][0] == "a1" and len(r) == 2 and r[1].id not in ("a2", "a3"), f"as_retriever(search_type='mmr') ({[d.id for d in r]})")
refused(lambda: mm.max_marginal_relevance_search("red apples", lambda_mult=1.5), "lambda_mult above 1 is refused", "lambda_mult")
refused(lambda: mm.similarity_search_by_vector([float("nan")] * 96), "a vector with NaN is refused", "NaN")
refused(lambda: mm.similarity_search_by_vector(qv[:10]), "a vector of another length is refused")
check(KciVecStore(Words()).max_marginal_relevance_search("x") == [] and KciVecStore(Words()).similarity_search_by_vector(qv) == [], "an empty store answers []")
check(bool(KciVecStore(Words())) and len(KciVecStore(Words())) == 0, "an empty store is not False (store or default keeps it)")

W = Words(); tx = ["red apples", "green tea leaves", "black coffee"]; vs_ = [W.embed_query(t) for t in tx]; Words.calls = 0
fe = KciVecStore.from_embeddings(list(zip(tx, vs_)), W, metadatas=[{"n": 1}, {"n": 2}, {"n": 3}], ids=["a", "b", "c"])
check(Words.calls == 0 and len(fe) == 3 and fe.similarity_search("green tea", k=1)[0].id == "b" and fe.similarity_search("coffee", k=3, filter={"n": {"$lte": 2}})[0].id in ("a", "b"),
      "from_embeddings: the embedding is not called for the texts, and a question in words finds them")
ft = KciVecStore.from_texts(tx, Words(), ids=["a", "b", "c"])
x = fe.similarity_search_with_score("red apples and tea", k=3); y = ft.similarity_search_with_score("red apples and tea", k=3)
check([d.id for d, _ in x] == [d.id for d, _ in y] and all(abs(p[1] - q[1]) < 1e-6 for p, q in zip(x, y)), "the same answers and scores as the same texts through from_texts")
Words.calls = 0; got = fe.add_embeddings([("yellow bananas", W.embed_query("yellow bananas")), ("red wine", np.asarray(W.embed_query("red wine")))], ids=["a", None])
check(Words.calls == 0 and got[0] == "a" and len(got[1]) == 36 and len(fe) == 4 and fe.get_by_ids(["a"])[0].page_content == "yellow bananas" and fe.similarity_search("bananas", k=1)[0].id == "a"
      and fe.get_by_ids(["a"])[0].metadata == {}, "add_embeddings: an id that is there is replaced, a missing id is made")
# the vector decides, not the text: a text stored under the vector of another text is found by that one
odd = KciVecStore.from_embeddings([("same words", W.embed_query("red apples")), ("same words", W.embed_query("green tea leaves"))], W, ids=["p", "q"])
check(len(odd) == 2 and odd.similarity_search("red apples", k=1)[0].id == "p" and odd.similarity_search("green tea leaves", k=1)[0].id == "q", "one text with two vectors: each id keeps its own vector")
refused(lambda: fe.add_embeddings([("short", [1.0, 2.0])]), "a vector of another length is refused", "numbers")
refused(lambda: fe.add_embeddings([("nan", [float("nan")] * 96)]), "a vector with NaN is refused", "NaN")
refused(lambda: fe.add_embeddings([("a", [1.0] * 96), ("b", [1.0] * 95)]), "vectors of two lengths are refused")
refused(lambda: fe.add_embeddings(["only a text"]), "something that is not a (text, vector) pair is refused", "pairs")
refused(lambda: fe.add_embeddings([("x", vs_[0])], ids=["a", "b"]), "two ids for one pair are refused")
check(len(fe) == 4 and fe.add_embeddings([]) == [], "the refused calls added nothing; no pairs, no ids")
d = tempfile.mkdtemp()
try:
    fe.save_local(d, key="k1"); fb = KciVecStore.load_local(d, W, key="k1")
    check(len(fb) == 4 and fb.similarity_search("bananas", k=1)[0].id == "a" and fb.add_embeddings([("more tea", W.embed_query("more tea"))], ids=["t"]) == ["t"] and len(fb) == 5, "saved, opened again, and add_embeddings goes on")
finally:
    shutil.rmtree(d, ignore_errors=True)

# save / load, plain and with a key
for key in (None, "合言葉"):
    dpath = tempfile.mkdtemp()
    try:
        s.save_local(dpath, key=key)
        raw = b"".join(open(os.path.join(dpath, n), "rb").read() for n in os.listdir(dpath))
        check((b"red apples" in raw) == (key is None) and (b"travel" in raw) == (key is None), "saved " + ("plain" if key is None else "with a key: neither texts nor metadata can be read in the folder"))
        t = KciVecStore.load_local(dpath, emb, key=key)
        a1 = [(x.id, round(sc, 4)) for x, sc in s.similarity_search_with_score("apples tea ship", k=7)]
        a2 = [(x.id, round(sc, 4)) for x, sc in t.similarity_search_with_score("apples tea ship", k=7)]
        check(len(t) == 7 and a1 == a2 and t.get_by_ids(["c"])[0].metadata == metas[2], "loaded: the same answers, scores and metadata")
        t.add_texts(["a new text about ships"], ids=["n"]); check(t.similarity_search("new text ships", k=1)[0].id == "n" and t.delete(["a"]), "a loaded store takes add and delete")
        if key:
            refused(lambda: KciVecStore.load_local(dpath, emb), "an encrypted store without the key", exc=RuntimeError)
            refused(lambda: KciVecStore.load_local(dpath, emb, key="wrong"), "an encrypted store with a wrong key", exc=RuntimeError)
    finally:
        shutil.rmtree(dpath, ignore_errors=True)

print("test_langchain.py:", "all OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
