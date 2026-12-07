"""kci_vec.faiss and kci_vec.chroma: the same calls as faiss / chromadb, the exact answers.
Runs alone (python test_compat.py). With faiss-cpu or chromadb installed, the answers are compared with theirs too:
faiss' flat indexes must give the same ids and scores; Chroma (approximate) must never be nearer than us."""
import os, sys, tempfile, shutil, warnings
import numpy as np

from kci_vec import faiss as kf
from kci_vec import chroma as kc

rng = np.random.default_rng(7)
fails = 0


def check(cond, what):
    global fails
    if not cond:
        fails += 1; print("FAIL", what)


def brute(X, Q, k, metric):
    if metric == "l2": S = ((Q[:, None, :].astype(np.float64) - X[None].astype(np.float64)) ** 2).sum(-1); order = np.argsort(S, 1, kind="stable")
    else:
        if metric == "cosine":
            X = X / np.linalg.norm(X, axis=1, keepdims=True); Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        S = Q.astype(np.float64) @ X.T.astype(np.float64); order = np.argsort(-S, 1, kind="stable")
    return order[:, :k], np.take_along_axis(S, order[:, :k], 1)


def same_sets(got, true_ids, true_s, X, Q, metric, what):
    """got: lists of ids per query. Ties at the 10th place may differ: compare the k-th score."""
    for r, g in enumerate(got):
        g = [i for i in g if i >= 0]
        if len(g) != len(true_ids[r]): check(False, f"{what}: query {r} got {len(g)} of {len(true_ids[r])}"); return
        if set(g) == set(true_ids[r].tolist()): continue
        # a tie at the edge is fine: every returned row must be at least as near as the true k-th
        _, s = brute(X[np.array(g)], Q[r:r + 1], len(g), metric)
        kth = true_s[r, -1]; worst = s[0, -1]
        ok = worst <= kth + 1e-4 * (1 + abs(kth)) if metric == "l2" else worst >= kth - 1e-4 * (1 + abs(kth))
        check(ok, f"{what}: query {r} returned a row worse than the true k-th ({worst} vs {kth})")


# ---------------- faiss ----------------
N, D, K = 3000, 48, 10
X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((25, D)).astype(np.float32)
for cls, metric in ((kf.IndexFlatL2, "l2"), (kf.IndexFlatIP, "ip")):
    ix = cls(D); ix.add(X[:2000]); ix.add(X[2000:])
    check(ix.ntotal == N, "faiss ntotal")
    Dm, Im = ix.search(Q, K)
    check(Dm.shape == (25, K) and Im.dtype == np.int64 and Dm.dtype == np.float32, "faiss shapes / dtypes")
    ti, ts = brute(X, Q, K, metric)
    same_sets(Im, ti, ts, X, Q, metric, f"faiss {cls.__name__}")
    check(np.allclose(Dm, ts, rtol=1e-4, atol=1e-3), f"faiss {cls.__name__} scores")
    # k larger than ntotal: -1 and the largest float
    small = cls(D); small.add(X[:3])
    d2, i2 = small.search(Q[:2], 5)
    check((i2[:, 3:] == -1).all() and (np.abs(d2[:, 3:]) == np.finfo(np.float32).max).all(), "faiss padding")
    # remove_ids renumbers a flat index
    n = ix.remove_ids(np.array([0, 1, 2], dtype=np.int64))
    check(n == 3 and ix.ntotal == N - 3, "faiss remove_ids count")
    _, I3 = ix.search(Q, K)
    ti3, ts3 = brute(X[3:], Q, K, metric)
    same_sets(I3, ti3, ts3, X[3:], Q, metric, f"faiss {cls.__name__} after remove (renumbered)")
    check(np.allclose(ix.reconstruct(0), X[3]), "faiss reconstruct after remove")
    check(np.allclose(ix.reconstruct_n(0, 4), X[3:7]), "faiss reconstruct_n")

# IndexIDMap, HNSW and IVF names, write / read
idm = kf.IndexIDMap(kf.IndexFlatIP(D)); ids = np.arange(N, dtype=np.int64) * 7 + 5
idm.add_with_ids(X, ids)
_, Ii = idm.search(Q, K); ti, ts = brute(X, Q, K, "ip")
same_sets([[(i - 5) // 7 for i in row] for row in Ii], ti, ts, X, Q, "ip", "faiss IndexIDMap")
idm.remove_ids(kf.IDSelectorRange(5, 5 + 7 * 100))
check(idm.ntotal == N - 100, "faiss IDSelectorRange")
try: kf.IndexFlatL2(D).add_with_ids(X[:2], np.array([1, 2])); check(False, "faiss flat add_with_ids should raise")
except RuntimeError: pass
h = kf.IndexHNSWFlat(D, 32); h.hnsw.efSearch = 8; h.add(X)
_, Ih = h.search(Q, K); ti, ts = brute(X, Q, K, "l2"); same_sets(Ih, ti, ts, X, Q, "l2", "faiss IndexHNSWFlat (exact)")
iv = kf.IndexIVFFlat(kf.IndexFlatL2(D), D, 64); iv.train(X); iv.nprobe = 1; iv.add(X)
_, Iv = iv.search(Q, K); same_sets(Iv, ti, ts, X, Q, "l2", "faiss IndexIVFFlat (exact)")
tmp = tempfile.mkdtemp()
try:
    for ixw in (h, idm):
        p = os.path.join(tmp, "a.index"); kf.write_index(ixw, p); r = kf.read_index(p)
        a = ixw.search(Q, K); b = r.search(Q, K)
        check(type(r).__name__ == type(ixw).__name__ and (a[1] == b[1]).all() and np.allclose(a[0], b[0]), f"faiss write/read {type(ixw).__name__}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
Xn = X.copy(); kf.normalize_L2(Xn); check(np.allclose(np.linalg.norm(Xn, axis=1), 1, atol=1e-5), "faiss normalize_L2")

try:
    import faiss as real
except ImportError:
    real = None
if real is not None:
    for metric in ("l2", "ip"):
        a = (real.IndexFlatL2 if metric == "l2" else real.IndexFlatIP)(D); a.add(X)
        b = (kf.IndexFlatL2 if metric == "l2" else kf.IndexFlatIP)(D); b.add(X)
        Da, Ia = a.search(Q, K); Db, Ib = b.search(Q, K)
        check((Ia == Ib).mean() > 0.99 and np.allclose(Da, Db, rtol=1e-4, atol=1e-3), f"same answers as the real faiss ({metric})")
    print("compared with faiss", real.__version__)

# ---------------- chroma ----------------
def chroma_suite(make_client, label):
    c = make_client()
    for space in ("l2", "cosine", "ip"):
        col = c.create_collection(f"t-{space}", metadata={"hnsw:space": space})
        ids = [f"id{i}" for i in range(N)]
        metas = [{"g": i % 3, "tag": ["a", "b"][i % 2]} if i % 5 else None for i in range(N)]
        docs = [f"text {i} {'apple' if i % 4 == 0 else 'pear'}" for i in range(N)]
        col.add(ids=ids[:1000], embeddings=X[:1000], metadatas=metas[:1000], documents=docs[:1000])
        col.add(ids=ids[1000:], embeddings=X[1000:].tolist(), metadatas=metas[1000:], documents=docs[1000:])
        check(col.count() == N, f"chroma count {space}")
        r = col.query(query_embeddings=Q, n_results=K)
        check(len(r["ids"]) == len(Q) and len(r["ids"][0]) == K and r["embeddings"] is None, f"chroma query shapes {space}")
        ti, ts = brute(X, Q, K, space)
        same_sets([[int(i[2:]) for i in row] for row in r["ids"]], ti, ts, X, Q, space, f"chroma {space}")
        d0 = r["distances"][0][0]
        want = ts[0, 0] if space == "l2" else 1 - ts[0, 0]
        check(abs(d0 - want) < 1e-3 * (1 + abs(want)), f"chroma distance {space}: {d0} vs {want}")
        check(r["documents"][0][0] == docs[int(r["ids"][0][0][2:])], "chroma documents follow ids")
        # where: exact under the filter
        r = col.query(query_embeddings=Q[:5], n_results=K, where={"$and": [{"g": 1}, {"tag": "b"}]})
        keep = np.array([i for i in range(N) if metas[i] and metas[i]["g"] == 1 and metas[i]["tag"] == "b"])
        ti, ts = brute(X[keep], Q[:5], K, space)
        same_sets([[int(np.flatnonzero(keep == int(i[2:]))[0]) for i in row] for row in r["ids"]], ti, ts, X[keep], Q[:5], space, f"chroma where {space}")
        r = col.query(query_embeddings=Q[:2], n_results=5, where_document={"$contains": "apple"})
        check(all(int(i[2:]) % 4 == 0 for row in r["ids"] for i in row), "chroma where_document")
        g = col.get(ids=["id5", "id6", "nope"], include=["metadatas", "documents", "embeddings"])
        check(g["ids"] == ["id5", "id6"] and g["metadatas"][0] is None and g["metadatas"][1] == metas[6] and np.allclose(g["embeddings"][1], X[6]), "chroma get")
        check(len(col.get(where={"g": 2}, limit=7, offset=3)["ids"]) == 7, "chroma get limit / offset")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); col.add(ids=["id1"], embeddings=X[1:2]); check(len(w) == 1, "chroma add existing warns")
        col.upsert(ids=["id1", "new1"], embeddings=X[2:4], documents=["changed", "brand new"])
        check(col.count() == N + 1 and col.get(ids=["id1"])["documents"] == ["changed"], "chroma upsert")
        col.update(ids=["id7"], metadatas=[{"g": None, "extra": True}])
        check(col.get(ids=["id7"])["metadatas"][0] == {"tag": "b", "extra": True}, "chroma update merges metadata")
        col.delete(ids=["id1", "new1"]); col.delete(where={"g": 0})
        left = [i for i in range(N) if i != 1 and not (metas[i] and metas[i]["g"] == 0)]
        check(col.count() == len(left), "chroma delete")
        r = col.query(query_embeddings=Q, n_results=K)
        ti, ts = brute(X[left], Q, K, space)
        pos = {v: j for j, v in enumerate(left)}
        same_sets([[pos[int(i[2:])] for i in row] for row in r["ids"]], ti, ts, X[left], Q, space, f"chroma after deletes {space}")
        try: col.add(ids=["x", "x"], embeddings=X[:2]); check(False, "duplicate ids should raise")
        except kc.DuplicateIDError: pass
        try: col.add(ids=["y"], embeddings=np.zeros((1, D + 1), np.float32)); check(False, "wrong dimension should raise")
        except kc.InvalidArgumentError: pass
    try: c.get_collection("missing-one"); check(False, "get_collection should raise")
    except kc.NotFoundError: pass
    check(c.get_or_create_collection("t-l2").count() > 0, "get_or_create returns the existing one")
    ef = lambda texts: [np.full(D, float(len(t)), np.float32) + X[0] for t in texts]
    e = c.create_collection("with-ef", embedding_function=ef)
    e.add(ids=["s", "l"], documents=["ab", "abcdefgh"]); r = e.query(query_texts=["abcdefg"], n_results=1)
    check(r["ids"] == [["l"]], "chroma embedding_function")
    print("chroma", label, "ok" if not fails else "")
    return c


chroma_suite(kc.Client, "in memory")
tmp = tempfile.mkdtemp()
try:
    c = chroma_suite(lambda: kc.PersistentClient(path=tmp), "persistent")
    want = {col.name: (col.count(), col.query(query_embeddings=Q[:3], n_results=K)["ids"]) for col in c.list_collections()}
    c2 = kc.PersistentClient(path=tmp)
    got = {col.name: (col.count(), col.query(query_embeddings=Q[:3], n_results=K)["ids"]) for col in c2.list_collections()}
    check(want == got, "chroma persistent: reopened folder gives the same collections and answers")
    c2.delete_collection("t-ip"); check("t-ip" not in [x.name for x in kc.PersistentClient(path=tmp).list_collections()], "chroma delete_collection on disk")
    # a log cut short at the end (the process stopped while writing) is read up to its last whole line
    lp = os.path.join(tmp, "t-l2", "rows.log")
    with open(lp, "a", encoding="utf-8") as f: f.write('{"op": "put", "ids": ["half')
    check(kc.PersistentClient(path=tmp).get_collection("t-l2").count() == want["t-l2"][0], "chroma: a cut last line is skipped")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

try:
    import chromadb as realc
except ImportError:
    realc = None
if realc is not None:
    rc = realc.EphemeralClient(); col = rc.create_collection("cmp", metadata={"hnsw:space": "cosine"})
    col.add(ids=[str(i) for i in range(N)], embeddings=X)
    mine = kc.Client().create_collection("cmp", metadata={"hnsw:space": "cosine"}); mine.add(ids=[str(i) for i in range(N)], embeddings=X)
    a = col.query(query_embeddings=Q, n_results=K); b = mine.query(query_embeddings=Q, n_results=K)
    check(set(a.keys()) - {"included"} <= set(b.keys()), f"chroma keys: {set(a.keys())} vs {set(b.keys())}")
    better = sum(bd[-1] <= ad[-1] + 1e-5 for ad, bd in zip(a["distances"], b["distances"]))
    check(better == len(Q), "never farther than Chroma at the k-th")
    print("compared with chromadb", realc.__version__, f"(same top {K}: {sum(set(x) == set(y) for x, y in zip(a['ids'], b['ids']))} of {len(Q)} queries)")

print("FAILED" if fails else "all compat checks passed", fails)
sys.exit(1 if fails else 0)
