"""TextIndex.forget: after save() nothing of the text is in the folder; the answers are those of an index that
never had it. python test_text_forget.py (KCI_VEC_LIB = the library; no model is loaded)"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec.text import TextIndex
fails = 0
def ok(name, c):
    global fails
    print(("ok   " if c else "FAIL ") + name); fails += not c
W = "apple river stone cloud table green music paper train window 東京 大阪 会議 請求 契約 資料 電車 図書館".split()
rng = np.random.default_rng(3); N, D = 400, 24
T = [" ".join(rng.choice(W, 12)) + f" item{i}" for i in range(N)]; T[7] += " zebra 麒麟"; T[8] += " quokka 駱駝"
V = rng.normal(size=(N, D)).astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
def make(mode, idx, **kw):
    ix = TextIndex("ja", dense="vectors" if mode != "sparse" else None, sparse="bm25", mode=mode, verbose=False, **kw)
    if mode == "sparse": ix.add([T[i] for i in idx], ids=[int(i) for i in idx])
    else: ix.add([T[i] for i in idx], ids=[int(i) for i in idx], vectors=V[idx])
    return ix
def folder(ix, key=None):
    d = tempfile.mkdtemp(); ix.save(d, key)
    return d, b"".join(open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d)))
def ask(ix, mode, j):
    return [h.id for h in (ix.search(T[j], k=5) if mode == "sparse" else ix.search(T[j], k=5, vector=V[j]))]
for mode in ("sparse", "hybrid"):
    ix = make(mode, np.arange(N)); ix.build(); fn = ix._sparse_fn
    z = [s for s in fn._slots("zebra 麒麟")]
    ix.delete(7); d, b = folder(ix)
    if mode == "hybrid": ok(f"{mode}: after delete() the vector is still in the folder", V[7].tobytes() in b)
    ok(f"{mode}: after delete() its words are still counted", all(fn.df[s] for s in z))
    ok(f"{mode}: forget() without ids cleans up", ix.forget() == 0 and not any(fn.df[s] for s in z))
    ok(f"{mode}: forget of live texts", ix.forget([8, 9, 9, 100000]) == 2 and ix.forget(9) == 0 and ix.forget(10) == 1)
    left = np.setdiff1d(np.arange(N), [7, 8, 9, 10]); new = make(mode, left); new.build(); nf = new._sparse_fn
    ok(f"{mode}: the word counts are those of an index that never had them", np.array_equal(fn.df, nf.df) and fn.n == nf.n and fn.sum_len == nf.sum_len)
    d, b = folder(ix)
    ok(f"{mode}: nothing in the folder", b"quokka" not in b and "item8".encode() + b'"' not in b and (mode == "sparse" or not any(V[i].tobytes() in b for i in (7, 8, 9, 10))))
    ok(f"{mode}: as many rows as texts left", len(ix.sps) == len(left) and (ix.vec is None or ix.vec.count == len(left)))
    rd = TextIndex.load(d, verbose=False); js = rng.choice(left, 60, replace=False)
    ok(f"{mode}: each text finds itself, also read back", all(ask(ix, mode, j)[0] == j and ask(rd, mode, j) == ask(ix, mode, j) for j in js))
    j = int(left[50]); ok(f"{mode}: forget in the index read back", rd.forget(j) == 1 and j not in rd.ids() and j not in ask(rd, mode, j) and rd._sparse_fn.n == len(left) - 1)
    if mode == "sparse": ix.add([T[8]], ids=[8])
    else: ix.add([T[8]], ids=[8], vectors=V[[8]])
    ok(f"{mode}: added again", ask(ix, mode, 8)[0] == 8)
    ok(f"{mode}: all of them", ix.forget(ix.ids()) == len(left) + 1 and not ix.ids() and not fn.df.any() and fn.n == 0 and fn.sum_len == 0)
    if mode == "sparse": ix.add(T[:5], ids=list(range(5)))
    else: ix.add(T[:5], ids=list(range(5)), vectors=V[:5])
    ok(f"{mode}: and from the start again", ask(ix, mode, 3)[0] == 3)
ix = TextIndex("en", sparse="bm25", mode="sparse", verbose=False); ix.add(["red fox", "blue whale"], ids=["a", "b"])
ok("string ids, before any build", ix.forget("a") == 1 and ix.ids() == ["b"] and ix.forget("zz") == 0 and [h.id for h in ix.search("whale")] == ["b"])
ix = TextIndex("en", sparse="bm25", mode="sparse", verbose=False, keep_text=False); ix.add(["red fox", "blue whale"])
ok("keep_text=False", ix.forget(0) == 1 and [h.id for h in ix.search("whale")] == [1])
long = " ".join(f"word{i}" for i in range(3000))
ix = TextIndex("en", sparse="bm25", mode="sparse", verbose=False); ix.add([long, "blue whale"], ids=[1, 2]); n0 = len(ix._rows)
ok(f"a text in {n0 - 1} parts", n0 > 2 and ix.forget(1) == 1 and ix._sparse_fn.n == 1 and int(ix._sparse_fn.df.sum()) == 2)
print("FAILED" if fails else "ALL OK"); sys.exit(fails != 0)
