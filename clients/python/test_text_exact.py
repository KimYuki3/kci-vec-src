"""TextIndex with sparse="bm25" and nothing else given must answer the word side exactly at any size. Here
BLOCKS_FROM is lowered so a few thousand texts take that way. Run: KCI_VEC_LIB=... KCI_SPARSE_LIB=... python
test_text_exact.py"""
import os, sys, json, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kci_vec.text as kt
kt.BLOCKS_FROM = 2000
rng = np.random.default_rng(5); K = 10; fails = []
chars = [chr(c) for c in range(0x4E00, 0x4E00 + 400)] + [chr(c) for c in range(0x30A2, 0x30F3)]
vocab = ["".join(rng.choice(chars, rng.integers(2, 5))) for _ in range(3000)]
zipf = 1.0 / np.arange(1, len(vocab) + 1) ** 0.9; zipf /= zipf.sum()
N = 12000; lens = rng.integers(12, 35, N); words = rng.choice(len(vocab), int(lens.sum()), p=zipf); texts = []; at = 0
for L in lens: texts.append("".join(vocab[w] for w in words[at:at + L])); at += L
qs = []
for _ in range(300):
    tx = texts[int(rng.integers(0, N))]; a = int(rng.integers(0, max(1, len(tx) - 16))); qs.append(tx[a:a + int(rng.integers(8, 17))])

def check(ti, name):
    miss = qbad = 0
    for q in qs:
        ix, val = ti._sparse()([q], True)[0]
        ex = ti.sps.search(ix, val, k=K)                         # exact (budget 0)
        if not ex: continue
        kth = ex[-1][1] if len(ex) == K else -1.0
        want = set(ti._rows[r][0] for r, s in ex if s > kth + 1e-5)
        got = set(h.id for h in ti.search(q, k=K)); cand = set(c.id for c in ti.candidates(q, depth_dense=0, depth_sparse=K))
        m = len(want - got) + len(want - cand); miss += m; qbad += m > 0
    print("%s: %d of %d questions lose a text of the top %d (%d texts)" % (name, qbad, len(qs), K, miss))
    if miss: fails.append(name)

ti = kt.TextIndex(mode="sparse", sparse="bm25", chunk=0, verbose=False); ti.add(texts); ti.build()
if ti._blocks: fails.append("the default built the blocks")
check(ti, "default")
d = tempfile.mkdtemp(); ti.save(d); check(kt.TextIndex.load(d, verbose=False), "after save / load")
tb = kt.TextIndex(mode="sparse", sparse="bm25", chunk=0, verbose=False, sparse_blocks=True); tb.add(texts); tb.build()
if not (tb._blocks and tb.sparse_blocks): fails.append("sparse_blocks=True did not build the blocks")
d2 = tempfile.mkdtemp(); tb.save(d2)
if not kt.TextIndex.load(d2, verbose=False).sparse_blocks: fails.append("sparse_blocks=True was not kept by save / load")
mp = os.path.join(d2, "meta.json"); meta = json.load(open(mp, encoding="utf-8")); meta.pop("sparse_blocks"); json.dump(meta, open(mp, "w", encoding="utf-8"))
old = kt.TextIndex.load(d2, verbose=False)
if old.sparse_blocks: fails.append("a file of before kept the block search")
check(old, "a file of before (blocks built, no sparse_blocks in meta.json)")
lt = kt.TextIndex("en", mode="sparse", sparse="bm25", chunk=200, verbose=False)
lt.add([" ".join("apple apple apple orchard %d." % i for i in range(3000))] + ["note %d: one apple among many other words about the weather." % i for i in range(300)])
for kk in (10, 200, 301):
    n = len(lt.search("apple", k=kk)); print("long text, k=%d: %d texts" % (kk, n))
    if n != kk: fails.append("a long text crowded out the others (k=%d: %d)" % (kk, n))
if len(lt.search("apple", k=500)) != 301: fails.append("k above the texts that match did not return all 301")
lt.delete(0)
if len(lt.search("apple", k=200)) != 200: fails.append("after delete(0) the search came back short")
print("FAILED: " + ", ".join(fails) if fails else "ALL OK")
sys.exit(1 if fails else 0)
