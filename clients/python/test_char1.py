"""The word side without a model (sparse="bm25") and questions of one character. Run: KCI_VEC_LIB=...
KCI_SPARSE_LIB=... python test_char1.py"""
import os, sys, json, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kci_vec.text as kt

fails = []
rng = np.random.default_rng(2)
chars = [chr(c) for c in range(0x4E00, 0x4E00 + 300)] + [chr(c) for c in range(0x3042, 0x3093)]
texts = ["".join(rng.choice(chars, int(rng.integers(8, 40)))) + "。" + "".join(rng.choice(chars, int(rng.integers(5, 20)))) for _ in range(3000)]
texts += ["今夜は月がとても明るい", "来月から新しい仕事が始まる", "月", "毎月の電気代", "ABC-123 の部品"]

def mk(uni):
    ix = kt.TextIndex("ja", mode="sparse", sparse=kt.CharBM25(uni=uni), chunk=0, verbose=False); ix.add(texts); ix.build(); return ix

new, old = mk(True), mk(False)
for ch in ("月", chars[5], chars[200]):
    want = {i for i, t in enumerate(texts) if ch in t}
    got = {h.id for h in new.search(ch, k=len(texts))}
    print("one character %r: %d texts hold it, %d found" % (ch, len(want), len(got & want)))
    if got != want: fails.append("one character %r: %d of %d, %d others" % (ch, len(got & want), len(want), len(got - want)))
    if old.search(ch, k=10) and ch == "月" and any("月" not in texts[h.id] for h in old.search(ch, k=10)): fails.append("old index: odd answer")
import re
one = lambda q: any(len(m.group(0)) == 1 and ord(m.group(0)[0]) >= 0x3000 for m in kt._WORD.finditer(q))   # a run of one character
bad = 0
qs = [texts[int(rng.integers(0, 3000))][a:a + n] for a, n in zip(rng.integers(0, 6, 200), rng.integers(2, 9, 200))] + ["来月", "月が明る", "ABC-123", "電気代"]
print("of %d questions, %d have a one-character run (those may score differently: the character now counts)" % (len(qs), sum(map(one, qs))))
for q in [q for q in qs if not one(q)]:
    a = [(h.id, round(h.score, 6)) for h in new.search(q, k=20)]; b = [(h.id, round(h.score, 6)) for h in old.search(q, k=20)]
    if a != b: bad += 1
print("questions whose runs are all 2+ characters: %d of %d differ from the index without single characters" % (bad, len(qs) - sum(map(one, qs))))
if bad: fails.append("2+ characters changed (%d)" % bad)
d = tempfile.mkdtemp(); new.save(d); ld = kt.TextIndex.load(d, verbose=False)
if {h.id for h in ld.search("月", k=50)} != {i for i, t in enumerate(texts) if "月" in t}: fails.append("after save / load the single characters were lost")
if json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))["format"] != 6: fails.append("not format 6: an older version would open it and miss words")
d2 = tempfile.mkdtemp(); old.save(d2)
if json.load(open(os.path.join(d2, "meta.json"), encoding="utf-8"))["format"] != 3: fails.append("without single characters the format should stay 3")
mp = os.path.join(d2, "meta.json"); meta = json.load(open(mp, encoding="utf-8")); meta.pop("sparse_uni", None); json.dump(meta, open(mp, "w", encoding="utf-8"))
lo = kt.TextIndex.load(d2, verbose=False)
if lo._sparse_fn.uni: fails.append("an index saved by an earlier version loaded with single characters on")
if [(h.id, round(h.score, 6)) for h in lo.search("来月", k=10)] != [(h.id, round(h.score, 6)) for h in old.search("来月", k=10)]: fails.append("an index saved by an earlier version answers differently")
lo.add(["月見の夜"]);
if lo.search("月見", k=5)[0].text != "月見の夜": fails.append("an index saved by an earlier version: adding after load")
print("FAILED: " + ", ".join(fails) if fails else "ALL OK")
sys.exit(1 if fails else 0)
