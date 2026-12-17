"""search_within(): every row / text at least as near as a score, none missed, no k to choose. Checked against
numpy over every vector (rows within 1e-5 of the line are not counted either way): cosine, l2 and ip, a line
that lets a few rows through and one that lets thousands through (the search is asked again deeper), limit, a
filter, deleted rows, after save / load; TextIndex with vectors of its own: each text once at its best part,
where=. Run: KCI_VEC_LIB=... KCI_SPARSE_LIB=... python test_within.py"""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kci_vec
from kci_vec import KciVec
from kci_vec.text import TextIndex

rng = np.random.default_rng(11); fails = []
n, d = 30000, 64
cent = rng.normal(size=(300, d)).astype(np.float32)
X = (cent[rng.integers(0, 300, n)] + 0.7 * rng.normal(size=(n, d))).astype(np.float32)
Q = (cent[rng.integers(0, 300, 20)] + 0.7 * rng.normal(size=(20, d))).astype(np.float32)

def truth(metric, q, line, alive):
    if metric == "cosine":
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True); s = Xn @ (q / np.linalg.norm(q)); ok = s >= line
    elif metric == "ip":
        s = X @ q; ok = s >= line
    else:
        s = ((X - q) ** 2).sum(1); ok = s <= line
    sure = np.abs(s - line) > 1e-5 * max(1.0, abs(line))
    return set(np.nonzero(ok & sure & alive)[0].tolist()), set(np.nonzero(~ok & sure & alive)[0].tolist())

def check(ix, metric, name, alive, filt=None, allowed=None):
    bad = 0; sizes = []
    for q in Q:
        for line in pick(metric, q):
            got = ix.search_within(q, line, filter=filt)
            ids = [i for i, _ in got]
            inn, out = truth(metric, q, line, alive if allowed is None else alive & allowed)
            sc = [s for _, s in got]
            order_ok = all(a >= b for a, b in zip(sc, sc[1:])) if metric != "l2" else all(a <= b for a, b in zip(sc, sc[1:]))
            if not inn <= set(ids) or set(ids) & out or len(ids) != len(set(ids)) or not order_ok: bad += 1
            sizes.append(len(ids))
    print("%s %s: %d of %d searches wrong; rows returned %d to %d" % (metric, name, bad, 2 * len(Q), min(sizes), max(sizes)))
    if bad: fails.append("%s %s" % (metric, name))
    return max(sizes)

def pick(metric, q):
    # two lines per question: near the 20th row (few pass) and near the 3,000th (the search goes deeper)
    if metric == "cosine":
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True); s = np.sort(Xn @ (q / np.linalg.norm(q)))[::-1]
    elif metric == "ip":
        s = np.sort(X @ q)[::-1]
    else:
        s = np.sort(((X - q) ** 2).sum(1))
    return [float(s[20]), float(s[3000])]

alive = np.ones(n, bool)
for metric in ("cosine", "l2", "ip"):
    ix = KciVec(d, metric=metric, verbose=False) if "verbose" in KciVec.__init__.__code__.co_varnames else KciVec(d, metric=metric)
    ix.add_many(np.arange(n), X); ix.build()
    big = check(ix, metric, "all", alive)
    if big < 3000: fails.append("%s: the deep line returned only %d rows" % (metric, big))
    q = Q[0]; line = pick(metric, q)[1]
    if len(ix.search_within(q, line, limit=50)) != 50: fails.append("%s: limit=50" % metric)
    allowed = np.zeros(n, bool); allowed[::3] = True
    check(ix, metric, "filter (every 3rd id)", alive, filt=set(np.nonzero(allowed)[0].tolist()), allowed=allowed)
    if metric == "cosine":
        gone = rng.choice(n, 2000, replace=False); al2 = alive.copy(); al2[gone] = False
        for g in gone.tolist(): ix.delete(g)
        check(ix, metric, "after deleting 2,000", al2)
        p = os.path.join(tempfile.mkdtemp(), "w.kvec"); ix.save(p)
        check(KciVec.load(p), metric, "after save / load", al2)
    try:
        ix.search_within(Q[0], float("nan")); fails.append("%s: NaN line accepted" % metric)
    except ValueError: pass

# TextIndex with vectors of its own: every text once, at its best part, the same set as over the vectors
ti = TextIndex(dense="vectors", mode="dense", keep_text=False, verbose=False)
m = 2000; Xt = X[:m]
ti.add([str(i) for i in range(m)], vectors=Xt, fields=[{"half": i % 2} for i in range(m)])
Xn = Xt / np.linalg.norm(Xt, axis=1, keepdims=True); bad = 0
for q in Q[:10]:
    s = Xn @ (q / np.linalg.norm(q)); line = float(np.sort(s)[::-1][200])
    got = ti.search_within(vector=q, score=line)
    want = set(np.nonzero(s >= line + 1e-5)[0].tolist()); no = set(np.nonzero(s < line - 1e-5)[0].tolist())
    ids = [h.id for h in got]
    if not want <= set(ids) or set(ids) & no or len(ids) != len(set(ids)): bad += 1
    gw = ti.search_within(vector=q, score=line, where={"half": 1})
    if any(h.id % 2 != 1 for h in gw) or not {i for i in want if i % 2 == 1} <= {h.id for h in gw}: bad += 1
print("TextIndex (own vectors): %d of 20 searches wrong" % bad)
if bad: fails.append("TextIndex search_within")
try:
    TextIndex("en", mode="sparse", sparse="bm25", verbose=False).search_within("x", 0.5); fails.append("sparse index accepted")
except RuntimeError: pass

G = rng.normal(size=(5, d)).astype(np.float32)
Xg = np.concatenate([G[i] + 0.15 * rng.normal(size=(12, d)) for i in range(5)] + [rng.normal(size=(3000, d))]).astype(np.float32)
grp = np.array([i for i in range(5) for _ in range(12)] + [-1] * 3000)
kv = KciVec(d); kv.add_many(np.arange(len(Xg)), Xg); kv.build()
tg = TextIndex(dense="vectors", mode="dense", keep_text=False, verbose=False); tg.add([str(i) for i in range(len(Xg))], vectors=Xg)
for i in range(5):
    q = G[i] + 0.15 * rng.normal(size=d).astype(np.float32)
    a1 = {r for r, _ in kv.search_within(q, "auto")}; a2 = {h.id for h in tg.search_within(vector=q, score="auto")}
    want = set(np.nonzero(grp == i)[0].tolist())
    if a1 != want or a2 != want: fails.append("auto, group %d: KciVec %d / TextIndex %d of %d" % (i, len(a1 & want), len(a2 & want), len(want)))
try:
    KciVec(d, metric="l2").search_within(G[0], "auto"); fails.append("auto accepted for l2")
except (ValueError, RuntimeError): pass
alike = [(G[i] + 0.15 * rng.normal(size=d).astype(np.float32), int(np.nonzero(grp == i)[0][1])) for i in range(5)]
unlike = [(G[i], 100 + i) for i in range(5)]
line, right, total = tg.choose_line(alike, unlike)
print("choose_line: %.3f, %d of %d pairs on the right side" % (line, right, total))
if right != total: fails.append("choose_line did not part well-parted pairs")
got = {h.id for h in tg.search_within(vector=G[2], score=line)}
if got != set(np.nonzero(grp == 2)[0].tolist()): fails.append("the chosen line did not return group 2 exactly (%d)" % len(got))
try:
    tg.choose_line(alike, []); fails.append("choose_line without unlike pairs accepted")
except ValueError: pass
Xe = rng.normal(size=(500, d)).astype(np.float32); qe = Xe[0] + 0.01
ts = TextIndex(dense="vectors", mode="dense", keep_text=False, verbose=False)
ts.add([str(i) for i in range(500)], ids=["doc%d" % i for i in range(500)], vectors=Xe)
if [h.id for h in ts.search_within(vector=qe, score="auto")] != ["doc0"]: fails.append("string ids, auto")
if [h.id for h in ts.search_within(vector=qe, score=-1, filter=["doc3", "doc4"])] != ["doc3", "doc4"]: fails.append("string ids, filter")
if ts.choose_line([(qe, "doc0")], [(qe, "doc5")])[1:] != (2, 2): fails.append("string ids, choose_line")
for bad, kw, exc in (("band -1", dict(score="auto", band=-1), ValueError), ("band NaN", dict(score="auto", band=float("nan")), ValueError),
                     ("score None, own vectors (no measured line)", dict(score=None), ValueError), ("score 'Auto'", dict(score="Auto"), ValueError), ("limit 0", dict(score=0.5, limit=0), ValueError)):
    try: ts.search_within(vector=qe, **kw); fails.append(bad + " accepted")
    except exc: pass
try: ts.choose_line([(qe, "nope")], [(qe, "doc5")]); fails.append("choose_line: unknown id accepted")
except KeyError as e:
    if "nope" not in str(e) or "choose_line" not in str(e): fails.append("choose_line: unclear word for an unknown id")
ts.delete("doc0"); dd = tempfile.mkdtemp(); ts.save(dd); tl = TextIndex.load(dd, verbose=False)
if len(tl.search_within(vector=qe, score=-1)) != 499 or "doc0" in {h.id for h in tl.search_within(vector=qe, score=-1)}: fails.append("delete + save / load")
th = TextIndex(dense="vectors", sparse="bm25", keep_text=True, verbose=False)
th.add(["text number %d about topic %d" % (i, i % 7) for i in range(500)], vectors=Xe)
hh = th.search_within("topic 3", vector=qe, score="auto")
sc = KciVec(d); sc.add_many(np.arange(500), Xe); sc.build(); top = sc.search_exact(qe, k=1)[0]
if th.mode != "hybrid" or [h.id for h in hh] != [0] or abs(hh[0].score - top[1]) > 1e-5: fails.append("hybrid index: the meaning side's answer (%s)" % [(h.id, h.score) for h in hh][:3])
top0 = ts.search_within(vector=qe, score=-1)[0].score
if ts.search_within(vector=qe, score="auto", min_score=top0 + 0.01) != []: fails.append("min_score above the nearest did not give []")
if len(ts.search_within(vector=qe, score="auto", min_score=top0 - 0.5)) != len(ts.search_within(vector=qe, score="auto")): fails.append("a low min_score changed the auto answer")
far = Xg[0] * 0 + rng.normal(size=d).astype(np.float32)
if kv.search_within(far, "auto", min_score=0.99) != []: fails.append("KciVec: min_score did not give []")
try: ts.search_within(vector=qe, score=0.5, min_score=0.3); fails.append("min_score with a number accepted")
except ValueError: pass
import kci_vec.text as _kt
_own = _kt.TextIndex(mode="dense", dense="vectors", verbose=False)
_own.add(["a", "b"], vectors=np.eye(2, 8, dtype=np.float32))
try:
    _own.search_within(vector=np.eye(1, 8, dtype=np.float32)[0]); fails.append("no score: did not raise")
except ValueError as e:
    if "choose_line" not in str(e): fails.append("no score: the error does not say what to do")
if len(_own.search_within(vector=np.eye(1, 8, dtype=np.float32)[0], score=0.5)) != 1: fails.append("own vectors with score=")
if hasattr(_kt.TextIndex, "default_line"): fails.append("default_line is still there")
_ln = _kt.TextIndex(mode="dense", dense="vectors", verbose=False)
_ln.add(["a", "b", "c"], vectors=np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 0, 1, 0]], dtype=np.float32))
_far = np.array([0.6, 0.0, 0.8, 0.0], dtype=np.float32)
if not _ln.search_within(vector=_far, score="auto"): fails.append("auto without min_score: no floor, returns something")
if _ln.search_within(vector=_far, score="auto", min_score=0.99) != []: fails.append("auto with min_score: [] when nothing reaches it")
from kci_vec import _gap_cut as _gc
_g = np.random.default_rng(4); _C = _g.normal(size=(40, 32)).astype(np.float32)
_X = (_C[_g.integers(0, 40, 3000)] + _g.normal(size=(3000, 32)) * _g.uniform(0.2, 1.0, (3000, 1))).astype(np.float32)
_ta = _kt.TextIndex(mode="dense", dense="vectors", keep_text=False, verbose=False); _ta.add([str(i) for i in range(3000)], vectors=_X)
_Xn = _X / np.linalg.norm(_X, axis=1, keepdims=True); _bad = 0
for _q in (_C[_g.integers(0, 40, 30)] + 0.4 * _g.normal(size=(30, 32))).astype(np.float32):
    _s = _Xn @ (_q / np.linalg.norm(_q)); _o = np.argsort(-_s); _ss = _s[_o]
    _m = int((_ss >= _ss[0] - 0.1).sum()); _k = min(_m, _gc(list(_ss[:_m + 1]))) if _m < len(_ss) else _m
    if [h.id for h in _ta.search_within(vector=_q, score="auto")] != [int(i) for i in _o[:_k]]: _bad += 1
print("TextIndex auto against numpy: %d of 30 differ" % _bad)
if _bad: fails.append("TextIndex auto: %d of 30 differ from the answer worked out" % _bad)
print("FAILED: " + ", ".join(fails) if fails else "ALL OK")
sys.exit(1 if fails else 0)
