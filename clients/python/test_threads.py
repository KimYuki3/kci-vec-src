"""Several threads searching one KciVec (or KciSparse) at once must get the answers one thread gets. Also an
index not built yet, searched from 8 threads at once: built once, right answers. Run:
KCI_VEC_LIB=.../libkci_vec.so python test_threads.py"""
import os, sys, threading, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec import KciVec
warnings.simplefilter("ignore")
rng = np.random.default_rng(4); fails = 0

def run_threads(v, Q, **kw):
    got = [None] * len(Q); errs = []
    def work(t):
        try:
            for i in range(t, len(Q), 8): got[i] = v.search(Q[i], 10, **kw)
        except Exception as e:
            errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    return got, errs

def report(what, want, got, errs):
    global fails
    bad = sum(1 for a, b in zip(want, got) if a != b)
    print(("ok  " if bad == 0 and not errs else "FAIL"), f"{what}: {bad} of {len(want)} differ, errors {errs[:1]}")
    fails += bad > 0 or bool(errs)

X = rng.standard_normal((20000, 64)).astype(np.float32); Q = rng.standard_normal((400, 64)).astype(np.float32)
v = KciVec(dim=64); v.add_many(np.arange(20000), X); v.build()
for name, kw in (("default", {}), ("ef 64", {"ef": 64}), ("filter", {"filter": set(range(0, 20000, 3))})):
    want = [v.search(q, 10, **kw) for q in Q]
    report(f"8 threads, {name}", want, *run_threads(v, Q, **kw))
v.set_eps(0.1)                                    # a setting after the searchers exist: every thread takes it
want = [v.search(q, 10, ef=20) for q in Q[:80]]
report("8 threads after set_eps", want, *run_threads(v, Q[:80], ef=20))
v.close()

Xs = rng.standard_normal((5000, 32)).astype(np.float32); Qs = rng.standard_normal((80, 32)).astype(np.float32)
ref = KciVec(dim=32); ref.add_many(np.arange(5000), Xs); ref.build(); want = [ref.search(q, 10) for q in Qs]; ref.close()
u = KciVec(dim=32); u.add_many(np.arange(5000), Xs)
report("unbuilt index, 8 threads", want, *run_threads(u, Qs))
u.close()
try:
    from kci_vec.sparse import KciSparse
    sp = KciSparse(3000)
    for i in range(3000):
        ix = np.unique(rng.integers(0, 3000, 20)); sp.add(i, ix, rng.random(len(ix)).astype(np.float32) + 0.01)
    sp.build()
    SQ = [np.unique(rng.integers(0, 3000, 15)) for _ in range(160)]; SV = [rng.random(len(q)).astype(np.float32) for q in SQ]
    allow = set(range(0, 3000, 3))
    want = [sp.search(q, w, k=10, filter=allow) for q, w in zip(SQ, SV)]
    got = [None] * len(SQ); errs = []
    def swork(t):
        try:
            for i in range(t, len(SQ), 8): got[i] = sp.search(SQ[i], SV[i], k=10, filter=allow)
        except Exception as e:
            errs.append(repr(e))
    ts = [threading.Thread(target=swork, args=(t,)) for t in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
    report("KciSparse, 8 threads, filter", want, got, errs)
    sp.close()
except (OSError, RuntimeError) as e:
    print("skip KciSparse (no libkci_sparse):", str(e)[:60])

# TextIndex with the built-in CharBM25 (no model): 8 threads, as one
try:
    import random
    from kci_vec.text import TextIndex, CharBM25
    rr = random.Random(1); Wd = ["検索", "索引", "暗号", "近傍", "行列", "速度", "記録", "保存", "区画", "誤差"]
    tx = TextIndex(lang="ja", mode="sparse", sparse=CharBM25(), verbose=False)
    tx.add(["".join(rr.choice(Wd) for _ in range(rr.randint(5, 30))) for _ in range(1000)]); tx.build()
    TQ = ["".join(rr.choice(Wd) for _ in range(rr.randint(1, 4))) for _ in range(120)]
    want = [[h[0] for h in tx.search(q, k=10)] for q in TQ]
    got = [None] * len(TQ); errs = []
    def twork(t):
        try:
            for i in range(t, len(TQ), 8): got[i] = [h[0] for h in tx.search(TQ[i], k=10)]
        except Exception as e:
            errs.append(repr(e))
    ts = [threading.Thread(target=twork, args=(t,)) for t in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
    report("TextIndex (CharBM25), 8 threads", want, got, errs)
except (OSError, RuntimeError, ImportError) as e:
    print("skip TextIndex:", str(e)[:60])

print("ALL OK" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
