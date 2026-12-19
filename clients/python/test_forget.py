"""KciVec.forget: the vector is in neither the memory nor the file, the others are found as before.
python test_forget.py   (KCI_VEC_LIB = the library)"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kci_vec import KciVec
fails = 0
def ok(name, c):
    global fails
    print(("ok   " if c else "FAIL ") + name); fails += not c
def raises(name, f, *e):
    try: f()
    except e as x: ok(name + f" ({type(x).__name__})", True)
    else: ok(name, False)
rng = np.random.default_rng(1); N, D = 3000, 32
C = rng.normal(size=(30, D)); X = (C[np.arange(N) % 30] + 0.3 * rng.normal(size=(N, D))).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True); ids = np.arange(N) + 0x5A6B7C8D00000000
tmp = tempfile.mkdtemp(); p = os.path.join(tmp, "a.kvec")
def infile(v, i):
    v.save(p); b = open(p, "rb").read(); return int(ids[i]).to_bytes(8, "little") in b or X[i].tobytes() in b
for kind in ("graph", "qg", "lists"):
    v = KciVec(D, rerank=100); v.add_many(ids, X); v.build()
    if kind == "qg": v.build_qg()
    if kind == "lists": v.build_lists(30)
    v.delete(int(ids[5])); ok(f"{kind}: a deleted vector is still in the file", infile(v, 5))
    ok(f"{kind}: forget of the deleted id", v.forget(int(ids[5])) == 1 and not infile(v, 5))
    gone = np.unique(np.r_[rng.choice(N, 900, replace=False), 5, 11]); left = np.setdiff1d(np.arange(N), gone)
    ok(f"{kind}: how many were there", v.forget(ids[gone]) == len(gone) - 1 and v.count == len(left))
    ok(f"{kind}: none is in the file", not any(infile(v, i) for i in gone[:20]))
    w = KciVec.load(p); Q = X[left[:200]] + 0.05 * rng.normal(size=(200, D)).astype(np.float32); few = set(ids[left[::40]].tolist())
    for nm, u in (("", v), (", read back", w)):
        S = (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ X[left].T; hit = hit_e = hit_f = 0
        fl = left[::40]; SF = (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ X[fl].T
        for j in range(200):
            t = set(ids[left[np.argsort(-S[j])[:10]]].tolist())
            hit += len(t & {i for i, _ in u.search(Q[j], 10, ef=100)}); hit_e += len(t & {i for i, _ in u.search_exact(Q[j], 10)})
            hit_f += len(set(ids[fl[np.argsort(-SF[j])[:10]]].tolist()) & {i for i, _ in u.search_exact(Q[j], 10, filter=few)})
        ok(f"{kind}{nm}: search {hit / 2000:.4f}, exact {hit_e / 2000:.4f}, exact among few ids {hit_f / 2000:.4f}", hit >= 1980 and hit_e >= 1999 and hit_f >= 1999)
    ok(f"{kind}: back under the same id", v.insert(int(ids[5]), X[5]) is not None and v.search(X[5], 1)[0][0] == int(ids[5]))
    ok(f"{kind}: all of them", v.forget(ids) == len(left) + 1 and v.count == 0)
    v.close(); w.close()
v = KciVec(D, rerank=100); v.add_many(ids, X); v.build()
ok("nothing to do", v.forget([]) == 0 and v.forget(1) == 0)
raises("a negative id", lambda: v.forget(-1), ValueError); raises("a fraction", lambda: v.forget([1.5]), ValueError, TypeError)
v.shrink(); raises("a search-only index", lambda: v.forget(int(ids[0])), RuntimeError)
v.close(); raises("a closed index", lambda: v.forget(1), ValueError)
print("FAILED" if fails else "ALL OK"); sys.exit(fails != 0)
