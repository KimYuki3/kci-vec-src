"""Run "make" on one machine and "read" on the other with the same library version; every file must load there
and give the same answers (scores within 1e-4, at most 2 in 100 ids different: equal scores and float
rounding). Run: python test_move_files.py make DIR / python test_move_files.py read DIR (no argument: both,
here)"""
import json, os, platform, sys, tempfile
import numpy as np
import kci_vec

N, D, K = 6000, 96, 10
fails = 0

def data():
    rng = np.random.default_rng(11)
    P = rng.normal(size=(12, D)).astype(np.float32)
    X = rng.normal(size=(N, 12)).astype(np.float32) @ P + 0.3 * rng.normal(size=(N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[rng.choice(N, 40, replace=False)] + 0.05 * rng.normal(size=(40, D)).astype(np.float32)
    return X, Q / np.linalg.norm(Q, axis=1, keepdims=True)

def ask(ix, Q):
    g = [ix.search(q, K, ef=200, rerank_n=200, method="graph") for q in Q]
    return [[[int(i), float(s)] for i, s in r] for r in g + [ix.search_exact(q, K) for q in Q]]

def make(d):
    X, Q = data(); out = {"machine": platform.machine()}
    for metric in ("cosine", "l2", "ip"):
        for kind in ("full", "search_only", "shrink"):
            ix = kci_vec.KciVec(dim=D, rerank=200, metric=metric); ix.add_many(np.arange(N, dtype=np.int64), X); ix.build()
            if kind == "full": ix.build_qg()
            elif kind == "shrink": ix.shrink()
            else: ix.build_qg(); ix.byte_floats(); ix.search_only()
            for key in (None, "pw"):
                name = "%s_%s%s.kv" % (metric, kind, "_enc" if key else "")
                ix.save(os.path.join(d, name), key=key); out[name] = ask(ix, Q)
            ix.close()
    with open(os.path.join(d, "answers.json"), "w") as f: json.dump(out, f)
    print("made %d files on %s" % (len(out) - 1, out["machine"]))

def read(d):
    global fails
    _, Q = data()
    with open(os.path.join(d, "answers.json")) as f: want = json.load(f)
    print("files from %s, read on %s" % (want.pop("machine"), platform.machine()))
    for name, w in want.items():
        ix = kci_vec.KciVec.load(os.path.join(d, name), key="pw" if "_enc" in name else None, rerank=200)
        same = tot = 0; err = 0.0
        for a, b in zip(ask(ix, Q), w):
            sa, sb = dict(map(tuple, a)), dict(map(tuple, b)); c = sa.keys() & sb.keys()
            same += len(c); tot += len(b); err = max([err] + [abs(sa[i] - sb[i]) for i in c])
        ix.close()
        ok = same >= 0.98 * tot and err < 1e-4; fails += not ok
        print("%s %-28s %d of %d the same ids, largest score difference %.1e" % ("ok  " if ok else "FAIL", name, same, tot, err))
    print("ALL OK" if not fails else "%d FAILED" % fails)

if __name__ == "__main__":
    if len(sys.argv) == 3: {"make": make, "read": read}[sys.argv[1]](sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as t: make(t); read(t)
    sys.exit(1 if fails else 0)
