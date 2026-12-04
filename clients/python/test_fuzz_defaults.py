"""Random indexes, nothing specified: KciVec(dim, metric) + build() + search(q, k[, filter]) must give numpy's
exact top k (rows with exactly the same score may swap). Each index draws its metric (cosine / l2 / ip), size
(30 - 15,000 rows, both sides of 4,096), dims, data (long-tailed lengths, many identical rows, a small integer
grid, a tight cluster, scaled by 1e-3 - 1e3, rank 2), and may insert rows, delete rows, go through save /
load, and search with a set or a function as the filter. Checked first by hand: 2,600 searches in 260 indexes,
0 wrong. Also dedup=True, updates (delete, then insert the same id), compact(), k above the live rows and
search_many(). Later: insert on a live id (it replaces the row; a vector the index refuses leaves the row),
and add_many() after build() with new, live and deleted ids and one id twice (the next search builds again).
Found: k above 4,096 wrote past the answer buffers (heap corruption); fixed in kci_vec/__init__.py. Every
third search without a filter is search_exact() on 4 threads or all cores (search() uses that above 40 M
numbers). Run: KCI_VEC_LIB=.../libkci_vec.so python test_fuzz_defaults.py [seed] [indexes]"""
import os, sys, random, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kci_vec
seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 3; runs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
def data(rng, kind, n, d):
    X = rng.standard_normal((n, d))
    if kind == 'longtail': X *= np.exp(rng.standard_normal((n, 1)))
    elif kind == 'dups': X = X[rng.integers(0, max(1, n // 20), n)]
    elif kind == 'grid': X = rng.integers(-2, 3, (n, d)).astype(float)
    elif kind == 'tight': X = rng.standard_normal((1, d)) + 1e-3 * X
    elif kind == 'scale': X *= 10.0 ** rng.integers(-3, 4)
    elif kind == 'lowrank': X = rng.standard_normal((n, 2)) @ rng.standard_normal((2, d))
    return X.astype(np.float32)
def truth(metric, X, q):
    X = X.astype(np.float64); q = q.astype(np.float64)
    if metric == 'cosine': return (X @ q) / (np.linalg.norm(X, axis=1) * np.linalg.norm(q) + 1e-300)
    if metric == 'l2': return -np.sum((X - q) ** 2, axis=1)
    return X @ q
bad = 0; total = 0; log = []
for run in range(runs):
    seed = seed0 * 100000 + run; rng = np.random.default_rng(seed); r = random.Random(seed)
    if os.environ.get('FZ_ONLY') and str(seed) != os.environ['FZ_ONLY']: continue   # one index again: FZ_ONLY=<seed>
    metric = r.choice(['cosine', 'l2', 'ip']); n = r.choice([30, 500, 4095, 4096, 6000, 15000]); d = r.choice([2, 7, 32, 96])
    kind = r.choice(['gauss', 'longtail', 'dups', 'grid', 'tight', 'scale', 'lowrank'])
    X = data(rng, kind, n, d)
    T = os.environ.get('FZ_TRACE')
    tr = (lambda m: print('  [%d] %s' % (seed, m), flush=True)) if T else (lambda m: None)
    tr('%s n %d d %d %s' % (metric, n, d, kind))
    if metric == 'cosine': X[np.linalg.norm(X, axis=1) == 0] += 1.0
    ids = np.arange(n, dtype=np.int64) * 3 + 7
    dedup = r.random() < 0.2
    ix = kci_vec.KciVec(dim=d, metric=metric, dedup=dedup); ix.add_many(ids, X); ix.build()
    ops = ['dedup'] if dedup else []
    live = dict(zip(ids.tolist(), range(n))); V = [X[i] for i in range(n)]
    if r.random() < 0.4:   # inserts (ip: not longer than the longest)
        m = r.choice([1, 10, 200]); Y = data(rng, kind, m, d)
        if metric == 'ip': Y *= 0.9 * np.linalg.norm(X, axis=1).max() / max(np.linalg.norm(Y, axis=1).max(), 1e-30)
        if metric == 'cosine': Y[np.linalg.norm(Y, axis=1) == 0] += 1.0
        ok = 0
        for j in range(m):
            nid = 10 ** 9 + j
            try: ix.insert(nid, Y[j]); live[nid] = len(V); V.append(Y[j]); ok += 1
            except RuntimeError: pass
        ops.append('insert %d/%d' % (ok, m)); tr(ops[-1])
    if r.random() < 0.4:   # deletes
        for i in r.sample(list(live), min(len(live) // 3, r.choice([1, 20, 1000]))):
            if ix.delete(i): del live[i]
        ops.append('delete -> %d live' % len(live)); tr(ops[-1])
    if r.random() < 0.3:   # updates: delete, then insert the same id with a new vector
        Y = data(rng, kind, 20, d)
        if metric == 'ip': Y *= 0.9 * np.linalg.norm(X, axis=1).max() / max(np.linalg.norm(Y, axis=1).max(), 1e-30)
        if metric == 'cosine': Y[np.linalg.norm(Y, axis=1) == 0] += 1.0
        up = 0
        for j, i in enumerate(r.sample(list(live), min(20, len(live)))):
            if ix.delete(i):
                del live[i]
                try: ix.insert(i, Y[j]); live[i] = len(V); V.append(Y[j]); up += 1
                except RuntimeError: pass
        ops.append('update %d' % up); tr(ops[-1])
    def scaled(m):
        Y = data(rng, kind, m, d)
        if metric in ('ip', 'l2'): Y *= 0.9 * np.linalg.norm(X, axis=1).max() / max(np.linalg.norm(Y, axis=1).max(), 1e-30)
        if metric == 'cosine': Y[np.linalg.norm(Y, axis=1) == 0] += 1.0
        return Y
    if r.random() < 0.3 and live:
        Y = scaled(20); rp = 0
        for j, i in enumerate(r.sample(list(live), min(20, len(live)))):
            try: ix.insert(i, Y[j]); live[i] = len(V); V.append(Y[j]); rp += 1
            except RuntimeError: pass
        if metric in ('ip', 'l2') and live:   # a vector the index refuses: the row it would replace stays
            i = r.choice(list(live)); big = V[live[i]] * 0 + 100.0 * (np.linalg.norm(X, axis=1).max() + 1.0) / np.sqrt(d)
            try: ix.insert(i, big.astype(np.float32)); live[i] = len(V); V.append(big.astype(np.float32)); ops.append('long insert taken')
            except RuntimeError: ops.append('long insert refused')
        ops.append('replace %d' % rp); tr(ops[-1])
    if r.random() < 0.3:
        m = r.choice([1, 10, 200]); Y = scaled(m + 1)
        gone = [int(i) for i in ids.tolist() if int(i) not in live]
        pool = [10 ** 9 + 500 + j for j in range(m)] + r.sample(list(live), min(m // 3 + 1, len(live))) + r.sample(gone, min(m // 3, len(gone)))
        aid = r.sample(pool, m); aid.append(aid[r.randrange(m)])          # one id twice: the later row counts
        try:
            ix.add_many(np.array(aid, dtype=np.uint64), Y)
            for j, i in enumerate(aid): live[i] = len(V); V.append(Y[j])
            ops.append('add after build %d' % (m + 1))
        except ValueError as e:
            ops.append('add after build refused'); tr(str(e)); ix.close(); continue   # some rows went in: the model cannot follow
        tr(ops[-1])
    if r.random() < 0.25 and len(live) > 1:
        tr('compact...'); ix.compact(); ops.append('compact'); tr('compact done')
    rd = random.Random(seed + 1); gone = [i for i in ids.tolist()[:2000] if i not in live]
    for i in rd.sample(gone, min(3, len(gone))) + [8]:
        total += 1
        if ix.delete(i): bad += 1; log.append('seed %d %s %s: delete(%d) of an id not there answered True' % (seed, metric, ','.join(ops), i))
    if live and rd.random() < 0.5:
        i = rd.choice(sorted(live)[:50]); total += 1
        if not ix.delete(i): bad += 1; log.append('seed %d %s %s: delete(%d) of a live id answered False' % (seed, metric, ','.join(ops), i))
        else: del live[i]
    if r.random() < 0.3:
        p = os.path.join(tempfile.gettempdir(), 'fz_%d.kv' % os.getpid()); key = b'fz-key' if r.random() < 0.5 else None; cnt = ix.count; ix.save(p, key=key); ix.close()
        try: ix = kci_vec.KciVec.load(p, key=key)
        except RuntimeError:
            total += 1; bad += 1; os.replace(p, p + '.fail_%d' % seed)
            log.append('seed %d %s n %d d %d %s %s: save() then load() failed (key %s, %d rows), kept %s' % (seed, metric, n, d, kind, ','.join(ops), bool(key), cnt, p + '.fail_%d' % seed)); continue
        os.remove(p); ops.append('save/load' + (' key' if key else '')); tr('save/load')
    half = False   # half_floats(): an explicit choice, its rounding swaps rows within ~1e-3 (left out here)
    if half:
        try: ix.half_floats(); ops.append('half'); tr('half')
        except RuntimeError: half = False
    lid = np.array(list(live), dtype=np.int64); LX = np.array([V[live[i]] for i in lid.tolist()], dtype=np.float32)
    filt = None; fdesc = ''
    if r.random() < 0.4:
        share = r.choice([0.5, 0.05, 0.002]); allow = set(lid[rng.random(len(lid)) < share].tolist())
        if r.random() < 0.5: filt = allow; fdesc = 'set %.3f' % share
        else: filt = (lambda s: (lambda i: i in s))(allow); fdesc = 'func %.3f' % share
    if len(lid) == 0:   # every row deleted: an empty answer
        total += 1
        if ix.search(data(rng, kind, 1, d)[0] + (1.0 if metric == 'cosine' else 0.0), 10): bad += 1; log.append('seed %d: rows when none is left' % seed)
        ix.close(); continue
    for qi in range(10):
        k = r.choice([1, 10, 50, len(lid) + 3])
        q = LX[r.randrange(len(LX))].copy() if r.random() < 0.3 else data(rng, kind, 1, d)[0]
        if metric == 'cosine' and not np.any(q): q += 1.0
        if filt is None and qi % 3 == 1:
            res = ix.search_exact(q, k, threads=r.choice([4, 0]))
        else:
            res = ix.search(q, k) if filt is None else ix.search(q, k, filter=filt)
        if filt is None and qi == 0:
            mi, ms = ix.search_many(q[None, :], k=k)
            if [int(x) for x in mi[0] if x >= 0] != [i for i, _ in res]: bad += 1; log.append('seed %d: search_many differs from search' % seed)
        mask = np.ones(len(lid), bool) if filt is None else np.array([(i in filt) if isinstance(filt, set) else filt(i) for i in lid.tolist()])
        S = truth(metric, LX[mask], q); aid = lid[mask]; want = min(k, len(aid)); total += 1
        why = []
        if len(res) != want: why.append('count %d want %d' % (len(res), want))
        got = [i for i, _ in res]; pos = {i: j for j, i in enumerate(aid.tolist())}
        if any(i not in pos for i in got): why.append('id not allowed / not live')
        elif want:
            kth = np.sort(S)[::-1][want - 1]; tol = (2e-3 if half else 1e-5) * (abs(kth) + np.abs(S).max() * 0.1 + 1e-30)
            gs = np.array([S[pos[i]] for i in got])
            if len(set(got)) != len(got): why.append('duplicate ids')
            if (gs < kth - tol).any(): why.append('miss: %d rows below the %d-th (by up to %.3g)' % ((gs < kth - tol).sum(), want, (kth - gs).max()))
            if (np.diff(gs) > tol).any(): why.append('order')
        if why:
            bad += 1; log.append('seed %d %s n %d d %d %s %s %s k %d: %s' % (seed, metric, n, d, kind, ','.join(ops), fdesc, k, '; '.join(why)))
    tr('searched'); ix.close()
print('checked %d searches in %d indexes, %d wrong' % (total, runs, bad))
for l in log[:60]: print('  ' + l)
print('ALL OK' if bad == 0 else 'FAILED')
sys.exit(1 if bad else 0)
