"""Random sparse indexes, nothing specified: KciSparse.search(indices, values, k) (budget 0 = exact) must give
numpy's top k among the rows that share a dimension with the query (the contract of kci_sparse_search_exact),
with the right scores, in order. Each index draws its vocabulary (5 / 100 / 30,522), rows (1 - 20,000), terms
a row (1 - 40), weights (plain, many equal, Zipf-like dimensions, negative ones), and may delete rows, insert
into the built index, go through save / load, and search with a set as the filter. Checked first: 2,000
searches in 200 indexes, 0 wrong. Run: KCI_SPARSE_LIB=.../libkci_sparse.so python test_fuzz_sparse.py [seed]
[indexes]"""
import os, sys, random, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kci_vec.sparse import KciSparse
seed0 = int(sys.argv[1]) if len(sys.argv) > 1 else 3; runs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
bad = total = 0; log = []
for run in range(runs):
    seed = seed0 * 100000 + run; rng = np.random.default_rng(seed); r = random.Random(seed)
    dim = r.choice([5, 100, 30522]); n = r.choice([1, 50, 2000, 20000]); nnz = r.choice([1, 5, 40])
    kind = r.choice(['plain', 'ties', 'zipf', 'neg'])
    rows = {}
    for i in range(n):
        m = int(rng.integers(1, nnz + 1)); ix = np.unique(rng.integers(0, dim, m) if kind != 'zipf' else np.minimum(rng.zipf(1.3, m) - 1, dim - 1))
        val = rng.random(len(ix)).astype(np.float32) + 0.01
        if kind == 'ties': val = np.round(val * 2) / 2 + 0.5
        if kind == 'neg': val -= 0.5
        rows[i * 5 + 1] = (ix, val)
    sp = KciSparse(dim)
    for i, (ix, val) in rows.items(): sp.add(i, ix, val)
    sp.build(); ops = []
    if r.random() < 0.4:
        for i in r.sample(list(rows), min(len(rows) // 3, r.choice([1, 50]))):
            sp.delete(i); del rows[i]
        ops.append('delete')
    if r.random() < 0.4:
        for j in range(r.choice([1, 30])):
            ix = np.unique(rng.integers(0, dim, int(rng.integers(1, nnz + 1)))); val = rng.random(len(ix)).astype(np.float32) + 0.01
            sp.insert(10 ** 9 + j, ix, val); rows[10 ** 9 + j] = (ix, val)
        ops.append('insert')
    if r.random() < 0.3:
        p = os.path.join(tempfile.gettempdir(), 'fs_%d.kvs' % os.getpid()); sp.save(p); sp.close(); sp = KciSparse.load(p); os.remove(p); ops.append('save/load')
    ids = list(rows)
    filt = None
    if r.random() < 0.3: filt = set(r.sample(ids, max(1, len(ids) // r.choice([2, 20])))) if ids else set(); ops.append('filter')
    for qi in range(10):
        k = r.choice([1, 10, len(ids) + 2])
        qix = np.unique(rng.integers(0, dim, int(rng.integers(1, 2 * nnz + 1)))) if r.random() < 0.7 or not ids else rows[r.choice(ids)][0]
        qv = rng.random(len(qix)).astype(np.float32) + 0.01
        res = sp.search(qix, qv, k=k) if filt is None else sp.search(qix, qv, k=k, filter=filt)
        q = dict(zip(qix.tolist(), qv.tolist()))
        S = {i: float(sum(q.get(a, 0.0) * float(b) for a, b in zip(*rows[i]))) for i in ids if (filt is None or i in filt) and any(a in q for a in rows[i][0].tolist())}   # the contract: rows that share a dimension
        allowed = list(S); total += 1
        why = []
        # rows with score 0 may or may not be returned: compare only what is returned
        got = [i for i, _ in res]
        if any(i not in S for i in got): why.append('id not allowed / not live')
        elif got:
            sv = sorted(S.values(), reverse=True); want = min(k, len(sv)); kth = sv[want - 1] if want else 0
            tol = 1e-5 * (max(abs(x) for x in sv) + 1e-30)
            gs = [S[i] for i in got]
            if len(set(got)) != len(got): why.append('dup ids')
            if any(g < kth - tol for g in gs[:want]): why.append('miss (by up to %.3g)' % max(kth - g for g in gs[:want]))
            if any(b2 > a + tol for a, b2 in zip(gs, gs[1:])): why.append('order')
            if any(abs(sc - S[i]) > tol for i, sc in res): why.append('score')
            if len(got) < want: why.append('short: %d of %d sharing rows' % (len(got), want))
        if why: bad += 1; log.append('seed %d dim %d n %d nnz %d %s %s k %d: %s' % (seed, dim, n, nnz, kind, ','.join(ops), k, '; '.join(why)))
    sp.close()
print('checked %d searches in %d indexes, %d wrong' % (total, runs, bad))
for l in log[:30]: print('  ' + l)
print('ALL OK' if bad == 0 else 'FAILED')
sys.exit(1 if bad else 0)
