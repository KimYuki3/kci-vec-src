# Tables over the memory limit: the answers must be the ones reading the whole table gives.
#   python test_kcivec_sqlite6.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, json, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 96
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
rng = np.random.default_rng(23)
X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((20, D)).astype(np.float32)
X[N // 2:N // 2 + 200] = X[7] + 1e-3 * rng.standard_normal((200, D)).astype(np.float32)     # 200 rows very near row 8
X[10:20] *= 1000; X[20:30] *= 0.001; X[30] = 0; X[31:36] = X[40]                            # large, small, zero, the same row 6 times
Q[3] = X[7]; Q[4] = X[12]; Q[5] = X[22]; Q[6] = X[40]; Q[7] = 0
MB = N * D * 3 / 1048576.0                                   # over this: no index (5 bytes a value); the small copy (1 byte a value) fits
nchk = 0
def con(path=":memory:"):
    c = sqlite3.connect(path, isolation_level=None); c.enable_load_extension(True); c.load_extension(EXT); return c
def check(name, cond):
    global nchk
    if not cond: print("FAIL", name); sys.exit(1)
    nchk += 1; print("ok  ", name)
def stats(c): return json.loads(c.execute("select kcivec_small_copy_stats()").fetchone()[0])
def truth(rows, q, k, cos):
    ids = np.array(sorted(rows)); M = np.stack([rows[i] for i in ids]).astype(np.float64); q = q.astype(np.float64)
    with np.errstate(all="ignore"):
        d = 1 - (M @ q) / np.sqrt((M * M).sum(1) * (q @ q)) if cos else np.sqrt(((M - q) ** 2).sum(1))
    if cos: d = np.where(np.isfinite(d), d, 1.0)
    return np.sort(d)[:k]
def right(c, rows, tbl, cos=False, k=10, cond="", qs=None, as8=False):
    for q in (Q if qs is None else qs):
        got = c.execute("select rowid, distance from %s where embedding match ? and k = ? %s" % (tbl, cond), (q.astype(np.int8).tobytes() if as8 else q.tobytes(), k)).fetchall()
        dd = truth(rows, q, k, cos); sc = float(np.abs(dd).max()) + 1e-6
        if len(got) != len(dd) or len(set(g[0] for g in got)) != len(got) or any(g[0] not in rows for g in got): return False
        if not np.allclose([g[1] for g in got], dd, rtol=2e-4, atol=2e-4 * (1 if cos else sc)): return False
    return True

d = tempfile.mkdtemp(); path = os.path.join(d, "a.db"); c = con(path); c.execute("pragma journal_mode=wal")
for tbl, decl, cos in (("f", "float[%d]" % D, False), ("fc", "float[%d] distance_metric=cosine" % D, True)):
    c.execute("create virtual table %s using kcivec(embedding %s, lang text)" % (tbl, decl))
    with c: c.executemany("insert into %s(rowid, embedding, lang) values (?,?,?)" % tbl, ((i + 1, X[i].tobytes(), "ja" if i % 3 else "en") for i in range(N)))
    with c: c.execute("insert into %s(%s) values ('max-memory=%f')" % (tbl, tbl, MB))
    rows = {i + 1: X[i] for i in range(N)}; s0 = stats(c)
    a = right(c, rows, tbl, cos); s1 = stats(c); b = right(c, rows, tbl, cos); s2 = stats(c)
    check("%s: over the limit, the first two searches read the table and the second makes the small copy; the true 10 every time (also for a query that is a row, a huge row, a tiny row, a zero query)" % tbl,
          a and b and s1["made"] == s0["made"] + 1 and s2["made"] == s1["made"])
    check("%s: the searches after it go by the copy and read few rows (%d rows for 20 searches of %d)" % (tbl, s2["rows_read"] - s1["rows_read"], N),
          s2["searches"] - s1["searches"] >= 18 and s2["rows_read"] - s1["rows_read"] < 20 * (N // 10 + 100))
    check("%s: k = 1, k = 50, and k so large that the table is read after all" % tbl, right(c, rows, tbl, cos, k=1) and right(c, rows, tbl, cos, k=50) and right(c, rows, tbl, cos, k=N // 2, qs=Q[:2]) and stats(c)["table_read"] > s2["table_read"])
    en = {i: x for i, x in rows.items() if (i - 1) % 3 == 0}
    check("%s: with a condition on another column and with rowid in (...)" % tbl, right(c, en, tbl, cos, cond="and lang = 'en'") and right(c, {i: rows[i] for i in range(1, 400)}, tbl, cos, cond="and rowid < 400", qs=Q[:6]))
    with c:
        c.execute("insert into %s(rowid, embedding) values (?, ?)" % tbl, (N + 1, Q[0].tobytes())); c.execute("update %s set embedding = ? where rowid = 2" % tbl, (Q[1].tobytes(),)); c.execute("delete from %s where rowid in (3, 8)" % tbl)
    rows[N + 1] = Q[0]; rows[2] = Q[1]; rows.pop(3); rows.pop(8); s3 = stats(c)
    ok = right(c, rows, tbl, cos); s4 = stats(c)
    check("%s: after an insert, an update and a delete the copy is made again (by the second search) and the answers follow" % tbl, ok and s4["made"] == s3["made"] + 1 and right(c, rows, tbl, cos))
    s9 = stats(c); ok = True
    for j in range(4):
        with c: c.execute("update %s set embedding = ? where rowid = 2" % tbl, (Q[10 + j].tobytes(),))
        rows[2] = Q[10 + j]; ok = ok and right(c, rows, tbl, cos, qs=Q[j:j + 1])
    check("%s: written before every search: the table is read each time, no copy is made, the answers are right" % tbl, ok and stats(c)["made"] == s9["made"] and stats(c)["searches"] == s9["searches"])
    c.execute("begin"); c.execute("delete from %s where rowid = 2" % tbl); c.execute("insert into %s(rowid, embedding) values (?, ?)" % tbl, (N + 2, Q[2].tobytes()))
    inside = right(c, {**{i: x for i, x in rows.items() if i != 2}, N + 2: Q[2]}, tbl, cos, qs=Q[:6]); c.execute("rollback")
    check("%s: inside a transaction its rows are seen; after ROLLBACK they are gone" % tbl, inside and right(c, rows, tbl, cos))
    c2 = con(path); ok = right(c2, rows, tbl, cos)
    with c2: c2.execute("insert into %s(rowid, embedding) values (?, ?)" % tbl, (N + 3, Q[8].tobytes()))
    rows[N + 3] = Q[8]
    check("%s: another connection, and a row it writes is seen by the first" % tbl, ok and right(c2, rows, tbl, cos) and right(c, rows, tbl, cos)); c2.close()
    with c: c.execute("insert into %s(%s) values ('max-memory=0')" % (tbl, tbl))
    s5 = stats(c); ok = right(c, rows, tbl, cos); s6 = stats(c)
    check("%s: with the limit taken away the copy is not used; with a limit too small for it the table is read" % tbl, ok and s6["searches"] == s5["searches"] and s6["made"] == s5["made"])
    with c: c.execute("insert into %s(%s) values ('max-memory=%f')" % (tbl, tbl, N * D * 0.5 / 1048576.0))
    s7 = stats(c); ok = right(c, rows, tbl, cos, qs=Q[:6]) and right(c, rows, tbl, cos, qs=Q[:6]); s8 = stats(c)
    check("%s: ... the true 10 there too" % tbl, ok and s8["made"] == s7["made"] and s8["searches"] == s7["searches"])

# int8 columns: the copy is the rows themselves
I8 = rng.integers(-128, 128, (N, D)).astype(np.int8); I8[0] = -128; I8[1] = 127; I8[2] = 0; Q8 = rng.integers(-128, 128, (20, D)).astype(np.int8); Q8[3] = I8[9]
for tbl, decl, cos in (("i", "int8[%d]" % D, False), ("ic", "int8[%d] distance_metric=cosine" % D, True)):
    c.execute("create virtual table %s using kcivec(embedding %s)" % (tbl, decl))
    with c: c.executemany("insert into %s(rowid, embedding) values (?,?)" % tbl, ((i + 1, I8[i].tobytes()) for i in range(N)))
    with c: c.execute("insert into %s(%s) values ('max-memory=%f')" % (tbl, tbl, MB))
    rows = {i + 1: I8[i] for i in range(N)}; s0 = stats(c)
    a = right(c, rows, tbl, cos, qs=Q8, as8=True); s1 = stats(c); b = right(c, rows, tbl, cos, qs=Q8, as8=True); s2 = stats(c)
    check("%s: an int8 column over the limit: the true 10 reading the table and by the copy (%d rows read for 20 searches)" % (tbl, s2["rows_read"] - s1["rows_read"]),
          a and b and s1["made"] == s0["made"] + 1 and s2["searches"] - s1["searches"] >= 18)
    with c: c.execute("update %s set embedding = ? where rowid = 5" % tbl, (Q8[0].tobytes(),))
    rows[5] = Q8[0]
    check("%s: ... and after an update" % tbl, right(c, rows, tbl, cos, qs=Q8, as8=True) and right(c, rows, tbl, cos, qs=Q8, as8=True))
c.close(); shutil.rmtree(d, ignore_errors=True)
print("ALL OK (%d checks, %d x %d)" % (nchk, N, D))
