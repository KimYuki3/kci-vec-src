"""Tests of the SQLite extension (kcivec.so in the current directory). usage: python3 test_kcivec_sqlite.py [rows] [dim]
Every answer is compared with numpy brute force. With the sqlite-vec package installed, the same SQL is also run on vec0."""
import sqlite3, sys, os, time, tempfile, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 384
rng = np.random.default_rng(1); X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((200, D)).astype(np.float32); K = 10
def con(path=":memory:"):
    c = sqlite3.connect(path); c.enable_load_extension(True); c.load_extension("./kcivec"); return c
def l2(q, rows=None):
    d = ((X if rows is None else X[rows]) - q) ** 2; return d.sum(1)
def same(got, d, k):       # got: rowids (1-based); d: brute-force squared distances over the candidates (index -> distance), as a dict or array
    want = np.sort(np.fromiter(d.values(), dtype=np.float64) if isinstance(d, dict) else d)[:k]
    gd = np.sort([d[g - 1] for g in got]); return len(got) == len(want) and np.allclose(gd, want, rtol=1e-4, atol=1e-4)
ok = 0
def check(name, cond):
    global ok
    print("ok  " if cond else "FAIL", name, flush=True); ok += bool(cond); assert cond, name
c = con(); c.execute(f"create virtual table v using kcivec(embedding float[{D}])"); t = time.time()
with c: c.executemany("insert into v(rowid, embedding) values (?, ?)", ((i + 1, X[i].tobytes()) for i in range(N)))
tin = time.time() - t; t = time.time(); c.execute("select rowid from v where embedding match ? and k = 1", (Q[0].tobytes(),)).fetchall(); tfirst = time.time() - t
t = time.time(); res = [[r[0] for r in c.execute("select rowid, distance from v where embedding match ? and k = ?", (q.tobytes(), K))] for q in Q]; tq = (time.time() - t) / len(Q) * 1000
check("L2: the 10 nearest equal brute force for 200 questions", all(same(r, l2(q), K) for r, q in zip(res, Q)))
r = c.execute("select rowid, distance from v where embedding match ? order by distance limit 5", (Q[1].tobytes(),)).fetchall()
check("ORDER BY distance LIMIT 5 gives 5 rows, nearest first, distance = sqrt of the squared distance", len(r) == 5 and all(a[1] <= b[1] for a, b in zip(r, r[1:])) and abs(r[0][1] - np.sqrt(l2(Q[1]).min())) < 1e-3)
txt = "[" + ",".join(repr(float(x)) for x in Q[2]) + "]"
check("a query given as text finds the same rows as the blob", [x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (txt,))] == [x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (Q[2].tobytes(),))])
c.execute("create table meta(id integer primary key, grp integer)"); c.executemany("insert into meta values (?, ?)", ((i + 1, i % 1000) for i in range(N)))
for name, cond, rows in (("5 % of the rows", "grp < 50", np.where(np.arange(N) % 1000 < 50)[0]), ("0.1 % of the rows", "grp = 7", np.where(np.arange(N) % 1000 == 7)[0])):
    good = True
    for q in Q[:50]:
        got = [x[0] for x in c.execute(f"select rowid from v where embedding match ? and k = 10 and rowid in (select id from meta where {cond})", (q.tobytes(),))]
        d = dict(zip(rows.tolist(), l2(q, rows).tolist())); good &= all(g - 1 in d for g in got) and same(got, d, min(K, len(rows)))
    check("rowid IN (...), " + name + ": the 10 nearest among them, none from outside, none short", good)
gone = list(range(1, 101))
with c: c.executemany("delete from v where rowid = ?", ((g,) for g in gone))
good = True
for q in Q[:50]:
    got = [x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (q.tobytes(),))]; d = l2(q); d[:100] = np.inf; good &= min(got) > 100 and same(got, d, K)
check("after DELETE of 100 rows: not returned, the rest equal brute force", good)
check("the deleted vectors are gone from the table", c.execute("select count(*) from v_rows where rowid <= 100").fetchone()[0] == 0 and c.execute("select count(*) from v").fetchone()[0] == N - 100)
with c: c.execute("update v set embedding = ? where rowid = 500", (Q[3].tobytes(),))
r = c.execute("select rowid, distance from v where embedding match ? and k = 1", (Q[3].tobytes(),)).fetchone(); check("after UPDATE the row is found by its new vector, at distance 0", r[0] == 500 and r[1] == 0.0)
c.execute("begin"); c.execute("insert into v(rowid, embedding) values (?, ?)", (N + 5, Q[4].tobytes()))
inside = c.execute("select rowid from v where embedding match ? and k = 1", (Q[4].tobytes(),)).fetchone()[0]; c.execute("rollback")
after = c.execute("select rowid from v where embedding match ? and k = 1", (Q[4].tobytes(),)).fetchone()[0]
check("a row inserted in a transaction is found inside it and not after ROLLBACK", inside == N + 5 and after != N + 5)
for name, sql, arg in (("a blob of the wrong size is refused", "insert into v(rowid, embedding) values (999999, ?)", (b"\0" * 8,)),
                       ("a second row with the same rowid is refused", "insert into v(rowid, embedding) values (500, ?)", (Q[0].tobytes(),))):
    try: c.execute(sql, arg).fetchall(); good = False
    except sqlite3.Error as e: good = True; msg = str(e)
    check(name + " (" + msg[:60] + ")", good)
r = c.execute("select rowid, distance from v where embedding match ?", (Q[0].tobytes(),)).fetchall()
check("a search without k or LIMIT gives every row, nearest first", len(r) == c.execute("select count(*) from v").fetchall()[0][0] and all(r[i][1] <= r[i + 1][1] for i in range(len(r) - 1)) and len(set(x[0] for x in r)) == len(r))
check("one row by rowid gives its vector back", c.execute("select embedding from v where rowid = 777").fetchone()[0] == X[776].tobytes())
c.close()
p = os.path.join(tempfile.mkdtemp(), "t.db"); c = con(p); c.execute(f"create virtual table v using kcivec(embedding float[{D}] distance_metric=cosine)")
with c: c.executemany("insert into v(rowid, embedding) values (?, ?)", ((i + 1, X[i].tobytes()) for i in range(N)))
Xn = X / np.linalg.norm(X, axis=1, keepdims=True); cosd = lambda q: 1 - Xn @ (q / np.linalg.norm(q))
a = [[x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (q.tobytes(),))] for q in Q[:50]]
check("cosine: the 10 nearest equal brute force", all(same(r, cosd(q), K) for r, q in zip(a, Q)))
c.close(); size = os.path.getsize(p); c = con(p)
b = [[x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (q.tobytes(),))] for q in Q[:50]]
check("the file closed and opened again gives the same answers (%.1f MB for %d x %d)" % (size / 1e6, N, D), a == b)
c.execute("vacuum"); check("VACUUM runs and the answers stay", [x[0] for x in c.execute("select rowid from v where embedding match ? and k = 10", (Q[0].tobytes(),))] == a[0])
c.execute("drop table v"); check("DROP TABLE removes the shadow table", c.execute("select count(*) from sqlite_master where name like 'v%'").fetchone()[0] == 0); c.close()
print(f"kcivec   {N} x {D}: insert {tin:.2f} s | first search (index made) {tfirst * 1000:.0f} ms | then {tq:.2f} ms a question")
try:
    import sqlite_vec
    c = sqlite3.connect(":memory:"); c.enable_load_extension(True); sqlite_vec.load(c); c.execute(f"create virtual table v using vec0(embedding float[{D}])"); t = time.time()
    with c: c.executemany("insert into v(rowid, embedding) values (?, ?)", ((i + 1, X[i].tobytes()) for i in range(N)))
    tin = time.time() - t; t = time.time(); res2 = [[r[0] for r in c.execute("select rowid, distance from v where embedding match ? and k = ?", (q.tobytes(), K))] for q in Q]; tq2 = (time.time() - t) / len(Q) * 1000
    print(f"sqlite-vec {sqlite_vec.__version__} vec0, the same SQL: insert {tin:.2f} s | {tq2:.2f} ms a question | answers equal brute force: {all(same(r, l2(q), K) for r, q in zip(res2, Q))}")
except ImportError: print("sqlite-vec is not installed: no comparison")
print("ALL OK", ok)
