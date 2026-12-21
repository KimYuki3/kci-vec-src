# Several vector columns in one table.   python test_kcivec_sqlite7.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, glob, time, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 32
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
D2 = D // 2 + 3; DB = 64
rng = np.random.default_rng(31)
A = rng.standard_normal((N + 50, D)).astype(np.float32); B = rng.standard_normal((N + 50, D2)).astype(np.float32)
C8 = rng.integers(-128, 128, (N + 50, D)).astype(np.int8); Bt = rng.integers(0, 256, (N + 50, DB // 8)).astype(np.uint8)
nchk = 0
def con(path=":memory:"):
    c = sqlite3.connect(path, isolation_level=None); c.enable_load_extension(True); c.load_extension(EXT); return c
def check(name, cond):
    global nchk
    if not cond: print("FAIL", name); sys.exit(1)
    nchk += 1; print("ok  ", name)
def refused(c, sql, args=()):
    try: c.execute(sql, args).fetchall(); return False
    except sqlite3.Error: return True
def dist(kind, M, q):
    M = np.stack(M)
    if kind == "bit": return (np.unpackbits(M, axis=1) != np.unpackbits(q)).sum(1).astype(np.float64)
    M = M.astype(np.float64); q = q.astype(np.float64)
    if kind == "cos": return 1 - (M @ q) / np.sqrt((M * M).sum(1) * (q @ q))
    return np.sqrt(((M - q) ** 2).sum(1))
# rows: {rowid: (a, b, c8, bits, lang)}
COLS = (("title_emb", 0, "l2", A), ("body_emb", 1, "cos", B), ("small", 2, "l2", C8), ("bits", 3, "bit", Bt))
def right(c, rows, k=10, cond="", keep=None, tbl="docs", n=4):
    ids = [i for i in sorted(rows) if keep is None or keep(i, rows[i])]
    for name, j, kind, src in COLS:
        for q in src[N + 40:N + 40 + n]:
            got = c.execute("select rowid, distance from %s where %s match ? and k = ? %s" % (tbl, name, cond), (q.tobytes(), k)).fetchall()
            dd = np.sort(dist(kind, [rows[i][j] for i in ids], q))[:k]
            if len(got) != len(dd) or len(set(g[0] for g in got)) != len(got) or any(g[0] not in ids for g in got): return False
            if not np.allclose([g[1] for g in got], dd, rtol=1e-4, atol=1e-4): return False
            if not np.allclose([g[1] for g in got], dist(kind, [rows[g[0]][j] for g in got], q), rtol=1e-4, atol=1e-4): return False
    return True
def settle(c, rows, **kw): a = right(c, rows, **kw); time.sleep(0.4); return a and right(c, rows, **kw)

d = tempfile.mkdtemp(); path = os.path.join(d, "a.db"); c = con(path); c.execute("pragma journal_mode=wal")
c.execute("create virtual table docs using kcivec(lang text, title_emb float[%d], year integer, body_emb float[%d] distance_metric=cosine, small int8[%d], +note text, bits bit[%d])" % (D, D2, D, DB))
rows = {}
c.execute("begin")
for i in range(N):
    rows[i + 1] = (A[i], B[i], C8[i], Bt[i], "ja" if i % 3 else "en")
    c.execute("insert into docs(rowid, lang, title_emb, year, body_emb, small, note, bits) values (?,?,?,?,?,?,?,?)", (i + 1, rows[i + 1][4], A[i].tobytes(), 2000 + i % 20, B[i].tobytes(), C8[i].tobytes(), "n%d" % i, Bt[i].tobytes()))
c.execute("commit")
check("a table with 4 vector columns (float, float cosine, int8, bit) between other columns: a search on each gives the true 10 by that column", settle(c, rows))
check("k = 1 and k = 60; a condition on another column; rowid in (...)", right(c, rows, k=1) and right(c, rows, k=60) and right(c, rows, cond="and lang = 'en'", keep=lambda i, r: r[4] == "en")
      and right(c, rows, cond="and rowid in (select value from json_each('[%s]'))" % ",".join(str(i) for i in range(5, 300)), keep=lambda i, r: 5 <= i < 300))
r = c.execute("select rowid, lang, title_emb, year, body_emb, small, note, bits from docs where rowid = 7").fetchone()
check("every column reads back, in the order written", r[0] == 7 and r[1] == rows[7][4] and bytes(r[2]) == A[6].tobytes() and r[3] == 2006 and bytes(r[4]) == B[6].tobytes() and bytes(r[5]) == C8[6].tobytes() and r[6] == "n6" and bytes(r[7]) == Bt[6].tobytes())
r = c.execute("select rowid, title_emb, body_emb, small, bits, note, distance from docs where body_emb match ? and k = 3", (B[N + 40].tobytes(),)).fetchall()
check("... and next to a search on the second column (the other vectors of the rows found, select * too)", len(r) == 3 and all(bytes(x[1]) == rows[x[0]][0].tobytes() and bytes(x[2]) == rows[x[0]][1].tobytes() and bytes(x[3]) == rows[x[0]][2].tobytes() and bytes(x[4]) == rows[x[0]][3].tobytes() and x[5] == "n%d" % (x[0] - 1) for x in r)
      and len(c.execute("select * from docs where bits match ? and k = 2", (Bt[N + 40].tobytes(),)).fetchone()) == 7)
r = c.execute("select rowid from docs where small match ? order by distance limit 5", (C8[N + 40].tobytes(),)).fetchall()
check("order by distance limit 5 on the third column; no k and no limit with a join", [x[0] for x in r] == [x[0] for x in c.execute("select rowid from docs where small match ? and k = 5", (C8[N + 40].tobytes(),))]
      and len(c.execute("select d.rowid from docs d join (select 1) where d.bits match ? limit 70", (Bt[N + 41].tobytes(),)).fetchall()) == 70)

# writes
with c:
    c.execute("insert into docs(rowid, lang, title_emb, year, body_emb, small, note, bits) values (?,?,?,?,?,?,?,?)", (N + 1, "ja", A[N].tobytes(), 1, B[N].tobytes(), C8[N].tobytes(), "x", Bt[N].tobytes()))
    c.execute("update docs set body_emb = ?, bits = ? where rowid = 2", (B[N + 1].tobytes(), Bt[N + 1].tobytes()))
    c.execute("update docs set title_emb = ? where rowid = 3", (A[N + 2].tobytes(),))
    c.execute("update docs set lang = 'en' where rowid = 4")
    c.execute("delete from docs where rowid in (5, 6)")
    c.execute("update docs set rowid = ? where rowid = 8", (N + 8,))
    c.execute("insert or replace into docs(rowid, lang, title_emb, year, body_emb, small, note, bits) values (?,?,?,?,?,?,?,?)", (9, "en", A[N + 3].tobytes(), 1, B[N + 3].tobytes(), C8[N + 3].tobytes(), "r", Bt[N + 3].tobytes()))
rows[N + 1] = (A[N], B[N], C8[N], Bt[N], "ja"); rows[2] = (rows[2][0], B[N + 1], rows[2][2], Bt[N + 1], rows[2][4]); rows[3] = (A[N + 2],) + rows[3][1:]
rows[4] = rows[4][:4] + ("en",); rows.pop(5); rows.pop(6); rows[N + 8] = rows.pop(8); rows[9] = (A[N + 3], B[N + 3], C8[N + 3], Bt[N + 3], "en")
check("insert, update of some vectors, of one, of another column only, delete, a rowid moved, INSERT OR REPLACE: every column's search follows",
      settle(c, rows) and right(c, rows, cond="and lang = 'en'", keep=lambda i, r: r[4] == "en") and c.execute("select count(*) from docs").fetchone()[0] == len(rows)
      and [c.execute("select count(*) from docs_v%d_rows" % j).fetchone()[0] for j in (1, 2, 3)] == [len(rows)] * 3)
c.execute("begin"); c.execute("delete from docs where rowid = 2"); c.execute("insert into docs(rowid, title_emb, body_emb, small, bits) values (?,?,?,?,?)", (N + 30, A[N + 5].tobytes(), B[N + 5].tobytes(), C8[N + 5].tobytes(), Bt[N + 5].tobytes()))
inside = right(c, {**{i: x for i, x in rows.items() if i != 2}, N + 30: (A[N + 5], B[N + 5], C8[N + 5], Bt[N + 5], None)}); c.execute("rollback")
check("inside a transaction its rows are seen by every column; after ROLLBACK they are gone", inside and settle(c, rows))
c.execute("begin"); c.execute("savepoint s1"); c.execute("delete from docs where rowid < 100"); c.execute("rollback to s1"); c.execute("release s1"); c.execute("commit")
check("ROLLBACK TO a savepoint", settle(c, rows))
n0 = c.execute("select count(*) from docs").fetchone()[0]
check("refused, and nothing is written: a bad second vector, a bad fourth vector, a missing vector, MATCH with a vector of the other column's length",
      refused(c, "insert into docs(rowid, title_emb, body_emb, small, bits) values (900001,?,?,?,?)", (A[0].tobytes(), A[0].tobytes(), C8[0].tobytes(), Bt[0].tobytes()))
      and refused(c, "insert into docs(rowid, title_emb, body_emb, small, bits) values (900001,?,?,?,?)", (A[0].tobytes(), B[0].tobytes(), C8[0].tobytes(), b"\0"))
      and refused(c, "insert into docs(rowid, title_emb, body_emb, small) values (900001,?,?,?)", (A[0].tobytes(), B[0].tobytes(), C8[0].tobytes()))
      and refused(c, "update docs set bits = ? where rowid = 2", (b"\0",)) and refused(c, "select rowid from docs where body_emb match ? and k = 3", (A[0].tobytes(),))
      and c.execute("select count(*) from docs").fetchone()[0] == n0 and c.execute("select count(*) from docs_v1_rows").fetchone()[0] == n0 and settle(c, rows))
c2 = con(path); ok = right(c2, rows)
with c2: c2.execute("update docs set small = ? where rowid = 11", (C8[N + 6].tobytes(),))
rows[11] = rows[11][:2] + (C8[N + 6],) + rows[11][3:]
check("another connection reads every column; what it writes to the third is seen by the first", ok and right(c2, rows) and settle(c, rows)); c2.close()

# commands, rename, drop
with c: c.execute("insert into docs(docs) values ('max-memory=0.001')")
ok = right(c, rows)
with c: c.execute("insert into docs(docs) values ('max-memory=0')")
with c: c.execute("insert into docs(docs) values ('save-index')")
files = glob.glob(path + "-kcivec-*"); c2 = con(path); ok2 = right(c2, rows)
with c2: c2.execute("delete from docs where rowid = 12")
rows.pop(12)
check("max-memory and save-index are for every column (%d index files); a new connection answers, and after a delete" % len(files), ok and ok2 and len(files) == 4 and right(c2, rows) and settle(c, rows)); c2.close()
with c: c.execute("insert into docs(docs) values ('drop-index')")
c.execute("alter table docs rename to papers"); c.close(); c = con(path)
check("drop-index removes the files; after ALTER TABLE RENAME and opening again every column answers", glob.glob(path + "-kcivec-*") == [] and right(c, rows, tbl="papers")
      and c.execute("select count(*) from sqlite_master where name like 'papers_v%'").fetchone()[0] >= 9 and c.execute("select count(*) from sqlite_master where type = 'table' and name like 'docs%'").fetchone()[0] == 0)
with c: c.execute("insert into papers(rowid, title_emb, body_emb, small, bits) values (?,?,?,?,?)", (N + 31, A[N + 7].tobytes(), B[N + 7].tobytes(), C8[N + 7].tobytes(), Bt[N + 7].tobytes()))
rows[N + 31] = (A[N + 7], B[N + 7], C8[N + 7], Bt[N + 7], None)
check("... and a row written there is found", settle(c, rows, tbl="papers"))
c.execute("drop table papers")
check("DROP TABLE takes every table behind it away", c.execute("select count(*) from sqlite_master").fetchone()[0] == 0)

# a key column, two columns only, the name vec0, limits
c.execute("create virtual table t using kcivec(id text primary key, a float[4], b float[2])")
with c: c.executemany("insert into t(id, a, b) values (?,?,?)", [("x", "[1,0,0,0]", "[0,1]"), ("y", "[0,1,0,0]", "[1,0]"), ("z", "[0,0,1,0]", "[0.9,0.1]")])
with c: c.execute("insert or replace into t(id, a, b) values ('y', '[0,0,0,1]', '[0,-1]')")
check("a text key column with two vector columns; INSERT OR REPLACE by the key replaces both vectors",
      c.execute("select id from t where b match '[1,0]' and k = 2").fetchall() == [("z",), ("x",)] and c.execute("select id from t where a match '[0,0,0,1]' and k = 1").fetchall() == [("y",)]
      and c.execute("select count(*) from t_v1_rows").fetchone()[0] == 3 and c.execute("select id, vec_to_json(b) from t where id = 'y'").fetchall() == [("y", "[0.000000,-1.000000]")])
c3 = con(); c3.execute("select kcivec_as_vec0()"); c3.execute("create virtual table z using vec0(doc_id integer primary key, e1 float[2], e2 float[3])")
c3.execute("insert into z(doc_id, e1, e2) values (10, '[1,0]', '[0,0,1]'), (20, '[0,1]', '[1,0,0]')")
check("USING vec0(...) with an integer key column and two vector columns", c3.execute("select doc_id from z where e2 match '[1,0,0]' and k = 1").fetchall() == [(20,)] and c3.execute("select doc_id from z where e1 match '[1,0]' and k = 1").fetchall() == [(10,)])
check("refused: 5 vector columns, two vector columns of one name", refused(c3, "create virtual table q using kcivec(a float[2], b float[2], c float[2], d float[2], e float[2])") and refused(c3, "create virtual table q using kcivec(a float[2], a float[2])"))
c3.close(); c.close(); shutil.rmtree(d, ignore_errors=True)
print("ALL OK (%d checks, %d x %d)" % (nchk, N, D))
