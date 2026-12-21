# kcivec_search: the k nearest rows of an ordinary table.   python test_kcivec_sqlite4.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, json, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 32
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
rng = np.random.default_rng(7); X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((20, D)).astype(np.float32)
nchk = 0
def con(path=":memory:"):
    c = sqlite3.connect(path, isolation_level=None); c.enable_load_extension(True); c.load_extension(EXT); return c
def check(name, cond):
    global nchk
    if not cond: print("FAIL", name); sys.exit(1)
    nchk += 1; print("ok  ", name)
def refused(c, sql, args=()):
    try: c.execute(sql, args).fetchall(); return False
    except sqlite3.Error as e: return "kcivec" in str(e) or True
def truth(rows, q, k=10, cos=False):                         # rows: {rowid: vector}
    ids = np.array(sorted(rows)); M = np.stack([rows[i] for i in ids])
    d = 1 - (M @ q) / np.sqrt((M * M).sum(1) * (q @ q)) if cos else np.sqrt(((M - q) ** 2).sum(1))
    o = np.argsort(d, kind="stable")[:k]; return [int(i) for i in ids[o]], d[o]
def ask(c, q, k=10, tbl="docs", col="embedding", metric=None):
    if metric: return c.execute("select rowid, distance from kcivec_search(?, ?, ?, ?, ?)", (tbl, col, q.tobytes(), k, metric)).fetchall()
    return c.execute("select rowid, distance from kcivec_search(?, ?, ?, ?)", (tbl, col, q.tobytes(), k)).fetchall()
def right(c, rows, k=10, n=5, **kw):
    for q in Q[:n]:
        got = ask(c, q, k, **kw); ids, d = truth(rows, q, k, kw.get("metric") == "cosine")
        if len(got) != len(ids) or not np.allclose([g[1] for g in got], d, rtol=1e-4, atol=1e-4): return False
        if [g[1] for g in got] != sorted(g[1] for g in got): return False
    return True

d = tempfile.mkdtemp(); path = os.path.join(d, "a.db")
c = con(path); c.execute("pragma journal_mode=wal")
c.execute("create table docs(id integer primary key, title text, lang text, embedding blob)")
c.execute("begin"); c.executemany("insert into docs values (?,?,?,?)", ((i + 1, "t%d" % (i + 1), "ja" if i % 3 else "en", X[i].tobytes()) for i in range(N))); c.execute("commit")
rows = {i + 1: X[i] for i in range(N)}
def kept(cc=None): return (cc or c).execute("select kcivec_search_indexes(1)").fetchone()[0]   # waits for an index being made
def stats(cc=None): return json.loads((cc or c).execute("select kcivec_search_stats()").fetchone()[0])
check("the first search reads the table: the true 10, no index kept", right(c, rows, n=1) and kept() == 0)
check("the searches after it: the true 10, from an index kept in memory", right(c, rows) and kept() == 1)
check("k = 1 and k = 100", right(c, rows, k=1) and right(c, rows, k=100))
check("k larger than the table: every row, in order", len(ask(c, Q[0], N + 50)) == N and right(c, rows, k=N + 50, n=1))
got = c.execute("select d.title, s.distance from kcivec_search('docs', 'embedding', ?, 5) as s join docs as d on d.id = s.rowid order by s.distance", (Q[0].tobytes(),)).fetchall()
check("joined to the table itself", [g[0] for g in got] == ["t%d" % i for i in truth(rows, Q[0], 5)[0]])
got = c.execute("select s.rowid from kcivec_search('docs', 'embedding', ?, 50) as s join docs as d on d.id = s.rowid where d.lang = 'en' order by s.distance", (Q[0].tobytes(),)).fetchall()
check("a condition of the table on the joined rows", [g[0] for g in got] == [i for i in truth(rows, Q[0], 50)[0] if (i - 1) % 3 == 0])
check("the query as text", [g[0] for g in c.execute("select rowid from kcivec_search('docs', 'embedding', ?, 10)", ("[" + ", ".join("%.9g" % v for v in Q[0]) + "]",))] == truth(rows, Q[0])[0])
check("cosine: its own index", right(c, rows, metric="cosine") and right(c, rows, metric="cosine") and kept() == 2)
# writes by this connection
c.execute("insert into docs values (?,?,?,?)", (N + 1, "new", "ja", Q[0].tobytes())); rows[N + 1] = Q[0]
check("a row inserted after the index was made is found at once", ask(c, Q[0], 1)[0][0] == N + 1 and right(c, rows) and right(c, rows) and kept() == 2)
s0 = stats()
c.execute("delete from docs where id = ?", (N + 1,)); del rows[N + 1]
check("a deleted row is gone at once", ask(c, Q[0], 1)[0][0] != N + 1 and right(c, rows) and right(c, rows))
s1 = stats()
check("the search after the write read the table once and brought the index up to date; the 10 after it came from the index", (s1["table"] - s0["table"], s1["updated"] - s0["updated"], s1["built"] - s0["built"], s1["index"] - s0["index"]) == (1, 1, 0, 10))
c.execute("update docs set embedding = ? where id = 5", (Q[1].tobytes(),)); rows[5] = Q[1]
check("an updated vector is the one searched", ask(c, Q[1], 1)[0] [0] == 5 and right(c, rows) and right(c, rows))
right(c, rows)
c.execute("begin"); c.execute("insert into docs values (?,?,?,?)", (N + 2, "tx", "ja", Q[2].tobytes()))
in_tx = ask(c, Q[2], 1)[0][0] == N + 2 and ask(c, Q[2], 1)[0][0] == N + 2 and ask(c, Q[2], 1)[0][0] == N + 2
c.execute("rollback")
check("inside a transaction the new row is found; after the rollback it is not (3 searches each)", in_tx and all(ask(c, Q[2], 1)[0][0] != N + 2 for _ in range(3)) and right(c, rows))
c.execute("savepoint a"); c.execute("delete from docs where id = 7"); gone = all(7 not in [g[0] for g in ask(c, X[6], 3)] for _ in range(3)); c.execute("rollback to a"); c.execute("release a")
check("the same with a savepoint", gone and all(ask(c, X[6], 1)[0][0] == 7 for _ in range(3)))
# another connection writes
c2 = con(path); right(c, rows); right(c, rows)
c2.execute("insert into docs values (?,?,?,?)", (N + 3, "other", "ja", Q[3].tobytes())); rows[N + 3] = Q[3]
check("a row another connection wrote is found", ask(c, Q[3], 1)[0][0] == N + 3 and right(c, rows) and right(c, rows) and right(c2, rows))
c2.execute("delete from docs where id = ?", (N + 3,)); del rows[N + 3]
check("and one it deleted is gone", ask(c, Q[3], 1)[0][0] != N + 3 and right(c, rows))
c2.close()
# other tables, other shapes
c.execute("create table notes(k text primary key, v blob, w)")
c.execute("begin"); c.executemany("insert into notes values (?,?,?)", (("k%d" % i, X[i].tobytes(), "[" + ",".join("%.9g" % v for v in X[i]) + "]") for i in range(200))); c.execute("commit")
nr = {r[0]: X[int(r[1][1:])] for r in c.execute("select rowid, k from notes")}
check("a table with a text key (its rowid comes back), and a second table next to the first", right(c, nr, tbl="notes", col="v") and right(c, nr, tbl="notes", col="v") and right(c, rows))
check("vectors kept as text", right(c, nr, tbl="notes", col="w") and right(c, nr, tbl="notes", col="w"))
c.execute("update notes set v = null where k in ('k3', 'k4')"); n2 = {r[0]: X[int(r[1][1:])] for r in c.execute("select rowid, k from notes where k not in ('k3', 'k4')")}
check("rows with NULL are passed over", right(c, n2, tbl="notes", col="v") and right(c, n2, tbl="notes", col="v"))
c.execute("update notes set v = x'00000000' where k = 'k9'")
check("a vector of another length is refused, both times", refused(c, "select * from kcivec_search('notes', 'v', ?, 3)", (Q[0].tobytes(),)) and refused(c, "select * from kcivec_search('notes', 'v', ?, 3)", (Q[0].tobytes(),)))
c.execute("create table z(v blob)"); c.execute("insert into z values (?), (?), (?)", (np.zeros(D, np.float32).tobytes(), X[0].tobytes(), X[1].tobytes()))
zr = {1: np.zeros(D, np.float32), 2: X[0], 3: X[1]}
check("a zero vector in the table (L2)", right(c, zr, tbl="z", col="v") and right(c, zr, tbl="z", col="v") and right(c, zr, tbl="z", col="v"))
gz = [ask(c, Q[0], 3, tbl="z", col="v", metric="cosine") for _ in range(3)]
check("a zero vector in the table (cosine): distance 1, the same answer 3 times", gz[0] == gz[1] == gz[2] and len(gz[0]) == 3 and abs(dict(gz[0])[1] - 1.0) < 1e-6)
c.execute("create table e(v blob)")
check("an empty table: no rows, 3 times", all(ask(c, Q[0], 3, tbl="e", col="v") == [] for _ in range(3)))
c.execute("drop table z"); c.execute("create table z(v blob)"); c.execute("insert into z values (?)", (X[2].tobytes(),))
check("a table dropped and made again", [g[0] for g in ask(c, X[2], 5, tbl="z", col="v")] == [1])
check("refused: no such table, no such column, k = 0, a bad metric, a bad query, too few arguments",
      refused(c, "select * from kcivec_search('nope', 'v', ?, 3)", (Q[0].tobytes(),)) and refused(c, "select * from kcivec_search('docs', 'nope', ?, 3)", (Q[0].tobytes(),)) and
      refused(c, "select * from kcivec_search('docs', 'embedding', ?, 0)", (Q[0].tobytes(),)) and refused(c, "select * from kcivec_search('docs', 'embedding', ?, 3, 'dot')", (Q[0].tobytes(),)) and
      refused(c, "select * from kcivec_search('docs', 'embedding', 'abc', 3)") and refused(c, "select * from kcivec_search('docs', 'embedding')"))
check("a name with a quote and a space", c.execute('create table "my ""docs"(id integer primary key, "the vec" blob)') is not None and
      c.execute('insert into "my ""docs" values (1, ?), (2, ?)', (X[0].tobytes(), X[1].tobytes())) is not None and [g[0] for g in ask(c, X[1], 2, tbl='my "docs', col="the vec")] == [2, 1])
check("kcivec_search_memory(0): every search reads the table, same answers", c.execute("select kcivec_search_memory(0)").fetchone()[0] == 0 and right(c, rows) and right(c, rows) and kept() == 0 and
      c.execute("select kcivec_search_memory(-1)").fetchone()[0] == -1 and right(c, rows))
c.execute("create virtual table vt using kcivec(embedding float[%d])" % D); c.execute("insert into vt(rowid, embedding) values (1, ?)", (X[0].tobytes(),))
check("next to a kcivec table in the same database", right(c, rows) and right(c, rows) and c.execute("select rowid from vt where embedding match ? and k = 1", (X[0].tobytes(),)).fetchone()[0] == 1)
c.close(); c = con(path)
check("after closing and opening again", right(c, rows) and right(c, rows) and kept() == 1)
c.execute("begin"); rd = right(c, rows) and right(c, rows) and kept() == 1; c.execute("commit")
check("inside a transaction that only reads, the index is used", rd)
c.close()
# a list of allowed rowids
c = con(path); en = [r[0] for r in c.execute("select id from docs where lang = 'en'")]; er = {i: rows[i] for i in en}; few = en[:50]; fr = {i: rows[i] for i in few}
def ask_in(q, k, cond, metric="l2"): return c.execute("select rowid, distance from kcivec_search('docs', 'embedding', ?, ?, ?, (select json_group_array(id) from docs where " + cond + "))", (q.tobytes(), k, metric)).fetchall()
def right_in(rs, cond, k=10, metric="l2"):
    for q in Q[:4]:
        got = ask_in(q, k, cond, metric); ids, dd = truth(rs, q, k, metric == "cosine")
        if len(got) != len(ids) or not np.allclose([g[1] for g in got], dd, rtol=1e-4, atol=1e-4) or not set(g[0] for g in got) <= set(rs): return False
    return True
e9 = {i: rows[i] for i in en if i <= 900}
check("the 10 nearest among the rows of a condition: with no index (the rows read one by one)", right_in(e9, "lang = 'en' and id <= 900") and stats()["rows"] == 4 and kept() == 0)
right(c, rows); right(c, rows)
check("the same from the index, and with cosine", kept() == 1 and right_in(er, "lang = 'en'") and right_in(er, "lang = 'en'", metric="cosine") and right_in(er, "lang = 'en'", metric="cosine"))
check("a condition that leaves 50 rows, k = 100: the 50", right_in(fr, "id in (%s)" % ",".join(map(str, few)), k=100))
check("a condition that leaves no row: no rows", ask_in(Q[0], 10, "lang = 'zz'") == [] )
check("a list that names rows that are not there", [g[0] for g in c.execute("select rowid from kcivec_search('docs', 'embedding', ?, 3, null, '[999999999, 2, -5, 2, 1]')", (Q[0].tobytes(),))] == truth({1: rows[1], 2: rows[2]}, Q[0], 3)[0])
check("refused: a list that is not [1, 2, ...]", refused(c, "select * from kcivec_search('docs', 'embedding', ?, 3, 'l2', 'abc')", (Q[0].tobytes(),)) and refused(c, "select * from kcivec_search('docs', 'embedding', ?, 3, 'l2', '[1, x]')", (Q[0].tobytes(),)))
# many rows changed at once: the index is made again instead
right(c, rows); b0 = stats()
c.execute("begin"); c.executemany("update docs set embedding = ? where id = ?", ((X[(i * 7 + 3) % N].tobytes(), i + 1) for i in range(N))); c.execute("commit")
for i in range(N): rows[i + 1] = X[(i * 7 + 3) % N]
ok3 = right(c, rows, n=1) and right(c, rows, n=1) and right(c, rows); b1 = stats()
check("every vector changed at once: right answers, and the index is made again", ok3 and b1["built"] - b0["built"] == 1 and b1["updated"] == b0["updated"])
okw = True
for i in range(8):
    c.execute("update docs set embedding = ? where id = ?", (Q[i].tobytes(), 11 + i)); rows[11 + i] = Q[i]
    okw = okw and ask(c, Q[i], 1)[0][0] == 11 + i and right(c, rows, n=1)
check("a write before every search, 8 times: the new vector is found every time", okw)
check("and when the writes stop, the index answers again", right(c, rows) and right(c, rows) and stats()["index"] > b1["index"])
# a table in an attached database
p2 = os.path.join(d, "b.db"); c.execute("attach ? as other", (p2,)); c.execute("create table other.far(id integer primary key, v blob)")
c.execute("begin"); c.executemany("insert into other.far values (?,?)", ((i + 1, X[i].tobytes()) for i in range(300))); c.execute("commit")
far = {i + 1: X[i] for i in range(300)}
okf = right(c, far, tbl="far", col="v") and right(c, far, tbl="far", col="v")
c3 = con(p2); c3.execute("insert into far values (301, ?)", (Q[5].tobytes(),)); c3.close(); far[301] = Q[5]
check("a table of an attached database, and a write to it by another connection", okf and ask(c, Q[5], 1, tbl="far", col="v")[0][0] == 301 and right(c, far, tbl="far", col="v"))
c.execute("detach other")
# ties at the k-th place: the smaller rowids, from the table and from the index alike
c.execute("create table ties(id integer primary key, v blob)")
c.execute("begin"); c.executemany("insert into ties values (?,?)", ((i + 1, X[i % 5].tobytes()) for i in range(60))); c.execute("commit")
tq = [[g[0] for g in ask(c, X[0], 7, tbl="ties", col="v")] for _ in range(3)]; kept()
check("12 rows at the same distance, k = 7: the 7 smallest rowids, from the table and from the index", tq[0] == tq[1] == tq[2] == [1, 6, 11, 16, 21, 26, 31] and [g[0] for g in ask(c, X[0], 7, tbl="ties", col="v")] == tq[0])
c.execute("create table same(id integer primary key, v blob)")
c.execute("begin"); c.executemany("insert into same values (?,?)", ((i + 1, X[i % 3].tobytes()) for i in range(150))); c.execute("commit")
tq = [[g[0] for g in ask(c, X[0], 5, tbl="same", col="v")] for _ in range(3)]; kept()
check("50 rows at the same distance, k = 5 and k = 60: the smallest rowids, from the table and from the index", tq[0] == tq[1] == tq[2] == [1, 4, 7, 10, 13] and
      [g[0] for g in ask(c, X[0], 60, tbl="same", col="v")][:50] == list(range(1, 151, 3)) and stats()["index"] > 0)
# a table that is written all the time: kcivec_follow (a list of the rowids written, kept by three triggers)
size0 = c.execute("select page_count from pragma_page_count").fetchone()[0]
name = c.execute("select kcivec_follow('docs', 'embedding')").fetchone()[0]
check("kcivec_follow makes a list and 3 triggers; a second call changes nothing; the database grows by a few pages only", name == "docs_embedding_kcivec_log" and c.execute("select kcivec_follow('docs', 'embedding')").fetchone()[0] == name and
      c.execute("select count(*) from sqlite_master where type = 'trigger' and tbl_name = 'docs'").fetchone()[0] == 3 and c.execute("select page_count from pragma_page_count").fetchone()[0] - size0 <= 4)
okf = right(c, rows)
f0 = stats()
c.execute("insert into docs values (?,?,?,?)", (N + 9, "f", "ja", Q[12].tobytes())); rows[N + 9] = Q[12]; okf = okf and ask(c, Q[12], 1)[0][0] == N + 9 and right(c, rows)
c.execute("update docs set embedding = ? where id = 2", (Q[13].tobytes(),)); rows[2] = Q[13]; okf = okf and ask(c, Q[13], 1)[0][0] == 2 and right(c, rows)
c.execute("delete from docs where id = 3"); del rows[3]; okf = okf and right(c, rows)
c.execute("update docs set id = ? where id = 6", (N + 20,)); rows[N + 20] = rows.pop(6); okf = okf and right(c, rows)
c.execute("update docs set title = 'same' where id = 8"); okf = okf and right(c, rows)
c.execute("update docs set embedding = null where id = 9"); del rows[9]; okf = okf and right(c, rows)
c.execute("update docs set embedding = ? where id = 9", (Q[14].tobytes(),)); rows[9] = Q[14]; okf = okf and right(c, rows)
c.execute("insert or replace into docs values (?,?,?,?)", (10, "r", "ja", Q[15].tobytes())); rows[10] = Q[15]; okf = okf and ask(c, Q[15], 1)[0][0] == 10 and right(c, rows)
c.execute("insert or ignore into docs values (?,?,?,?)", (10, "no", "ja", Q[16].tobytes())); okf = okf and right(c, rows)
f1 = stats()
check("followed: insert, update, delete, a changed rowid, NULL and back, REPLACE, IGNORE - right after each, no read of the table", okf and f1["table"] == f0["table"] and f1["rows"] == f0["rows"] and f1["followed"] - f0["followed"] >= 7)
c.execute("begin"); c.execute("delete from docs where id = 4"); c.execute("insert into docs values (?,?,?,?)", (N + 40, "t", "ja", Q[17].tobytes()))
c.execute("update docs set embedding = ? where id = 5", (Q[18].tobytes(),))
r2 = dict(rows); del r2[4]; r2[N + 40] = Q[17]; r2[5] = Q[18]
mid = right(c, r2) and ask(c, Q[17], 1)[0][0] == N + 40 and ask(c, Q[18], 1)[0][0] == 5
c.execute("savepoint s1"); c.execute("delete from docs where id = 12"); r3 = dict(r2); del r3[12]; mid = mid and right(c, r3); c.execute("rollback to s1"); mid = mid and right(c, r2)
c.execute("rollback")
check("followed: inside a transaction that has written, a savepoint, a rollback: right, still no read of the table", mid and right(c, rows) and ask(c, rows[4], 1)[0][0] == 4 and stats()["table"] == f0["table"])
c.execute("begin"); c.execute("update docs set embedding = ? where id = 5", (Q[18].tobytes(),)); c.execute("commit"); rows[5] = Q[18]
check("followed: after a commit", ask(c, Q[18], 1)[0][0] == 5 and right(c, rows) and stats()["table"] == f0["table"])
c4 = con(path); c4.execute("insert into docs values (?,?,?,?)", (N + 30, "o", "en", Q[16].tobytes())); rows[N + 30] = Q[16]; c4.close()
check("followed: a row another connection wrote", ask(c, Q[16], 1)[0][0] == N + 30 and right(c, rows))
c5 = sqlite3.connect(path, isolation_level=None); c5.execute("update docs set embedding = ? where id = 21", (Q[19].tobytes(),)); c5.execute("delete from docs where id = 22"); c5.close(); rows[21] = Q[19]; del rows[22]
check("followed: rows written by a connection that has not loaded the extension", ask(c, Q[19], 1)[0][0] == 21 and right(c, rows) and stats()["table"] == f0["table"])
en = {i: v for i, v in rows.items() if c.execute("select lang from docs where id = ?", (i,)).fetchone()[0] == "en"}
check("followed: among the rows of a condition", right_in(en, "lang = 'en'") and stats()["table"] == f0["table"])
c.execute("begin"); c.execute("update docs set embedding = ? where id = 1", (Q[11].tobytes(),)); e2 = dict(en); e2[1] = Q[11]; mid = right_in(e2, "lang = 'en'"); c.execute("rollback")
check("followed: a condition inside a transaction that has written", mid and right_in(en, "lang = 'en'") and stats()["table"] == f0["table"])
check("followed, asked with cosine: its own index, made at the first search", right(c, rows, metric="cosine", n=2) and kept() >= 2)
c6 = con(path); g0ok = [g[0] for g in ask(c6, Q[0], 10)] == truth(rows, Q[0])[0]; k6 = kept(c6)
c.execute("update docs set embedding = ? where id = 30", (Q[10].tobytes(),)); rows[30] = Q[10]
check("followed: a connection just opened makes its index at the first search, and then reads only the list", k6 == 1 and g0ok)
check("followed: the just opened connection sees the write of the other, with one read of the table in all", ask(c6, Q[10], 1)[0][0] == 30 and right(c6, rows) and stats(c6)["table"] == 1)
c6.close()
c.execute("create table unrelated(x)")
t0 = stats()["table"]; oks = right(c, rows); c.execute("update docs set embedding = ? where id = 31", (Q[9].tobytes(),)); rows[31] = Q[9]
check("followed: after a change of the schema, one read of the table, then the list again", oks and ask(c, Q[9], 1)[0][0] == 31 and right(c, rows) and stats()["table"] == t0 + 1)
c.execute("begin"); c.executemany("update docs set embedding = ? where id = ?", ((X[(i * 7) % N].tobytes(), i) for i in list(rows)[: len(rows) // 2])); c.execute("commit")
for i in list(rows)[: len(rows) // 2]: rows[i] = X[(i * 7) % N]
check("followed: half of the table written at once", right(c, rows) and right(c, rows) and kept() >= 1)
c.execute("create table uq(id integer primary key, u text unique, v blob)"); c.execute("insert into uq values (1,'a',?),(2,'b',?),(3,'c',?)", (X[0].tobytes(), X[1].tobytes(), X[2].tobytes()))
c.execute("select kcivec_follow('uq', 'v')"); oku = len(ask(c, X[0], 5, tbl="uq", col="v")) == 3; c.execute("insert or replace into uq values (9,'a',?)", (X[3].tobytes(),))
check("followed: REPLACE that removes another row (no delete trigger fires): that row is not returned", oku and sorted(g[0] for g in ask(c, X[0], 5, tbl="uq", col="v")) == [2, 3, 9])
c.execute("drop table uq"); c.execute("create table uq(id integer primary key, u text unique, v blob)"); c.execute("insert into uq values (5,'a',?)", (X[4].tobytes(),))
oku = [g[0] for g in ask(c, X[0], 5, tbl="uq", col="v")] == [5]; c.execute("select kcivec_follow('uq', 'v')"); c.execute("insert into uq values (6,'b',?)", (X[0].tobytes(),))
check("followed: the table dropped and made again (the triggers are gone), then followed again", oku and [g[0] for g in ask(c, X[0], 5, tbl="uq", col="v")] == [6, 5])
c.execute("create temp table tt(id integer primary key, v blob)"); c.execute("select kcivec_follow('tt', 'v')")
c.executemany("insert into tt values (?,?)", ((i + 1, X[i].tobytes()) for i in range(50))); tt = {i + 1: X[i] for i in range(50)}
okt = right(c, tt, tbl="tt", col="v"); c.execute("delete from tt where id = ?", (truth(tt, Q[0], 1)[0][0],)); del tt[truth(tt, Q[0], 1)[0][0]]
c.execute("attach ? as other", (p2,)); c.execute("select kcivec_follow('far', 'v')"); okt = okt and right(c, far, tbl="far", col="v")
c.execute("insert into far values (400, ?)", (Q[6].tobytes(),)); far[400] = Q[6]
check("followed: a temporary table, and a table of an attached database", okt and right(c, tt, tbl="tt", col="v") and ask(c, Q[6], 1, tbl="far", col="v")[0][0] == 400 and right(c, far, tbl="far", col="v") and
      c.execute("select count(*) from other.sqlite_master where name = 'far_v_kcivec_log'").fetchone()[0] == 1)
c.execute("select kcivec_unfollow('far', 'v')"); c.execute("detach other")
check("kcivec_unfollow removes the list and the triggers; the search goes on", c.execute("select kcivec_unfollow('docs', 'embedding')").fetchone()[0] == 1 and
      c.execute("select count(*) from sqlite_master where name like 'docs_embedding_kcivec%'").fetchone()[0] == 0 and right(c, rows) and c.execute("select kcivec_unfollow('docs', 'embedding')").fetchone()[0] == 0)
c.execute("update docs set embedding = ? where id = 40", (Q[8].tobytes(),)); rows[40] = Q[8]
check("after kcivec_unfollow a write is still seen", ask(c, Q[8], 1)[0][0] == 40 and right(c, rows))
c.execute("create table e2(v blob)"); c.execute("select kcivec_follow('e2', 'v')"); c.execute("insert into e2 values (?)", (X[0].tobytes(),))
c.execute("create table nr(k text primary key, v blob) without rowid")
check("kcivec_follow on an empty table; refused: a table that is not there, a column that is not there, a table without rowid", [g[0] for g in ask(c, X[0], 3, tbl="e2", col="v")] == [1] and
      refused(c, "select kcivec_follow('nope', 'v')") and refused(c, "select kcivec_follow('e2', 'w')") and refused(c, "select kcivec_follow('nr', 'v')") and
      c.execute("select count(*) from sqlite_master where name like 'nr_%' or name like 'e2_w%'").fetchone()[0] == 0)
os.environ["KCIVEC_MEMORY"] = "%g" % (N * D * 5 / 1048576.0 / 2)
c7 = con(path); okm = all(right(c7, rows, n=2) for _ in range(3)) and kept(c7) == 0 and c7.execute("select kcivec_search_memory()").fetchone()[0] > 0
c7.execute(f"create virtual table vm using kcivec(embedding float[{D}])"); c7.execute("begin"); c7.executemany("insert into vm(rowid, embedding) values (?,?)", ((i, v.tobytes()) for i, v in rows.items())); c7.execute("commit")
def vright(cc): return all(np.allclose([g[0] for g in cc.execute("select distance from vm where embedding match ? and k = 10", (q.tobytes(),))], truth(rows, q)[1], rtol=1e-4, atol=1e-4) for q in Q[:3])   # rows holds equal vectors by now: the distances are compared
okm = okm and vright(c7) and vright(c7)
c7.execute("select kcivec_search_memory(-1)"); okm2 = right(c7, rows, n=2) and right(c7, rows, n=2) and kept(c7) == 1
c7.execute("insert into vm(vm) values ('max-memory=0')"); okm2 = okm2 and vright(c7) and vright(c7); c7.close()
os.environ["KCIVEC_MEMORY"] = "0"; c7 = con(path); okm3 = c7.execute("select kcivec_search_memory()").fetchone()[0] == -1; c7.close()
del os.environ["KCIVEC_MEMORY"]; c7 = con(path); okm3 = okm3 and c7.execute("select kcivec_search_memory()").fetchone()[0] == 256; c7.close()
check("a table larger than the default limit: the true answers and no index; kcivec_search_memory(-1) and 'max-memory=0' take the limit away", okm and okm2)
check("KCIVEC_MEMORY=0: no limit; not set: 256 MB", okm3)
c.close(); shutil.rmtree(d)
print("ALL OK", nchk)
