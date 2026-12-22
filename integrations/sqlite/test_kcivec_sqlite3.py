# SQL written the way sqlite-vec users write it.   python test_kcivec_sqlite3.py [rows] [dim]
import sqlite3, sys, os, glob, tempfile, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 32
rng = np.random.default_rng(5); X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((8, D)).astype(np.float32); ok = 0
def con(path=":memory:"):
    c = sqlite3.connect(path); c.enable_load_extension(True); c.load_extension("./kcivec"); return c
def check(name, cond):
    global ok
    if not cond: print("FAIL", name); sys.exit(1)
    ok += 1; print("ok  ", name)
def refused(c, sql, args=()):
    try: c.execute(sql, args); return False
    except sqlite3.Error: return True
def order(q, ids): d = np.sqrt(((X[np.array(ids) - 1] - q) ** 2).sum(1)); return [ids[i] for i in np.argsort(d, kind="stable")]
def same(got, q, ids):           # the rowids in the order of their true distances (ties may swap: compare the distances)
    want = order(q, ids)
    if len(got) != len(want): return False
    dg = np.sqrt(((X[np.array(got) - 1] - q) ** 2).sum(1)) if got else np.zeros(0); dw = np.sqrt(((X[np.array(want) - 1] - q) ** 2).sum(1)) if want else np.zeros(0)
    return sorted(got) == sorted(want) and np.allclose(dg, dw, atol=1e-4)
d = tempfile.mkdtemp(); p = os.path.join(d, "t.db"); c = con(p)
c.execute(f"create virtual table v using kcivec(embedding float[{D}], lang text, year integer, score real)")
with c: c.executemany("insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", ((i + 1, X[i].tobytes(), ("en", "ja", "de")[i % 3], 2000 + i % 7, i / 10) for i in range(N)))
ALL = list(range(1, N + 1)); q = Q[0]; qb = q.tobytes()

# --- no k and no LIMIT that reaches the table
got = [r[0] for r in c.execute("select rowid from v where embedding match ? order by distance", (qb,))]
check("no k: every row, nearest first (%d rows, asked for in steps)" % len(got), same(got, q, ALL))
got = [r[0] for r in c.execute("select rowid from v where embedding match ? and lang = 'ja' order by distance", (qb,))]
check("no k with a condition: the rows of the condition, nearest first", same(got, q, [i for i in ALL if (i - 1) % 3 == 1]))
c.execute("create table m(id integer primary key, tag text)"); c.executemany("insert into m values (?,?)", ((i, "t%d" % (i % 5)) for i in ALL)); c.commit()
got = [r[0] for r in c.execute("select v.rowid from v join m on m.id = v.rowid where embedding match ? order by distance limit 5", (qb,))]
check("JOIN with a plain table and LIMIT 5", got == order(q, ALL)[:5] or same(got, q, order(q, ALL)[:5]))
got = [r[0] for r in c.execute("select v.rowid from v join m on m.id = v.rowid where embedding match ? and m.tag = 't3' order by distance limit 5", (qb,))]
check("JOIN with a condition on the other table and LIMIT 5", same(got, q, order(q, [i for i in ALL if i % 5 == 3])[:5]))
got = [r[0] for r in c.execute("select rowid from v where embedding match ? order by distance limit 4 offset 3", (qb,))]
check("LIMIT with OFFSET", same(got, q, order(q, ALL)[3:7]))
got = [r[0] for r in c.execute("select rowid from v where embedding match ? and year + 0 = 2003 order by distance limit 6", (qb,))]
check("a condition SQLite tests itself, with LIMIT", same(got, q, order(q, [i for i in ALL if (i - 1) % 7 == 3])[:6]))
got = c.execute("select rowid, distance from v where embedding match ? and rowid = 17", (qb,)).fetchall()
check("rowid = ? with a nearest search: that row and its distance", len(got) == 1 and got[0][0] == 17 and abs(got[0][1] - float(np.sqrt(((X[16] - q) ** 2).sum()))) < 1e-4)
check("count(*) of a nearest search with no k", c.execute("select count(*) from v where embedding match ?", (qb,)).fetchone()[0] == N)
got = [r[0] for r in c.execute("select rowid from v where embedding match ? and k = 5", (qb,))]
check("k = 5 as before", same(got, q, order(q, ALL)[:5]))

# --- values of the wrong type
c.execute("begin"); c.execute("insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 1, Q[1].tobytes(), "en", 2001, 1.5))
r1 = refused(c, "insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 2, Q[2].tobytes(), "en", "not a number", 1.5))
r2 = refused(c, "insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 3, Q[2].tobytes(), 7, 2001, 1.5))
r3 = refused(c, "insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 4, Q[2].tobytes(), "en", 2001, "high"))
r4 = refused(c, "update v set year = 'x' where rowid = 5")
c.execute("insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 5, Q[3].tobytes(), None, None, 2)); c.execute("commit")
near = c.execute("select rowid from v where embedding match ? and k = 1", (Q[2].tobytes(),)).fetchone()[0]
check("text in an INTEGER column, a number in a TEXT column, text in a REAL column: refused, on INSERT and UPDATE", r1 and r2 and r3 and r4)
check("the refused rows are not there, the rows before and after them are (NULL and an integer in a REAL column are taken)",
      c.execute("select count(*) from v").fetchone()[0] == N + 2 and near <= N and c.execute("select year from v where rowid = 5").fetchone()[0] == 2004
      and c.execute("select count(*) from v where rowid in (?,?,?)", (N + 2, N + 3, N + 4)).fetchone()[0] == 0 and c.execute("select lang, year, score from v where rowid = ?", (N + 5,)).fetchone() == (None, None, 2))
with c: c.execute("delete from v where rowid > ?", (N,))

# --- OR REPLACE, OR IGNORE
with c: c.execute("insert or replace into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (2, Q[4].tobytes(), "fr", 1999, 0.5))
r = c.execute("select rowid, distance, lang, year from v where embedding match ? and k = 1", (Q[4].tobytes(),)).fetchone()
check("INSERT OR REPLACE on a rowid in use: one row, the new vector and columns", r[0] == 2 and r[1] < 1e-5 and r[2:] == ("fr", 1999) and c.execute("select count(*) from v").fetchone()[0] == N
      and c.execute("select count(*) from v_meta").fetchone()[0] == N)
with c: c.execute("insert or ignore into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (2, Q[5].tobytes(), "xx", 1, 0.5))
check("INSERT OR IGNORE on a rowid in use: nothing changes", c.execute("select lang from v where rowid = 2").fetchone()[0] == "fr" and c.execute("select count(*) from v").fetchone()[0] == N)
check("a plain INSERT on a rowid in use is refused", refused(c, "insert into v(rowid, embedding) values (2, ?)", (Q[5].tobytes(),)))
with c: c.execute("update or replace v set rowid = 4 where rowid = 3")
r = c.execute("select rowid, distance from v where embedding match ? and k = 1", (X[2].tobytes(),)).fetchone()
check("UPDATE OR REPLACE onto a rowid in use: the row moves there, the one that was there is gone", r[0] == 4 and r[1] < 1e-5 and c.execute("select count(*) from v").fetchone()[0] == N - 1
      and c.execute("select count(*) from v where rowid = 3").fetchone()[0] == 0)
with c: c.execute("insert into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (3, X[2].tobytes(), "en", 2002, 0.2)); c.execute("insert or replace into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (4, X[3].tobytes(), "ja", 2003, 0.3))
with c: c.execute("insert or replace into v(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (2, X[1].tobytes(), "ja", 2001, 0.1))
got = [r[0] for r in c.execute("select rowid from v where embedding match ? and k = 20", (qb,))]
check("after putting the rows back the answers are the first ones again", same(got, q, order(q, ALL)[:20]))

# --- RENAME
with c: c.execute("insert into v(v) values ('save-index')")
idx = glob.glob(p + "-kcivec-*")
c.close(); c = con(p)      # a SELECT left half read (fetchone) keeps the table locked for ALTER, as with any table
c.execute("alter table v rename to w")
got = [r[0] for r in c.execute("select rowid from w where embedding match ? and lang = 'ja' and k = 10", (qb,))]
names = sorted(r[0] for r in c.execute("select name from sqlite_master where name like 'v%' or name like 'w%'"))
check("ALTER TABLE RENAME: the table answers under the new name, with a condition", same(got, q, order(q, [i for i in ALL if (i - 1) % 3 == 1])[:10]))
check("the tables behind it have the new name (the indexes keep theirs): %s" % names, [n for n in names if n.startswith("v")] == ["v_meta_i0", "v_meta_i1", "v_meta_i2"] and "w_rows" in names and "w_meta" in names)
c.execute(f"create virtual table v using kcivec(embedding float[{D}], lang text)")
with c: c.execute("insert into v(rowid, embedding, lang) values (1, ?, 'en')", (qb,)); c.execute("insert into w(rowid, embedding, lang, year, score) values (?,?,?,?,?)", (N + 9, Q[6].tobytes(), "en", 2000, 0.0))
check("a new table takes the old name, and both answer", c.execute("select rowid from v where embedding match ? and k = 1", (qb,)).fetchall()[0][0] == 1
      and c.execute("select rowid from w where embedding match ? and k = 1", (Q[6].tobytes(),)).fetchall()[0][0] == N + 9)
c.close(); c = con(p)
got = [r[0] for r in c.execute("select rowid from w where embedding match ? and k = 10", (qb,))]
check("after closing and opening the renamed table is there", same(got, q, order(q, ALL)[:10]) and c.execute("select count(*) from w").fetchall()[0][0] == N + 1)
c.execute("drop table w"); c.execute("drop table v"); c.commit()
check("DROP removes both and the saved index", c.execute("select count(*) from sqlite_master where name like 'v%' or name like 'w%'").fetchone()[0] == 0 and glob.glob(p + "-kcivec-*") == [] and len(idx) == 1)
c.close()

# --- a key column first, as sqlite-vec users write it
def one(c, sql, args=()): return c.execute(sql, args).fetchall()
p2 = os.path.join(d, "k.db"); c = con(p2); M = min(N, 2000); IDS = list(range(1, M + 1))
c.execute(f"create virtual table a using kcivec(id integer primary key, embedding float[{D}], lang text)")
with c: c.executemany("insert into a(id, embedding, lang) values (?,?,?)", ((i, X[i - 1].tobytes(), ("en", "ja")[i % 2]) for i in IDS))
got = [r[0] for r in c.execute("select id from a where embedding match ? and k = 10", (qb,))]
check("integer key: rows go in by it and come back by it", same(got, q, order(q, IDS)[:10]) and one(c, "select id, rowid, lang from a where id = 7") == [(7, 7, "ja")])
got = [r[0] for r in c.execute("select id from a where embedding match ? and id in (3, 9, 27, 81) and k = 3", (qb,))]
check("integer key: id IN (...) with a nearest search", same(got, q, order(q, [3, 9, 27, 81])[:3]))
c.execute("create table doc(id integer primary key, title text)"); c.executemany("insert into doc values (?,?)", ((i, "title %d" % i) for i in IDS)); c.commit()
got = one(c, "select a.id, doc.title from a join doc on doc.id = a.id where a.embedding match ? order by distance limit 3", (qb,))
check("integer key: JOIN on it with LIMIT (the SQL of sqlite-vec report 96)", [g[0] for g in got] == order(q, IDS)[:3] and all(g[1] == "title %d" % g[0] for g in got))
with c: c.execute("update a set id = ? where id = 5", (M + 50,)); c.execute("delete from a where id = 6"); c.execute("insert into a(embedding, lang) values (?, 'en')", (Q[1].tobytes(),))
check("integer key: UPDATE of it moves the row, DELETE by it, and a row without one gets the next number",
      one(c, "select id from a where embedding match ? and k = 1", (X[4].tobytes(),)) == [(M + 50,)] and one(c, "select count(*) from a where id in (5, 6)") == [(0,)]
      and one(c, "select id from a where embedding match ? and k = 1", (Q[1].tobytes(),)) == [(M + 51,)])
check("integer key: text for it and a number in use are refused", refused(c, "insert into a(id, embedding) values ('x', ?)", (qb,)) and refused(c, "insert into a(id, embedding) values (7, ?)", (qb,)))
c.execute(f"create virtual table b using kcivec(id text primary key, embedding float[{D}], lang text, year integer)")
with c: c.executemany("insert into b(id, embedding, lang, year) values (?,?,?,?)", (("doc-%d" % i, X[i - 1].tobytes(), ("en", "ja")[i % 2], 2000 + i % 5) for i in IDS))
got = [r[0] for r in c.execute("select id from b where embedding match ? and k = 10", (qb,))]
check("text key: rows go in by it and a nearest search gives it back", got == ["doc-%d" % i for i in order(q, IDS)[:10]] or same([int(g[4:]) for g in got], q, order(q, IDS)[:10]))
got = [r[0] for r in c.execute("select id from b where embedding match ? and lang = 'ja' and k = 5", (qb,))]
check("text key: with a condition on another column", same([int(g[4:]) for g in got], q, order(q, [i for i in IDS if i % 2 == 1])[:5]))
check("text key: one row by its key, with its columns and its vector", one(c, "select id, lang, year, embedding from b where id = 'doc-12'") == [("doc-12", "en", 2002, X[11].tobytes())]
      and one(c, "select count(*) from b") == [(M,)] and one(c, "select id from b where rowid = 3") == [("doc-3",)])
got = one(c, "select id, distance from b where embedding match ? and id = 'doc-40'", (qb,))
check("text key: a nearest search with id = ?", len(got) == 1 and got[0][0] == "doc-40" and abs(got[0][1] - float(np.sqrt(((X[39] - q) ** 2).sum()))) < 1e-4)
r1 = refused(c, "insert into b(id, embedding) values ('doc-9', ?)", (qb,)); r2 = refused(c, "insert into b(embedding) values (?)", (qb,)); r3 = refused(c, "insert into b(id, embedding) values (5, ?)", (qb,))
r4 = refused(c, "update b set id = 'doc-10' where id = 'doc-11'")
check("text key: a key in use, no key, a number as key, and an UPDATE onto a key in use are refused; nothing changed", r1 and r2 and r3 and r4 and one(c, "select count(*) from b") == [(M,)]
      and one(c, "select id from b where embedding match ? and k = 1", (X[10].tobytes(),)) == [("doc-11",)])
with c: c.execute("insert or replace into b(id, embedding, lang, year) values ('doc-9', ?, 'fr', 1990)", (Q[2].tobytes(),)); c.execute("insert or ignore into b(id, embedding, lang, year) values ('doc-8', ?, 'xx', 1)", (Q[3].tobytes(),))
check("text key: INSERT OR REPLACE puts the new row in its place, OR IGNORE leaves the old one", one(c, "select id, lang, year from b where embedding match ? and k = 1", (Q[2].tobytes(),)) == [("doc-9", "fr", 1990)]
      and one(c, "select lang from b where id = 'doc-8'") == [("en",)] and one(c, "select count(*) from b") == [(M,)] and one(c, "select count(*) from b_meta") == [(M,)])
with c: c.execute("update b set id = 'paper-1', year = 2030 where id = 'doc-1'"); c.execute("delete from b where id = 'doc-2'"); c.execute("update or replace b set id = 'doc-4' where id = 'doc-3'")
check("text key: UPDATE of it, DELETE by it, UPDATE OR REPLACE onto a key in use",
      one(c, "select id, year from b where embedding match ? and k = 1", (X[0].tobytes(),)) == [("paper-1", 2030)] and one(c, "select count(*) from b where id in ('doc-1', 'doc-2', 'doc-3')") == [(0,)]
      and one(c, "select id from b where embedding match ? and k = 1", (X[2].tobytes(),)) == [("doc-4",)] and one(c, "select count(*) from b") == [(M - 2,)])
with c: c.execute("insert into b(b) values ('save-index')")
c.close(); c = con(p2)
got = [r[0] for r in c.execute("select id from b where embedding match ? and k = 5", (X[100].tobytes(),))]
check("text key: after closing and opening, with the saved index", got[0] == "doc-101" and len(got) == 5 and one(c, "select id from a where embedding match ? and k = 1", (X[8].tobytes(),)) == [(9,)])
c.execute("alter table b rename to b2"); check("text key: after RENAME", one(c, "select id from b2 where id = 'doc-77'") == [("doc-77",)] and one(c, "select id from b2 where embedding match ? and k = 1", (X[76].tobytes(),)) == [("doc-77",)])
c.execute("drop table a"); c.execute("drop table b2"); c.commit(); check("DROP of both", one(c, "select count(*) from sqlite_master where name like 'a%' or name like 'b%'") == [(0,)])
c.close()

# --- the saved index file: a copy of the database without it, a damaged one
import shutil
p3 = os.path.join(d, "s.db"); c = con(p3); c.execute(f"create virtual table t using kcivec(embedding float[{D}])")
with c: c.executemany("insert into t(rowid, embedding) values (?,?)", ((i + 1, X[i].tobytes()) for i in range(N)))
want = [[r[0] for r in c.execute("select rowid from t where embedding match ? and k = 10", (x.tobytes(),))] for x in Q]
with c: c.execute("insert into t(t) values ('save-index')")
with c: c.execute("insert into t(t) values ('check-index')")
f3 = glob.glob(p3 + "-kcivec-*"); c.close()
def answers(path):
    cc = con(path); r = [[r[0] for r in cc.execute("select rowid from t where embedding match ? and k = 10", (x.tobytes(),))] for x in Q]; cc.close(); return r
d4 = tempfile.mkdtemp(); p4 = os.path.join(d4, "copy.db"); shutil.copy(p3, p4)
check("a copy of the database without the index file answers the same (from the table)", answers(p4) == want and len(f3) == 1)
c = con(p4); r1 = refused(c, "insert into t(t) values ('check-index')")
with c: c.execute("insert into t(t) values ('save-index')")
f4 = glob.glob(p4 + "-kcivec-*")
with c: c.execute("insert into t(t) values ('check-index')")
with c: c.execute("insert into t(t) values ('drop-index')")
c.execute("drop table t"); c.commit(); c.close()
check("the copy makes its own index file, and dropping it or the table leaves the file of the first database alone", r1 and len(f4) == 1 and glob.glob(p4 + "-kcivec-*") == [] and glob.glob(p3 + "-kcivec-*") == f3)
good = open(f3[0], "rb").read(); h = len(good) // 2
open(f3[0], "wb").write(good[:h] + bytes(b ^ 0x55 for b in good[h:h + 64]) + good[h + 64:])
c = con(p3); r1 = refused(c, "insert into t(t) values ('check-index')"); c.close()
check("64 bytes changed in the middle of the index file: check-index says so", r1)
open(f3[0], "wb").write(good[:h]); a1 = answers(p3); open(f3[0], "wb").write(good + b"\0" * 64); a2 = answers(p3); os.remove(f3[0]); a3 = answers(p3)
check("an index file cut short, one with bytes added, and none: not used, the same answers from the table", a1 == want and a2 == want and a3 == want)
c = con(p3)
with c: c.execute("insert into t(t) values ('save-index')")
with c: c.execute("insert into t(t) values ('check-index')")
check("save-index again makes a good one", len(glob.glob(p3 + "-kcivec-*")) == 1 and answers(p3) == want); c.execute("drop table t"); c.commit(); c.close()

c = con(); c.execute(f"create virtual table e using kcivec(id integer primary key, owner integer, tag text, embedding float[{D}], note text)")
with c: c.executemany("insert into e values (?,?,?,?,?)", ((i + 1, i % 4, "t%d" % (i % 3), X[i].tobytes(), "n%d" % i) for i in range(500)))
got = one(c, "select * from e where id = 6")
check("columns before the vector keep their place: SELECT * and INSERT without names", got == [(6, 1, "t2", X[5].tobytes(), "n5")])
got = [r[0] for r in c.execute("select id from e where embedding match ? and owner = 2 and tag = 't1' and k = 5", (qb,))]
check("conditions on columns before the vector", same(got, q, order(q, [i + 1 for i in range(500) if i % 4 == 2 and i % 3 == 1])[:5]))
with c: c.execute("update e set owner = 9, note = 'changed' where id = 6")
check("UPDATE of columns on both sides of the vector", one(c, "select owner, tag, note from e where embedding match ? and k = 1", (X[5].tobytes(),)) == [(9, "t2", "changed")])
c.close(); c = con(); c.execute("select kcivec_as_vec0()")
c.execute(f"create virtual table z using vec0(embedding FLOAT[{D}], chunk_size=8, +body text)")
with c: c.executemany("insert into z(rowid, embedding, body) values (?,?,?)", ((i + 1, X[i].tobytes(), "b%d" % i) for i in range(300)))
got = [r[0] for r in c.execute("select rowid from z where embedding match ? and k = 5", (qb,))]
check("after kcivec_as_vec0(), USING vec0(...) with FLOAT in capitals and chunk_size= works, and asking twice is refused", same(got, q, order(q, list(range(1, 301)))[:5]) and refused(c, "select kcivec_as_vec0()")
      and one(c, "select typeof(vec_version()), round(vec_distance_l1('[1,2]', '[4,6]'), 3), vec_to_json(vec_add('[1,2]', '[3,4]')), vec_to_json(vec_sub('[1,2]', '[3,4]')), vec_to_json(vec_slice('[1,2,3,4]', 1, 3))")
      == [("text", 7.0, "[4.000000,6.000000]", "[-2.000000,-2.000000]", "[2.000000,3.000000]")])
c.close(); c = con(); c.execute(f"create virtual table a using kcivec(embedding float[{D}])"); c.execute("begin")
c.execute("insert into a(rowid, embedding) values (1, ?)", (qb,)); r1 = refused(c, "create virtual table b using kcivec(embedding bit[12])"); c.execute("drop table a")
c.execute(f"create virtual table a using kcivec(embedding float[{D}])"); c.execute("insert into a(rowid, embedding) values (5, ?)", (Q[1].tobytes(),)); c.execute("commit")
check("a CREATE that fails, then DROP and CREATE again of a table written in the same transaction: COMMIT works, the new table has its row only",
      r1 and one(c, "select rowid from a where embedding match ? and k = 5", (qb,)) == [(5,)] and one(c, "select count(*) from a") == [(1,)])
c.close()

# --- 'build-graph-small': the saved index without the float vectors; candidates are put in order from the table
d5 = tempfile.mkdtemp(); p5 = os.path.join(d5, "g.db"); c = con(p5); c.execute(f"create virtual table t using kcivec(embedding float[{D}], grp integer)")
with c: c.executemany("insert into t(rowid, embedding, grp) values (?,?,?)", ((i + 1, X[i].tobytes(), i % 3) for i in range(N)))
def hits(cc, cond="", ids=None):
    h = 0; ids = ids or list(range(1, N + 1))
    for x in Q:
        got = cc.execute("select rowid, distance from t where embedding match ? and k = 10" + cond, (x.tobytes(),)).fetchall()
        true = np.sort(np.sqrt(((X[np.array(ids) - 1] - x) ** 2).sum(1)))[:10]
        assert all(abs(a[1] - np.sqrt(((X[a[0] - 1] - x) ** 2).sum())) < 1e-3 for a in got) and [a[1] for a in got] == sorted(a[1] for a in got)
        h += sum(1 for a in got if a[1] <= true[-1] + 1e-4)
    return h
def rng_ok(cc):
    r = True
    for cond, ids in ((" and rowid <= 40", range(1, 41)), (" and rowid > %d" % (N - 50), range(N - 49, N + 1)), (" and rowid between 100 and 200", range(100, 201)), (" and rowid != 8", [i for i in range(1, N + 1) if i != 8]),
                      (" and grp = 0 and rowid < 500", [i + 1 for i in range(499) if i % 3 == 0])):
        got = [x[0] for x in cc.execute("select rowid from t where embedding match ? and k = 10" + cond, ((X[7] + 0.01).astype(np.float32).tobytes(),))]
        r = r and len(got) == 10 and same(got, X[7] + 0.01, order(X[7] + 0.01, list(ids))[:10])
    return r
check("rowid <, <=, >, >=, != and BETWEEN next to k: k rows of those that pass (were tested after the k were found: fewer rows)", rng_ok(c))
with c: c.execute("insert into t(t) values ('build-graph')")
full = os.path.getsize(glob.glob(p5 + "-kcivec-*")[0]); hf = hits(c)
with c: c.execute("insert into t(t) values ('build-graph-small')")
f5 = glob.glob(p5 + "-kcivec-*"); small = os.path.getsize(f5[0]); c.close(); c = con(p5)
with c: c.execute("insert into t(t) values ('check-index')")
rr = rng_ok(c); hs = hits(c); hc = hits(c, " and grp = 1", [i + 1 for i in range(N) if i % 3 == 1]); hn = hits(c, " and rowid in (%s)" % ",".join(str(i) for i in range(1, 41)), list(range(1, 41)))
check("build-graph-small: one index file, %d -> %d bytes; %d of 80 true neighbours (with the floats %d), %d with a condition, %d with a narrow one; distances are the true ones"
      % (full, small, hs, hf, hc, hn), rr and len(f5) == 1 and small < full * 0.7 and hs >= 72 and hs >= hf - 4 and hc >= 72 and hn == 80)
got = [r[0] for r in c.execute("select rowid from t where embedding match ? order by distance limit 300", (qb,))]
check("build-graph-small: a search for 300 rows gives 300 different rows, nearest first", len(set(got)) == 300 and same(got, q, got))
with c: c.execute("insert into t(rowid, embedding, grp) values (?,?,1)", (N + 1, (Q[0] + 0.001).astype(np.float32).tobytes())); c.execute("delete from t where rowid = 2")
got = [r[0] for r in c.execute("select rowid from t where embedding match ? and k = 5", (Q[0].tobytes(),))]
check("build-graph-small: rows written afterwards are found and deleted ones are gone (same connection and a new one)",
      got[0] == N + 1 and 2 not in got and [r[0] for r in con(p5).execute("select rowid from t where embedding match ? and k = 5", (Q[0].tobytes(),))] == got)
with c: c.execute("insert into t(t) values ('build-graph-small')")
c.close(); c = con(p5)
check("build-graph-small again after the writes: one file, the new row is found by it", len(glob.glob(p5 + "-kcivec-*")) == 1 and one(c, "select rowid from t where embedding match ? and k = 1", (Q[0].tobytes(),)) == [(N + 1,)])
with c: c.execute("insert into t(t) values ('drop-index')")
check("drop-index removes it", glob.glob(p5 + "-kcivec-*") == []); c.close()

# --- 'max-memory=N': no index in the connection's own memory, every search reads the table
d6 = tempfile.mkdtemp(); p6 = os.path.join(d6, "m.db"); c = con(p6); c.execute(f"create virtual table t using kcivec(embedding float[{D}], grp integer)")
with c: c.executemany("insert into t(rowid, embedding, grp) values (?,?,?)", ((i + 1, X[i].tobytes(), i % 3) for i in range(N)))
with c: c.execute("insert into t(t) values ('max-memory=0.01')")
r1 = all(hits(c) == 80 and hits(c, " and grp = 1", [i + 1 for i in range(N) if i % 3 == 1]) == 80 for _ in range(3)); c.close(); c = con(p6)
r2 = all(hits(c) == 80 for _ in range(3)) and rng_ok(c)
with c: c.execute("insert into t(rowid, embedding, grp) values (?,?,1)", (N + 1, (Q[0] + 0.001).astype(np.float32).tobytes())); c.execute("delete from t where rowid = 2")
got = [r[0] for r in c.execute("select rowid from t where embedding match ? and k = 5", (Q[0].tobytes(),))]
c.execute("begin"); c.execute("insert into t(rowid, embedding, grp) values (?,?,1)", (N + 2, Q[0].tobytes())); g2 = one(c, "select rowid from t where embedding match ? and k = 1", (Q[0].tobytes(),)); c.execute("rollback")
check("max-memory: the answers are the exact ones, in the connection that set it and a new one, with conditions, after writes and inside a transaction",
      r1 and r2 and got[0] == N + 1 and 2 not in got and g2 == [(N + 2,)] and one(c, "select rowid from t where embedding match ? and k = 1", (Q[0].tobytes(),)) == [(N + 1,)])
with c: c.execute("insert into t(t) values ('build-graph-small')")
c.close(); c = con(p6)
check("max-memory: a saved index is still used, and max-memory=0 takes the limit away; a bad value is refused", len(glob.glob(p6 + "-kcivec-*")) == 1 and one(c, "select rowid from t where embedding match ? and k = 3", (Q[0].tobytes(),))[0] == (N + 1,)
      and refused(c, "insert into t(t) values ('max-memory=-1')") and not refused(c, "insert into t(t) values ('max-memory=0')") and one(c, "select rowid from t where embedding match ? and k = 3", (Q[0].tobytes(),))[0] == (N + 1,))
c.commit(); c.close()

# --- the saved index stays in use after the table changes: <name>_changes says which rows to leave out and compare again
import subprocess
def live_truth(cc, x, cond="", k=10):                        # the true answer, from the table itself
    rows = cc.execute("select rowid, embedding from t" + (" where " + cond if cond else "")).fetchall()
    dd = sorted((float(np.sqrt(((np.frombuffer(b, dtype=np.float32) - x) ** 2).sum())), r) for r, b in rows)
    return dd[:k]
def score(cc, cond="", k=10):
    tot = full = 0
    for x in Q:
        got = cc.execute("select rowid, distance from t where embedding match ? and k = %d" % k + (" and " + cond if cond else ""), (x.tobytes(),)).fetchall()
        tr = live_truth(cc, x, cond, k)
        if len(got) != len(tr) or any(abs(g[1] - float(np.sqrt(((np.frombuffer(cc.execute("select embedding from t where rowid = ?", (g[0],)).fetchone()[0], dtype=np.float32) - x) ** 2).sum()))) > 1e-3 for g in got): return -1, 1
        tot += sum(1 for g in got if g[1] <= tr[-1][0] + 1e-4); full += len(tr)
    return tot, full
def agree(cc, cond="", need=10, base=None):
    tot, full = score(cc, cond)
    if need >= 10: return tot == full
    return tot >= full / 2 and (base is None or tot >= base - full / 10)
for kind, need in (("save-index", 10), ("build-graph", 8), ("build-graph-small", 8)):
    d7 = tempfile.mkdtemp(); p7 = os.path.join(d7, "w.db"); c = con(p7); c.execute("pragma journal_mode=wal"); c.execute(f"create virtual table t using kcivec(embedding float[{D}], grp integer)")
    with c: c.executemany("insert into t(rowid, embedding, grp) values (?,?,?)", ((i + 1, X[i].tobytes(), i % 3) for i in range(N)))
    with c: c.execute("insert into t(t) values (?)", (kind,))
    c.close(); w = con(p7); r = con(p7); f0 = glob.glob(p7 + "-kcivec-*")
    a0 = agree(r, "", need); b0 = score(r)[0]; bg = score(r, "grp = 1")[0]
    with w:                                                  # new rows at the queries, a changed vector, deleted rows, a changed rowid
        for j, x in enumerate(Q[:4]): w.execute("insert into t(rowid, embedding, grp) values (?,?,?)", (N + 1 + j, (x + 0.001 * (j + 1)).astype(np.float32).tobytes(), j % 3))
        near = [g[0] for g in r.execute("select rowid from t where embedding match ? and k = 3", (Q[5].tobytes(),))]
        w.execute("delete from t where rowid = ?", (near[0],)); w.execute("update t set embedding = ? where rowid = ?", (Q[6].tobytes(), near[1])); w.execute("update t set rowid = ? where rowid = ?", (N + 50, near[2]))
    a1 = agree(r, "", need, b0) and agree(w, "", need, b0) and agree(r, "grp = 1", need, bg) and agree(r, "rowid in (%s)" % ",".join(str(i) for i in list(range(1, 30)) + [N + 1, N + 2]), 10)
    top = [r.execute("select rowid from t where embedding match ? and k = 1", (x.tobytes(),)).fetchone()[0] for x in Q[:4]] + [r.execute("select rowid from t where embedding match ? and k = 1", (Q[6].tobytes(),)).fetchone()[0]]
    gone = [g[0] for g in r.execute("select rowid from t where embedding match ? and k = 10", (Q[5].tobytes(),))]
    w.execute("begin"); w.execute("insert into t(rowid, embedding, grp) values (?,?,0)", (N + 9, Q[7].tobytes()))
    in_tx = w.execute("select rowid from t where embedding match ? and k = 1", (Q[7].tobytes(),)).fetchone()[0]; out_tx = r.execute("select rowid from t where embedding match ? and k = 1", (Q[7].tobytes(),)).fetchone()[0]
    w.execute("rollback"); after_rb = w.execute("select rowid from t where embedding match ? and k = 1", (Q[7].tobytes(),)).fetchone()[0]
    n3 = con(p7); a2 = agree(n3, "", need, b0); lazy = [g[0] for g in n3.execute("select rowid from t where embedding match ? order by distance limit 40 offset 2", (Q[0].tobytes(),))]
    tr = [x[1] for x in live_truth(n3, Q[0], "", 42)][2:]; n3.close()
    logn = w.execute("select count(*) from t_changes").fetchone()[0]
    with w: w.execute("insert into t(t) values ('save-index')")
    f1 = glob.glob(p7 + "-kcivec-*"); a3 = agree(r, "", need, b0) and agree(w, "", need, b0) and w.execute("select count(*) from t_changes").fetchone()[0] == 0
    with w: w.execute("alter table t rename to u")
    w.execute("drop table u"); w.commit()
    check("%s: after inserts, an UPDATE of a vector and of a rowid, and DELETEs, the saved file is still the one in use and the answers are those of the table (reader, writer, new connection, conditions, inside a transaction, after ROLLBACK, without k); saving again empties the log (%d entries)" % (kind, logn),
          a0 and a1 and a2 and a3 and top == [N + 1, N + 2, N + 3, N + 4, near[1]] and near[0] not in gone and near[2] not in gone and in_tx == N + 9 and out_tx != N + 9 and after_rb != N + 9
          and len(lazy) == 40 and (kind != "save-index" or lazy == tr or len(set(lazy) & set(tr)) >= 38) and len(f0) == 1 and len(f1) == 1 and f1 != f0 and logn >= 9
          and glob.glob(p7 + "-kcivec-*") == [] and w.execute("select count(*) from sqlite_master where name like 't\_%' escape '\\' or name like 'u\_%' escape '\\'").fetchone()[0] == 0)
    r.close(); w.close()
# a log longer than a tenth of the rows + 1,000: the saved index is left alone and the answers still come from the table
d8 = tempfile.mkdtemp(); p8 = os.path.join(d8, "big.db"); c = con(p8); c.execute(f"create virtual table t using kcivec(embedding float[{D}])")
with c: c.executemany("insert into t(rowid, embedding) values (?,?)", ((i + 1, X[i].tobytes()) for i in range(N)))
with c: c.execute("insert into t(t) values ('build-graph')")
many = N // 10 + 1100; b8 = score(c)[0]
with c: c.executemany("update t set embedding = ? where rowid = ?", ((X[(i * 7 + 3) % N].tobytes(), i + 1) for i in range(many)))
r = con(p8); ar = agree(r, "", 10); ac = agree(c, "", 8, b8); print("   reader exact:", ar, " writer (its own graph, near rows):", ac)
check("a log of %d changed rows (over the limit): a new connection answers exactly from the table, the writer by its own graph" % many, ar and ac); r.close(); c.close()

# --- whole numbers that arrive as floats (better-sqlite3 binds every JavaScript number so)
c = con(); c.execute(f"create virtual table f using kcivec(id integer primary key, embedding float[{D}], n integer, w real)")
with c: c.execute("insert into f(id, embedding, n, w) values (?,?,?,?)", (1.0, X[0].tobytes(), 153.0, 2.5)); c.execute("insert into f(id, embedding, n, w) values (?,?,?,?)", (2.0, X[1].tobytes(), 7.0, 1.0))
check("a key and an integer column given as 1.0 and 153.0 are taken and kept as whole numbers; 1.5 is refused in both",
      one(c, "select id, typeof(id), n, typeof(n) from f order by id") == [(1, "integer", 153, "integer"), (2, "integer", 7, "integer")]
      and one(c, "select id from f where embedding match ? and k = 1 and n = ?", (X[0].tobytes(), 153.0)) == [(1,)] and one(c, "select n from f where id = ?", (2.0,)) == [(7,)]
      and refused(c, "insert into f(id, embedding, n) values (?,?,?)", (1.5, X[2].tobytes(), 1)) and refused(c, "insert into f(id, embedding, n) values (?,?,?)", (3, X[2].tobytes(), 1.5)) and one(c, "select count(*) from f") == [(2,)])
c.close()

def cosd(a, b): return 1.0 - float(a @ b) / float(np.sqrt((a @ a) * (b @ b)))
for kind in ("save-index", "build-graph-small", "max-memory=0.01"):
    d9 = tempfile.mkdtemp(); p9 = os.path.join(d9, "c.db"); c = con(p9); c.execute(f"create virtual table t using kcivec(id text primary key, embedding float[{D}] distance_metric=cosine, grp integer)")
    with c: c.executemany("insert into t(id, embedding, grp) values (?,?,?)", (("k%d" % i, X[i].tobytes(), i % 3) for i in range(N)))
    with c: c.execute("insert into t(t) values (?)", (kind,))
    c.close(); w = con(p9); r = con(p9)
    with w:
        w.execute("insert into t(id, embedding, grp) values ('new', ?, 1)", ((Q[0] * 3).astype(np.float32).tobytes(),)); w.execute("delete from t where id = 'k5'")
        w.execute("update t set embedding = ? where id = 'k6'", ((Q[1] * 0.5).astype(np.float32).tobytes(),)); w.execute("insert or replace into t(id, embedding, grp) values ('k7', ?, 2)", (Q[2].tobytes(),))
    good = True; nh = nq = 0
    for cc in (r, w):
        rows = {i: np.frombuffer(b, dtype=np.float32) for i, b in cc.execute("select id, embedding from t")}
        for qi, x in enumerate(Q):
            for cond, keep in (("", lambda i: True), (" and grp = 1", None)):
                ids = list(rows) if keep else [i for i, in cc.execute("select id from t where grp = 1")]
                tr = sorted(cosd(x, rows[i]) for i in ids)[:10]
                got = cc.execute("select id, distance from t where embedding match ? and k = 10" + cond, (x.tobytes(),)).fetchall()
                h = sum(1 for g in got if g[1] <= tr[-1] + 1e-5); nh += h; nq += 1
                good = good and len(got) == 10 and all(abs(g[1] - cosd(x, rows[g[0]])) < 1e-4 for g in got) and (kind == "build-graph-small" or h == 10)
    tops = [r.execute("select id from t where embedding match ? and k = 1", (Q[j].tobytes(),)).fetchone()[0] for j in range(3)]
    check("%s with cosine and a text key: after an insert, a delete, an update and OR REPLACE the answers are those of the table (reader and writer, with a condition; %d of %d true neighbours)" % (kind, nh, nq * 10),
          good and nh >= nq * 7 and tops == ["new", "k6", "k7"] and one(r, "select count(*) from t where id = 'k5'") == [(0,)])
    r.close(); w.close()
print("ALL OK", ok)
