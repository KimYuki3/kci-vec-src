"""Tests of the SQLite extension, second part: the other columns, the saved index, two connections.
usage: python3 test_kcivec_sqlite2.py [rows] [dim]   (kcivec.so in the current directory)"""
import sqlite3, sys, os, glob, time, tempfile, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 128
rng = np.random.default_rng(2); X = rng.standard_normal((N, D)).astype(np.float32); Q = rng.standard_normal((60, D)).astype(np.float32); K = 10
LANG = [None if i % 97 == 0 else ("ja", "en", "de")[i % 3] for i in range(N)]; YEAR = [2000 + i % 25 for i in range(N)]; NOTE = ["n%d" % i for i in range(N)]
def con(path=":memory:"):
    c = sqlite3.connect(path); c.enable_load_extension(True); c.load_extension("./kcivec"); return c
ok = 0
def check(name, cond):
    global ok
    print("ok  " if cond else "FAIL", name, flush=True); ok += bool(cond); assert cond, name
def fill(c, n=N):
    c.execute(f"create virtual table v using kcivec(embedding float[{D}], lang text, year integer, +note text)")
    with c: c.executemany("insert into v(rowid, embedding, lang, year, note) values (?,?,?,?,?)", ((i + 1, X[i].tobytes(), LANG[i], YEAR[i], NOTE[i]) for i in range(n)))
def brute(q, rows, k=K):
    rows = np.asarray(rows)
    if not len(rows): return []
    d = ((X[rows] - q) ** 2).sum(1); return np.sort(d)[:k]
def agree(got, q, rows, k=K):       # got: [(rowid, distance)]; the same distances as brute force over the allowed rows, and only allowed rows
    want = brute(q, rows, k); al = set(int(r) + 1 for r in rows)
    return len(got) == len(want) and all(g[0] in al for g in got) and np.allclose(sorted(g[1] ** 2 for g in got), want, rtol=1e-3, atol=1e-3)
c = con(); fill(c); I = np.arange(N)
conds = [("lang = 'ja'", [i for i in I if LANG[i] == "ja"]), ("year >= 2020", [i for i in I if YEAR[i] >= 2020]), ("lang = 'en' and year < 2005", [i for i in I if LANG[i] == "en" and YEAR[i] < 2005]),
         ("lang in ('ja', 'de') and year != 2010", [i for i in I if LANG[i] in ("ja", "de") and YEAR[i] != 2010]), ("note like 'n12%'", [i for i in I if NOTE[i].startswith("n12")]),
         ("lang is null", [i for i in I if LANG[i] is None]), ("lang is not null and year <= 2000", [i for i in I if LANG[i] is not None and YEAR[i] <= 2000]),
         ("year between 2003 and 2004", [i for i in I if 2003 <= YEAR[i] <= 2004]), ("note glob 'n1999?'", [i for i in I if len(NOTE[i]) == 6 and NOTE[i].startswith("n1999")]),
         ("lang = 'zz'", []), ("note = 'n777'", [777]), ("lang = 'de' and rowid in (select value from json_each('[3,6,9,12,15,18,21,24,27,30,33,36,39]'))", [i for i in (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38) if LANG[i] == "de"])]
for cond, rows in conds:
    good = all(agree(c.execute(f"select rowid, distance from v where embedding match ? and k = 10 and {cond}", (q.tobytes(),)).fetchall(), q, rows) for q in Q)
    check(f"where {cond}: the 10 nearest among the {len(rows)} rows that pass", good)
r = c.execute("select rowid, distance from v where embedding match ? and lang = 'ja' order by distance limit 5", (Q[0].tobytes(),)).fetchall()
check("a condition with ORDER BY distance LIMIT 5: the 5 nearest among those rows", agree(r, Q[0], [i for i in I if LANG[i] == "ja"], 5))
r = c.execute("select rowid, lang, year, note from v where embedding match ? and k = 10 and year = 2007", (Q[1].tobytes(),)).fetchall()
check("the other columns come back with the answers", len(r) == 10 and all(x[1] == LANG[x[0] - 1] and x[2] == 2007 and x[3] == NOTE[x[0] - 1] for x in r))
with c: c.execute("update v set year = 1999 where rowid = 5")
check("UPDATE of another column only: found by the new value, the vector kept", [x[0] for x in c.execute("select rowid from v where embedding match ? and k = 3 and year = 1999", (Q[0].tobytes(),))] == [5] and c.execute("select embedding from v where rowid = 5").fetchone()[0] == X[4].tobytes())
check("a plain SELECT with a condition on another column", c.execute("select count(*) from v where lang = 'ja'").fetchone()[0] == sum(l == "ja" for l in LANG))
got = c.execute("select rowid, distance from v where embedding match ? and abs(year) = 2001 limit 5", (Q[0].tobytes(),)).fetchall()
want = c.execute("select rowid, distance from v where embedding match ? and year = 2001 and k = 5", (Q[0].tobytes(),)).fetchall()
check("a condition kcivec cannot apply itself, with LIMIT only: the same rows as with the condition it can apply", len(got) == 5 and got == want)
# the same condition twice, then a change: the rowids remembered for the condition must not outlive it
w = "select rowid from v where embedding match ? and k = 10 and lang = 'en' and year = 2011"
r1 = c.execute(w, (Q[3].tobytes(),)).fetchall(); r2 = c.execute(w, (Q[3].tobytes(),)).fetchall()
with c: c.execute("insert into v(rowid, embedding, lang, year) values (?,?,?,?)", (N + 900, Q[3].tobytes(), "en", 2011))
r3 = c.execute(w, (Q[3].tobytes(),)).fetchall(); c.execute("begin"); c.execute("delete from v where rowid = ?", (N + 900,)); r4 = c.execute(w, (Q[3].tobytes(),)).fetchall(); c.execute("rollback")
r5 = c.execute(w, (Q[3].tobytes(),)).fetchall()
with c: c.execute("delete from v where rowid = ?", (N + 900,))
r6 = c.execute(w, (Q[3].tobytes(),)).fetchall(); r7 = c.execute(w.replace("2011", "2012"), (Q[3].tobytes(),)).fetchall()
check("a condition asked again: the same; after an insert, a delete not committed, its rollback, a delete: each time the rows of that moment",
      r1 == r2 == r4 == r6 and r3 == r5 and r3[0][0] == N + 900 and (N + 900,) not in r1 and r7 != r1 and all(YEAR[x[0] - 1] == 2012 for x in r7))
try: c.execute("insert into v(v) values ('save-index')"); good = False
except sqlite3.Error as e: good = "file" in str(e)
check("save-index on a database in memory is refused", good); c.close()
d = tempfile.mkdtemp(); p = os.path.join(d, "t.db"); idx = lambda: glob.glob(p + "-kcivec-*.idx"); c = con(p); fill(c)
ask = lambda c, q, k=K: [x[0] for x in c.execute("select rowid from v where embedding match ? and k = ?", (q.tobytes(), k))]
a = [ask(c, q) for q in Q]; c.close()
c = con(p); t = time.time(); ask(c, Q[0]); t_build = time.time() - t
c.execute("insert into v(v) values ('save-index')"); c.commit(); check("save-index writes one file next to the database (%.1f MB)" % (os.path.getsize(idx()[0]) / 1e6 if idx() else 0), len(idx()) == 1); c.close()
c = con(p); t = time.time(); first = ask(c, Q[0]); t_load = time.time() - t
check("a new connection answers the same from the saved index (first search %.0f ms, without it %.0f ms)" % (t_load * 1000, t_build * 1000), [ask(c, q) for q in Q] == a)
with c: c.execute("insert into v(rowid, embedding, lang, year, note) values (?,?,?,?,?)", (N + 1, Q[5].tobytes(), "ja", 2030, "new"))
c.close(); c = con(p); check("after a later insert the saved index is not used: the new row is found", ask(c, Q[5], 1) == [N + 1])
old = idx(); c.execute("insert into v(v) values ('save-index')"); c.commit(); check("save-index again: the earlier file is replaced", len(idx()) == 1 and idx() != old); c.close()
c = con(p); check("the new saved index holds the new row", ask(c, Q[5], 1) == [N + 1])
with c: c.execute("insert into v(rowid, embedding, lang) values (?,?,?)", (N + 10, Q[8].tobytes(), "ja"))
check("a write on the connection that uses the saved index: the new row is found", ask(c, Q[8], 1) == [N + 10])
with c: c.execute("delete from v where rowid = ?", (N + 10,))
check("and after its delete it is gone, the rest as before", ask(c, Q[8], 1) != [N + 10] and [ask(c, q) for q in Q[:5]] == a[:5])
nch = c.execute("select count(*) from v_chunks").fetchone()[0]
with c: c.execute("delete from v where rowid between 101 and 600")
with c: c.executemany("insert into v(rowid, embedding, lang, year, note) values (?,?,?,?,?)", ((i + 1, X[i].tobytes(), LANG[i], YEAR[i], NOTE[i]) for i in range(100, 600)))
nch2 = c.execute("select count(*) from v_chunks").fetchone()[0]; nfr2 = c.execute("select count(*) from v_free").fetchone()[0]
check("500 rows deleted and put back: no more chunks than before (%d, now %d; %d places free), the answers as before" % (nch, nch2, nfr2),
      nch2 <= nch and nfr2 <= 1 and [ask(c, q) for i, q in enumerate(Q) if i != 5] == [x for i, x in enumerate(a) if i != 5])
t = time.time(); ask(c, Q[0]); t1 = time.time() - t
with c: c.execute("update v set year = year where rowid = 7"); c.execute("delete from v where rowid = ?", (N + 1,)); c.execute("insert into v(rowid, embedding) values (?,?)", (N + 1, Q[5].tobytes()))
t = time.time(); r = ask(c, Q[5], 1); t2 = time.time() - t
check("after an UPDATE, a DELETE and an INSERT the index is kept, not made again (search %.1f ms before, %.1f ms after)" % (t1 * 1000, t2 * 1000), r == [N + 1] and (t2 < t1 * 4 + 0.002 or N < 50000))
c.execute("begin"); c.execute("insert into v(rowid, embedding) values (?,?)", (N + 20, Q[10].tobytes())); c.execute("savepoint s")
c.executemany("insert into v(rowid, embedding) values (?,?)", ((N + 100 + i, Q[20 + i].tobytes()) for i in range(30))); c.execute("rollback to s"); c.execute("release s")
c.execute("insert into v(rowid, embedding) values (?,?)", (N + 21, Q[11].tobytes())); c.execute("commit")
good = ask(c, Q[10], 1) == [N + 20] and ask(c, Q[11], 1) == [N + 21] and ask(c, Q[25], 1) != [N + 105]
c.close(); c = con(p)
good = good and all(c.execute("select embedding from v where rowid = ?", (r,)).fetchone()[0] == Q[j].tobytes() for r, j in ((N + 20, 10), (N + 21, 11), (N + 1, 5)))
good = good and c.execute("select count(*) from v").fetchone()[0] == N + 3 and ask(c, Q[10], 1) == [N + 20] and ask(c, Q[11], 1) == [N + 21] and all(c.execute("select embedding from v where rowid = ?", (i + 1,)).fetchone()[0] == X[i].tobytes() for i in range(0, N, 997))
check("rollback to a savepoint: the rows before and after it are kept with their own vectors, the ones between are gone", good)
with c: c.execute("delete from v where rowid in (?, ?)", (N + 20, N + 21))
c.execute("begin"); c.execute("insert into v(rowid, embedding) values (?, ?)", (N + 2, Q[6].tobytes()))
try: c.execute("insert into v(v) values ('save-index')"); good = False
except sqlite3.Error as e: good = "commit" in str(e)
c.execute("rollback"); check("save-index with changes not committed is refused", good)
# no saved index for this state of the table: the first searches read the table, later ones use the index made meanwhile
c3 = con(p); cond = " and lang = 'ja'"; e1 = [ask(c3, q) for q in Q[:8]]; f1 = [c3.execute("select rowid, distance from v where embedding match ? and k = 10" + cond, (q.tobytes(),)).fetchall() for q in Q[:8]]
time.sleep(3.0 if N < 50000 else 8.0); t = time.time(); e2 = [ask(c3, q) for q in Q[:8]]; t_ix = (time.time() - t) / 8; f2 = [c3.execute("select rowid, distance from v where embedding match ? and k = 10" + cond, (q.tobytes(),)).fetchall() for q in Q[:8]]
check("the answers read from the table and the answers of the index made meanwhile are the same, with a condition too (then %.2f ms a search)" % (t_ix * 1000), e1 == e2 and f1 == f2 and e1 == [ask(c, q) for q in Q[:8]])
c3.close(); c3 = con(p); e1 = ask(c3, Q[9])
with c3: c3.execute("insert into v(rowid, embedding) values (?,?)", (N + 950, Q[9].tobytes()))
e2 = ask(c3, Q[9]); time.sleep(1.0); e3 = ask(c3, Q[9])
with c3: c3.execute("delete from v where rowid = ?", (N + 950,))
check("a change while the index is being made: the answers follow the table", e2[0] == N + 950 and e3 == e2 and ask(c3, Q[9]) == e1); c3.close()
# the graph: made and saved by 'build-graph'; a connection that opens it searches by the graph (near rows, not proven nearest)
with c: c.execute("insert into v(v) values ('build-graph')")
W = "select rowid from v where embedding match ? and k = 10"
def rows(cc, cond, n=20): return [[x[0] for x in cc.execute(W + cond, (q.tobytes(),))] for q in Q[:n]]
def hits(got, want): return sum(len(set(a) & set(b)) for a, b in zip(got, want))
os.environ["KCIVEC_GRAPH"] = "0"; c4 = con(p); t0, t1, t2 = rows(c4, ""), rows(c4, " and lang = 'en'"), rows(c4, " and year = 2003"); c4.close()   # the exact answers
os.environ["KCIVEC_GRAPH"] = "1"; c3 = con(p)
g1 = hits(rows(c3, ""), t0)
with c3: c3.execute("insert into v(v) values ('ef=2000')")
g2 = hits(rows(c3, ""), t0); g3 = hits(rows(c3, " and lang = 'en'"), t1); g4 = rows(c3, " and year = 2003")
check("build-graph: %d of 200 true neighbours at ef 128, %d at ef 2000, %d with a condition that keeps a third; a narrow condition is still answered exactly"
      % (g1, g2, g3), g1 >= 80 and g2 >= 170 and g2 >= g1 and g3 >= 170 and g4 == t2)
with c3: c3.execute("insert into v(rowid, embedding, lang, year) values (?,?,?,?)", (N + 960, Q[11].tobytes(), "en", 2001))
r1 = ask(c3, Q[11])
with c3: c3.execute("insert into v(v) values ('save-index')")
c4 = con(p); r2 = ask(c4, Q[11]); i2 = c4.execute("select count(*) from v_info where key = 'ef'").fetchone()[0]
with c4: c4.execute("delete from v where rowid = ?", (N + 960,))
r3 = ask(c4, Q[11]); c4.close(); c3.close()
check("a row written after the graph is found by it, the graph is saved again with it, and a deleted row is gone", r1[0] == N + 960 and r2[0] == N + 960 and N + 960 not in r3 and i2 == 1)
with c: c.execute("insert into v(v) values ('save-index')")
c2 = con(p); ask(c2, Q[0]); ask(c, Q[0])
with c2: c2.execute("insert into v(rowid, embedding) values (?, ?)", (N + 3, Q[7].tobytes()))
check("a row committed by another connection is found by this one", ask(c, Q[7], 1) == [N + 3])
with c: c.execute("delete from v where rowid = ?", (N + 3,))
check("and a row this one deletes is gone for the other", ask(c2, Q[7], 1) != [N + 3])
c2.close(); c.execute("insert into v(v) values ('drop-index')"); c.commit(); check("drop-index removes the file", idx() == [])
c.execute("insert into v(v) values ('save-index')"); c.commit(); c.execute("drop table v"); c.commit()
check("DROP TABLE removes the saved index and the shadow tables", idx() == [] and c.execute("select count(*) from sqlite_master where name like 'v%'").fetchone()[0] == 0); c.close()
print("ALL OK", ok)
