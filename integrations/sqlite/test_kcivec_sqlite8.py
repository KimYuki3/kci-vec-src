# 'forget=on': what a DELETE or an UPDATE took out is in no file next to the database afterwards.
#   python test_kcivec_sqlite8.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, glob, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 64
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
rng = np.random.default_rng(8)
X = rng.standard_normal((N + 20, D)).astype(np.float32); X8 = rng.integers(-128, 128, (N + 20, D)).astype(np.int8)
KINDS = os.environ.get("KCIVEC_TEST_KINDS", "save-index,build-graph,build-graph-small").split(",")   # the thread checker is given save-index only: making a graph does not end under it
nchk = 0
def con(path, wal=False):
    c = sqlite3.connect(path, isolation_level=None); c.enable_load_extension(True); c.load_extension(EXT)
    if wal: c.execute("pragma journal_mode = wal")
    return c
def check(name, cond):
    global nchk
    if not cond: print("FAIL", name); sys.exit(1)
    nchk += 1; print("ok  ", name)
def refused(c, sql):
    try: c.execute(sql).fetchall(); return False
    except sqlite3.Error: return True
def found(d, *pats):                                         # which of the byte strings are in any file of the folder
    hit = set()
    for f in glob.glob(os.path.join(d, "*")):
        b = open(f, "rb").read()
        for i, p in enumerate(pats):
            if p in b: hit.add(i)
    return hit
def idx(d): return glob.glob(os.path.join(d, "*.idx"))
def top(c, q, k=10): return [r[0] for r in c.execute("select rowid from docs where embedding match ? and k = ?", (q.tobytes(), k))]
def true(ids, q, k=10):
    ids = np.array(sorted(ids)); return ids[np.argsort(((X[ids - 1] - q) ** 2).sum(1), kind="stable")[:k]].tolist()
SECRET = 7                                                  # the row that goes
VEC = X[SECRET - 1].tobytes()[:48]; NEW = X[N + 5].tobytes()[:48]
def make(d, wal=False, forget=True, index=None):
    c = con(os.path.join(d, "a.db"), wal)
    c.execute("create virtual table docs using kcivec(id text primary key, embedding float[%d], note text)" % D)
    if forget: c.execute("insert into docs(docs) values ('forget=on')")
    c.execute("begin"); c.executemany("insert into docs(rowid, id, embedding, note) values (?,?,?,?)",
        ((i, "KEY-OF-ROW-%06d-zz" % i, X[i - 1].tobytes(), "NOTE-OF-ROW-%06d-secret-text" % i) for i in range(1, N + 1))); c.execute("commit")
    if index: c.execute("insert into docs(docs) values (?)", (index,))
    return c
KEY = b"KEY-OF-ROW-%06d-zz" % SECRET; NOTE = b"NOTE-OF-ROW-%06d-secret-text" % SECRET
Q = X[N + 10]; ALL = set(range(1, N + 1))
base = tempfile.mkdtemp()
try:
    # 1. no saved index, journal in a file
    d = os.path.join(base, "1"); os.mkdir(d); c = make(d)
    check("the row is in the files before (the test can see it)", found(d, VEC, KEY, NOTE) == {0, 1, 2})
    c.execute("delete from docs where rowid = ?", (SECRET,)); c.close()
    check("after DELETE: the vector, the text key and the other column are in no file", found(d, VEC, KEY, NOTE) == set())
    c = con(os.path.join(d, "a.db")); check("the answers are the true ones", top(c, Q) == true(ALL - {SECRET}, Q))
    check("the database is whole", c.execute("pragma integrity_check").fetchone()[0] == "ok"); c.close()

    d = os.path.join(base, "2"); os.mkdir(d); c = make(d, forget=False, index="save-index")
    c.execute("delete from docs where rowid = ?", (SECRET,)); c.close()
    check("forget off: the index file saved with the row stays", len(idx(d)) == 1)
    c = con(os.path.join(d, "a.db")); c.execute("insert into docs(docs) values ('forget=on')")
    check("turning it on with a deleted row in the saved index takes the index away", idx(d) == [])
    check("... and the answers are the true ones", top(c, Q) == true(ALL - {SECRET}, Q))
    c.execute("delete from docs where rowid = 8"); c.execute("vacuum"); c.close()
    check("turned on after the rows were written: nothing of the deleted rows is left once VACUUM has run", found(d, VEC, KEY, NOTE, X[7].tobytes()[:48], b"KEY-OF-ROW-%06d-zz" % 8, b"NOTE-OF-ROW-%06d-secret-text" % 8) == set())

    # 3. the three kinds of saved index
    for kind in KINDS:
        d = os.path.join(base, "3" + kind); os.mkdir(d); c = make(d, index=kind)
        check(kind + ": one index file before", len(idx(d)) == 1)
        c.execute("insert into docs(rowid, id, embedding, note) values (?,?,?,?)", (N + 1, "new", X[N].tobytes(), "n"))
        check(kind + ": an INSERT leaves the saved index", len(idx(d)) == 1)
        c.execute("delete from docs where rowid = ?", (SECRET,))
        check(kind + ": a DELETE takes it away, nothing of the row is left", idx(d) == [] and found(d, VEC, KEY, NOTE) == set())
        check(kind + ": the answers are the true ones", top(c, Q) == true((ALL | {N + 1}) - {SECRET}, Q))
        c.execute("insert into docs(docs) values (?)", (kind,))
        check(kind + ": made again, without the row", len(idx(d)) == 1 and found(d, VEC) == set() and SECRET not in top(c, X[SECRET - 1]))
        c.close()

    # 4. UPDATE of a vector and of the text
    d = os.path.join(base, "4"); os.mkdir(d); c = make(d, index="save-index")
    c.execute("update docs set embedding = ?, note = 'other', id = 'other-key' where rowid = ?", (X[N + 5].tobytes(), SECRET)); c.close()
    check("after UPDATE: the old vector, key and text are in no file, the new vector is", found(d, VEC, KEY, NOTE, NEW) == {3})

    # 5. a new connection, a transaction, ROLLBACK
    d = os.path.join(base, "5"); os.mkdir(d); make(d, index="save-index").close()
    c = con(os.path.join(d, "a.db")); c.execute("begin"); c.execute("delete from docs where rowid = ?", (SECRET,)); c.execute("rollback")
    check("ROLLBACK: the row and the saved index stay", len(idx(d)) == 1 and c.execute("select count(*) from docs").fetchone()[0] == N and top(c, Q) == true(ALL, Q))
    c.execute("begin"); c.execute("delete from docs where rowid = ?", (SECRET,)); c.execute("delete from docs where rowid = 9"); c.execute("commit"); c.close()
    check("a connection that did not give the command: nothing left after its DELETE", idx(d) == [] and found(d, VEC, KEY, NOTE) == set())

    # 6. WAL
    d = os.path.join(base, "6"); os.mkdir(d); c = make(d, wal=True, index="save-index")
    c.execute("delete from docs where rowid = ?", (SECRET,)); c.execute("pragma wal_checkpoint(truncate)").fetchall()
    check("WAL: nothing left after DELETE and wal_checkpoint(truncate)", found(d, VEC, KEY, NOTE) == set())
    check("WAL: the answers are the true ones", top(c, Q) == true(ALL - {SECRET}, Q)); c.close()

    # 7. another connection has the saved index open (on Windows the file cannot be removed then)
    d = os.path.join(base, "7"); os.mkdir(d); make(d, index="save-index").close()
    r = con(os.path.join(d, "a.db")); check("a reader on the saved index", top(r, Q) == true(ALL, Q))
    w = con(os.path.join(d, "a.db")); w.execute("delete from docs where rowid = ?", (SECRET,))
    check("the reader sees the change", top(r, Q) == true(ALL - {SECRET}, Q))
    r.close(); w.execute("delete from docs where rowid = 11"); w.close()
    check("once the reader is gone the file is gone too", idx(d) == [] and found(d, VEC, KEY, NOTE) == set())

    # 8. several vector columns, int8
    d = os.path.join(base, "8"); os.mkdir(d); c = con(os.path.join(d, "a.db"))
    c.execute("create virtual table docs using kcivec(embedding float[%d], small int8[%d], note text)" % (D, D))
    c.execute("insert into docs(docs) values ('forget=on')")
    c.execute("begin"); c.executemany("insert into docs(rowid, embedding, small, note) values (?,?,?,?)", ((i, X[i - 1].tobytes(), X8[i - 1].tobytes(), "n%d" % i) for i in range(1, N + 1))); c.execute("commit")
    c.execute("insert into docs(docs) values ('save-index')")
    V8 = X8[SECRET - 1].tobytes()[:48]
    check("two vector columns: both in the files before, two index files", found(d, VEC, V8) == {0, 1} and len(idx(d)) == 2)
    c.execute("delete from docs where rowid = ?", (SECRET,)); c.close()
    check("two vector columns: neither vector is left, no index file", found(d, VEC, V8) == set() and idx(d) == [])

    # 9. DROP TABLE, forget=off, a wrong word
    d = os.path.join(base, "9"); os.mkdir(d); c = make(d, index="save-index")
    check("a wrong value is refused", refused(c, "insert into docs(docs) values ('forget=yes')"))
    c.execute("drop table docs"); c.close()
    check("DROP TABLE: nothing of the row is left", found(d, VEC, KEY, NOTE) == set() and idx(d) == [])
    d = os.path.join(base, "10"); os.mkdir(d); c = make(d, index="save-index"); c.execute("insert into docs(docs) values ('forget=off')"); c.close()
    c = con(os.path.join(d, "a.db")); c.execute("delete from docs where rowid = ?", (SECRET,)); c.close()
    check("forget=off: the saved index stays in use", len(idx(d)) == 1)
finally:
    shutil.rmtree(base, ignore_errors=True)
print("ALL OK (%d checks, %d x %d)" % (nchk, N, D))
