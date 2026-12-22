# A key for the saved index files: select kcivec_key(?).   python test_kcivec_sqlite9.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, glob, json, zlib, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 64
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
rng = np.random.default_rng(9)
X = rng.standard_normal((N + 60, D)).astype(np.float32)
KINDS = os.environ.get("KCIVEC_TEST_KINDS", "save-index,build-graph,build-graph-small").split(",")   # the thread checker is given save-index only: making a graph does not end under it
nchk = 0
def con(path, key=None):
    c = sqlite3.connect(path, isolation_level=None); c.enable_load_extension(True); c.load_extension(EXT)
    if key is not None: c.execute("select kcivec_key(?)", (key,))
    return c
def check(name, cond):
    global nchk
    if not cond: print("FAIL", name); sys.exit(1)
    nchk += 1; print("ok  ", name)
def refused(c, sql, args=()):
    try: c.execute(sql, args).fetchall(); return False
    except sqlite3.Error: return True
def stats(c): return json.loads(c.execute("select kcivec_index_stats()").fetchone()[0])
def idx(d): return glob.glob(os.path.join(d, "*.idx"))
def squeeze(f): b = open(f, "rb").read(); return len(zlib.compress(b, 1)) / len(b)
def top(c, q, k=10): return [r[0] for r in c.execute("select rowid from docs where embedding match ? and k = ?", (q.tobytes(), k))]
def true(ids, q, k=10):
    ids = np.array(sorted(ids)); return ids[np.argsort(((X[ids - 1] - q) ** 2).sum(1), kind="stable")[:k]].tolist()
def hits(c, ids, n=20): return sum(len(set(top(c, X[N + 40 + j])) & set(true(ids, X[N + 40 + j]))) for j in range(n)) / (10.0 * n)
def make(d, key=None, index=None):
    c = con(os.path.join(d, "a.db"), key)
    c.execute("create virtual table docs using kcivec(embedding float[%d], note text)" % D)
    c.execute("begin"); c.executemany("insert into docs(rowid, embedding, note) values (?,?,?)", ((i, X[i - 1].tobytes(), "n%d" % i) for i in range(1, N + 1))); c.execute("commit")
    if index: c.execute("insert into docs(docs) values (?)", (index,))
    return c
ALL = set(range(1, N + 1)); KEY = "a long passphrase for the test"
base = tempfile.mkdtemp()
try:
    plain = {}; got = {}                                     # what the plain index of each kind gives: the encrypted one must give as much
    for kind in KINDS:
        d = os.path.join(base, "p" + kind); os.mkdir(d); make(d, None, kind).close(); plain[kind] = squeeze(idx(d)[0])
        c = con(os.path.join(d, "a.db")); got[kind] = hits(c, ALL); c.close()
    for kind in KINDS:
        floor = 1.0 if kind == "save-index" else got[kind] - 0.03   # random vectors: a graph search misses some, with a key or without
        d = os.path.join(base, kind); os.mkdir(d); c = make(d, KEY, kind); f = idx(d)
        check(kind + ": one index file, and it does not compress (the plain one does: %.2f)" % plain[kind], len(f) == 1 and squeeze(f[0]) > 0.999 and plain[kind] < 0.99)
        check(kind + ": the file is not a plain image", open(f[0], "rb").read(8)[:6] != b"KCIVIM")
        check(kind + ": 'check-index' passes with the key", not refused(c, "insert into docs(docs) values ('check-index')"))
        c.close()
        c = con(os.path.join(d, "a.db"), KEY); s0 = stats(c); r = hits(c, ALL); s1 = stats(c)
        check(kind + ": a new connection with the key reads the file and answers by it (%.3f)" % r, r >= floor and s1["read_with_key"] == s0["read_with_key"] + 1)
        c.execute("begin"); c.executemany("insert into docs(rowid, embedding, note) values (?,?,?)", ((N + 1 + i, X[N + i].tobytes(), "new") for i in range(20)))
        c.execute("delete from docs where rowid in (3, 4, 5)"); c.execute("update docs set embedding = ? where rowid = 6", (X[N + 30].tobytes(),)); c.execute("commit")
        ids = (ALL | set(range(N + 1, N + 21))) - {3, 4, 5}
        X6 = X[5].copy(); X[5] = X[N + 30]
        r = hits(c, ids); check(kind + ": after writes the answers follow (%.3f), the new rows are found" % r, r >= floor and top(c, X[N + 7], 1) == [N + 8] and top(c, X[N + 30], 1) == [6])
        c.close()
        c = con(os.path.join(d, "a.db"), KEY); r = hits(c, ids)
        check(kind + ": ... and for the next connection (%.3f)" % r, r >= floor and top(c, X[N + 7], 1) == [N + 8]); c.close()
        c = con(os.path.join(d, "a.db")); s0 = stats(c); r = hits(c, ids); s1 = stats(c)
        check(kind + ": a connection without the key answers from the table, exactly", r == 1.0 and s1 == s0)
        check(kind + ": ... 'check-index' tells it the key is missing", refused(c, "insert into docs(docs) values ('check-index')"))
        check(kind + ": ... and it may not save a plain index over it", refused(c, "insert into docs(docs) values ('save-index')") and len(idx(d)) == 1 and squeeze(idx(d)[0]) > 0.999)
        c.close()
        c = con(os.path.join(d, "a.db"), "another key"); s0 = stats(c); r = hits(c, ids); s1 = stats(c)
        check(kind + ": another key: the file is refused, the answers are exact", r == 1.0 and s1["refused_with_key"] == s0["refused_with_key"] + 1 and s1["read_with_key"] == s0["read_with_key"])
        check(kind + ": ... 'check-index' fails", refused(c, "insert into docs(docs) values ('check-index')")); c.close()
        c = con(os.path.join(d, "a.db"), KEY); c.execute("insert into docs(docs) values (?)", (kind,)); f2 = idx(d)
        check(kind + ": saved again with the key: one new file", len(f2) == 1 and f2 != f and squeeze(f2[0]) > 0.999); c.close()
        b = bytearray(open(f2[0], "rb").read()); b[len(b) // 2] ^= 1; open(f2[0], "wb").write(bytes(b))   # one bit, the size stays
        c = con(os.path.join(d, "a.db"), KEY); s0 = stats(c); r = hits(c, ids); s1 = stats(c)
        check(kind + ": one bit of the file changed: refused, the answers are exact", r == 1.0 and s1["refused_with_key"] == s0["refused_with_key"] + 1)
        check(kind + ": ... 'check-index' fails", refused(c, "insert into docs(docs) values ('check-index')"))
        c.execute("insert into docs(docs) values ('drop-index')"); c.execute("select kcivec_key(NULL)")
        check(kind + ": after 'drop-index' and with no key a plain index may be saved", not refused(c, "insert into docs(docs) values ('save-index')") and squeeze(idx(d)[0]) < 0.99)
        c.close(); X[5] = X6

    # forget=on with a key, several vector columns, the limits of the key
    d = os.path.join(base, "f"); os.mkdir(d); c = con(os.path.join(d, "a.db"), b"\x00\x01binary key\xff")
    c.execute("create virtual table docs using kcivec(embedding float[%d], small int8[%d], note text)" % (D, D))
    c.execute("insert into docs(docs) values ('forget=on')")
    X8 = rng.integers(-128, 128, (N, D)).astype(np.int8)
    c.execute("begin"); c.executemany("insert into docs(rowid, embedding, small, note) values (?,?,?,?)", ((i, X[i - 1].tobytes(), X8[i - 1].tobytes(), "n") for i in range(1, N + 1))); c.execute("commit")
    c.execute("insert into docs(docs) values (?)", (KINDS[-1],))
    check("two vector columns, a key of bytes: two files, neither compresses", len(idx(d)) == 2 and all(squeeze(f) > 0.999 for f in idx(d)))
    c.execute("delete from docs where rowid = 9")
    check("forget=on: a DELETE takes the encrypted files away too", idx(d) == [] and top(c, X[N + 41]) == true(ALL - {9}, X[N + 41]))
    check("a key longer than 4096 bytes is refused", refused(c, "select kcivec_key(?)", (b"k" * 5000,)))
    c.close()
finally:
    shutil.rmtree(base, ignore_errors=True)
print("ALL OK (%d checks, %d x %d)" % (nchk, N, D))
