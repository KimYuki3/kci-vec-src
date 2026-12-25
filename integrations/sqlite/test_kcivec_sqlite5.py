# int8 and bit vectors: columns  name int8[N]  and  name bit[N] , their functions, and int8 rows in an ordinary table.
#   python test_kcivec_sqlite5.py [rows] [dim]
import sqlite3, sys, os, tempfile, shutil, glob, time, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; D = int(sys.argv[2]) if len(sys.argv) > 2 else 33
EXT = os.environ.get("KCIVEC_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kcivec"))
rng = np.random.default_rng(11)
X = rng.integers(-128, 128, (N, D)).astype(np.int8); X[0] = -128; X[1] = 127
Q = rng.integers(-128, 128, (20, D)).astype(np.int8)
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
def truth(rows, q, k=10, cos=False):                         # rows: {rowid: int8 vector}; the distances of the numbers as they are
    ids = np.array(sorted(rows)); M = np.stack([rows[i] for i in ids]).astype(np.float64); q = q.astype(np.float64)
    d = 1 - (M @ q) / np.sqrt((M * M).sum(1) * (q @ q)) if cos else np.sqrt(((M - q) ** 2).sum(1))
    o = np.argsort(d, kind="stable")[:k]; return [int(i) for i in ids[o]], d[o]
def ask(c, q, k=10, tbl="v", cond=""):
    return c.execute("select rowid, distance from %s where embedding match ? and k = ? %s" % (tbl, cond), (q.tobytes(), k)).fetchall()
def right(c, rows, k=10, n=6, cos=False, tbl="v", cond=""):
    for q in Q[:n]:
        got = ask(c, q, k, tbl, cond); ids, d = truth(rows, q, k, cos)
        if len(got) != len(ids) or not np.allclose([g[1] for g in got], d, rtol=1e-4, atol=1e-4): return False
        if [g[1] for g in got] != sorted(g[1] for g in got): return False
    return True
def settle(c, rows, **kw):                                   # the searches that read the table, then the ones after the index is made
    a = right(c, rows, **kw); time.sleep(0.5); return a and right(c, rows, **kw)

d = tempfile.mkdtemp(); path = os.path.join(d, "a.db")
c = con(path); c.execute("pragma journal_mode=wal")
c.execute("create virtual table v using kcivec(embedding int8[%d], lang text)" % D)
c.execute("create virtual table f using kcivec(embedding float[%d])" % D)
c.execute("begin")
c.executemany("insert into v(rowid, embedding, lang) values (?,?,?)", ((i + 1, X[i].tobytes(), "ja" if i % 3 else "en") for i in range(N)))
c.executemany("insert into f(rowid, embedding) values (?,?)", ((i + 1, X[i].astype(np.float32).tobytes()) for i in range(N)))
c.execute("commit")
rows = {i + 1: X[i] for i in range(N)}
b8 = c.execute("select sum(length(v)) from v_chunks").fetchone()[0]; b4 = c.execute("select sum(length(v)) from f_chunks").fetchone()[0]
check("an int8[N] column keeps 1 byte a value: the chunks are %d bytes, the same rows as float %d" % (b8, b4), b8 * 3 < b4 and b8 >= N * D)
check("the 10 nearest are the true ones (the numbers as they are), reading the table and from the index", settle(c, rows))
check("k = 1, k = 100, and k larger than the table", right(c, rows, k=1) and right(c, rows, k=100) and len(ask(c, Q[0], N + 5)) == N)
got = c.execute("select rowid, embedding from v where rowid in (1, 2, 7)").fetchall()
check("the column reads back as the bytes that went in (also -128 and 127)", [(r, bytes(e)) for r, e in got] == [(i, X[i - 1].tobytes()) for i in (1, 2, 7)])
got = c.execute("select rowid, embedding from v where embedding match ? and k = 3", (Q[0].tobytes(),)).fetchall()
check("... and next to a search", all(bytes(e) == rows[r].tobytes() for r, e in got) and len(got) == 3)
check("a condition on another column: the true 10 among the rows that pass", right(c, {i: x for i, x in rows.items() if (i - 1) % 3 == 0}, cond="and lang = 'en'"))
check("the same answers as the float table that holds the same numbers",
      all([g[0] for g in ask(c, q)] == [g[0] for g in c.execute("select rowid, distance from f where embedding match ? and k = 10", (q.astype(np.float32).tobytes(),))] for q in Q[:5]))

# what goes in
txt = "[" + ", ".join(str(int(x)) for x in X[5]) + "]"
c.execute("insert into v(rowid, embedding) values (?, ?)", (N + 1, txt)); rows[N + 1] = X[5]
c.execute("insert into v(rowid, embedding) values (?, vec_int8(?))", (N + 2, X[6].tobytes())); rows[N + 2] = X[6]
c.execute("insert into v(rowid, embedding) values (?, vec_int8(?))", (N + 3, txt)); rows[N + 3] = X[5]
check("rows written as text, as vec_int8(blob) and as vec_int8(text) are found", bytes(c.execute("select embedding from v where rowid = ?", (N + 1,)).fetchone()[0]) == X[5].tobytes() and settle(c, rows))
check("MATCH vec_int8(?) and MATCH with text", [g[0] for g in c.execute("select rowid from v where embedding match vec_int8(?) and k = 5", (Q[1].tobytes(),))] == [g[0] for g in ask(c, Q[1], 5)]
      and [g[0] for g in c.execute("select rowid from v where embedding match ? and k = 5", ("[" + ",".join(str(int(x)) for x in Q[1]) + "]",))] == [g[0] for g in ask(c, Q[1], 5)])
bad = "[" + ", ".join(["1.5"] + ["0"] * (D - 1)) + "]"; big = "[" + ", ".join(["128"] + ["0"] * (D - 1)) + "]"
check("refused: a float32 blob, a blob of another length, 1.5, 128, too few numbers; the table is as before",
      refused(c, "insert into v(rowid, embedding) values (900001, ?)", (X[0].astype(np.float32).tobytes(),))
      and refused(c, "insert into v(rowid, embedding) values (900001, ?)", (X[0].tobytes()[:-1],))
      and refused(c, "insert into v(rowid, embedding) values (900001, ?)", (bad,)) and refused(c, "insert into v(rowid, embedding) values (900001, ?)", (big,))
      and refused(c, "insert into v(rowid, embedding) values (900001, ?)", ("[1, 2]",)) and refused(c, "select rowid from v where embedding match ? and k = 3", (Q[0].astype(np.float32).tobytes(),))
      and c.execute("select count(*) from v").fetchone()[0] == len(rows) and right(c, rows))

# changes
c.execute("update v set embedding = ? where rowid = 3", (Q[0].tobytes(),)); rows[3] = Q[0]
c.execute("delete from v where rowid in (4, 5, 6)"); [rows.pop(i) for i in (4, 5, 6)]
c.execute("insert into v(rowid, embedding) values (?, ?)", (N + 10, Q[2].tobytes())); rows[N + 10] = Q[2]
check("update, delete, and a new row in a freed place: the answers follow (the updated row is its own nearest, distance 0)", ask(c, Q[0], 1)[0] == (3, 0.0) and settle(c, rows))
c.execute("begin"); c.execute("insert into v(rowid, embedding) values (?, ?)", (N + 11, Q[3].tobytes())); c.execute("delete from v where rowid = 3")
inside = ask(c, Q[3], 1)[0][0] == N + 11 and right(c, {**{i: x for i, x in rows.items() if i != 3}, N + 11: Q[3]})
c.execute("rollback")
check("inside a transaction the rows of it are seen; after ROLLBACK they are gone", inside and settle(c, rows))
c2 = con(path)
check("another connection reads the same table", right(c2, rows) and bytes(c2.execute("select embedding from v where rowid = 2").fetchone()[0]) == X[1].tobytes()); c2.close()

# the commands
with c: c.execute("insert into v(v) values ('max-memory=0.001')")
check("max-memory: every search reads the 1-byte rows, the answers are the true ones, with a condition too", right(c, rows) and right(c, {i: x for i, x in rows.items() if i <= N and (i - 1) % 3 == 0}, cond="and lang = 'en'"))
with c: c.execute("insert into v(v) values ('max-memory=0')")
with c: c.execute("insert into v(v) values ('save-index')")
c2 = con(path); ok = right(c2, rows)
with c2: c2.execute("insert into v(rowid, embedding) values (?, ?)", (N + 20, Q[4].tobytes()))
rows[N + 20] = Q[4]
check("save-index: a new connection answers from the saved index, and after a write to the table", ok and len(glob.glob(path + "-kcivec-*")) == 1 and right(c2, rows) and right(c, rows)); c2.close()
with c: c.execute("insert into v(v) values ('build-graph-small')")
c2 = con(path); hit = 0
for q in Q:
    got = ask(c2, q); ids, dd = truth(rows, q); hit += len(set(g[0] for g in got) & set(ids))
    if not np.allclose([g[1] for g in got], [float(np.sqrt(((rows[g[0]].astype(np.float64) - q) ** 2).sum())) for g in got], rtol=1e-4, atol=1e-4): hit = -10 ** 6
check("build-graph-small: %d of 200 true neighbours, the distances are the true ones" % hit, hit >= 160); c2.close()
with c: c.execute("insert into v(v) values ('drop-index')")
check("drop-index: back to the index in memory", settle(c, rows))

# cosine, a key column, the name vec0
c.execute("create virtual table w using kcivec(id text primary key, embedding int8[%d] distance_metric=cosine)" % D)
with c: c.executemany("insert into w(id, embedding) values (?,?)", (("k%d" % (i + 1), X[i].tobytes()) for i in range(300)))
ok = True
for q in Q[:5]:
    got = c.execute("select id, distance from w where embedding match ? and k = 10", (q.tobytes(),)).fetchall(); ids, dd = truth({i + 1: X[i] for i in range(300)}, q, cos=True)
    ok = ok and np.allclose([g[1] for g in got], dd, rtol=1e-4, atol=1e-4) and all(g[0].startswith("k") for g in got)
time.sleep(0.3)
check("cosine distance and a text key column", ok and np.allclose([g[1] for g in c.execute("select id, distance from w where embedding match ? and k = 10", (Q[0].tobytes(),))], truth({i + 1: X[i] for i in range(300)}, Q[0], cos=True)[1], rtol=1e-4, atol=1e-4))
c3 = con(); c3.execute("select kcivec_as_vec0()"); c3.execute("create virtual table z using vec0(a INT8[4])")
c3.execute("insert into z(rowid, a) values (1, vec_int8('[1,2,3,4]')), (2, vec_int8('[10,20,30,40]'))")
check("USING vec0(a INT8[4]) after kcivec_as_vec0()", c3.execute("select rowid from z where a match vec_int8('[9,19,29,39]') and k = 1").fetchall() == [(2,)])

# the functions
one = lambda sql, a=(): c3.execute(sql, a).fetchone()[0]
check("vec_int8: text and blob give the same bytes; vec_length; vec_to_json writes whole numbers",
      bytes(one("select vec_int8('[1, -2, 127, -128]')")) == np.array([1, -2, 127, -128], np.int8).tobytes() and one("select vec_length(vec_int8(?))", (X[0].tobytes(),)) == D
      and one("select vec_to_json(vec_int8('[1, -2, 127, -128]'))") == "[1,-2,127,-128]" and bytes(one("select vec_int8(?)", (X[3].tobytes(),))) == X[3].tobytes())
a, b = X[10], X[11]; af, bf = a.astype(np.float64), b.astype(np.float64)
check("vec_distance_l2 / _cosine / _l1 of two int8 vectors",
      abs(one("select vec_distance_l2(vec_int8(?), vec_int8(?))", (a.tobytes(), b.tobytes())) - np.sqrt(((af - bf) ** 2).sum())) < 1e-6
      and abs(one("select vec_distance_cosine(vec_int8(?), vec_int8(?))", (a.tobytes(), b.tobytes())) - (1 - af @ bf / np.sqrt((af @ af) * (bf @ bf)))) < 1e-9
      and abs(one("select vec_distance_l1(vec_int8(?), vec_int8(?))", (a.tobytes(), b.tobytes())) - np.abs(af - bf).sum()) < 1e-6)
u = rng.uniform(-1, 1, 64).astype(np.float32); u[0] = -1; u[1] = 1
want = np.clip(np.trunc((u.astype(np.float64) + 1) / (2.0 / 255) - 128), -128, 127).astype(np.int8)
check("vec_quantize_int8(v, 'unit'): -1..1 to -128..127; vec_slice keeps int8",
      bytes(one("select vec_quantize_int8(?, 'unit')", (u.tobytes(),))) == want.tobytes() and want[0] == -128 and want[1] == 127
      and one("select vec_to_json(vec_slice(vec_int8('[1,2,3,4]'), 1, 3))") == "[2,3]" and one("select vec_length(vec_quantize_int8(?, 'unit'))", (u.tobytes(),)) == 64)
check("refused: int8 against float32, 300 in vec_int8, vec_f32 / vec_normalize of an int8 vector, another rule than 'unit'",
      refused(c3, "select vec_distance_l2(vec_int8('[1,2,3,4]'), '[1,2,3,4]')") and refused(c3, "select vec_int8('[300]')") and refused(c3, "select vec_int8('[1.5]')")
      and refused(c3, "select vec_f32(vec_int8('[1,2,3,4]'))") and refused(c3, "select vec_normalize(vec_int8('[1,2,3,4]'))")
      and refused(c3, "select vec_quantize_int8('[0.5]', 'minmax')"))
check("vec_add / vec_sub of int8 vectors stay int8; 127 + 1, -128 - 1, 3e38 + 3e38, int8 with float32 and bit vectors are refused",
      one("select vec_to_json(vec_add(vec_int8('[1,2,3,4]'), vec_int8('[1,2,3,123]')))") == "[2,4,6,127]"
      and one("select vec_to_json(vec_sub(vec_int8('[1,-100]'), vec_int8('[3,28]')))") == "[-2,-128]"
      and one("select vec_length(vec_add(vec_int8('[1,2]'), vec_int8('[1,2]')))") == 2
      and one("select vec_distance_l2(vec_add(vec_int8('[1,2]'), vec_int8('[1,2]')), vec_int8('[2,4]'))") == 0.0
      and one("select vec_to_json(vec_add('[1.5, 2]', '[1, 2]'))") == "[2.500000,4.000000]"
      and refused(c3, "select vec_add(vec_int8('[127]'), vec_int8('[1]'))") and refused(c3, "select vec_sub(vec_int8('[-128]'), vec_int8('[1]'))")
      and refused(c3, "select vec_add(vec_f32('[3e38]'), vec_f32('[3e38]'))") and refused(c3, "select vec_add(vec_int8('[1]'), '[1]')")
      and refused(c3, "select vec_add(vec_bit(x'0f'), vec_bit(x'0f'))"))
c3.execute("create virtual table isv using kcivec(embedding float[2], hidden integer, name text)")
with c3: c3.executemany("insert into isv(rowid, embedding, hidden, name) values (?,?,?,?)", [(i, "[%d, 0]" % i, None if i == 7 else i % 2, None if i == 4 else "n%d" % i) for i in range(1, 13)])
isq = lambda w, a=(): [r[0] for r in c3.execute("select rowid from isv where embedding match '[0, 0]' and k = 3 and " + w, a)]
check("IS / IS NOT with a value: the k nearest among the rows that pass, NULLs as SQL has them",
      isq("hidden is 0") == [2, 4, 6] and isq("hidden is not 0") == [1, 3, 5] and isq("hidden is ?", (1,)) == [1, 3, 5]
      and isq("hidden is not 1") == [2, 4, 6] and isq("hidden is not ?", (0,)) == [1, 3, 5] and isq("name is 'n9'") == [9]
      and isq("name is not 'n1'") == [2, 3, 4] and isq("hidden is ?", (None,)) == [7] and isq("hidden is not ?", (None,)) == [1, 2, 3]
      and isq("hidden is not 0 and name is not 'n1'") == [3, 5, 7])
c3.close()

# int8 rows in an ordinary table, through kcivec_search (the query: float32 blob or text)
c.execute("create table docs(id integer primary key, e blob)")
with c: c.executemany("insert into docs values (?,?)", ((i + 1, X[i].tobytes()) for i in range(N)))
drows = {i + 1: X[i] for i in range(N)}
def osearch(q, k=10, text=False):
    arg = "[" + ",".join(str(int(x)) for x in q) + "]" if text else q.astype(np.float32).tobytes()
    return c.execute("select rowid, distance from kcivec_search('docs', 'e', ?, ?)", (arg, k)).fetchall()
def oright(rws, text=False):
    for q in Q[:6]:
        got = osearch(q, text=text); ids, dd = truth(rws, q)
        if len(got) != 10 or not np.allclose([g[1] for g in got], dd, rtol=1e-4, atol=1e-4): return False
    return True
ok = oright(drows); c.execute("select kcivec_search_indexes(1)")
check("kcivec_search over a table of int8 blobs: the true 10, reading the table and from the index, the query as float32 blob or text", ok and oright(drows) and oright(drows, text=True))
with c: c.execute("update docs set e = ? where id = 9", (Q[5].tobytes(),)); c.execute("delete from docs where id = 10")
drows[9] = Q[5]; drows.pop(10)
check("... and after writes", osearch(Q[5], 1)[0] == (9, 0.0) and oright(drows))

# --- bit vectors: a column  name bit[N] , 8 values to a byte (value i is bit i % 8 of byte i // 8); the distance is the Hamming distance
DB = (D + 7) // 8 * 8; NB = DB // 8
B = rng.integers(0, 256, (N, NB)).astype(np.uint8); B[0] = 0; B[1] = 255; BQ = rng.integers(0, 256, (20, NB)).astype(np.uint8)
def bits(a): return np.unpackbits(a, axis=-1, bitorder="little")
def btruth(rws, q, k=10):
    ids = np.array(sorted(rws)); dd = (bits(np.stack([rws[i] for i in ids])) != bits(q)).sum(1); o = np.argsort(dd, kind="stable")[:k]; return [int(i) for i in ids[o]], dd[o]
def bask(cc, q, k=10, cond=""): return cc.execute("select rowid, distance from b where embedding match ? and k = ? %s" % cond, (q.tobytes(), k)).fetchall()
def bright(cc, rws, k=10, cond="", n=6):
    for q in BQ[:n]:
        got = bask(cc, q, k, cond); ids, dd = btruth(rws, q, k)
        if [g[1] for g in got] != [float(x) for x in dd] or len(set(g[0] for g in got)) != len(got) or any(g[0] not in rws for g in got): return False
        if any((bits(rws[g[0]]) != bits(q)).sum() != g[1] for g in got): return False
    return True
def bsettle(cc, rws, **kw): a = bright(cc, rws, **kw); time.sleep(0.5); return a and bright(cc, rws, **kw)
c.execute("create virtual table b using kcivec(embedding bit[%d], lang text)" % DB)
with c: c.executemany("insert into b(rowid, embedding, lang) values (?,?,?)", ((i + 1, B[i].tobytes(), "ja" if i % 3 else "en") for i in range(N)))
brows = {i + 1: B[i] for i in range(N)}
bb = c.execute("select sum(length(v)) from b_chunks").fetchone()[0]
check("a bit[N] column keeps 8 values a byte: the chunks are %d bytes (the same rows as int8 %d)" % (bb, bb * 8), bb < N * NB * 2 + 70000 and bb >= N * NB)
check("the 10 nearest by Hamming distance: whole numbers, the true ones, reading the table", bsettle(c, brows))
check("k = 1, k = 100, a condition on another column", bright(c, brows, k=1) and bright(c, brows, k=100) and bright(c, {i: x for i, x in brows.items() if (i - 1) % 3 == 0}, cond="and lang = 'en'"))
check("the column reads back as the bytes that went in (all 0 and all 1 too)", [bytes(e) for (e,) in c.execute("select embedding from b where rowid in (1, 2, 9) order by rowid")] == [B[i].tobytes() for i in (0, 1, 8)])
c.execute("insert into b(rowid, embedding) values (?, vec_bit(?))", (N + 1, BQ[7].tobytes())); brows[N + 1] = BQ[7]
c.execute("insert into b(rowid, embedding) values (?, vec_quantize_binary(?))", (N + 2, (bits(BQ[8]).astype(np.float32) * 2 - 1).tobytes())); brows[N + 2] = BQ[8]
c.execute("update b set embedding = ? where rowid = 3", (BQ[0].tobytes(),)); brows[3] = BQ[0]; c.execute("delete from b where rowid in (4, 5)"); brows.pop(4); brows.pop(5)
check("vec_bit(?), vec_quantize_binary(?), update and delete: the answers follow; MATCH vec_bit(?)", bask(c, BQ[0], 1)[0] == (3, 0.0) and bask(c, BQ[8], 1)[0] == (N + 2, 0.0) and bsettle(c, brows)
      and c.execute("select rowid from b where embedding match vec_bit(?) and k = 1", (BQ[7].tobytes(),)).fetchall() == [(N + 1,)])
check("refused: a blob of another length, a float32 blob, text with a 2, bit[12], cosine on bits",
      refused(c, "insert into b(rowid, embedding) values (900001, ?)", (B[0].tobytes() + b"\0",)) and refused(c, "insert into b(rowid, embedding) values (900001, ?)", (np.zeros(DB, np.float32).tobytes(),))
      and refused(c, "insert into b(rowid, embedding) values (900001, ?)", ("[" + ",".join(["2"] * DB) + "]",)) and refused(c, "create virtual table b2 using kcivec(e bit[12])")
      and refused(c, "create virtual table b3 using kcivec(e bit[16] distance_metric=cosine)") and c.execute("select count(*) from b").fetchone()[0] == len(brows))
c.execute("begin"); c.execute("delete from b where rowid = 3"); inside = bright(c, {i: x for i, x in brows.items() if i != 3}); c.execute("rollback")
with c: c.execute("insert into b(b) values ('max-memory=0.001')")
ok = bright(c, brows)
with c: c.execute("insert into b(b) values ('max-memory=0')")
with c: c.execute("insert into b(b) values ('save-index')")
c2 = con(path); ok2 = bright(c2, brows)
with c2: c2.execute("insert into b(rowid, embedding) values (?, ?)", (N + 20, BQ[9].tobytes()))
brows[N + 20] = BQ[9]
check("inside a transaction and after ROLLBACK, max-memory, save-index and a write after it (another connection)", inside and ok and ok2 and bright(c2, brows) and bsettle(c, brows)); c2.close()
c3 = con(); one = lambda sql, a=(): c3.execute(sql, a).fetchone()[0]
x, y = B[10], B[11]
check("vec_distance_hamming, vec_length, vec_to_json and vec_quantize_binary of float32 and of int8",
      one("select vec_distance_hamming(vec_bit(?), vec_bit(?))", (x.tobytes(), y.tobytes())) == int((bits(x) != bits(y)).sum()) and one("select vec_length(vec_bit(?))", (x.tobytes(),)) == DB
      and one("select vec_to_json(vec_quantize_binary('[1,-1,1,-1,1,-1,1,-1]'))") == "[1,0,1,0,1,0,1,0]" and bytes(one("select vec_quantize_binary('[1,-1,1,-1,1,-1,1,-1, 0,0,0,0,0,0,0,5]')")) == bytes([0x55, 0x80])
      and bytes(one("select vec_quantize_binary(vec_int8('[1,-1,1,-1,1,-1,1,-1]'))")) == bytes([0x55]) and bytes(one("select vec_bit(?)", (x.tobytes(),))) == x.tobytes())
check("refused: Hamming of float32 vectors, L2 of bit vectors, vec_quantize_binary of 7 values, vec_slice and vec_f32 of bits",
      refused(c3, "select vec_distance_hamming('[1,2]', '[1,2]')") and refused(c3, "select vec_distance_l2(vec_bit(x'01'), vec_bit(x'02'))") and refused(c3, "select vec_quantize_binary('[1,2,3,4,5,6,7]')")
      and refused(c3, "select vec_slice(vec_bit(x'0102'), 0, 8)") and refused(c3, "select vec_f32(vec_bit(x'01'))") and refused(c3, "select vec_bit('[1,0]')"))
c3.execute("select kcivec_as_vec0()"); c3.execute("create virtual table zb using vec0(embedding bit[8])"); c3.execute("insert into zb(rowid, embedding) values (1, vec_bit(x'0f')), (2, vec_bit(x'f0'))")
check("USING vec0(embedding bit[8])", c3.execute("select rowid, distance from zb where embedding match vec_bit(x'0e') and k = 2").fetchall() == [(1, 1.0), (2, 7.0)]); c3.close()
import re
c4 = con(); c4.create_function("regexp", 2, lambda p, x: x is not None and re.search(p, x) is not None)
c4.execute("create virtual table tk using kcivec(id text primary key, embedding float[2], name text, day text)")
with c4: c4.executemany("insert into tk(id, embedding, name, day) values (?,?,?,?)", [("k%02d" % i, "[%d, 0]" % i, "n%d" % i, "2026-01-%02d" % (20 - i)) for i in range(1, 13)])
tq = lambda w, a=(): [r[0] for r in c4.execute("select id from tk where embedding match '[0, 0]' and " + w, a)]
check("text key: IN (...), =, !=, >, LIKE and GLOB give the k nearest among the rows that pass",
      tq("k = 2 and id in ('k09', 'k05', 'k03')") == ["k03", "k05"] and tq("k = 2 and id = ?", ("k07",)) == ["k07"] and tq("k = 2 and id != 'k01'") == ["k02", "k03"]
      and tq("k = 2 and id > 'k10'") == ["k11", "k12"] and tq("k = 3 and id like 'k1%'") == ["k10", "k11", "k12"] and tq("k = 2 and id glob 'k0[89]'") == ["k08", "k09"]
      and tq("k = 2 and id in ('k09', 'k05', 'k03') and name != 'n3'") == ["k05", "k09"] and tq("k = 2 and id in ('zz')") == [])
check("REGEXP on another column: the 3 nearest that match (the application's regexp function)", tq("k = 3 and name regexp '[246]$'") == ["k02", "k04", "k06"])
check("k = 3 ... ORDER BY day LIMIT 2 sorts the 3 nearest; without k, the 2 first days of the whole table",
      tq("k = 3 order by day limit 2") == ["k03", "k02"] and tq("1 order by day limit 2") == ["k12", "k11"] and tq("1 order by distance limit 2") == ["k01", "k02"] and tq("k = 5 limit 2") == ["k01", "k02"])
def metric(m):
    c5 = con()
    try:
        c5.execute("create virtual table mt using kcivec(embedding float[2] distance_metric=%s)" % m); c5.execute("insert into mt(rowid, embedding) values (1, '[3,4]'), (2, '[0,6]')")
        return [round(r[0], 4) for r in c5.execute("select distance from mt where embedding match '[0,1]' and k = 2 order by rowid")]
    except sqlite3.Error: return None
    finally: c5.close()
check("distance_metric in either case; L1 and unknown names are refused (before: an L2 column without a word)",
      metric("cosine") == metric("COSINE") == metric("Cosine") == [0.2, 0.0] and metric("L2") == metric("l2") == [4.2426, 5.0] and metric("L1") is None and metric("manhattan") is None and metric("cosine2") is None and metric("hamming") is None)
check("vec_type", [c4.execute("select vec_type(%s)" % e).fetchone()[0] for e in ("vec_f32('[1]')", "vec_int8('[1]')", "vec_bit(x'ff')", "'[1,2]'", "x'00000000'")] == ["float32", "int8", "bit", "float32", "float32"] and refused(c4, "select vec_type(5)"))
check("vec_each: one row for each number; no row for NULL and for a table without rows",
      c4.execute("select rowid, value from vec_each('[1.5,2,3]')").fetchall() == [(0, 1.5), (1, 2.0), (2, 3.0)] and c4.execute("select rowid, value from vec_each(vec_int8('[1,-2,3]'))").fetchall() == [(0, 1), (1, -2), (2, 3)]
      and [r[0] for r in c4.execute("select value from vec_each(vec_bit(x'05'))")] == [1, 0, 1, 0, 0, 0, 0, 0] and c4.execute("select count(*) from vec_each(NULL)").fetchone()[0] == 0
      and c4.execute("select count(*) from tk, vec_each(tk.embedding) where tk.id = 'k01'").fetchone()[0] == 2 and c4.execute("select count(*) from tk, vec_each(tk.embedding) where tk.id = 'zz'").fetchone()[0] == 0
      and c4.execute("select sum(value) from tk, vec_each(tk.embedding)").fetchone()[0] == 78.0 and refused(c4, "select * from vec_each(5)") and refused(c4, "select * from vec_each(x'0000')"))
c4.close()
d6 = tempfile.mkdtemp(); p6 = os.path.join(d6, "g.db"); c6 = con(p6); G = rng.standard_normal((3000, 64)).astype(np.float32); GQ = rng.standard_normal((6, 64)).astype(np.float32)
c6.execute("create virtual table g using kcivec(embedding float[64] distance_metric=L2, tag integer)")
def gput(c, ids):
    c.execute("begin"); c.executemany("insert into g(rowid, embedding, tag) values (?,?,?)", [(int(i), G[i % 3000].tobytes(), int(i) % 7) for i in ids]); c.execute("commit")
def gright(c, live, cond="", keep=lambda i: True):
    ids = np.array(sorted(i for i in live if keep(i)))
    for q in GQ:
        got = c.execute("select rowid, distance from g where embedding match ? and k = 10 " + cond, (q.tobytes(),)).fetchall()
        dd = np.sqrt(((G[ids % 3000].astype(np.float64) - q) ** 2).sum(1)); o = np.argsort(dd, kind="stable")[:10]
        if len(got) != len(o) or not np.allclose([g[1] for g in got], dd[o], rtol=1e-4, atol=1e-4): return False
    return True
gsz = lambda: os.path.getsize(p6) // 1024
gput(c6, range(1, 3001)); full = gsz(); other = con(p6); ok6 = gright(other, set(range(1, 3001)))
c6.execute("begin"); c6.execute("delete from g"); c6.execute("rollback"); ok6 = ok6 and gright(c6, set(range(1, 3001))) and c6.execute("select count(*) from g_chunks").fetchone()[0] > 5
c6.execute("delete from g"); c6.execute("vacuum")
check("every row deleted, then VACUUM: the file is small again (%d KB -> %d KB); a rollback of the delete keeps all" % (full, gsz()), ok6 and gsz() < 100 and c6.execute("select count(*) from g_chunks").fetchone()[0] == 0
      and c6.execute("select count(*) from g_free").fetchone()[0] == 0 and c6.execute("select count(*) from g where embedding match ? and k = 3", (GQ[0].tobytes(),)).fetchone()[0] == 0)
gput(c6, range(1, 3001)); live = set(range(1, 3001))
check("filled again after that: every answer right, here and on a connection that was open all along", gright(c6, live) and gright(other, live) and abs(gsz() - full) < 100)
c6.execute("delete from g where rowid > 300"); live = set(range(1, 301)); c6.execute("vacuum"); part = gsz()
check("9 of 10 deleted, then VACUUM: %d KB -> %d KB, answers right (also with a condition, also on the other connection)" % (full, part),
      part < full // 3 and gright(c6, live) and gright(other, live) and gright(c6, live, "and tag = 3", lambda i: i % 7 == 3))
nxt = 5000
for rnd_ in range(12):                                       # deletes in stretches and scattered, inserts between, a commit each: places are taken again, chunks go and come
    lv = sorted(live); kill = set(lv[(rnd_ * 97) % max(1, len(lv) - 400):][:350]) | set(int(x) for x in rng.choice(lv, min(40, len(lv)), replace=False))
    c6.execute("begin"); c6.executemany("delete from g where rowid = ?", [(i,) for i in kill]); c6.execute("commit"); live -= kill
    new_ = list(range(nxt, nxt + (500 if rnd_ % 3 else 60))); nxt += 600; gput(c6, new_); live |= set(new_)
    if not (gright(c6, live) and (rnd_ % 4 or gright(other, live))): check("deletes and inserts in turn, round %d" % rnd_, False)
cnt = c6.execute("select count(*) from g").fetchone()[0]; slots = c6.execute("select count(*) from g_chunks").fetchone()[0] * (65536 // 256); fr = c6.execute("select count(*) from g_free").fetchone()[0]
c6.close(); other.close(); c6 = con(p6)
check("12 rounds of deletes and inserts: answers right all along and after opening again; every place is a row, free, or not used yet (%d rows, %d free, %d places)" % (cnt, fr, slots),
      cnt == len(live) and gright(c6, live) and gright(c6, live, "and tag in (1, 2)", lambda i: i % 7 in (1, 2)) and cnt + fr <= slots and slots - cnt - fr < 65536 // 256
      and c6.execute("select count(*) from g_free where c not in (select id from g_chunks)").fetchone()[0] == 0 and c6.execute("pragma integrity_check").fetchone()[0] == "ok")
c6.close(); shutil.rmtree(d6, ignore_errors=True)
c.close(); shutil.rmtree(d, ignore_errors=True)
print("ALL OK (%d checks, %d x %d)" % (nchk, N, D))
