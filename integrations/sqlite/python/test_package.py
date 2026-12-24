# Run with a Python that has only the wheel installed (not from this folder): the two-line change from sqlite_vec.
import sqlite3, sqlite_kcivec as kcivec
db = sqlite3.connect(":memory:"); db.enable_load_extension(True); kcivec.load(db); db.enable_load_extension(False)
db.execute("create virtual table docs using kcivec(id text primary key, embedding float[4], lang text)")
rows = [("a", [1, 0, 0, 0], "en"), ("b", [0, 1, 0, 0], "ja"), ("c", [0.9, 0.1, 0, 0], "ja")]
with db: db.executemany("insert into docs(id, embedding, lang) values (?,?,?)", ((i, kcivec.serialize_float32(v), l) for i, v, l in rows))
q = kcivec.serialize_float32([1, 0, 0, 0])
r1 = db.execute("select id, distance from docs where embedding match ? and k = 2", (q,)).fetchall()
r2 = db.execute("select id from docs where embedding match ? and lang = 'ja' order by distance limit 1", (q,)).fetchall()
r3 = db.execute("select vec_length(embedding), vec_to_json(embedding), round(vec_distance_l2(embedding, ?), 4), round(vec_distance_cosine(embedding, '[1,0,0,0]'), 4) from docs where id = 'b'", (q,)).fetchall()
r4 = db.execute("select vec_to_json(vec_normalize('[3, 4]')), vec_length(vec_f32('[1,2,3]'))").fetchall()
print(db.execute("select kcivec_version()").fetchone()[0], kcivec.__file__)
assert "site-packages" in kcivec.__file__, "this test is for the installed wheel: run it from another folder"
assert [x[0] for x in r1] == ["a", "c"] and r1[0][1] == 0.0, r1
assert r2 == [("c",)], r2
assert r3 == [(4, "[0.000000,1.000000,0.000000,0.000000]", 1.4142, 1.0)], r3
assert r4 == [("[0.600000,0.800000]", 3)], r4
for bad in ("select vec_distance_l2('[1,2]', '[1,2,3]')", "select vec_f32('hello')", "select vec_length(x'0102')"):
    try: db.execute(bad).fetchall(); raise SystemExit("not refused: " + bad)
    except sqlite3.OperationalError: pass
d2 = sqlite3.connect(":memory:"); d2.enable_load_extension(True); kcivec.load(d2, vec0=True)
d2.execute("create virtual table v using vec0(id integer primary key, owner integer partition key, embedding float[2])")
d2.execute("insert into v values (1, 7, '[1,0]'), (2, 8, '[0,1]')")
assert d2.execute("select id, owner from v where embedding match '[1,0]' and k = 1 and owner = 7").fetchall() == [(1, 7)]
# The five Python modules are in the wheel; the shared table works with nothing else installed
import importlib.util, os
for m in ("_docs", "langchain", "llamaindex", "photos", "videos"):
    assert importlib.util.find_spec("sqlite_kcivec." + m) is not None, "not in the wheel: " + m
assert kcivec.__version__ == db.execute("select kcivec_version()").fetchone()[0].split()[0], kcivec.__version__
from sqlite_kcivec._docs import DocTable, connect
assert callable(connect) and hasattr(DocTable, "__init__")
print("PACKAGE OK")
