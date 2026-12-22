# sqlite-kcivec

Vector search inside SQLite. A loadable extension that takes the SQL of [sqlite-vec](https://github.com/asg017/sqlite-vec), built on [KCI-Vec](https://github.com/KimYuki3/kci-vec-src).

Alpha. The file format and the SQL may still change.

```
pip install --pre sqlite-kcivec
```

```python
import sqlite3, sqlite_kcivec

db = sqlite3.connect("my.db")
db.enable_load_extension(True)
sqlite_kcivec.load(db)

db.execute("create virtual table docs using kcivec(id text primary key, embedding float[4], lang text)")
with db:
    db.execute("insert into docs(id, embedding, lang) values (?, ?, ?)",
               ("a", sqlite_kcivec.serialize_float32([1, 0, 0, 0]), "en"))
    db.execute("insert into docs(id, embedding, lang) values (?, ?, ?)", ("b", "[0.9, 0.1, 0, 0]", "ja"))

q = sqlite_kcivec.serialize_float32([1, 0, 0, 0])
print(db.execute("select id, distance from docs where embedding match ? and k = 2", (q,)).fetchall())
print(db.execute("select id from docs where embedding match ? and lang = 'ja' order by distance limit 1", (q,)).fetchall())
```

## Coming from sqlite-vec

Change two lines and keep the SQL:

```python
import sqlite_kcivec                   # was: import sqlite_vec
sqlite_kcivec.load(db, vec0=True)      # was: sqlite_vec.load(db)
```

With `vec0=True` the connection takes `using vec0(...)` as a kcivec table. The tables are kcivec tables: sqlite-vec cannot open them, and tables made by sqlite-vec are copied with one `insert ... select`. Do not load both extensions into one connection.

## What it does

- Vector columns `float[N]`, `int8[N]` and `bit[N]`, up to four in a table; L2, cosine and Hamming distance.
- `where embedding match ? and k = 10`, or `order by distance limit 10`.
- Other columns in the same table, with conditions (`=`, `<`, `in`, `like`, `is null`, ...) applied before the search: the k nearest among the rows that pass.
- An integer or text primary key, `rowid in (...)`, joins, `insert or replace`, transactions and rollback.
- The search is exact by default. An approximate search is one command away: `insert into docs(docs) values ('build-graph')`.
- `kcivec_search('table', 'column', ?, 10)` searches the vectors of an ordinary table, with no virtual table.
- Everything lives in the database file. An index saved next to it (`'save-index'`) is optional.
- `'forget=on'`: a deleted row leaves nothing behind. `select kcivec_key(?)`: the saved index file is encrypted and checked for changes.
- The functions `vec_f32`, `vec_int8`, `vec_bit`, `vec_length`, `vec_to_json`, `vec_normalize`, `vec_slice`, `vec_add`, `vec_sub`, `vec_quantize_int8`, `vec_quantize_binary`, `vec_distance_l2`, `vec_distance_cosine`, `vec_distance_l1`, `vec_distance_hamming`.

## Systems

Wheels carry the compiled extension for Windows (x64), macOS 11 or later (Apple silicon and Intel) and Linux with glibc 2.28 or later (x86-64 and ARM64). The x86-64 builds need a processor with AVX2.

Python's `sqlite3` must be able to load extensions (`enable_load_extension`). On macOS the Python that comes with the system cannot; the Python of Homebrew can.

## Links

- Source, the full description and the tests: https://github.com/KimYuki3/kci-vec-src/tree/main/integrations/sqlite
- License: MIT
