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

## Documents, photos and videos

Five modules come with the package. Each keeps everything in one SQLite file on your machine.

| Module | Install | What it is |
|---|---|---|
| `sqlite_kcivec.langchain` | `pip install --pre "sqlite-kcivec[langchain]"` | `SQLiteKcivec`, a LangChain vector store. Takes its arguments in the order of `SQLiteVec`. |
| `sqlite_kcivec.llamaindex` | `pip install --pre "sqlite-kcivec[llamaindex]"` | `SQLiteKcivecVectorStore`, a LlamaIndex vector store. |
| `sqlite_kcivec.photos` | `pip install --pre "sqlite-kcivec[photos]"` | `PhotoIndex`: find the photos of a folder by words or by another photo. |
| `sqlite_kcivec.videos` | `pip install --pre "sqlite-kcivec[videos]"` | `VideoIndex`: find a scene by words or by a photo, and tell whether a file is a video you already have. |

```python
from sqlite_kcivec.photos import PhotoIndex
px = PhotoIndex("photos.db")
px.add_folder("/home/me/Pictures")             # later runs read only new and changed files
for path, score in px.search("a dog on the beach", k=10): print(score, path)

from sqlite_kcivec.videos import VideoIndex
vx = VideoIndex("videos.db")
vx.add_folder("/home/me/Videos")
for path, seconds, score in vx.search("a dog running on the beach", k=5): print(path, seconds, score)
for m in vx.same("/home/me/Downloads/clip.mp4"):   # looks at the first minute of clip.mp4
    if m["same"]: print(m["video"], m["offset"], m["speed"])
```

The two stores apply metadata filters before the search. `forget=True` leaves nothing of a deleted text in the files; `key="..."` encrypts the saved index file. For photos and videos the model is fetched on first use and then runs offline; words in Japanese and other languages work. Sound is not looked at. With `same()`, look at 30 seconds or more. The measured results are in the [full description](https://github.com/KimYuki3/kci-vec-src/tree/main/integrations/sqlite#documents-photos-and-videos-from-python).

## Systems

Wheels carry the compiled extension for Windows (x64), macOS 11 or later (Apple silicon and Intel) and Linux with glibc 2.28 or later (x86-64 and ARM64). The x86-64 builds need a processor with AVX2.

Python's `sqlite3` must be able to load extensions (`enable_load_extension`). On macOS the Python that comes with the system cannot; the Python of Homebrew can.

## Links

- Source, the full description and the tests: https://github.com/KimYuki3/kci-vec-src/tree/main/integrations/sqlite
- License: MIT
