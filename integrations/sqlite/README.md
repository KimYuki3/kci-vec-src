# sqlite-kcivec

Vector search inside SQLite. A loadable extension built on [KCI-Vec](../../README.md) that takes the SQL of [sqlite-vec](https://github.com/asg017/sqlite-vec).

Alpha (0.1.0a5). The file format and the SQL may still change.

[日本語](README_ja.md)

```
pip install --pre sqlite-kcivec        # Python
npm install sqlite-kcivec@alpha        # Node.js
```

## Next to sqlite-vec

The same SQL, run on sqlite-vec and on sqlite-kcivec.

**Cases from sqlite-vec's GitHub issues.** Of 78 cases, in 32 sqlite-vec 0.1.9 refused the SQL or gave a different answer. All 32 work here; 29 of them are unchanged in 0.1.10-alpha.4. The other cases showed no difference, except one (a column with L1 distance, see [Not there](#not-there)); one could not be run.

![32 cases that did not work in sqlite-vec](img/what_works_en.png)

**Time and size.** 100,000 rows of 768 dimensions (Nomic embeddings), the 10 nearest, L2.

![Time to find the 10 nearest](img/query_time_en.png)

| | sqlite-vec 0.1.9 | sqlite-vec 0.1.10-alpha.4 | sqlite-kcivec |
|---|---|---|---|
| Exact search, a query | 112 ms | 72.1 ms | 8.05 ms |
| With the approximate index (`build-graph-small`) | – | not measured | 0.97 ms |
| Inserting the 100,000 rows | 6.5 s | 7.2 s | 0.78 s |
| The database file | 311 MB | 311 MB | 313 MB (78.5 MB with an `int8` column) |
| Memory of the searching process | 37 MB | 32 MB | 111 MB |

![Time to insert 100,000 rows](img/insert_time_en.png)

- Ryzen 7 8845HS, WSL2, SQLite 3.45.1. Query times are the median of three alternating rounds; inserting was timed once.
- The default search is exact: the answers are the ones reading every row gives. The approximate index gave the true 10 on all 30 queries of this run.
- sqlite-kcivec uses more memory than sqlite-vec ([Memory](#memory)). The first two searches after a table changes read the whole table (about 0.1 s each here).
- The approximate indexes of sqlite-vec 0.1.10-alpha.4 were not measured in this run.

## Try it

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

Node.js (better-sqlite3, `node:sqlite` with `allowExtension: true`, or `bun:sqlite`):

```js
const kcivec = require('sqlite-kcivec');
kcivec.load(db);
db.exec('create virtual table docs using kcivec(embedding float[384])');
```

Any other program that can load a SQLite extension can load the library itself (`kcivec.so`, `kcivec.dylib`, `kcivec.dll`): `select load_extension('./kcivec')`.

## Coming from sqlite-vec

To keep the SQL as it is, change the two lines that load the extension. On that connection `using vec0(...)` makes a kcivec table.

```python
import sqlite_kcivec                   # was: import sqlite_vec
sqlite_kcivec.load(db, vec0=True)      # was: sqlite_vec.load(db)      Node: kcivec.load(db, { vec0: true })     SQL: select kcivec_as_vec0()
```

- Not together with sqlite-vec on one connection (it is refused).
- The tables are kcivec tables. sqlite-vec cannot open them, and kcivec cannot open a table made by sqlite-vec; copy it with the statement below.
- Of 64 statements written the way sqlite-vec's documentation writes them, 62 give the same result in both (`compat_vec0.py`). The other two are an UPDATE of a `partition key` column and the SELECT after it: sqlite-vec refuses the UPDATE, kcivec does it.
- `partition key` and `chunk_size=` are accepted and have no effect (the column works as an ordinary column).

A `vec0` table that already exists is copied with one statement, with both extensions loaded and without `vec0=True`:

```sql
create virtual table docs2 using kcivec(embedding float[768]);
insert into docs2(rowid, embedding) select rowid, embedding from docs;
```

## What you can write

**Tables**

- One to four vector columns: `name float[N]`, `name int8[N]`, `name bit[N]` (N a multiple of 8). A length of 20,000 works (the cap in sqlite-vec is 8,192). Each has its own kind, length and distance, and they can stand anywhere among the other columns.
- Before them, optionally, `id integer primary key` or `id text primary key`.
- Up to 16 other columns (`text`, `integer`, `float`, ...).
- Distance: L2 by default; `float[N] distance_metric=cosine` for cosine distance; Hamming distance for `bit[N]`.

**Searches**

- `where embedding match ? and k = 10`, or `where embedding match ? order by distance limit 10`.
- In a table with several vector columns, the column to search is the one left of `match`.
- Conditions on the other columns (`=`, `<`, `in`, `like`, `glob`, `regexp`, `is null`, `is ?`, `is not ?`, ...) and `rowid in (...)` are applied before the search: the result is the k nearest among the rows that pass.
- Joins with other tables, `offset`. After `k = 10`, `order by another_column limit 5` sorts the 10 nearest by that column and returns 5.
- The search is exact by default.

**Writes**

- `insert`, `update`, `delete`, `insert or replace`, `insert or ignore`, transactions, savepoints and rollback.
- A vector is given as a float32 blob, as text `'[0.1, 0.2, ...]'`, or through `vec_f32(?)`, `vec_int8(?)`, `vec_bit(?)`.
- `alter table ... rename to`, `drop table`.
- The place of a deleted row is used by later inserts. Space that is freed in bulk goes back to the database, and `vacuum` makes the file smaller.

**Functions**

`vec_f32`, `vec_int8`, `vec_bit`, `vec_length`, `vec_to_json`, `vec_normalize`, `vec_slice`, `vec_type`, `vec_each`, `vec_add`, `vec_sub`, `vec_quantize_int8`, `vec_quantize_binary`, `vec_distance_l2`, `vec_distance_cosine`, `vec_distance_l1`, `vec_distance_hamming`, `vec_version`, `kcivec_version`.

**Commands**

A command is an insert into the column that has the table's name.

| Command | What it does |
|---|---|
| `insert into docs(docs) values ('save-index')` | Saves the index in a file next to the database, so that the first search after opening does not have to read the table. The file is optional: the database alone is always enough. |
| `'check-index'` | Checks the saved index against the table. |
| `'build-graph'` | Builds an index for approximate search and saves it. `'ef=128'` sets how wide it searches. |
| `'build-graph-small'` | The same with a smaller file. |
| `'drop-index'` | Removes the saved index; searches are exact again. |
| `'forget=on'`, `'forget=off'` | Deleted rows leave nothing behind ([Deleting for good](#deleting-for-good)). |
| `select kcivec_key(?)` | A key for this connection's saved index files ([Encryption](#encryption)). |
| `'max-memory=1024'` | The most memory (MB) this table's index may take; `0` for no limit. |

## Deleting for good

A `DELETE` writes zeros over the row's vector in the table. The row can still be found in two places: a saved index file made while the row was there, and the pages of the database, where SQLite leaves the old bytes of the row's other columns and may leave an older copy of the row, its vector included. `'forget=on'` closes both:

```sql
create virtual table docs using kcivec(id text primary key, embedding float[768], note text);
insert into docs(docs) values ('forget=on');      -- once, before the rows; kept in the database
...
delete from docs where id = 'a';                  -- after COMMIT nothing of the row is in the database file or next to it
```

- Every connection that writes to the table turns on SQLite's `secure_delete` for the database, so the row's other columns and its key are overwritten too.
- A commit that deleted a row or replaced a vector removes the saved index; searches are exact until `'save-index'` or `'build-graph'` is given again. Inserts leave it in place.
- In WAL mode the old pages are gone after `pragma wal_checkpoint(truncate)`.
- Turned on for a table that already has rows: run `VACUUM` once, since SQLite may have left copies of earlier rows in its pages.
- This covers the files this database writes. Backups, copies made earlier and what the disk keeps of removed files are outside it.

## Encryption

The vectors and the other columns are in the database file, so what encrypts the database encrypts them: sqlite-kcivec loads into SQLCipher like any extension. What is not in the database file is a saved index (`'save-index'`, `'build-graph'`): it is a file next to the database. Give the connection a key and that file is encrypted too:

```python
db.execute("select kcivec_key(?)", (passphrase,))           # for this connection; kept in memory only
db.execute("insert into docs(docs) values ('build-graph')")   # the index file is written encrypted
```

- The file is written with AES-256-CTR and an AES-256-CMAC tag over the whole file; the key comes from what you give by PBKDF2-HMAC-SHA256.
- A connection with the key reads the file into its own memory (it is not shared between processes, and `max-memory` does not hold it back). A file that was changed, even by one bit, is refused: the search then reads the table, and `'check-index'` reports it.
- A connection without the key, or with another one, searches the table exactly. It cannot save a plain index over an encrypted one; `'drop-index'` ends that.
- Without SQLCipher (or another encrypting SQLite) the database file itself stays plain: `kcivec_key` covers the index file only.

## Memory

By default a table's index in memory is limited to 256 MB (rows x length x 5 bytes). A larger table is answered from the table itself, and the answer is the same. Change the limit per table with `'max-memory=N'`, or the default with the environment variable `KCIVEC_MEMORY` (MB, 0 for no limit). A saved index is used whatever the limit.

## Searching an ordinary table

If the vectors are already in a column of an ordinary table, they can be searched where they are. Nothing is added to the database.

```sql
-- given docs(id INTEGER PRIMARY KEY, title TEXT, embedding BLOB)
SELECT d.title, s.distance
FROM kcivec_search('docs', 'embedding', ?, 10) AS s
JOIN docs AS d ON d.rowid = s.rowid
ORDER BY s.distance;

SELECT rowid, distance FROM kcivec_search('docs', 'embedding', ?, 10, 'cosine');   -- L2 by default
```

- The arguments are the table, the column, the query vector and the number of rows; then, optionally, the distance (`'l2'` or `'cosine'`) and a list of rowids.
- The column holds float32 blobs, int8 blobs, or text `'[0.1, 0.2, ...]'`. Rows with NULL are skipped. Vectors of different lengths are an error.
- The answer is exact. Among rows at the same distance, the smaller rowid comes first.
- `select kcivec_search_memory(1024)` sets the memory limit of these searches for the connection (MB; `-1` no limit, `0` never keep an index). `select kcivec_search_stats()` reports what the searches did.

With a list of rowids as the sixth argument, the result is the k nearest among those rows:

```sql
SELECT rowid, distance
FROM kcivec_search('docs', 'embedding', ?, 10, 'l2',
                   (SELECT json_group_array(id) FROM docs WHERE lang = 'ja' AND year >= 2020));
```

For a table that is written to between searches, one call keeps the searches from reading the whole table again:

```sql
SELECT kcivec_follow('docs', 'embedding');      -- adds a small table docs_embedding_kcivec_log and three triggers
SELECT kcivec_unfollow('docs', 'embedding');    -- removes them
```

The triggers are plain SQL, so connections that write to `docs` do not need the extension.

## Documents, photos and videos from Python

Five modules come with the Python package (from 0.1.0a3; the source is in [`python/sqlite_kcivec/`](python/sqlite_kcivec)). Each keeps everything in one SQLite file on your machine. What a module needs is installed with an extra: `pip install --pre "sqlite-kcivec[langchain]"`, `[llamaindex]`, `[photos]` or `[videos]`.

| Module | What it is |
|---|---|
| `sqlite_kcivec.langchain` | A LangChain vector store, `SQLiteKcivec`. It takes the arguments of `SQLiteVec` in the same order. |
| `sqlite_kcivec.llamaindex` | A LlamaIndex vector store, `SQLiteKcivecVectorStore`. |
| `sqlite_kcivec.photos` | `PhotoIndex`: search a folder of photos by words or by another photo. |
| `sqlite_kcivec.videos` | `VideoIndex`: find scenes by words or by a picture, and tell whether a video is one you already have. |

Both stores filter on metadata before the search, so the answer is the k nearest among the texts that pass. `forget=True` leaves nothing of a deleted text in any file, and `key="..."` encrypts the saved index file.

### LangChain

Listed in the [LangChain docs](https://docs.langchain.com/oss/python/integrations/vectorstores) as `SQLiteKcivec`.

`pip install --pre "sqlite-kcivec[langchain]"`. `embedding` is any LangChain `Embeddings` object.

```python
from sqlite_kcivec.langchain import SQLiteKcivec

store = SQLiteKcivec.from_texts(["red apples", "green tea"], embedding,          # texts, metadata and vectors go into my.db
                                metadatas=[{"kind": "fruit"}, {"kind": "drink"}], ids=["a", "b"],
                                table="docs", db_file="my.db")
store.similarity_search("something to drink", k=1)
store.similarity_search("apples", k=3, filter={"kind": "fruit"})
store.delete(["a"])
retriever = store.as_retriever(search_kwargs={"k": 4})
```

`similarity_search_with_score`, `similarity_search_by_vector`, `max_marginal_relevance_search`, `get_by_ids` and the async methods are there too. The store passes LangChain's standard tests for vector stores (`langchain-tests`, 25 tests; [`python/test_langchain_standard.py`](python/test_langchain_standard.py)).

### Photos and videos

```python
from sqlite_kcivec.photos import PhotoIndex
px = PhotoIndex("photos.db")
px.add_folder("C:/Users/me/Pictures")          # again later: only new and changed files are read
for path, score in px.search("a dog on the beach", k=10): print(score, path)

from sqlite_kcivec.videos import VideoIndex
vx = VideoIndex("videos.db")
vx.add_folder("C:/Users/me/Videos")            # one picture a second is looked at
for path, seconds, score in vx.search("a dog running on the beach", k=5): print(path, seconds, score)
for m in vx.same("C:/Downloads/clip.mp4"):     # looks at the first minute of clip.mp4
    if m["same"]: print(m["video"], m["offset"], m["speed"])
```

Photos and videos need `pip install sentence-transformers pillow av`. The model is fetched at the first use and then runs offline. Words in Japanese and other languages work. The photos and videos themselves are not copied, and sound is not looked at.

`same()` answers which known video a file is, where in it the file begins, and at what speed it plays. Measured with one minute looked at:

| Asked | Result |
|---|---|
| 510 changed copies of 51 live-action clips of 90 s (half size and low quality, a caption and a logo, cropped, tilted and blurred, black bars, brighter, the start cut, another video put before, mirrored, 1.25 times faster) | 509 known |
| 170 changed copies of 17 animation clips | 170 known |
| Copies played 1.5 times and 0.8 times as fast (51 each) | 51 and 51 known, the speed told |
| One minute cut from the middle of 11 long videos (10 to 30 minutes), as it is and changed 4 ways, 255 in all | 253 known at the right place (within 2 s) |
| Clips and stretches of the same sources that were not in the index (51, 15 and 36) | 0 called the same |

Look at 30 seconds or more: with 20 seconds, 5 of the 51 clips that were not in the index passed as known. A judgement takes about 0.2 s with 12,000 pictures in the index, without the time to read the video.

The tests are `python/test_frameworks.py`, `python/test_photos.py` and `python/test_videos.py`; they pass on Windows 11 (x64), macOS 15 (Apple silicon) and Linux (x86-64).

## Not there

- More than four vector columns in a table.
- A column with L1 distance (`distance_metric=l1`). The function `vec_distance_l1` is there.
- `indexed by rescore(...)` and `diskann(...)`.
- Phones and browsers.

## Without SQLite

sqlite-kcivec is built on [KCI-Vec](../../README.md), a vector index in one C file with no dependencies. The index can be used directly, without SQLite: from Python (`pip install kci-vec`), from Node.js (`npm install kci-vec`) or from C. Its README has the details.

## Systems

The packages carry the compiled extension for Windows (x64), macOS 11 or later (Apple silicon and Intel) and Linux with glibc 2.28 or later (x86-64 and ARM64). The x86-64 builds need a processor with AVX2.

Python's `sqlite3` must be able to load extensions (`enable_load_extension`). On macOS the Python that comes with the system cannot; the Python of Homebrew can.

## Building and testing

```sh
# Linux (x86-64). Add the folder of sqlite3ext.h with -I if it is not a system header.
gcc -O2 -march=x86-64-v3 -maes -fPIC -shared -I../.. kcivec_sqlite.c ../../kci_vec.c -lpthread -lm -o kcivec.so
for t in test_kcivec_sqlite.py test_kcivec_sqlite2.py test_kcivec_sqlite3.py test_kcivec_sqlite4.py test_kcivec_sqlite5.py test_kcivec_sqlite6.py test_kcivec_sqlite7.py; do python $t; done

# macOS: the sqlite3ext.h of the SDK does not allow loadable extensions; use the one of Homebrew's SQLite or of sqlite.org
cc -O2 -mcpu=apple-m1 -fPIC -dynamiclib -I../.. -I/opt/homebrew/opt/sqlite/include kcivec_sqlite.c ../../kci_vec.c -lpthread -lm -o kcivec.dylib

# Windows (MinGW-w64)
gcc -O2 -march=x86-64-v3 -maes -shared -static -static-libgcc -I../.. kcivec_sqlite.c ../../kci_vec.c -o kcivec.dll
```

The tests need Python with NumPy. `compat_vec0.py` also needs the `sqlite-vec` package.

License: MIT.
