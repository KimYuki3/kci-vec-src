# Using KCI-Vec (API guide)

Version 0.2.15 (2026-11-23). 日本語: [API_ja.md](API_ja.md)

How to use KCI-Vec from Python and from C: what each function does, which settings to start from, and the rules to keep.
If you are new, read [the first ten minutes](quickstart_text.md) first.

```sh
pip install kci-vec          # Linux x86-64 and arm64, Windows x86-64, macOS. Python 3.10 or later
```

To build from source, run `pip install .` in `clients/python` of this repository (needs gcc or clang).
From C, add the single file `kci_vec.c` and its headers (`kci_vec.h`, `kci_crypt.h`) to your program. There are no dependencies.

There are two ways to use it.

| | What you use | When it fits |
|---|---|---|
| **Hand over plain text** | `kci_vec.text.TextIndex` | You want to put texts in and search with a question, and leave vectors and models to the library |
| **Bring your own vectors** | `kci_vec.KciVec` | You make the embeddings yourself, handle things other than text (images), or want the fine settings |

Contents: [1. Plain text](#1-plain-text-textindex) · [2. Your own vectors](#2-your-own-vectors-kcivec) ·
[3. KciVec reference](#3-kcivec-reference) · [4. Combining with word search](#4-combining-with-word-search) ·
[5. Settings to start from](#5-settings-to-start-from) · [6. Rules](#6-rules) · [7. C API](#7-c-api) · [8. PostgreSQL](#8-postgresql)

---

Using an AI coding assistant? `kci-vec guide` prints one page written for it: which class for which case, a recipe
for each, and what goes wrong (the same page is `llms.txt` at the top of the repository).

## 1. Plain text (TextIndex)

You hand over texts; they are indexed inside. The index has a side that searches by meaning and a
side that searches by words, and returns the merged result.

The word side alone needs nothing else installed. It searches by the words of the texts. Words are matched as written: `robot` does not find a text that only says `robots`. Searching by meaning as well (below) does.

```python
from kci_vec.text import TextIndex

words = TextIndex("en", mode="sparse", sparse="bm25")   # no language model: pip install kci-vec is enough
words.add(["If you forget your password, call the IT desk on extension 1234.", "Expense reports close at month end."])
print(words.search("forgot my password", k=1)[0].text)
```

To search by meaning as well (finding texts that are worded differently), running the language model also needs:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```

### Without writing code (the command line)

```sh
kci-vec add my_index notes/ report.txt       # put files or whole folders in (again later for new or changed files)
kci-vec search my_index "paid leave days"    # the best matching files, with the part that matched
kci-vec info my_index --files
kci-vec delete my_index notes/old.txt
```

- The same as `python -m kci_vec ...`. The index is a folder; nothing leaves the machine.
- Files are found by their words (nothing to download). Each answer shows how much of the question's words it holds; when even the best holds little, the command says so. `add --meaning`, given when the index is made, also searches by meaning (needs torch and transformers).
- Text files in UTF-8 or Shift_JIS, Word (`.docx`), PowerPoint (`.pptx`) and Excel (`.xlsx`) files are read; PDF files when `pypdf` is installed (`pip install pypdf`). Other files are skipped and named. A file added again replaces its earlier text; a file that has not changed is not read again (`--again` reads it anyway). When a folder is added again, files that were moved, renamed or deleted since leave the index (`--keep` keeps them).
- Every file carries the fields `path`, `name`, `ext`, `modified` (the day, `"2026-12-04"`) and `size`: `--where ext=.md`, `--where "modified>=2026-01-01"` (`=` `!=` `>` `>=` `<` `<=`; several `--where` must all hold). A whole condition may be given as JSON: `--where '{"ext": {"$in": [".md", ".txt"]}}'`.
- `--ask-key` asks for a passphrase and encrypts the index (or set the environment variable `KCI_VEC_KEY`). `--json` gives the answers as JSON. The language of a new index (`ja` or `en`: where long files are cut, and the models of `--meaning`) is taken from the files; `--lang` chooses it (up to 0.2.29 it was `ja` unless `--lang en` was given). Steps: [quickstart_cli.md](quickstart_cli.md).

### Put texts in and search

```python
from kci_vec.text import TextIndex

ix = TextIndex("en", sparse="bm25")          # "en" or "ja". The very first run fetches the language model
ix.add([
    "Paid leave: 10 days are granted after six months of service. Apply three business days ahead.",
    "Expense reports close at the end of the month. Hand the original receipts to general affairs.",
    "Meeting rooms are booked in the company calendar, for up to two hours at a time.",
])                                           # numbered 0, 1, 2 ...; pass ids=[...] for your own numbers

for hit in ix.search("how many days of paid leave do I get?", k=2):
    print(hit.id, round(hit.score, 3), hit.text)
```

`search` returns a list of `Hit`, best first.

| Field | Meaning |
|---|---|
| `id` | the text's number |
| `score` | the merged score (larger is better) |
| `text` | the part that matched |
| `dense_rank`, `sparse_rank` | its rank on the meaning side and on the word side (`None` if that side did not find it) |
| `span` | for a long text cut into parts: where the matched part is (start, end) |

### Fields beside the texts (genre, year, owner ...)

```python
from kci_vec.text import TextIndex

lib = TextIndex("en", mode="sparse", sparse="bm25")
lib.add(["A robot learns to paint.", "A detective loses her memory.", "Robots take over a space station."],
        fields=[{"genre": "scifi", "year": 2004, "tags": ["robot"]},
                {"genre": "crime", "year": 2011},
                {"genre": "scifi", "year": 2019, "tags": ["robot", "space"]}])

for hit in lib.search("robots in space", k=3, where={"genre": "scifi", "year": {"$gte": 2010}}):
    print(hit.id, hit.text, hit.fields)
```

- `fields`: one dict per text (or `None`). Values are strings, numbers, `True` / `False`, or a list of those.
- `where`: only texts whose fields pass are answered. `{"genre": "scifi"}` asks for a value; comparisons go inside the field: `$eq` `$ne` `$gt` `$gte` `$lt` `$lte` `$in` `$nin` `$contains` `$exists`. `$and`, `$or`, `$not` combine conditions. A list field matches when one of its items does.
- A field name that no text has raises `ValueError` (a mistyped name would otherwise answer nothing).
- `lib.set_fields(id, {...})` changes the fields of a text; nothing is built again. `save` keeps them (encrypted when a key is given).
- With your own vectors (`KciVec`): keep `{id: fields}` yourself and pass `filter=kci_vec.where.ids(fields_by_id, condition)`.

### How many texts are alike (every one above a line)

```python
hits = ix.search_within("my laptop password does not work", score=0.85)   # every text at least this alike, none missed
print(len(hits))                                     # how many past cases were like this one

hits = ix.search_within("my laptop password does not work", score="auto")  # the line is chosen from the scores
line, right, total = ix.choose_line(alike=[("password reset", 12), ("cannot log in", 40)],
                                    unlike=[("password reset", 7), ("cannot log in", 3)])
hits = ix.search_within("my laptop password does not work", score="auto", min_score=line)   # [] when nothing is alike
```

- `search(k=...)` returns k texts whatever they are; `search_within` returns as many as are alike: 0, 3 or 2,000.
- The score that means "alike" depends on the model and on your texts. Look at the scores of a few pairs you know, or let
  `choose_line` find it from your examples (ordinary ones, as they come, not only the hardest). Among the unlike pairs,
  include the top answer of a question that has nothing alike: that tells it how high "nothing alike" reaches.
- `score` is always given: a number, or `"auto"` (the line where the scores drop the most). `"auto"` always returns
  something; with `min_score=` (your own line) it answers "nothing alike" (`[]`) when even the nearest is below it.
- It counts texts alike in meaning (the same question asked again, the same kind of case). It does not tell the texts
  that hold the answer to a question from texts on the same topic that do not.
- It uses the meaning side, also in a hybrid index; `hit.score` is the meaning side's score.
- To combine two questions (A and B, A or B, A but not B), take the sets of ids of two answers.

### Add, delete, save

```python
new_id = ix.add(["Remote work is allowed up to two days a week. Apply by the day before."])[0]   # returns the numbers given
ix.delete(1)                                 # remove text 1; True if it was there

ix.save("my_index", key="a passphrase")      # into a folder. With key, the index and the texts are encrypted
ix2 = TextIndex.load("my_index", key="a passphrase")   # a wrong passphrase raises RuntimeError
print(len(ix2), ix2.search("how many days of remote work?", k=1)[0].text)
```

- Without `key` the texts are written to `texts.json` as they are.
- To change a text, add it again under its number with `replace=True`: `ix.add(["the new text"], ids=[2], replace=True)`.
- The ids may be strings instead of numbers (a file name, a document number): `ix.add(texts, ids=["V27N04-02", "notes/a.txt"])`. Then every id of that index is a string: in the answers (`hit.id`), in `delete`, `set_fields` and `filter=`. One index uses strings or numbers, not both.

### Main arguments of `TextIndex(lang="ja", mode="hybrid", ...)`

| Argument | Meaning |
|---|---|
| `lang` | `"ja"` or `"en"`: which built-in models to use |
| `mode` | `"hybrid"` (meaning and words, the default), `"dense"` (meaning only), `"sparse"` (words only) |
| `sparse="bm25"` | the word side counts character sequences instead of running a language model. Lighter, and one model fewer to fetch |
| `dense=`, `sparse=` | your own functions instead of the built-in models (with a `sparse=` function also give `sparse_dim=`) |
| `dense="vectors"` | you hand over the vectors yourself (`add(vectors=)`, `search(vector=)`), see "Your own vectors, with ids, texts and fields" |
| `w_dense` | the meaning side's weight in the merge (0..1). Default: the preset for the language |
| `chunk`, `overlap` | texts longer than this many characters are indexed in parts; `overlap` is how many characters neighbouring parts share. `chunk=0`: never cut |
| `sparse_blocks=True` | from 50,000 texts on, the word side searches by blocks: on some data faster, but it can miss texts (60,000 texts: 14 of 300 questions lost texts of the true top 10). Default `False`: the word side is exact at any size (before 0.2.28 the blocks were the default from 50,000 texts) |
| `dedup=True` | for data where the same text repeats (boilerplate, empty fields): keep each one once |
| `keep_text=False` | do not keep the texts in the index (it returns numbers only; you keep the texts) |
| `device` | where the models run. Default: CPU |
| `verbose=False` | no progress messages |

### TextIndex functions

| Function | |
|---|---|
| `add(texts, ids=None, batch=256, fields=None, replace=False)` | add texts; returns the numbers given. `fields`: see above. `replace=True`: a number that is already there gets the new text |
| `set_fields(id, fields)` | replace the fields of one text |
| `ids()` | the ids of all texts |
| `get(id)` | one text by its id: `(text, fields)` |
| `delete(id)` | remove one; `True` if it was there. Its vector and word weights stay, marked, in what `save` writes |
| `forget(ids)` | remove one or a list for good: after the next `save` nothing of them is in the folder. Returns how many were there. Without ids it cleans up after earlier `delete` calls. Folders saved before still hold the texts |
| `build()` | make the index searchable. `search` calls it by itself the first time; call it yourself only to choose when the waiting happens |
| `search(query, k=5, filter=None, where=None, rerank=None, select=None, ...)` | as above. `filter`: the set of numbers that may be returned, or a function number -> bool. `where`: a condition on the fields |
| `search_within(query, score, filter=None, where=None, limit=None, band=0.1, min_score=None)` | (0.2.37) every text at least as alike as `score`, best first, none missed. `score="auto"` chooses the line from the scores. See above |
| `choose_line(alike, unlike)` | (0.2.37) the `score` for `search_within` that best parts your examples, pairs `(question, id)`. Returns `(line, right, total)` |
| `candidates(query, depth_dense=50, depth_sparse=100, filter=None)` | what each side found, unmerged, for a re-ranker of your own |
| `tune(questions, answers, k=10)` | given about 50 questions whose right answers you know, fits the meaning side's weight to your texts. Returns `(weight, table)` |
| `save(path, key=None)` / `TextIndex.load(path, key=None, ...)` | as above |
| `len(ix)` | how many texts are in it |

`search(rerank=...)` takes a function `(question, [texts]) -> one score per text` (a re-ranking model of your own).
`search(select=...)` takes a function `(question, [texts]) -> the positions of the useful texts`. Neither is used unless given.

---

### From LangChain

```py
from kci_vec.langchain import KciVecStore        # needs: pip install langchain-core

store = KciVecStore.from_texts(["red apples", "green tea"], embedding,
                               metadatas=[{"kind": "fruit"}, {"kind": "drink"}])
store.similarity_search("something to drink", k=1)                  # [Document(...)]
store.similarity_search("apples", k=3, filter={"kind": "fruit"})    # a condition on the metadata
retriever = store.as_retriever(search_kwargs={"k": 4})
store.similarity_search_by_vector(vector, k=3)                      # the question as a vector of your own
store.max_marginal_relevance_search("apples", k=3, fetch_k=20)      # 3 of the 20 nearest that are not all alike
store.add_embeddings([("black coffee", vector)], ids=["c"])         # a vector you already have (the embedding is not called)
store.save_local("my_store", key="a passphrase")                    # texts, metadata and ids are encrypted
store = KciVecStore.load_local("my_store", embedding, key="a passphrase")
```

- `embedding`: any LangChain Embeddings object. Everything stays in this process.
- A text added under an id that is already there replaces the old one. Ids are strings; one is made when none is given.
- `filter`: a dict is a condition as in "Fields beside the texts" (`{"page": {"$gte": 3}}`); a function gets the metadata of a text and answers True / False.
- Metadata values: strings, numbers, True / False, None, or a list of those. Scores are cosines: larger = nearer.
- `max_marginal_relevance_search` (also `as_retriever(search_type="mmr")`) gives the `fetch_k` nearest texts to your embedding once more for every question, to compare them with each other.

### From LlamaIndex

```py
from llama_index.core import VectorStoreIndex, StorageContext
from kci_vec.llamaindex import KciVecVectorStore     # needs: pip install llama-index-core

store = KciVecVectorStore(key="a passphrase")        # without key=: saved as it is
index = VectorStoreIndex.from_documents(documents, storage_context=StorageContext.from_defaults(vector_store=store),
                                        embed_model=embed_model)
index.as_retriever(similarity_top_k=3).retrieve("something to drink")
store.persist("my_store")                            # a folder; texts, metadata and ids are encrypted
store = KciVecVectorStore.from_persist_path("my_store", key="a passphrase")
index = VectorStoreIndex.from_vector_store(store, embed_model=embed_model)
```

- LlamaIndex makes the vectors with your `embed_model`; the store keeps them with the texts and the metadata. Everything stays in this process.
- Filters (`MetadataFilters`): `==` `!=` `>` `>=` `<` `<=` `in` `nin` `any` `all` `contains` `text_match` `is_empty`, joined by and / or / not. `text_match_insensitive` is refused.
- Query modes: the default one and `"mmr"` (answers that are not all alike; `mmr_threshold`, `mmr_prefetch_factor` / `mmr_prefetch_k` through `vector_store_kwargs`; the scores stay the similarities to the question) are answered by every store.
- `KciVecVectorStore(words=True)` also keeps the words of the texts: `"hybrid"` (embedding and words together; `alpha` 0 to 1, 1 = the embedding only) and `"text_search"` / `"sparse"` (words only, as written) are then answered. `lang="en"` for texts mainly in English. A store made without `words=True` refuses these and says so. The other modes are refused by name. (MMR and `words=True`: from 0.2.30.)
- Metadata values: strings, numbers, True / False, None. `persist` writes a local folder (not through `fs=`). Scores are cosines: larger = nearer.
- Tried with llama-index-core 0.14.26 (Linux, Windows).

### Code written for Chroma or faiss

Change the import; the rest of the code stays. Every search then returns the exact nearest (no row missed).

```py
from kci_vec import chroma as chromadb               # was: import chromadb
client = chromadb.PersistentClient(path="./db")      # or chromadb.Client() in memory
col = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
col.add(ids=["a", "b"], embeddings=vectors[:2], documents=["red apples", "green tea"], metadatas=[{"kind": "fruit"}, {"kind": "drink"}])
res = col.query(query_embeddings=[question_vector], n_results=1, where={"kind": "drink"})
print(res["ids"][0], res["distances"][0], res["documents"][0])
```

```py
from kci_vec import faiss                            # was: import faiss
index = faiss.IndexFlatIP(384)
index.add(vectors)                                   # float32 [n, 384]
D, I = index.search(queries, 10)                     # [nq, 10] each, as faiss returns them
faiss.write_index(index, "my.index"); index = faiss.read_index("my.index")
```

- Chroma: `Client` / `PersistentClient`, the collection functions `add`, `upsert`, `update`, `query`, `get`, `delete`, `count`, `peek`, `modify`, with `where` ($eq $ne $gt $gte $lt $lte $in $nin $contains $and $or) and `where_document` ($contains $not_contains $regex $not_regex). Distances as Chroma gives them (`l2` the default: squared distance; `cosine`: 1 − cosine; `ip`: 1 − inner product). Texts without vectors need `embedding_function=`, as in Chroma; with none, all-MiniLM-L6-v2 (Chroma's default model) is loaded through transformers. `PersistentClient` keeps kci-vec's own folder (chromadb cannot open it, nor this one chromadb's). There is no `HttpClient`.
- faiss: `IndexFlatL2`, `IndexFlatIP`, `IndexFlat`, `IndexIDMap`, and `IndexHNSWFlat` / `IndexIVFFlat`, which answer exactly as the flat ones do (their tuning settings are accepted and not used). `add`, `add_with_ids`, `search`, `remove_ids`, `reconstruct`, `reset`, `normalize_L2`, `write_index` / `read_index` (kci-vec's own file). Not `range_search` or the compressed indexes (PQ, SQ).
- Both keep a copy of the vectors beside the index (about twice the memory of the vectors). The first search after adding builds the index (100,000 x 384: about 1.3 s); later adds go in without building again.
- Checked against chromadb 1.5.9 and faiss-cpu 1.16.1: the same answers as faiss' flat indexes; never farther than Chroma's.

### Your own vectors, with ids, texts and fields

When the embeddings come from elsewhere (an embedding API, a model of your own), `dense="vectors"` keeps them together with string ids, the texts and the fields. No model runs and nothing is downloaded.

```python
import numpy as np
from kci_vec.text import TextIndex

vecs = np.random.default_rng(0).standard_normal((3, 384)).astype(np.float32)    # stand-ins for your embeddings
ix = TextIndex(mode="dense", dense="vectors")
ix.add(["red apples", "green tea", "black coffee"], ids=["a", "b", "c"], vectors=vecs,
       fields=[{"kind": "fruit"}, {"kind": "drink"}, {"kind": "drink"}])
for hit in ix.search(vector=vecs[1], k=2, where={"kind": "drink"}):
    print(hit.id, round(hit.score, 3), hit.text, hit.fields)
ix.save("my_vectors", key="a passphrase")
ix = TextIndex.load("my_vectors", key="a passphrase")
```

- `add(texts, vectors=...)`: one vector per text, compared by cosine. `texts` may be left out (`add(vectors=..., ids=...)`): then the index holds vectors, ids and fields.
- `search(vector=...)`: the question's vector. Ids, `fields`, `where=`, `filter=`, `replace=True`, `delete` and the encrypted `save` work as for texts.
- Vectors are compared by cosine. `TextIndex(mode="dense", dense="vectors", metric="l2")` compares by distance (the score is the squared distance: smaller = nearer), `metric="ip"` by inner product (larger = nearer); for vectors whose length carries meaning. (From 0.2.30. The LangChain and LlamaIndex stores stay cosine.)
- With the words too: `TextIndex("en", dense="vectors", sparse="bm25")` and `search("the question", vector=v)`. Your vectors answer for the meaning, the words are matched as written.
- A text is not cut into parts on the vector side: its one vector stands for all of it.
- For the fine settings (L2 or inner product, the graph, memory) use `KciVec` below; it takes whole-number ids only.

## 2. Your own vectors (KciVec)

### Two indexes

An index is the prepared data that makes search fast. There are two kinds.

| | **Graph** (`build()`) | **Partitioned lists** (`build_lists()`) |
|---|---|---|
| How it searches | walks a net of vectors joined to their near ones, toward the query | splits the vectors into partitions and scans only those near the query |
| Knobs for accuracy | `ef` (and `eps`) | `nprobe` and `rerank_n` |
| Option for speed | quantized graph (`build_qg()`) | `set_probe_gap()` |
| Needs the float vectors | only for the exact pass and `insert` | always (`rerank > 0`) |
| Add, delete, save | yes | yes |

By default vectors are compared by cosine similarity, and are scaled to length 1 when added.
Euclidean distance (`metric="l2"`) and inner product (`metric="ip"`) are available too.

Which one suits depends on the data: try both on yours. The lists give a smaller index and are easy to tune.
The quantized graph is fast and uses more memory.

### Build and search

```python
import numpy as np
from kci_vec import KciVec

rng = np.random.default_rng(0)
embeddings = rng.standard_normal((2000, 384)).astype(np.float32)   # replace with your own embeddings
ids = np.arange(2000)                                              # integer numbers of your choice
query = embeddings[7]; queries = embeddings[:5]

v = KciVec(dim=384, rerank=200)        # rerank > 0 keeps the float vectors (required for the lists)
v.add_many(ids, embeddings)            # embeddings: float32 [n, dim]
v.build_lists()                        # partitioned lists   (for the graph: v.build())

hits = v.search(query, k=10)           # [(id, score), ...], best first; score is the cosine similarity
found, scores = v.search_many(queries, k=10)   # arrays [nq, k]; -1 / -inf where fewer than k were found
```

### Filter by attribute or access right

```python
hits = v.search(query, k=10, filter={3, 17, 42})          # only these numbers
hits = v.search(query, k=10, filter=lambda i: i % 2 == 0) # or a function id -> bool
```

The filter applies during the search, not after it, so even when few items pass, the nearest among them are returned.

- When only a small share passes: raise `nprobe` and `rerank_n` (lists) or `ef` (graph).
- When only a handful pass: nothing to set. Given a set, list or array of numbers that is small enough, `search` compares the query with the vectors that pass, whatever the size of the index. With any filter, a search that finds fewer than `k` answers is answered again by brute force over the ones that pass, so none of them is left out (since 0.2.19; a function is then called once per vector). `search_exact(query, k, filter=...)` does the same on request.

### Insert, delete, compact

```python
v.insert(5000, embeddings[0])   # add to a built index (needs rerank > 0)
v.delete(5000)                  # no longer returned; True if it was there
v.compact()                     # rebuild from the live vectors and free the space
v.forget([7, 8])                # take these out for good; returns how many were there
```

`delete` hides a vector; it stays in memory, and in files saved afterwards, until `compact`. After `forget` it is in neither. Give `forget` many ids in one call, call `build_qg()` again if you use it, and remember that files saved earlier still hold the vectors.

To change a vector, `delete` then `insert`. For many additions, `add_many` and a rebuild are faster than repeated `insert`. After `add` / `add_many` on a built index, the next `search` or `delete` builds it again first (with a warning); `delete` of an id that is not there, or was deleted already, gives `False`.

Ids are whole numbers from 0 to 2**64 - 1, one vector each; anything else raises `ValueError`. Adding or inserting an id that is already there replaces its vector (so a later `delete` removes it completely). `search_many` returns ids as int64: ids of 2**63 or more need `search`. `k` is a whole number, 0 or more (`k=0` gives `[]`); after `close()`, `search`, `search_exact`, `add`, `add_many`, `insert`, `delete`, `save`, `build`, `compact` and `reserve` raise `ValueError`. A `filter` given as ids (a set, list or array) follows the same id rule; a True / False mask is refused (pass `np.flatnonzero(mask)` when positions are ids).

### Save and load (encrypted or not)

```python
v.save("index.kv", key=b"a long secret")       # AES-256-CTR + AES-256-CMAC; key=None: not encrypted
w = KciVec.load("index.kv", key=b"a long secret", rerank=200)
```

- A wrong key, a damaged file or an altered file makes `load` raise `RuntimeError`. The tamper check runs before anything is read.
- `save` raises `RuntimeError` when it cannot write the file (up to 0.2.26 it returned `False`). It returns once the file is on the disk, so a power cut right after it does not lose the file (since 0.2.35). On Windows the folder may have any name, Japanese and other scripts included (since 0.2.36). With a key, `load` refuses a file that is not encrypted (it may have been replaced).
- `load` does not know the `rerank` the index was made with: pass it again.
- The lists and the quantized graph are in the file. A loaded index uses them without building again.

### The fast graph (quantized graph)

```python
g = KciVec(dim=384, M=8, rerank=200)
g.add_many(ids, embeddings)
g.build()                     # the graph first
g.build_qg(dims_per_code=2)   # then the quantized graph; returns the bytes it takes
g.set_eps(0.1)                # the stop rule (see section 3)
hits = g.search(query, k=10, ef=30)
```

`insert`, `compact` and `build` drop the quantized graph. Call `build_qg()` again after them.

### Using less memory

An index that is only searched (nothing added or deleted later) can give up what it does not need.

```python
g.save("full.kv")   # the full index, if you may want to add or delete later
g.shrink()          # after build(): the smallest form, in one call
g.save("small.kv")  # the small index; KciVec.load("small.kv") gives it back as it is
hits = g.search(query, k=10, ef=100, rerank_n=100)
```

After `shrink()` only searches work. The scores are close, not exact: two nearly equal results may swap. The step-by-step way keeps more choices:

```python
g = KciVec.load("full.kv")   # the full index, with its quantized graph
g.half_floats()     # the floats for the exact pass become 16-bit: half the size
g.search_only()     # gives up what a quantized-graph search does not read
hits = g.search(query, k=10, ef=30, rerank_n=100)
```

- None of these can be undone. After `shrink()` or `search_only()`, `insert`, `delete` and every build are refused: save the full index first if you may need it. `save()` still works and writes the small index; a version of the library from before this one refuses that file.
- `search_only()` needs an index with `build()` and `build_qg()` done. Afterwards pass `rerank_n` to `search`.
- `byte_floats()` in place of `half_floats()` is half the size again (1 byte a coordinate). The scores are then close, not exact, and a few near ties may swap. Use `half_floats()` when you need recall of 0.99 and more.
- The other way is `float_mmap(path)`: the float vectors move to a file and only the index stays in memory.

### Data where the same vector repeats

```python
d = KciVec(dim=384, rerank=200, dedup=True)   # identical vectors are kept once, with their numbers beside them
d.add_many(ids, embeddings)
d.build()
print(d.dup_stats())    # how many rows are copies: rows, groups, rows_in_groups, largest, distinct ...
d.unique = True         # one result per distinct vector (default: every number of an identical vector is returned)
```

Boilerplate and empty fields give many identical vectors. `dedup=True` is for such data.

### The nearest neighbours of every vector (a kNN graph)

A search answers one question. This gives, for every stored vector at once, the vectors nearest to it: for clustering, for a 2-D map (UMAP, t-SNE), for finding near-duplicates or vectors with no company.

```python
import numpy as np
from kci_vec.neighbors import knn_graph

X = np.random.default_rng(0).standard_normal((2000, 64)).astype(np.float32)   # your vectors: float32 [n, dim]
indices, distances = knn_graph(X, k=15)        # both arrays are [n, 15]
# indices[i]: the row numbers of the 15 rows nearest to row i, nearest first; distances[i]: how far (smaller = nearer)
```

- Distances: `metric="cosine"` (1 - cosine, the default), `"euclidean"` (also `"l2"`), `"sqeuclidean"`.
- A row is not in its own answer. `include_self=True` puts it first (distance 0), the way scikit-learn and UMAP count.
- Rows that are exact copies of each other are each other's nearest (distance 0).
- With nothing else given, the answer misses no neighbour while rows x rows x dim is at most 2 x 10^13 (440,000 rows of 100 dims, 220,000 of 400). Above that it goes through the graph and misses a few (glove-100, 400,000 rows, k 15, through the graph: 0.9965 of the true neighbours; the author's measurement). `exact=True` never misses at any size (the time grows with the square of the rows); `exact=False, ef=...` trades neighbours for time.

From an index with ids of your own, use `KciVec.knn_graph` (inner product too):

```python
from kci_vec import KciVec

g = KciVec(dim=64, rerank=200)
g.add_many(np.arange(2000) * 10, X)            # ids 0, 10, 20, ...
g.build()
own, neighbours, scores = g.knn_graph(k=10)    # int64 [n], int64 [n, 10], float32 [n, 10]
# line i is the id own[i]; neighbours[i] are its 10 nearest ids, best first; scores[i] as search() gives them
```

Lines come in the index's row order, which is not always the order of adding: go by the first array (`own` above). Deleted ids have no line. Where an id has fewer than k neighbours the line ends in -1 / -inf (+inf for L2). Do not add or delete from another thread during the call.

As a scikit-learn step, `KciVecTransformer` goes where `KNeighborsTransformer(mode="distance")` would (needs scikit-learn and scipy):

```py
from kci_vec.neighbors import KciVecTransformer
from sklearn.manifold import Isomap
from sklearn.pipeline import make_pipeline

emb = make_pipeline(KciVecTransformer(n_neighbors=15, metric="euclidean"),
                    Isomap(n_neighbors=15, metric="precomputed")).fit_transform(X)
```

### A read-only index shared by several processes

```python
v.save_image("index.img")                    # written in a read-only form, not encrypted
r = KciVec.attach("index.img", rerank=200)   # opened without copying; processes that open the same file share its memory
hits = r.search(query, k=10)
```

- An attached index is read-only: nothing can be added, deleted or rebuilt.
- This file is not encrypted. For an encrypted file use `save(path, key)`.
- Open it on the same kind of machine that wrote it.

### Euclidean (L2) distance and inner product

```python
e = KciVec(dim=384, rerank=200, metric="l2")     # scores are squared distances, smallest first
p = KciVec(dim=384, rerank=400, metric="ip")     # scores are inner products, largest first; vectors keep their length
```

- The other functions work as with cosine.
- `max_norm` (default 0) is the longest vector the index accepts. 0: taken from the vectors added before the first build.
  A longer vector inserted later is refused.
- (since 0.2.22) A file or image saved from an `l2` index with `max_norm` 0 cannot be loaded by versions before 0.2.22.
  Files written by earlier versions load as before.
- For inner product use a larger `rerank` (400 or more).

---

## 3. KciVec reference

### `KciVec(dim, M=16, efc=200, rerank=200, metric="cosine", max_norm=0.0, centre=False, dedup=False)`

| Argument | Meaning |
|---|---|
| `dim` | the length of the vectors |
| `M`, `efc` | graph build settings: links per point and the search width while building. 16 / 200 is a safe default |
| `rerank` | 200 by default: the float vectors are kept and every search scores its best 200 candidates exactly. Needed for `build_lists`, `insert`, `compact`. `rerank=0` keeps the one-byte rows only (5 bytes a dimension → 1, and a lower recall: its answers can miss rows, and the first search says so once with a `RuntimeWarning`). Up to 0.2.16 the default was 0 |

A `search` with nothing else given misses no row (since 0.2.23, at any size; up to 0.2.22 only while count × dim was at most 10,000,000). When the index is built and holds the float vectors, the answer is the exact top `k` (`ef`, `nprobe` and `rerank_n` are not used). With a `filter` it is the exact top `k` among the vectors whose numbers pass. This costs time, and the time grows with the number of vectors: on an 8-core laptop, 200,000 vectors of 1,024 dimensions took about 3 ms a query and 3,000,000 took about 34 ms, where the graph took 0.5 and 4.6 ms and missed a few of the true nearest. To choose speed instead: `method="graph"` / `"lists"` gives the index's own search; `v.exact_cells = 0` gives it always; `v.exact_cells = 10_000_000` is the behaviour of 0.2.22. On an index of more than 40,000,000 numbers (count × dim) all cores are used for the exact answer (`v.exact_threads` sets the number), and the index's own search answers when you pass `ef`, `nprobe` or `rerank_n`, or after `choose_method()`; building lists or a quantized graph alone does not change the answer (since 0.2.27; before, `build_lists()` then `search()` went through the lists on such an index and could miss rows) (since 0.2.24 a `filter` that is a function is answered exactly too; it is called only for the vectors that cannot be ruled out). An index made with `half_floats()` is answered the same way on its 16-bit copies. An index without the floats (`rerank=0`) compares the query with every stored one-byte row while count × dim is at most 10,000,000, and goes through the graph above that; neither is exact (`search_exact` warns once). On a cosine index a query of all zeros is refused (`ValueError`): it has no direction.

On vectors such as sentence embeddings, `build` prepares extra data that makes the exact answer faster (`m` + 8 bytes a vector more memory, `m` up to 3/8 of dim); it measures first how much helps this data, and makes nothing when it would not help or the index is small. `save` writes that data into the file, and `load` makes it for a file that has none (this can add seconds to the load; `load(..., exact_short=0)` skips it). `v.auto_exact_short = 0` before `build` turns it off; `exact_short()` makes it by hand.

The index's own search measures the width it needs (since 0.2.19; `build` does this on an index above 40,000,000 numbers). At the end of `build`, a sample of the stored vectors is used as questions and compared with brute force; the narrowest of `ef` 200 / 400 / 800 / 1600 / 3200 that finds 98 % of the true 10 nearest becomes the default of `search` (the widest when none does), together with the number of candidates scored exactly when 200 are not enough. So a `search` with nothing given is wider, and slower, on data that needs it, and unchanged on data that does not. `save` / `load` keep the result. `build` warns when even the widest setting stays below 97 %, and when rows are left that the graph search cannot reach. The sample is made of stored vectors: when your questions are of another kind (text questions over image vectors, most inner-product data), pass some of them to `calibrate(queries=...)`. An `ef` or `rerank_n` you give is used as given. `v.auto_ef = False` before `build` turns the measurement off.
| `metric` | `"cosine"`, `"l2"`, `"ip"` (inner product) |
| `max_norm` | for `l2` and `ip`: the longest vector accepted. 0 = automatic |
| `centre` | `ip` only: subtract the mean of the vectors before indexing. The ranking does not change |
| `dedup` | keep identical vectors once |

### Adding

| Function | |
|---|---|
| `add(id, vec)` | one vector (float32, length `dim`) |
| `add_many(ids, mat)` | many; `mat` is [n, dim] |
| `reserve(n)` | reserve room for `n` vectors |

### Building

| Function | |
|---|---|
| `build(threads=0, fast=False, graph=True)` | build the graph. 0 = all cores. Returns the seconds taken. It drops the lists, so if you want both, build **the graph first**. `fast=True`: a build that favours build time. `graph=False`: no graph, only what the exact answer needs: the build takes a fraction of the time, and `search` with nothing else given returns the same. `insert`, `delete`, `forget`, `compact`, `save` and `load` work as usual; what uses the graph (`method='graph'`, `build_qg`, `calibrate`, `save_image`) is refused until a plain `build()`. Versions before this one refuse a file saved from such an index |
| `build_qg(dims_per_code=1, threads=0, code_dims=0, gate_dims=0, residual=False)` | build the quantized graph (after `build` or `load`). `dims_per_code`: 1 = fine, 2 = half the size. Returns the bytes it takes. The last three are for a smaller index on high-dimensional data (below) |
| `build_lists(nlist=0, soar=0.0, threads=0, nprobe=None, ...)` | build the partitioned lists. `nlist` 0 = automatic. `soar` 1.5 puts every vector in a second partition too. `nprobe` is the default for searches; given here, `search()` then uses the lists. With nothing else given, `search()` gives the exact answer (every row compared, no row missed; slower on large tables); pass `nprobe` here or to `search()`, or call `choose_method()`, to search through the lists (faster, can miss rows). The remaining arguments: 0 = automatic |

| `calibrate(k=10, target=0.98, samples=128, threads=0, queries=None)` | measure the search width this index needs and make it the default of `search` (see above; `build` calls it for an index above 40,000,000 numbers). `queries`: 8 or more of your own questions instead of stored vectors. Returns `(ef, the share of the true k nearest found)`; `default_ef()`, `default_rerank()` and `calibrated_recall` give the result back |
| `judge(k=10, target=0.99, samples=4096, queries=None)` | (since 0.2.20) let the index decide the search width for each query: after it, a `search` without `ef` can answer the queries that need little with less work; a search with an explicit `ef` is unchanged. `k`: the number of results your searches ask for (2 to 64). `queries`: 200 or more of your own questions instead of stored vectors. Returns `(in_use, gain)`; `in_use` False means it was measured not to help on this index and `search` stays as it was. For graph searches without a filter, `cosine` and `l2`. Not saved: call it again after `load` or `build`. `judge(samples=0)` turns it off |
| `choose_method(k=10, target=0.98, queries=None, samples=1000, nlist=0, threads=0)` | (since 0.2.20) measure which of the two ways of searching suits this data, the graph or the partitioned lists, and make it what `search` does when no `method` is given. Builds the lists if they are not there, searches a sample both ways against the exact answer, and keeps the faster setting that reaches `target` (the share of the true `k` nearest found). Returns a dict with `method` and, for `graph` and `lists`, the setting, its recall and its milliseconds a query. The times are taken on this machine with one thread, so run it when the machine is quiet. The sample is made of stored vectors unless you give `queries`; with your own questions the result is closer to what you will see. Not saved: call it again after `load` |

The `build_qg` settings for a smaller index (for data of 384 dimensions and up):

- `code_dims`: the codes are made from the top `code_dims` principal directions only (even, 8 .. `dim` − 1).
- `gate_dims`: with `code_dims`; shortens the codes further (even, 8 .. `code_dims`).
- `residual=True`: with `code_dims`; the form that uses the least memory. `dims_per_code` is ignored.

Which values suit depends on the data. Decide while measuring recall.

### Search settings (stay until changed)

| Function | |
|---|---|
| `set_eps(eps)` | the graph's stop rule. 0 = off (default). Above 0 the result set is kept at `ef` entries and the search goes on only while a candidate lies within (1 + eps) times the current boundary. Use it with a small `ef` (k .. 3k) |
| `set_probe_gap(gap, min_probe=8)` | lists: of the best `nprobe` partitions, scan only those whose score is within `gap` of the nearest one's (at least `min_probe`). 0 = off |
| `set_rerank("float" \| "int8")` | lists: score the candidates with the floats (exact, default) or with int8 rows (a quarter of the size). For the graph, pass `rerank_n=0` to `search` instead |
| `set_qg_exact(on=True)` | quantized graph: check the candidates that pass the estimate once more before they enter the result. Worth trying on high-dimensional data. Off by default |
| `set_qg_slack(slack=0.005)` | with `set_qg_exact`: also check the candidates whose estimate is up to `slack` beyond the limit. 0 = off (default), at most 0.1 |
| `set_qg_stop(n=0)` | with `set_qg_exact`: end the search when the next candidate is farther than the `n`-th best found (`n` below `ef`). 0 = off (default) |
| `set_rerank_band(band=16)` | with `set_qg_exact`: the exact pass reads only the candidates within `band` ranks of the k-th. 0 = off (default), up to 64, used when `k > band` |
| `unique = True` | on a `dedup=True` index: one result per distinct vector |

### Searching

| Function | |
|---|---|
| `search(query, k=10, ef=None, nprobe=None, rerank_n=None, filter=None, method="auto")` | the top `k` as `[(id, score)]`. `method`: `"auto"` (the exact answer where the section above says so; otherwise the lists if built, else the graph), `"lists"`, `"graph"`. Defaults of the index's own search: `ef` = the measured width, or max(k, 100); `nprobe` = 32; `rerank_n` = `rerank` |
| `search_within(query, score, filter=None, limit=None, band=0.1, min_score=None)` | (0.2.37) every row at least as near as `score` (cosine / ip: score at least `score`; l2: squared distance at most `score`), best first, none missed. `score="auto"` (cosine): the line where the scores drop the most. Needs the floats for the exact answer |
| `search_many(queries, k=10, **kw)` | many queries, one after another. Returns the arrays `(ids, scores)` |
| `search_exact(query, k=10, threads=0, filter=None)` | the exact answer: no row is missed. For checking recall, or when a miss is not acceptable. `RuntimeError` when the index cannot give it |
| `score_exact(query, vectors)` | (0.2.25) the scores `search_exact` would give these vectors if they were in the index: a vector stored in the index gets exactly the score `search_exact` returns for it. For merging vectors kept elsewhere with an answer. Needs the floats |
| `knn_graph(k=10, exact=None, ef=None, threads=0)` | (0.2.26) the `k` nearest ids of every id in the index. Returns the arrays `(ids, neighbours, scores)`. For the rows of a matrix: `kci_vec.neighbors.knn_graph(X, k=15)` |
| `exact_short(m=0, threads=0)` | make the extra data for the exact answer by hand (see above). Returns a number between 0 and 1: about 0.8 and up the data suits it. `m` 0 = dim / 4. `exact_short(-1)` drops it; `exact_short_m` tells the `m` an index has (0 = none) |

### Changing, saving and the rest

| Function | |
|---|---|
| `insert(id, vec)` | add to a built index. `RuntimeError` without `rerank` |
| `delete(id)` | `True` if that number was there; `False` for one that is not there or was deleted already |
| `compact()` | rebuild from the live vectors. Returns how many |
| `forget(ids)` | take one id or a list out of the memory and of every later file, without a rebuild. Returns how many were there |
| `save(path, key=None)` / `KciVec.load(path, key=None, rerank=100)` | see section 2 |
| `save_image(path)` / `KciVec.attach(path, rerank=100)` | see section 2 |
| `shrink()`, `half_floats()`, `byte_floats()`, `search_only()`, `float_mmap(path)` | see "Using less memory" in section 2 |
| `dup_stats()` | how many rows are copies of another |
| `plain_bytes()` | bytes in memory by kind: `codes`, `floats`, `derived`, `graph`, `ids`, `total` |
| `count`, `is_built()`, `has_lists`, `close()` | |

There are two kinds of error: `RuntimeError` when the library refused or failed, `ValueError` for a bad argument.

### Learning from a query sample (experimental)

For data whose queries are of a different nature than the stored vectors (text queries over images, for instance).
You give a sample of real queries and their right answers. Experimental: the arguments may change.

| Function | |
|---|---|
| `learn(queries, answers, nclusters=0, list_cap=0, threads=0, pack=False)` | learns from a query sample [nq, dim] and the numbers of each query's answers [nq, count]. Needs a built index and `rerank > 0`. Returns how far the answers concentrate on few vectors. Dropped by `build` and `compact`; not saved |
| `search_learned(query, k=10, nclusters=4, per_list=1000, ef=0, ...)` | search with what was learned. With `ef` above 0 it is combined with the graph search |
| `vote_set(answers)`, `vote_short(ids, rows)`, `search_voted(query, voters, k=10, ...)` | another form, for data whose answers do not concentrate |
| `bridge(queries, answers, k=0, ef=0, per_node=0, passes=2, threads=0)` | for queries of another kind than the stored vectors (text asking for images, ...): from a query sample [nq, dim] and the ids of each query's true answers [nq, count], nearest first, the graph gets edges to the answers a search missed. Cosine indexes, after `build()`; call `build_qg()` again after it. Saved with the index; `build` and `compact` make a graph without them. Returns the number of edges added |

---

## 4. Combining with word search

`TextIndex` (section 1) does this inside. If you bring your own vectors, combine these parts.

```python
from kci_vec.hybrid import BM25Index, hybrid_search

texts = ["How to reissue the invoice for KX-204B", "Meeting rooms are booked in the company calendar", "Expense reports close at month end"]
tv = KciVec(dim=384, rerank=50); tv.add_many([0, 1, 2], embeddings[:3]); tv.build()

bm = BM25Index()
for i, text in enumerate(texts):
    bm.add(i, text)                    # the same numbers as the vectors
hits = hybrid_search(tv, bm, embeddings[0], "KX-204B invoice", k=2)
# [(id, merged score, rank on the vector side, rank on the word side)], best first; None for a side that did not find it
bm.save("index.bm25.json"); bm = BM25Index.load("index.bm25.json")
```

- The word side catches part numbers, names and figures that embeddings miss.
- Japanese, Chinese and Korean are cut into character pairs, so no dictionary is needed.
- `BM25Index` writes plain JSON. If the texts are confidential, encrypt that file yourself.

`kci_vec.sparse.KciSparse` is an index for vectors that hold a weight per word (sparse vectors), with encrypted saves.
The word side of `TextIndex` uses it. For direct use, see the descriptions in `clients/python/kci_vec/sparse.py`.

---

## 5. Settings to start from

These are starting points. The best values differ from data to data.
Prepare a few hundred of your own queries, compare with the answers of `search_exact`, and vary the values while measuring recall.

| Goal | Start with | Then vary |
|---|---|---|
| Simple, small index | `build()`, `search(ef=100)` | `ef` 50 .. 800 |
| Fast graph, low dimensions (about 100) | `M=32`, `build()`, `build_qg(1)`, `set_eps(0.1)`, `ef=30` | `eps` 0.05 .. 0.25, `ef` 20 .. 50. On an L2 index (`metric="l2"`) start `eps` at half these values: the same `eps` searches about twice as far there. |
| Fast graph, text embeddings (384 dimensions and up) | `M=8`, `build()`, `build_qg(2)`, `set_eps(0.05)`, `ef=150` | `eps` 0 .. 0.1, `ef` 100 .. 400. For recall 0.99: `M=16` |
| Partitioned lists | `build_lists()`, `search(nprobe=64, rerank_n=200)` | `nprobe` 8 .. 512, `rerank_n` 50 .. 800 |
| Faster lists | add `set_probe_gap(0.25)` | `gap` 0.15 .. 0.35 |
| Least memory (search only) | `build()`, `shrink()` | `low_bits` |
| Less memory (with adds and deletes) | `build()`, `build_lists()`, then `float_mmap(path)` | |

Raising `ef`, `eps`, `nprobe` or `rerank_n` raises recall and lowers the number of queries answered per second.
Taking the top 100 (`k=100`) needs a larger `ef` than taking the top 10.

---

## 6. Rules

- **One writer at a time.** Do not add, insert, delete, compact or rebuild an index while it is being searched.
- **Threads.**
  - In Python several threads may search one `KciVec` or one `KciSparse` at once: each thread gets its own work area. Changes
    (`add`, `insert`, `delete`, `build`, `compact`, `save`, ...) still need the index to themselves: no search may run while one is made.
  - `TextIndex`: the same with the built-in `CharBM25`. With dense or SPLADE models it also depends on whether the model library may be called from several threads (not checked).
  - In C, make one `KciVecSearcher` per thread. On an index that is built and not being changed, several searchers can run at once.
- **Build order.** `build()` first, `build_lists()` and `build_qg()` after. A later `build()` drops both.
- **Quantized graph.** Dropped by `insert`, `compact` and `build`. Call `build_qg()` again after them.
- **One-way operations.** After `shrink()`, `half_floats()`, `byte_floats()`, `search_only()` or `float_mmap()` some rebuilds and changes no longer work. Build what you need first, and save the full index first.
- **The key of a saved file.** Without the key the file cannot be opened. There is no way to recover a key.
- **Where it runs.**
  - The distributed wheels: Linux x86-64 with AVX2 (AVX-512 where present), Linux arm64 (any 64-bit ARM, from 0.2.33), Windows x86-64 with AVX2, macOS (Apple silicon; Intel Macs with AVX2).
  - From source it also builds on other machines with gcc or clang.

---

## 7. C API

```c
#include "kci_vec.h"

KciVec *v = kci_vec_new(dim, 16, 200);                  /* dim, M, efConstruction */
kci_vec_keep_float(v, 1);                               /* before add: keep the floats for the exact pass and the lists */
for (...) kci_vec_add(v, id, vec);                      /* float32[dim]; scaled to length 1 inside */
kci_vec_build(v, 0, NULL);                              /* the graph, all cores */

KciVecSearcher *s = kci_vec_searcher_new(v);            /* one per thread; reuse it across queries */
int n = kci_vec_search_rerank(s, query, 10, 100, 200, ids, scores);   /* k, ef, rerank_n */

kci_vec_save(v, "index.kv", key, keylen);               /* encrypted when key is not NULL */
kci_vec_searcher_free(s);
kci_vec_free(v);
```

A complete example is `example_kci_vec.c` in the repository.

Return values:
- On success, a count or 0.
- On failure, a negative number, usually `-1`; `-2` where a function documents a second reason ("no floats", for instance).
- `kci_vec_new`, `kci_vec_load` and `kci_vec_attach` return `NULL` on failure.

| Group | Functions |
|---|---|
| Create, add | `kci_vec_new`, `kci_vec_new_l2`, `kci_vec_new_ip`, `kci_vec_free`, `kci_vec_reserve`, `kci_vec_add`, `kci_vec_add_i8`, `kci_vec_keep_float`, `kci_vec_set_params`, `kci_vec_set_dedup`, `kci_vec_set_ip_centre` |
| Graph | `kci_vec_build`, `kci_vec_build_fast`, `kci_vec_build_exact` (no graph: for `kci_vec_search_exact` only), `kci_vec_search` (for the occasional search), `kci_vec_searcher_new` / `_free`, `kci_vec_search_r`, `kci_vec_search_rerank`, `kci_vec_search_filtered`, `kci_vec_searcher_set_eps`, `kci_vec_searcher_set_unique` |
| Quantized graph | `kci_vec_build_qg`, `kci_vec_build_qg_ex`, `kci_vec_build_qg_gate`, `kci_vec_build_qg_res`, `kci_vec_qg_bytes`, `kci_vec_searcher_set_qg`, `kci_vec_searcher_set_qg_exact`, `kci_vec_searcher_set_qg_slack`, `kci_vec_searcher_set_qg_stop`, `kci_vec_searcher_set_rerank_band` |
| Partitioned lists | `kci_vec_build_ivf`, `kci_vec_build_ivf_ex`, `kci_vec_build_ivf_p` (every setting), `kci_vec_set_ivf_codes`, `kci_vec_set_ivf_training`, `kci_vec_search_ivf`, `kci_vec_search_ivf_filtered`, `kci_vec_searcher_set_probe_gap`, `kci_vec_searcher_set_rerank_int8` |
| Exact answers | `kci_vec_search_exact`, `kci_vec_search_exact_filtered`, `kci_vec_score_exact` (0.2.25), `kci_vec_filter_id_bits`, `kci_vec_set_exact` / `kci_vec_get_exact` (on: `kci_vec_search`, `_search_r`, `_search_rerank`, `_search_filtered`, and since 0.2.24 `_search_ivf`, `_search_ivf_filtered`, `_search_learned`, `_search_voted` and `_search_voted_short` return the exact answer; off, the default: the index's own search), `kci_vec_exact_by_proof`, `kci_vec_exact_short`, `kci_vec_exact_short_if`, `kci_vec_exact_short_m` |
| The nearest neighbours of every vector | `kci_vec_knn_graph` (0.2.26; width 0 = the default 3200, negative = exact) |
| Search width | `kci_vec_calibrate`, `kci_vec_calibrate_queries`, `kci_vec_default_ef`, `kci_vec_default_rerank`, `kci_vec_set_default_ef` (`kci_vec_search_rerank` / `kci_vec_search_filtered` with `ef` 0 use the calibrated width), `kci_vec_judge`, `kci_vec_judge_queries`, `kci_vec_judged`, `kci_vec_judge_off`, `kci_vec_graph_recall`, `kci_vec_unreached`, `kci_vec_searcher_set_filter_fill` |
| Change | `kci_vec_insert`, `kci_vec_delete`, `kci_vec_forget` (removes every trace of that vector), `kci_vec_compact`, `kci_vec_squeeze` |
| Floats | `kci_vec_half_floats`, `kci_vec_byte_floats`, `kci_vec_float_mmap`, `kci_vec_set_float_source` (fetch the floats from your own store for the exact pass), `kci_vec_set_float`, `kci_vec_get_float`, `kci_vec_row_id` (the id of the vector in a row) |
| Save, load | `kci_vec_save`, `kci_vec_load`, `kci_vec_save_ex` / `kci_vec_load_ex` (`KCI_VEC_SAVE_NO_FLOAT`, `KCI_VEC_SAVE_RAW_KEY`) |
| Read-only sharing | `kci_vec_image_save`, `kci_vec_attach`, `kci_vec_attach_mem`, `kci_vec_thaw` |
| Search-only index | `kci_vec_shrink`, `kci_vec_search_only` |
| Learning from a query sample (experimental) | `kci_vec_bridge`, `kci_vec_learn`, `kci_vec_learn_pack`, `kci_vec_has_learned`, `kci_vec_search_learned`, `kci_vec_searcher_set_learned_seeds` / `_pages` / `_hot`, `kci_vec_vote_set`, `kci_vec_vote_short`, `kci_vec_search_voted`, `kci_vec_search_voted_short` |
| Memory | `kci_vec_protect` (asks the OS to keep the vectors out of core dumps and swap, as far as it can), `kci_vec_plain_bytes` |
| Information | `kci_vec_count`, `kci_vec_dim`, `kci_vec_is_built`, `kci_vec_metric`, `kci_vec_is_l2`, `kci_vec_dup_stats` |

The arguments, return values and conditions are described in the comments above the declarations in `kci_vec.h` (some neighbouring functions share one description).
The word-side index (`kci_sparse.c` / `kci_sparse.h`) is used from C in the same way; see `example_hybrid.c`.

---

## 8. PostgreSQL

An extension for calling it from inside PostgreSQL is in `pg/` (a prototype). See `pg/README.md` for how to build and use it.
