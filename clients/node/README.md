# kci-vec for Node.js (experimental)

Using an AI coding assistant? Point it at `AI_GUIDE.md` in this package: one page with a recipe for each case.

Vector search inside your Node.js program. No server, no runtime dependencies; the index can be saved to an
encrypted file. With nothing else given, a search misses no row.

```sh
npm install kci-vec
```

| Machine | What the install does |
|---|---|
| Windows x64, Linux x64 (glibc 2.28 or later), macOS on Apple silicon (macOS 11 or later) | uses the ready-made binary in the package: no compiler needed |
| anything else (Intel Mac, ARM Linux, Alpine and other musl Linux, older Linux) | builds the C sources in the package: needs `gcc` or `cc` on the PATH |

On x86-64 the CPU must have AVX2 and FMA (otherwise loading says so). Node.js 18 or later. Not tried on an Intel Mac or on ARM Linux.

```js
const { KciVec } = require('kci-vec');

const v = new KciVec(3);                       // 3 dimensions, cosine
v.addMany([1, 2, 3], [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]]);
v.build();

console.log(v.search([1, 0, 0], 2));           // [ { id: 1, score: 1 }, { id: 3, score: 0.99... } ]

v.save('my.kvec', 'a pass phrase');            // encrypted; a wrong key or an altered file is refused at load
const w = KciVec.load('my.kvec', 'a pass phrase');
```

`node example.js` runs the whole round: search, narrowing by fields, an encrypted file, opening it again.

| Call | What it does |
|---|---|
| `new KciVec(dim, { metric, M, efc, rerank, maxNorm, dedup, bigint })` | `metric`: `'cosine'` (default), `'l2'`, `'ip'`. `rerank: 0` keeps no floats (less memory; answers can miss rows). `bigint: true` answers ids as BigInt |
| `add(id, vec)`, `addMany(ids, rows)` | before `build()`. A vector is a `Float32Array` or an array of numbers; `rows` an array of vectors or one `Float32Array` |
| `build({ threads, graph })`, `buildAsync({ threads, graph })` | `build` blocks until done; `buildAsync` returns a Promise and leaves the event loop free. `graph: false`: a much shorter build for an index that only gives exact answers (what `search` does when you give nothing else) |
| `search(query, k, { filter, ef, rerankN, method, threads })` | `[{ id, score }]`, best first. `filter`: the ids that may be answered (array, typed array, Set) |
| `searchAsync(query, k, { ... })` | the same as a Promise, on a worker thread; several may run at once |
| `where.ids(fieldsById, condition)` | the ids whose fields pass a condition, to give as `filter` (below) |
| `insert(id, vec)`, `delete(id)`, `compact()` | change a built index. `delete` returns false when the id is not there (or already deleted); after `add()` on a built index it throws until `build()`, as `search` does |
| `forget(ids)` | take one id or a list out for good. After `delete` alone the vector stays, marked, in memory and in files saved later; after `forget` it is in neither. `Store` and `TextIndex` have it too. Files saved earlier still hold the vectors |
| `shrink({ lowBits, threads })` | after `build()`: the smallest form, for searching only. One way: afterwards nothing can be added, deleted or rebuilt, so save the full index first if you may need it. `save` then writes the small index. Scores are close, not exact |
| `save(file, key)`, `KciVec.load(file, key, { rerank, bigint })` | `key`: a string or bytes; without it the file is not encrypted |
| `knnGraph(k, { exact, ef, threads })` | the k nearest other ids of every id, as typed arrays |
| `count`, `dim`, `metric`, `isBuilt`, `closed`, `close()` | |

## Store: string ids, texts and fields kept with the vectors

When the records have names of their own, a text and some fields, `Store` keeps them together and saves them
together (encrypted with a key). The vectors are yours (an embedding API, a model of your own).

```js
const { Store } = require('kci-vec');

const s = new Store();                                   // { metric: 'l2' } or 'ip' for vectors whose length matters
s.add([{ id: 'manual-12', vector: [0.1, 0.9, 0.2], text: 'How to reset the password', fields: { year: 2024, kind: 'manual' } },
       { id: 'memo-3',    vector: [0.8, 0.1, 0.3], text: 'Expense reports close at month end', fields: { year: 2025, kind: 'memo' } }]);
const hits = s.search([0.2, 0.8, 0.1], 5, { where: { year: { $gte: 2024 } } });   // [{ id, score, text, fields }]
s.save('my_store', 'a passphrase');                      // a folder; without the key nothing in it is readable
const again = Store.load('my_store', 'a passphrase');
```

| Call | What it does |
|---|---|
| `add(records, { replace })` | an id that is already there is refused unless `replace: true`. A call that throws has added nothing |
| `search(vector, k, { where, filter })` | best first. `where`: a condition on the fields (below); `filter`: the ids that may be answered |
| `get(id)`, `has(id)`, `delete(id)`, `forget(ids)`, `ids()`, `size`, `dim`, `metric` | |
| `save(dir, key)`, `Store.load(dir, key)` | the folder is the one the Python client writes for `TextIndex(mode="dense", dense="vectors")` with string ids: either opens the other's |

With `Store` the vectors are yours. `TextIndex` (next) makes them from the texts.

## TextIndex: texts in, a question in words, the nearest texts out

```sh
npm install kci-vec @huggingface/transformers
```

```js
const { TextIndex } = require('kci-vec');

const ix = new TextIndex();
await ix.add(['Paid leave: 10 days are granted after six months of service.',
              'Expense reports close at the end of the month.'],
             { ids: ['leave', 'expense'], fields: [{ year: 2025 }, { year: 2024 }] });
const hits = await ix.search('how many days off do I get', 3);   // [{ id, score, text, span, fields }], best first
ix.save('my_index', 'a passphrase');                             // a folder; without the key nothing in it is readable
const again = TextIndex.load('my_index', 'a passphrase');
```

- The language model (`intfloat/multilingual-e5-small`, MIT; it reads Japanese, English and many other languages) runs
  on this machine through the package `@huggingface/transformers`. The first use downloads it (about 500 MB); after
  that nothing leaves the machine.
- A long text is cut into parts and every part is indexed, so the end of a long text is found too. A hit's `text` is
  the part that matched, `span` its place in the whole text (`get(id)` gives the whole text).
- It is a small model: it finds texts that say the same in other words, but not always (a synonym it does not know,
  a question in another language than the text). For better answers give a function of your own, for example one
  that calls an embedding service:

```js
const ix = new TextIndex({ embed: async (texts, isQuery) => vectorsFromYourModel(texts) });   // one vector per text
```

| Call | What it does |
|---|---|
| `new TextIndex({ model, embed, lang, chunk })` | `model`: another model of the hub in ONNX form. `embed`: your own function instead. `lang`: `'ja'` or `'en'` (taken from the first texts when left out; it sets the length of the parts). `chunk`: that length in characters (0 = never cut) |
| `await add(texts, { ids, fields, replace })` | `ids` left out: `'1'`, `'2'`, ... An id that is already there is refused unless `replace: true`. A call that throws has added nothing |
| `await search(question, k, { where, filter })` | best first; a text is answered once, by its best part. `where`: a condition on the fields (below); `filter`: the ids that may be answered |
| `await searchWithin(question, score, { where, filter, limit, minScore })` | every text at least as alike as `score`, best first, none missed: as many as there are (how many past cases were like this one). `score: 'auto'` puts the line where the scores drop the most; with `minScore` it can answer `[]` (nothing alike) |
| `await chooseLine(alike, unlike)` | the `score` for `searchWithin` that best parts your examples, pairs `[question, id]`: `{ line, right, total }` |
| `get(id)`, `has(id)`, `delete(id)`, `forget(ids)`, `ids()`, `size`, `model`, `lang` | |
| `save(dir, key)`, `TextIndex.load(dir, key, { embed })` | the folder is the one the Python client writes for `TextIndex("en", mode="dense")` with string ids: with the default model either opens the other's. An index made with your own function needs it again at `load` |

Searching by words and the two together (hybrid) are in the Python client only.

`KciVec` has `searchWithin(query, score, { filter, limit, minScore })` too: every row at least as near as `score`
(for `'l2'` the squared distance at most `score`), none missed.

Fields beside the vectors (genre, year, owner ...): keep them yourself, ask by a condition.

```js
const { KciVec, where } = require('kci-vec');

const fields = new Map([[1, { genre: 'scifi', year: 2004 }], [2, { genre: 'crime', year: 2011 }], [3, { genre: 'scifi', year: 2019 }]]);
const hits = v.search([1, 0, 0], 2, { filter: where.ids(fields, { genre: 'scifi', year: { $gte: 2010 } }) });
```

Comparisons: `$eq` `$ne` `$gt` `$gte` `$lt` `$lte` `$in` `$nin` `$contains` `$exists`; `$and`, `$or`, `$not` combine
conditions. A field name that no record has throws (a mistyped name would otherwise answer nothing).

Limits

- Ids are whole numbers from 0. Above 2^53 - 1 give BigInt and make the index with `{ bigint: true }`.
- `knnGraph`, `compact`, `shrink` and `save` block the event loop while they run; the build and the search have async forms.
- One index belongs to one JavaScript thread (the main thread or one worker). While `searchAsync` calls are under way the index cannot be changed.
- A filter is a set of ids, not a function; the fields themselves are not stored in the index or its file.
- The partitioned lists, the settings of the quantized graph, and the word search and hybrid search of the Python client's text layer are not here.
- A file saved here is read by the Python client and the other way round (the same format and keys).
- Marked experimental: names and defaults may still change.

From the source repository (the folder `clients/node`):

```sh
npm install        # fetches node-api-headers (headers for the build) and builds build/kci_vec.node
node test.js       # needs gcc (MinGW-w64 on Windows) or cc for the build; "node build.js" builds again
node test_store.js
node test_text.js   # TextIndex with a small embedding function made for the test (no model needed)
node test_fuzz.js  # random indexes and changes, every answer against the exact one (about a minute)
```

There the examples read `require('./index.js')`. `npm pack` makes the package (it carries the C sources).
