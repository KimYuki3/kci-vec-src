# kci-vec for Node.js (experimental)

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
| `build({ threads })`, `buildAsync({ threads })` | `build` blocks until done; `buildAsync` returns a Promise and leaves the event loop free |
| `search(query, k, { filter, ef, rerankN, method, threads })` | `[{ id, score }]`, best first. `filter`: the ids that may be answered (array, typed array, Set) |
| `searchAsync(query, k, { ... })` | the same as a Promise, on a worker thread; several may run at once |
| `where.ids(fieldsById, condition)` | the ids whose fields pass a condition, to give as `filter` (below) |
| `insert(id, vec)`, `delete(id)`, `compact()` | change a built index. `delete` returns false when the id is not there (or already deleted); after `add()` on a built index it throws until `build()`, as `search` does |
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
| `get(id)`, `has(id)`, `delete(id)`, `ids()`, `size`, `dim`, `metric` | |
| `save(dir, key)`, `Store.load(dir, key)` | the folder is the one the Python client writes for `TextIndex(mode="dense", dense="vectors")` with string ids: either opens the other's |

No language model runs in the Node client: texts are kept and returned, not read.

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
- `knnGraph`, `compact` and `save` block the event loop while they run; the build and the search have async forms.
- One index belongs to one JavaScript thread (the main thread or one worker). While `searchAsync` calls are under way the index cannot be changed.
- A filter is a set of ids, not a function; the fields themselves are not stored in the index or its file.
- The partitioned lists, the quantized graph and the text layer of the Python client are not here.
- A file saved here is read by the Python client and the other way round (the same format and keys).
- Marked experimental: names and defaults may still change.

From the source repository (the folder `clients/node`):

```sh
npm install        # fetches node-api-headers (headers for the build) and builds build/kci_vec.node
node test.js       # needs gcc (MinGW-w64 on Windows) or cc for the build; "node build.js" builds again
node test_store.js
node test_fuzz.js  # random indexes and changes, every answer against the exact one (about a minute)
```

There the examples read `require('./index.js')`. `npm pack` makes the package (it carries the C sources).
