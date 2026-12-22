# sqlite-kcivec

Vector search inside SQLite. A loadable extension that takes the SQL of [sqlite-vec](https://github.com/asg017/sqlite-vec), built on [KCI-Vec](https://github.com/KimYuki3/kci-vec-src).

Alpha. The file format and the SQL may still change.

```
npm install sqlite-kcivec@alpha
```

```js
const Database = require('better-sqlite3');          // or node:sqlite (allowExtension: true), or bun:sqlite
const kcivec = require('sqlite-kcivec');

const db = new Database('my.db');
kcivec.load(db);

db.exec('create virtual table docs using kcivec(id text primary key, embedding float[4], lang text)');
const ins = db.prepare('insert into docs(id, embedding, lang) values (?, ?, ?)');
ins.run('a', kcivec.serializeFloat32([1, 0, 0, 0]), 'en');
ins.run('b', '[0.9, 0.1, 0, 0]', 'ja');

const q = kcivec.serializeFloat32([1, 0, 0, 0]);
console.log(db.prepare('select id, distance from docs where embedding match ? and k = 2').all(q));
console.log(db.prepare("select id from docs where embedding match ? and lang = 'ja' order by distance limit 1").all(q));
```

## Coming from sqlite-vec

Change two lines and keep the SQL:

```js
const kcivec = require('sqlite-kcivec');   // was: require('sqlite-vec')
kcivec.load(db, { vec0: true });           // was: sqliteVec.load(db)
```

With `vec0: true` the connection takes `using vec0(...)` as a kcivec table. The tables are kcivec tables: sqlite-vec cannot open them, and tables made by sqlite-vec are copied with one `insert ... select`. Do not load both extensions into one connection.

## What it does

- Vector columns `float[N]`, `int8[N]` and `bit[N]`, up to four in a table; L2, cosine and Hamming distance.
- `where embedding match ? and k = 10`, or `order by distance limit 10`.
- Other columns in the same table, with conditions (`=`, `<`, `in`, `like`, `is null`, ...) applied before the search: the k nearest among the rows that pass.
- An integer or text primary key, `rowid in (...)`, joins, `insert or replace`, transactions and rollback.
- The search is exact by default. An approximate search is one command away: `insert into docs(docs) values ('build-graph')`.
- `kcivec_search('table', 'column', ?, 10)` searches the vectors of an ordinary table, with no virtual table.
- Everything lives in the database file. An index saved next to it (`'save-index'`) is optional.
- `'forget=on'`: a deleted row leaves nothing behind. `select kcivec_key(?)`: the saved index file is encrypted and checked for changes.

## Systems

The package carries the compiled extension for Windows (x64), macOS 11 or later (Apple silicon and Intel) and Linux with glibc 2.28 or later (x86-64 and ARM64). The x86-64 builds need a processor with AVX2. Node.js 18 or later.

## Links

- Source, the full description and the tests: https://github.com/KimYuki3/kci-vec-src/tree/main/integrations/sqlite
- License: MIT
