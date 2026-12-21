'use strict';
// The package with other SQLite drivers: node test_drivers.js better-sqlite3   |   bun test_drivers.js bun
const assert = require('assert');
const kcivec = require('sqlite-kcivec');
const which = process.argv[2];
let db;
if (which === 'better-sqlite3') { const Database = require('better-sqlite3'); db = new Database(':memory:'); }
else if (which === 'bun') { const { Database } = require('bun:sqlite'); db = new Database(':memory:'); }
else throw new Error('better-sqlite3 or bun');
kcivec.load(db, { vec0: true });
db.exec('create virtual table docs using vec0(id integer primary key, embedding float[4], lang text)');
const ins = db.prepare('insert into docs(id, embedding, lang) values (?, ?, ?)');
[[1, [1, 0, 0, 0], 'en'], [2, [0, 1, 0, 0], 'ja'], [3, [0.9, 0.1, 0, 0], 'ja']].forEach(([id, v, lang]) => ins.run(id, kcivec.serializeFloat32(v), lang));
const q = kcivec.serializeFloat32([1, 0, 0, 0]);
assert.deepStrictEqual(db.prepare('select id from docs where embedding match ? and k = 2').all(q).map((x) => x.id), [1, 3]);
assert.deepStrictEqual(db.prepare("select id from docs where embedding match ? and lang = 'ja' order by distance limit 1").all(q).map((x) => x.id), [3]);
assert.strictEqual(db.prepare('select vec_length(embedding) as n from docs where id = 2').get().n, 4);
console.log(db.prepare('select kcivec_version() as v').get().v, which, process.platform + '-' + process.arch, 'DRIVER OK');
