'use strict';
// sqlite-kcivec for Node.js: the loadable SQLite extension and the two calls of the sqlite-vec package.
//   const kcivec = require('sqlite-kcivec');    // was: require('sqlite-vec')
//   kcivec.load(db);                            // better-sqlite3, node:sqlite (allowExtension: true), bun:sqlite
//   db.exec('create virtual table docs using kcivec(embedding float[384])');   // was: using vec0(...)
const path = require('path');
const fs = require('fs');

const EXT = { win32: 'dll', darwin: 'dylib' }[process.platform] || 'so';

function getLoadablePath() {
  const dir = path.join(__dirname, 'prebuilds', process.platform + '-' + process.arch);
  const file = path.join(dir, 'kcivec.' + EXT);
  if (!fs.existsSync(file)) {
    throw new Error('kcivec: no library for ' + process.platform + '-' + process.arch + ' in this package (looked for ' + file + ')');
  }
  return file;
}

// opts.vec0: this connection also takes USING vec0(...) as a kcivec table (SQL written for sqlite-vec runs unchanged).
function load(db, opts) {
  if (!db || typeof db.loadExtension !== 'function') throw new TypeError('kcivec.load: give a database that has loadExtension()');
  db.loadExtension(getLoadablePath());
  if (opts && opts.vec0) db.exec('select kcivec_as_vec0()');
}

// A list of numbers as the float32 blob the tables take.
function serializeFloat32(vector) {
  const f = vector instanceof Float32Array ? vector : Float32Array.from(vector);
  // a Buffer where there is one: better-sqlite3 binds a Buffer as a blob, node:sqlite and bun:sqlite take it as the Uint8Array it is
  return typeof Buffer !== 'undefined' ? Buffer.from(f.buffer, f.byteOffset, f.byteLength) : new Uint8Array(f.buffer, f.byteOffset, f.byteLength);
}

module.exports = { getLoadablePath, load, serializeFloat32 };
