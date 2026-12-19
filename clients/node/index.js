'use strict';
// KCI-Vec for Node.js. The addon (kci_vec_node.c) hands the calls to kci_vec.c; the defaults here follow
// the Python client: with nothing else given a search misses no row (the exact answer) while the floats are kept.
const fs = require('fs');
const path = require('path');

// A binary that is there but does not load (a ready-made one on a system it was not built for) is passed
// over and the next place is tried; the error names each place and why.
function addon() {
  const tried = [];
  for (const p of [process.env.KCI_VEC_NODE,
                   path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, 'kci_vec.node'),
                   path.join(__dirname, 'build', 'kci_vec.node')]) {
    if (!p) continue;
    if (!fs.existsSync(p)) { tried.push(p + ' (not there)'); continue; }
    try { return require(p); } catch (e) { tried.push(p + ' (' + String(e && e.message).split('\n')[0] + ')'); }
  }
  throw new Error('kci-vec: the native part could not be loaded (run "node build.js" in the package folder; it needs gcc / cc). Looked at: ' + tried.join('; '));
}
const lib = addon();

const METRICS = ['cosine', 'l2', 'ip'];
const MAX_U64 = (1n << 64n) - 1n;
const EXACT_FLOATS = 1e7;        // count x dim up to which the exact answer may scan the floats
const EXACT_ONE_THREAD = 4e7;    // up to here the exact answer runs on one thread
const KNN_EXACT = 2e13;          // knnGraph: exact while count x count x dim is at most this

function id1(x, what) {
  if (typeof x === 'bigint') {
    if (x < 0n || x > MAX_U64) throw new RangeError(`${what}: id ${x} is outside 0 .. 2^64 - 1`);
    return x;
  }
  if (typeof x === 'number' && Number.isSafeInteger(x) && x >= 0) return BigInt(x);
  throw new TypeError(`${what}: an id must be a whole number (a number up to 2^53 - 1, or a BigInt up to 2^64 - 1), not ${String(x)}`);
}
function ids64(ids, what) {
  if (ids instanceof BigUint64Array) return ids;
  if (ids == null || typeof ids[Symbol.iterator] !== 'function' || typeof ids === 'string') throw new TypeError(`${what}: the ids must be an array, a typed array or a Set`);
  const a = Array.isArray(ids) || ArrayBuffer.isView(ids) ? ids : Array.from(ids);
  const out = new BigUint64Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = id1(a[i], what);
  return out;
}
// for searchWithin (here and in text.js), as the Python client
const plain = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
function bandOf(b, what) {
  if (b === undefined || b === null) return 0.1;
  if (typeof b !== 'number' || !Number.isFinite(b) || b < 0) throw new RangeError(`${what}: band must be a finite number, 0 or more`);
  return b;
}
function gapCut(scores) {        // how many of these scores (best first, larger = nearer) to keep: up to the largest drop
  if (scores.length < 2) return scores.length;
  let at = 0;
  for (let i = 1; i < scores.length - 1; i++) if (scores[i] - scores[i + 1] > scores[at] - scores[at + 1]) at = i;
  return at + 1;
}
function int1(x, what, lo, hi) {
  if (typeof x !== 'number' || !Number.isInteger(x) || x < lo || x > hi) throw new RangeError(`${what} must be a whole number ${lo} .. ${hi}, not ${String(x)}`);
  return x;
}
function row(v, dim, what) {
  let a;
  if (v instanceof Float32Array) a = v;
  else if (Array.isArray(v) || v instanceof Float64Array) a = Float32Array.from(v);
  else throw new TypeError(`${what}: a vector must be a Float32Array, a Float64Array or an array of numbers`);
  if (a.length !== dim) throw new RangeError(`${what}: the vector has ${a.length} numbers, the index has ${dim} dimensions`);
  for (let i = 0; i < dim; i++) if (!Number.isFinite(a[i])) throw new RangeError(`${what}: the vector has a NaN or an infinity (at ${i})`);
  return a;
}
function keyBytes(key) {
  if (key == null || key === '' || key.length === 0) return null;
  if (typeof key === 'string') return new Uint8Array(Buffer.from(key, 'utf8'));
  if (key instanceof Uint8Array) return new Uint8Array(key.buffer, key.byteOffset, key.length);   // a Buffer too
  throw new TypeError('the key must be a string, a Buffer or a Uint8Array');
}
function fileEncrypted(p) {            // true / false as the header says, null when it cannot be read (load then says why)
  let fd;
  try {
    fd = fs.openSync(p, 'r');
    const h = Buffer.alloc(12);
    if (fs.readSync(fd, h, 0, 12, 0) < 12 || h.toString('latin1', 0, 4) !== 'KCIV') return null;
    return (h.readUInt32LE(8) & 1) === 1;
  } catch (e) {
    return null;
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
  }
}

class KciVec {
  #h; #big; #rerank; #warnedI8 = false;

  /** new KciVec(dim, { metric: 'cosine' | 'l2' | 'ip', M: 16, efc: 200, rerank: 200, maxNorm: 0, dedup: false, bigint: false }) */
  constructor(dim, opts = {}) {
    if (dim && dim.__handle !== undefined) {            // from load()
      this.#h = dim.__handle; this.#big = !!opts.bigint; this.#rerank = opts.rerank === undefined ? 100 : int1(opts.rerank, 'rerank', 0, 32767);
      return;
    }
    int1(dim, 'dim', 1, 65536);
    const metric = opts.metric === undefined ? 'cosine' : opts.metric;
    if (!METRICS.includes(metric)) throw new RangeError("metric must be 'cosine', 'l2' or 'ip'");
    const M = opts.M === undefined ? 16 : int1(opts.M, 'M', 2, 256);
    const efc = opts.efc === undefined ? 200 : int1(opts.efc, 'efc', 1, 32767);
    this.#rerank = opts.rerank === undefined ? 200 : int1(opts.rerank, 'rerank', 0, 32767);
    const mx = opts.maxNorm === undefined ? 0 : opts.maxNorm;
    if (typeof mx !== 'number' || !(mx >= 0)) throw new RangeError('maxNorm must be 0 or more');
    this.#big = !!opts.bigint;
    this.#h = lib.create(dim, M, efc, METRICS.indexOf(metric), mx, this.#rerank > 0, !!opts.dedup);
  }

  #info() { const x = lib.info(this.#live()); return { count: x[0], dim: x[1], metric: x[2], built: x[3] !== 0, flat: x[3] === 2, floats: x[4] === 1, proof: x[5] === 1, ef: x[6], rerank: x[7], unreached: x[8], rows: x[9] > 0, fixed: x[10] !== 0 }; }
  // after shrink(), or an index loaded from such a file: said in words, before anything is tried
  #changeable(what) { if (this.#info().fixed) throw new Error(`${what}: the index is search-only (shrink()); change the full index instead`); }
  #live() { if (!this.#h) throw new Error('kci_vec: the index is closed'); return this.#h; }
  #id(b) {
    if (this.#big) return b;
    if (b > 9007199254740991n) throw new RangeError(`kci_vec: id ${b} does not fit a number; make the index with { bigint: true }`);
    return Number(b);
  }

  get count() { return this.#info().count; }
  get dim() { return this.#info().dim; }
  get metric() { return METRICS[this.#info().metric]; }
  get isBuilt() { return this.#info().built; }
  get closed() { return !this.#h; }

  /** Add one vector (before build). The same id again replaces the earlier one at the build. */
  add(id, vec) {
    const d = this.dim;
    this.#rows(new BigUint64Array([id1(id, 'add')]), row(vec, d, 'add'), false, 'add');
  }

  /** Add many: ids (array / typed array) and rows (an array of vectors, or one Float32Array of ids.length x dim numbers). */
  addMany(ids, rows) {
    const d = this.dim, u = ids64(ids, 'addMany');
    let x;
    if (rows instanceof Float32Array) {
      x = rows;
      for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) throw new RangeError(`addMany: row ${Math.floor(i / d)} has a NaN or an infinity; nothing was added`);
    } else if (Array.isArray(rows)) {
      x = new Float32Array(rows.length * d);
      for (let i = 0; i < rows.length; i++) x.set(row(rows[i], d, `addMany (row ${i})`), i * d);
    } else throw new TypeError('addMany: rows must be an array of vectors or a Float32Array');
    if (x.length !== u.length * d) throw new RangeError(`addMany: ${u.length} ids but ${x.length / d} rows of ${d} numbers`);
    this.#rows(u, x, false, 'addMany');
    return u.length;
  }

  #rows(u, x, ins, what) {
    this.#changeable(what);
    const r = lib.add(this.#live(), u, x, ins);
    if (r >= 0) return;
    if (r <= -2e9) throw new Error(`${what}: the index keeps no floats (rerank: 0); insert needs them`);
    const i = -r - 1, m = this.metric;
    throw new Error(`${what}: row ${i} (id ${u[i]}) was refused` + (m === 'l2' ? ' (l2: longer than maxNorm, or than the vectors at the build?)' : m === 'ip' ? ' (ip: longer than the longest vector at the build?)' : '')
                    + (i ? `; the ${i} rows before it were added` : ''));
  }

  #flat(opts) {
    if (opts.graph === undefined || opts.graph === true) return 0;
    if (opts.graph !== false) throw new TypeError(`build: graph must be true or false, not ${opts.graph}`);
    const inf = this.#info();
    if (inf.count && !inf.floats) throw new Error('build: graph: false needs the floats (rerank above 0 at creation)');
    return 1;
  }
  #built(r) {
    if (r[3] > 0) process.emitWarning(`kci_vec: ${r[3]} rows cannot be reached by the graph search after this build (the exact search still finds them)`);
    if (r[1] > 0 && r[2] < 0.97) process.emitWarning(`kci_vec: at the widest search tried (ef ${r[1]}) the index finds ${(100 * r[2]).toFixed(1)} % of the true 10 nearest of its own vectors; a graph search will miss some. A larger M at creation, or ef / rerankN at search, raise it.`);
    return r[0];
  }
  /**
   * Build the index. Returns the seconds it took. Blocks until done: see buildAsync. threads: 0 = all cores.
   * graph: false: no graph, only what the exact answer needs. search() with nothing else given returns the
   * same either way; the build takes a fraction of the time. method 'graph' is then refused and ef is not used. Needs
   * the floats (rerank above 0). build() later makes the graph.
   */
  build(opts = {}) {
    this.#changeable('build');
    return this.#built(lib.build(this.#live(), opts.threads === undefined ? 0 : int1(opts.threads, 'threads', 0, 1024), this.#rerank, this.#flat(opts)));
  }
  /** As build(), on a worker thread: a Promise of the seconds. Until it settles every other call on this index throws. */
  async buildAsync(opts = {}) {
    this.#changeable('buildAsync');
    return this.#built(await lib.buildAsync(this.#live(), opts.threads === undefined ? 0 : int1(opts.threads, 'threads', 0, 1024), this.#rerank, this.#flat(opts)));
  }

  /**
   * The k best as [{ id, score }], best first (score: cosine, squared distance for 'l2', dot product for 'ip').
   * With nothing else given no row is missed while the floats are kept. opts: ef / rerankN (the graph's knobs),
   * filter (ids that may be answered: array, typed array or Set), method 'auto' | 'graph' | 'exact', threads.
   */
  search(query, k = 10, opts = {}) {
    const p = this.#plan(query, k, opts);
    return p ? this.#hits(lib.search(...p), p[3]) : [];
  }
  /** As search(), on a worker thread: a Promise of the hits. Several may run at once; until all have settled the calls that change the index (add, insert, delete, compact, build, close) throw. */
  async searchAsync(query, k = 10, opts = {}) {
    const p = this.#plan(query, k, opts);
    return p ? this.#hits(await lib.searchAsync(...p), p[3]) : [];
  }

  /**
   * Every row at least as near as score, best first, none missed: score >= score for 'cosine' and 'ip',
   * the squared distance <= score for 'l2'. No k to choose: the answer's length is how many rows are that alike.
   * score: 'auto' ('cosine' only) puts the line where the scores drop the most, between the nearest row and opts.band
   * (0.1) below it. opts: filter (as in search), limit (at most this many), minScore (with 'auto': nothing below it,
   * [] when even the nearest row is below it). As search_within() of the Python client.
   */
  searchWithin(query, score, opts = {}) {
    if (!plain(opts)) throw new TypeError('searchWithin: the options must be an object such as { limit: 100 }');
    const band = bandOf(opts.band, 'searchWithin');
    const auto = score === 'auto';
    if (!auto && (typeof score !== 'number' || !Number.isFinite(score))) throw new TypeError("searchWithin: score must be a finite number or 'auto'");
    let minScore = null;
    if (opts.minScore != null) {
      if (typeof opts.minScore !== 'number' || !Number.isFinite(opts.minScore)) throw new TypeError('searchWithin: minScore must be a finite number');
      if (!auto) throw new RangeError("searchWithin: minScore is for score 'auto' (else give the line as score)");
      minScore = opts.minScore;
    }
    const limit = opts.limit == null ? null : int1(opts.limit, 'limit', 1, 16000000);
    const inf = this.#info();
    if (auto && inf.metric !== 0) throw new RangeError("searchWithin: score 'auto' is for the cosine index only");
    const n = inf.count;
    if (n === 0) return [];
    const near = inf.metric === 1 ? (x) => x <= score : (x) => x >= score;
    const so = { method: 'exact' };
    if (opts.filter != null) so.filter = opts.filter;
    if (opts.threads !== undefined) so.threads = opts.threads;
    // 64 rows, then 16 times as many while the last still passes (one exact pass costs little more for more rows)
    const grow = (ok, cap, hits) => {
      let k = Math.min(cap, 64);
      if (!hits) hits = this.search(query, k, so);
      while (hits.length >= k && ok(hits[hits.length - 1].score) && k < cap) { k = Math.min(k * 16, cap); hits = this.search(query, k, so); }
      return hits;
    };
    if (auto) {
      const first = this.search(query, Math.min(n, 64), so);
      if (!first.length || (minScore !== null && first[0].score < minScore)) return [];
      const line = first[0].score - band;
      const hits = grow((x) => x >= line, n, first);
      let m = 0;
      while (m < hits.length && hits[m].score >= line) m++;
      let rows = hits.slice(0, hits.length > m ? Math.min(m, gapCut(hits.slice(0, m + 1).map((h) => h.score))) : m);
      if (minScore !== null) rows = rows.filter((h) => h.score >= minScore);
      return limit === null ? rows : rows.slice(0, limit);
    }
    const cap = limit === null ? n : Math.min(n, limit);
    return grow(near, cap).filter((h) => near(h.score)).slice(0, cap);
  }

  // the arguments of the addon's search for this question, or null when the answer is [] without asking
  #plan(query, k, opts) {
    const inf = this.#info();
    int1(k, 'k', 0, 16000000);
    const q = row(query, inf.dim, 'search');
    // as the Python client: cosine has no answer for a query with no direction. 'l2' and 'ip' answer it.
    if (inf.metric === 0 && !q.some((x) => x !== 0)) throw new RangeError('search: the query is all zeros: it has no direction for the cosine index');
    const method = opts.method === undefined ? 'auto' : opts.method;
    if (!['auto', 'graph', 'exact'].includes(method)) throw new RangeError("method must be 'auto', 'graph' or 'exact'");
    const ef0 = opts.ef === undefined ? null : int1(opts.ef, 'ef', 1, 32767);
    const rn0 = opts.rerankN === undefined ? null : int1(opts.rerankN, 'rerankN', 0, 32767);
    let f = null;
    if (opts.filter != null) {
      f = ids64(opts.filter, 'filter').slice().sort();
      if (f.length === 0) return null;
    }
    if (k === 0 || inf.count === 0) return null;
    if (!inf.built) throw new Error('kci_vec: the index is not built (call build() after adding; insert() adds to a built index)');
    // as the Python client: an index without the floats (rerank: 0) ranks on its 1-byte rows and can miss
    // rows; said once an index, at its first search.
    if (!inf.floats && !inf.rows && !this.#warnedI8) {
      this.#warnedI8 = true;
      process.emitWarning('kci_vec: this index keeps no floats (rerank: 0): a search can miss rows the floats would rank in; give rerank above 0 at creation for the exact answer');
    }
    const cells = inf.count * inf.dim, big = cells > EXACT_ONE_THREAD;
    const small = inf.floats ? (cells <= EXACT_FLOATS || inf.proof) : cells <= EXACT_FLOATS;
    if (inf.flat && method === 'graph') throw new Error("search: this index was built without a graph ({ graph: false }); call build()");
    let exact = method === 'exact' || inf.flat;
    if (method === 'auto' && !exact) {
      if (small && !(big && (ef0 !== null || rn0 !== null))) exact = true;
      else if (f && inf.floats && f.length * inf.dim <= EXACT_FLOATS) exact = true;      // few ids pass: compare with each of them
    }
    if (exact) {
      const th = opts.threads === undefined ? (big ? 0 : 1) : int1(opts.threads, 'threads', 0, 1024);
      return [this.#h, q, k, 1, 0, 0, th, f];
    }
    const ef = Math.max(k, ef0 !== null ? ef0 : (inf.ef > 0 ? inf.ef : 100));
    let rn = rn0 !== null ? rn0 : (inf.floats || inf.rows ? this.#rerank : 0);   // rows: the smaller rows of shrink() (or of a file the Python client halved)
    if (inf.fixed && rn < 1) rn = k;             // a search-only index always scores its short list again
    if (rn0 === null && rn && inf.rerank > rn && ef >= inf.rerank) rn = inf.rerank;
    if (rn) rn = Math.max(rn, k);
    return [this.#h, q, k, 0, ef, rn, 0, f];
  }
  #hits(r, mode) {
    if (r[2] < 0) throw new Error(mode === 1 ? 'kci_vec: this index cannot give the exact answer' : 'kci_vec: the graph search was refused (no graph built, or out of memory)');
    const out = new Array(r[2]);
    for (let i = 0; i < r[2]; i++) out[i] = { id: this.#id(r[0][i]), score: r[1][i] };
    return out;
  }

  /** Add one vector to a built index (no build needed after it). An id that is there is replaced. */
  insert(id, vec) {
    const inf = this.#info();
    if (!inf.built) throw new Error('insert: the index is not built yet; use add() / addMany() and then build()');
    this.#rows(new BigUint64Array([id1(id, 'insert')]), row(vec, inf.dim, 'insert'), true, 'insert');
  }
  /** Remove an id from the answers. true when it was there. count stays until compact(). */
  // after add() on a built index (before the next build), refused as search() is.
  delete(id) {
    const u = id1(id, 'delete'), inf = this.#info();
    this.#changeable('delete');
    if (!inf.built && inf.count > 0) throw new Error('delete: the index is not built (call build() after adding; insert() adds to a built index); nothing was deleted');
    return lib.del(this.#h, u);
  }
  /**
   * Take ids out for good: one id or a list. Returns how many were there. delete() keeps the vector, marked,
   * in memory and in every file saved afterwards until compact(); after forget() it is in neither. Ids deleted before can
   * be given too. Hand many over at once. Files saved before still hold the vectors.
   */
  forget(ids) {
    this.#changeable('forget');
    const u = typeof ids === 'number' || typeof ids === 'bigint' ? new BigUint64Array([id1(ids, 'forget')])
      : BigUint64Array.from(ids, (x) => id1(x, 'forget'));
    const inf = this.#info();
    if (!inf.built && inf.count > 0) throw new Error('forget: the index is not built (call build() after adding); nothing was removed');
    if (u.length === 0 || inf.count === 0) return 0;
    const r = lib.forget(this.#live(), u);
    if (r < 0) throw new Error(r === -2 ? 'forget: this index cannot drop single vectors; build it again without them' : 'forget failed');
    return r;
  }
  /** Build again over the ids that are left, giving the room of the deleted ones back. Returns the count. */
  compact() { this.#changeable('compact'); return lib.compact(this.#live()); }

  /**
   * Make the built index as small as it gets, for searching only. One way: afterwards add, insert, delete,
   * compact and build throw, so save() the full index first if you may want to change it. save() then writes the small
   * index. The scores are close, not exact. Needs the floats (rerank above 0) and at least 10 dimensions. Blocks until done.
   * opts: lowBits 4 | 2 (2: a little smaller, a little less exact), threads (0 = all cores).
   */
  shrink(opts = {}) {
    const low = opts.lowBits === undefined ? 4 : opts.lowBits;
    if (low !== 2 && low !== 4) throw new RangeError('shrink: lowBits must be 2 or 4');
    const th = opts.threads === undefined ? 0 : int1(opts.threads, 'threads', 0, 1024), inf = this.#info();
    this.#changeable('shrink');
    if (!inf.built) throw new Error('shrink: the index is not built (call build() first)');
    if (!inf.floats) throw new Error('shrink: the index keeps no floats (give rerank above 0 at creation)');
    if (inf.dim < 10) throw new RangeError('shrink: needs vectors of at least 10 dimensions');
    if (lib.shrink(this.#live(), low, th) !== 0) throw new Error('shrink failed (partitioned lists in the index, or out of memory)');
  }

  /** Write the index to a file. key (a string or bytes) encrypts it. */
  save(file, key) {
    if (typeof file !== 'string') throw new TypeError('save: the path must be a string');
    if (lib.save(this.#live(), file, keyBytes(key)) !== 0) throw new Error(`save failed: cannot write ${JSON.stringify(file)}`);
  }
  /** Read an index. A wrong key, a damaged or altered file, or a plain file where a key was given: an Error. */
  static load(file, key, opts = {}) {
    if (typeof file !== 'string') throw new TypeError('load: the path must be a string');
    const kb = keyBytes(key);
    if (kb && fileEncrypted(file) === false) throw new Error('load failed: a key was given but the file is not encrypted (it may have been replaced)');
    return new KciVec({ __handle: lib.load(file, kb) }, opts);
  }

  /**
   * The k nearest other ids of every id (a kNN graph). Returns { count, k, ids, neighbors, scores }: ids is a
   * BigUint64Array of count, neighbors a BigUint64Array and scores a Float32Array of count x k (line i belongs to
   * ids[i]; 2^64 - 1 and -Infinity (l2: Infinity) where an id has fewer than k neighbours).
   * opts.exact: true = no neighbour missed, false = through the graph, default: exact while count x count x dim is
   * at most 2 x 10^13 and the floats are kept. Blocks until done.
   */
  knnGraph(k = 10, opts = {}) {
    const inf = this.#info();
    int1(k, 'k', 1, 16383);
    const ef = opts.ef === undefined ? 0 : int1(opts.ef, 'ef', 1, 32767);
    if (inf.count && !inf.built) throw new Error('kci_vec: the index is not built (call build() after adding)');
    let exact = opts.exact;
    if (exact === undefined || exact === null) exact = inf.floats && (inf.flat || inf.count * inf.count * inf.dim <= KNN_EXACT);
    else if (exact && !inf.floats) throw new Error('knnGraph: exact needs the floats (rerank above 0 at creation)');
    const r = lib.knn(this.#h, k, exact ? -1 : ef, opts.threads === undefined ? 0 : int1(opts.threads, 'threads', 0, 1024));
    if (r[3] < 0) throw new Error('knnGraph: this index cannot answer (no graph, or out of memory)');
    const n = r[3];
    return { count: n, k, ids: r[0].subarray(0, n), neighbors: r[1].subarray(0, n * k), scores: r[2].subarray(0, n * k) };
  }

  /** Free the index now (otherwise when it is collected). Calls after it throw. */
  close() { if (this.#h) { lib.close(this.#h); this.#h = null; } }
}

Object.defineProperty(KciVec, 'withinHelp', { value: { bandOf, gapCut } });     // for text.js
module.exports = { KciVec, Store: require('./store.js')(KciVec, lib, keyBytes), TextIndex: require('./text.js')(KciVec, lib, keyBytes), where: require('./where.js') };
