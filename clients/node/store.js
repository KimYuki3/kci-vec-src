'use strict';
// Store: vectors of your own with string ids, a text and fields each.
// The folder a Store saves is the one the Python client writes for TextIndex(mode="dense", dense="vectors"):
// dense.kvec, meta.json, names / texts / fields as .json or, with a key, sealed as .kct. Either client opens the
// other's folder.
const fs = require('fs');
const path = require('path');
const where = require('./where.js');

const METRICS = ['cosine', 'l2', 'ip'];
const show = (x) => { try { return JSON.stringify(x); } catch (e) { return String(x); } };
const plain = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const one = (x) => typeof x === 'string' || typeof x === 'boolean' || (typeof x === 'number' && Number.isFinite(x));

function checkFields(rec, what) {
  if (!plain(rec)) throw new TypeError(`${what}: the fields of one record must be an object such as { genre: 'scifi' }, not ${show(rec)}`);
  for (const [key, x] of Object.entries(rec)) {
    if (!key || key.startsWith('$')) throw new RangeError(`${what}: a field name must not be empty or start with $ (${show(key)})`);
    if (!(x === null || one(x) || (Array.isArray(x) && x.every(one)))) {
      throw new TypeError(`${what}, field ${show(key)}: a value must be a string, a number, true / false, null or an array of those, not ${show(x)}`);
    }
  }
}

module.exports = (KciVec, lib, keyBytes) => class Store {
  #vec = null; #metric; #meta = null;
  #num = new Map(); #name = new Map();            // string id -> number inside, and back
  #row = new Map(); #doc = new Map();             // number inside -> row of the index, and back
  #texts = new Map(); #fields = new Map();
  #next = 0; #rowNext = 0;

  /** new Store({ metric: 'cosine' | 'l2' | 'ip' }). The length of the vectors is that of the first one added. */
  constructor(opts = {}) {
    const metric = opts.metric === undefined ? 'cosine' : opts.metric;
    if (!METRICS.includes(metric)) throw new RangeError("metric must be 'cosine', 'l2' or 'ip'");
    this.#metric = metric;
  }

  get size() { return this.#num.size; }
  get dim() { return this.#vec ? this.#vec.dim : 0; }
  get metric() { return this.#metric; }
  ids() { return Array.from(this.#num.keys()); }
  has(id) { return this.#num.has(id); }
  /** { text, fields } of an id, or null. */
  get(id) {
    const d = this.#num.get(id);
    return d === undefined ? null : { text: this.#texts.get(d) ?? '', fields: { ...(this.#fields.get(d) || {}) } };
  }

  // no graph: every search here asks for the exact answer, so the graph was made and never used
  #ready() { if (this.#vec && !this.#vec.isBuilt) this.#vec.build({ graph: false }); }

  /**
   * Add records: [{ id: 'doc-1', vector: [...], text: '...', fields: { year: 2004 } }, ...]. text and fields may be
   * left out. An id that is already there is refused unless { replace: true } (then the new record stands in its
   * place). Everything is checked first: a call that throws has added nothing. Returns the ids.
   */
  add(records, opts = {}) {
    if (!Array.isArray(records)) throw new TypeError('add: give an array of records such as [{ id, vector, text, fields }]');
    if (!records.length) return [];
    const seen = new Set(), rows = [];
    let dim = this.dim;
    records.forEach((r, i) => {
      const what = `add (record ${i})`;
      if (!plain(r)) throw new TypeError(`${what}: a record must be an object { id, vector, text, fields }`);
      if (typeof r.id !== 'string' || !r.id) throw new TypeError(`${what}: the id must be a string that is not empty, not ${show(r.id)}`);
      if (seen.has(r.id)) throw new RangeError(`${what}: the id ${show(r.id)} is given twice in this call`);
      seen.add(r.id);
      if (this.#num.has(r.id) && !opts.replace) throw new RangeError(`${what}: the id ${show(r.id)} is already in the store ({ replace: true } replaces it)`);
      let v = r.vector;
      if (v instanceof Float32Array) v = Float32Array.from(v);
      else if (Array.isArray(v) || v instanceof Float64Array) v = Float32Array.from(v);
      else throw new TypeError(`${what}: vector must be a Float32Array, a Float64Array or an array of numbers`);
      if (!v.length) throw new RangeError(`${what}: the vector is empty`);
      if (!dim) dim = v.length;
      if (v.length !== dim) throw new RangeError(`${what}: the vector has ${v.length} numbers, the others ${dim}`);
      if (!v.every(Number.isFinite)) throw new RangeError(`${what}: the vector has a NaN or an infinity`);
      if (this.#metric === 'cosine' && !v.some((x) => x !== 0)) throw new RangeError(`${what}: the vector is all zeros: it has no direction to compare by cosine`);
      if (r.text !== undefined && r.text !== null && typeof r.text !== 'string') throw new TypeError(`${what}: text must be a string`);
      if (r.fields !== undefined && r.fields !== null) checkFields(r.fields, what);
      rows.push({ id: r.id, v, text: r.text ?? '', fields: r.fields ? JSON.parse(JSON.stringify(r.fields)) : null });
    });
    if (!this.#vec) this.#vec = new KciVec(dim, { metric: this.#metric, rerank: 200 });
    const old = rows.filter((r) => this.#num.has(r.id));
    if (old.length) { this.#ready(); for (const r of old) this.#vec.delete(this.#row.get(this.#num.get(r.id))); }
    const built = this.#vec.isBuilt;
    for (const r of rows) {
      let d = this.#num.get(r.id);
      if (d === undefined) { d = this.#next++; this.#num.set(r.id, d); this.#name.set(d, r.id); }
      else this.#doc.delete(this.#row.get(d));
      const row = this.#rowNext++;
      if (built) this.#vec.insert(row, r.v); else this.#vec.add(row, r.v);
      this.#row.set(d, row); this.#doc.set(row, d); this.#texts.set(d, r.text);
      if (r.fields && Object.keys(r.fields).length) this.#fields.set(d, r.fields); else this.#fields.delete(d);
    }
    return rows.map((r) => r.id);
  }

  /** Take a record out. true when it was there. */
  delete(id) {
    const d = this.#num.get(id);
    if (d === undefined) return false;
    this.#ready();
    const row = this.#row.get(d);
    this.#vec.delete(row);
    this.#num.delete(id); this.#name.delete(d); this.#row.delete(d); this.#doc.delete(row); this.#texts.delete(d); this.#fields.delete(d);
    return true;
  }

  /**
   * Take records out for good: one id or a list. Returns how many were there. delete() only marks the
   * vectors: they stay in memory and in the folder a later save() writes. After forget() and save() the folder holds
   * nothing of them. What was deleted earlier goes too, so forget() without ids cleans up after delete(). A folder
   * saved before still holds them.
   */
  forget(ids = []) {
    const list = new Set(typeof ids === 'string' ? [ids] : ids);
    for (const id of list) if (typeof id !== 'string') throw new TypeError(`forget: an id must be a string, not ${show(id)}`);
    let n = 0;
    for (const id of list) if (this.delete(id)) n++;
    if (!this.#vec) return n;
    if (!this.#num.size) { this.#vec.close(); this.#vec = null; return n; }
    const gone = [];
    for (let row = 0; row < this.#rowNext; row++) if (!this.#doc.has(row)) gone.push(row);
    if (gone.length) { this.#ready(); this.#vec.forget(gone); }
    return n;
  }

  /**
   * The k nearest records to a vector: [{ id, score, text, fields }], best first (cosine and ip: larger = nearer;
   * l2: the squared distance, smaller = nearer). opts.where: a condition on the fields ({ year: { $gte: 2000 } },
   * see where.js); opts.filter: the ids that may be answered (an array or a Set). With both, a record must pass both.
   * A field name that no record has throws.
   */
  search(vector, k = 5, opts = {}) {
    if (typeof k !== 'number' || !Number.isInteger(k) || k < 1) throw new RangeError(`search: k must be a whole number from 1, not ${String(k)}`);
    let rows = null;
    if (opts.filter != null) {
      if (typeof opts.filter === 'string' || typeof opts.filter[Symbol.iterator] !== 'function') throw new TypeError('search: filter must be an array or a Set of ids');
      rows = [];
      for (const id of new Set(opts.filter)) { const d = this.#num.get(id); if (d !== undefined) rows.push(this.#row.get(d)); }
    }
    if (opts.where != null) {
      const by = new Map();
      for (const [d, row] of this.#row) by.set(row, this.#fields.get(d) || {});
      const pass = new Set(where.ids(by, opts.where));
      rows = rows === null ? Array.from(pass) : rows.filter((r) => pass.has(r));
    }
    if (!this.#vec || !this.#num.size) return [];
    const q = vector instanceof Float32Array ? vector : (Array.isArray(vector) || vector instanceof Float64Array) ? Float32Array.from(vector) : null;
    if (!q) throw new TypeError('search: the vector must be a Float32Array, a Float64Array or an array of numbers');
    if (q.length !== this.dim) throw new RangeError(`search: the vector has ${q.length} numbers, those in the store ${this.dim}`);
    if (rows !== null && !rows.length) return [];
    this.#ready();
    const hits = this.#vec.search(q, Math.min(k, this.#num.size), rows === null ? {} : { filter: rows });
    const out = [];
    for (const h of hits) {
      const d = this.#doc.get(Number(h.id));
      if (d !== undefined) out.push({ id: this.#name.get(d), score: h.score, text: this.#texts.get(d) ?? '', fields: { ...(this.#fields.get(d) || {}) } });
    }
    return out;
  }

  /**
   * Write the store into the folder dir. key (a passphrase): the index, the ids, the texts and the fields are
   * encrypted; without it they are readable. meta.json stays readable either way (settings and counts, no text, no id).
   */
  save(dir, key) {
    if (typeof dir !== 'string' || !dir) throw new TypeError('save: the folder must be a string');
    if (!this.#num.size) throw new Error('save: the store is empty');
    const kb = keyBytes(key);
    this.#ready();
    fs.mkdirSync(dir, { recursive: true });
    this.#vec.save(path.join(dir, 'dense.kvec'), kb);
    const put = (base, obj) => {
      for (const ext of ['.json', '.kct']) fs.rmSync(path.join(dir, base + ext), { force: true });    // never leave an older copy, a plain one least of all
      if (obj === null) return;
      const raw = new Uint8Array(Buffer.from(JSON.stringify(obj), 'utf8'));
      fs.writeFileSync(path.join(dir, base + (kb ? '.kct' : '.json')), kb ? lib.seal(raw, kb) : raw);
    };
    const byD = (m) => Object.fromEntries(Array.from(m.entries()).sort((a, b) => a[0] - b[0]).map(([d, x]) => [String(d), x]));
    put('texts', byD(this.#texts));
    put('fields', this.#fields.size ? byD(this.#fields) : null);
    put('names', byD(this.#name));
    const ds = Array.from(this.#name.keys()).sort((a, b) => a - b);
    const meta = {
      lang: 'ja', w_dense: 0.4, sparse: null, sparse_dim: null, chunk: 0, dense_chunk: 0, overlap: null, dedup: false, phrase: false,
      phrase_depth: 1000, phrase_stop: [], phrase_common: null, ...(this.#meta || {}),
      format: 5, names: true, fields: this.#fields.size > 0, mode: 'dense', blocks: false, sparse_blocks: false, next: this.#next, ids: ds, texts: true,
      encrypted: !!kb, dense: 'vectors', row_next: this.#rowNext, sparse_state: false,
      rows: ds.map((d) => [this.#row.get(d), d, 0, Array.from(this.#texts.get(d) ?? '').length, 'b']).sort((a, b) => a[0] - b[0]),
    };
    fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta));
  }

  /** Open a saved store (also one saved by the Python client with dense="vectors" and string ids). */
  static load(dir, key) {
    if (typeof dir !== 'string' || !dir) throw new TypeError('load: the folder must be a string');
    let meta;
    try { meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8')); } catch (e) {
      throw new Error(`load: ${show(dir)} is not a saved store (meta.json ${e.code === 'ENOENT' ? 'is missing' : 'cannot be read'})`);
    }
    if (!plain(meta) || !Array.isArray(meta.ids) || !Array.isArray(meta.rows)) throw new Error('load: meta.json is damaged');
    if (!(meta.format <= 6)) throw new Error(`load: this folder was written by a newer version (format ${show(meta.format)})`);
    if (meta.dense !== 'vectors' || meta.mode !== 'dense') throw new Error('load: this index was made with a language model or with words (the Python client opens it); Store holds vectors of your own');
    if (meta.ids.length && !meta.names) throw new Error('load: this index has whole-number ids (the Python client opens it); Store keeps string ids');
    const kb = meta.encrypted ? keyBytes(key) : null;
    if (meta.encrypted && !kb) throw new Error('load: this store was saved with a key; give the key');
    const s = new Store();
    s.#vec = KciVec.load(path.join(dir, 'dense.kvec'), kb, { rerank: 200 });
    s.#metric = s.#vec.metric;
    const get = (base, need) => {
      const f = path.join(dir, base + (kb ? '.kct' : '.json'));
      if (!fs.existsSync(f)) { if (need) throw new Error(`load: ${base + (kb ? '.kct' : '.json')} is missing`); return {}; }
      const raw = fs.readFileSync(f);
      let obj;
      try { obj = JSON.parse(Buffer.from(kb ? lib.unseal(new Uint8Array(raw), kb) : raw).toString('utf8')); } catch (e) {
        throw new Error(`load: ${path.basename(f)} cannot be read (${kb ? 'wrong key, or ' : ''}damaged)`);
      }
      if (!plain(obj)) throw new Error(`load: ${path.basename(f)} is damaged`);
      return obj;
    };
    const names = get('names', meta.ids.length > 0), texts = meta.texts ? get('texts', false) : {}, fields = meta.fields ? get('fields', true) : {};
    const live = new Set(meta.ids.map(Number));
    for (const [d0, nm] of Object.entries(names)) {
      const d = Number(d0);
      if (!live.has(d) || typeof nm !== 'string') continue;
      s.#num.set(nm, d); s.#name.set(d, nm); s.#texts.set(d, typeof texts[d0] === 'string' ? texts[d0] : '');
      if (plain(fields[d0])) s.#fields.set(d, fields[d0]);
    }
    for (const r of meta.rows) {
      const row = Number(r[0]), d = Number(r[1]);
      if (s.#name.has(d) && !s.#row.has(d)) { s.#row.set(d, row); s.#doc.set(row, d); }
    }
    for (const d of s.#name.keys()) if (!s.#row.has(d)) throw new Error('load: meta.json is damaged (an id without its vector)');
    s.#next = Number(meta.next) || 0; s.#rowNext = Number(meta.row_next ?? meta.next) || 0;
    for (const d of s.#name.keys()) { s.#next = Math.max(s.#next, d + 1); s.#rowNext = Math.max(s.#rowNext, s.#row.get(d) + 1); }
    const { ids, rows, ...rest } = meta;
    s.#meta = rest;
    return s;
  }

  /** Free the index now. */
  close() { if (this.#vec) { this.#vec.close(); this.#vec = null; } this.#num.clear(); }
};
module.exports.checkFields = checkFields;
