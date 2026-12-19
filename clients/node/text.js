'use strict';
// TextIndex: texts in, a question in words in, the texts nearest in meaning out.
// The vectors come from a language model run by the package @huggingface/transformers (installed separately), or
// from a function of your own: new TextIndex({ embed: async (texts, isQuery) => vectors }).
// The folder it saves is the one the Python client writes for TextIndex(mode="dense") with string ids; with the
// default model either client opens the other's folder.
const fs = require('fs');
const path = require('path');
const where = require('./where.js');
const { checkFields } = require('./store.js');

const MODEL = 'intfloat/multilingual-e5-small';        // the Python client's model for lang "en"; reads Japanese too
const PREFIX = { [MODEL]: ['query: ', 'passage: '], 'cl-nagoya/ruri-v3-30m': ['検索クエリ: ', '検索文書: '] };
const CHUNK = { ja: 600, en: 2000 };                   // characters of one part with the default model
const ENDS = '。！？!?\n';                 // a part may end after these
const show = (x) => { try { return JSON.stringify(x); } catch (e) { return String(x); } };
const plain = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const isSpace = (c) => c !== undefined && /^\s$/u.test(c);

// The parts of a long text, as the Python client cuts them: [[start, end], ...] in characters (code points). A part
// ends at a sentence end when there is one in its second half, else at a space, else at `size`; the last two parts are
// made about equal; the next part starts at the first sentence end within the last `overlap` characters of the one
// before. size <= 0 or a short text: one part.
function splitText(cp, size, overlap) {
  const n = cp.length;
  size = Math.trunc(size);
  if (size <= 0 || n <= size) return [[0, n]];
  overlap = overlap == null ? Math.floor(size / 8) : Math.max(0, Math.min(Math.trunc(overlap), Math.floor(size / 2)));
  const isEnd = (i) => { const c = cp[i - 1]; return ENDS.includes(c) || ('.;:'.includes(c) && isSpace(cp[i])); };
  const out = [];
  let start = 0;
  while (n - start > size) {
    const rem = n - start;
    let lim = start + size;
    if (rem < 2 * size - overlap) lim = start + Math.min(size, Math.floor((rem + overlap + 1) / 2) + Math.floor(size / 8));
    const half = start + Math.floor((lim - start) / 2);
    let end = 0;
    for (let i = lim; i > half; i--) if (isEnd(i)) { end = i; break; }
    if (!end) for (let i = lim; i > half; i--) if (isSpace(cp[i - 1])) { end = i; break; }
    if (!end) end = lim;
    out.push([start, end]);
    let nxt = end;
    for (let i = Math.max(end - overlap, start + 1); i < end; i++) if (isEnd(i)) { nxt = i; break; }
    start = nxt;
  }
  out.push([start, n]);
  return out;
}

// 'ja' when a tenth or more of the letters are kana or Chinese characters, else 'en' (as the kci-vec command decides)
function guessLang(texts) {
  let cjk = 0, all = 0;
  for (const t of texts) {
    for (const c of t) {
      const u = c.codePointAt(0);
      if (/\s/u.test(c)) continue;
      all++;
      if ((u >= 0x3040 && u <= 0x30ff) || (u >= 0x4e00 && u <= 0x9fff)) cjk++;
      if (all >= 20000) break;
    }
    if (all >= 20000) break;
  }
  return all && cjk * 10 >= all ? 'ja' : 'en';
}

// A sentence-embedding model from the Hugging Face hub, run here: the mean of the token vectors, length 1 (what the
// Python client computes). Loaded at the first use; the first use of a model downloads it.
function hfEmbedder(name, prefixes) {
  const [qp, dp] = prefixes || PREFIX[name] || ['', ''];
  let ex = null;
  const load = async () => {
    if (ex) return ex;
    let tf;
    try { tf = await import('@huggingface/transformers'); } catch (e) {
      throw new Error('TextIndex: the language model runs on the package @huggingface/transformers, which is not installed here '
        + '(npm install @huggingface/transformers). Or give a function of your own: new TextIndex({ embed: async (texts, isQuery) => vectors })');
    }
    try { ex = await tf.pipeline('feature-extraction', name, { dtype: 'fp32' }); } catch (e) {
      throw new Error(`TextIndex: the model ${show(name)} could not be loaded (${String(e && e.message).split('\n')[0]}). `
        + 'It has to be on the Hugging Face hub in ONNX form; the first use needs the network');
    }
    return ex;
  };
  const fn = async (texts, isQuery) => {
    const e = await load(), pre = isQuery ? qp : dp, out = [];
    for (let i = 0; i < texts.length; i += 16) {
      const t = await e(texts.slice(i, i + 16).map((s) => pre + s), { pooling: 'mean', normalize: true });
      const d = t.dims[1];
      for (let j = 0; j < t.dims[0]; j++) out.push(Float32Array.from(t.data.subarray(j * d, (j + 1) * d)));
    }
    return out;
  };
  fn.modelName = name;
  fn.prefixes = [qp, dp];
  // what the model reads of one text: past maxTokens it reads nothing, and says nothing
  fn.maxTokens = async () => Math.min(Number((await load()).tokenizer.model_max_length) || 512, 512);
  fn.tokens = async (text) => (await load()).tokenizer(dp + text).input_ids.dims[1];
  return fn;
}

module.exports = (KciVec, lib, keyBytes) => class TextIndex {
  #vec = null; #embed; #model; #lang; #chunk; #overlap; #meta = null;
  #num = new Map(); #name = new Map();            // string id -> number inside, and back
  #texts = new Map(); #fields = new Map();        // number inside -> text, fields
  #rows = new Map(); #docRows = new Map();        // row of the index -> [number inside, start, end]; number inside -> its rows
  #next = 0; #rowNext = 0; #auto = 0;
  #queue = Promise.resolve();                     // add() calls run one after another

  /**
   * new TextIndex({ model, embed, lang, chunk, overlap }). Nothing given: the model intfloat/multilingual-e5-small.
   * embed: a function of your own, async (texts, isQuery) => one vector per text (then nothing is cut unless chunk is
   * given). lang: 'ja' or 'en' (taken from the first texts when left out); it sets the length of the parts long
   * texts are cut into. chunk: that length in characters (0 = never cut).
   */
  constructor(opts = {}) {
    if (!plain(opts)) throw new TypeError('TextIndex: the options must be an object such as { lang: \'ja\' }');
    if (opts.embed !== undefined && typeof opts.embed !== 'function') throw new TypeError('TextIndex: embed must be a function: async (texts, isQuery) => vectors');
    if (opts.embed && opts.model !== undefined) throw new RangeError('TextIndex: give model or embed, not both');
    if (opts.model !== undefined && (typeof opts.model !== 'string' || !opts.model)) throw new TypeError('TextIndex: model must be the name of a model on the Hugging Face hub');
    if (opts.lang !== undefined && opts.lang !== 'ja' && opts.lang !== 'en') throw new RangeError("TextIndex: lang must be 'ja' or 'en'");
    for (const key of ['chunk', 'overlap']) {
      if (opts[key] !== undefined && opts[key] !== null && !(Number.isInteger(opts[key]) && opts[key] >= 0)) throw new RangeError(`TextIndex: ${key} must be a whole number from 0`);
    }
    this.#embed = opts.embed || hfEmbedder(opts.model || MODEL, opts.prefixes);
    this.#model = opts.embed ? 'custom' : this.#embed.modelName;
    this.#lang = opts.lang || null;
    this.#chunk = opts.chunk ?? (opts.embed ? 0 : null);         // null: by the language, at the first add
    this.#overlap = opts.overlap ?? null;
  }

  get size() { return this.#num.size; }
  get dim() { return this.#vec ? this.#vec.dim : 0; }
  get model() { return this.#model; }
  get lang() { return this.#lang; }
  get chunk() { return this.#chunk; }
  ids() { return Array.from(this.#num.keys()); }
  has(id) { return this.#num.has(id); }
  /** { text, fields } of an id, or null. */
  get(id) {
    const d = this.#num.get(id);
    return d === undefined ? null : { text: this.#texts.get(d) ?? '', fields: { ...(this.#fields.get(d) || {}) } };
  }

  // no graph: every search here asks for the exact answer, so the graph was made and never used
  #ready() { if (this.#vec && !this.#vec.isBuilt) this.#vec.build({ graph: false }); }

  async #vectors(texts, isQuery, what) {
    const vs = await this.#embed(texts, isQuery);
    if (!Array.isArray(vs) || vs.length !== texts.length) throw new Error(`${what}: the embed function must return one vector per text (${texts.length} texts, ${Array.isArray(vs) ? vs.length + ' vectors' : typeof vs})`);
    const dim = this.dim || (vs[0] && vs[0].length);
    return vs.map((v, i) => {
      if (!(v instanceof Float32Array) && !(v instanceof Float64Array) && !Array.isArray(v)) throw new TypeError(`${what}: vector ${i} from the embed function is not an array of numbers`);
      const f = Float32Array.from(v);
      if (!f.length || f.length !== dim) throw new RangeError(`${what}: vector ${i} from the embed function has ${f.length} numbers, the others ${dim}`);
      if (!f.every(Number.isFinite)) throw new RangeError(`${what}: vector ${i} from the embed function has a NaN or an infinity`);
      if (!f.some((x) => x !== 0)) throw new RangeError(`${what}: vector ${i} from the embed function is all zeros`);
      return f;
    });
  }

  // the parts of one text; with a model that says how much it reads, a part it would not read to the end is cut again
  async #parts(cp) {
    const spans = splitText(cp, this.#chunk, this.#overlap);
    if (typeof this.#embed.tokens !== 'function') return spans;
    const max = await this.#embed.maxTokens(), out = [];
    const fit = async (a, e) => {
      if (e - a + 8 <= max || e - a < 2 || await this.#embed.tokens(cp.slice(a, e).join('')) <= max) { out.push([a, e]); return; }
      for (const [x, y] of splitText(cp.slice(a, e), Math.ceil((e - a) / 2), 0)) await fit(a + x, a + y);
    };
    for (const [a, e] of spans) await fit(a, e);
    return out;
  }

  /**
   * Add texts: await ix.add(['...', '...'], { ids: ['a', 'b'], fields: [{ year: 2024 }, null], replace: false }).
   * ids: one string per text (left out: '1', '2', ...). An id that is already there is refused unless replace is
   * true. A long text is cut into parts and every part is indexed. Everything is checked and every vector is made
   * first: a call that throws has added nothing. Returns the ids.
   */
  add(texts, opts = {}) {
    const run = this.#queue.then(() => this.#add(texts, opts));
    this.#queue = run.catch(() => {});
    return run;
  }

  async #add(texts, opts) {
    if (typeof texts === 'string') texts = [texts];
    if (!Array.isArray(texts)) throw new TypeError('add: give an array of texts');
    if (!plain(opts)) throw new TypeError('add: the options must be an object such as { ids: [...] }');
    if (!texts.length) return [];
    for (const key of ['ids', 'fields']) {
      if (opts[key] != null && (!Array.isArray(opts[key]) || opts[key].length !== texts.length)) throw new RangeError(`add: ${key} must be an array with one entry per text (${texts.length})`);
    }
    const seen = new Set(), docs = [];
    let auto = this.#auto;
    texts.forEach((t, i) => {
      const what = `add (text ${i})`;
      if (typeof t !== 'string') throw new TypeError(`${what}: a text must be a string, not ${show(t)}`);
      if (!t.trim()) throw new RangeError(`${what}: the text is empty`);
      let id;
      if (opts.ids) {
        id = opts.ids[i];
        if (typeof id !== 'string' || !id) throw new TypeError(`${what}: the id must be a string that is not empty, not ${show(id)}`);
      } else {
        do { id = String(++auto); } while (this.#num.has(id) || seen.has(id));
      }
      if (seen.has(id)) throw new RangeError(`${what}: the id ${show(id)} is given twice in this call`);
      seen.add(id);
      if (this.#num.has(id) && !opts.replace) throw new RangeError(`${what}: the id ${show(id)} is already in the index ({ replace: true } replaces it)`);
      const f = opts.fields ? opts.fields[i] : null;
      if (f !== undefined && f !== null) checkFields(f, what);
      docs.push({ id, text: t, fields: f ? JSON.parse(JSON.stringify(f)) : null });
    });
    const lang = this.#lang || guessLang(texts);
    const chunk0 = this.#chunk;
    if (this.#chunk === null) this.#chunk = CHUNK[lang];
    let vs;
    const flat = [];
    try {
      for (const d of docs) {
        const cp = Array.from(d.text);
        d.spans = await this.#parts(cp);
        for (const [a, e] of d.spans) flat.push(cp.slice(a, e).join(''));
      }
      vs = await this.#vectors(flat, false, 'add');
    } catch (e) { this.#chunk = chunk0; throw e; }
    // from here on nothing waits and nothing is refused
    this.#lang = lang; this.#auto = auto;
    if (!this.#vec) this.#vec = new KciVec(vs[0].length, { metric: 'cosine', rerank: 200 });
    const old = docs.filter((d) => this.#num.has(d.id));
    if (old.length) { this.#ready(); for (const d of old) this.#drop(this.#num.get(d.id)); }
    const built = this.#vec.isBuilt;
    let n = 0;
    for (const doc of docs) {
      let d = this.#num.get(doc.id);
      if (d === undefined) { d = this.#next++; this.#num.set(doc.id, d); this.#name.set(d, doc.id); }
      const mine = [];
      for (const [a, e] of doc.spans) {
        const row = this.#rowNext++;
        if (built) this.#vec.insert(row, vs[n++]); else this.#vec.add(row, vs[n++]);
        this.#rows.set(row, [d, a, e]); mine.push(row);
      }
      this.#docRows.set(d, mine); this.#texts.set(d, doc.text);
      if (doc.fields && Object.keys(doc.fields).length) this.#fields.set(d, doc.fields); else this.#fields.delete(d);
    }
    return docs.map((d) => d.id);
  }

  #drop(d) {            // the rows of one text out of the index (the text's number stays for a replace)
    for (const row of this.#docRows.get(d) || []) { this.#vec.delete(row); this.#rows.delete(row); }
    this.#docRows.delete(d);
  }

  /** Take a text out. true when it was there. */
  delete(id) {
    const d = this.#num.get(id);
    if (d === undefined) return false;
    this.#ready();
    this.#drop(d);
    this.#num.delete(id); this.#name.delete(d); this.#texts.delete(d); this.#fields.delete(d);
    return true;
  }

  /**
   * Take texts out for good: one id or a list. Returns how many were there. delete() only marks the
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
    for (let row = 0; row < this.#rowNext; row++) if (!this.#rows.has(row)) gone.push(row);
    if (gone.length) { this.#ready(); this.#vec.forget(gone); }
    return n;
  }

  /**
   * The k texts nearest in meaning to the question: await ix.search('...', 5, { where, filter }) ->
   * [{ id, score, text, span, fields }], best first. text is the part of the text that matched and span its
   * [start, end] in characters; a text is answered once, by its best part. where: a condition on the fields;
   * filter: the ids that may be answered. A field name that no text has throws.
   */
  async search(query, k = 5, opts = {}) {
    if (typeof query !== 'string') throw new TypeError('search: the question must be a string');
    if (!query.trim()) throw new RangeError('search: the question is empty');
    if (typeof k !== 'number' || !Number.isInteger(k) || k < 1) throw new RangeError(`search: k must be a whole number from 1, not ${String(k)}`);
    if (!plain(opts)) throw new TypeError('search: the options must be an object such as { where: {...} }');
    const pass = () => this.#pass(opts, 'search');
    pass();                                                     // a wrong filter or field name: said before the model runs
    if (!this.#vec || !this.#num.size) return [];
    const q = (await this.#vectors([query], true, 'search'))[0];
    const ds = pass();                                          // again: texts may have come or gone while the model ran
    if (!this.#vec || !this.#num.size || (ds !== null && !ds.size)) return [];
    if (q.length !== this.dim) throw new RangeError(`search: the question's vector has ${q.length} numbers, those in the index ${this.dim}`);
    const [rows, total] = this.#rowsOf(ds);
    if (!total) return [];
    this.#ready();
    const want = Math.min(k, ds === null ? this.#num.size : ds.size);
    for (let kk = Math.min(total, want * 3); ; kk = Math.min(total, kk * 4)) {
      const best = this.#best(this.#vec.search(q, kk, rows === null ? {} : { filter: rows }));
      if (best.size >= want || kk >= total) {
        return Array.from(best.entries()).slice(0, k).map((x) => this.#hit(x));
      }
    }
  }

  // the numbers inside that may be answered (filter and where of opts), or null for all
  #pass(opts, what) {
    let ds = null;
    if (opts.filter != null) {
      if (typeof opts.filter === 'string' || typeof opts.filter[Symbol.iterator] !== 'function') throw new TypeError(`${what}: filter must be an array or a Set of ids`);
      ds = new Set();
      for (const id of opts.filter) { const d = this.#num.get(id); if (d !== undefined) ds.add(d); }
    }
    if (opts.where != null) {
      const by = new Map();
      for (const d of this.#name.keys()) by.set(d, this.#fields.get(d) || {});
      const ok = new Set(where.ids(by, opts.where));
      ds = ds === null ? ok : new Set(Array.from(ds).filter((d) => ok.has(d)));
    }
    return ds;
  }
  // the rows of those texts (null = all) and how many rows that is
  #rowsOf(ds) {
    if (ds === null) return [null, this.#rows.size];
    const rows = [];
    for (const d of ds) for (const r of this.#docRows.get(d) || []) rows.push(r);
    return [rows, rows.length];
  }
  // parts, best first -> Map: number inside -> [score, start, end] of its best part
  #best(hits) {
    const best = new Map();
    for (const h of hits) {
      const r = this.#rows.get(Number(h.id));
      if (r && !best.has(r[0])) best.set(r[0], [h.score, r[1], r[2]]);
    }
    return best;
  }
  #hit([d, [score, a, e]]) {
    return { id: this.#name.get(d), score, text: Array.from(this.#texts.get(d) ?? '').slice(a, e).join(''), span: [a, e], fields: { ...(this.#fields.get(d) || {}) } };
  }

  /**
   * Every text whose best part is at least as near to the question as score (cosine), best first, none
   * missed; each text once, at its best part: await ix.searchWithin('...', 0.85) -> hits as search() gives (score must
   * be given, as in the Python client: no line fits every data; chooseLine() finds one from your pairs). No k to
   * choose: the answer's length is how many texts are that alike ("how many past cases were like this one").
   * score 'auto': the line goes where the texts' scores drop the most, between the nearest and opts.band (0.1) below
   * it. opts: where, filter (as in search), limit (at most this many), minScore (with 'auto': no text below it, [] when
   * even the nearest is below it; give it the line chooseLine() found). As search_within() of the Python client.
   */
  async searchWithin(query, score, opts = {}) {
    if (score === undefined || score === null) throw new RangeError("searchWithin: give the line as score (or 'auto'): which score means alike depends on the model and the texts; chooseLine() finds one from a few pairs you label");
    if (typeof query !== 'string') throw new TypeError('searchWithin: the question must be a string');
    if (!query.trim()) throw new RangeError('searchWithin: the question is empty');
    if (!plain(opts)) throw new TypeError('searchWithin: the options must be an object such as { where: {...} }');
    const auto = score === 'auto';
    if (!auto && (typeof score !== 'number' || !Number.isFinite(score))) throw new TypeError("searchWithin: score must be a finite number or 'auto'");
    const band = KciVec.withinHelp.bandOf(opts.band, 'searchWithin');
    let minScore = null;
    if (opts.minScore != null) {
      if (typeof opts.minScore !== 'number' || !Number.isFinite(opts.minScore)) throw new TypeError('searchWithin: minScore must be a finite number');
      if (!auto) throw new RangeError("searchWithin: minScore is for score 'auto' (else give the line as score)");
      minScore = opts.minScore;
    }
    if (opts.limit != null && !(Number.isInteger(opts.limit) && opts.limit >= 1)) throw new RangeError('searchWithin: limit must be a whole number from 1');
    const pass = () => this.#pass(opts, 'searchWithin');
    pass();
    if (!this.#vec || !this.#num.size) return [];
    const q = (await this.#vectors([query], true, 'searchWithin'))[0];
    const ds = pass();
    if (!this.#vec || !this.#num.size || (ds !== null && !ds.size)) return [];
    const [rows, total] = this.#rowsOf(ds);
    if (!total) return [];
    this.#ready();
    const so = rows === null ? {} : { filter: rows };
    let lst;
    if (auto) {
      const top = this.#vec.search(q, 1, { ...so, method: 'exact' });
      if (!top.length || (minScore !== null && top[0].score < minScore)) return [];
      const parts = this.#vec.searchWithin(q, top[0].score - band, so);
      const m = this.#best(parts).size;
      let best;                                  // the band's texts and the first text below it: that drop counts too
      for (let kk = Math.min(total, parts.length + 1); ; kk = Math.min(total, kk * 4)) {
        best = this.#best(this.#vec.search(q, kk, { ...so, method: 'exact' }));
        if (best.size > m || kk >= total) break;
      }
      lst = Array.from(best.entries());
      const sc = lst.slice(0, m + 1).map(([, [x]]) => x);
      lst = lst.slice(0, lst.length > m ? Math.min(m, KciVec.withinHelp.gapCut(sc)) : m);
      if (minScore !== null) lst = lst.filter(([, [x]]) => x >= minScore);
    } else {
      lst = Array.from(this.#best(this.#vec.searchWithin(q, score, so)).entries());
    }
    if (opts.limit != null) lst = lst.slice(0, opts.limit);
    return lst.map((x) => this.#hit(x));
  }

  /**
   * The score for searchWithin() that best parts your own examples: await ix.chooseLine(alike, unlike)
   * -> { line, right, total }. alike: pairs [question, id] whose text you call alike to the question; unlike: pairs
   * that are not. Each pair is scored as searchWithin() scores that text (its best part). line: half way between the
   * scores it separates; right: how many of your pairs fall on the right side of it. Give ordinary examples, as they
   * come, not only the hardest (those give a line too high). Among the unlike pairs, include the top answer of a
   * question that has nothing alike: that tells it how high "nothing alike" reaches. As choose_line() of the Python client.
   */
  async chooseLine(alike, unlike) {
    const list = (x, what) => {
      if (x == null || typeof x === 'string' || typeof x[Symbol.iterator] !== 'function') throw new TypeError(`chooseLine: ${what} must be an array of [question, id] pairs`);
      const a = Array.from(x);
      for (const p of a) if (!Array.isArray(p) || p.length !== 2 || typeof p[0] !== 'string') throw new TypeError(`chooseLine: each ${what} pair must be [question, id] with the question a string`);
      return a;
    };
    const al = list(alike, 'alike'), un = list(unlike, 'unlike');
    if (!al.length || !un.length) throw new RangeError('chooseLine: give at least one alike and one unlike pair');
    for (const [, id] of al.concat(un)) if (!this.#num.has(id)) throw new RangeError(`chooseLine: no text ${JSON.stringify(id)}`);
    const qs = Array.from(new Set(al.concat(un).map(([q]) => q)));
    const vs = await this.#vectors(qs, true, 'chooseLine');
    const qv = new Map(qs.map((q, i) => [q, vs[i]]));
    this.#ready();
    const one = ([q, id]) => {
      const d = this.#num.get(id);
      if (d === undefined) throw new RangeError(`chooseLine: no text ${JSON.stringify(id)} (deleted while the model ran)`);
      return this.#vec.search(qv.get(q), 1, { filter: this.#docRows.get(d), method: 'exact' })[0].score;
    };
    const a = al.map(one), u = un.map(one);
    const c = Array.from(new Set(a.concat(u))).sort((x, y) => x - y);
    let best = null;
    const tryLine = (ln) => {
      const right = a.filter((x) => x >= ln).length + u.filter((x) => x < ln).length;
      if (best === null || right > best.right) best = { line: ln, right };
    };
    for (let i = 0; i < c.length; i++) {                   // below the lowest, and just above each score
      if (i === 0) tryLine(c[0] - 1e-6);
      tryLine(i + 1 < c.length ? (c[i] + c[i + 1]) / 2 : c[i] + 1e-6);
    }
    return { line: best.line, right: best.right, total: a.length + u.length };
  }

  /**
   * Write the index into the folder dir. key (a passphrase): the index, the ids, the texts and the fields are
   * encrypted; without it they are readable. meta.json stays readable either way (settings and counts, no text, no id).
   */
  save(dir, key) {
    if (typeof dir !== 'string' || !dir) throw new TypeError('save: the folder must be a string');
    if (!this.#num.size) throw new Error('save: the index is empty');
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
    const chunk = this.#chunk ?? 0;
    const meta = {
      w_dense: 0.4, sparse: null, sparse_dim: null, dedup: false, phrase: false, phrase_depth: 1000, phrase_stop: [], phrase_common: null, ...(this.#meta || {}),
      // the Python client picks its model by lang: "en" is the default model here, whatever the language of the texts
      format: 4, names: true, fields: this.#fields.size > 0, lang: this.#model === 'cl-nagoya/ruri-v3-30m' ? 'ja' : this.#model === MODEL ? 'en' : (this.#lang || 'en'),
      mode: 'dense', blocks: false, sparse_blocks: false, next: this.#next,
      ids: Array.from(this.#name.keys()).sort((a, b) => a - b), texts: true, encrypted: !!kb, dense: this.#model,
      chunk, dense_chunk: chunk, overlap: this.#overlap, row_next: this.#rowNext, sparse_state: false,
      node: { lang: this.#lang, auto: this.#auto, prefixes: this.#embed.prefixes || null },
      rows: Array.from(this.#rows.entries()).sort((a, b) => a[0] - b[0]).map(([row, [d, a, e]]) => [row, d, a, e, 'b']),
    };
    fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta));
  }

  /**
   * Open a saved index: TextIndex.load(dir, key, { embed }). Also one saved by the Python client with mode="dense",
   * a language model and string ids. An index made with a function of your own needs that function again.
   */
  static load(dir, key, opts = {}) {
    if (typeof dir !== 'string' || !dir) throw new TypeError('load: the folder must be a string');
    if (!plain(opts)) throw new TypeError('load: the options must be an object such as { embed }');
    let meta;
    try { meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8')); } catch (e) {
      throw new Error(`load: ${show(dir)} is not a saved index (meta.json ${e.code === 'ENOENT' ? 'is missing' : 'cannot be read'})`);
    }
    if (!plain(meta) || !Array.isArray(meta.ids) || !Array.isArray(meta.rows)) throw new Error('load: meta.json is damaged');
    if (!(meta.format <= 6)) throw new Error(`load: this folder was written by a newer version (format ${show(meta.format)})`);
    if (meta.dense === 'vectors') throw new Error('load: this folder holds vectors of your own: open it with Store.load');
    if (meta.mode !== 'dense') throw new Error(`load: this index searches by words too (mode ${show(meta.mode)}): the Python client opens it; the Node client searches by meaning only`);
    if (meta.ids.length && !meta.names) throw new Error('load: this index has whole-number ids (the Python client opens it); the Node client keeps string ids');
    if (meta.dedup) throw new Error('load: this index was made with dedup (the Python client opens it)');
    const custom = typeof meta.dense !== 'string' || meta.dense === 'custom';
    if (opts.embed !== undefined && typeof opts.embed !== 'function') throw new TypeError('load: embed must be a function: async (texts, isQuery) => vectors');
    if (custom && !opts.embed) throw new Error('load: this index was made with an embed function of your own: give it again, TextIndex.load(dir, key, { embed })');
    const kb = meta.encrypted ? keyBytes(key) : null;
    if (meta.encrypted && !kb) throw new Error('load: this index was saved with a key; give the key');
    const node = plain(meta.node) ? meta.node : {};
    const ix = opts.embed ? new TextIndex({ embed: opts.embed }) : new TextIndex({ model: meta.dense, prefixes: Array.isArray(node.prefixes) ? node.prefixes : undefined });
    ix.#model = custom ? 'custom' : meta.dense;
    ix.#lang = node.lang === 'ja' || node.lang === 'en' ? node.lang : (meta.lang === 'ja' ? 'ja' : 'en');
    ix.#chunk = Number(meta.dense_chunk ?? meta.chunk) || 0;
    ix.#overlap = Number.isInteger(meta.overlap) ? meta.overlap : null;
    ix.#vec = KciVec.load(path.join(dir, 'dense.kvec'), kb, { rerank: 200 });
    if (ix.#vec.metric !== 'cosine') throw new Error('load: this index does not compare by cosine');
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
    if (!meta.texts) throw new Error('load: this index was saved without its texts (the Python client opens it)');
    const names = get('names', meta.ids.length > 0), texts = get('texts', true), fields = meta.fields ? get('fields', true) : {};
    const live = new Set(meta.ids.map(Number));
    for (const [d0, nm] of Object.entries(names)) {
      const d = Number(d0);
      if (!live.has(d) || typeof nm !== 'string') continue;
      ix.#num.set(nm, d); ix.#name.set(d, nm); ix.#texts.set(d, typeof texts[d0] === 'string' ? texts[d0] : '');
      if (plain(fields[d0])) ix.#fields.set(d, fields[d0]);
    }
    for (const r of meta.rows) {
      const row = Number(r[0]), d = Number(r[1]);
      if (!ix.#name.has(d) || ix.#rows.has(row) || r[4] === 's') continue;
      const n = Array.from(ix.#texts.get(d)).length;
      ix.#rows.set(row, [d, Number(r[2]) || 0, r[3] == null ? n : Number(r[3])]);
      if (!ix.#docRows.has(d)) ix.#docRows.set(d, []);
      ix.#docRows.get(d).push(row);
    }
    for (const d of ix.#name.keys()) if (!ix.#docRows.has(d)) throw new Error('load: meta.json is damaged (an id without its vector)');
    ix.#next = Number(meta.next) || 0; ix.#rowNext = Number(meta.row_next ?? meta.next) || 0; ix.#auto = Number(node.auto) || 0;
    for (const d of ix.#name.keys()) ix.#next = Math.max(ix.#next, d + 1);
    for (const row of ix.#rows.keys()) ix.#rowNext = Math.max(ix.#rowNext, row + 1);
    const { ids, rows, ...rest } = meta;
    ix.#meta = rest;
    return ix;
  }

  /** Free the index now. */
  close() { if (this.#vec) { this.#vec.close(); this.#vec = null; } this.#num.clear(); this.#rows.clear(); this.#docRows.clear(); }
};
module.exports.splitText = splitText;
