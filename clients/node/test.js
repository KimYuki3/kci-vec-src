'use strict';
// node test.js — the Node.js client against brute force done here in JavaScript.
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { KciVec } = require('./index.js');

let nok = 0;
const ok = (name, cond, extra = '') => { if (!cond) { console.log(`FAIL ${name} ${extra}`); process.exitCode = 1; } else { nok++; console.log(`ok   ${name} ${extra}`); } };
const throws = (name, fn, re) => { let m = null; try { fn(); } catch (e) { m = String(e.message); } ok(name, m !== null && (!re || re.test(m)), m === null ? '(did not throw)' : ''); };

let seed = 12345;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
function data(n, dim, clusters = 20) {
  const c = Array.from({ length: clusters }, () => Array.from({ length: dim }, gauss));
  const x = new Float32Array(n * dim);
  for (let i = 0; i < n; i++) { const m = c[i % clusters]; for (let d = 0; d < dim; d++) x[i * dim + d] = m[d] + 0.6 * gauss(); }
  return x;
}
function brute(x, n, dim, q, k, metric, allow) {
  const s = [];
  let qq = 0; for (let d = 0; d < dim; d++) qq += q[d] * q[d];
  for (let i = 0; i < n; i++) {
    if (allow && !allow(i)) continue;
    let dot = 0, xx = 0;
    for (let d = 0; d < dim; d++) { const v = x[i * dim + d]; dot += q[d] * v; xx += v * v; }
    s.push([metric === 'cosine' ? -dot / Math.sqrt(qq * xx) : metric === 'l2' ? qq - 2 * dot + xx : -dot, i]);
  }
  s.sort((a, b) => a[0] - b[0]);
  return s.slice(0, k).map((e) => e[1]);
}
const share = (got, want) => got.filter((g) => want.includes(g)).length / Math.max(1, want.length);

const N = 6000, DIM = 48, K = 10;
const X = data(N + 50, DIM);
const Q = (j) => X.subarray((N + j) * DIM, (N + j + 1) * DIM);
const ids = Array.from({ length: N }, (_, i) => i);

for (const metric of ['cosine', 'l2', 'ip']) {
  const v = new KciVec(DIM, { metric });
  ok(`${metric}: addMany`, v.addMany(ids, X.subarray(0, N * DIM)) === N && v.count === N && v.dim === DIM && v.metric === metric && !v.isBuilt);
  throws(`${metric}: search before build is refused`, () => v.search(Q(0)), /not built/);
  const secs = v.build();
  ok(`${metric}: build`, typeof secs === 'number' && v.isBuilt);
  let hit = 0, hitg = 0, order = true, self = 0;
  for (let j = 0; j < 50; j++) {
    const want = brute(X, N, DIM, Q(j), K, metric);
    const got = v.search(Q(j), K);
    hit += share(got.map((e) => e.id), want);
    for (let i = 1; i < got.length; i++) if (metric === 'l2' ? got[i].score < got[i - 1].score : got[i].score > got[i - 1].score) order = false;
    hitg += share(v.search(Q(j), K, { method: 'graph', ef: 200 }).map((e) => e.id), want);
    self += v.search(X.subarray(j * DIM, (j + 1) * DIM), 1)[0].id === j ? 1 : 0;
  }
  ok(`${metric}: default search misses nothing`, hit / 50 >= 0.999, `(${(hit / 50).toFixed(4)})`);
  ok(`${metric}: graph search ef 200`, hitg / 50 >= 0.9, `(${(hitg / 50).toFixed(4)})`);
  ok(`${metric}: best first, a stored vector finds itself`, order && (self === 50 || metric === 'ip'), `(${self}/50)`);   // ip: a longer row can beat the row itself
  // filter
  const allow = new Set(ids.filter((i) => i % 7 === 3));
  let hf = 0, pure = true;
  for (let j = 0; j < 20; j++) {
    const got = v.search(Q(j), K, { filter: allow }).map((e) => e.id);
    if (got.some((g) => !allow.has(g))) pure = false;
    hf += share(got, brute(X, N, DIM, Q(j), K, metric, (i) => allow.has(i)));
  }
  ok(`${metric}: filter (a Set of ids)`, pure && hf / 20 >= 0.999, `(${(hf / 20).toFixed(4)})`);
  ok(`${metric}: filter of 3 ids, of none`, v.search(Q(0), K, { filter: [5, 6, 7] }).length === 3 && v.search(Q(0), K, { filter: [] }).length === 0
     && v.search(Q(0), K, { filter: new BigUint64Array([9n, 999999n]) }).length === 1);
  // delete, insert, compact
  const top = v.search(Q(1), 1)[0].id;
  ok(`${metric}: delete`, v.delete(top) === true && v.delete(top) === false && v.delete(987654321) === false && v.search(Q(1), K).every((e) => e.id !== top));
  v.insert(700000, Q(2));
  ok(`${metric}: insert is found`, v.search(Q(2), 1)[0].id === 700000);
  v.insert(700000, Q(3));
  const again = v.search(Q(3), 3).map((e) => e.id);
  ok(`${metric}: insert of the same id replaces`, again[0] === 700000 && again.filter((g) => g === 700000).length === 1 && v.search(Q(2), 5).filter((e) => e.id === 700000).length <= 1);
  const c = v.compact();
  ok(`${metric}: compact`, c === N && v.count === N && v.search(Q(3), 1)[0].id === 700000 && v.search(Q(1), K).every((e) => e.id !== top), `(count ${c})`);
  // save / load, plain and encrypted
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-node-'));
  const p1 = path.join(dir, 'plain.kvec'), p2 = path.join(dir, 'enc.kvec');
  v.save(p1); v.save(p2, 'a pass phrase');
  const a = v.search(Q(4), K).map((e) => e.id);
  const w1 = KciVec.load(p1), w2 = KciVec.load(p2, Buffer.from('a pass phrase'));
  ok(`${metric}: load gives the same answers`, w1.count === N && w1.metric === metric && w1.isBuilt
     && JSON.stringify(w1.search(Q(4), K).map((e) => e.id)) === JSON.stringify(a) && JSON.stringify(w2.search(Q(4), K).map((e) => e.id)) === JSON.stringify(a));
  throws(`${metric}: wrong key is refused`, () => KciVec.load(p2, 'another'), /load failed/);
  throws(`${metric}: no key for an encrypted file is refused`, () => KciVec.load(p2), /load failed/);
  throws(`${metric}: a key for a plain file is refused`, () => KciVec.load(p1, 'k'), /not encrypted/);
  const raw = fs.readFileSync(p2); raw[raw.length >> 1] ^= 1; fs.writeFileSync(p2, raw);
  throws(`${metric}: an altered file is refused`, () => KciVec.load(p2, 'a pass phrase'), /load failed/);
  throws(`${metric}: a missing file is refused`, () => KciVec.load(path.join(dir, 'none.kvec')), /load failed/);
  throws(`${metric}: save into a folder that is not there`, () => v.save(path.join(dir, 'no', 'x.kvec')), /save failed/);
  // the kNN graph against brute force
  const g = w1.knnGraph(5);
  let gh = 0, gn = 0;
  for (let t = 0; t < 30; t++) {
    const line = t * 97 % g.count, id = Number(g.ids[line]);
    if (id >= N) continue;
    const want = brute(X, N, DIM, X.subarray(id * DIM, (id + 1) * DIM), 8, metric, (i) => i !== top).filter((i) => i !== id).slice(0, 5);
    const got = Array.from(g.neighbors.subarray(line * 5, line * 5 + 5), Number);
    gh += share(got.filter((x) => x !== 700000), want); gn++;
  }
  ok(`${metric}: knnGraph`, g.count === N && g.k === 5 && g.ids.length === N && g.neighbors.length === N * 5 && g.scores.length === N * 5 && gh / gn >= (metric === 'ip' ? 0.9 : 0.97), `(${(gh / gn).toFixed(4)})`);
  w1.close(); w2.close(); v.close();
  ok(`${metric}: closed`, v.closed);
  throws(`${metric}: calls after close are refused`, () => v.search(Q(0)), /closed/);
  fs.rmSync(dir, { recursive: true, force: true });
}

// conditions on fields kept beside the vectors (where.js): the rules of the Python client's kci_vec.where
{
  const { where } = require('./index.js');
  const r = { genre: 'scifi', year: 2004, tags: ['space', 'robot'], draft: false, price: 9.5, note: null };
  const T = (c) => where.matcher(c)(r);
  ok('where: a field equals a value', T({ genre: 'scifi' }) && !T({ genre: 'sci' }) && T({ genre: 'scifi', year: 2004 }) && !T({ genre: 'scifi', year: 2005 }));
  ok('where: comparisons', T({ year: { $gte: 2000, $lt: 2010 } }) && !T({ year: { $gt: 2004 } }) && T({ price: { $gt: 9 } }) && T({ genre: { $gte: 's' } }) && !T({ genre: { $lt: 's' } }));
  ok('where: $in $nin $ne', T({ genre: { $in: ['drama', 'scifi'] } }) && !T({ genre: { $in: ['drama'] } }) && T({ genre: { $nin: ['drama'] } }) && T({ genre: { $ne: 'drama' } }) && !T({ genre: { $ne: 'scifi' } }));
  ok('where: an array field, $contains', T({ tags: 'robot' }) && !T({ tags: 'cat' }) && T({ tags: { $contains: 'space' } }) && T({ genre: { $contains: 'cif' } }) && !T({ year: { $contains: '2' } }));
  ok('where: $or $and $not', T({ $or: [{ genre: 'drama' }, { year: 2004 }] }) && !T({ $or: [{ genre: 'drama' }, { year: 1 }] }) && T({ $and: [{ genre: 'scifi' }, { $not: { draft: true } }] }) && !T({ $not: { genre: 'scifi' } }));
  ok('where: a record without the field', !T({ owner: 'x' }) && T({ owner: { $ne: 'x' } }) && T({ owner: { $nin: ['x'] } }) && !T({ owner: { $gt: 0 } }) && T({ owner: { $exists: false } }) && T({ genre: { $exists: true } }) && !T({ note: { $exists: true } }));
  ok('where: another kind never matches', !T({ year: '2004' }) && !T({ draft: 0 }) && T({ draft: false }) && !T({ year: true }) && !T({ year: { $gt: '1' } }));
  throws('where: an empty condition', () => where.matcher({}), /condition must be/);
  throws('where: an unknown comparison, with the list', () => where.matcher({ year: { $between: [1, 2] } }), /[$]gte/);
  throws('where: a comparison outside a field', () => where.matcher({ $gt: 3 }), /inside a field/);
  throws('where: $in without an array', () => where.matcher({ year: { $in: 2004 } }), /array/);
  throws('where: null as a value points to $exists', () => where.matcher({ year: null }), /[$]exists/);
  const mine = new Map(); for (let i = 0; i < N; i++) mine.set(i, { shelf: 'abc'[i % 3], n: i });
  const v = new KciVec(DIM); v.addMany(ids, X.subarray(0, N * DIM)); v.build();
  const got = v.search(X.subarray(7 * DIM, 8 * DIM), 5, { filter: where.ids(mine, { shelf: 'b', n: { $lt: 100 } }) });
  ok('where.ids as the filter of a search', got.length === 5 && got[0].id === 7 && got.every((e) => e.id % 3 === 1 && e.id < 100));
  ok('where.ids of a plain object', JSON.stringify(where.ids({ 3: { a: 1 }, 10: { a: 2 }, 11: null }, { a: { $gte: 2 } })) === '[10]');
  throws('where.ids: a field name no record has, with the names', () => where.ids(mine, { shelv: 'b' }), /"shelf"/);
  v.close();
}
// arguments
{
  const v = new KciVec(4);
  throws('id: negative', () => v.add(-1, [1, 0, 0, 0]), /whole number/);
  throws('id: 0.5', () => v.add(0.5, [1, 0, 0, 0]), /whole number/);
  throws('id: a string', () => v.add('3', [1, 0, 0, 0]), /whole number/);
  throws('id: 2^64', () => v.add(1n << 64n, [1, 0, 0, 0]), /outside/);
  throws('vector: wrong length', () => v.add(1, [1, 0, 0]), /dimensions/);
  throws('vector: NaN', () => v.add(1, [1, NaN, 0, 0]), /NaN/);
  throws('vector: not numbers', () => v.add(1, 'abcd'), /vector must be/);
  throws('addMany: ids and rows differ', () => v.addMany([1, 2, 3], new Float32Array(8)), /3 ids but 2 rows/);
  throws('addMany: NaN adds nothing', () => v.addMany([1, 2], [[1, 0, 0, 0], [0, NaN, 0, 0]]), /NaN/);
  ok('nothing was added by the refused calls', v.count === 0);
  ok('search of an empty index', v.search([1, 0, 0, 0]).length === 0);
  v.addMany([1, 2, 3], [[1, 0, 0, 0], [0, 1, 0, 0], new Float32Array([0.9, 0.1, 0, 0])]);
  v.build();
  throws('k: negative', () => v.search([1, 0, 0, 0], -1), /k must be/);
  throws('k: 2.5', () => v.search([1, 0, 0, 0], 2.5), /k must be/);
  throws('method: unknown', () => v.search([1, 0, 0, 0], 2, { method: 'fast' }), /method/);
  throws('dim 0', () => new KciVec(0), /dim/);
  throws('metric: unknown', () => new KciVec(4, { metric: 'manhattan' }), /metric/);
  const r = v.search([1, 0, 0, 0], 10);
  ok('3 rows, k 10: 3 answers, best first', r.length === 3 && r[0].id === 1 && r[1].id === 3 && r[2].id === 2 && Math.abs(r[0].score - 1) < 1e-5, JSON.stringify(r.map((e) => e.id)));
  ok('k 0', v.search([1, 0, 0, 0], 0).length === 0);
  v.close(); v.close();
}
// ids above 2^53 - 1
{
  const big = (1n << 64n) - 2n;
  const v = new KciVec(4, { bigint: true });
  v.addMany([big, 7n, 8], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]); v.build();
  const r = v.search([1, 0, 0, 0], 2);
  ok('bigint: ids come back as BigInt', r[0].id === big && typeof r[1].id === 'bigint');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-node-')); v.save(path.join(dir, 'b.kvec'));
  const w = KciVec.load(path.join(dir, 'b.kvec'));
  throws('a large id without { bigint: true } is said, not rounded', () => w.search([1, 0, 0, 0], 1), /does not fit a number/);
  w.close(); v.close(); fs.rmSync(dir, { recursive: true, force: true });
}
// no floats, dedup, buildAsync
(async () => {
  const v = new KciVec(DIM, { rerank: 0 });
  v.addMany(ids, X.subarray(0, N * DIM)); v.build();
  let h = 0; for (let j = 0; j < 30; j++) h += share(v.search(Q(j), K).map((e) => e.id), brute(X, N, DIM, Q(j), K, 'cosine'));
  ok('no floats (rerank 0): answers from the 1-byte rows', h / 30 >= 0.85, `(${(h / 30).toFixed(4)})`);
  throws('no floats: insert is refused', () => v.insert(1, Q(0)), /no floats/);
  throws('no floats: exact knnGraph is refused', () => v.knnGraph(3, { exact: true }), /floats/);
  v.close();

  const d = new KciVec(DIM, { dedup: true });
  d.addMany([10, 11, 12, 13], [Q(0), Q(0), Q(0), Q(1)]); d.build();
  const r = d.search(Q(0), 4).map((e) => e.id).sort();
  ok('dedup: every id of an identical vector is answered', JSON.stringify(r) === '[10,11,12,13]', JSON.stringify(r));
  d.close();

  const a = new KciVec(DIM);
  a.addMany(ids, X.subarray(0, N * DIM));
  const p = a.buildAsync();
  throws('during buildAsync other calls are refused', () => a.search(Q(0)), /being built/);
  throws('during buildAsync close is refused', () => a.close(), /being built/);
  let ticks = 0; const timer = setInterval(() => ticks++, 1);
  const secs = await p; clearInterval(timer);
  let ha = 0; for (let j = 0; j < 20; j++) ha += share(a.search(Q(j), K).map((e) => e.id), brute(X, N, DIM, Q(j), K, 'cosine'));
  ok('buildAsync: the event loop keeps running, then searches answer', typeof secs === 'number' && a.isBuilt && ha / 20 >= 0.999, `(timer ticks ${ticks})`);
  // searchAsync: many at once, the same answers as search(); the index cannot be changed meanwhile
  for (const o of [{}, { method: 'graph', ef: 64 }, { filter: ids.filter((i) => i % 5 === 1) }, { method: 'graph', ef: 64, filter: ids.filter((i) => i % 2 === 0) }]) {
    const want = []; for (let j = 0; j < 50; j++) want.push(JSON.stringify(a.search(Q(j), K, o)));
    const ps = []; for (let rep = 0; rep < 4; rep++) for (let j = 0; j < 50; j++) ps.push(a.searchAsync(Q(j), K, o));
    let refusedW = 0;
    for (const fn of [() => a.insert(900000, Q(0)), () => a.delete(1), () => a.compact(), () => a.build(), () => a.close(), () => a.add(5, Q(0))]) { try { fn(); } catch (e) { if (/being searched/.test(e.message)) refusedW++; } }
    const sync = JSON.stringify(a.search(Q(3), K, o)) === want[3];            // a plain search may run beside them
    const got = await Promise.all(ps);
    let same = 0; for (let i = 0; i < got.length; i++) if (JSON.stringify(got[i]) === want[i % 50]) same++;
    ok(`searchAsync x 200 ${JSON.stringify(Object.keys(o))}: same answers, changes refused meanwhile`, same === 200 && refusedW === 6 && sync, `(${same}/200, refused ${refusedW}/6)`);
  }
  a.insert(900000, Q(0));
  ok('after the searches settled the index can be changed again', (await a.searchAsync(Q(0), 1))[0].id === 900000 && (await a.searchAsync(Q(0), 0)).length === 0
     && (await a.searchAsync(Q(0), 3, { filter: [] })).length === 0);
  for (const metric of ['l2', 'ip', 'cosine']) {            // the very first searches of a fresh index, all at once
    const c = new KciVec(DIM, { metric }); c.addMany(ids, X.subarray(0, N * DIM)); c.build();
    const ps = []; for (let j = 0; j < 50; j++) { ps.push(c.searchAsync(Q(j), K)); ps.push(c.searchAsync(Q(j), K, { method: 'graph', ef: 64 })); }
    const got = await Promise.all(ps);
    let same = 0; for (let j = 0; j < 50; j++) { if (JSON.stringify(got[2 * j]) === JSON.stringify(c.search(Q(j), K))) same++; if (JSON.stringify(got[2 * j + 1]) === JSON.stringify(c.search(Q(j), K, { method: 'graph', ef: 64 }))) same++; }
    ok(`${metric}: searchAsync as the first searches of a fresh index`, same === 100, `(${same}/100)`);
    c.close();
  }
  let rej = null; try { await a.searchAsync([1, 2, 3], 5); } catch (e) { rej = e.message; }
  ok('searchAsync: a wrong query rejects', rej !== null && /dimensions/.test(rej));
  a.close();
  let bad = null; try { await new KciVec(4).buildAsync(); } catch (e) { bad = e.message; }
  ok('buildAsync of an empty index rejects', bad !== null && /build failed/.test(bad));
  {
    // a query of all zeros: refused by a cosine index (search and searchAsync), answered by l2 and ip
    const z = new Float32Array(8), rows = Float32Array.from({ length: 40 * 8 }, (_, i) => Math.sin(i * 0.37) + 0.1);
    const mk = (metric) => { const x = new KciVec(8, { metric }); x.addMany(Array.from({ length: 40 }, (_, i) => i), rows); x.build(); return x; };
    const c = mk('cosine'); let e1 = null, e2 = null;
    try { c.search(z, 3); } catch (e) { e1 = e; }
    try { await c.searchAsync(z, 3); } catch (e) { e2 = e; }
    ok('cosine: a query of all zeros is refused', e1 instanceof RangeError && /all zeros/.test(e1.message) && e2 instanceof RangeError && /all zeros/.test(e2.message));
    ok('cosine: the index still answers afterwards', c.search(rows.subarray(8, 16), 1)[0].id === 1);
    c.close();
    for (const m of ['l2', 'ip']) { const x = mk(m); ok(`${m}: a query of all zeros is answered`, x.search(z, 3).length === 3); x.close(); }
  }
  {
    // the example in the folder runs as it is
    const r = require('child_process').spawnSync(process.execPath, [require('path').join(__dirname, 'example.js')], { encoding: 'utf8' });
    ok('example.js runs', r.status === 0 && /nearest 2: Dune/.test(r.stdout) && /crime only: Gone Girl/.test(r.stdout) && /opened again: Dune/.test(r.stdout) && /wrong key: refused/.test(r.stdout), r.stderr.slice(0, 200));
  }
  {   // forget: a live id, a deleted one, one that is not there; nothing of it in the file
    const v = new KciVec(8), X = []; for (let i = 0; i < 300; i++) X.push(Float32Array.from({ length: 8 }, (_, d) => Math.sin(i * 1.7 + d * d * 0.9 + i * d * 0.31)));
    X.forEach((x, i) => v.add(i + 5e9, x)); v.build();
    const f = path.join(require('os').tmpdir(), 'kv_forget_' + process.pid + '.kvec'), id = Buffer.alloc(8); id.writeBigUInt64LE(BigInt(7 + 5e9)); v.delete(7 + 5e9); v.save(f);
    const had = fs.readFileSync(f).includes(id);
    ok('forget', v.forget([7 + 5e9, 8 + 5e9, 3]) === 2 && v.count === 298 && v.forget(8 + 5e9) === 0 && v.forget([]) === 0 && v.search(X[9], 1)[0].id === 9 + 5e9 && v.search(X[299], 1)[0].id === 299 + 5e9);
    v.save(f); ok('forget: gone from the file (a delete alone stays in it)', had && !fs.readFileSync(f).includes(id)); v.close(); fs.unlinkSync(f);
  }
  {   // delete() after add() on a built index: refused, as search()
    const d = 8, v = new KciVec(d), X = data(300, d);
    for (let i = 0; i < 200; i++) v.add(i, X.subarray(i * d, i * d + d));
    v.build();
    for (let i = 200; i < 300; i++) v.add(i, X.subarray(i * d, i * d + d));
    throws('delete after add on a built index is refused', () => v.delete(7), /not built/);
    v.build();
    ok('then build(), delete: the row goes', v.delete(7) === true && v.delete(250) === true && v.delete(7) === false
       && v.search(X.subarray(7 * d, 7 * d + d), 300).every((e) => Number(e.id) !== 7 && Number(e.id) !== 250));
    v.close();
  }
  {
    // folders whose names are not plain letters: the file lands inside the folder and is read back.
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-node-')), names = ['索引', '索引2', '表の索引', 'ソ連', '한글', 'with space'];
    const d = 8, X = new Float32Array(d * 20).map((_, i) => Math.sin(i * 1.7));
    const v = new KciVec(d); for (let i = 0; i < 20; i++) v.add(i, X.subarray(i * d, i * d + d));
    v.build();
    for (const nm of names) {
      const dir = path.join(base, nm), file = path.join(dir, 'v.kv'); fs.mkdirSync(dir);
      let good = false, why = '';
      try { v.save(file, 'k'); const w = KciVec.load(file, 'k'); good = w.search(X.subarray(0, d), 3).length === 3 && fs.readdirSync(dir).join() === 'v.kv'; w.close(); } catch (e) { why = ' ' + e.message; }
      ok(`a folder named ${[...nm].map((c) => (c >= ' ' && c <= '~' ? c : 'U+' + c.codePointAt(0).toString(16))).join('')}: saved inside it and read back${why}`, good);
    }
    ok('and nothing was written beside the folders', fs.readdirSync(base).sort().join() === names.slice().sort().join());
    v.close(); fs.rmSync(base, { recursive: true, force: true });
  }
  {
    // rerank: 0 keeps no floats: the first search says once that rows can be missed
    const seen = []; const on = (w) => { if (/keeps no floats/.test(w.message)) seen.push(w.message); };
    process.on('warning', on);
    const d = 8, X = new Float32Array(d * 50).map((_, i) => Math.sin(i * 0.9));
    const v = new KciVec(d, { rerank: 0 }); for (let i = 0; i < 50; i++) v.add(i, X.subarray(i * d, i * d + d));
    v.build(); v.search(X.subarray(0, d), 3); v.search(X.subarray(d, 2 * d), 3); await v.searchAsync(X.subarray(0, d), 3);
    const f = new KciVec(d); for (let i = 0; i < 50; i++) f.add(i, X.subarray(i * d, i * d + d));
    f.build(); f.search(X.subarray(0, d), 3);
    await new Promise((r) => setImmediate(r));
    ok(`an index with rerank: 0 warns once at its first search; one with the floats does not (${seen.length})`, seen.length === 1);
    process.removeListener('warning', on); v.close(); f.close();
  }
  for (const metric of ['cosine', 'l2', 'ip']) {
    // shrink(): the answers stay near the true ones, the file is smaller, writes are refused in words
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-node-')), a = path.join(dir, 'a.kv'), b = path.join(dir, 'b.kv');
    const v = new KciVec(DIM, { metric }); v.addMany(ids, X.subarray(0, N * DIM));
    throws(`${metric}: shrink before build is refused`, () => v.shrink(), /not built/);
    v.build(); v.save(a);
    throws(`${metric}: shrink, lowBits 3`, () => v.shrink({ lowBits: 3 }), /2 or 4/);
    v.shrink(); v.save(b, 'k');
    const w = KciVec.load(b, 'k');
    let h = 0, g = 0, same = true, filt = true;
    for (let j = 0; j < 40; j++) {
      const t = brute(X, N, DIM, Q(j), K, metric), x = v.search(Q(j), K), y = v.search(Q(j), K, { method: 'graph', ef: 200 });
      h += share(x.map((e) => e.id), t); g += share(y.map((e) => e.id), t);
      same = same && JSON.stringify(x) === JSON.stringify(w.search(Q(j), K)) && JSON.stringify(y) === JSON.stringify(w.search(Q(j), K, { method: 'graph', ef: 200, rerankN: 200 }));
      filt = filt && v.search(Q(j), K, { method: 'graph', ef: 100, filter: ids.filter((i) => i % 3 === 0) }).every((e) => e.id % 3 === 0);
    }
    const as = await Promise.all([0, 1, 2, 3].map((j) => w.searchAsync(Q(j), K, { method: 'graph', ef: 200, rerankN: 200 })));
    ok(`${metric}: after shrink() the true ${K} (default ${(h / 40).toFixed(3)}, graph ${(g / 40).toFixed(3)})`, h / 40 >= 0.97 && g / 40 >= 0.95 && filt && v.search(Q(0), K, { method: 'graph', rerankN: 0 }).length === K);
    ok(`${metric}: saved and loaded, the same answers (${fs.statSync(a).size} -> ${fs.statSync(b).size} bytes)`, same && as.every((r, j) => JSON.stringify(r) === JSON.stringify(v.search(Q(j), K, { method: 'graph', ef: 200, rerankN: 200 }))));
    ok(`${metric}: and a smaller file`, fs.statSync(b).size < fs.statSync(a).size * 0.85);
    for (const [nm, fn] of [['insert', () => w.insert(90000, Q(0))], ['delete', () => w.delete(1)], ['add', () => w.add(90000, Q(0))], ['build', () => w.build()], ['compact', () => w.compact()], ['shrink', () => w.shrink()]]) throws(`${metric}: ${nm} after shrink is refused`, fn, /search-only/);
    v.close(); w.close(); fs.rmSync(dir, { recursive: true, force: true });
  }
  for (const metric of ['cosine', 'l2', 'ip']) {
    // build({ graph: false }): no graph, the same exact answers, also after changes, a save and a load
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-node-')), a = path.join(dir, 'a.kv');
    const v = new KciVec(DIM, { metric }); v.addMany(ids, X.subarray(0, N * DIM));
    if (metric === 'l2') await v.buildAsync({ graph: false }); else v.build({ graph: false });
    const right = (u, o) => { let s = true; for (let j = 0; j < 40; j++) s = s && share(u.search(Q(j), K, o).map((e) => e.id), brute(X, N, DIM, Q(j), K, metric)) === 1; return s; };
    ok(`${metric}: graph: false: the true ${K}, with an ef given too`, right(v) && right(v, { ef: 10 }) && v.isBuilt);
    throws(`${metric}: graph: false: method 'graph' is refused`, () => v.search(Q(0), K, { method: 'graph' }), /without a graph/);
    v.save(a, 'k'); const w = KciVec.load(a, 'k');
    w.insert(90000, Q(0)); w.delete(90000);
    ok(`${metric}: graph: false: saved, loaded, one in and out again: the same`, right(w));
    v.build();
    ok(`${metric}: graph: false: build() later makes the graph`, right(v) && v.search(Q(0), K, { method: 'graph' }).length === K);
    throws(`${metric}: graph: 1 is refused`, () => v.build({ graph: 1 }), /true or false/);
    v.close(); w.close(); fs.rmSync(dir, { recursive: true, force: true });
  }
  assert.ok(nok > 0);
  console.log(process.exitCode ? 'test.js: SOME FAILED' : `test.js: all OK (${nok})`);
})();
