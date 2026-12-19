'use strict';
// Store: vectors of your own with string ids, texts and fields. Answers are compared with ones worked
// out here from the vectors; the folder is saved, opened again, damaged, opened with a wrong key.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { Store } = require('./index.js');

let nok = 0;
const ok = (name, cond, extra = '') => { if (!cond) { console.log(`FAIL ${name} ${extra}`); process.exitCode = 1; } else { nok++; console.log(`ok   ${name}`); } };
const throws = (name, fn, re) => { try { fn(); ok(name + ' (did not throw)', false); } catch (e) { ok(name, !re || re.test(e.message), e.message); } };

let seed = 12345;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const N = 300, D = 12;
const X = [], F = [], T = [];
for (let i = 0; i < N; i++) {
  const len = 0.3 + 2.7 * rnd();                           // lengths far apart: the three metrics order differently
  X.push(Float32Array.from({ length: D }, () => gauss() * len));
  F.push({ n: i, even: i % 2 === 0, kind: ['a', 'b', 'c'][i % 3], tags: i % 5 === 0 ? ['x', 'y'] : ['z'] });
  T.push(`text of ${i} 日本語`);
}
const name = (i) => `doc-${String(i).padStart(3, '0')}`;
const recs = (from, to) => Array.from({ length: to - from }, (_, j) => ({ id: name(from + j), vector: X[from + j], text: T[from + j], fields: F[from + j] }));
const score = (metric, a, b) => {
  let dot = 0, na = 0, nb = 0, d2 = 0;
  for (let i = 0; i < D; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; d2 += (a[i] - b[i]) ** 2; }
  return metric === 'l2' ? d2 : metric === 'ip' ? dot : dot / Math.sqrt(na * nb);
};
const truth = (metric, q, k, live, keep = () => true) => live.filter(keep).map((i) => [i, score(metric, X[i], q)])
  .sort((a, b) => (metric === 'l2' ? a[1] - b[1] : b[1] - a[1])).slice(0, k);
const same = (hits, want) => hits.length === want.length && hits.every((h, j) => h.id === name(want[j][0]) && Math.abs(h.score - want[j][1]) <= 2e-3 * Math.max(1, Math.abs(want[j][1])));
const Q = [3, 77, 150, 211, 299].map((i) => Float32Array.from(X[i], (x) => x + 0.3 * gauss()));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-store-'));

try {
  const orders = {};
  for (const metric of ['cosine', 'l2', 'ip']) {
    const s = new Store({ metric });
    ok(`[${metric}] an empty store answers nothing`, s.size === 0 && s.search(Q[0], 3).length === 0 && s.get('x') === null && s.delete('x') === false && s.ids().length === 0);
    throws(`[${metric}] an empty store is not saved`, () => s.save(path.join(tmp, 'empty')), /empty/);
    ok(`[${metric}] add: the ids come back`, s.add(recs(0, 200)).join() === recs(0, 200).map((r) => r.id).join() && s.size === 200 && s.dim === D && s.metric === metric);
    let live = Array.from({ length: 200 }, (_, i) => i), bad = 0;
    for (const q of Q) {
      if (!same(s.search(q, 10), truth(metric, q, 10, live))) bad++;
      if (!same(s.search(q, 5, { where: { even: true, n: { $gte: 50 } } }), truth(metric, q, 5, live, (i) => i % 2 === 0 && i >= 50))) bad++;
      if (!same(s.search(q, 4, { filter: [name(5), name(60), name(199), 'no-such-id'] }), truth(metric, q, 4, [5, 60, 199]))) bad++;
      if (!same(s.search(q, 5, { where: { kind: { $in: ['a', 'c'] }, tags: 'x' }, filter: new Set(live.filter((i) => i < 100).map(name)) }), truth(metric, q, 5, live, (i) => i % 3 !== 1 && i % 5 === 0 && i < 100))) bad++;
    }
    ok(`[${metric}] the nearest and their scores as worked out from the vectors: plain, where, filter, both (${bad} of 20 differ)`, bad === 0);
    orders[metric] = s.search(Q[0], 10).map((h) => h.id).join();
    const h = s.search(X[17], 1)[0];
    ok(`[${metric}] a hit carries its text and fields; get() gives them too`, metric === 'ip' || (h.id === name(17) && h.text === T[17] && h.fields.n === 17 && h.fields.tags.join() === 'z'
       && s.get(name(17)).text === T[17] && s.get(name(17)).fields.kind === F[17].kind && s.has(name(17)) && !s.has('nope')));
    ok(`[${metric}] k above the size, no record passes`, s.search(Q[0], 1000).length === 200 && s.search(Q[0], 5, { where: { n: { $gt: 9999 } } }).length === 0 && s.search(Q[0], 5, { filter: [] }).length === 0);
    // added to after the first search, replaced, deleted
    s.add(recs(200, 300)); live = Array.from({ length: 300 }, (_, i) => i);
    throws(`[${metric}] an id that is there is refused without replace`, () => s.add([{ id: name(3), vector: X[3] }]), /already/);
    const keep = X[3]; X[3] = Float32Array.from(X[250], (x) => x * 0.9);
    s.add([{ id: name(3), vector: X[3], text: 'replaced', fields: { n: 3, even: false } }], { replace: true });
    ok(`[${metric}] delete`, s.delete(name(77)) === true && s.delete(name(77)) === false && s.size === 299 && !s.has(name(77)));
    live = live.filter((i) => i !== 77); bad = 0;
    for (const q of Q) if (!same(s.search(q, 10), truth(metric, q, 10, live))) bad++;
    ok(`[${metric}] after more records, a replace and a delete: still the nearest (${bad} of 5 differ)`, bad === 0 && s.get(name(3)).text === 'replaced' && s.get(name(3)).fields.kind === undefined
       && s.search(Q[0], 300, { where: { kind: 'a' } }).every((x) => x.id !== name(3)));
    // refused calls change nothing
    throws(`[${metric}] a vector of another length`, () => s.add([{ id: 'n1', vector: [1, 2, 3] }]), /numbers/);
    throws(`[${metric}] a vector with NaN`, () => s.add([{ id: 'n1', vector: Array(D).fill(NaN) }]), /NaN/);
    throws(`[${metric}] an id that is not a string`, () => s.add([{ id: 7, vector: X[0] }]), /string/);
    throws(`[${metric}] an id twice in one call`, () => s.add([{ id: 'n1', vector: X[0] }, { id: 'n1', vector: X[1] }]), /twice/);
    throws(`[${metric}] a field value that cannot be kept`, () => s.add([{ id: 'n1', vector: X[0], fields: { a: { b: 1 } } }]), /value must be/);
    throws(`[${metric}] the second record bad: the first is not added either`, () => s.add([{ id: 'n1', vector: X[0] }, { id: 'n2', vector: [1] }]), /numbers/);
    if (metric === 'cosine') throws('[cosine] a vector of zeros', () => s.add([{ id: 'n1', vector: Array(D).fill(0) }]), /zeros/);
    throws(`[${metric}] a field name no record has`, () => s.search(Q[0], 3, { where: { knd: 'a' } }), /no record has the field/);
    throws(`[${metric}] a question of another length`, () => s.search([1, 2], 3), /numbers/);
    throws(`[${metric}] k = 0`, () => s.search(Q[0], 0), /k must be/);
    ok(`[${metric}] the refused calls left the store as it was`, s.size === 299 && !s.has('n1') && !s.has('n2'));
    // saved and opened again, plain and with a key
    for (const key of [undefined, '合言葉 one']) {
      const dir = path.join(tmp, `${metric}-${key ? 'key' : 'plain'}`, '索引');
      s.save(dir, key);
      const raw = Buffer.concat(fs.readdirSync(dir).filter((f) => f !== 'dense.kvec').map((f) => fs.readFileSync(path.join(dir, f))));
      ok(`[${metric}] ${key ? 'with a key: ids, texts and fields are not readable in the folder' : 'without a key: they are readable'}`,
         (raw.includes('doc-001') || raw.includes('text of 1 ') || raw.includes('"kind"')) === !key && fs.readdirSync(dir).sort().join() === (key ? 'dense.kvec,fields.kct,meta.json,names.kct,texts.kct' : 'dense.kvec,fields.json,meta.json,names.json,texts.json'));
      const b = Store.load(dir, key);
      bad = 0;
      for (const q of Q) {
        if (JSON.stringify(b.search(q, 10)) !== JSON.stringify(s.search(q, 10))) bad++;
        if (JSON.stringify(b.search(q, 5, { where: { even: true } })) !== JSON.stringify(s.search(q, 5, { where: { even: true } }))) bad++;
      }
      ok(`[${metric}] opened again${key ? ' with the key' : ''}: the same answers, texts and fields (${bad} of 10 differ)`, bad === 0 && b.size === 299 && b.metric === metric && b.get(name(3)).text === 'replaced');
      b.add([{ id: 'later', vector: X[77], text: 'added later', fields: { n: 1000 } }]); b.delete(name(0));
      ok(`[${metric}] and takes more records, a delete, a second save`, b.search(Q[0], 3, { where: { n: 1000 } })[0].id === 'later' && (b.save(dir, key), Store.load(dir, key).size === 299));
      if (key) {
        throws(`[${metric}] opened without the key`, () => Store.load(dir), /key/);
        throws(`[${metric}] opened with a wrong key`, () => Store.load(dir, 'wrong'));
        const f = path.join(dir, 'texts.kct'), was = fs.readFileSync(f), cut = Buffer.from(was); cut[cut.length >> 1] ^= 1;
        fs.writeFileSync(f, cut); throws(`[${metric}] a changed texts.kct`, () => Store.load(dir, key), /texts\.kct/);
        fs.writeFileSync(f, was);
        s.save(dir); ok(`[${metric}] saved again without the key: no sealed file is left beside the plain ones`, fs.readdirSync(dir).every((x) => !x.endsWith('.kct')) && Store.load(dir).size === 299);
      } else {
        fs.writeFileSync(path.join(dir, 'names.json'), '{"0": ');
        throws(`[${metric}] a damaged names.json`, () => Store.load(dir), /names\.json/);
      }
      b.close();
    }
    X[3] = keep; s.close();
  }
  ok('the three metrics order these vectors differently (the test can tell them apart)', orders.cosine !== orders.l2 && orders.cosine !== orders.ip && orders.l2 !== orders.ip);
  throws('another word for metric', () => new Store({ metric: 'dot' }), /metric/);
  throws('a folder that is not a store', () => Store.load(path.join(tmp, 'nothing-here')), /not a saved store/);
  const one = new Store(); one.add([{ id: 'only', vector: [1, 2, 3] }]);
  ok('one record, no text, no fields', one.search([1, 2, 3], 5)[0].id === 'only' && one.get('only').text === '' && Object.keys(one.get('only').fields).length === 0);
  one.delete('only'); one.add([{ id: 'again', vector: [3, 2, 1], text: 't' }]);
  {   // forget: the bytes of the vector are in the folder after delete(), not after forget()
    const s = new Store(), vec = (i) => Float32Array.from([Math.cos(i), Math.sin(i), Math.cos(i * 3.3)]).map((x, d, a) => x / Math.hypot(...a)), dir = path.join(tmp, 'forget');
    s.add(Array.from({ length: 200 }, (_, i) => ({ id: 'r' + i, vector: vec(i), text: 'text ' + i })));
    const raw = (i) => Buffer.from(vec(i).buffer), file = () => { s.save(dir); return fs.readFileSync(path.join(dir, 'dense.kvec')); };
    const kept = raw(50), there = file().includes(kept);
    s.delete('r7'); const marked = file().length; const n0 = s.forget(); const cleaned = file().length;
    ok('forget() without ids: what was deleted goes', there && n0 === 0 && cleaned < marked);
    ok('forget: one id, a list, ids that are not there', s.forget('r50') === 1 && s.forget(['r51', 'r52', 'r51', 'nobody']) === 2 && s.size === 196 && !file().includes(kept));
    const b = Store.load(dir); ok('forget: the rest answers, also read back', [0, 49, 53, 199].every((i) => s.search(vec(i), 1)[0].id === 'r' + i && b.search(vec(i), 1)[0].id === 'r' + i) && b.forget('r0') === 1 && b.size === 195);
    throws('forget: an id that is not a string', () => s.forget([5]), /string/);
    ok('forget: all, then filled again', s.forget(s.ids()) === 196 && s.size === 0 && s.add([{ id: 'n', vector: vec(3) }]).length === 1 && s.search(vec(3), 1)[0].id === 'n');
    b.close(); s.close();
  }
  ok('emptied and filled again', one.size === 1 && one.search([3, 2, 1], 5).map((h) => h.id).join() === 'again');
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
console.log(process.exitCode ? 'test_store.js: SOME FAILED' : `test_store.js: all OK (${nok})`);
