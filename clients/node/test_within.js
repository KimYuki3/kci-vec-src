'use strict';
// searchWithin / chooseLine, as search_within / choose_line of the Python client: every row (text) at
// least as near as a line, none missed, compared with the answer worked out here by comparing with every row; the
// 'auto' line on groups of near copies; minScore; the checks of the arguments. No language model is needed.
const { KciVec, TextIndex } = require('./index.js');

let nok = 0;
const ok = (name, cond, extra = '') => { if (!cond) { console.log(`FAIL ${name} ${extra}`); process.exitCode = 1; } else { nok++; console.log(`ok   ${name}`); } };
const throws = (name, fn, re) => { try { fn(); ok(name + ' (did not throw)', false); } catch (e) { ok(name, !re || re.test(e.message), e.message); } };
const throwsA = async (name, fn, re) => { try { await fn(); ok(name + ' (did not throw)', false); } catch (e) { ok(name, !re || re.test(e.message), e.message); } };

let seed = 7;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const D = 32, N = 3000;
const vec = () => Float32Array.from({ length: D }, gauss);
const near = (c, s) => Float32Array.from(c, (x) => x + s * gauss());
const score = (metric, q, x) => {
  let d = 0, a = 0, b = 0, l = 0;
  for (let i = 0; i < D; i++) { d += q[i] * x[i]; a += q[i] * q[i]; b += x[i] * x[i]; l += (q[i] - x[i]) ** 2; }
  return metric === 'cosine' ? d / Math.sqrt(a * b) : metric === 'ip' ? d : l;
};

// 12 near copies of one vector, the rest scattered
const C = vec();
const X = Array.from({ length: N }, (_, i) => (i < 12 ? near(C, 0.05) : vec()));

for (const metric of ['cosine', 'l2', 'ip']) {
  const ix = new KciVec(D, { metric });
  ix.addMany(X.map((_, i) => i), X); ix.build();
  const q = near(C, 0.3);
  const all = X.map((x, i) => [i, score(metric, q, x)]).sort((a, b) => (metric === 'l2' ? a[1] - b[1] : b[1] - a[1]));
  for (const want of [1, 12, 70, 1100, N]) {
    // the line half way between the want-th and the next row: no row sits on it
    const line = want < N ? (all[want - 1][1] + all[want][1]) / 2 : all[N - 1][1] + (metric === 'l2' ? 1 : -1);
    const got = ix.searchWithin(q, line);
    const same = got.length === want && got.every((h, i) => h.id === all[i][0] || Math.abs(h.score - all[i][1]) < 1e-4);
    ok(`${metric}: a line ${want} rows deep returns those ${want}, best first`, same, `(${got.length})`);
  }
  const line = (all[99][1] + all[100][1]) / 2;
  ok(`${metric}: limit`, ix.searchWithin(q, line, { limit: 30 }).length === 30);
  const f = new Set(Array.from({ length: N / 2 }, (_, i) => 2 * i));
  const gf = ix.searchWithin(q, line, { filter: f });
  ok(`${metric}: filter: only those ids, all of them within the line`, gf.length === all.slice(0, 100).filter(([i]) => f.has(i)).length && gf.every((h) => f.has(h.id)));
  if (metric !== 'cosine') throws(`${metric}: 'auto' is refused (cosine only)`, () => ix.searchWithin(q, 'auto'), /cosine/);
  ix.close();
}

const ix = new KciVec(D);
ix.addMany(X.map((_, i) => i), X); ix.build();
const qa = near(C, 0.3);
const au = ix.searchWithin(qa, 'auto');
ok("'auto': the 12 near copies, nothing else", au.length === 12 && au.every((h) => h.id < 12), `(${au.length}: ${au.map((h) => h.id)})`);
const lone = vec();
ok("'auto' with minScore: [] where even the nearest is below it", ix.searchWithin(lone, 'auto', { minScore: 0.9 }).length === 0);
ok("'auto' with minScore: the copies where they pass it", ix.searchWithin(qa, 'auto', { minScore: 0.5 }).length === 12);
ok("'auto' limit", ix.searchWithin(qa, 'auto', { limit: 5 }).length === 5);
throws('score missing', () => ix.searchWithin(qa), /finite number or 'auto'/);
throws('score NaN', () => ix.searchWithin(qa, NaN), /finite number/);
throws("score 'Auto'", () => ix.searchWithin(qa, 'Auto'), /'auto'/);
throws('minScore with a number line', () => ix.searchWithin(qa, 0.5, { minScore: 0.4 }), /minScore is for score 'auto'/);
throws('band below 0', () => ix.searchWithin(qa, 'auto', { band: -0.1 }), /band/);
throws('limit 0', () => ix.searchWithin(qa, 0.5, { limit: 0 }), /limit/);
ok('an empty filter: []', ix.searchWithin(qa, -1, { filter: [] }).length === 0);
ix.close();

(async () => {
  // texts: a vector is made from the words; a group of 9 texts about one thing, the rest about other things
  const W = Array.from({ length: 400 }, (_, i) => `w${i}`);
  const vecOf = (t) => { const v = new Float32Array(64); for (const w of t.split(/\s+/)) { let h = 0; for (const c of w) h = (h * 31 + c.charCodeAt(0)) >>> 0; v[h % 64] += 1; } return v; };
  const embed = async (texts) => texts.map(vecOf);
  const pick = (n) => Array.from({ length: n }, () => W[Math.floor(rnd() * W.length)]).join(' ');
  const topic = 'red apple pie oven bake sugar';
  const texts = Array.from({ length: 300 }, (_, i) => (i < 9 ? `${topic} ${pick(2)}` : pick(8)));
  const ti = new TextIndex({ embed, chunk: 0 });
  await ti.add(texts, { ids: texts.map((_, i) => `t${i}`), fields: texts.map((_, i) => ({ n: i })) });
  const q = 'red apple pie oven bake';
  const qv = vecOf(q);
  const cs = (v) => { let d = 0, a = 0, b = 0; for (let i = 0; i < 64; i++) { d += qv[i] * v[i]; a += qv[i] ** 2; b += v[i] ** 2; } return d / Math.sqrt(a * b); };
  const all = texts.map((t, i) => [`t${i}`, cs(vecOf(t))]).sort((a, b) => b[1] - a[1]);
  // depths where the scores differ (the simple vectors here tie often): the first such depth at or after 3, 9, 40
  const deep = (w) => { while (w < all.length && all[w - 1][1] - all[w][1] < 1e-4) w++; return w; };
  for (const want of [deep(3), 9, deep(40)]) {
    const line = (all[want - 1][1] + all[want][1]) / 2;
    const got = await ti.searchWithin(q, line);
    ok(`TextIndex: a line ${want} texts deep returns those ${want}`, got.length === want && new Set(got.map((h) => h.id)).size === want
      && got.every((h) => all.slice(0, want).some(([id]) => id === h.id)), `(${got.length})`);
  }
  const au = await ti.searchWithin(q, 'auto');
  ok("TextIndex 'auto': the 9 texts of the group", au.length === 9 && au.every((h) => Number(h.id.slice(1)) < 9), `(${au.length})`);
  ok('TextIndex: where', (await ti.searchWithin(q, 'auto', { where: { n: { $lt: 5 } } })).every((h) => h.fields.n < 5));
  const lone = 'zzz qqq xxx', lv = vecOf(lone);
  const top = Math.max(...texts.map((t) => { const v = vecOf(t); let d = 0, a = 0, b = 0; for (let i = 0; i < 64; i++) { d += lv[i] * v[i]; a += lv[i] ** 2; b += v[i] ** 2; } return d / Math.sqrt(a * b); }));
  ok("TextIndex 'auto' minScore: [] when even the nearest text is below it", (await ti.searchWithin(lone, 'auto', { minScore: top + 0.01 })).length === 0, `(nearest ${top})`);
  const r = await ti.chooseLine([[q, 't0'], [q, 't1'], [q, 't2']], [[q, 't100'], [q, 't200'], [q, 't250']]);
  ok('chooseLine: a line between the alike and the unlike, all 6 right', r.right === 6 && r.total === 6 && r.line > all[200][1] && r.line < cs(vecOf(texts[0])), JSON.stringify(r));
  const back = await ti.searchWithin(q, r.line);
  ok("chooseLine's line, given to searchWithin, finds the alike ones", ['t0', 't1', 't2'].every((id) => back.some((h) => h.id === id)));
  await throwsA('chooseLine: an id that is not there', () => ti.chooseLine([[q, 'nope']], [[q, 't1']]), /no text "nope"/);
  await throwsA('chooseLine: no unlike pair', () => ti.chooseLine([[q, 't0']], []), /at least one/);
  await throwsA('TextIndex searchWithin without a line: says what to do', () => ti.searchWithin(q), /chooseLine/);
  ok('no defaultLine', new TextIndex().defaultLine === undefined);
  await throwsA('TextIndex searchWithin: minScore without auto', () => ti.searchWithin(q, 0.5, { minScore: 0.4 }), /minScore/);
})().catch((e) => { console.log('FAIL (threw) ' + (e && e.stack)); process.exitCode = 1; }).finally(() => {
  console.log(process.exitCode ? 'test_within.js: SOME FAILED' : `test_within.js: all OK (${nok})`);
});
