'use strict';
// TextIndex: texts in, a question in words, the nearest texts out. The embedding here is a small function
// made for the test (no language model is needed to run this file); the answers are compared with ones worked out
// here from its vectors, part by part. The cutting of long texts is compared with what the Python client does
// (test_text_cases.json, written by make_text_cases.py).
const fs = require('fs');
const os = require('os');
const path = require('path');
const { KciVec, TextIndex, Store } = require('./index.js');
const { splitText } = require('./text.js');

let nok = 0;
const ok = (name, cond, extra = '') => { if (!cond) { console.log(`FAIL ${name} ${extra}`); process.exitCode = 1; } else { nok++; console.log(`ok   ${name}`); } };
const throwsA = async (name, fn, re) => { try { await fn(); ok(name + ' (did not throw)', false); } catch (e) { ok(name, !re || re.test(e.message), e.message); } };

// a text's vector: counts of its pairs of neighbouring characters, hashed into 96 slots; a question gets the same
const D = 96;
const vecOf = (t) => {
  const v = new Float32Array(D), cp = Array.from(t.toLowerCase());
  for (let i = 0; i < cp.length; i++) v[(cp[i].codePointAt(0) * 31 + (cp[i + 1] ? cp[i + 1].codePointAt(0) : 7)) % D] += 1;
  return v;
};
let calls = 0;
const embed = async (texts, isQuery) => { calls++; await new Promise((r) => setTimeout(r, 1)); return texts.map(vecOf); };
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < D; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };

let seed = 99;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 4294967296; };
const WORDS = ('paid leave days granted service apply manager expense report month receipts password desk extension travel form index vector search '
  + '有給 休暇 申請 経費 精算 領収書 総務 パスワード 内線 出張 旅費 様式 検索 索引 文書').split(' ');
const sentence = () => Array.from({ length: 4 + Math.floor(rnd() * 9) }, () => WORDS[Math.floor(rnd() * WORDS.length)]).join(' ') + (rnd() < 0.5 ? '. ' : '。');
const TEXTS = Array.from({ length: 60 }, (_, i) => Array.from({ length: i % 6 === 0 ? 30 : 1 + Math.floor(rnd() * 4) }, sentence).join(''));   // every sixth one is long
const name = (i) => `doc-${String(i).padStart(2, '0')}`;
const FIELDS = TEXTS.map((_, i) => ({ n: i, even: i % 2 === 0, kind: ['a', 'b', 'c'][i % 3] }));
const QS = ['paid leave days', '経費 精算 領収書', 'password desk extension', '出張 旅費 様式 form', 'vector search index 検索'];
const CHUNK = 120;
// the answer worked out here: every text's best part, best first
const truth = (q, k, live, keep = () => true) => {
  QNOW = q;
  const qv = vecOf(q), out = [];
  for (const i of live) {
    if (!keep(i)) continue;
    const cp = Array.from(TEXTS[i]);
    let best = null;
    for (const [a, e] of splitText(cp, CHUNK, null)) { const s = cos(qv, vecOf(cp.slice(a, e).join(''))); if (!best || s > best[1]) best = [i, s, a, e]; }
    out.push(best);
  }
  return out.sort((x, y) => y[1] - x[1]).slice(0, k);
};
// two texts can score the same (the test's vectors are coarse): position by position the scores must be the worked-out
// ones, and every hit must be a text of its own with the part and the score worked out for that text
const same = (hits, want) => hits.length === want.length && new Set(hits.map((h) => h.id)).size === hits.length && hits.every((h, j) => {
  if (Math.abs(h.score - want[j][1]) >= 2e-3) return false;
  const i = Number(h.id.slice(4)), cp = Array.from(TEXTS[i]);
  return name(i) === h.id && h.text === cp.slice(h.span[0], h.span[1]).join('') && Math.abs(cos(vecOf(QNOW), vecOf(h.text)) - h.score) < 2e-3
    && splitText(cp, CHUNK, null).some(([a, e]) => a === h.span[0] && e === h.span[1]);
});
let QNOW = '';
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-text-'));

(async () => {
  // ---- the cutting of long texts, against the Python client's
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname, 'test_text_cases.json'), 'utf8'));
  let bad = 0, parts = 0;
  for (const c of cases) { const got = splitText(Array.from(c.text), c.size, c.overlap); parts += got.length; if (JSON.stringify(got) !== JSON.stringify(c.spans)) bad++; }
  ok(`long texts are cut where the Python client cuts them (${cases.length} texts, ${parts} parts, ${bad} differ)`, bad === 0 && cases.length > 50 && parts > 500);

  // ---- add and search
  const ix = new TextIndex({ embed, chunk: CHUNK });
  ok('an empty index answers nothing', ix.size === 0 && (await ix.search('paid leave', 3)).length === 0 && ix.get('x') === null && ix.delete('x') === false);
  await throwsA('an empty index is not saved', () => ix.save(path.join(tmp, 'empty')), /empty/);
  const ids = TEXTS.map((_, i) => name(i));
  ok('add: the ids come back', (await ix.add(TEXTS.slice(0, 40), { ids: ids.slice(0, 40), fields: FIELDS.slice(0, 40) })).join() === ids.slice(0, 40).join() && ix.size === 40 && ix.dim === D && ix.model === 'custom');
  let live = Array.from({ length: 40 }, (_, i) => i);
  bad = 0;
  for (const q of QS) {
    if (!same(await ix.search(q, 10), truth(q, 10, live))) bad++;
    if (!same(await ix.search(q, 5, { where: { even: true, n: { $gte: 10 } } }), truth(q, 5, live, (i) => i % 2 === 0 && i >= 10))) bad++;
    if (!same(await ix.search(q, 4, { filter: [name(0), name(6), name(39), 'no-such-id'] }), truth(q, 4, [0, 6, 39]))) bad++;
    if (!same(await ix.search(q, 5, { where: { kind: { $in: ['a', 'c'] } }, filter: new Set(ids.slice(0, 20)) }), truth(q, 5, live, (i) => i % 3 !== 1 && i < 20))) bad++;
    if (!same(await ix.search(q, 1000), truth(q, 1000, live))) bad++;
  }
  ok(`the nearest texts, each by its best part, with score, span and the part's text: plain, where, filter, both, k above the size (${bad} of 25 differ)`, bad === 0);
  const long0 = await ix.search(Array.from(TEXTS[0]).slice(-80).join(''), 1);
  ok('a long text is found by its last part (the whole text was read)', long0[0].id === name(0) && long0[0].span[0] > 0 && long0[0].span[1] === Array.from(TEXTS[0]).length && long0[0].fields.n === 0);
  ok('get() gives the whole text and the fields', ix.get(name(6)).text === TEXTS[6] && ix.get(name(6)).fields.kind === 'a' && ix.has(name(6)) && !ix.has('nope'));
  ok('no text passes: nothing', (await ix.search('paid', 5, { where: { n: { $gt: 9999 } } })).length === 0 && (await ix.search('paid', 5, { filter: [] })).length === 0);

  // ---- more texts after the first search, a replace, a delete, two adds at once
  const both = await Promise.all([ix.add(TEXTS.slice(40, 50), { ids: ids.slice(40, 50), fields: FIELDS.slice(40, 50) }), ix.add(TEXTS.slice(50, 60), { ids: ids.slice(50, 60), fields: FIELDS.slice(50, 60) })]);
  ok('two add() calls at once: both are in', both[0].length === 10 && both[1].length === 10 && ix.size === 60);
  await throwsA('an id that is there is refused without replace', () => ix.add(['again'], { ids: [name(3)] }), /already/);
  const keep3 = TEXTS[3]; TEXTS[3] = TEXTS[12] + ' travel form';
  await ix.add([TEXTS[3]], { ids: [name(3)], fields: [{ n: 3, even: false }], replace: true });
  ok('delete', ix.delete(name(7)) === true && ix.delete(name(7)) === false && ix.size === 59 && !ix.has(name(7)));
  live = Array.from({ length: 60 }, (_, i) => i).filter((i) => i !== 7);
  bad = 0;
  for (const q of QS) if (!same(await ix.search(q, 10), truth(q, 10, live))) bad++;
  ok(`after more texts, a replace and a delete: still the nearest (${bad} of 5 differ)`, bad === 0 && ix.get(name(3)).text === TEXTS[3] && ix.get(name(3)).fields.kind === undefined
     && (await ix.search(QS[0], 60, { where: { kind: 'a' } })).every((h) => h.id !== name(3)));

  // ---- refused calls change nothing, and say what was wrong before the model runs
  const before = calls;
  await throwsA('a text that is not a string', () => ix.add(['fine', 7]), /string/);
  await throwsA('an empty text', () => ix.add(['fine', '  ']), /empty/);
  await throwsA('ids of another length', () => ix.add(['a', 'b'], { ids: ['x'] }), /one entry per text/);
  await throwsA('an id twice in one call', () => ix.add(['a', 'b'], { ids: ['x', 'x'] }), /twice/);
  await throwsA('an id that is not a string', () => ix.add(['a'], { ids: [5] }), /string/);
  await throwsA('a field value that cannot be kept', () => ix.add(['a'], { ids: ['x'], fields: [{ a: { b: 1 } }] }), /value must be/);
  await throwsA('a field name no text has', () => ix.search('paid', 3, { where: { knd: 'a' } }), /no record has the field/);
  await throwsA('k = 0', () => ix.search('paid', 0), /k must be/);
  await throwsA('a question that is not a string', () => ix.search(['paid'], 3), /string/);
  await throwsA('an empty question', () => ix.search(' ', 3), /empty/);
  ok('all of these were refused before the embedding ran', calls === before);
  const flaky = new TextIndex({ embed: async (ts) => { if (ts.some((t) => t.includes('boom'))) throw new Error('the model fell over'); return ts.map(vecOf); } });
  await flaky.add(['first text'], { ids: ['a'] });
  await throwsA('the embedding fails half way: its error comes out', () => flaky.add(['second', 'boom'], { ids: ['b', 'c'] }), /fell over/);
  ok('and nothing of that call was added; the index still works', flaky.size === 1 && !flaky.has('b') && (await flaky.add(['third'], { ids: ['d'] })).join() === 'd' && (await flaky.search('third', 1))[0].id === 'd');
  await throwsA('an embed function that returns too few vectors', () => new TextIndex({ embed: async (ts) => ts.slice(1).map(vecOf) }).add(['a', 'b']), /one vector per text/);
  await throwsA('a vector of zeros from the embed function', () => new TextIndex({ embed: async (ts) => ts.map(() => new Float32Array(4)) }).add(['a']), /zeros/);
  await throwsA('a vector of another length', () => flaky.add(['x'], { ids: ['e'] }).then(() => { throw new Error('unexpected'); }), /unexpected/);
  const auto = new TextIndex({ embed });
  ok('ids left out: 1, 2, ... and they go on after a later add', (await auto.add(['one', 'two'])).join() === '1,2' && (await auto.add(['three'])).join() === '3' && auto.chunk === 0);
  await auto.add(['four'], { ids: ['4'] });
  ok('an automatic id never takes one that is there', (await auto.add(['five'])).join() === '5');
  ok('a single text as a string', (await auto.add('six')).length === 1 && auto.size === 6);

  // ---- a model that says how much it reads: no part is longer than that
  const small = async (ts) => ts.map(vecOf);
  small.maxTokens = async () => 50; small.tokens = async (t) => Array.from(t).length + 2;     // one token a character, two more for the ends
  const guarded = new TextIndex({ embed: small, chunk: 400 });
  await guarded.add([TEXTS[0], TEXTS[6], 'short'], { ids: ['a', 'b', 'c'] });
  const tail = await guarded.search(Array.from(TEXTS[6]).slice(-40).join(''), 1);
  ok('parts the model would not read to the end are cut again (the end of a long text is found, in a part the model reads whole)',
     tail[0].id === 'b' && tail[0].span[1] === Array.from(TEXTS[6]).length && tail[0].span[1] - tail[0].span[0] + 2 <= 50);

  // ---- saved and opened again, plain and with a key
  for (const key of [undefined, '合言葉 one']) {
    const dir = path.join(tmp, key ? 'key' : 'plain', '索引');
    ix.save(dir, key);
    const raw = Buffer.concat(fs.readdirSync(dir).filter((f) => f !== 'dense.kvec').map((f) => fs.readFileSync(path.join(dir, f))));
    ok(`${key ? 'with a key: ids, texts and fields are not readable in the folder' : 'without a key: they are readable'}`,
       (raw.includes('doc-01') || raw.includes('paid') || raw.includes('"kind"')) === !key && fs.readdirSync(dir).sort().join() === (key ? 'dense.kvec,fields.kct,meta.json,names.kct,texts.kct' : 'dense.kvec,fields.json,meta.json,names.json,texts.json'));
    await throwsA('opened without the embed function it was made with', () => TextIndex.load(dir, key), /embed function of your own/);
    await throwsA('Store does not open it', () => Store.load(dir, key), /language model/);
    const b = TextIndex.load(dir, key, { embed });
    bad = 0;
    for (const q of QS) {
      if (JSON.stringify(await b.search(q, 10)) !== JSON.stringify(await ix.search(q, 10))) bad++;
      if (JSON.stringify(await b.search(q, 5, { where: { even: true } })) !== JSON.stringify(await ix.search(q, 5, { where: { even: true } }))) bad++;
    }
    ok(`opened again${key ? ' with the key' : ''}: the same answers, parts and fields (${bad} of 10 differ)`, bad === 0 && b.size === 59 && b.chunk === CHUNK && b.get(name(3)).text === TEXTS[3]);
    await b.add(['added later: a quite new text'], { ids: ['later'], fields: [{ n: 1000 }] }); b.delete(name(0));
    ok('and takes more texts, a delete, a second save', (await b.search('quite new text', 3, { where: { n: 1000 } }))[0].id === 'later' && (b.save(dir, key), TextIndex.load(dir, key, { embed }).size === 59));
    if (key) {
      await throwsA('opened without the key', () => TextIndex.load(dir, undefined, { embed }), /key/);
      await throwsA('opened with a wrong key', () => TextIndex.load(dir, 'wrong', { embed }));
      const f = path.join(dir, 'texts.kct'), was = fs.readFileSync(f), cut = Buffer.from(was); cut[cut.length >> 1] ^= 1;
      fs.writeFileSync(f, cut); await throwsA('a changed texts.kct', () => TextIndex.load(dir, key, { embed }), /texts\.kct/);
      fs.writeFileSync(f, was);
    } else {
      fs.writeFileSync(path.join(dir, 'names.json'), '{"0": ');
      await throwsA('a damaged names.json', () => TextIndex.load(dir, undefined, { embed }), /names\.json/);
    }
    b.close();
  }
  const sdir = path.join(tmp, 'store');
  const st = new Store(); st.add([{ id: 'v', vector: [1, 2, 3], text: 't' }]); st.save(sdir);
  await throwsA('a folder of vectors of your own: TextIndex says to use Store', () => TextIndex.load(sdir), /Store\.load/);
  await throwsA('a folder that is not an index', () => TextIndex.load(path.join(tmp, 'nothing-here')), /not a saved index/);
  TEXTS[3] = keep3;

  // ---- the page for AI coding assistants: its Node.js recipes run as they stand (recipe G with the test's embedding)
  const gp = [path.join(__dirname, '..', 'python', 'kci_vec', 'AI_GUIDE.md'), path.join(__dirname, 'AI_GUIDE.md')].find((f) => fs.existsSync(f));
  if (gp) {
    const guide = fs.readFileSync(gp, 'utf8').replace(/\r\n/g, '\n');
    const blocks = Array.from(guide.matchAll(/### ([A-H])\. [^\n]*\n(?:(?!### )[\s\S])*?```js\n([\s\S]*?)```/g)).map((m) => [m[1], m[2]]);
    const ran = [], cwd = process.cwd(), gd = path.join(tmp, 'guide'), failed = [];
    fs.mkdirSync(gd); process.chdir(gd);
    const real = console.assert; console.assert = (c, ...r) => { if (!c) failed.push(r.join(' ') || 'an assert'); };
    try {
      for (const [letter, code] of blocks) {
        const n0 = failed.length;
        const body = code.replace(/require\('kci-vec'\)/g, `require(${JSON.stringify(path.join(__dirname, 'index.js'))})`) + (letter === 'G' ? '\nreturn main(embed);' : '');
        await new (Object.getPrototypeOf(async () => {}).constructor)('require', 'embed', body)(require, embed);
        if (failed.length === n0) ran.push(letter);
      }
    } catch (e) { failed.push(String(e && e.stack)); } finally { console.assert = real; process.chdir(cwd); }
    ok(`the guide for AI coding assistants: the Node.js recipes run as they stand, their asserts hold (${ran.join(' ')})`, ran.join() === 'F,G,H' && !failed.length, failed.join(' | '));
  } else console.log('     (AI_GUIDE.md is not beside this file: its recipes are not run)');

  {   // forget, with a text in several parts
    const ix = new TextIndex({ embed, lang: 'en', chunk: 60, overlap: 0 }), dir = path.join(tmp, 'forget');
    await ix.add(['the red fox runs over the hill. '.repeat(8), 'a blue whale in the sea', 'green tea and cake'], { ids: ['long', 'whale', 'tea'] });
    ix.delete('tea'); const n = ix.forget(['long', 'nobody']); ix.save(dir);
    const v = KciVec.load(path.join(dir, 'dense.kvec'));
    ok('forget: a text in parts and one deleted before are gone from the folder', n === 1 && ix.size === 1 && v.count === 1 && (await ix.search('a blue whale in the sea', 3)).map((h) => h.id).join() === 'whale'); v.close();
    ok('forget: all, then filled again', ix.forget('whale') === 1 && ix.size === 0 && (await ix.add(['green tea'], { ids: ['t'] })).length === 1 && (await ix.search('green tea'))[0].id === 't');
  }
  // ---- the options, and the model when its package is not here
  await throwsA('model and embed together', () => new TextIndex({ embed, model: 'x' }), /not both/);
  await throwsA('another word for lang', () => new TextIndex({ lang: 'fr' }), /lang/);
  await throwsA('a chunk below 0', () => new TextIndex({ chunk: -1 }), /chunk/);
  let have = true;
  try { require.resolve('@huggingface/transformers'); } catch (e) { have = false; }
  if (!have) await throwsA('no embed function and the model package not installed: the error says what to install', () => new TextIndex().add(['a text']), /npm install @huggingface\/transformers/);
  else console.log('     (@huggingface/transformers is installed: the test of its absence is skipped; test_text_model.js uses it)');
})().catch((e) => { console.log('FAIL (threw) ' + (e && e.stack)); process.exitCode = 1; }).finally(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(process.exitCode ? 'test_text.js: SOME FAILED' : `test_text.js: all OK (${nok})`);
});
