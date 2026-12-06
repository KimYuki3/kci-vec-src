'use strict';
// TextIndex with the real language model (intfloat/multilingual-e5-small through @huggingface/transformers).
// Not part of "npm test": it needs that package (npm install --no-save @huggingface/transformers) and, the first
// time, the network to fetch the model.   node test_text_model.js [folder to leave the saved index in]
const fs = require('fs');
const os = require('os');
const path = require('path');
const { TextIndex } = require('./index.js');

let nok = 0;
const ok = (name, cond, extra = '') => { if (!cond) { console.log(`FAIL ${name} ${extra}`); process.exitCode = 1; } else { nok++; console.log(`ok   ${name}`); } };
const filler = 'この段落は就業規則の一般的な説明で、会社の沿革や組織の構成について順に述べています。';
const DOCS = {
  leave: '有給休暇は入社から半年後に 10 日付与されます。申請は 3 営業日前までに上長へ出してください。',
  expense: '経費の精算は月末に締めます。領収書の原本を総務へ提出してください。',
  password: 'パスワードを忘れたときは、内線 1234 の情報システム担当へ連絡してください。',
  travel: 'Business trips abroad need the approval of a director two weeks ahead. Economy class is booked by the travel desk.',
  security: 'Laptops must be locked when you leave your desk. Report a lost device to the security team within one hour.',
  // long: the model reads about 700 Japanese characters of one text; the sentence to find comes after 2,000
  rules: filler.repeat(50) + '社員食堂の営業時間は午前 11 時から午後 2 時までで、支払いは社員証で行います。',
};
const ASK = [['休みは何日もらえますか', 'leave'], ['レシートはどこに出せばよいですか', 'expense'], ['ログインできなくなった', 'password'],
             ['海外出張の手続き', 'travel'], ['I lost my computer', 'security'], ['How many vacation days do I get?', 'leave'], ['昼ごはんはいつ食べられますか', 'rules']];
const out = process.argv[2] || fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-model-'));

(async () => {
  const ix = new TextIndex();
  const t0 = Date.now();
  await ix.add(Object.values(DOCS), { ids: Object.keys(DOCS), fields: Object.keys(DOCS).map((k, i) => ({ n: i, long: k === 'rules' })) });
  console.log(`     added ${ix.size} texts in ${((Date.now() - t0) / 1000).toFixed(1)} s (with loading the model); model ${ix.model}, lang ${ix.lang}, chunk ${ix.chunk}, dim ${ix.dim}`);
  ok('the language is taken from the texts (ja) and the parts are 600 characters', ix.lang === 'ja' && ix.chunk === 600 && ix.dim === 384);
  const got = [];
  for (const [q, want] of ASK) { const h = await ix.search(q, 3); got.push([q, want, h[0].id, h[0].score.toFixed(3), h[1].id, h[1].score.toFixed(3)]); }
  for (const g of got) console.log('     ' + g.join(' | '));
  const right = got.filter((g) => g[1] === g[2]).length;
  // this small model does not find every one: seen 4 of 7 (a synonym and the two questions across languages go to another text)
  ok(`questions worded differently from the texts, Japanese and English, some across the two languages: ${right} of ${ASK.length} find the right text first (at least 4)`, right >= 4);
  const lunch = (await ix.search('昼ごはんはいつ食べられますか', 1))[0];
  ok('the sentence at the end of a long text is found, and the part that matched holds it', lunch.id === 'rules' && lunch.text.includes('社員食堂') && lunch.span[0] > 1500);
  const narrowed = await ix.search('休みは何日もらえますか', 3, { where: { long: true } });
  ok('where= narrows it', narrowed.length === 1 && narrowed[0].id === 'rules');
  for (const key of [undefined, 'a passphrase']) {
    const dir = path.join(out, key ? 'node_key' : 'node_plain');
    ix.save(dir, key);
    const b = TextIndex.load(dir, key);
    let bad = 0;
    for (const [q] of ASK) if (JSON.stringify(await b.search(q, 3)) !== JSON.stringify(await ix.search(q, 3))) bad++;
    ok(`saved${key ? ' with a key' : ''} and opened again without naming the model: the same answers (${bad} differ)`, bad === 0 && b.model === ix.model && b.lang === 'ja');
  }
  fs.writeFileSync(path.join(out, 'docs.json'), JSON.stringify(DOCS));
  fs.writeFileSync(path.join(out, 'node_answers.json'), JSON.stringify(await Promise.all(ASK.map(async ([q]) => [q, (await ix.search(q, 3)).map((h) => [h.id, h.score, h.span])]))));
  // a folder the Python client wrote (saved by TextIndex("en", mode="dense") with the same texts and string ids), when one is given
  const py = path.join(out, 'py_plain');
  if (fs.existsSync(path.join(py, 'meta.json'))) {
    const p = TextIndex.load(py);
    const want = JSON.parse(fs.readFileSync(path.join(out, 'py_answers.json'), 'utf8'));
    let bad = 0, worst = 0;
    for (const [q, hits] of want) {
      const h = await p.search(q, hits.length);
      if (h.map((x) => x.id).join() !== hits.map((x) => x[0]).join()) bad++;
      h.forEach((x, j) => { worst = Math.max(worst, Math.abs(x.score - hits[j][1])); });
    }
    ok(`a folder written by the Python client: the same texts in the same order (${bad} of ${want.length} differ), scores within ${worst.toExponential(1)}`, bad === 0 && worst < 5e-3 && p.size === Object.keys(DOCS).length);
  } else console.log('     (no folder from the Python client in ' + out + ': that part is skipped)');
})().catch((e) => { console.log('FAIL (threw) ' + (e && e.stack)); process.exitCode = 1; }).finally(() => {
  console.log(process.exitCode ? 'test_text_model.js: SOME FAILED' : `test_text_model.js: all OK (${nok})`);
});
