'use strict';
// The whole round in one file: put vectors in, search, narrow by fields, save encrypted, open again.
//   node example.js
const fs = require('fs');
const os = require('os');
const path = require('path');
const { KciVec, where } = require('./index.js');

// Vectors usually come from an embedding model. Here: 4 hand-made ones of 3 dimensions.
const items = [
  { id: 1, title: 'Dune', vec: [0.9, 0.1, 0.0], fields: { genre: 'scifi', year: 1965 } },
  { id: 2, title: 'Neuromancer', vec: [0.8, 0.2, 0.1], fields: { genre: 'scifi', year: 1984 } },
  { id: 3, title: 'The Big Sleep', vec: [0.1, 0.9, 0.0], fields: { genre: 'crime', year: 1939 } },
  { id: 4, title: 'Gone Girl', vec: [0.2, 0.8, 0.1], fields: { genre: 'crime', year: 2012 } },
];
const title = new Map(items.map((x) => [x.id, x.title]));
const fields = new Map(items.map((x) => [x.id, x.fields]));

const v = new KciVec(3);
v.addMany(items.map((x) => x.id), items.map((x) => x.vec));
v.build();

const show = (label, hits) => console.log(label + ': ' + hits.map((h) => `${title.get(h.id)} (${h.score.toFixed(3)})`).join(', '));
const query = [1, 0, 0];
show('nearest 2', v.search(query, 2));
show('after 1980 only', v.search(query, 2, { filter: where.ids(fields, { year: { $gte: 1980 } }) }));
show('crime only', v.search(query, 2, { filter: where.ids(fields, { genre: 'crime' }) }));

const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'kci-vec-')), 'books.kvec');
v.save(file, 'a pass phrase');                         // encrypted: without the key the file cannot be opened
v.close();
const w = KciVec.load(file, 'a pass phrase');
w.searchAsync(query, 1).then((hits) => {               // the same search on a worker thread
  show('opened again', hits);
  try { KciVec.load(file, 'a wrong key'); } catch (e) { console.log('wrong key: refused'); }
  w.close();
  fs.rmSync(path.dirname(file), { recursive: true, force: true });
});
