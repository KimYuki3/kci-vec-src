# kci-vec: guide for AI coding assistants

You are adding search to someone's program with kci-vec. This page is the whole of what you need for the common
cases: pick one row of the table, copy its recipe, change the data. The recipes marked python and js are run by
the project's tests as they stand (B, D, E, F, G, H); A and C need files or a language model and are not.
Print this page any time with `kci-vec guide` (Python) or read `node_modules/kci-vec/AI_GUIDE.md` (Node.js).

kci-vec is a search index that lives inside the program: no server, no account, nothing leaves the machine. An index
can be saved encrypted. With nothing else given, a search by vectors or by meaning compares the question with every
item (the exact answer, nothing is missed); a search by words answers the items that share a word with the question.

## 1. Pick the case

| The user has | Language | Use | Recipe |
|---|---|---|---|
| a folder of documents, wants no code | - | the command `kci-vec` | A |
| texts, wants to find them by their words | Python | `TextIndex(..., mode="sparse", sparse="bm25")` | B |
| texts, wants to find them by meaning | Python | `TextIndex("ja")` or `TextIndex("en")` | C |
| texts, wants to find them by meaning | Node.js | `TextIndex` | G |
| texts, and an embedding function or service of their own | Node.js | `new TextIndex({ embed })` | G |
| vectors already made, with ids, texts, fields | Python | `TextIndex(mode="dense", dense="vectors")` | D |
| vectors already made, with ids, texts, fields | Node.js | `Store` | F |
| vectors only, whole-number ids, fine control | Python / Node.js | `KciVec` | E / H |
| items, and wants every one alike to a question (how many are alike), none missed | Python / Node.js | `search_within` / `searchWithin` | I |
| code already written for Chroma (`chromadb`) or faiss | Python | `from kci_vec import chroma as chromadb` / `from kci_vec import faiss`: change the import only, the rest stays | - |

Install: `pip install kci-vec` (Windows x64, Linux x64 and arm64, macOS: no compiler needed) or `npm install kci-vec`
(Windows x64, Linux x64, macOS on Apple silicon: no compiler needed; elsewhere it builds with gcc / cc).

## 2. Recipes

### A. A folder of documents, from the command line

```
pip install kci-vec pypdf
kci-vec add my_index path/to/folder          # reads .txt .md .csv .docx .pptx .xlsx .pdf; run again after files change
kci-vec search my_index "the question" -k 5
kci-vec search my_index "the question" --json        # for a program: one JSON document on standard output
kci-vec info my_index --files
```

Files are found by their words as written. `--ask-key` (or the environment variable `KCI_VEC_KEY`) encrypts the index.

### B. Python: texts, found by their words (no model, nothing downloaded)

```python
from kci_vec.text import TextIndex

ix = TextIndex("en", mode="sparse", sparse="bm25")        # "ja" for Japanese texts (no extra package needed)
ix.add(["Paid leave: 10 days are granted after six months of service.",
        "Expense reports close at the end of the month."],
       ids=["leave", "expense"],
       fields=[{"year": 2025}, {"year": 2024}])
hits = ix.search("paid leave days", k=5)                   # [Hit(id, score, text, fields, ...)], best first
assert hits[0].id == "leave" and hits[0].fields == {"year": 2025}
hits = ix.search("reports", k=5, where={"year": {"$lte": 2024}})
assert [h.id for h in hits] == ["expense"]

text, fields = ix.get("leave")                             # one record by its id (KeyError when there is none)
ix.add(["Paid leave: 12 days are granted after six months."], ids=["leave"], fields=[fields], replace=True)
assert ix.search("12 days", k=1, where={"year": 2025})[0].id == "leave"
recent = [i for i in ix.ids() if ix.get(i)[1].get("year", 0) >= 2025]     # by the fields alone, without a question
assert recent == ["leave"]
ix.set_fields("leave", {"year": 2026, "kind": "hr"})       # the fields alone; the new dict takes the place of all of them
assert ix.get("leave")[1] == {"year": 2026, "kind": "hr"}

ix.save("words_index", key="a passphrase")                 # a folder (saving into it again overwrites); key=None: not encrypted
ix = TextIndex.load("words_index", key="a passphrase")     # RuntimeError: wrong passphrase, or the files were changed
assert len(ix) == 2
ix.delete("expense")                                       # True when it was there
assert len(ix) == 1
```

- Found by words: a record that has none of the question's words is not answered. Fewer than k hits, or none, is
  normal; k may be larger than the number of records.
- `replace=True` puts a whole new record in the place of the old one: give `fields=` again, or the record loses
  its fields. `ix.set_fields(id, {...})` changes the fields alone: the dict you give takes the place of all the
  fields (read them with `get` first to keep the others); `KeyError` when no record has the id.
- There is no search without a question: to list records by their fields, use `ids()` and `get()` as above.
- After `load` you may change the index and `save` into the same folder again. Give `key=` at every save: a save
  without it writes the folder unencrypted.
- `load` of a folder that is not there, or is not an index, raises `RuntimeError` too: check that the folder exists
  when "not made yet" must be told from a wrong passphrase. `delete` of an id that is not there returns False.
- `add(..., replace=True)`, `delete(id)`, `get(id)`, `ids()`, `where=`, `save`, `load` are the same in B, C and D.

### C. Python: texts, found by meaning (a language model; the first run downloads it)

```
pip install kci-vec torch transformers        # Japanese texts also need: fugashi unidic-lite
```

```py
from kci_vec.text import TextIndex

ix = TextIndex("en")                   # "ja" for Japanese. Meaning and words together (hybrid)
ix.add(["Paid leave: 10 days are granted after six months of service."], ids=["leave"])
hits = ix.search("how many vacation days do I get?", k=5)
```

Everything else is as in B.

### D. Python: your own vectors, with string ids, texts and fields

```python
import numpy as np
from kci_vec.text import TextIndex

vecs = np.random.default_rng(0).standard_normal((3, 384)).astype(np.float32)    # stand-ins for your embeddings
ix = TextIndex(mode="dense", dense="vectors")              # metric="l2" or "ip" when the length of a vector matters
ix.add(["red apples", "green tea", "black coffee"], ids=["a", "b", "c"], vectors=vecs,
       fields=[{"kind": "fruit"}, {"kind": "drink"}, {"kind": "drink"}])
hits = ix.search(vector=vecs[1], k=2, where={"kind": "drink"})
assert hits[0].id == "b"
ix.add(["green tea, a new text"], ids=["b"], vectors=vecs[1:2], fields=[{"kind": "drink"}], replace=True)
ix.delete("c")
ix.save("vectors_index", key="a passphrase")
ix = TextIndex.load("vectors_index", key="a passphrase")
assert len(ix) == 2 and ix.get("b") == ("green tea, a new text", {"kind": "drink"})
```

### E. Python: vectors only (`KciVec`), whole-number ids

```python
import numpy as np
from kci_vec import KciVec

emb = np.random.default_rng(0).standard_normal((2000, 64)).astype(np.float32)
v = KciVec(dim=64)                                         # cosine; metric="l2" or "ip" for the others
v.add_many(np.arange(2000), emb)                           # ids: whole numbers
v.build()                                                  # needed before the first search
hits = v.search(emb[7], k=10)                              # [(id, score), ...], best first
assert hits[0][0] == 7
hits = v.search(emb[7], k=10, filter={3, 7, 42})           # only these ids may be answered
v.insert(5000, emb[0]); v.delete(5000)                     # change a built index
v.save("index.kv", key="a long secret")
w = KciVec.load("index.kv", key="a long secret", rerank=200)
assert w.search(emb[7], k=1)[0][0] == 7
```

### F. Node.js: your own vectors, with string ids, texts and fields (`Store`)

```js
const { Store } = require('kci-vec');

const s = new Store();                                     // { metric: 'l2' } or 'ip' when the length of a vector matters
s.add([{ id: 'manual-12', vector: [0.1, 0.9, 0.2], text: 'How to reset the password', fields: { year: 2024, tags: ['howto', 'it'] } },
       { id: 'memo-3', vector: [0.8, 0.1, 0.3], text: 'Expense reports close at month end', fields: { year: 2025 } }]);
let hits = s.search([0.2, 0.8, 0.1], 5);                   // [{ id, score, text, fields }], best first
console.assert(hits[0].id === 'manual-12');
hits = s.search([0.2, 0.8, 0.1], 5, { where: { year: { $gte: 2025 } } });
console.assert(hits.length === 1 && hits[0].id === 'memo-3');
hits = s.search([0.2, 0.8, 0.1], 5, { where: { year: { $lte: 2024 }, tags: 'howto' } });   // both must hold; tags is a list
console.assert(hits.length === 1 && hits[0].id === 'manual-12');
const old = s.get('memo-3');                               // { text, fields } of one record, or null
s.add([{ id: 'memo-3', vector: [0.7, 0.2, 0.3], text: 'a new text', fields: old.fields }], { replace: true });
s.delete('manual-12');                                     // true when it was there
s.save('store_folder', 'a passphrase');                    // without the key nothing in the folder is readable
const again = Store.load('store_folder', 'a passphrase');  // throws: wrong passphrase, or the files were changed
console.assert(again.size === 1 && again.get('memo-3').fields.year === 2025);
```

- `Store` needs no `build()`, and none of its calls is async. `ids()` lists the ids.
- A replace puts a whole new record in the place of the old one: give the vector, the text and the fields again, or
  the record loses them. There is no call that changes the fields alone: `get` the record and `add` it again.
- `get` gives the text and the fields, not the vector: keep your vectors, or take them from your own data, when you
  replace a record or look for items like one that is in the index (search with its vector for k + 1 and drop its
  own id: it comes first).
- `new Store({ metric: 'l2' })`: the metric is kept in the saved folder, `Store.load` takes no option for it.
- Saving into the same folder again overwrites it. Give the passphrase at every save.

### G. Node.js: texts, found by meaning (`TextIndex`)

```
npm install kci-vec @huggingface/transformers       # the second package runs the language model on this machine
```

```js
const { TextIndex } = require('kci-vec');

async function main(embed) {
  const ix = new TextIndex(embed ? { embed } : {});        // nothing given: a multilingual model, downloaded at the first use
  await ix.add(['Paid leave: 10 days are granted after six months of service.',
                'Expense reports close at the end of the month.'],
               { ids: ['leave', 'expense'], fields: [{ year: 2025 }, { year: 2024 }] });
  let hits = await ix.search('paid leave days', 3);        // [{ id, score, text, span, fields }], best first
  console.assert(hits[0].id === 'leave');
  hits = await ix.search('paid leave days', 3, { where: { year: { $lte: 2024 } } });
  console.assert(hits.length === 1 && hits[0].id === 'expense');
  const old = ix.get('leave');                             // { text, fields } of one record, or null
  await ix.add(['Paid leave: 12 days are granted after six months.'], { ids: ['leave'], fields: [old.fields], replace: true });
  console.assert(ix.get('leave').fields.year === 2025 && ix.size === 2);
  ix.save('text_folder', 'a passphrase');                  // not async
  const again = TextIndex.load('text_folder', 'a passphrase', embed ? { embed } : {});
  console.assert(again.size === 2);
  again.delete('expense');                                 // true when it was there
  console.assert(again.size === 1);
}
```

- `add` and `search` are async (the model or your function runs in them); `get`, `delete`, `save`, `load` are not.
- With an embedding service instead of the local model: `new TextIndex({ embed })` where
  `embed = async (texts, isQuery) => vectors` returns one array of numbers (or `Float32Array`) per text. `isQuery` is
  true for the question of a search and false for the texts of an `add` (some services want to know). The vectors
  are compared by cosine; they need not be of length 1.
- An index made with your own `embed` needs it again at `load` (`TextIndex.load(dir, key, { embed })`); without it
  `load` throws and says so.
- A replace puts a whole new record in the place of the old one: give the fields again.

### H. Node.js: vectors only (`KciVec`), whole-number ids

```js
const { KciVec } = require('kci-vec');

const v = new KciVec(3);                                   // 3 dimensions, cosine; { metric: 'l2' } or 'ip' for the others
v.addMany([1, 2, 3], [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]]);
v.build();                                                 // needed before the first search
const hits = v.search([1, 0, 0], 2);                       // [{ id, score }], best first
console.assert(hits[0].id === 1 && hits[1].id === 3);
v.save('my.kvec', 'a passphrase');
const w = KciVec.load('my.kvec', 'a passphrase');
console.assert(w.search([1, 0, 0], 1)[0].id === 1);
```

### I. Every item alike to a question, none missed (how many are alike)

`search(k=...)` returns k items whatever they are. When the user asks "how many past cases were like this one" or
"all the questions asked before that mean the same", use `search_within`: it returns as many as are at least as near
as a line (0, 3 or 2,000). It counts items alike in meaning. It does not tell the passages that hold the answer to a
question from passages on the same topic that do not: for "every passage that answers this", take the top hits of
`search` (20 - 100) and let a language model read them (or show them to the user).

A line must always be given: which score means "alike" depends on the model and the data, and no fixed line fits
all. Without labelled examples, use `score="auto"` and show the hits with their scores:

    hits = ix.search_within("question", score="auto")   # where the scores drop the most below the nearest
    for h in hits: print(round(h.score, 3), h.text)

"auto" always returns something (it cannot say "none"), and the count is a first guess: on Quora's duplicate
questions about 0.94 of what it returned was right and 0.76 of the alike ones were found. Say so to the user, and
offer to mark a few of the hits right or wrong. With those marks, let `choose_line` pick the line for their data and
pass it as `min_score` (then "none alike" gives `[]`). `hit.score` here is the meaning side's score (the cosine); in a
hybrid index `search` scores the same pair otherwise (meaning and words merged): do not compare the two.

```python
import numpy as np
from kci_vec.text import TextIndex

rng = np.random.default_rng(0)
topic = rng.standard_normal(64).astype(np.float32)
emb = np.vstack([topic + 0.1 * rng.standard_normal((30, 64)), rng.standard_normal((5000, 64))]).astype(np.float32)
ix = TextIndex(mode="dense", dense="vectors", verbose=False)    # verbose=False: no progress lines
ix.add([f"ticket {i}" for i in range(len(emb))], ids=[f"t{i}" for i in range(len(emb))], vectors=emb)

# labelled examples: pairs (question, id). A question is a text, or (index of your own vectors) its vector.
# One question may be in several pairs. Give ordinary examples as they come, not only the hardest. Among the
# unlike pairs, include the top answer of a question that has nothing alike: that sets how high "nothing" reaches.
q1 = topic + 0.1 * rng.standard_normal(64).astype(np.float32)
q2 = rng.standard_normal(64).astype(np.float32)                  # a question with nothing alike
alike = [(q1, "t0"), (q1, "t5"), (q1, "t17")]
unlike = [(q1, "t100"), (q1, "t2000"), (q2, ix.search(vector=q2, k=1)[0].id)]
line, right, total = ix.choose_line(alike=alike, unlike=unlike)   # right: examples on the correct side, of total

new = topic + 0.1 * rng.standard_normal(64).astype(np.float32)
hits = ix.search_within(vector=new, score="auto", min_score=line)   # hits as search() gives; each id once
assert len(hits) == 30
lone = rng.standard_normal(64).astype(np.float32)                   # a question nothing is alike to
assert ix.search_within(vector=lone, score="auto", min_score=line) == []
```

- `score="auto"`: the line goes where the scores drop the most, below the nearest item. `min_score` then drops every
  hit below it, so the answer is `[]` when even the nearest is below it. Without `min_score` "auto" always returns
  something. A fixed line instead: `ix.search_within(vector=new, score=0.85)` (every item with score >= 0.85).
- Questions in words: `ix.search_within("question", score="auto", min_score=line)` and
  `choose_line(alike=[("question", id), ...], ...)` with question texts. A long text is answered once, at its best
  part. `TextIndex("ja", verbose=False)` hides the progress lines of adding (not those of loading the model).
- Vectors only (`KciVec`, whole-number ids): `v.search_within(vec, score=0.9)` or `v.search_within(vec, score="auto",
  min_score=0.9)`, returns `[(id, score), ...]`. It has no `choose_line`: use `TextIndex(mode="dense", dense="vectors")`
  as above when the user has labelled examples.
- Check the labelled pairs: the top answer used as "unlike" must really be unlike (if it is in fact alike, label it
  alike). `right < total` means no line parts the examples: look at their scores with `search`; more examples help,
  and an embedding that gives unrelated texts high scores cannot be fixed by the line.
- Node.js (`TextIndex` searches by meaning only, `score` is the cosine; hits are `{ id, score, text, span, fields }`
  as from `search`; `KciVec` has `searchWithin(vec, 0.9)` / `searchWithin(vec, 'auto', { minScore })` too):

```js
const nothing = (await ix.search('a question with nothing alike', 1))[0].id;     // check it is really unlike
const { line, right, total } = await ix.chooseLine(
  [['how do I reset my password', 'pw-1'], ['how do I reset my password', 'pw-4']],   // [question, id] alike
  [['how do I reset my password', 'faq-17'], ['a question with nothing alike', nothing]]);   // unlike
const hits = await ix.searchWithin('I forgot my password', 'auto', { minScore: line, where: { lang: 'en' } });
// hits.length: how many entries match (all of them); [] when nothing does
```
- `metric="l2"`: `score` is the largest squared distance kept ("auto" is for cosine). A and B / A or B / A but not B:
  take the sets of ids of two answers.

## 3. Conditions on fields (`where`)

Python: `ix.search(..., where={...})`. Node.js: the third argument, `search(question_or_vector, k, { where: {...} })`.
The condition itself is the same in both. `{"genre": "scifi"}`: the field has that value. Comparisons go inside the
field: `{"year": {"$gte": 2000, "$lt": 2010}}`, with `$eq $ne $gt $gte $lt $lte $in $nin $contains $exists`.
Several fields in one object must all hold: `{"year": {"$lte": 2024}, "tags": "howto"}`. Other ways to combine:
`{"$or": [cond, cond]}`, `{"$and": [cond, cond]}`, `{"$not": cond}`.

A value kept in a field is a string, a number, true / false, or a list of those. A field that holds a list matches
when one of its items does: `{"tags": "howto"}` finds the records whose `tags` has "howto". `$contains` is the same
for a list, and for a string it looks for a part of it.

A field name that no record has is an error (it names the fields that exist). A value that no record has is not:
the answer is empty.

## 4. The score

| Search | Meaning of `score` |
|---|---|
| by meaning, or by vectors with cosine (the default) | the cosine: larger = nearer, at most 1 |
| by vectors with `metric="l2"` (Node.js: `{ metric: 'l2' }`) | the squared distance: smaller = nearer (take the square root for the distance itself) |
| by vectors with `metric="ip"` | the inner product: larger = nearer |
| by words, and words with meaning together | larger = better; no fixed range, do not compare across questions |

Hits always come best first.

## 5. Things that go wrong, and what to do

| What you see | Cause | Do |
|---|---|---|
| "not built" on a search (`KciVec`) | `build()` was not called after adding | call `build()` once after `add` / `add_many` |
| an id is refused as "already" there (`ValueError` in Python) | adding an id twice | pass `replace=True` (Python) / `{ replace: true }` (Node.js), with the fields again |
| "no record has the field ..." (`ValueError` in Python) | a mistyped field name in `where` | use a name from the error's list |
| a `where` search misses a record after it was replaced | the replace was made without its fields | give the fields in every replace |
| `load` fails: "wrong key ...", "saved with a key" (`RuntimeError` in Python, an `Error` in Node.js) | wrong or missing passphrase, or the files were changed | there is no recovery without the passphrase; ask the user for it. A folder or file that is not there fails in the same way: check that it exists first. Node.js also prints a line `kci_vec_load: wrong key` on standard error; Python prints nothing besides the exception |
| a query of all zeros is refused (cosine) | the vector has no direction | check the embedding step; do not search with an empty text |
| a warning about `rerank: 0` / no floats | the index was made to save memory and can miss items | leave `rerank` at its default unless the user asked to save memory |
| Node.js: "the native part could not be loaded" | no ready-made binary for this machine and no compiler | install gcc / cc, then install kci-vec again |
| Node.js: "@huggingface/transformers ... not installed" | `TextIndex` without an `embed` function needs it | `npm install @huggingface/transformers`, or give `embed` |

## 6. Rules to keep

- Do not change the search settings to "make it faster" unless the user asks: the defaults give the exact answer.
- One writer at a time: do not add or delete while another thread or task is searching the same index.
- `KciVec` ids are whole numbers; `Store`, and `TextIndex` with `ids=[...]` of strings, take string ids. Do not mix
  the two kinds in one index.
- The vectors of one index must all come from the same embedding model, and the question's vector too.
- A saved index is a file (`KciVec`) or a folder (`TextIndex`, `Store`). Never write the passphrase into the source
  code; read it from the environment or ask the user.
- The index is not the user's database: keep the records (texts, fields) in the user's own data as well, and
  rebuild the index from them when in doubt.
- A folder saved by `Store` or by the Node.js `TextIndex` (default model) is opened by the Python client, and the
  other way round. An index searched by words (`sparse=`) is Python only.
- After writing the integration, run it once on a few of the user's real items and show the user the hits.

## 7. More

- Python reference: `docs/API.md` in the source repository (https://github.com/KimYuki3/kci-vec-src).
- Node.js reference: `README.md` and `index.d.ts` in the package.
- The command line, step by step: `docs/quickstart_cli.md` (English), `docs/quickstart_cli_ja.md` (Japanese).
