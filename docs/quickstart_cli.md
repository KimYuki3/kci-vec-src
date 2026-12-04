# Without writing code: put the documents of a folder in, and ask

You can search the documents in a folder without writing a program: two commands.
Nothing leaves this machine.

Steps 0 to 6 were typed top to bottom in a fresh environment (2026-12-04, kci-vec 0.2.30, Windows 11 PowerShell,
Python 3.12). Step 7 was run on Linux (Ubuntu 24.04, Python 3.12), the models already downloaded. Typing a passphrase at `--ask-key`
was tried on Linux only. Not run on macOS by hand. The Japanese version of this page is
[quickstart_cli_ja.md](quickstart_cli_ja.md).

## 0. What you need

| | |
|---|---|
| Machine | Windows (x86-64), Linux (x86-64). macOS: not tried with these steps |
| Python | 3.8 or later |
| Install | `pip install kci-vec`; to read PDF files too, `pip install pypdf` |

No language model is needed and nothing is downloaded: this way of searching finds files by their words.

## 1. Put the files in

Say your documents are in a folder named `papers` (folders inside it are read too).

```
kci-vec add my_index papers
```

```
language: en (taken from the files; --lang ja chooses the other)
my_index: 3 added, 0 replaced, 0 skipped; 3 files in the index
```

- `my_index` is the name of a folder that is made now (any name). It holds the data for searching.
- The language of a new index (English or Japanese) is taken from the files (from 0.2.30). `--lang en` or
  `--lang ja` chooses it yourself.
- What is read: text files (`.txt` `.md` `.csv` and the like; UTF-8 or Shift_JIS), Word (`.docx`), PowerPoint
  (`.pptx`), Excel (`.xlsx`), and PDF when `pypdf` is installed. A file that cannot be read is named with the
  reason and skipped.
- If `kci-vec` is not found, `python -m kci_vec add my_index papers` does the same.
- On Windows use 0.2.29 or later: earlier versions put the index's files in the wrong place when the folder name
  is not in plain letters.

## 2. Ask

```
kci-vec search my_index "how many days of paid leave"
```

```
1. C:/…/papers/rules/leave.txt  (score 3.531, 45% of the question's words)
   Paid leave: 10 days are granted after six months of service. Apply three business days ahead to your manager.
2. C:/…/papers/expenses.txt  (score 0.470, 6% of the question's words)
   Expense reports close at the end of the month. Hand the original receipts to general affairs.
```

- The files that match come back with the part that matched. `-k 10` shows up to 10 (5 without it).
- `45% of the question's words` says how much of the question is in that document. A small share (the second
  answer above) may be a chance overlap. When even the best answer holds less than 10 %, one line says so.
- Files are found by their words, as written: ask with words that are in the documents. `vacation` finds
  nothing here (the document says `leave`), and `receipt` does not find `receipts`. Step 7 is for that.

## 3. New and changed files

Type the same command again. Only new and changed files are read.
Files that are gone from the folder (moved, renamed, deleted) leave the index too.

```
kci-vec add my_index papers
```

```
my_index: 0 added, 1 replaced, 1 removed (no longer on the disk), 1 unchanged, 0 skipped; 2 files in the index
```

To take one file out of the index (if it is still in the folder, the next `add` of the folder puts it back):

```
kci-vec delete my_index papers/expenses.txt
```

## 4. Narrow the search

Every file carries `ext` (the ending), `name` (the file name), `path`, `modified` (the day it was last changed,
as `2026-12-04`) and `size` (bytes).

```
kci-vec search my_index "receipts" --where ext=.txt
kci-vec search my_index "password" --where "modified>=2026-01-01" --where "name!=notes.txt"
```

- The signs: `=` `!=` `>` `>=` `<` `<=`. Several `--where` must all hold.
- With `>` or `<`, put the whole condition in `"…"` (without them the shell reads it as "write the output to a file").
- A mistyped name is answered with the list of names that exist.

## 5. When the contents must not be readable (encryption)

```
kci-vec add secret_index papers --ask-key
kci-vec search secret_index "password" --ask-key
```

You are asked for a passphrase (twice when the index is made, against a typing slip). Inside the index folder
neither the texts nor the file names can be read. A forgotten passphrase cannot be recovered. Instead of typing
it every time, you can put it in the environment variable `KCI_VEC_KEY`.

It is the index folder that is encrypted. Your `papers` folder is left as it is.

## 6. See what is in the index

```
kci-vec info my_index --files
```

```
my_index: 3 files, searched by words, language en, not encrypted
  endings: .txt 2, .md 1
  C:/…/papers/expenses.txt
  C:/…/papers/password.md
  C:/…/papers/rules/leave.txt
```

## 7. Finding documents that use other words (search by meaning)

To find "Paid leave: 10 days …" with `vacation`, make an index that uses a language model.

```
pip install torch transformers
kci-vec add meaning_index papers --meaning
kci-vec search meaning_index "vacation"
```

```
1. /…/papers/rules/leave.txt  (score 0.766)
   Paid leave: 10 days are granted after six months of service. Apply three business days ahead to your manager.
```

- The tools are several hundred MB. The first run downloads the language models (several hundred MB); after
  that nothing is fetched.
- `--meaning` is chosen when the index is made (to change later, make a new index under another name).
- Reading the documents takes much longer than in the word-only way.
- The language models are chosen by the language of the index (see step 1). The Japanese ones also need
  `pip install fugashi unidic-lite`.
- In the run for this page, four questions worded differently from four short documents each found the right one.
  That is a small check, not a measurement.

## When something goes wrong

| What you see | What to do |
|---|---|
| `… is not an index` | The index name is wrong: use the name you gave to `kci-vec add name folder` |
| `no text files in …` | No file of a kind that is read. `--all` tries files of every ending |
| `skipped: … is a PDF: reading PDF files needs the package pypdf` | `pip install pypdf` |
| `skipped: … holds no text (scanned pages?)` | A PDF of scanned paper: it holds no letters (no character recognition is done) |
| `nothing found` | The words are not in the documents. Ask with words from the documents, or use step 7 |
| `… is encrypted: give the passphrase …` | Add `--ask-key`, or set the environment variable `KCI_VEC_KEY` |
| `… was made from a program …` | An index made from a Python program cannot be opened by this command |

Using it from a Python program: [API.md](API.md).
