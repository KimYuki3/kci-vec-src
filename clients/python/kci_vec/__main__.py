"""kci-vec on the command line: search a folder of text files without writing code.

    python -m kci_vec add my_index notes/ report.txt        # put files (or whole folders) in; again later for new ones
    python -m kci_vec search my_index "paid leave days"     # the best matching files, with the part that matched
    python -m kci_vec info my_index
    python -m kci_vec delete my_index notes/old.txt

(Installed with pip, the same as the command `kci-vec ...`.)

The index is a folder (a saved kci_vec.text.TextIndex). Every file is one text; long files are cut into parts by
TextIndex and a search answers with the part that matched. Each file carries the fields path, name, ext and
modified (the day it was last changed, "2026-12-04") and size (bytes), so --where ext=.md or
--where "modified>=2026-01-01" narrows a search (several --where must all hold; a whole condition may be given as JSON). A file added again replaces its earlier text;
when a folder is added again, files that are no longer in it leave the index (--keep keeps them).

Besides text files (UTF-8 or Shift_JIS), Word (.docx), PowerPoint (.pptx) and Excel (.xlsx) files are read as they
are; PDF files
when the package pypdf is installed (pip install pypdf). Scanned pages hold no text and are skipped.

By default files are found by their words (nothing to download). `add --meaning` (when the index is made) also
searches by meaning; that needs torch and transformers and downloads a language model once.
A passphrase encrypts the index: --ask-key asks for it, or set the environment variable KCI_VEC_KEY."""
import argparse, datetime, getpass, json, os, re, sys, zipfile
import xml.etree.ElementTree as ET

TEXT_EXT = (".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".log", ".html", ".htm", ".xml", ".yaml", ".yml", ".ini", ".cfg",
            ".toml", ".tex", ".py", ".js", ".ts", ".c", ".h", ".cpp", ".java", ".go", ".rs", ".rb", ".sh", ".sql", ".srt", ".org", "")
OFFICE_EXT = (".docx", ".pptx", ".xlsx", ".pdf")


class Stop(Exception):
    """a mistake of the caller: said in one line, exit code 2"""


def _local(tag): return tag.rsplit("}", 1)[-1]


def _docx(path):
    """the paragraphs of a Word file (tables too, cell by cell), one per line"""
    with zipfile.ZipFile(path) as z: root = ET.fromstring(z.read("word/document.xml"))
    out = []
    def own(el, buf):                                       # the text of a paragraph without the paragraphs inside it (text boxes)
        for ch in el:
            t = _local(ch.tag)
            if t == "p": continue
            if t == "t": buf.append(ch.text or "")
            elif t == "tab": buf.append("\t")
            elif t in ("br", "cr"): buf.append("\n")
            else: own(ch, buf)
    for par in root.iter():
        if _local(par.tag) != "p": continue
        buf = []; own(par, buf)
        line = "".join(buf)
        if line.strip(): out.append(line)
    return "\n".join(out)


def _pptx(path):
    """the texts of every slide, slide by slide"""
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
        out = []
        for n in names:
            pars = []
            for par in ET.fromstring(z.read(n)).iter():
                if _local(par.tag) != "p": continue
                line = "".join(el.text or "" for el in par.iter() if _local(el.tag) == "t")
                if line.strip(): pars.append(line)
            if pars: out.append("\n".join(pars))
    return "\n\n".join(out)


def _xlsx(path):
    """the cells of an Excel file, sheet by sheet, a row per line (texts and numbers as stored; formulas give their last value)"""
    with zipfile.ZipFile(path) as z:
        names = z.namelist(); shared = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")):
                shared.append("".join(el.text or "" for el in si.iter() if _local(el.tag) == "t"))
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[-1]))
        out = []
        for n in sheets:
            rows = []
            for row in ET.fromstring(z.read(n)).iter():
                if _local(row.tag) != "row": continue
                cells = []
                for c in row:
                    if _local(c.tag) != "c": continue
                    kind = c.get("t"); v = next((e for e in c if _local(e.tag) == "v"), None)
                    if kind == "inlineStr": val = "".join(e.text or "" for e in c.iter() if _local(e.tag) == "t")
                    elif v is None or v.text is None: val = ""
                    elif kind == "s": val = shared[int(v.text)] if v.text.isdigit() and int(v.text) < len(shared) else ""
                    else: val = v.text
                    if val.strip(): cells.append(val)
                if cells: rows.append("\t".join(cells))
            if rows: out.append("\n".join(rows))
    return "\n\n".join(out)


def _pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        return None, "is a PDF: reading PDF files needs the package pypdf (pip install pypdf)"
    try:
        r = PdfReader(path)
        if r.is_encrypted: return None, "is a PDF locked with a password"
        text = "\n".join((pg.extract_text() or "") for pg in r.pages)
    except Exception as e:                                   # a damaged file: whatever the reader raises
        return None, f"cannot be read as a PDF ({type(e).__name__})"
    return (text, None) if text.strip() else (None, "holds no text (scanned pages?)")


def _read(path):
    """the text of a file, or (None, why). UTF-8 first (with or without a mark), then the Japanese Windows code page.
    .docx / .pptx are unpacked here; .pdf through pypdf when it is installed."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf": return _pdf(path)
    if ext in (".docx", ".pptx", ".xlsx"):
        try:
            return {".docx": _docx, ".pptx": _pptx, ".xlsx": _xlsx}[ext](path), None
        except Exception:                                    # a damaged file: BadZipFile, zlib.error, NotImplementedError, RuntimeError (a locked member) ...
            return None, "cannot be read as " + {".docx": "a Word", ".pptx": "a PowerPoint", ".xlsx": "an Excel"}[ext] + " file (damaged, or locked with a password)"
    try:
        with open(path, "rb") as f: raw = f.read()
    except OSError as e:
        return None, f"cannot be read ({e.strerror or e})"
    if b"\x00" in raw[:4096]: return None, "is not a text file"
    for enc in ("utf-8-sig", "cp932"):
        try: return raw.decode(enc), None
        except UnicodeDecodeError: pass
    return None, "is not UTF-8 (nor Shift_JIS) text"


def _files(args_paths, all_files):
    out, missing = [], []
    for p in args_paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for n in sorted(names):
                    if not n.startswith((".", "~$")) and (all_files or os.path.splitext(n)[1].lower() in TEXT_EXT + OFFICE_EXT): out.append(os.path.join(root, n))
        elif os.path.isfile(p): out.append(p)
        else: missing.append(p)
    if missing: raise Stop("not found: " + ", ".join(missing))
    seen, uniq = set(), []
    for p in out:
        a = os.path.abspath(p)
        if a not in seen: seen.add(a); uniq.append(p)
    return uniq


def _key(a, new=False):
    if getattr(a, "ask_key", False):
        k = getpass.getpass("passphrase: ")
        if not k: raise Stop("an empty passphrase was given")
        # a new index: typed twice, so that a slip of the finger does not lock its maker out (there is no way back)
        if new and getpass.getpass("the same passphrase again: ") != k: raise Stop("the two passphrases differ; nothing was made")
        return k
    return os.environ.get("KCI_VEC_KEY") or None


def _is_index(path): return os.path.isfile(os.path.join(path, "meta.json"))


def _open(path, key):
    from .text import TextIndex
    if not _is_index(path): raise Stop(f"{path} is not an index (make one with: kci-vec add {path} <files or folders>)")
    from .text import PRESETS
    try:
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f: meta = json.load(f)
        if not isinstance(meta, dict): raise ValueError("not a dict")
    except (OSError, ValueError) as e:
        raise Stop(f"{path} cannot be opened (its meta.json cannot be read: {e})")
    # an index made from Python with a model or ids of the caller's own (kci_vec.langchain, dense=, ids=["a", ...])
    if meta.get("names") or meta.get("lang") not in PRESETS or (meta.get("mode") != "sparse" and meta.get("dense") != PRESETS[meta["lang"]].get("dense")):
        raise Stop(f"{path} was made from a program (its own language model or its own ids); this command cannot open it")
    try:
        return TextIndex.load(path, key=key, verbose=False)
    except RuntimeError as e:
        m = str(e)
        if "saved with a key" in m: raise Stop(f"{path} is encrypted: give the passphrase with --ask-key (or the environment variable KCI_VEC_KEY)")
        raise Stop(f"{path} cannot be opened ({m})" + ("; a wrong passphrase?" if key and meta.get("encrypted") else ""))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        raise Stop(f"{path} cannot be opened (a file of the index is missing or damaged: {type(e).__name__}: {e})")


def _full(path):
    """the path a file is filed under: absolute, / between the parts; on Windows in the case the disk has it"""
    p = os.path.abspath(path)
    if os.name == "nt" and os.path.exists(p):
        try: p = os.path.realpath(p)                        # C:\docs\a.TXT typed as c:\DOCS\A.txt is the same file
        except OSError: pass
        if p.startswith("\\\\?\\"): p = p[4:]
    return p.replace("\\", "/")


def _fields(path):
    st = os.stat(path)
    try: day = datetime.date.fromtimestamp(st.st_mtime).isoformat()
    except (OSError, OverflowError, ValueError): day = "1970-01-01"      # a time the system cannot turn into a day
    return {"path": _full(path), "name": os.path.basename(path), "ext": os.path.splitext(path)[1].lower(),
            "modified": day, "size": st.st_size, "mtime": int(st.st_mtime)}


def _id_of(ix, path):
    from .where import value_key
    want = _full(path)
    got = ix._post.get(value_key("path", want))
    if got: return next(iter(got))
    if os.name == "nt":                                     # a file that is gone: its case cannot be asked of the disk
        low = want.lower()
        for d, rec in ix.fields.items():
            if isinstance(rec.get("path"), str) and rec["path"].lower() == low: return d
    return None


def _guess_lang(files):
    """ja or en for a new index, from the first files that can be read (about 20,000 characters): ja when one letter
    in ten is kana or a Chinese character."""
    cjk = latin = seen = 0
    for p in files[:50]:
        t, _ = _read(p)
        if not t: continue
        t = t[:5000]; seen += len(t)
        cjk += sum(1 for c in t if 0x3040 <= ord(c) <= 0x30ff or 0x4e00 <= ord(c) <= 0x9fff)       # kana, Chinese characters
        latin += sum(1 for c in t if c.isascii() and c.isalpha())
        if seen >= 20000: break
    return "ja" if cjk + latin == 0 or cjk * 10 >= cjk + latin else "en"


def cmd_add(a):
    from .text import TextIndex
    files = _files(a.paths, a.all)
    key = _key(a, new=not _is_index(a.index))
    if not files: raise Stop("no text files in " + ", ".join(a.paths) + " (--all takes files of every ending)")
    if _is_index(a.index):
        ix = _open(a.index, key)
        if a.meaning and ix.mode != "hybrid": raise Stop(f"{a.index} was made to search by words; --meaning can only be chosen when an index is made")
    else:
        if os.path.exists(a.index) and (not os.path.isdir(a.index) or os.listdir(a.index)):
            raise Stop(f"{a.index} exists and is not an index; give a new folder name")
        if a.lang is None:
            a.lang = _guess_lang(files)
            if a.lang != "ja": print(f"language: {a.lang} (taken from the files; --lang ja chooses the other)", file=sys.stderr)
        try:
            ix = TextIndex(a.lang, verbose=False) if a.meaning else TextIndex(a.lang, mode="sparse", sparse="bm25", verbose=False)
        except ValueError as e:
            raise Stop(str(e))
    texts, ids, flds, skipped, new, changed, same = [], [], [], [], 0, 0, 0
    nxt = ix._next
    for p in files:
        old = _id_of(ix, p)
        if old is not None and not a.again:                 # the same size and time as when it was put in: not read again
            now, was = _fields(p), ix.fields.get(old, {})
            if now["size"] == was.get("size") and now["mtime"] == was.get("mtime"): same += 1; continue
        t, why = _read(p)
        if t is None: skipped.append(f"{p} {why}"); continue
        if not t.strip(): skipped.append(f"{p} is empty"); continue
        if old is None: old = nxt; nxt += 1; new += 1
        else: changed += 1
        texts.append(t); ids.append(old); flds.append(_fields(p))
    for s in skipped: print("skipped: " + s, file=sys.stderr)
    gone = []
    roots = [_full(p).rstrip("/") + "/" for p in a.paths if os.path.isdir(p)] if not a.keep else []
    if roots:
        low = (lambda x: x.lower()) if os.name == "nt" else (lambda x: x)
        roots = [low(r) for r in roots]
        for d, rec in ix.fields.items():
            q = rec.get("path")
            if isinstance(q, str) and low(q).startswith(tuple(roots)) and not os.path.exists(q): gone.append(d)
    if len(gone) >= len(ix) and not texts: gone = []         # nothing would be left: nothing is taken out, the call stops below
    lost = f"{len(gone)} removed (no longer on the disk), " if gone else ""
    if not texts:
        if gone:
            for d in gone: ix.delete(d)
            ix.save(a.index, key=key)
        if same or gone: print(f"{a.index}: nothing new; {lost}" + (f"{same} files unchanged" if same else lost and "no file unchanged") + (f", {len(skipped)} skipped" if skipped else "") + f"; {len(ix)} files in the index"); return
        raise Stop("nothing to add" + (f" ({same} files unchanged)" if same else ""))
    if a.meaning or ix.mode == "hybrid": print(f"reading {len(texts)} files with the language model (the first time it is downloaded) ...", file=sys.stderr)
    try:
        ix.add(texts, ids=ids, fields=flds, replace=True)
    except ImportError as e:
        raise Stop(f"searching by meaning needs torch and transformers ({e}); without --meaning files are found by their words")
    except ValueError as e:
        raise Stop(f"{a.index} cannot take these files ({e})")
    for d in gone: ix.delete(d)                              # after the new texts are in: a failed add takes nothing out
    ix.save(a.index, key=key)
    print(f"{a.index}: {new} added, {changed} replaced, {lost}" + (f"{same} unchanged, " if same else "") + f"{len(skipped)} skipped; {len(ix)} files in the index" + (" (encrypted)" if key else ""))


def _shares(ix, question, hits):
    """For an index searched by words: how much of the question stands in each answer, 0..1, its words weighed by how
    rare they are in the index (None for another kind of index). Shown beside the answers so that a weak match
    looks weak."""
    bm = getattr(ix, "_sparse_fn", None)
    if ix.mode != "sparse" or not hasattr(bm, "df") or not hits: return None
    import math, zlib
    from .hybrid import tokenize
    n = max(bm.n, 1)
    base = getattr(bm, "base", bm.dim); uni = getattr(bm, "uni", False)
    def one(t): return uni and len(t) == 1 and ord(t) >= 0x3000
    def idf(t):
        s = bm._uni(t) if one(t) else zlib.crc32(t.encode("utf-8")) % base
        d = float(bm.df[s]); return math.log(1.0 + (n - d + 0.5) / (d + 0.5))
    q = {t: idf(t) for t in set(tokenize(question))}; tot = sum(q.values())
    if tot <= 0: return None
    out = []
    for h in hits:
        tx = h.text or ""; dt = set(tokenize(tx)); out.append(sum(w for t, w in q.items() if (t in tx if one(t) else t in dt)) / tot)
    return out


_CMP = ((">=", "$gte"), ("<=", "$lte"), ("!=", "$ne"), ("=", "$eq"), (">", "$gt"), ("<", "$lt"))


def _conditions(ix, given):
    """--where as typed -> one condition for kci_vec.where (None when there is none). The short form field=value
    (also != > >= < <=) beside JSON: JSON needs quotes inside quotes, which the Windows command prompt and
    PowerShell each want written another way. A value is read as a number when the field holds numbers, otherwise
    as text."""
    parts = []
    for w in given or ():
        w = w.strip()
        if w.startswith("{"):
            try: c = json.loads(w)
            except ValueError as e: raise Stop(f"--where: this JSON cannot be read ({e}); the short form is --where ext=.md")
            if not isinstance(c, dict) or not c: raise Stop("--where: the JSON must be a condition such as {\"ext\": \".md\"}")
            parts.append(c); continue
        at = min((w.find(sym) for sym, _ in _CMP if w.find(sym) > 0), default=-1)
        if at < 0: raise Stop(f"--where {w!r}: write field=value (or != > >= < <=), e.g. --where ext=.md, or the condition as JSON")
        sym, op = next((sym, op) for sym, op in _CMP if w.startswith(sym, at))
        field, val = w[:at].strip(), w[at + len(sym):].strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'": val = val[1:-1]
        kinds = {type(y) for rec in ix.fields.values() for y in (rec.get(field) if isinstance(rec.get(field), (list, tuple)) else (rec.get(field),)) if y is not None}
        if kinds and str not in kinds:                      # the field holds numbers (or True / False): read the value as one
            low = val.lower()
            if bool in kinds and low in ("true", "false"): val = low == "true"
            else:
                try: val = int(val)
                except ValueError:
                    try: val = float(val)
                    except ValueError: raise Stop(f"--where {w!r}: the field {field!r} holds numbers; {val!r} is not a number")
        parts.append({field: val} if op == "$eq" else {field: {op: val}})
    if not parts: return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def cmd_search(a):
    ix = _open(a.index, _key(a))
    where = _conditions(ix, a.where)
    try:
        hits = ix.search(a.question, k=a.k, where=where)
    except ValueError as e:
        raise Stop(str(e))
    except ImportError as e:
        raise Stop(f"this index searches by meaning, which needs torch and transformers ({e})")
    sh = _shares(ix, a.question, hits)
    if a.json:
        print(json.dumps([dict({"rank": i + 1, "score": round(float(h.score), 6), "path": h.fields.get("path"), "span": list(h.span), "text": h.text, "fields": h.fields},
                               **({"matched": round(sh[i], 3)} if sh else {})) for i, h in enumerate(hits)], ensure_ascii=False, indent=1))
        return
    if not hits:
        print("nothing found" + ("" if ix.mode != "sparse" else " (this index finds files by their words; one made with add --meaning also finds by meaning)")); return
    for i, h in enumerate(hits):
        part = " ".join((h.text or "").split())
        if len(part) > a.width: part = part[:a.width].rstrip() + " ..."
        print(f"{i + 1}. {h.fields.get('path', '(id %s)' % (h.id,))}  (score {h.score:.3f}" + (f", {round(100 * sh[i])}% of the question's words" if sh else "") + ")")
        print(f"   {part}")
    if sh and max(sh) < 0.1:
        print("note: these files hold only a small part of the question's words, so they may not be about it. Try the words the files would use,"
              " or make an index with add --meaning to find by meaning.")


def cmd_info(a):
    ix = _open(a.index, _key(a))
    with open(os.path.join(a.index, "meta.json"), encoding="utf-8") as f: meta = json.load(f)
    exts = {}
    for rec in ix.fields.values():
        e = rec.get("ext", ""); e = e if isinstance(e, str) else str(e); exts[e] = exts.get(e, 0) + 1
    print(f"{a.index}: {len(ix)} files, searched by " + ("meaning and words" if ix.mode == "hybrid" else "words" if ix.mode == "sparse" else "meaning")
          + f", language {ix.lang}" + (", encrypted" if meta.get("encrypted") else ", not encrypted"))
    if exts: print("  endings: " + ", ".join(f"{e or '(none)'} {n}" for e, n in sorted(exts.items(), key=lambda x: -x[1])))
    if a.files:
        for d in sorted(ix.fields, key=lambda d: ix.fields[d].get("path", "")): print("  " + ix.fields[d].get("path", f"(id {d})"))


def cmd_delete(a):
    key = _key(a); ix = _open(a.index, key)
    gone, absent = 0, []
    for p in dict.fromkeys(a.paths):                        # a path given twice is taken once
        d = _id_of(ix, p)
        if d is None: absent.append(p)
        else: ix.delete(d); gone += 1
    for p in absent: print(f"not in the index: {p}", file=sys.stderr)
    if gone:
        if len(ix) == 0: raise Stop("that would leave the index empty; remove the folder instead")
        ix.save(a.index, key=key)
    print(f"{a.index}: {gone} removed; {len(ix)} files in the index")
    if absent and not gone: raise Stop("nothing was removed")


def cmd_guide(a):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "AI_GUIDE.md"), encoding="utf-8") as f: sys.stdout.write(f.read())


def main(argv=None):
    for s in (sys.stdout, sys.stderr):                  # a console that cannot show a character prints ? instead of stopping
        try: s.reconfigure(errors="replace")
        except (AttributeError, ValueError): pass
    p = argparse.ArgumentParser(prog="kci-vec", description="Search text files on this machine. The index is a folder; nothing leaves the machine.")
    sub = p.add_subparsers(dest="cmd", metavar="{add,search,info,delete,guide}")
    def keyed(x): x.add_argument("--ask-key", action="store_true", help="ask for the passphrase of an encrypted index (or set KCI_VEC_KEY)")
    x = sub.add_parser("add", help="put files or folders into an index (made when it is not there)")
    x.add_argument("index"); x.add_argument("paths", nargs="+", metavar="file_or_folder")
    x.add_argument("--lang", default=None, help="ja or en, for a new index: how long files are cut, and the language model of --meaning (default: taken from the files)")
    x.add_argument("--meaning", action="store_true", help="also search by meaning (needs torch and transformers; chosen when the index is made)")
    x.add_argument("--all", action="store_true", help="take files of every ending from folders, not only the usual text endings")
    x.add_argument("--again", action="store_true", help="read files again even when their size and time have not changed")
    x.add_argument("--keep", action="store_true", help="keep files in the index that are no longer in the folder (they are taken out otherwise)")
    keyed(x); x.set_defaults(fn=cmd_add)
    x = sub.add_parser("search", help="the files that match a question")
    x.add_argument("index"); x.add_argument("question"); x.add_argument("-k", type=int, default=5, help="how many answers (default 5)")
    x.add_argument("--where", action="append", metavar="CONDITION",
                   help="narrow by a field: ext=.md, \"modified>=2026-01-01\", name!=draft.txt (= != > >= < <=; may be given several times: all must hold). "
                        "Or the whole condition as JSON: '{\"ext\": {\"$in\": [\".md\", \".txt\"]}}'")
    x.add_argument("--json", action="store_true", help="the answers as JSON"); x.add_argument("--width", type=int, default=160, help="characters of the matched part to show")
    keyed(x); x.set_defaults(fn=cmd_search)
    x = sub.add_parser("info", help="what is in an index"); x.add_argument("index"); x.add_argument("--files", action="store_true", help="list the files")
    keyed(x); x.set_defaults(fn=cmd_info)
    x = sub.add_parser("delete", help="take files out of an index"); x.add_argument("index"); x.add_argument("paths", nargs="+", metavar="file")
    keyed(x); x.set_defaults(fn=cmd_delete)
    # guide: the page for AI coding assistants (which class for which case, a recipe each, what goes wrong)
    x = sub.add_parser("guide", help="print the guide for AI coding assistants (how to use kci-vec from Python, Node.js and the command line)")
    x.set_defaults(fn=cmd_guide)
    a = p.parse_args(argv)
    if not a.cmd: p.print_help(); return 2
    if a.cmd == "search" and a.k < 1: print("kci-vec: -k must be 1 or more", file=sys.stderr); return 2
    try:
        a.fn(a)
    except Stop as e:
        print(f"kci-vec: {e}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
