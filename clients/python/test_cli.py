"""The command line (python -m kci_vec), searching by words: no torch needed.

    KCI_VEC_LIB=... KCI_SPARSE_LIB=... python test_cli.py"""
import json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += not ok


def run(*args, env=None, stdin=None):
    e = dict(os.environ); e["PYTHONPATH"] = HERE + os.pathsep + e.get("PYTHONPATH", ""); e["PYTHONIOENCODING"] = "utf-8"
    e.pop("KCI_VEC_KEY", None)
    if env: e.update(env)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "kci_vec", *args], capture_output=True, env=e, input=stdin)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


tmp = tempfile.mkdtemp()
try:
    docs = os.path.join(tmp, "docs"); os.makedirs(os.path.join(docs, "sub")); os.makedirs(os.path.join(docs, ".hidden"))
    def put(name, text, enc="utf-8"):
        p = os.path.join(docs, name)
        with open(p, "wb") as f: f.write(text.encode(enc))
        return p
    put("leave.txt", "Paid leave: 10 days are granted after six months of service. Apply three business days ahead.")
    put("expense.md", "# Expenses\nExpense reports close at the end of the month. Hand the original receipts to general affairs.")
    put("sub/rooms.txt", "Meeting rooms are booked in the company calendar, for up to two hours at a time.")
    put("sub/yukyu.txt", "有給休暇は入社半年後に10日付与されます。申請は3営業日前までに行ってください。", "cp932")
    put("sub/bom.txt", "﻿Parking permits are issued by the facilities desk.", "utf-8")
    put("photo.jpg", "not really a picture"); put("empty.txt", "   \n")
    with open(os.path.join(docs, "blob.txt"), "wb") as f: f.write(b"abc\x00\x01\x02def")
    put(".hidden/secret.txt", "this hidden folder is not read")
    ix = os.path.join(tmp, "ix")

    rc, out, err = run("add", ix, docs)
    check(rc == 0 and "5 added, 0 replaced, 2 skipped; 5 files" in out and "blob.txt is not a text file" in err and "empty.txt is empty" in err, f"add a folder: text files in, others said ({out.strip()})")
    check(os.path.isfile(os.path.join(ix, "meta.json")) and "photo" not in out + err, "the index is a folder; an ending that is not text is left out")
    rc, out, err = run("search", ix, "how many days of paid leave")
    check(rc == 0 and out.splitlines()[0].startswith("1. ") and "leave.txt" in out.splitlines()[0] and "Paid leave" in out.splitlines()[1], "search: the file and the part that matched")
    rc, out, err = run("search", ix, "有給休暇は何日", "-k", "1")
    check(rc == 0 and "yukyu.txt" in out and "有給休暇" in out, "a Shift_JIS file is read and found by a Japanese question")
    rc, out, err = run("search", ix, "parking permits", "--json")
    j = json.loads(out)
    check(rc == 0 and j[0]["path"].endswith("sub/bom.txt") and j[0]["text"].startswith("Parking") and j[0]["fields"]["ext"] == ".txt" and j[0]["rank"] == 1, "--json; a UTF-8 mark at the start is not part of the text")
    rc, out, err = run("search", ix, "reports receipts rooms calendar", "--where", '{"ext": ".md"}')
    check(rc == 0 and "expense.md" in out and "rooms.txt" not in out, "--where narrows by a field")
    today = time.strftime("%Y-%m-%d")
    rc, out, err = run("search", ix, "leave", "--where", json.dumps({"modified": {"$gte": today}}))
    rc2, out2, _ = run("search", ix, "leave", "--where", '{"modified": {"$lt": "2000-01-01"}}')
    check(rc == 0 and "leave.txt" in out and rc2 == 0 and "nothing found" in out2, "--where on the day a file was changed")
    rc, out, err = run("search", ix, "leave", "--where", '{"ending": ".md"}')
    check(rc == 2 and "'ext'" in err and "Traceback" not in err, "a mistyped field name is said in one line, with the names")
    rc, out, err = run("search", ix, "reports receipts rooms calendar", "--where", "ext=.md")
    check(rc == 0 and "expense.md" in out and "rooms.txt" not in out, "--where ext=.md (the short form)")
    rc, out, err = run("search", ix, "reports receipts rooms calendar leave", "--where", "ext = .txt", "--where", "name!=rooms.txt", "--where", "size>10", "--where", f"modified>={today}", "-k", "9")
    check(rc == 0 and "leave.txt" in out and "expense.md" not in out and "rooms.txt" not in out, "several --where must all hold; a number field is compared as a number, a day as text")
    rc, out, err = run("search", ix, "leave", "--where", "size<10")
    rc2, out2, err2 = run("search", ix, "leave", "--where", "size>abc")
    check(rc == 0 and "nothing found" in out and rc2 == 2 and "holds numbers" in err2 and "Traceback" not in err2, "size<10 finds nothing; size>abc is said not to be a number")
    rc, out, err = run("search", ix, "leave", "--where", "just words")
    check(rc == 2 and "field=value" in err and "Traceback" not in err, "a --where that is neither form is said, with an example")
    rc, out, err = run("search", ix, "leave", "--where", '{"ext": ')
    check(rc == 2 and "JSON" in err and "Traceback" not in err, "broken JSON is said")
    rc, out, err = run("search", ix, "leave", "--where", "ending=.md")
    check(rc == 2 and "'ext'" in err and "Traceback" not in err, "a mistyped field name in the short form is said, with the names")
    rc, out, err = run("search", ix, "paid leave days granted", "-k", "1")
    check("% of the question's words" in out and "note:" not in out and int(out.split(", ")[1].split("%")[0]) >= 50, "the share of the question's words that stand in the answer is shown")
    rc, out, err = run("search", ix, "home office wifi router password reset procedure for the granted laptop", "-k", "2")
    check(rc == 0 and "note: these files hold only a small part" in out and "--meaning" in out, f"a match on a sliver of the question is said to be weak ({out.splitlines()[0][-40:] if out else ''})")
    rc, out, err = run("search", ix, "parking permits", "--json")
    check(json.loads(out)[0]["matched"] == 1.0, "--json carries it as matched (0..1)")
    rc, out, err = run("search", ix, "zzzqqq")
    check(rc == 0 and "nothing found" in out and "--meaning" in out, "no match: said, with the way to find by meaning; exit code 0")

    # a changed file replaces itself; a new one is added; a file given twice is taken once
    rc, out, err = run("add", ix, docs)
    check(rc == 0 and "nothing new; 5 files unchanged" in out, f"add of the same folder again reads nothing ({out.strip()})")
    put("leave.txt", "Paid leave: 12 days are granted after six months. Unused days carry over for two years.")
    put("remote.txt", "Remote work is allowed up to two days a week.")
    rc, out, err = run("add", ix, os.path.join(docs, "leave.txt"), os.path.join(docs, "remote.txt"), os.path.join(docs, "remote.txt"))
    check(rc == 0 and "1 added, 1 replaced, 0 skipped; 6 files" in out, f"add again: a known file is replaced, a new one added ({out.strip()})")
    rc, out, err = run("search", ix, "paid leave days carry over", "-k", "3")
    check("12 days" in out and "10 days" not in out, "the old text of the replaced file is gone")
    rc, out, err = run("info", ix, "--files")
    check(rc == 0 and "6 files" in out and "searched by words" in out and "not encrypted" in out and ".txt 5" in out and out.count("/docs/") == 6, "info --files")
    rc, out, err = run("delete", ix, os.path.join(docs, "remote.txt"), os.path.join(docs, "never.txt"))
    check(rc == 0 and "1 removed; 5 files" in out and "not in the index" in err, "delete: one removed, the unknown one said")
    rc, out, err = run("search", ix, "remote work")
    check("remote.txt" not in out, "a deleted file is not found any more")

    rc, out, err = run("add", ix, docs)
    check(rc == 0 and "1 added, 0 replaced, 5 unchanged" in out, f"the whole folder again: only the file taken out before is new ({out.strip()})")
    rc, out, err = run("add", ix, docs, "--again")
    check(rc == 0 and "0 added, 6 replaced" in out and "unchanged" not in out, "--again reads every file")
    rc, out, err = run("delete", ix, os.path.join(docs, "remote.txt"))

    # mistakes
    rc, out, err = run("search", os.path.join(tmp, "nothing"), "x")
    check(rc == 2 and "is not an index" in err and "kci-vec add" in err, "search of a folder that is not an index says how to make one")
    rc, out, err = run("add", ix, os.path.join(docs, "nofile.txt"))
    check(rc == 2 and "not found" in err, "add of a path that is not there")
    rc, out, err = run("add", docs, os.path.join(docs, "leave.txt"))
    check(rc == 2 and "is not an index" in err and not os.path.exists(os.path.join(docs, "meta.json")), "add into a folder that holds other things is refused")
    rc, out, err = run("add", ix, os.path.join(docs, "leave.txt"), "--meaning")
    check(rc == 2 and "only be chosen when an index is made" in err, "--meaning on an index made for words is refused")
    rc, out, err = run("search", ix, "x", "-k", "0")
    check(rc == 2 and "-k" in err, "-k 0 is refused")
    rc, out, err = run()
    check(rc == 2 and "add" in out and "search" in out, "no command: the help")

    # Word, PowerPoint, PDF
    import zipfile
    off = os.path.join(tmp, "office"); os.makedirs(off)
    W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    with zipfile.ZipFile(os.path.join(off, "rules.docx"), "w") as z:
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document {W}><w:body><w:p><w:r><w:t>就業規則 第12条</w:t></w:r></w:p>'
                   f'<w:p><w:r><w:t>Overtime must be </w:t></w:r><w:r><w:t>approved in advance.</w:t></w:r></w:p>'
                   f'<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Night shift allowance</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>3000 yen</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
    A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    with zipfile.ZipFile(os.path.join(off, "talk.pptx"), "w") as z:
        for n, t in ((2, "Quarterly revenue grew twelve percent"), (10, "Hiring plan for next spring"), (1, "Company kickoff agenda")):
            z.writestr(f"ppt/slides/slide{n}.xml", f'<?xml version="1.0"?><p:sld {A}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
    X = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(os.path.join(off, "stock.xlsx"), "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<?xml version="1.0"?><sst {X}><si><t>Item</t></si><si><t>Bandage rolls</t></si><si><r><t>Saline </t></r><r><t>solution</t></r></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<?xml version="1.0"?><worksheet {X}><sheetData><row><c t="s"><v>0</v></c><c t="inlineStr"><is><t>Count</t></is></c></row>'
                   f'<row><c t="s"><v>1</v></c><c><v>240</v></c></row><row><c t="s"><v>2</v></c><c><f>SUM(A1)</f><v>36</v></c></row></sheetData></worksheet>')
    with open(os.path.join(off, "broken.docx"), "wb") as f: f.write(b"this is not a zip file")
    with open(os.path.join(off, "~$rules.docx"), "wb") as f: f.write(b"lock file of Word")
    def pdf(text):
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>", None,
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
        st = b"BT /F1 12 Tf 20 100 Td (" + text.encode("ascii") + b") Tj ET"
        objs[3] = b"<< /Length " + str(len(st)).encode() + b" >>\nstream\n" + st + b"\nendstream"
        out = b"%PDF-1.4\n"; offs = []
        for i, o in enumerate(objs): offs.append(len(out)); out += str(i + 1).encode() + b" 0 obj\n" + o + b"\nendobj\n"
        x = len(out); out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offs)
        return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(x).encode() + b"\n%%EOF\n"
    with open(os.path.join(off, "memo.pdf"), "wb") as f: f.write(pdf("Fire drill on the third floor at noon"))
    ox = os.path.join(tmp, "ox")
    rc, out, err = run("add", ox, off)
    try:
        import pypdf; has_pdf = True
    except ImportError:
        has_pdf = False
    check(rc == 0 and ("4 added" if has_pdf else "3 added") in out and "broken.docx cannot be read as a Word file" in err and "~$" not in out + err
          and (has_pdf or "pip install pypdf" in err), f"Word and PowerPoint are read, a damaged one and Word's lock file are not; PDF {'read' if has_pdf else 'asks for pypdf'} ({out.strip()})")
    rc, out, err = run("search", ox, "overtime approved in advance", "-k", "1")
    check("rules.docx" in out and "Overtime must be approved in advance." in out, "a Word file is found; runs of one paragraph are joined")
    rc, out, err = run("search", ox, "night shift allowance", "-k", "1")
    check("rules.docx" in out, "the text of a Word table is found")
    rc, out, err = run("search", ox, "就業規則", "-k", "1")
    check("rules.docx" in out, "Japanese in a Word file")
    rc, out, err = run("search", ox, "hiring plan next spring", "-k", "1", "--json")
    tx = json.loads(out)[0]["text"]
    check("talk.pptx" in out and tx.index("kickoff") < tx.index("revenue") < tx.index("Hiring"), "a PowerPoint file is found; its slides are in order (1, 2, 10)")
    rc, out, err = run("search", ox, "saline solution", "-k", "1", "--json")
    tx = json.loads(out)[0]["text"]
    check("stock.xlsx" in out and "Bandage rolls\t240" in tx and "Saline solution\t36" in tx and "Item\tCount" in tx, "an Excel file is found; a row is one line, numbers and formula values included")
    if has_pdf:
        rc, out, err = run("search", ox, "fire drill third floor", "-k", "1")
        check("memo.pdf" in out and "Fire drill" in out, "a PDF is found (pypdf)")
    else:
        print("skip the PDF text test: pypdf is not installed")

    # an index made from a program with its own model
    sys.path.insert(0, HERE)
    import numpy as np
    from kci_vec.text import TextIndex
    own = TextIndex("custom", mode="dense", dense=lambda texts, is_query: np.array([[len(t), 1.0, 2.0, 3.0] for t in texts], dtype=np.float32), verbose=False)
    own.add(["one", "three"], ids=["a", "b"]); own.save(os.path.join(tmp, "own"))
    rc, out, err = run("search", os.path.join(tmp, "own"), "x")
    check(rc == 2 and "its own language model" in err and "Traceback" not in err, "an index made with a caller's own model is refused in one line")

    # an index made from Python with ids of its own; a damaged index
    ids_ix = TextIndex("ja", mode="sparse", sparse="bm25", verbose=False); ids_ix.add(["有給休暇の決まり", "経費の決まり"], ids=["a", "b"]); ids_ix.save(os.path.join(tmp, "named"))
    for cmd in (("search", os.path.join(tmp, "named"), "有給"), ("info", os.path.join(tmp, "named")), ("add", os.path.join(tmp, "named"), os.path.join(docs, "leave.txt"))):
        rc, out, err = run(*cmd)
        check(rc == 2 and "made from a program" in err and "Traceback" not in err, f"{cmd[0]} of an index with ids of its own is refused in one line")
    broke = os.path.join(tmp, "broke"); shutil.copytree(ix, broke)
    with open(os.path.join(broke, "texts.json"), "wb") as f: f.write(b"{ not json")
    rc, out, err = run("search", broke, "leave")
    check(rc == 2 and "damaged" in err and "language model" not in err and "Traceback" not in err, "a damaged texts.json is said to be damaged")
    os.remove(os.path.join(broke, "texts.json"))
    rc, out, err = run("search", broke, "leave")
    check(rc == 2 and "Traceback" not in err, "a missing texts.json: one line")
    rc, out, err = run("search", ix, "paid leave", env={"KCI_VEC_KEY": "a key for another index"})
    check(rc == 0 and "leave.txt" in out, "an index that is not encrypted opens although KCI_VEC_KEY is set")
    rc, out, err = run("search", ix, "leave", "--where", '{"size": {"$lt": 1' + "0" * 400 + "}}")
    check(rc == 0 and "leave.txt" in out and "Traceback" not in err, "--where with a number of 400 digits")
    # a damaged office file, whatever the damage
    good = open(os.path.join(off, "rules.docx"), "rb").read(); bad_dir = os.path.join(tmp, "bad"); os.makedirs(bad_dir)
    for n, pos in enumerate(range(30, len(good) - 4, max(1, len(good) // 40))):
        b = bytearray(good); b[pos] ^= 0xFF; b[pos + 1] ^= 0x55
        with open(os.path.join(bad_dir, f"d{n}.docx"), "wb") as f: f.write(bytes(b))
    put_ok = os.path.join(bad_dir, "fine.txt")
    with open(put_ok, "w", encoding="utf-8") as f: f.write("this one is fine")
    rc, out, err = run("add", os.path.join(tmp, "badix"), bad_dir)
    check(rc == 0 and "Traceback" not in err and "added" in out, f"a folder of damaged Word files: none stops the add ({out.strip()})")
    # a text box: a paragraph inside a paragraph is read once
    with zipfile.ZipFile(os.path.join(off, "box.docx"), "w") as z:
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document {W}><w:body><w:p><w:r><w:t>outer words</w:t></w:r><w:r><w:pict><w:txbxContent><w:p><w:r><w:t>inner boxed words</w:t></w:r></w:p></w:txbxContent></w:pict></w:r></w:p></w:body></w:document>')
    rc, out, err = run("add", ox, os.path.join(off, "box.docx")); rc, out, err = run("search", ox, "inner boxed words", "-k", "1", "--json")
    check(json.loads(out)[0]["text"].count("inner boxed words") == 1 and "outer words" in json.loads(out)[0]["text"], "a text box in a Word file is read once")
    if os.name == "nt":
        rc, out, err = run("add", ix, os.path.join(docs, "LEAVE.TXT").upper() if False else os.path.join(docs.upper(), "LEAVE.TXT"))
        check(rc == 0 and ("nothing new" in out or "0 added" in out), f"Windows: the same file typed in another case is the same file ({out.strip()})")
    rc, out, err = run("delete", ix, os.path.join(docs, "sub", "rooms.txt"), os.path.join(docs, "sub", "rooms.txt"))
    check(rc == 0 and "1 removed" in out and "not in the index" not in err, "delete of a path given twice")
    rc, out, err = run("add", ix, os.path.join(docs, "sub", "rooms.txt"))

    # a file moved, renamed or thrown away: adding the folder again takes it out of the index
    mv = os.path.join(tmp, "moving"); os.makedirs(os.path.join(mv, "old")); mx = os.path.join(tmp, "movix")
    for n, t in (("old/plan.txt", "The harbour plan names three piers."), ("stay.txt", "The staying file speaks of lanterns."), ("bye.txt", "The file thrown away speaks of walnuts.")):
        with open(os.path.join(mv, n), "w", encoding="utf-8") as f: f.write(t)
    run("add", mx, mv)
    os.makedirs(os.path.join(mv, "new")); os.replace(os.path.join(mv, "old", "plan.txt"), os.path.join(mv, "new", "plan2.txt")); os.remove(os.path.join(mv, "bye.txt"))
    rc, out, err = run("add", mx, mv, "--keep")
    check(rc == 0 and "1 added" in out and "removed" not in out and "4 files in the index" in out, f"--keep: files that are gone stay in the index ({out.strip()})")
    rc, out, err = run("add", mx, mv)
    check(rc == 0 and "nothing new; 2 removed (no longer on the disk), 2 files unchanged; 2 files in the index" in out, f"a folder added again: the moved and the thrown-away file leave the index ({out.strip()})")
    rc, out, err = run("search", mx, "harbour piers walnuts", "--json"); got = [os.path.basename(h["path"]) for h in json.loads(out)]
    check(got == ["plan2.txt"], f"the moved file is found once, under its new place; the thrown-away one is not found ({got})")
    os.remove(os.path.join(mv, "stay.txt"))
    with open(os.path.join(mv, "fresh.txt"), "w", encoding="utf-8") as f: f.write("A fresh file about copper kettles.")
    rc, out, err = run("add", mx, mv)
    check(rc == 0 and "1 added, 0 replaced, 1 removed (no longer on the disk), 1 unchanged" in out and "2 files in the index" in out, f"new and gone files in one call ({out.strip()})")
    rc, out, err = run("add", mx, os.path.join(mv, "fresh.txt"), "--again")
    check(rc == 0 and "removed" not in out, "adding a single file takes nothing out")
    other = os.path.join(tmp, "elsewhere"); os.makedirs(other)
    with open(os.path.join(other, "far.txt"), "w", encoding="utf-8") as f: f.write("A far file about glaciers.")
    run("add", mx, other); os.remove(os.path.join(mv, "fresh.txt"))
    rc, out, err = run("add", mx, other)
    check(rc == 0 and "removed" not in out and "3 files in the index" in out, f"only the folders given are looked at ({out.strip()})")
    os.remove(os.path.join(other, "far.txt"))
    with open(os.path.join(other, "pic.bin"), "wb") as f: f.write(b"\x00\x01\x02\xff" * 50)
    rc, out, err = run("add", mx, other, "--all")
    check(rc == 0 and "1 removed" in out and "2 files in the index" in out, f"a folder whose only file cannot be read: the gone file still leaves ({out.strip()})")

    lj = os.path.join(tmp, "lang_ja"); os.makedirs(lj)
    with open(os.path.join(lj, "a.txt"), "w", encoding="utf-8") as f: f.write("有給休暇は入社半年後に10日付与されます。申請は3営業日前までに上長へ。 See also the HR portal.")
    le = os.path.join(tmp, "lang_en"); os.makedirs(le)
    with open(os.path.join(le, "a.txt"), "w", encoding="utf-8") as f: f.write("Paid leave is ten days after six months. Ask your manager (上長) three days ahead.")
    for src, flag, want, what in ((le, (), "language en", "English files: en"), (lj, (), "language ja", "Japanese files (with some English): ja"),
                                  (le, ("--lang", "ja"), "language ja", "--lang ja is kept"), (lj, ("--lang", "en"), "language en", "--lang en is kept")):
        li = os.path.join(tmp, "li_" + str(abs(hash((src, flag))))); rc, out, err = run("add", li, src, *flag); rc2, out2, err2 = run("info", li)
        check(rc == 0 and rc2 == 0 and want in out2 and (("language: en" in err) == (want == "language en" and not flag)), f"a new index, {what} ({out2.strip().splitlines()[0][-45:]})")
    # encrypted
    ex = os.path.join(tmp, "locked")
    rc, out, err = run("add", ex, docs, env={"KCI_VEC_KEY": "合言葉 one"})
    raw = b"".join(open(os.path.join(ex, n), "rb").read() for n in os.listdir(ex) if n != "meta.json")
    check(rc == 0 and "(encrypted)" in out and b"Paid leave" not in raw and b"leave.txt" not in raw and not os.path.exists(os.path.join(ex, "texts.json")),
          "KCI_VEC_KEY: neither the texts nor the file names are readable in the folder")
    rc, out, err = run("search", ex, "paid leave", env={"KCI_VEC_KEY": "合言葉 one"})
    check(rc == 0 and "leave.txt" in out, "search with the passphrase")
    rc, out, err = run("search", ex, "paid leave")
    check(rc == 2 and "encrypted" in err and "--ask-key" in err and "Traceback" not in err, "without the passphrase: said, with the way to give it")
    rc, out, err = run("search", ex, "paid leave", env={"KCI_VEC_KEY": "wrong"})
    check(rc == 2 and "wrong passphrase" in err and "Traceback" not in err, "a wrong passphrase is said")
    # ---- kci-vec guide: the page for AI coding assistants. Its Python recipes are run here as they stand.
    code, out, err = run("guide")
    gp = os.path.join(HERE, "kci_vec", "AI_GUIDE.md")
    if not os.path.exists(gp):                      # run against an installed package: the page is beside it
        import kci_vec as _kv
        gp = os.path.join(os.path.dirname(os.path.abspath(_kv.__file__)), "AI_GUIDE.md")
    with open(gp, encoding="utf-8") as f: guide = f.read()
    check(code == 0 and out.replace("\r\n", "\n") == guide and guide.startswith("# kci-vec: guide for AI coding assistants"), "guide: prints the page")
    check(all(ord(c) < 128 for c in guide), "guide: plain ASCII (any console and any tool reads it)")
    for other in (os.path.join(HERE, "..", "..", "llms.txt"),):
        if os.path.exists(other):
            with open(other, encoding="utf-8") as f: check(f.read() == guide, "guide: llms.txt at the top of the repository is the same page")
    import re
    blocks = re.findall(r"### ([A-I])\. [^\n]*\n(?:(?!### ).)*?```python\n(.*?)```", guide, flags=re.S)
    gd = os.path.join(tmp, "guide_run"); os.makedirs(gd)
    ran = []
    for letter, block in blocks:
        with open(os.path.join(gd, "recipe.py"), "w", encoding="utf-8") as f: f.write(block)
        e = dict(os.environ); e["PYTHONPATH"] = HERE + os.pathsep + e.get("PYTHONPATH", "")
        r = subprocess.run([sys.executable, "-W", "ignore", "recipe.py"], capture_output=True, env=e, cwd=gd)
        if r.returncode == 0: ran.append(letter)
        else: print("     recipe", letter, "failed:", r.stderr.decode("utf-8", "replace")[-400:])
    check(ran == ["B", "D", "E", "I"], f"guide: the Python recipes run as they stand, their asserts hold ({ran})")
    check(all(("| " + x + " |") in guide for x in "ABCDFGI") and "| E / H |" in guide, "guide: every recipe is in the table of cases")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("test_cli.py:", "all OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
