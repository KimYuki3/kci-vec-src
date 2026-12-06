# Writes test_text_cases.json: texts and the parts the Python client cuts them into (split_text), for
# test_text.js to compare its own cutting with.    python make_text_cases.py   (run in clients/node)
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from kci_vec.text import split_text

r = random.Random(20261205)
ja = ["有給休暇は入社から半年後に十日付与されます。", "申請は三営業日前までに上長へ出してください！", "経費の精算は月末に締めます", "領収書の原本は総務へ？",
      "パスワードを忘れたときは内線 1234 へ。", "𠮷野家で昼食をとった😀。", "\n", "出張の旅費は様式 T-2 で申請します。"]
en = ["Paid leave: 10 days are granted after six months of service.", "Apply three business days ahead to your manager!", "Expense reports close at the end of the month",
      "Hand the original receipts to general affairs; keep a copy.", "If you forget your password, call the IT desk at extension 1234.", "Is travel paid? Yes: use form T-2.", "\n\n", "A file😀 with an emoji."]
def make(parts, n, sep):
    return sep.join(r.choice(parts) for _ in range(n))
cases = []
for parts, sep in ((ja, ""), (en, " "), (ja + en, " ")):
    for n in (1, 3, 9, 30, 80):
        text = make(parts, n, sep)
        for size, overlap in ((0, None), (40, None), (120, None), (120, 0), (350, 30), (900, None), (64, 200)):
            cases.append(dict(text=text, size=size, overlap=overlap, spans=[list(s) for s in split_text(text, size, overlap)]))
cases.append(dict(text="x" * 1000, size=100, overlap=None, spans=[list(s) for s in split_text("x" * 1000, 100)]))
cases.append(dict(text="あ" * 333 + "。" + "い" * 333, size=100, overlap=10, spans=[list(s) for s in split_text("あ" * 333 + "。" + "い" * 333, 100, 10)]))
with open("test_text_cases.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(cases, f, ensure_ascii=False)
print(len(cases), "cases,", sum(len(c["spans"]) for c in cases), "parts")
