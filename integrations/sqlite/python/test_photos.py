# Check of sqlite_kcivec.photos on a public photo set (imagenette2-160: 10 kinds of things, the folder name is the kind).
#   python test_photos.py <path to imagenette2-160> [photos per kind, default 100]
# Needs sentence-transformers and pillow; the models are fetched at the first run.
import glob, os, shutil, sys, tempfile, time

from sqlite_kcivec.photos import PhotoIndex

ROOT = sys.argv[1]; PER = int(sys.argv[2]) if len(sys.argv) > 2 else 100
KINDS = {"n01440764": ("a fish held by a fisherman", "釣った魚"), "n02102040": ("a dog", "犬"), "n02979186": ("a cassette player", "カセットプレーヤー"),
         "n03000684": ("a chain saw", "チェーンソーで木を切る"), "n03028079": ("a church", "教会"), "n03394916": ("a french horn", "金管楽器"),
         "n03417042": ("a garbage truck", "ごみ収集車"), "n03425413": ("a gas station", "ガソリンスタンド"), "n03445777": ("a golf ball", "ゴルフボール"),
         "n03888257": ("a parachute", "パラシュート")}
bad = 0
def ok(what, cond, note=""):
    global bad; bad += not cond; print("%s  %s %s" % ("ok  " if cond else "FAIL", what, note), flush=True)

tmp = tempfile.mkdtemp(prefix="kcivec_photos_"); pics = os.path.join(tmp, "pics")
for k in KINDS:
    os.makedirs(os.path.join(pics, k))
    for f in sorted(glob.glob(os.path.join(ROOT, "val", k, "*.JPEG")))[:PER]: shutil.copy(f, os.path.join(pics, k))
n = sum(len(os.listdir(os.path.join(pics, k))) for k in KINDS)
if n < 10 * len(KINDS): sys.exit("no photos under %s/val" % ROOT)
with open(os.path.join(pics, "broken.jpg"), "wb") as f: f.write(b"this is not a picture")
db = os.path.join(tmp, "photos.db"); px = PhotoIndex(db)
t0 = time.time(); r = px.add_folder(pics); dt = time.time() - t0
ok("add_folder reads every photo", r["added"] == n and px.count() == n, "(%d photos, %.1f per second)" % (n, n / dt))
ok("a file that is not a picture is reported and the rest is kept", len(r["failed"]) == 1 and r["failed"][0][0].endswith("broken.jpg"))
t0 = time.time(); r = px.add_folder(pics)
ok("a second run reads nothing again", r["added"] == 0 and r["unchanged"] == n and r["removed"] == 0, "(%.2f s)" % (time.time() - t0))
kind = lambda p: os.path.basename(os.path.dirname(p))
tot = {0: 0, 1: 0}; worst = {0: 1.0, 1: 1.0}
for k, words in KINDS.items():
    for lang in (0, 1):
        t0 = time.time(); got = px.search(words[lang], k=10); hit = sum(kind(p) == k for p, _ in got) / 10
        tot[lang] += hit; worst[lang] = min(worst[lang], hit)
        if hit < 0.7: print("      weak: %r -> %.1f" % (words[lang], hit))
ok("English words: the 10 photos returned are of the asked kind", tot[0] / 10 >= 0.9, "(mean %.2f, worst kind %.1f)" % (tot[0] / 10, worst[0]))
ok("Japanese words: the same", tot[1] / 10 >= 0.9, "(mean %.2f, worst kind %.1f)" % (tot[1] / 10, worst[1]))
got = px.search("a dog", k=5); ok("scores fall from the best on, and are cosines", all(a[1] >= b[1] for a, b in zip(got, got[1:])) and 0 < got[0][1] < 1, "(best %.3f)" % got[0][1])
s = 0
for k in KINDS:
    q = sorted(glob.glob(os.path.join(ROOT, "train", k, "*.JPEG")))[0]; s += sum(kind(p) == k for p, _ in px.similar(q, k=10)) / 10
ok("a photo from outside finds photos of the same kind", s / 10 >= 0.9, "(mean %.2f)" % (s / 10))
one = px.search("a church", k=1)[0][0]; got = px.similar(one, k=1)
ok("a photo of the index finds itself first", got[0][0] == one and got[0][1] > 0.999)
f = os.path.join(pics, "n02102040"); got = px.search("a church", k=10, folder=f)
ok("folder= keeps the answers inside that folder", len(got) == 10 and all(kind(p) == "n02102040" for p, _ in got))
ok("folder= of the top folder is everything", len(px.search("a church", k=10, folder=pics)) == 10)
# change on the disk: one photo removed, one replaced, one new
gone = sorted(glob.glob(os.path.join(pics, "n03028079", "*.JPEG")))[0]; os.remove(gone)
rep = sorted(glob.glob(os.path.join(pics, "n03445777", "*.JPEG")))[0]; shutil.copy(sorted(glob.glob(os.path.join(ROOT, "train", "n02102040", "*.JPEG")))[1], rep)
new = os.path.join(pics, "n03888257", "new_one.JPEG"); shutil.copy(sorted(glob.glob(os.path.join(ROOT, "train", "n03888257", "*.JPEG")))[2], new)
r = px.add_folder(pics)
ok("after changes on the disk: 1 removed, 2 read (1 replaced, 1 new), the rest untouched", r["removed"] == 1 and r["added"] == 2 and r["unchanged"] == n - 2 and px.count() == n, str({k: v for k, v in r.items() if k != "failed"}))
ok("the removed photo is not returned any more", gone not in [p for p, _ in px.search("a church", k=50)])
ok("the replaced file is found as what it now shows", rep in [p for p, _ in px.search("a dog", k=n // 10 + 5)])
ok("remove() takes a photo out and leaves the file", px.remove(new) == 1 and os.path.exists(new) and px.count() == n - 1)
px.command("build-graph"); px.command("save-index"); a = px.search("a parachute", k=10); px.close()
px = PhotoIndex(db); b = px.search("a parachute", k=10)
ok("closed and opened again: the same answers", [p for p, _ in a] == [p for p, _ in b] and px.count() == n - 1)
px.close()
# forget + key: nothing of a removed photo stays in the files
db2 = os.path.join(tmp, "secret.db"); px = PhotoIndex(db2, forget=True, key="k" * 16); few = sorted(glob.glob(os.path.join(pics, "n03394916", "*.JPEG")))[:20]
px.add(few); px.command("build-graph"); px.command("save-index"); name = os.path.basename(few[3]).encode(); px.remove(few[3]); px.command("save-index"); px.close()
left = [f for f in glob.glob(db2 + "*") if name in open(f, "rb").read()]
ok("forget=True: the name of a removed photo is in none of the files", not left, str([os.path.basename(f) for f in glob.glob(db2 + "*")]))
px = PhotoIndex(db2, forget=True, key="k" * 16); ok("the file with a key opens again with the key", px.count() == 19 and len(px.search("a french horn", k=5)) == 5); px.close()
shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if not bad else "%d FAILED" % bad); sys.exit(1 if bad else 0)
