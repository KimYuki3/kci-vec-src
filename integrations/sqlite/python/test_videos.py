# Check of sqlite_kcivec.videos. The videos are made here from a public photo set (imagenette2-160: 10 kinds of things,
# each photo shown for 2 seconds), so that it is known what is on the screen at every second.
#   python test_videos.py <path to imagenette2-160>
# Needs sentence-transformers, pillow and av.
import glob, os, random, shutil, sys, tempfile, time

import av
from PIL import Image, ImageDraw

from sqlite_kcivec.videos import VideoIndex

ROOT = sys.argv[1]
KINDS = {"n01440764": ("a fish held by a fisherman", "釣った魚"), "n02102040": ("a dog", "犬"), "n02979186": ("a cassette player", "カセットプレーヤー"),
         "n03000684": ("a chain saw", "チェーンソーで木を切る"), "n03028079": ("a church", "教会"), "n03394916": ("a french horn", "金管楽器"),
         "n03417042": ("a garbage truck", "ごみ収集車"), "n03425413": ("a gas station", "ガソリンスタンド"), "n03445777": ("a golf ball", "ゴルフボール"),
         "n03888257": ("a parachute", "パラシュート")}
bad = 0
def ok(what, cond, note=""):
    global bad; bad += not cond; print("%s  %s %s" % ("ok  " if cond else "FAIL", what, note), flush=True)

def write(path, photos, size=(240, 160), hold=2.0, fps=5, rate=400000, skip=0.0, mark=False):
    """A video of these photos, each for `hold` seconds. skip: seconds cut from the start. mark: a caption bar and a logo."""
    out = av.open(path, "w"); s = out.add_stream("mpeg4", rate=fps)        # only 8 photos of a kind are in the two videos, so 5 scenes is most of them; s.width, s.height = size; s.pix_fmt = "yuv420p"; s.bit_rate = rate
    n = 0
    for p in photos:
        im = Image.open(p).convert("RGB").resize(size)
        if mark:
            d = ImageDraw.Draw(im); d.rectangle([0, size[1] * 0.84, size[0], size[1]], fill=(0, 0, 0)); d.text((6, size[1] * 0.87), "a caption that was added later", fill=(255, 255, 255))
            d.rectangle([size[0] * 0.86, 3, size[0] - 3, size[1] * 0.14], fill=(220, 30, 30))
        for _ in range(int(hold * fps)):
            n += 1
            if n <= skip * fps: continue
            for pkt in s.encode(av.VideoFrame.from_image(im)): out.mux(pkt)
    for pkt in s.encode(): out.mux(pkt)
    out.close()

rnd = random.Random(4); tmp = tempfile.mkdtemp(prefix="kcivec_videos_"); vid = os.path.join(tmp, "vid"); os.makedirs(os.path.join(vid, "sub"))
pool = {k: sorted(glob.glob(os.path.join(ROOT, "val", k, "*.JPEG"))) for k in KINDS}
if min(len(v) for v in pool.values()) < 30: sys.exit("no photos under %s/val" % ROOT)
def pick(a, b):
    ph = [p for k in KINDS for p in pool[k][a:b]]; rnd.shuffle(ph); return ph
PA, PB, PD = pick(0, 4), pick(4, 8), pick(8, 12)                    # 40 photos each, 80 seconds
A = os.path.join(vid, "a.mp4"); B = os.path.join(vid, "sub", "b.mp4"); write(A, PA); write(B, PB)
kind_at = lambda v, t: os.path.basename(os.path.dirname((PA if v == A else PB)[int(t // 2)]))
db = os.path.join(tmp, "videos.db"); vx = VideoIndex(db)
t0 = time.time(); r = vx.add_folder(vid); dt = time.time() - t0
ok("add_folder reads both videos, one picture a second", r["added"] == 2 and r["pictures"] == 160 and vx.count() == 2 and vx.count_pictures() == 160, "(%d s of video in %.1f s)" % (160, dt))
r = vx.add_folder(vid); ok("a second run reads nothing again", r["added"] == 0 and r["unchanged"] == 2 and r["removed"] == 0)
for lang, name in ((0, "English"), (1, "Japanese")):
    good = n = 0
    for k, words in KINDS.items():
        for v, t, sc in vx.search(words[lang], k=5): good += kind_at(v, t) == k; n += 1
    ok("%s words: the 5 scenes returned show the asked kind" % name, good / n >= (0.9, 0.8)[lang], "(%.2f of %d)" % (good / n, n))
got = vx.search("a dog", k=8)
ok("scenes of one video are at least 5 seconds apart, best first", all(a[2] >= b[2] for a, b in zip(got, got[1:])) and all(not (a[0] == b[0] and abs(a[1] - b[1]) < 5) for i, a in enumerate(got) for b in got[i + 1:]))
ph = PB[17]; got = vx.similar(ph, k=1)[0]
ok("a picture finds the second where it is on the screen", got[0] == B and 34 <= got[1] < 36 and got[2] > 0.8, "(%s at %.0f s, %.3f)" % (os.path.basename(got[0]), got[1], got[2]))
got = vx.search("a church", k=5, folder=os.path.join(vid, "sub")); ok("folder= keeps the answers inside that folder", len(got) == 5 and all(v == B for v, _, _ in got))
# the same video in another shape
C = os.path.join(tmp, "c_small_marked_cut.mp4"); write(C, PA, size=(120, 80), rate=60000, skip=3.0, mark=True)
D = os.path.join(tmp, "d_other.mp4"); write(D, PD)
E = os.path.join(tmp, "e_same_start.mp4"); write(E, PA[:10] + PD[10:])           # the first 20 seconds are those of a.mp4, then something else
m = vx.same(C); sc = m[0]["share"] if m else 0
ok("a quarter of the size, low quality, with a caption and a logo, 3 s cut from the start: known as a.mp4", bool(m) and m[0]["video"] == A and sc >= 0.5 and abs(m[0]["offset"] - 3) <= 1, str(m[:1]))
C2 = os.path.join(tmp, "c2_marked_cut.mp4"); write(C2, PA, skip=3.0, mark=True); m = vx.same(C2)
ok("the same size with a caption and a logo, 3 s cut: known with a high share", bool(m) and m[0]["video"] == A and m[0]["share"] >= 0.8, "(%.2f)" % (m[0]["share"] if m else 0))
m = vx.same(D); ok("a video of other photos of the same kinds: not known, and far below the copy", (not m or m[0]["share"] < 0.3) and sc - (m[0]["share"] if m else 0) >= 0.25, "(best share %.2f)" % (m[0]["share"] if m else 0))
m = vx.same(E); ok("the same first 20 seconds, then different: a share near 20 / 60", bool(m) and m[0]["video"] == A and 0.25 <= m[0]["share"] <= 0.42, "(%.2f)" % (m[0]["share"] if m else 0))
same = lambda p: any(x["same"] for x in vx.same(p))
ok("'same' says yes for both copies and no for the other video and for the one that only starts the same", same(C) and same(C2) and not same(D) and not same(E))
F = os.path.join(tmp, "f_faster.mp4"); write(F, PA, hold=1.6, mark=True); G = os.path.join(tmp, "g_slower.mp4"); write(G, PA, hold=2.4, mark=True)
m = vx.same(F); m2 = vx.same(G)
ok("played 1.25 times faster and 0.8 times (slower): known, and the speed is told", bool(m) and m[0]["same"] and m[0]["video"] == A and m[0]["speed"] == 1.25 and bool(m2) and m2[0]["same"] and m2[0]["video"] == A and m2[0]["speed"] == 0.8, "(%s)" % [(x["speed"], x["follow"]) for x in (m + m2)[:1] + m2[:1]])
ok("... and with speeds=() the video is still told, at speed 1", all(x["speed"] == 1.0 for x in vx.same(F, speeds=())))
m = vx.same(E, seconds=20); ok("... and looked at for 20 seconds only it passes as the same", bool(m) and m[0]["share"] >= 0.9, "(%.2f)" % (m[0]["share"] if m else 0))
fp = vx.fingerprint(C); ok("fingerprint() can be asked in place of the file", vx.same(fp)[0]["video"] == A and len(fp[0]) == len(fp[1]) == 60)
# change on the disk
write(B, PD); os.utime(B, (time.time() + 5, time.time() + 5)); r = vx.add_folder(vid)
ok("a replaced video file is read again, the other is left", r["added"] == 1 and r["unchanged"] == 1 and vx.count_pictures() == 160)
m = vx.same(D); ok("... and is now known by its new content", bool(m) and m[0]["video"] == B and m[0]["share"] >= 0.9)
os.remove(B); r = vx.add_folder(vid); ok("a video gone from the disk is removed", r["removed"] == 1 and vx.count() == 1 and vx.count_pictures() == 80)
a = vx.search("a parachute", k=3); vx.command("build-graph"); vx.command("save-index"); vx.close()
vx = VideoIndex(db); ok("closed and opened again: the same answers", vx.search("a parachute", k=3) == a and vx.videos() == [A])
ok("remove() takes a video out and leaves the file", vx.remove(A) == 1 and os.path.exists(A) and vx.count_pictures() == 0 and vx.same(C) == [])
vx.close()
db2 = os.path.join(tmp, "secret.db"); vx = VideoIndex(db2, forget=True, key="k" * 16); vx.add([A, D]); vx.command("save-index"); vx.remove(D); vx.command("save-index"); vx.close()
left = [f for f in glob.glob(db2 + "*") if b"d_other" in open(f, "rb").read()]
ok("forget=True: the name of a removed video is in none of the files", not left)
vx = VideoIndex(db2, forget=True, key="k" * 16); ok("the file with a key opens again with the key", vx.count() == 1 and vx.same(C)[0]["video"] == A); vx.close()
shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if not bad else "%d FAILED" % bad); sys.exit(1 if bad else 0)
