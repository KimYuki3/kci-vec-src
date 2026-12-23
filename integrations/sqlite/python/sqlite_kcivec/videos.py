"""Search videos by words or by a picture, and tell whether a video is one that is already known.
Everything stays in one SQLite file on this machine.

    from sqlite_kcivec.videos import VideoIndex
    vx = VideoIndex("videos.db")
    vx.add_folder("C:/Users/me/Videos")                     # one picture a second is looked at
    for path, seconds, score in vx.search("a dog running on the beach", k=5): print(path, seconds, score)
    for m in vx.same("C:/Downloads/clip.mp4"):              # looks at the first minute of clip.mp4
        if m["same"]: print(m["video"], m["offset"])         # offset: where in the known video the clip begins, in seconds

Needs:  pip install sentence-transformers pillow av   (av reads the video files).
The videos themselves are not copied. Sound is not looked at; movement is seen only as a row of still pictures.
"""
import os

from .photos import PhotoIndex

__all__ = ["VideoIndex"]
_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".ts")


def _frames(path, every, start=0.0, end=None):
    """(seconds, PIL picture, flat) once every `every` seconds. flat: almost one colour (a black or white screen)."""
    try:
        import av
    except ImportError:
        raise ImportError("VideoIndex needs:  pip install av") from None
    from PIL import ImageStat
    with av.open(path) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        t0 = float(st.start_time * st.time_base) if st.start_time is not None else 0.0
        nxt = float(start)
        for fr in c.decode(st):
            if fr.pts is None: continue
            t = float(fr.pts * st.time_base) - t0
            if t + 1e-6 < nxt: continue
            if end is not None and t >= end: break
            im = fr.to_image().convert("RGB")
            yield round(nxt, 3), im, ImageStat.Stat(im.resize((32, 32)).convert("L")).stddev[0] < 6.0
            while nxt <= t + 1e-6: nxt += every


class VideoIndex(PhotoIndex):
    """db_file, table, image_model, text_model, forget, key, batch: as PhotoIndex.  every: seconds between the pictures
    that are looked at (1.0 by default; the same value is used when a video is compared with same())."""

    def __init__(self, db_file="videos.db", table="videos", *, every=1.0, **kw):
        super().__init__(db_file, table, **kw)
        self._reg = {}                                          # pictures of known videos, read for same()
        self.every = float(every)

    def _id(self, path, t):
        return "%s#%010.3f" % (path, t)

    # -- putting videos in
    def add(self, paths, progress=None):
        """Read these video files. A file that is there already and has not changed is skipped.
        Returns {'added': videos, 'pictures': n, 'unchanged': n, 'failed': [(path, why)]}.  progress(done, total) per video."""
        paths = [os.path.abspath(p) for p in ([paths] if isinstance(paths, str) else paths)]
        added = pics = same = 0; failed = []; self._reg.clear()
        for i, p in enumerate(paths):
            try: st = os.stat(p)
            except OSError: failed.append((p, "no such file")); continue
            old = self.d.get(ids=[self._id(p, 0.0)]) if self.d.count() else []
            if old and old[0][2].get("size") == st.st_size and old[0][2].get("mtime") == int(st.st_mtime) and old[0][2].get("every") == self.every:
                same += 1; continue
            meta = {"video": p, "folder": os.path.dirname(p), "size": st.st_size, "mtime": int(st.st_mtime), "every": self.every}
            rows, buf = [], []
            def flush():
                vecs = self._vectors([b[1] for b in buf])
                rows.extend((self._id(p, t), os.path.basename(p), dict(meta, t=t, flat=bool(flat)), v, p) for (t, _, flat), v in zip(buf, vecs)); buf.clear()
            try:
                for item in _frames(p, self.every):
                    buf.append(item)
                    if len(buf) >= self._batch: flush()
                flush()
                if not rows: raise ValueError("no picture could be read")
            except Exception as e:
                failed.append((p, "%s: %s" % (type(e).__name__, e))); continue
            self.d.delete(refs=[p])                      # an older reading of the same file
            self.d.add(rows); added += 1; pics += len(rows)
            if progress: progress(i + 1, len(paths))
        return {"added": added, "pictures": pics, "unchanged": same, "failed": failed}

    def videos(self):
        """The paths of the videos in the index."""
        return [r[0] for r in self.c.execute("select distinct ref from %s where ref is not null order by ref" % self.d.t)]

    def add_folder(self, folder, recursive=True, progress=None):
        """Read the videos of a folder. Videos of this folder that are gone from the disk are removed from the index."""
        folder = os.path.abspath(folder); found = []
        for root, dirs, files in os.walk(folder):
            found += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(_EXT)]
            if not recursive: break
        here = set(found); pre = folder.rstrip("/\\") + os.sep
        gone = [v for v in self.videos() if v not in here and (os.path.dirname(v) == folder or (recursive and v.startswith(pre)))]
        out = self.add(found, progress)
        out["removed"] = len(gone)
        if gone: self.d.delete(refs=gone)
        return out

    def remove(self, paths):
        """Take videos out of the index (the files are not touched). Returns the count of videos."""
        paths = [os.path.abspath(p) for p in ([paths] if isinstance(paths, str) else paths)]
        known = set(self.videos()); gone = [p for p in paths if p in known]; self._reg.clear()
        if gone: self.d.delete(refs=gone)
        return len(gone)

    def count(self):
        """The count of videos (pictures: count_pictures())."""
        return len(self.videos())

    def count_pictures(self):
        return self.d.count()

    # -- asking
    def _ask(self, vec, k, folder, gap=5.0):
        refs = None
        if folder is not None:
            f = os.path.abspath(folder); pre = f.rstrip("/\\") + os.sep
            refs = [v for v in self.videos() if os.path.dirname(v) == f or v.startswith(pre)]
        out = []
        for r in self.d.search(vec, max(k * 8, 40), refs=refs):
            v, t = r[3], r[2]["t"]
            if any(o[0] == v and abs(o[1] - t) < gap for o in out): continue
            out.append((v, t, 1.0 - r[4]))
            if len(out) >= k: break
        return out

    def search(self, text, k=10, folder=None):
        """Scenes for these words: [(path, seconds from the start, score)], best first."""
        return self._ask(self._text_vector(text), k, folder)

    def similar(self, photo, k=10, folder=None):
        """Scenes that look like this picture file: [(path, seconds, score)], best first."""
        return self._ask(self._image_vectors([photo])[0], k, folder)

    def fingerprint(self, video, seconds=60.0, start=0.0):
        """The pictures of a stretch of a video file as numbers: ([seconds], [rows]). Pictures of almost one colour are left out.
        same() takes it in place of the file, so that one video can be asked several ways without reading it again."""
        ts, vecs, buf = [], [], []
        for t, im, flat in _frames(video, self.every, start, start + seconds):
            if flat: continue
            ts.append(t); buf.append(im)
            if len(buf) >= self._batch: vecs += self._vectors(buf); buf = []
        return ts, vecs + self._vectors(buf)

    def same(self, video, seconds=60.0, start=0.0, near=0.75, k=10, share=0.5, follow=0.35, weak=0.20, low=0.20, gap=0.10, half=0.10, speeds=(1.25, 1.5, 0.8), faster=0.40):
        """Is this video file one of the videos in the index? Looks at `seconds` of it from `start`.

        Returns the candidates, best first: [{'video': path, 'same': True or False, 'offset': seconds, 'speed': 1.0,
        'share': 0..1, 'follow': -1..1, 'gap': .., 'part': .., 'matched': n, 'looked': n}].
        same: the judgement. offset: where in the known video this stretch begins (place in the known video minus
        place in this one). speed: 1.0, or one of `speeds` when the stretch is a copy played that many times faster;
        a speed that is not in `speeds` is not found, except one close to 1.
        share, follow, gap, part: the values the judgement is made from. share: the part of the looked-at pictures
        that are found in that video in the same order. follow: how well the change from second to second goes along
        with that of the known video at its best place (1.0 the same course, about 0 unrelated). gap: follow minus
        the next best place or video. part: the lower follow of the two halves of the stretch.
        Pictures of almost one colour are not counted. video may also be what fingerprint() returned.
        Look at 30 s or more: with less, a video that is not in the index can pass as a known one."""
        every = self.every
        ts, vecs = video if isinstance(video, tuple) else self.fingerprint(video, seconds, start)
        if not ts: return []
        votes, hits = {}, {}
        for t, v in zip(ts, vecs):
            seen = set(); vs = set()
            for r in self.d.search(v, k):
                if 1.0 - r[4] < near or r[2].get("flat"): continue
                off = int(round((r[2]["t"] - t) / every)); vs.add(r[3])
                for d in (0, -1, 1):
                    kk = (r[3], off + d)
                    if kk not in seen: seen.add(kk); votes[kk] = votes.get(kk, 0) + (1.0 if d == 0 else 0.999)
            for x in vs: hits[x] = hits.get(x, 0) + 1
        best = {}
        for (v, off), n in votes.items():
            if v not in best or n > best[v][0]: best[v] = (n, off)
        out = [{"video": v, "share": min(1.0, n / len(ts)), "offset": off * every, "matched": int(round(n)), "looked": len(ts), "follow": 0.0, "gap": 0.0, "part": 0.0, "speed": 1.0} for v, (n, off) in best.items()]
        out.sort(key=lambda m: -m["share"])
        can = len(ts) >= 15
        def rule(m): return bool(m["follow"] >= follow or (m["follow"] >= low and m["gap"] >= gap and m["part"] >= half) or (m["share"] >= share and (m["follow"] >= weak or not can)))
        scan = []
        if can:
            by_hits = sorted(hits, key=lambda v: -hits[v])[:5]
            scan = [m for i, m in enumerate(out) if i < 5 or m["share"] >= share or m["video"] in by_hits]
        def gaps(F):
            for m in scan:
                f, o, ru, part = F[m["video"]]
                other = max([F[x["video"]][0] for x in scan if x is not m] + [0.0])
                m["follow"] = round(f, 4); m["part"] = round(part, 4); m["gap"] = round(f - max(ru, other), 4)
                if f >= low: m["offset"] = o * every
        F = {m["video"]: self._follow(ts, vecs, m["video"]) for m in scan}; gaps(F)
        for m in out: m["same"] = rule(m)
        if scan and speeds:
            for m in (scan if not any(m["follow"] >= follow for m in out) else [m for m in scan if m["same"]]):
                for r in speeds:
                    x = self._follow(ts, vecs, m["video"], rate=r)
                    if x[0] > F[m["video"]][0] + (0.10 if m["same"] else 0.0): F[m["video"]] = x; m["speed"] = r
            keep = [m["same"] for m in out]; gaps(F)
            for m, k0 in zip(out, keep): m["same"] = k0 or (rule(m) if m["speed"] == 1.0 else m["follow"] >= faster)
        return sorted(out, key=lambda m: (not m["same"], -max(m["share"], m["follow"])))

    def _grid(self, video):
        """The pictures of a known video in the order of time: (rows, which rows are there, and running sums of both).
        Flat pictures are left empty."""
        import numpy as np
        g = self._reg.get(video)
        if g is None:
            rows = [(int(round(r[2]["t"] / self.every)), r[4]) for r in self.d.get(refs=[video], vectors=True) if not r[2].get("flat")]
            n = max([i for i, v in rows] + [-1]) + 1
            G = np.zeros((n, len(rows[0][1]) if rows else 1), dtype=np.float32); M = np.zeros(n, dtype=bool)
            for i, v in rows: G[i] = v; M[i] = True
            if len(self._reg) >= 16: self._reg.clear()             # kept in memory only for the videos asked about lately
            g2 = (G.astype(np.float64) ** 2).sum(1)
            g = self._reg[video] = (G, M, np.concatenate([np.zeros((1, G.shape[1])), np.cumsum(G, axis=0, dtype=np.float64)]), np.concatenate([[0], np.cumsum(g2)]), np.concatenate([[0], np.cumsum(M)]), g2)
        return g

    def _follow(self, ts, vecs, video, need=15, rate=1.0):
        """(value, offset in pictures, best value at another place of this video, the lower value of the two halves).
        What the pictures of a stretch have in common is taken away on both sides, and what is left - the change from
        second to second - is compared at every place of the known video."""
        import numpy as np
        G, M, cs, csq, cm, g2 = self._grid(video); N = len(G)
        Q = np.asarray(vecs, dtype=np.float32); qi = np.asarray([int(round(t / self.every)) for t in ts])
        if rate != 1.0 and len(qi):
            u = np.arange(int(round(qi[0] * rate)), int(round(qi[-1] * rate)) + 1); j = np.clip(np.searchsorted(qi, u / rate), 1, len(qi) - 1) if len(qi) > 1 else np.zeros(len(u), dtype=int)
            j = np.where(np.abs(qi[j - 1] - u / rate) <= np.abs(qi[j] - u / rate), j - 1, j) if len(qi) > 1 else j
            ok = np.abs(qi[j] - u / rate) <= 0.5 + 1e-9; Q = Q[j[ok]]; qi = u[ok]
        k = len(qi); need = max(need, k // 2)
        if k < need or int(M.sum()) < need: return 0.0, 0, 0.0, 0.0
        q0 = int(qi[0]); rel = qi - q0; n = int(rel[-1]) + 1
        smin = -(n - need); P = N - need - smin + 1; base = n + smin + rel; s0 = np.arange(P) + smin
        Sp = np.zeros((N + 2 * n, k), dtype=np.float32); Sp[n:n + N] = G @ Q.T; Mp = np.zeros(N + 2 * n, dtype=np.float32); Mp[n:n + N] = M
        Mw = np.empty((P, k), dtype=np.float32); num = np.zeros(P, dtype=np.float64)
        for j in range(k): Mw[:, j] = Mp[base[j]:base[j] + P]; num += Sp[base[j]:base[j] + P, j]
        c = Mw.sum(1, dtype=np.float64); MQ = (Mw @ Q).astype(np.float64); qq = (Mw @ (Q * Q).sum(1)).astype(np.float64)
        if k == n:                                               # every second is there: sums of a window from the running sums
            lo = np.clip(s0, 0, N); hi = np.clip(s0 + n, 0, N); W = cs[hi] - cs[lo]; sq = csq[hi] - csq[lo]
        else:                                                    # seconds left out
            Gp = np.zeros((N + 2 * n, G.shape[1]), dtype=np.float32); Gp[n:n + N] = G; gp = np.zeros(N + 2 * n); gp[n:n + N] = g2
            W = np.zeros((P, G.shape[1])); sq = np.zeros(P)
            for j in range(k): W += Gp[base[j]:base[j] + P]; sq += gp[base[j]:base[j] + P]
        cc = np.maximum(c, 1.0); num -= (MQ * W).sum(1) / cc
        d = np.sqrt(np.maximum(sq - (W * W).sum(1) / cc, 0) * np.maximum(qq - (MQ * MQ).sum(1) / cc, 0))
        f = np.where((c >= need) & (d > 1e-9), num / np.maximum(d, 1e-9) * (c / k), -1.0)
        p = int(f.argmax()); peak = float(f[p])
        if peak <= 0: return 0.0, 0, 0.0, 0.0
        g = f.copy(); g[max(0, p - 8):p + 9] = -1.0
        # the two halves of the stretch at the best place, each on its own: a video that only begins like a known one
        # follows it in one half and not in the other
        gi = p + smin + rel; ok = (gi >= 0) & (gi < N); ok[ok] &= M[gi[ok]]; idx = np.nonzero(ok)[0]; part = 1.0
        for h in (idx[:len(idx) // 2], idx[len(idx) // 2:]):
            A = Q[h]; B = G[gi[h]]; A = A - A.mean(0); B = B - B.mean(0); d = float(np.sqrt((A * A).sum() * (B * B).sum()))
            part = min(part, float((A * B).sum()) / d if d > 0 else 0.0)
        return peak, p + smin - q0, max(0.0, float(g.max())), part
