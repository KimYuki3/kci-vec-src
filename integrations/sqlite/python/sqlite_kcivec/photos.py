"""Search a folder of photos by words, or by another photo. Everything stays in one SQLite file on this machine.

    from sqlite_kcivec.photos import PhotoIndex
    px = PhotoIndex("photos.db")
    px.add_folder("C:/Users/me/Pictures")          # again later: only new and changed files are read
    for path, score in px.search("a dog on the beach", k=10): print(score, path)
    for path, score in px.similar("C:/Users/me/Pictures/a.jpg", k=10): print(score, path)

Needs:  pip install sentence-transformers pillow   (the model is fetched at the first use, then runs offline).
The photos themselves are not copied: the file keeps their paths and one row of numbers per photo.
Words in Japanese and other languages work with the default text model; a rare loan word alone can miss
(ホルン found no horn among 1,000 photos, 金管楽器 found ten of ten), so say it in a few plain words.
"""
import os

from ._docs import DocTable, connect

__all__ = ["PhotoIndex"]
_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
_IMAGE_MODEL = "clip-ViT-B-32"
_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


class PhotoIndex:
    """db_file: the SQLite file (made if missing).  table: a plain name, several indexes can share one file.

    image_model / text_model: names for sentence-transformers. text_model=None: the image model reads the words too
    (English only with the default). An object with .encode(list) -> rows of numbers is taken as it is.
    forget=True: a removed photo leaves nothing in the files.  key: the saved index file is encrypted with it.
    """

    def __init__(self, db_file="photos.db", table="photos", *, connection=None, image_model=_IMAGE_MODEL, text_model=_TEXT_MODEL,
                 forget=False, key=None, batch=32):
        self.c = connection if connection is not None else connect(db_file)
        self.d = DocTable(self.c, table, metric="cosine", forget=forget, key=key)
        self._im, self._tx, self._batch = image_model, text_model, int(batch)

    # -- models, loaded at the first use
    @staticmethod
    def _load(m):
        if not isinstance(m, str): return m
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("PhotoIndex needs:  pip install sentence-transformers pillow") from None
        return SentenceTransformer(m)

    def _image_vectors(self, paths):
        from PIL import Image, ImageOps
        ims = []
        for p in paths:
            with Image.open(p) as im: ims.append(ImageOps.exif_transpose(im).convert("RGB"))     # turned as the camera held it
        return self._vectors(ims)

    def _vectors(self, ims):
        """Pictures already in memory (PIL) -> rows of numbers of length 1."""
        self._im = self._load(self._im)
        return [_unit(v) for v in self._im.encode(ims, batch_size=self._batch)] if ims else []

    def _text_vector(self, text):
        if self._tx is None: self._im = self._load(self._im); m = self._im
        else: self._tx = self._load(self._tx); m = self._tx
        return _unit(m.encode([text])[0])

    # -- putting photos in
    def add(self, paths, progress=None):
        """Read these photo files. A file that is there already and has not changed is skipped.
        Returns {'added': n, 'unchanged': n, 'failed': [(path, why)]}.  progress(done, total) is called now and then."""
        paths = [os.path.abspath(p) for p in paths]
        old = {r[0]: r[2] for r in self.d.get(ids=paths)} if paths and self.d.count() else {}
        todo, same, failed = [], 0, []
        for p in paths:
            try: st = os.stat(p)
            except OSError: failed.append((p, "no such file")); continue
            m = old.get(p)
            if m and m.get("size") == st.st_size and m.get("mtime") == int(st.st_mtime): same += 1
            else: todo.append((p, st))
        added = 0
        for i in range(0, len(todo), self._batch):
            good = todo[i:i + self._batch]
            try: vecs = self._image_vectors([p for p, _ in good])
            except Exception:
                # one unreadable file in the batch: go one by one so that the others are kept
                vecs, kept = [], []
                for p, st in good:
                    try: vecs += self._image_vectors([p]); kept.append((p, st))
                    except Exception as e: failed.append((p, "%s: %s" % (type(e).__name__, e)))
                good = kept
            self.d.add((p, os.path.basename(p), {"size": st.st_size, "mtime": int(st.st_mtime), "folder": os.path.dirname(p)}, v, None)
                       for (p, st), v in zip(good, vecs))
            added += len(good)
            if progress: progress(min(i + self._batch, len(todo)), len(todo))
        return {"added": added, "unchanged": same, "failed": failed}

    def _under(self, folder, deep=True):
        f = os.path.abspath(folder); pre = f.rstrip("/\\") + os.sep
        return [r[0] for r in self.d.get() if os.path.dirname(r[0]) == f or (deep and r[0].startswith(pre))]

    def add_folder(self, folder, recursive=True, progress=None):
        """Read the photos of a folder. Photos of this folder that are gone from the disk are removed from the index.
        Returns {'added', 'unchanged', 'removed', 'failed'}."""
        folder = os.path.abspath(folder); found = []
        for root, dirs, files in os.walk(folder):
            found += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(_EXT)]
            if not recursive: break
        here = set(found); gone = [p for p in self._under(folder, recursive) if p not in here] if self.d.count() else []
        out = self.add(found, progress)
        out["removed"] = self.d.delete(ids=gone) if gone else 0
        return out

    def remove(self, paths):
        """Take photos out of the index (the files on the disk are not touched). Returns the count."""
        paths = [os.path.abspath(p) for p in ([paths] if isinstance(paths, str) else paths)]
        return self.d.delete(ids=paths) if paths else 0

    def count(self):
        return self.d.count()

    # -- asking
    def _ask(self, vec, k, folder):
        ids = self._under(folder) if folder is not None else None
        return [(r[0], 1.0 - r[4]) for r in self.d.search(vec, k, ids=ids)]

    def search(self, text, k=10, folder=None):
        """Photos for these words: [(path, score)], best first. score is the cosine (higher is nearer; photos and words
        sit far apart, so 0.25 - 0.35 is already a good match). folder: only photos under this folder."""
        return self._ask(self._text_vector(text), k, folder)

    def similar(self, photo, k=10, folder=None):
        """Photos that look like this photo file (which need not be in the index): [(path, score)], best first."""
        return self._ask(self._image_vectors([photo])[0], k, folder)

    def command(self, what):
        """'build-graph', 'save-index', 'ef=N', ... as the extension takes them (for large collections)."""
        self.d.command(what)

    def close(self):
        self.c.close()


def _unit(v):
    v = [float(x) for x in v]; n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n > 0 else v
