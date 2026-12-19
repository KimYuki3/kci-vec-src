"""kci_vec.text — search your texts by handing over the texts.

    from kci_vec.text import TextIndex

    ix = TextIndex("ja")                               # "ja" Japanese, "en" English
    ix.add(["有給休暇は入社半年後に10日付与されます。", "経費の精算は月末締めです。", ...])
    for hit in ix.search("有給は何日もらえる?", k=3):
        print(hit.id, round(hit.score, 3), hit.text)
    ix.save("my_index")                                # later: ix = TextIndex.load("my_index")

What happens inside: every text is turned into two vectors by two language models that run on this machine
(nothing is sent anywhere after the models have been downloaded once): a dense one (the meaning as a whole)
and a sparse one (which words matter, including related words). A question is searched in both indexes (KciVec
and KciSparse) and the two result lists are merged by score (hybrid.mix).

Needs, besides kci_vec: torch and transformers (pip install torch transformers); for "ja" also fugashi and
unidic-lite (the sparse model's word splitter). The first use downloads the models (a few hundred MB). Turning
texts into vectors is the slow part: on a laptop CPU 4 to 8 texts a second, so 10,000 texts take 20 to 40
minutes; a question takes about 0.07 s. add() can be called again later; it prints its progress.

Long texts: a text longer than the models read at once is cut into overlapping parts at sentence ends
(TextIndex(chunk=) characters; "ja" 350, "en" 1000; 0 = never cut) and every part is indexed. The dense model
reads further, so its parts are longer (dense_chunk=; "ja" 900, "en" 2000). A search still answers with texts:
each text once, with the part that matched best as hit.text and its place in the text as hit.span; the whole
text is ix.texts[hit.id]. With your own models nothing is cut unless you give chunk=.

Without a second model: TextIndex("ja", sparse="bm25") uses character-pair BM25 for the word side (CharBM25)
instead of the sparse language model: nothing to download for that side, and names, codes and terms no model
has seen are matched as written. dedup=True keeps texts that repeat once on the dense side.

Your own models: TextIndex(dense=f, sparse=g, sparse_dim=n) with f(texts, is_query) -> array [len(texts), dim]
and g(texts, is_query) -> [(indices, values), ...]; mode="dense" or mode="sparse" uses one side only.

Saving: save(dir) writes the two indexes, the texts and a small meta.json. Without a key everything is
readable (the texts as texts.json). With a key (a passphrase) the two indexes and the texts are encrypted
(texts.kct; AES-256-CTR + CMAC with a key from PBKDF2, all in the C library) and a wrong key or a changed file
is refused. meta.json stays readable either way: it holds the ids, the model names and the settings, no text.

Licences of the built-in models (as their model pages on the Hugging Face hub state; check again before you
rely on it): "ja": cl-nagoya/ruri-v3-30m Apache-2.0, hotchpotch/japanese-splade-v2 MIT.
"en": intfloat/multilingual-e5-small MIT, opensearch-project/opensearch-neural-sparse-encoding-v2-distill
Apache-2.0."""
import io, json, math, os, re, sys, threading, time, unicodedata, zlib
from collections import namedtuple, Counter
import numpy as np

from . import KciVec, _k1, _filter_ids, _id1, _gap_cut, _band
from .sparse import KciSparse, seal, unseal
from .hybrid import mix, choose_weight, tokenize, _WORD
from . import where as _wh

class Hit(namedtuple("Hit", "id score text dense_rank sparse_rank span")):
    """One answer of TextIndex.search. hit.fields: the fields given for the text with add(fields=) or set_fields()
    ({} when none)."""
    fields = None
Cand = namedtuple("Cand", "id text span dense_rank dense_score sparse_rank sparse_score")
# the words of a question that count for the phrase match: runs of kanji, of katakana, or of Latin letters / digits, 2 or longer
_TERMS = re.compile("[\u4e00-\u9fff\u3005]{2,}|[\u30a1-\u30fa\u30fc]{2,}|[0-9A-Za-z][0-9A-Za-z_.\\-]+")


PRESETS = {
    "ja": dict(dense="cl-nagoya/ruri-v3-30m", q_prefix="検索クエリ: ", d_prefix="検索文書: ",
               sparse="hotchpotch/japanese-splade-v2", w_dense=0.4, chunk=350, dense_chunk=900),
    "en": dict(dense="intfloat/multilingual-e5-small", q_prefix="query: ", d_prefix="passage: ",
               sparse="opensearch-project/opensearch-neural-sparse-encoding-v2-distill", zero_special=True, w_dense=0.4, chunk=1000, dense_chunk=2000),
}
BLOCKS_FROM = 50000        # with sparse_blocks=True: from this many texts the sparse side uses the approximate (block) search


_ENDS = "\u3002\uff01\uff1f!?\n"          # a part may end after these (Japanese full stop, ! ?, a line break)


def split_text(text, size, overlap=None):
    """Cut a long text into parts of at most `size` characters: [(start, end), ...], text[start:end] is a part."""
    n = len(text); size = int(size)
    if size <= 0 or n <= size: return [(0, n)]
    overlap = size // 8 if overlap is None else max(0, min(int(overlap), size // 2))
    def is_end(i):
        c = text[i - 1]
        return c in _ENDS or (c in ".;:" and text[i:i + 1].isspace())
    out, start = [], 0
    while n - start > size:
        rem = n - start; lim = start + size
        if rem < 2 * size - overlap:                    # the last two parts: about equal, not a full one and a scrap
            lim = start + min(size, (rem + overlap + 1) // 2 + size // 8)
        half, end = start + (lim - start) // 2, 0
        for i in range(lim, half, -1):
            if is_end(i): end = i; break
        if not end:
            for i in range(lim, half, -1):
                if text[i - 1].isspace(): end = i; break
        if not end: end = lim
        out.append((start, end))
        nxt = end
        for i in range(max(end - overlap, start + 1), end):
            if is_end(i): nxt = i; break
        start = nxt
    out.append((start, n))
    return out


def _torch():
    try:
        import torch, transformers  # noqa: F401
    except ImportError as e:
        raise ImportError("kci_vec.text needs torch and transformers for its built-in models: "
                          "pip install torch transformers  (or pass your own dense= / sparse= functions)") from e
    return torch


def _device(torch, device):
    """"cuda" / "mps" / "auto" (a GPU when torch sees one): NOT tried by the author, who has no such machine at hand;
    the code path is the usual .to(device)."""
    if device in (None, "cpu"): return "cpu"
    if device == "auto":
        if torch.cuda.is_available(): return "cuda"
        mps = getattr(torch.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    return device


class CharBM25:
    """The sparse side without a model: BM25 over words (Latin, digits) and character pairs (Japanese, Chinese,
    Korean), the tokens of kci_vec.hybrid.tokenize, hashed into `dim` slots. For names, codes and terms a language
    model has never seen (drug names, abbreviations, part numbers), and for when no second model should run. A
    text becomes (slot, tf part of BM25); a question becomes (slot, idf), so their inner product is the BM25 score
    and the same KciSparse index (and its encryption) serves. The counts it keeps (how many texts hold each slot,
    the mean length) are saved with the index. Deleting a text does not take its counts back (TextIndex.forget
    does); they follow the texts added. TextIndex(lang, sparse="bm25") uses it."""
    name = "char-bm25"

    def __init__(self, dim=1 << 18, k1=1.5, b=0.75, uni=True):
        self.base, self.k1, self.b, self.uni = int(dim), float(k1), float(b), bool(uni)
        self.dim = self.base * 2 if self.uni else self.base
        self.df = np.zeros(self.dim, dtype=np.uint32); self.n = 0; self.sum_len = 0

    def _slots(self, text):
        return [zlib.crc32(tok.encode("utf-8")) % self.base for tok in tokenize(text)]

    def _uni(self, ch):
        return self.base + zlib.crc32(ch.encode("utf-8")) % self.base

    def _query_slots(self, text):
        if not self.uni: return self._slots(text)
        out = []
        for m in _WORD.finditer(unicodedata.normalize("NFKC", text)):
            t = m.group(0)
            if ord(t[0]) >= 0x3000 and len(t) == 1: out.append(self._uni(t))       # one character alone: its own slot
            else: out.extend(self._slots(t))
        return out

    def __call__(self, texts, is_query):
        rows = []
        for tx in texts:
            sl = self._query_slots(tx) if is_query else self._slots(tx)
            if is_query:
                u = sorted(set(sl)); n = max(self.n, 1)
                rows.append((np.array(u, dtype=np.uint32),
                             np.array([math.log(1.0 + (n - float(self.df[s]) + 0.5) / (float(self.df[s]) + 0.5)) for s in u], dtype=np.float32)))
                continue
            L = len(sl)
            if self.uni:
                sl = sl + [self._uni(ch) for m in _WORD.finditer(unicodedata.normalize("NFKC", tx)) if ord(m.group(0)[0]) >= 0x3000 for ch in m.group(0)]
            c = Counter(sl)
            self.n += 1; self.sum_len += L
            u = sorted(c); avg = self.sum_len / self.n if self.n else 1.0
            for s in u: self.df[s] += 1
            norm = self.k1 * (1.0 - self.b + self.b * (L / avg if avg > 0 else 1.0))
            rows.append((np.array(u, dtype=np.uint32), np.array([c[s] * (self.k1 + 1.0) / (c[s] + norm) for s in u], dtype=np.float32)))
        return rows

    def _count(self, texts, by):
        for tx in texts:
            sl = self._slots(tx); self.n += by; self.sum_len += by * len(sl)
            if self.uni:
                sl = sl + [self._uni(ch) for m in _WORD.finditer(unicodedata.normalize("NFKC", tx)) if ord(m.group(0)[0]) >= 0x3000 for ch in m.group(0)]
            u = np.array(sorted(set(sl)), dtype=np.int64)
            if by > 0: self.df[u] += 1
            else: self.df[u] -= 1

    def uncount(self, texts):
        """Take the counts of these texts back, as if they had not been read (TextIndex.forget)."""
        self._count(texts, -1)

    def recount(self, texts):
        """Count again from these texts alone."""
        self.df[:] = 0; self.n = 0; self.sum_len = 0; self._count(texts, 1)

    def state(self):
        buf = io.BytesIO(); nz = np.nonzero(self.df)[0].astype(np.uint32)
        np.savez(buf, slots=nz, df=self.df[nz], head=np.array([self.dim, self.n, self.sum_len], dtype=np.int64), kb=np.array([self.k1, self.b]))
        return buf.getvalue()

    def load_state(self, raw):
        z = np.load(io.BytesIO(raw)); head = z["head"]
        if int(head[0]) != self.dim: raise RuntimeError("CharBM25: the saved counts are for another number of slots")
        self.df[:] = 0; self.df[z["slots"]] = z["df"]; self.n = int(head[1]); self.sum_len = int(head[2])
        self.k1, self.b = float(z["kb"][0]), float(z["kb"][1])


class Vectors:
    """dense="vectors": the dense side holds vectors you made yourself (an embedding API, a model of your own); no
    model runs here. add(texts, vectors=) takes one vector per text, search(question, vector=) the question's
    vector."""
    name = "vectors"

    def __init__(self): self._t = threading.local()         # the vectors of the call that is running, per thread

    def __call__(self, texts, is_query):
        t = self._t
        if is_query:
            q = getattr(t, "q", None)
            if q is None: raise ValueError("this index holds vectors of your own: give vector= (the question's vector)")
            return q[None, :]
        rows = getattr(t, "rows", None)
        if rows is None: raise ValueError("this index holds vectors of your own: give vectors= (one per text)")
        at = t.at; t.at = at + len(texts)
        return rows[at:at + len(texts)]


def _batches(texts, batch):
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))     # similar lengths share a batch
    for b in range(0, len(order), batch):
        yield order[b:b + batch]


class HFDense:
    """A sentence-embedding model from the Hugging Face hub: mean of the token vectors, length 1."""
    def __init__(self, name, q_prefix="", d_prefix="", max_tokens=512, batch=16, device=None):
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer
        self.name, self.qp, self.dp, self.max_tokens, self.batch = name, q_prefix, d_prefix, max_tokens, batch
        self.tok = AutoTokenizer.from_pretrained(name); self.model = AutoModel.from_pretrained(name).eval()
        self.dim = int(self.model.config.hidden_size); self.torch = torch
        self.device = _device(torch, device); self.model.to(self.device)

    def __call__(self, texts, is_query):
        torch = self.torch; out = np.zeros((len(texts), self.dim), dtype=np.float32)
        pre = self.qp if is_query else self.dp
        with torch.inference_mode():
            for ids in _batches(texts, self.batch):
                enc = self.tok([pre + texts[i] for i in ids], padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out[ids] = torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        return out


class HFSplade:
    """A SPLADE-type model: per text, log(1 + relu(.)) of the word scores, the largest over the tokens."""
    def __init__(self, name, max_tokens=256, max_query_tokens=64, batch=16, zero_special=False, device=None):
        torch = _torch()
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.name, self.max_tokens, self.max_query_tokens, self.batch = name, max_tokens, max_query_tokens, batch
        try:
            self.tok = AutoTokenizer.from_pretrained(name)
        except (ImportError, ModuleNotFoundError) as e:
            raise ImportError(f"the tokenizer of {name} needs more packages ({e}); for Japanese: pip install fugashi unidic-lite") from e
        self.model = AutoModelForMaskedLM.from_pretrained(name).eval().float()   # some models are stored in 16 bits
        self.dim = int(self.model.config.vocab_size); self.torch = torch
        # zero_special: the weights of [CLS], [SEP], ... are set to 0 (what the opensearch models' cards ask for)
        self.special = list(self.tok.all_special_ids) if zero_special else []
        self.device = _device(torch, device); self.model.to(self.device)

    def __call__(self, texts, is_query):
        torch = self.torch; rows = [None] * len(texts)
        with torch.inference_mode():
            for ids in _batches(texts, self.batch):
                enc = self.tok([texts[i] for i in ids], padding=True, truncation=True,
                               max_length=self.max_query_tokens if is_query else self.max_tokens, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                logits.masked_fill_(enc["attention_mask"].unsqueeze(-1) == 0, float("-inf"))
                w = torch.log1p(torch.relu(logits.max(dim=1).values))
                if self.special: w[:, self.special] = 0
                w = w.cpu()
                for j, i in enumerate(ids):
                    nz = torch.nonzero(w[j]).squeeze(1)
                    rows[i] = (nz.numpy().astype(np.uint32), w[j, nz].numpy().astype(np.float32))
        return rows


class TextIndex:
    """Texts in, the best matching texts out. See the module text for an example.

    lang: "ja" or "en" — which built-in models to use (PRESETS). mode: "hybrid" (both, merged), "dense", "sparse".
    dense / sparse: your own functions instead of the built-in models (see the module text); sparse_dim: the size
    of your sparse function's vocabulary. w_dense: the dense side's weight in the merge, 0..1 (the sparse side gets
    the rest); None = the preset's. tune() picks it from questions whose answers you know. chunk: texts longer
    than this many characters are cut into parts (split_text; None = the preset's, 0 = never), overlap: how many
    characters two neighbouring parts may share (None = chunk // 8). sparse_blocks: True = from 50,000 texts the word
    side searches by blocks, which can miss texts (False, the default: the word side is exact at any size)."""

    def __init__(self, lang="ja", mode="hybrid", dense=None, sparse=None, sparse_dim=None, w_dense=None, keep_text=True, verbose=True,
                 chunk=None, overlap=None, dense_chunk=None, dedup=False, device=None, phrase=False, phrase_depth=1000,
                 phrase_stop=None, phrase_common=None, sparse_blocks=False, metric="cosine"):
        if mode not in ("hybrid", "dense", "sparse"):
            raise ValueError("mode must be 'hybrid', 'dense' or 'sparse'")
        # dedup=True: texts that repeat (boilerplate, empty fields) are kept once on the dense side (kci_vec_set_dedup).
        # device: where the built-in models run (None = CPU; "auto" / "cuda" / "mps": see _device, not tried by the author).
        if isinstance(sparse, str):
            if sparse != "bm25": raise ValueError("sparse= as a word can only be 'bm25'")
            sparse = CharBM25()
        if isinstance(dense, str):
            if dense != "vectors": raise ValueError("dense= as a word can only be 'vectors'")
            dense = Vectors()
        if metric not in ("cosine", "l2", "ip"): raise ValueError("metric must be 'cosine', 'l2' or 'ip'")
        if metric != "cosine" and not (isinstance(dense, Vectors) and mode != "sparse"):
            raise ValueError("metric= is for an index of your own vectors (dense='vectors'); the language models are compared by cosine")
        self.metric = metric
        self.dedup, self.device = bool(dedup), device
        self.sparse_blocks = bool(sparse_blocks)
        # in which the question's own words stand as written come first (_phrase_order). Needs the texts (keep_text).
        self.phrase, self.phrase_depth = bool(phrase), int(phrase_depth)
        # phrase_common = a share 0..1: a word whose character pairs all occur in more than this share of the texts is
        # left out (counted from CharBM25's own counts, so only with sparse="bm25").
        self.phrase_stop = set(unicodedata.normalize("NFKC", w).lower() for w in (phrase_stop or []))
        self.phrase_common = None if phrase_common is None else float(phrase_common)
        if lang not in PRESETS and (dense is None or sparse is None) and not (mode == "dense" and dense) and not (mode == "sparse" and sparse):
            raise ValueError(f"lang must be one of {sorted(PRESETS)} (or pass your own dense= and sparse= functions)")
        self.lang, self.mode, self.keep_text, self.verbose = lang, mode, keep_text, verbose
        self._preset = PRESETS.get(lang, {})
        self._dense_fn, self._sparse_fn, self._sparse_dim = dense, sparse, sparse_dim
        if sparse is not None and sparse_dim is None and not hasattr(sparse, "dim"):
            raise ValueError("with your own sparse= function give sparse_dim= (the size of its vocabulary)")
        self.w_dense = float(w_dense if w_dense is not None else self._preset.get("w_dense", 0.4))
        if not 0.0 <= self.w_dense <= 1.0:
            raise ValueError("w_dense must be between 0 and 1")
        self.chunk = int(chunk if chunk is not None else self._preset.get("chunk", 0)); self.overlap = overlap
        # of 1000 characters. So the dense side has its own, longer part size. With chunk= given and dense_chunk= not,
        self.dense_chunk = int(dense_chunk if dense_chunk is not None else (self._preset.get("dense_chunk", self.chunk) if chunk is None else self.chunk))
        if self.chunk < 0 or self.dense_chunk < 0 or (overlap is not None and int(overlap) < 0): raise ValueError("chunk, dense_chunk and overlap must be >= 0")
        self._side = {}; self._nside = {"d": 0, "s": 0}              # row -> "b" both sides, "d" dense only, "s" sparse only; rows per side
        self.vec = None; self.sps = None
        self._forgot = np.zeros(0, dtype=np.uint64)              # rows forget() has taken out already (known since the index was made or loaded)
        self.texts = {}; self._ids = set(); self._next = 0
        self._name = {}; self._num = {}                          # number -> string id, string id -> number
        self.fields = {}; self._fcount = Counter()
        self._post = {}; self._wcache = {}; self._sorted = {}     # _sorted: field -> its values in order, for ranges
        self._rows = {}; self._doc_rows = {}; self._row_next = 0        # row -> (text id, start, end); text id -> rows
        self._built = False; self._blocks = False; self._added_since = 0

    # ---- the two models, loaded when first needed
    def _dense(self):
        if self._dense_fn is None:
            p = self._preset; self._say(f"loading the dense model {p['dense']} ...")
            self._dense_fn = HFDense(p["dense"], p["q_prefix"], p["d_prefix"], device=self.device)
        return self._dense_fn

    def _sparse(self):
        if self._sparse_fn is None:
            p = self._preset; self._say(f"loading the sparse model {p['sparse']} ...")
            self._sparse_fn = HFSplade(p["sparse"], zero_special=p.get("zero_special", False), device=self.device)
        if self._sparse_dim is None:
            self._sparse_dim = int(self._sparse_fn.dim)
        return self._sparse_fn

    def _say(self, s):
        if self.verbose:
            print(s, file=sys.stderr, flush=True)

    def __len__(self): return len(self._ids)

    # ---- adding
    def add(self, texts=None, ids=None, batch=256, fields=None, replace=False, vectors=None):
        """Add texts (a list of strings, or one string). ids: your own whole numbers (>= 0), one per text; without them
        the texts are numbered 0, 1, 2, ... in the order they come. Returns the ids. Can be called again at any time,
        also after searching. An id that is already in the index is refused (delete it first, or pass replace=True).
        ids may also be strings: ids=["V27N04-02", "notes/a.txt"]. Then every id of this index is a string, in add(),
        delete(), filter= and in the answers alike.
        fields: one dict per text (None for a text without), what you know about the text besides its words:
        {"genre": "scifi", "year": 2004, "tags": ["a", "b"]}. Values: strings, numbers, True / False, or a list of
        those. search(where=) asks by them, a hit carries them as hit.fields, set_fields() changes them.
        replace: True = an id that is already in the index is replaced by the new text (and its new fields; the old
        fields go with the old text).
        vectors: for an index made with dense="vectors", one vector per text, [len(texts), dim], compared by cosine
        (or as metric= of TextIndex says: "l2" the squared distance, smaller = nearer; "ip" the inner product).
        A text is not cut into parts on that side (its vector stands for all of it). texts may be left out: then
        the index holds vectors, ids and fields only."""
        own = isinstance(self._dense_fn, Vectors) and self.mode != "sparse"
        if vectors is not None:
            if not own: raise ValueError("add: vectors= is for an index made with dense='vectors'")
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            if vectors.ndim == 1 and (isinstance(texts, str) or (texts is None and self.vec is not None and vectors.size == self.vec.dim)): vectors = vectors[None, :]
            if vectors.ndim != 2 or vectors.shape[1] == 0: raise ValueError("add: vectors must be a table, one row per text")
            if not np.isfinite(vectors).all(): raise ValueError("add: a vector holds NaN or an infinite number")
            if self.vec is not None and vectors.shape[1] != self.vec.dim: raise ValueError(f"add: the vectors have {vectors.shape[1]} numbers, those in the index {self.vec.dim}")
            if texts is None: texts = [""] * len(vectors)
        elif own:
            raise ValueError("add: this index holds vectors of your own: give vectors= (one per text)")
        if texts is None: raise TypeError("add: give the texts")
        if isinstance(texts, str): texts = [texts]
        texts = list(texts)
        if vectors is not None and len(vectors) != len(texts): raise ValueError("add: one vector per text")
        if any(not isinstance(t, str) for t in texts):
            raise TypeError("add: every text must be a string")
        names = None
        if ids is not None and not isinstance(ids, str):
            ids = list(ids)
            if any(isinstance(i, str) for i in ids): names = ids
        if names is not None:
            if not all(isinstance(i, str) and i for i in names): raise ValueError("add: ids must be all strings (not empty) or all whole numbers")
            if self._ids and not self._name: raise ValueError("add: this index numbers its texts; its ids must be whole numbers, not strings")
            if len(names) != len(texts): raise ValueError("add: one id per text")
            if len(set(names)) != len(names): raise ValueError("add: the same id is given twice")
            ids, nxt = [], self._next
            for nm in names:
                d = self._num.get(nm)
                if d is None: d = nxt; nxt += 1
                ids.append(d)
        elif self._name:
            raise ValueError("add: the ids of this index are strings; give ids=[...] with one string per text")
        elif ids is None:
            ids = list(range(self._next, self._next + len(texts)))
        else:
            if isinstance(ids, str): raise ValueError("add: ids must be a list with one id per text")
            ids = [_id1(i, "TextIndex add") for i in ids]
            if len(ids) != len(texts): raise ValueError("add: one id per text")
            if any(i < 0 for i in ids) or len(set(ids)) != len(ids): raise ValueError("add: ids must be distinct whole numbers >= 0")
        if fields is not None:
            fields = [fields] if isinstance(fields, dict) else list(fields)
            if len(fields) != len(texts): raise ValueError("add: one dict of fields per text (None for a text without)")
            for j, rec in enumerate(fields):
                if rec is not None: _wh.check_fields(rec, f"add (text {j})")
        clash = [i for i in ids if i in self._ids]
        swap = clash if replace else []
        if replace: clash = []
        if clash:
            raise ValueError(f"add: id {self._name.get(clash[0], clash[0])!r} is already in the index" + (f" (and {len(clash) - 1} more)" if len(clash) > 1 else "") + "; add(..., replace=True) replaces it")
        flat = []                                               # (row, text id, start, end, the part, side)
        two = self.mode == "hybrid" and self.dense_chunk != self.chunk
        for d, tx in zip(ids, texts):
            if own:                                             # one vector stands for the whole text
                dn = [(0, len(tx))]; sp = dn if self.mode == "dense" else split_text(tx, self.chunk, self.overlap)
            else:
                sp = split_text(tx, self.dense_chunk if self.mode == "dense" else self.chunk, self.overlap)
                dn = split_text(tx, self.dense_chunk, self.overlap) if two else sp
            parts = [(a, e, "b") for a, e in sp] if dn == sp else [(a, e, "d") for a, e in dn] + [(a, e, "s") for a, e in sp]
            for a, e, side in parts:
                flat.append((self._row_next + len(flat), d, a, e, tx if (a, e) == (0, len(tx)) else tx[a:e], side))
        whole = dict(zip(ids, texts)); t0 = time.time()
        fwhole = dict(zip(ids, fields)) if fields is not None else {}
        named = dict(zip(ids, names)) if names is not None else {}
        if ids: self._next = max(self._next, max(ids) + 1)
        if flat: self._row_next = max(self._row_next, flat[-1][0] + 1)
        def read(fb):                                           # the models read one batch; nothing in the index changes here
            fd = [f for f in fb if f[5] != "s"] if self.mode != "sparse" else []
            fs = [f for f in fb if f[5] != "d"] if self.mode != "dense" else []
            dv = rows = None
            if fd:
                dv = np.ascontiguousarray(self._dense()([f[4] for f in fd], False), dtype=np.float32)
                if dv.ndim != 2 or len(dv) != len(fd): raise ValueError("the dense function must return one row per text")
            if fs:
                rows = self._sparse()([f[4] for f in fs], False)
                if len(rows) != len(fs): raise ValueError("the sparse function must return one (indices, values) per text")
            return fd, dv, fs, rows
        ahead = None
        if own:
            t = self._dense_fn._t; t.rows, t.at = vectors, 0
            try: ahead = [read(flat[b:b + batch]) for b in range(0, len(flat), batch)]
            finally: t.rows = None
            for i in swap: self._delete(i)
        elif swap:
            ahead = [read(flat[b:b + batch]) for b in range(0, len(flat), batch)]
            for i in swap: self._delete(i)
        for bn, b in enumerate(range(0, len(flat), batch)):
            fb = flat[b:b + batch]
            fd, dv, fs, rows = ahead[bn] if ahead is not None else read(fb)
            if fd:
                ib = [f[0] for f in fd]
                if self.vec is None: self.vec = KciVec(dv.shape[1], M=16, efc=200, rerank=200, dedup=self.dedup, metric=self.metric)
                if self._built:
                    for i, v in zip(ib, dv): self.vec.insert(i, v)
                else:
                    self.vec.add_many(ib, dv)
            if fs:
                ib = [f[0] for f in fs]
                if self.sps is None: self.sps = KciSparse(self._sparse_dim)
                for i, (ix, val) in zip(ib, rows):
                    if len(ix) == 0: continue                       # nothing to match on: the dense side still has it
                    (self.sps.insert if self._built else self.sps.add)(i, ix, val)
            for r, d, a, e, _, side in fb:
                self._rows[r] = (d, a, e); self._doc_rows.setdefault(d, []).append(r); self._row_next = max(self._row_next, r + 1)
                self._side[r] = side
                if side != "s": self._nside["d"] += 1
                if side != "d": self._nside["s"] += 1
                if d not in self._ids:
                    self._ids.add(d)
                    if named: self._name[d] = named[d]; self._num[named[d]] = d
                    if self.keep_text: self.texts[d] = whole[d]
                    if fwhole.get(d): self._put_fields(d, fwhole[d])
            if len(flat) > batch:
                done = b + len(fb); el = time.time() - t0
                self._say(f"  added {done} / {len(flat)}" + (" parts" if len(flat) > len(texts) else "") + f"  ({el:.0f} s, about {(len(flat) - done) * el / done:.0f} s to go)")
        if ids: self._next = max(self._next, max(ids) + 1)
        self._wcache.clear()
        self._added_since += len(ids)
        return names if names is not None else ids

    # ---- ids as the caller writes them (strings, when the index uses them) and the numbers inside
    def _inner(self, id, what):
        """a caller's id -> the number inside, None for a string id nobody has"""
        if self._name or (isinstance(id, str) and not self._ids):
            if not isinstance(id, str): raise ValueError(f"{what}: the ids of this index are strings, not {id!r}")
            return self._num.get(id)
        return _id1(id, what)

    def _inner_filter(self, filter):
        if filter is None or not self._name: return filter
        name = self._name
        if callable(filter): return lambda d: filter(name[d])
        if isinstance(filter, str): raise ValueError("TextIndex filter: give a list of ids (or a function), not one string")
        out = []
        for x in filter:
            if not isinstance(x, str): raise ValueError(f"TextIndex filter: the ids of this index are strings, not {x!r}")
            if x in self._num: out.append(self._num[x])
        return out

    def ids(self):
        """The ids of all texts, as you gave them."""
        return [self._name[d] for d in sorted(self._ids)] if self._name else sorted(self._ids)

    def get(self, id):
        """One text by its id: (text, fields). text is None when the index does not keep texts (keep_text=False); fields
        is {} when it has none. KeyError when no text has the id."""
        d = self._inner(id, "TextIndex get")
        if d is None or d not in self._ids: raise KeyError(f"get: no text has the id {id!r}")
        return self.texts.get(d), dict(self.fields.get(d, {}))

    def _put_fields(self, d, rec):
        self._wcache.clear(); self._sorted.clear()
        old = self.fields.pop(d, None)
        if old:
            self._fcount.subtract(old.keys())
            for f, x in old.items():
                for y in (x if isinstance(x, (list, tuple)) else (x,)):
                    if y is not None:
                        ps = self._post.get(_wh.value_key(f, y))
                        if ps is not None:
                            ps.discard(d)
                            if not ps: del self._post[_wh.value_key(f, y)]
        if rec:
            self.fields[d] = dict(rec); self._fcount.update(rec.keys())
            for f, x in rec.items():
                for y in (x if isinstance(x, (list, tuple)) else (x,)):
                    if y is not None: self._post.setdefault(_wh.value_key(f, y), set()).add(d)

    def set_fields(self, id, fields):
        """Replace the fields of one text (None or {} takes them away). The text itself is not touched and nothing is
        built again."""
        shown = id; id = self._inner(id, "TextIndex set_fields")
        if id is None or id not in self._ids: raise KeyError(f"set_fields: no text has the id {shown!r}")
        if fields: _wh.check_fields(fields, "set_fields")
        self._put_fields(id, fields)

    def _in_range(self, f, b):
        """the ids whose field f lies within the bounds b, from the field's values kept in order; None when the field
        holds lists or values of more than one kind (then every record is read)"""
        ent = self._sorted.get(f)
        if ent is None:
            ds = []; xs = []; kind = None
            for d, rec in self.fields.items():
                x = rec.get(f)
                if x is None: continue
                k = _wh._kind(x)
                if k not in ("n", "s") or (kind is not None and k != kind): ent = False; break
                kind = k; ds.append(d); xs.append(x)
            if ent is None:
                try:
                    if kind == "n" and any(isinstance(x, int) and not -(1 << 53) <= x <= (1 << 53) for x in xs): raise OverflowError   # a float would round them
                    va = np.array(xs, dtype=np.float64 if kind == "n" else str) if xs else np.zeros(0)
                    o = np.argsort(va, kind="stable"); ent = (kind, va[o], np.array(ds, dtype=np.uint64)[o])
                except (OverflowError, ValueError, TypeError):
                    ent = False                                 # whole numbers too large for a float: read every record
            self._sorted[f] = ent
        if ent is False: return None
        kind, va, da = ent
        if _wh._kind(next(iter(b.values()))) != kind or not len(va): return np.zeros(0, dtype=np.uint64)
        lo, hi = 0, len(va)
        for op, x in b.items():
            if kind == "n":
                if isinstance(x, int) and not -(1 << 53) <= x <= (1 << 53): return None
                x = float(x)
                if x != x: return np.zeros(0, dtype=np.uint64)
            if op == "$gt": lo = max(lo, int(np.searchsorted(va, x, side="right")))
            elif op == "$gte": lo = max(lo, int(np.searchsorted(va, x, side="left")))
            elif op == "$lt": hi = min(hi, int(np.searchsorted(va, x, side="left")))
            else: hi = min(hi, int(np.searchsorted(va, x, side="right")))
        return da[lo:hi] if lo < hi else np.zeros(0, dtype=np.uint64)

    def _where(self, filter, where):
        """where (a condition on the fields, see kci_vec.where) and filter together -> the ids that pass both"""
        ok = _wh._compile(where, names := set())
        _wh.unknown(names, {f for f, c in self._fcount.items() if c > 0})
        try: ck = json.dumps(where, sort_keys=True)
        except (TypeError, ValueError): ck = None                  # a set in $in, mixed keys: not remembered
        keep = self._wcache.get(ck) if ck is not None else None
        if keep is None:
            cands = None
            for f, vals in _wh.eq_terms(where):                    # the fields pinned to a value: only who has it is read
                got = set()
                for x in vals: got.update(self._post.get(_wh.value_key(f, x), ()))
                cands = got if cands is None else cands & got
            for f, b in (_wh.range_terms(where) if cands is None or len(cands) > 4096 else ()):   # bounded fields: only who lies within
                got = self._in_range(f, b)
                if got is not None:
                    got = set(got.tolist()); cands = got if cands is None else cands & got
            if cands is not None:
                keep = [d for d in cands if ok(self.fields[d])]
            else:
                keep = [d for d, rec in self.fields.items() if ok(rec)]
                if len(self.fields) < len(self._ids) and ok({}): keep += [d for d in self._ids if d not in self.fields]
            if ck is not None:
                if len(self._wcache) >= 64: self._wcache.clear()
                self._wcache[ck] = keep
        if filter is not None:
            if callable(filter): keep = [d for d in keep if filter(d)]
            else:
                allowed = set(_filter_ids(filter, "TextIndex filter").tolist()); keep = [d for d in keep if d in allowed]
        return np.array(keep, dtype=np.uint64)

    def delete(self, id):
        """Remove one text. Returns True when it was there."""
        if self._name or isinstance(id, str):
            id = self._inner(id, "TextIndex delete")
            return False if id is None else self._delete(id)
        return self._delete(_id1(id, "TextIndex delete"))

    def _delete(self, id):
        if id not in self._ids: return False
        if not self._built: self.build()
        for r in self._doc_rows.pop(id, []):
            side = self._side.pop(r, "b")
            if self.vec is not None and side != "s":
                if not self.vec.delete(r): raise RuntimeError(f"delete: the dense index did not take row {r} of text {id}")
                self._nside["d"] -= 1
            if self.sps is not None and side != "d":
                self.sps.delete(r)                              # False for a part that had no words to index: nothing to remove
                self._nside["s"] -= 1
            self._rows.pop(r, None)
        self._ids.discard(id); self.texts.pop(id, None); self._put_fields(id, None)
        nm = self._name.pop(id, None)
        if nm is not None: self._num.pop(nm, None)
        return True

    def forget(self, ids=()):
        """Remove texts for good: one id or a list. Returns how many were there. delete() takes the text away and only
        marks its vector and the weights of its words: they stay in memory and in the folder a later save() writes.
        After forget() and save() the folder holds neither, and the word counts of sparse="bm25" are taken back too
        (not with keep_text=False: there is no text to count). Everything deleted earlier goes with it, so forget()
        without ids cleans up after delete(). The word side is built again, so hand many ids over at once."""
        if isinstance(ids, (str, int, np.integer)): ids = [ids]
        ids = list(dict.fromkeys(self._inner(i, "TextIndex forget") for i in ids))
        ids = [i for i in ids if i in self._ids]
        if not self._row_next: return 0
        if not self._built and self._ids: self.build()
        fn = self._sparse_fn if self.sps is not None and self.keep_text and hasattr(self._sparse_fn, "recount") else None
        part = lambda r: self.texts[self._rows[r][0]][self._rows[r][1]:self._rows[r][2]]
        gone = np.setdiff1d(np.arange(self._row_next, dtype=np.uint64), np.fromiter(self._rows, dtype=np.uint64, count=len(self._rows)))
        gone = np.setdiff1d(gone, self._forgot)                 # rows deleted earlier and still marked in the two indexes
        if fn is not None and not len(gone): fn.uncount([part(r) for i in ids for r in self._doc_rows.get(i, ()) if self._side.get(r, "b") != "d"])
        rows = [r for i in ids for r in self._doc_rows.get(i, ())]
        for i in ids: self._delete(i)
        if fn is not None and len(gone): fn.recount([part(r) for r in self._rows if self._side.get(r, "b") != "d"])
        rows = np.concatenate([gone, np.array(rows, dtype=np.uint64)])
        self._forgot = np.union1d(self._forgot, rows)
        if not self._rows:                                      # nothing is left: as a new index, ready for add()
            for x in (self.vec, self.sps):
                if x is not None: x.close()
            self.vec = self.sps = None; self._built = self._blocks = False; self._added_since = 0
            return len(ids)
        if self.vec is not None and len(rows): self.vec.forget(rows)
        if self.sps is not None and len(rows):
            self.sps.build()
            if self._blocks: self.sps.build_blocks(); self.sps.build_neighbours(20)
        return len(ids)

    def build(self):
        """Make the indexes searchable. search() calls this by itself the first time; call it yourself to choose when
        the waiting happens (a second or two per 10,000 texts)."""
        if not self._ids: return
        big = len(self._rows) >= 20000; t0 = time.time()
        if big: self._say(f"building the index for {len(self._ids)} texts ({len(self._rows)} parts) ...")
        if self.vec is not None: self.vec.build(graph=self.dedup or not hasattr(self.vec.lib, "kci_vec_build_exact"))
        if self.sps is not None:
            self.sps.build()
            if self.sparse_blocks and len(self._ids) >= BLOCKS_FROM:
                self.sps.build_blocks(); self.sps.build_neighbours(20); self._blocks = True
        self._built = True; self._added_since = 0
        if big: self._say(f"  built in {time.time() - t0:.0f} s (call build() after adding to choose when this wait happens)")

    # ---- searching
    def _row_filter(self, filter):
        if filter is None: return None
        rows = self._rows
        if callable(filter): return lambda r: bool(filter(rows[r][0]))
        return [r for d in _filter_ids(filter, "TextIndex filter").tolist() for r in self._doc_rows.get(d, ())]

    def _texts_of(self, lst, depth):
        """a list of parts, best first -> (the list of texts, each once at its best part; text id -> that part)"""
        out, part = [], {}
        for r, s in lst:
            if r not in self._rows: continue
            d = self._rows[r][0]
            if d not in part:
                part[d] = r
                if len(out) < depth: out.append((d, s))
        return out, part

    def _deepen(self, fetch, first, total, depth):
        """fetch(g) -> the best g parts. Asks again, 4 times deeper each time, until those parts cover depth different
        texts or every part has been seen."""
        g = max(int(first), 1); total = max(int(total), g)
        while True:
            lst = fetch(g)
            if len(lst) < g or g >= total: return lst
            seen = set()
            for r, _ in lst:
                t = self._rows.get(r)
                if t is not None: seen.add(t[0])
                if len(seen) >= depth: return lst
            g = min(g * 4, total)

    def _lists(self, query, depth, filter=None):
        """the two result lists as texts: (dense list, sparse list, dense parts, sparse parts); None = side not used"""
        dl = sl = None; dp = sp = {}
        getd = depth * 2 if self._nside["d"] > len(self._ids) else depth    # some texts are in parts on that side: look deeper
        gets = depth * 2 if self._nside["s"] > len(self._ids) else depth
        filter = self._row_filter(filter)
        if filter is not None and not callable(filter) and len(filter) == 0:
            return ([] if self.mode != "sparse" and self.vec is not None else None), ([] if self.mode != "dense" and self.sps is not None else None), {}, {}
        if self.mode != "sparse" and self.vec is not None:
            qv = np.ascontiguousarray(self._dense()([query], True), dtype=np.float32)[0]
            ex = getattr(self.vec, "_small_exact", None)
            ef = None if (ex is not None and ex()) else max(200, getd, self.vec.default_ef() if hasattr(self.vec, 'default_ef') else 0)
            dl, dp = self._texts_of(self._deepen(lambda g: self.vec.search(qv, k=g, ef=None if ef is None else max(ef, g), filter=filter),
                                                 getd, self._nside["d"], depth), depth)
        if self.mode != "dense" and self.sps is not None:
            ix, val = self._sparse()([query], True)[0]
            use_phrase = self.phrase and self.keep_text and bool(self.texts)
            if use_phrase: gets = max(gets, self.phrase_depth)
            if len(ix) == 0: sl = []
            elif self._blocks and self.sparse_blocks: sl = self._deepen(lambda g: self.sps.search_blocks(ix, val, k=g, query_terms=8, heap_factor=1.15, neighbours=20, filter=filter), gets, self._nside["s"], depth)
            else: sl = self._deepen(lambda g: self.sps.search(ix, val, k=g, filter=filter), gets, self._nside["s"], depth)
            if use_phrase and sl: sl = self._phrase_order(query, sl)
            sl, sp = self._texts_of(sl, depth)
        return dl, sl, dp, sp

    def _phrase_order(self, query, lst):
        """the word side's parts, those first in which the question's words stand as written. A word = a run of kanji, of
        katakana, or of Latin letters / digits, 2 characters or longer. A part's phrase score = the sum, over the
        question's words it contains verbatim, of log(1 + parts looked at / (1 + parts that contain the word)): a word
        few parts contain counts more. Words in phrase_stop, and with phrase_common the words that are common in the
        whole index, are not counted at all. Order: phrase score, then the BM25 score. The scores given on are phrase
        score + BM25 / (largest BM25 + 1), so that the merge with the dense side keeps this order. Why: character-pair
        BM25 ranks by pairs, and a part can collect many of a question's pairs without holding any of its words."""
        terms = sorted(set(m.group(0).lower() for m in _TERMS.finditer(unicodedata.normalize("NFKC", query))) - self.phrase_stop)
        fn = self._sparse_fn
        if self.phrase_common is not None and isinstance(fn, CharBM25) and fn.n:
            terms = [tm for tm in terms if min((int(fn.df[s]) for s in fn._slots(tm)), default=0) <= self.phrase_common * fn.n]
        if not terms: return lst
        parts = []
        for r, s in lst:
            d, a, e = self._rows[r]; tx = self.texts.get(d)
            parts.append(unicodedata.normalize("NFKC", tx[a:e]).lower() if tx is not None else "")
        has = [[tm in px for px in parts] for tm in terms]
        n = len(lst); w = [math.log(1.0 + n / (1.0 + c)) if c else 0.0 for c in (sum(h) for h in has)]
        top = max(s for _, s in lst) + 1.0
        scored = [(sum(w[j] for j in range(len(terms)) if has[j][i]) + lst[i][1] / top, lst[i][0]) for i in range(n)]
        scored.sort(key=lambda x: -x[0])
        return [(r, s) for s, r in scored]

    def _qset(self, vector, what):
        """the question's vector of this call, for an index of your own vectors (None otherwise): -> the Vectors to clear"""
        fn = self._dense_fn; own = isinstance(fn, Vectors) and self.mode != "sparse"
        if vector is None:
            if own: raise ValueError(f"{what}: this index holds vectors of your own: give vector= (the question's vector)")
            return None
        if not own: raise ValueError(f"{what}: vector= is for an index made with dense='vectors'")
        v = np.ascontiguousarray(vector, dtype=np.float32).reshape(-1)
        if not np.isfinite(v).all(): raise ValueError(f"{what}: the vector holds NaN or an infinite number")
        if self.vec is not None and v.size != self.vec.dim: raise ValueError(f"{what}: the vector has {v.size} numbers, those in the index {self.vec.dim}")
        fn._t.q = v
        return fn

    def candidates(self, query, depth_dense=50, depth_sparse=100, filter=None, where=None, vector=None):
        """Everything either side found, unmerged, for a re-ranker of your own: [Cand(id, text, span, dense_rank,
        dense_score, sparse_rank, sparse_score)], the word side's texts first (in its order), then those only the
        dense side found. A side that did not find a text gives None for its rank and score. text / span: the part
        that side matched (the word side's when both did). Nothing is cut off and no weight is applied: which
        candidates are worth keeping is for the re-ranker to say."""
        if not isinstance(query, str): raise TypeError("candidates: the question must be a string")
        if not self._ids: return []
        filter = self._inner_filter(filter)
        if where is not None: filter = self._where(filter, where)
        fn = self._qset(vector, "candidates")
        try: out = self._candidates(query, depth_dense, depth_sparse, filter)
        finally:
            if fn is not None: fn._t.q = None
        return [c._replace(id=self._name[c.id]) for c in out] if self._name else out

    def _candidates(self, query, depth_dense, depth_sparse, filter):
        if not self._built: self.build()
        dl, sl, dp, sp = self._lists(query, max(int(depth_dense), int(depth_sparse), 1), filter)
        dl = (dl or [])[:max(int(depth_dense), 0)]; sl = (sl or [])[:max(int(depth_sparse), 0)]
        dpos = {i: (r + 1, s) for r, (i, s) in enumerate(dl)}; spos = {i: (r + 1, s) for r, (i, s) in enumerate(sl)}
        out = []
        for i in [i for i, _ in sl] + [i for i, _ in dl if i not in spos]:
            row = sp[i] if i in spos else dp[i]
            _, a, e = self._rows[row]; tx = self.texts.get(i)
            if e is None: e = len(tx) if tx is not None else None
            dr, ds = dpos.get(i, (None, None)); sr, ss = spos.get(i, (None, None))
            out.append(Cand(i, None if tx is None else tx[a:e], (a, e), dr, ds, sr, ss))
        return out

    def _hit(self, d, score, dr, sr, dp, sp):
        r = dp[d] if dr is not None and (sr is None or dr <= sr) else sp[d]     # the part from the side that ranks it higher
        _, a, e = self._rows[r]; tx = self.texts.get(d)
        if e is None: e = len(tx) if tx is not None else None
        return Hit(d, score, None if tx is None else tx[a:e], dr, sr, (a, e))

    def search(self, query=None, k=5, depth=100, filter=None, rerank=None, depth_dense=50, depth_sparse=100, select=None, select_from=18, where=None, vector=None):
        """The k best texts for a question: [Hit(id, score, text, dense_rank, sparse_rank, span)], best first.
        filter: the ids that may be answered (a set / list / array), or a function id -> True / False.
        where: a condition on the fields given with add(fields=): {"genre": "scifi"}, {"year": {"$gte": 2000, "$lt": 2010}},
        {"$or": [{"tags": "a"}, {"owner": {"$in": ["x", "y"]}}]} (all of it in kci_vec.where). Only texts that pass are
        answered. A field name that no text has raises ValueError (a mistyped name would otherwise answer nothing).
        With filter too, a text must pass both. Every hit carries its fields as hit.fields.
        rerank: a function (question, [texts]) -> one score per text, larger = better (a cross-encoder of your own).
        select: a function (question, [texts]) -> positions; it is shown the best select_from texts (after rerank, or
        of the merged order), the ones it names go first in its order, the rest follow as they were. Positions out of
        range or named twice are ignored.
        vector: for an index made with dense="vectors", the question's vector. With mode="dense" the question itself
        may be left out: search(vector=v)."""
        if query is None and vector is not None and self.mode == "dense": query = ""
        if not isinstance(query, str): raise TypeError("search: the question must be a string")
        filter = self._inner_filter(filter)
        if where is not None and self._ids: filter = self._where(filter, where)
        fn = self._qset(vector, "search")
        try: hits = self._search(query, k, depth, filter, rerank, depth_dense, depth_sparse, select, select_from)
        finally:
            if fn is not None: fn._t.q = None
        nothing = {}
        if self._name:                                       # the answers carry the ids as the caller gave them
            out = []
            for h in hits:
                g = h._replace(id=self._name[h.id]); g.fields = self.fields.get(h.id, nothing); out.append(g)
            return out
        for h in hits: h.fields = self.fields.get(h.id, nothing)
        return hits

    def search_within(self, query=None, score=None, filter=None, where=None, vector=None, limit=None, band=0.1, min_score=None):
        """Every text whose best part is at least as near to the question as `score` (the meaning side's score: cosine
        for the built-in models), best first, none missed; each text once, at its best part. No k to choose: len() of
        the answer is how many texts are that alike ("how many past cases were like this one"). filter, where, vector:
        as in search(). limit: at most this many texts (None = all). hit.score is the meaning side's score, also in a
        hybrid index (the word side is not used here). Which score marks "alike" depends on the model and the texts:
        look at the scores of a few pairs you know first, or let choose_line() do it. score must be given no line fits
        every data."""
        if self.mode == "sparse":
            raise RuntimeError("search_within: needs the meaning side (mode='dense' or 'hybrid')")
        if score is None:
            raise ValueError("search_within: give the line as score= (or score=\"auto\"): which score means alike depends on "
                             "the model and the texts. choose_line() finds one from a few pairs you label")
        if min_score is not None:
            min_score = float(min_score)
            if not np.isfinite(min_score): raise ValueError("search_within: min_score must be a finite number")
            if not isinstance(score, str): raise ValueError('search_within: min_score is for score="auto" (else give the line as score)')
        auto = isinstance(score, str); band = _band(band)
        if auto and score != "auto": raise ValueError('search_within: score is a number or "auto"')
        if score is None or isinstance(score, bool): raise TypeError('search_within: score is a number or "auto"')
        if query is None and vector is not None: query = ""
        if not isinstance(query, str): raise TypeError("search_within: the question must be a string")
        if limit is not None and int(limit) < 1: raise ValueError("search_within: limit must be 1 or more (None = all)")
        filter = self._inner_filter(filter)
        if where is not None and self._ids: filter = self._where(filter, where)
        if not self._ids: return []
        if not self._built: self.build()
        if self.vec is None: return []
        fn = self._qset(vector, "search_within")
        try:
            rf = self._row_filter(filter)
            if rf is not None and not callable(rf) and len(rf) == 0: return []
            qv = np.ascontiguousarray(self._dense()([query], True), dtype=np.float32)[0]
            if auto:
                th = self.vec.exact_threads or 0
                n = int(self.vec.count)
                parts = self.vec.search_exact(qv, k=min(n, 64), threads=th, filter=rf)
                if not parts or (min_score is not None and parts[0][1] < min_score): return []
                line = parts[0][1] - float(band)
                parts = self.vec._grow(qv, lambda x: x >= line, rf, n, th, parts)
                m = len(self._texts_of([p for p in parts if p[1] >= line], len(parts) + 1)[0])
                if len(self._texts_of(parts, len(parts) + 1)[0]) <= m and len(parts) < n:   # the band's texts and one more
                    parts = self._deepen(lambda g: self.vec.search_exact(qv, k=g, threads=th, filter=rf), len(parts) + 1, self._nside["d"], m + 1)
            else:
                parts = self.vec.search_within(qv, score, filter=rf)
        finally:
            if fn is not None: fn._t.q = None
        lst, dp = self._texts_of(parts, len(parts) + 1)
        if auto:
            lst = lst[:min(m, _gap_cut([s for _, s in lst[:m + 1]]) if len(lst) > m else m)]
            if min_score is not None: lst = [x for x in lst if x[1] >= min_score]
        if limit is not None: lst = lst[:int(limit)]
        hits = [self._hit(d, s, r + 1, None, dp, {}) for r, (d, s) in enumerate(lst)]
        nothing = {}
        out = []
        for h in hits:
            g = h._replace(id=self._name[h.id]) if self._name else h
            g.fields = self.fields.get(h.id, nothing); out.append(g)
        return out

    def choose_line(self, alike, unlike):
        """The score for search_within() that best parts your own examples. alike: pairs (question, id) whose text you
        call alike to the question; unlike: pairs that are not. A question is a string (or, in an index of your own
        vectors, the question's vector). Each pair is scored as search_within() would score that text (its best part,
        the meaning side). Returns (line, right, total): the line half way between the scores it separates, and how
        many of your pairs fall on the right side of it. Give ordinary examples, as they come, not only the hardest:
        on Quora's duplicate questions, 2 alike and 2 unlike pairs from each of 5 - 20 questions taken at random gave
        a line that found 0.92 of the alike texts (0.68 - 0.74 of what it returned right), about as good as
        score="auto"; the hardest pair of each kind only gave a line so high that it found 0.20 - 0.64 of them."""
        if self.mode == "sparse": raise RuntimeError("choose_line: needs the meaning side (mode='dense' or 'hybrid')")
        alike, unlike = list(alike), list(unlike)
        if not alike or not unlike: raise ValueError("choose_line: give at least one alike and one unlike pair")
        if not self._built: self.build()
        def one(q, tid):
            d = self._num.get(tid) if self._name else (int(tid) if isinstance(tid, (int, np.integer)) else None)
            rows = self._doc_rows.get(d) if d is not None else None
            if not rows: raise KeyError(f"choose_line: no text {tid!r}")
            if isinstance(q, str):
                if isinstance(self._dense_fn, Vectors): raise ValueError("choose_line: this index holds vectors of your own: give the question's vector")
                qv = np.ascontiguousarray(self._dense()([q], True), dtype=np.float32)[0]
            else:
                qv = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
            return self.vec.search_exact(qv, k=1, filter=list(rows))[0][1]
        a = sorted((one(q, t) for q, t in alike), reverse=True); u = sorted(one(q, t) for q, t in unlike)
        cands = sorted(set(a + u))
        best = None
        for i, c in enumerate(cands):                         # a line just above each score, and below the lowest
            line = (c + cands[i + 1]) / 2 if i + 1 < len(cands) else c + 1e-6
            for ln in ((cands[0] - 1e-6) if i == 0 else None, line):
                if ln is None: continue
                right = sum(x >= ln for x in a) + sum(x < ln for x in u)
                if best is None or right > best[1]: best = (float(ln), right)
        return best[0], best[1], len(a) + len(u)

    def _search(self, query, k=5, depth=100, filter=None, rerank=None, depth_dense=50, depth_sparse=100, select=None, select_from=18):
        """search() without where= and hit.fields; ids and filter are the numbers inside."""
        if not isinstance(query, str): raise TypeError("search: the question must be a string")
        k = _k1(k, "TextIndex search")
        if not self._ids: return []
        if not self._built: self.build()
        if rerank is not None:
            if not self.keep_text: raise RuntimeError("search: rerank= needs the texts (keep_text=True)")
            cs = self._candidates(query, depth_dense, depth_sparse, filter)
            if not cs: return []
            sc = [float(x) for x in rerank(query, [c.text for c in cs])]
            if len(sc) != len(cs): raise ValueError("the rerank function must return one score per text")
            order = sorted(range(len(cs)), key=lambda j: -sc[j])
            hits = [Hit(cs[j].id, sc[j], cs[j].text, cs[j].dense_rank, cs[j].sparse_rank, cs[j].span) for j in order[:max(int(k), int(select_from)) if select else int(k)]]
            return self._select(query, hits, select, select_from)[:k] if select else hits
        if select is not None:
            if not self.keep_text: raise RuntimeError("search: select= needs the texts (keep_text=True)")
            hits = self._search(query, k=max(int(k), int(select_from)), depth=depth, filter=filter)
            return self._select(query, hits, select, select_from)[:k]
        depth = max(int(depth), int(k))
        dl, sl, dp, sp = self._lists(query, depth, filter)
        if dl is None or sl is None:
            one = dl if sl is None else sl
            return [self._hit(i, s, r + 1 if sl is None else None, r + 1 if dl is None else None, dp, sp) for r, (i, s) in enumerate((one or [])[:k])]
        if self.w_dense >= 1.0:   merged = [(i, s, [r + 1, None]) for r, (i, s) in enumerate(dl[:k])]
        elif self.w_dense <= 0.0: merged = [(i, s, [None, r + 1]) for r, (i, s) in enumerate(sl[:k])]
        else:                     merged = mix([dl, sl], k=k, weights=[self.w_dense, 1.0 - self.w_dense])
        return [self._hit(i, s, r[0], r[1], dp, sp) for i, s, r in merged]

    @staticmethod
    def _select(query, hits, select, select_from):
        shown = hits[:max(int(select_from), 0)]
        if not shown: return hits
        picked, seen = [], set()
        for pos in select(query, [h.text for h in shown]):
            try: pos = int(pos)
            except (TypeError, ValueError): continue
            if 0 <= pos < len(shown) and pos not in seen: seen.add(pos); picked.append(pos)
        return [shown[j] for j in picked] + [h for j, h in enumerate(hits) if j not in seen]

    def tune(self, questions, answers, k=10, depth=100):
        """Check the dense side's weight against questions whose right answers you know, and move it when another weight
        is clearly better for your texts. answers[i]: the ids of the right texts for questions[i] (a set / list, or
        {id: grade}). 50 questions or more; with few, the present weight is kept unless it clearly loses
        (hybrid.choose_weight, prefer=). Look at the table: if one end is far above the other, the weak side's model
        does not suit your texts, and a better model for that side helps more than any weight."""
        if self.mode != "hybrid": raise RuntimeError("tune: only for mode='hybrid'")
        if isinstance(self._dense_fn, Vectors): raise RuntimeError("tune: not for an index of your own vectors (set w_dense yourself)")
        if not self._built: self.build()
        la, lb = [], []
        for q in questions:
            dl, sl, _, _ = self._lists(q, depth); la.append(dl or []); lb.append(sl or [])
        answers = list(answers)
        if self._name:                                       # string ids -> the numbers the two lists carry
            num = self._num
            answers = [({num[x]: g for x, g in a.items() if x in num} if isinstance(a, dict) else {num[x] for x in a if x in num}) for a in answers]
        w, table = choose_weight(la, lb, answers, k=k, method="mix", prefer=round(self.w_dense, 1))
        self.w_dense = float(w)
        return self.w_dense, table

    # ---- saving
    def save(self, path, key=None):
        """Write the index into the folder `path`. key (a passphrase, str or bytes): the two index files and the texts
        are encrypted. Without a key the texts go to texts.json as they are. Returns True when the texts were written
        (False with keep_text=False)."""
        if not self._ids: raise RuntimeError("save: the index is empty")
        kb = key.encode("utf-8") if isinstance(key, str) else key
        if kb is not None and len(kb) == 0: raise ValueError("save: the key is empty (key=None saves without encryption)")
        if not self._built: self.build()
        os.makedirs(path, exist_ok=True)
        if self.vec is not None and not self.vec.save(os.path.join(path, "dense.kvec"), kb): raise RuntimeError("save: writing dense.kvec failed")
        if self.sps is not None: self.sps.save(os.path.join(path, "sparse.kcs"), kb)       # raises when it fails
        sp_state = os.path.join(path, "sparse_state.bin")           # what the sparse function has counted (CharBM25): with the key, encrypted
        if os.path.exists(sp_state): os.remove(sp_state)
        has_state = self._sparse_fn is not None and hasattr(self._sparse_fn, "state")
        if has_state:
            raw_state = self._sparse_fn.state()
            with open(sp_state, "wb") as f: f.write(raw_state if kb is None else seal(raw_state, kb))
        tp, cp = os.path.join(path, "texts.json"), os.path.join(path, "texts.kct")
        with_text = bool(self.keep_text)
        for old in (tp, cp):                                    # never leave an older copy (a plain one least of all)
            if os.path.exists(old): os.remove(old)
        if with_text:
            raw = json.dumps({str(i): t for i, t in self.texts.items()}, ensure_ascii=False).encode("utf-8")
            if kb is None:
                with open(tp, "wb") as f: f.write(raw)
            else:
                with open(cp, "wb") as f: f.write(seal(raw, kb))
        fp, fcp = os.path.join(path, "fields.json"), os.path.join(path, "fields.kct")
        for old in (fp, fcp):
            if os.path.exists(old): os.remove(old)
        if self.fields:
            raw = json.dumps({str(i): f for i, f in self.fields.items()}, ensure_ascii=False).encode("utf-8")
            with open(fp if kb is None else fcp, "wb") as f: f.write(raw if kb is None else seal(raw, kb))
        np_, ncp = os.path.join(path, "names.json"), os.path.join(path, "names.kct")
        for old in (np_, ncp):
            if os.path.exists(old): os.remove(old)
        if self._name:
            raw = json.dumps({str(d): nm for d, nm in self._name.items()}, ensure_ascii=False).encode("utf-8")
            with open(np_ if kb is None else ncp, "wb") as f: f.write(raw if kb is None else seal(raw, kb))
        # format 6: bm25 with a slot for each single character; an older version would look for the words in other slots
        uni = bool(getattr(self._sparse_fn, "uni", False))
        meta = dict(format=6 if uni else 5 if isinstance(self._dense_fn, Vectors) else 4 if self._name else 3, names=bool(self._name), fields=bool(self.fields), lang=self.lang, mode=self.mode, w_dense=self.w_dense, blocks=self._blocks, sparse_blocks=self.sparse_blocks, next=self._next,
                    ids=sorted(self._ids), texts=with_text, encrypted=kb is not None,
                    dense=getattr(self._dense_fn, "name", None) or self._preset.get("dense"),
                    sparse=getattr(self._sparse_fn, "name", None) or self._preset.get("sparse"), sparse_dim=self._sparse_dim, sparse_uni=uni,
                    chunk=self.chunk, dense_chunk=self.dense_chunk, overlap=self.overlap, row_next=self._row_next,
                    sparse_state=has_state, dedup=self.dedup, phrase=self.phrase, phrase_depth=self.phrase_depth,
                    phrase_stop=sorted(self.phrase_stop), phrase_common=self.phrase_common,
                    rows=[[r, d, a, e, self._side.get(r, "b")] for r, (d, a, e) in sorted(self._rows.items())])
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f: json.dump(meta, f)
        return with_text

    @classmethod
    def load(cls, path, key=None, texts=None, dense=None, sparse=None, verbose=True, device=None):
        """Open a saved index. key: the passphrase it was saved with (a wrong one is refused). texts: {id: text} to use
        instead of the saved ones (or when none were saved). dense / sparse: your own functions, when the index was
        made with them."""
        try:
            with open(os.path.join(path, "meta.json"), encoding="utf-8") as f: meta = json.load(f)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"load: {path} is not a saved TextIndex ({e})") from e
        if meta.get("format") not in (1, 2, 3, 4, 5, 6): raise RuntimeError("load: made by a newer version")
        kb = key.encode("utf-8") if isinstance(key, str) else key
        if meta.get("encrypted") and kb is None: raise RuntimeError("load: this index was saved with a key; pass key=")
        if not meta.get("encrypted"): kb = None
        if sparse is None and meta.get("sparse") == CharBM25.name:
            sd = int(meta.get("sparse_dim") or (1 << 18)); uni = bool(meta.get("sparse_uni", False))
            sparse = CharBM25(dim=sd // 2 if uni else sd, uni=uni)
        if dense is None and meta.get("dense") == Vectors.name and meta["mode"] != "sparse": dense = Vectors()
        ix = cls(meta["lang"], mode=meta["mode"], dense=dense, sparse=sparse, sparse_dim=meta.get("sparse_dim"),
                 w_dense=meta["w_dense"], verbose=verbose, chunk=meta.get("chunk", 0), overlap=meta.get("overlap"),
                 dense_chunk=meta.get("dense_chunk", meta.get("chunk", 0)), dedup=bool(meta.get("dedup", False)), device=device,
                 phrase=bool(meta.get("phrase", False)), phrase_depth=int(meta.get("phrase_depth", 1000)),
                 phrase_stop=meta.get("phrase_stop"), phrase_common=meta.get("phrase_common"))
        if meta.get("sparse_state"):
            if not hasattr(ix._sparse_fn, "load_state"): raise RuntimeError("load: this index needs the sparse function it was made with (its counts were saved)")
            try:
                with open(os.path.join(path, "sparse_state.bin"), "rb") as f: raw_state = f.read()
            except OSError as e:
                raise RuntimeError(f"load: sparse_state.bin is missing ({e})") from e
            ix._sparse_fn.load_state(raw_state if kb is None else unseal(raw_state, kb))
        if meta["mode"] != "sparse":
            ix.vec = KciVec.load(os.path.join(path, "dense.kvec"), key=kb, rerank=200)
            ix.metric = ix.vec.metric
        if meta["mode"] != "dense":  ix.sps = KciSparse.load(os.path.join(path, "sparse.kcs"), key=kb)
        ix._ids = set(int(i) for i in meta["ids"]); ix._next = int(meta["next"]); ix._blocks = bool(meta["blocks"]); ix._built = True
        ix.sparse_blocks = bool(meta.get("sparse_blocks", False))
        for ent in (meta["rows"] if "rows" in meta else [[i, i, 0, None] for i in ix._ids]):
            r, d, a, e = ent[:4]; side = ent[4] if len(ent) > 4 else "b"
            ix._rows[int(r)] = (int(d), int(a), e if e is None else int(e)); ix._doc_rows.setdefault(int(d), []).append(int(r))
            ix._side[int(r)] = side
            if side != "s" and meta["mode"] != "sparse": ix._nside["d"] += 1
            if side != "d" and meta["mode"] != "dense": ix._nside["s"] += 1
        ix._row_next = int(meta.get("row_next", ix._next))
        if meta.get("names"):
            try:
                with open(os.path.join(path, "names.json" if kb is None else "names.kct"), "rb") as f: raw = f.read()
            except OSError as e:
                raise RuntimeError(f"load: the file of the ids is missing ({e})") from e
            for d, nm in json.loads((raw if kb is None else unseal(raw, kb)).decode("utf-8")).items():
                if int(d) in ix._ids: ix._name[int(d)] = nm; ix._num[nm] = int(d)
            if len(ix._name) != len(ix._ids): raise RuntimeError("load: the file of the ids does not match the index")
        if texts is not None and ix._name:
            ix.texts = {ix._num[i]: t for i, t in dict(texts).items() if i in ix._num}
        elif texts is not None:
            ix.texts = {int(i): t for i, t in dict(texts).items()}
        elif meta.get("texts") and kb is not None:
            with open(os.path.join(path, "texts.kct"), "rb") as f: ix.texts = {int(i): t for i, t in json.loads(unseal(f.read(), kb).decode("utf-8")).items()}
        elif meta.get("texts"):
            with open(os.path.join(path, "texts.json"), encoding="utf-8") as f: ix.texts = {int(i): t for i, t in json.load(f).items()}
        else:
            ix.keep_text = False
        if meta.get("fields"):
            try:
                with open(os.path.join(path, "fields.json" if kb is None else "fields.kct"), "rb") as f: raw = f.read()
            except OSError as e:
                raise RuntimeError(f"load: the file of the fields is missing ({e})") from e
            for i, rec in json.loads((raw if kb is None else unseal(raw, kb)).decode("utf-8")).items():
                if int(i) in ix._ids: ix._put_fields(int(i), rec)
        return ix

    def __repr__(self):
        return f"TextIndex({self.lang!r}, mode={self.mode!r}, {len(self)} texts, w_dense={self.w_dense})"
