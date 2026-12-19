"""kci_vec — embedded Python binding for the kci_vec vector engine.

In-process, no server: this loads the kci_vec C shared library via ctypes and exposes a small Pythonic API.
Two ways to search (an int8 HNSW graph, and partitioned lists with 4-bit table lookup — the fast one), float /
int8 re-rank, metadata filtering, incremental update, and snapshots encrypted at rest (AES-256-CTR +
AES-256-CMAC) — all inside your process, no data leaving the machine.

    from kci_vec import KciVec
    import numpy as np
    v = KciVec(dim=384, rerank=200)         # keep floats for re-rank
    v.add_many(ids, embeddings)             # float32 [n, dim]
    v.build_lists()                         # fast path (lists); or v.build() for the graph
    for doc_id, score in v.search(query_vec, k=5):
        ...
    ids, scores = v.search_many(queries, k=5)             # [nq, k] arrays
    v.search(query_vec, k=5, filter=lambda id: id in allowed)   # metadata / ACL
    v.save("index.kv", key=b"secret")       # encrypted at rest
    w = KciVec(dim=128, rerank=200, metric="l2")   # Euclidean: scores are |q - x|^2, smallest first
    u = KciVec(dim=128, rerank=400, metric="ip")   # inner product: scores are q.x, largest first
    v2 = KciVec.load("index.kv", key=b"secret")

Build the library first:
    gcc -O3 -maes -mavx2 -mfma -shared -static -static-libgcc -o libkci_vec.dll kci_vec.c   # Windows
    sh build_kci_vec.sh                                                                     # POSIX (libkci_vec.so/.dylib)
Set KCI_VEC_LIB to the .dll/.so/.dylib, or place it next to this file / repo root."""
import ctypes as C
import operator
import os
import sys
import threading
import warnings
import numpy as np

c_f32p = C.POINTER(C.c_float)
c_u64p = C.POINTER(C.c_uint64)
_FILTER = C.CFUNCTYPE(C.c_int, C.c_uint64, C.c_void_p)   # int filt(uint64 id, void *ctx)


class _IvfParams(C.Structure):
    _fields_ = [("nlist", C.c_int), ("threads", C.c_int), ("soar", C.c_float), ("code_dims", C.c_int), ("lowrank", C.c_int)]


def _find_lib():
    if os.environ.get("KCI_VEC_LIB"):
        return os.environ["KCI_VEC_LIB"]
    names = ["libkci_vec.dll", "libkci_vec.so", "libkci_vec.dylib"] if sys.platform == "win32" \
        else ["libkci_vec.so", "libkci_vec.dylib", "libkci_vec.dll"]
    here = os.path.dirname(os.path.abspath(__file__))
    # is compiled): libkci_vec_avx512.so needs AVX-512 BW + VNNI, libkci_vec_avx2.so needs AVX2 + FMA. Chosen by the
    # CPU's flags; a plain libkci_vec.so next to this file (built for this machine) still wins when present.
    if sys.platform.startswith("linux") and not os.path.exists(os.path.join(here, "libkci_vec.so")):
        try:
            flags = open("/proc/cpuinfo").read().split("flags")[1].split("\n")[0].split()
        except Exception:
            flags = []
        for n, need in (("libkci_vec_avx512.so", ("avx512bw", "avx512_vnni")), ("libkci_vec_avx2.so", ("avx2", "fma"))):
            p = os.path.join(here, n)
            if os.path.exists(p) and all(f in flags for f in need):
                return p
    # The Windows wheel carries one library, libkci_vec_avx2.dll (AVX2 + FMA + AES, no other DLLs needed). A CPU
    # without AVX2 would stop inside the DLL with an illegal instruction and no message, so the OS is asked first; a
    # libkci_vec.dll next to this file (built for this machine: pip install . from the source) still wins.
    # KCI_VEC_SKIP_CPU_CHECK=1 skips the question (an old Windows that does not know it answers no).
    if sys.platform == "win32" and not os.path.exists(os.path.join(here, "libkci_vec.dll")):
        p = os.path.join(here, "libkci_vec_avx2.dll")
        if os.path.exists(p):
            if not os.environ.get("KCI_VEC_SKIP_CPU_CHECK"):
                try:
                    has = bool(C.windll.kernel32.IsProcessorFeaturePresent(40))     # PF_AVX2_INSTRUCTIONS_AVAILABLE
                except Exception:
                    has = True
                if not has:
                    raise RuntimeError("kci_vec: this CPU (or this Windows) does not report AVX2, which the distributed "
                                       "library needs. Build from the source for this machine (pip install . in "
                                       "clients/python), or set KCI_VEC_SKIP_CPU_CHECK=1 if the CPU does have AVX2.")
            return p
    # package dir first (pip-installed bundled lib), then repo root(s), then cwd
    roots = [here, os.path.join(here, "..", ".."),
             os.path.join(here, "..", "..", "..", ".."), os.getcwd()]
    for r in roots:
        for n in names:
            p = os.path.abspath(os.path.join(r, n))
            if os.path.exists(p):
                return p
    raise FileNotFoundError("libkci_vec not found; set KCI_VEC_LIB or build it (see module docstring)")


def _bind(lib):
    s = lib
    s.kci_vec_new.restype = C.c_void_p;            s.kci_vec_new.argtypes = [C.c_int, C.c_int, C.c_int]
    s.kci_vec_free.argtypes = [C.c_void_p]
    s.kci_vec_keep_float.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_shrink"):
        s.kci_vec_shrink.restype = C.c_int; s.kci_vec_shrink.argtypes = [C.c_void_p, C.c_int, C.c_int]
    if hasattr(s, "kci_vec_is_search_only"):
        s.kci_vec_is_search_only.restype = C.c_int; s.kci_vec_is_search_only.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_byte_floats"):
        s.kci_vec_byte_floats.restype = C.c_int; s.kci_vec_byte_floats.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_half_floats"):
        s.kci_vec_half_floats.restype = C.c_int; s.kci_vec_half_floats.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_build_qg_res"):
        s.kci_vec_build_qg_res.restype = C.c_int; s.kci_vec_build_qg_res.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    if hasattr(s, "kci_vec_search_only"):
        s.kci_vec_search_only.restype = C.c_int; s.kci_vec_search_only.argtypes = [C.c_void_p]
    s.kci_vec_reserve.argtypes = [C.c_void_p, C.c_uint32]
    s.kci_vec_add.restype = C.c_int64;             s.kci_vec_add.argtypes = [C.c_void_p, C.c_uint64, c_f32p]
    s.kci_vec_build.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double)]
    if hasattr(s, "kci_vec_build_fast"):
        s.kci_vec_build_fast.restype = C.c_int;    s.kci_vec_build_fast.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double)]
    s.kci_vec_build_ivf_p.restype = C.c_int;       s.kci_vec_build_ivf_p.argtypes = [C.c_void_p, C.POINTER(_IvfParams)]
    s.kci_vec_searcher_new.restype = C.c_void_p;   s.kci_vec_searcher_new.argtypes = [C.c_void_p]
    s.kci_vec_searcher_free.argtypes = [C.c_void_p]
    s.kci_vec_searcher_set_rerank_int8.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_probe_gap"):
        s.kci_vec_searcher_set_probe_gap.restype = C.c_int
        s.kci_vec_searcher_set_probe_gap.argtypes = [C.c_void_p, C.c_float, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_eps"):
        s.kci_vec_searcher_set_eps.restype = C.c_int
        s.kci_vec_searcher_set_eps.argtypes = [C.c_void_p, C.c_float]
    if hasattr(s, "kci_vec_build_qg"):
        s.kci_vec_build_qg.restype = C.c_int;      s.kci_vec_build_qg.argtypes = [C.c_void_p, C.c_int, C.c_int]
        s.kci_vec_qg_bytes.restype = C.c_int64;    s.kci_vec_qg_bytes.argtypes = [C.c_void_p]
        s.kci_vec_searcher_set_qg.restype = C.c_int; s.kci_vec_searcher_set_qg.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_build_qg_ex"):
        s.kci_vec_build_qg_ex.restype = C.c_int; s.kci_vec_build_qg_ex.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    if hasattr(s, "kci_vec_image_save"):
        s.kci_vec_image_save.restype = C.c_int;    s.kci_vec_image_save.argtypes = [C.c_void_p, C.c_char_p]
        s.kci_vec_attach.restype = C.c_void_p;     s.kci_vec_attach.argtypes = [C.c_char_p]
    if hasattr(s, "kci_vec_build_qg_gate"):
        s.kci_vec_build_qg_gate.restype = C.c_int; s.kci_vec_build_qg_gate.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_qg_exact"):
        s.kci_vec_searcher_set_qg_exact.restype = C.c_int; s.kci_vec_searcher_set_qg_exact.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_qg_stop"):
        s.kci_vec_searcher_set_qg_stop.restype = C.c_int; s.kci_vec_searcher_set_qg_stop.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_qg_slack"):
        s.kci_vec_searcher_set_qg_slack.restype = C.c_int; s.kci_vec_searcher_set_qg_slack.argtypes = [C.c_void_p, C.c_float]
    if hasattr(s, "kci_vec_searcher_set_rerank_band"):
        s.kci_vec_searcher_set_rerank_band.restype = C.c_int; s.kci_vec_searcher_set_rerank_band.argtypes = [C.c_void_p, C.c_int]
    s.kci_vec_search_r.restype = C.c_int;          s.kci_vec_search_r.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, c_u64p, c_f32p]
    s.kci_vec_search_rerank.restype = C.c_int;     s.kci_vec_search_rerank.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_int, c_u64p, c_f32p]
    s.kci_vec_search_filtered.restype = C.c_int;   s.kci_vec_search_filtered.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_int, _FILTER, C.c_void_p, c_u64p, c_f32p]
    s.kci_vec_search_ivf.restype = C.c_int;        s.kci_vec_search_ivf.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_int, c_u64p, c_f32p]
    s.kci_vec_search_ivf_filtered.restype = C.c_int
    s.kci_vec_search_ivf_filtered.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_int, _FILTER, C.c_void_p, c_u64p, c_f32p]
    s.kci_vec_search_exact.restype = C.c_int;      s.kci_vec_search_exact.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, c_u64p, c_f32p]
    if hasattr(s, "kci_vec_search_exact_filtered"):
        s.kci_vec_search_exact_filtered.restype = C.c_int
        s.kci_vec_search_exact_filtered.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, _FILTER, C.c_void_p, c_u64p, c_f32p]
    s.kci_vec_insert.restype = C.c_int64;          s.kci_vec_insert.argtypes = [C.c_void_p, C.c_uint64, c_f32p]
    s.kci_vec_delete.restype = C.c_int;            s.kci_vec_delete.argtypes = [C.c_void_p, C.c_uint64]
    if hasattr(s, "kci_vec_forget_many"):
        s.kci_vec_forget_many.restype = C.c_int;   s.kci_vec_forget_many.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.c_size_t]
    s.kci_vec_compact.restype = C.c_uint32;        s.kci_vec_compact.argtypes = [C.c_void_p]
    s.kci_vec_float_mmap.restype = C.c_int;        s.kci_vec_float_mmap.argtypes = [C.c_void_p, C.c_char_p]
    s.kci_vec_save.restype = C.c_int;              s.kci_vec_save.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_int]
    s.kci_vec_load.restype = C.c_void_p;           s.kci_vec_load.argtypes = [C.c_char_p, C.c_void_p, C.c_int]
    s.kci_vec_count.restype = C.c_uint32;          s.kci_vec_count.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_set_dedup"):             # identical vectors kept once
        s.kci_vec_set_dedup.restype = C.c_int;     s.kci_vec_set_dedup.argtypes = [C.c_void_p, C.c_int]
        s.kci_vec_searcher_set_unique.restype = C.c_int; s.kci_vec_searcher_set_unique.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_dup_stats"):             # exact copies among the rows
        s.kci_vec_dup_stats.restype = C.c_int;     s.kci_vec_dup_stats.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    if hasattr(s, "kci_vec_plain_bytes"):
        s.kci_vec_plain_bytes.restype = C.c_int
        s.kci_vec_plain_bytes.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    s.kci_vec_dim.restype = C.c_int;               s.kci_vec_dim.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_set_ivf_training"):
        s.kci_vec_set_ivf_training.restype = C.c_int; s.kci_vec_set_ivf_training.argtypes = [C.c_void_p, C.c_int, C.c_uint32]
    if hasattr(s, "kci_vec_set_ivf_codes"):
        s.kci_vec_set_ivf_codes.restype = C.c_int; s.kci_vec_set_ivf_codes.argtypes = [C.c_void_p, C.c_int, C.c_float]
    if hasattr(s, "kci_vec_new_l2"):
        s.kci_vec_new_l2.restype = C.c_void_p;     s.kci_vec_new_l2.argtypes = [C.c_int, C.c_int, C.c_int, C.c_float]
        s.kci_vec_is_l2.restype = C.c_int;         s.kci_vec_is_l2.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_new_ip"):
        s.kci_vec_new_ip.restype = C.c_void_p;     s.kci_vec_new_ip.argtypes = [C.c_int, C.c_int, C.c_int, C.c_float]
    if hasattr(s, "kci_vec_bridge"):
        s.kci_vec_bridge.restype = C.c_int
        s.kci_vec_bridge.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p]
    if hasattr(s, "kci_vec_learn"):
        s.kci_vec_learn.restype = C.c_int
        s.kci_vec_learn.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_float)]
        s.kci_vec_has_learned.restype = C.c_int;   s.kci_vec_has_learned.argtypes = [C.c_void_p]
        if hasattr(s, "kci_vec_learn_pack"):
            s.kci_vec_learn_pack.restype = C.c_int; s.kci_vec_learn_pack.argtypes = [C.c_void_p]
        for f in ("kci_vec_searcher_set_learned_seeds", "kci_vec_searcher_set_learned_pages", "kci_vec_searcher_set_learned_hot"):
            if hasattr(s, f):
                getattr(s, f).restype = C.c_int; getattr(s, f).argtypes = [C.c_void_p, C.c_int]
        s.kci_vec_search_learned.restype = C.c_int
        s.kci_vec_search_learned.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    if hasattr(s, "kci_vec_set_ip_centre"):
        s.kci_vec_set_ip_centre.restype = C.c_int; s.kci_vec_set_ip_centre.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_metric"):
        s.kci_vec_metric.restype = C.c_int;        s.kci_vec_metric.argtypes = [C.c_void_p]
    s.kci_vec_is_built.restype = C.c_int;          s.kci_vec_is_built.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_calibrate"):
        s.kci_vec_calibrate.restype = C.c_int
        s.kci_vec_calibrate.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_float, C.c_int, C.c_int, C.POINTER(C.c_float)]
        s.kci_vec_default_ef.restype = C.c_int;     s.kci_vec_default_ef.argtypes = [C.c_void_p]
        s.kci_vec_set_default_ef.restype = C.c_int; s.kci_vec_set_default_ef.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_searcher_set_filter_fill"):
        s.kci_vec_searcher_set_filter_fill.restype = C.c_int; s.kci_vec_searcher_set_filter_fill.argtypes = [C.c_void_p, C.c_int]
    if hasattr(s, "kci_vec_default_rerank"):
        s.kci_vec_default_rerank.restype = C.c_int; s.kci_vec_default_rerank.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_judge"):
        s.kci_vec_judge.restype = C.c_int
        s.kci_vec_judge.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_int, C.POINTER(C.c_float)]
        s.kci_vec_judge_queries.restype = C.c_int
        s.kci_vec_judge_queries.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_float, C.POINTER(C.c_float)]
        s.kci_vec_judged.restype = C.c_int;         s.kci_vec_judged.argtypes = [C.c_void_p]
        s.kci_vec_judge_off.restype = C.c_int;      s.kci_vec_judge_off.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_calibrate_queries"):
        s.kci_vec_calibrate_queries.restype = C.c_int
        s.kci_vec_calibrate_queries.argtypes = [C.c_void_p, c_f32p, C.c_int, C.c_int, C.c_int, C.c_float, C.c_int, C.POINTER(C.c_float)]
        s.kci_vec_unreached.restype = C.c_uint32;   s.kci_vec_unreached.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_has_floats"):
        s.kci_vec_has_floats.restype = C.c_int;    s.kci_vec_has_floats.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_has_halves"):
        s.kci_vec_has_halves.restype = C.c_int;    s.kci_vec_has_halves.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_exact_by_proof"):
        s.kci_vec_exact_by_proof.restype = C.c_int; s.kci_vec_exact_by_proof.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_exact_short"):
        s.kci_vec_exact_short.restype = C.c_int
        s.kci_vec_exact_short.argtypes = [C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_float)]
    if hasattr(s, "kci_vec_exact_short_if"):
        s.kci_vec_exact_short_if.restype = C.c_int
        s.kci_vec_exact_short_if.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_float, C.POINTER(C.c_float)]
    if hasattr(s, "kci_vec_add_many"):
        s.kci_vec_add_many.restype = C.c_int64
        s.kci_vec_add_many.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), c_f32p, C.c_size_t, C.c_int, C.c_void_p]
    if hasattr(s, "kci_vec_build_exact"):
        s.kci_vec_build_exact.restype = C.c_int
        s.kci_vec_build_exact.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_double)]
    if hasattr(s, "kci_vec_exact_short_auto"):
        s.kci_vec_exact_short_auto.restype = C.c_int
        s.kci_vec_exact_short_auto.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float)]
    if hasattr(s, "kci_vec_exact_short_m"):
        s.kci_vec_exact_short_m.restype = C.c_int;  s.kci_vec_exact_short_m.argtypes = [C.c_void_p]
    if hasattr(s, "kci_vec_knn_graph"):
        s.kci_vec_knn_graph.restype = C.c_int64
        s.kci_vec_knn_graph.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, c_u64p, c_u64p, c_f32p]
    return s


_LIB = None
def _lib():
    global _LIB
    if _LIB is None:
        _LIB = _bind(C.CDLL(_find_lib()))
    return _LIB


def _band(band):
    """band of search_within(score="auto"): a finite number >= 0"""
    try: b = float(band)
    except (TypeError, ValueError): raise TypeError("search_within: band must be a number") from None
    if not np.isfinite(b) or b < 0: raise ValueError("search_within: band must be a finite number, 0 or more")
    return b

def _gap_cut(scores):
    """how many of these scores (best first, larger = nearer) to keep: up to the largest drop"""
    if len(scores) < 2: return len(scores)
    d = [scores[i] - scores[i + 1] for i in range(len(scores) - 1)]
    return int(max(range(len(d)), key=lambda i: d[i])) + 1

_EXACT_SMALL = 40_000_000
_KNN_EXACT = 20_000_000_000_000   # knn_graph: count x count x dim up to here is answered by the exact search


def _f32(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return a, a.ctypes.data_as(c_f32p)


def _id1(x, what):
    """one caller id: a whole number 0 .. 2**64 - 1 (C keeps it as uint64)."""
    if isinstance(x, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{what}: an id must be a whole number, not {x!r}")
    try:
        i = operator.index(x)
    except TypeError:
        try:
            f = float(x)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: an id must be a whole number, not {x!r}") from None
        if not f.is_integer():
            raise ValueError(f"{what}: an id must be a whole number, not {x!r}")
        i = int(f)
    if not 0 <= i < 1 << 64:
        raise ValueError(f"{what}: id {i} is outside 0 .. 2**64 - 1")
    return i


def _k1(k, what):
    """how many answers: a whole number 0 or more."""
    if isinstance(k, (bool, np.bool_)):
        raise ValueError(f"{what}: k must be a whole number, not {k!r}")
    try:
        i = operator.index(k)
    except TypeError:
        try:
            f = float(k)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: k must be a whole number, not {k!r}") from None
        if not f.is_integer():
            raise ValueError(f"{what}: k must be a whole number, not {k!r}")
        i = int(f)
    if i < 0:
        raise ValueError(f"{what}: k must be 0 or more, not {i}")
    return i


def _filter_ids(filt, what="filter"):
    """the allowed ids of a set / list / array filter, checked as add() checks ids: a uint64 array."""
    if isinstance(filt, (str, bytes)):
        raise ValueError(f"{what}: give the allowed ids (a set, list or array of whole numbers), not {filt!r}")
    if isinstance(filt, (set, frozenset, dict)):
        if all(type(x) is int for x in filt):      # the usual set of ints: at once
            try:
                a = np.fromiter(filt, dtype=np.int64, count=len(filt))
                if not a.size or int(a.min()) >= 0:
                    return a.astype(np.uint64)
            except OverflowError:
                pass
        return np.array([_id1(x, what) for x in filt], dtype=np.uint64)
    a = np.asarray(filt)
    if a.dtype.kind == "b":
        raise ValueError(f"{what}: a True / False mask is not a list of ids; pass the ids it allows "
                         "(np.flatnonzero(mask) when the positions are the ids)")
    a = a.ravel()
    if a.dtype.kind == "u":
        return a.astype(np.uint64, copy=False)
    if a.dtype.kind == "i":
        if a.size and int(a.min()) < 0:
            raise ValueError(f"{what}: id {int(a.min())} is outside 0 .. 2**64 - 1")
        return a.astype(np.uint64)
    if a.dtype.kind == "f" and a.size and np.isfinite(a).all() and (a == np.floor(a)).all() and a.min() >= 0 and a.max() < 2.0 ** 64:
        return a.astype(np.uint64)
    return np.array([_id1(x, what) for x in a.tolist()], dtype=np.uint64)


def _ids_u64(ids, n, what):
    """n caller ids as a uint64 array, checked as _id1 does; also their number against the rows."""
    a = np.asarray(ids)
    if a.ndim != 1 or len(a) != n:
        raise ValueError(f"{what}: {a.size} ids for {n} rows")
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    k = a.dtype.kind
    if k == "u":
        return a.astype(np.uint64)
    if k == "i":
        if a.min() < 0:
            raise ValueError(f"{what}: id {int(a.min())} is negative (ids are 0 .. 2**64 - 1)")
        return a.astype(np.uint64)
    if k == "f":
        if not (np.isfinite(a).all() and (a == np.floor(a)).all() and a.min() >= 0 and a.max() < 2.0 ** 64):
            raise ValueError(f"{what}: ids must be whole numbers 0 .. 2**64 - 1")
        return a.astype(np.uint64)
    return np.array([_id1(x, what) for x in a.tolist()], dtype=np.uint64)


def _fs(path, existing=False):
    """A path as the bytes the C library opens: UTF-8. The library reads a name that is valid UTF-8 as UTF-8 on
    Windows too, so any name works on any Windows.
    existing=True (load): a file an earlier version wrote under the garbled name is still found."""
    p = os.fspath(path)
    if isinstance(p, bytes): return p
    if sys.platform != "win32": return os.fsencode(p)
    if existing and not os.path.exists(p):
        try:
            old = p.encode("utf-8").decode("mbcs")                       # the name 0.2.28 and earlier wrote
            if os.path.exists(old): return old.encode("utf-8")
        except (UnicodeError, ValueError): pass
    return p.encode("utf-8")


def _key_bytes(key):
    """a passphrase as bytes: str as UTF-8 (as TextIndex does), bytes as they are, None / empty -> None"""
    if not key:
        return None
    return key.encode("utf-8") if isinstance(key, str) else bytes(key)


def _file_encrypted(path):
    """True when an index file says it is encrypted (header flag 1 after the 8-byte magic); False for a plain one;
    None when it cannot be read (load then says why)."""
    try:
        with open(path, "rb") as f:
            h = f.read(12)
    except OSError:
        return None
    if len(h) < 12 or h[:4] != b"KCIV":
        return None
    return bool(int.from_bytes(h[8:12], "little") & 1)


def _make_filter(filt):
    """filt: None | callable(id) -> bool | a set / list / numpy array of allowed ids. Returns a C callback or None."""
    if filt is None:
        return None
    if callable(filt):
        return _FILTER(lambda i, _ctx: 1 if filt(int(i)) else 0)
    allowed = set(_filter_ids(filt).tolist())
    return _FILTER(lambda i, _ctx: 1 if int(i) in allowed else 0)


class _IdBits(C.Structure):
    _fields_ = [("bits", C.c_void_p), ("nbits", C.c_uint64)]


class _IdList(C.Structure):
    _fields_ = [("ids", C.c_void_p), ("n", C.c_uint64)]


_BITS_MAX = 1 << 27


def _id_bits(filt):
    """a set / list / array of allowed ids as (bitmap uint64[], nbits, count), or None when the ids do not fit a
    bitmap (negative, not whole numbers, or >= _BITS_MAX)."""
    a = filt
    if a.size == 0:
        return np.zeros(1, dtype=np.uint64), 0, 0
    if int(a.max()) >= _BITS_MAX:
        return None
    nbits = int(a.max()) + 1
    flags = np.zeros(((nbits + 63) // 64) * 64, dtype=np.uint8)
    flags[a.astype(np.int64, copy=False)] = 1
    bits = np.ascontiguousarray(np.packbits(flags, bitorder="little").view("<u8").astype(np.uint64, copy=False))
    return bits, nbits, int(flags.sum())


class _PerThread(threading.local):
    """what each thread searching one KciVec needs of its own: the searcher (C scratch) and the answer buffers"""
    def __init__(self):
        self.s = None; self.gen = -1; self.ob = None; self.os = None


class KciVec:
    """One index. The floats cost 4 bytes a dimension on top of the 1 byte of the int8 row: give rerank=0 for the
    small index (int8 only; no insert, no exact answers). With the floats (the default), search() with nothing else
    given misses no row, at any size; the time grows with the number of rows (see search). exact_cells: None (the
    default) = no limit; a number = only an index of at most that many numbers (count x dim) is answered that way
    (10_000_000: as in 0.2.22); 0 = never."""

    def __init__(self, dim, M=16, efc=200, rerank=200, metric="cosine", max_norm=0.0, centre=False, _handle=None, dedup=False):
        self.__dict__["_tls"] = _PerThread(); self.__dict__["_sgen"] = 0
        self.__dict__["_slock"] = threading.Lock(); self.__dict__["_alls"] = []; self.__dict__["_blk"] = threading.Lock()
        self.lib = _lib()
        self._unique = False
        self.dim = dim
        self.rerank = rerank
        if metric not in ("cosine", "l2", "ip"):
            raise ValueError("metric must be 'cosine', 'l2' or 'ip'")
        if _handle is not None:
            self._v = _handle
            if hasattr(self.lib, "kci_vec_metric"):
                self.metric = ("cosine", "l2", "ip")[self.lib.kci_vec_metric(_handle)]
            else:
                self.metric = "l2" if hasattr(self.lib, "kci_vec_is_l2") and self.lib.kci_vec_is_l2(_handle) else "cosine"
        else:
            self.metric = metric
            if metric == "l2":
                if not hasattr(self.lib, "kci_vec_new_l2"):
                    raise RuntimeError("this libkci_vec has no L2 (a cosine-only build, or one from before 2026-11-08)")
                self._v = self.lib.kci_vec_new_l2(dim, M, efc, float(max_norm))
            elif metric == "ip":
                if not hasattr(self.lib, "kci_vec_new_ip"):
                    raise RuntimeError("this libkci_vec has no inner product (a cosine-only build, or one from before 2026-11-16)")
                self._v = self.lib.kci_vec_new_ip(dim, M, efc, float(max_norm))
                if centre and self._v:
                    if not hasattr(self.lib, "kci_vec_set_ip_centre") or self.lib.kci_vec_set_ip_centre(self._v, 1) != 0:
                        raise RuntimeError("centre=True is not available in this libkci_vec")
            else:
                self._v = self.lib.kci_vec_new(dim, M, efc)
            if not self._v:
                raise RuntimeError("kci_vec_new failed (dim must be > 0; l2 / ip: max_norm >= 0)")
            if rerank:
                self.lib.kci_vec_keep_float(self._v, 1)
            # dedup=True: identical vectors are kept once, their ids beside the row (kci_vec_set_dedup). For data with
            # texts that repeat: see dup_stats(). Searches still answer with every id; .unique = True gives one id per
            if dedup:
                if not hasattr(self.lib, "kci_vec_set_dedup") or self.lib.kci_vec_set_dedup(self._v, 1) != 0:
                    raise RuntimeError("dedup=True is not available in this libkci_vec; rebuild it from the current kci_vec.c")
        self._s = None
        self._lists = False          # lists built (fast path)?
        self._dirty = False
        self.nprobe = 32
        self.rerank_mode = "float"
        self.probe_gap = (0.0, 8)
        self.eps = 0.0
        self.qg_exact = False
        self.rerank_band = 0
        self.qg_slack = 0.0
        self.qg_stop = 0
        self.qg = False
        self.attached = False
        self.exact_cells = None        # search(): the exact answer at any size; a number: only while count x dim <= it; 0 = never
        self.exact_threads = 0         # threads of that answer: 0 = one up to 40 M numbers, all cores above
        self.exact_cells_floats = 10_000_000
        self.auto_exact_short = True   # build() / load() make the data of exact_short() where it helps; False = never
        self.exact_short_share = None  # what the last build() / load() / exact_short() measured (see exact_short)
        self.calibrated_recall = None  # what the last calibrate() measured
        self.auto_ef = True            # build() measures the search width this data needs (see calibrate)
        self.filter_fill = True        # a filtered search that finds fewer than k answers is answered again by brute force
        self._ob = (C.c_uint64 * 4096)()
        self._os = (C.c_float * 4096)()

    def _build_if_needed(self, what="search()"):
        """search() on an index that is not built, or that add() / add_many() changed after build(): build it now, with a
        warning, and answer."""
        if (not getattr(self, "_v", None) or self._lists or not hasattr(self.lib, "kci_vec_is_built") or self.lib.kci_vec_is_built(self._v) != 0
                or self.lib.kci_vec_count(self._v) == 0):
            return
        with self.__dict__["_blk"]:       # several threads searching an unbuilt index: one builds, the others wait
            if self.lib.kci_vec_is_built(self._v) != 0:
                return
            warnings.warn(f"kci_vec: {what} built the index first (it was not built, or add() changed it after build()); "
                          "call build() after adding, or insert() into a built index", RuntimeWarning, stacklevel=4)
            self.build(graph=self.__dict__.get("_graph", True))

    def _qvec(self, query):
        """The query as float32 for C, after three checks."""
        if not getattr(self, "_v", None):
            raise ValueError("kci_vec: the index is closed")
        a = np.ascontiguousarray(np.reshape(query, -1), dtype=np.float32)
        if a.size != self.dim:
            raise ValueError(f"kci_vec: the query has {a.size} numbers, the index {self.dim}")
        if not np.isfinite(a).all():
            raise ValueError("kci_vec: the query has a NaN or an infinity")
        if self.metric == "cosine" and not a.any():
            raise ValueError("kci_vec: the query is all zeros: it has no direction for the cosine index")
        return a, a.ctypes.data_as(c_f32p)

    def _live(self, what):
        """refuse a closed index."""
        if not getattr(self, "_v", None):
            raise ValueError(f"kci_vec: the index is closed ({what})")

    def _fit(self, k):
        """Grow the answer buffers to k."""
        if k > len(self._ob):
            self._ob = (C.c_uint64 * k)()
            self._os = (C.c_float * k)()

    # ---- ingest ----
    def reserve(self, n): self._live("reserve"); self.lib.kci_vec_reserve(self._v, int(n))

    def add(self, id, vec):
        a, p = self._row(vec, "add")
        r = self.lib.kci_vec_add(self._v, _id1(id, "add"), p)
        if r < 0 and not np.isfinite(a).all():
            raise ValueError(f"add: the vector of id {id} has a NaN or an infinity")
        return r

    def add_many(self, ids, mat):
        if not getattr(self, "_v", None):
            raise ValueError("kci_vec: the index is closed")
        mat = np.ascontiguousarray(mat, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise ValueError(f"add_many: the rows must be an array (n, {self.dim}), not {mat.shape}")
        n, d = mat.shape
        uid = _ids_u64(ids, n, "add_many")
        ok = np.isfinite(mat).all(axis=1)
        if not ok.all():
            raise ValueError(f"add_many: row {int(np.argmin(ok))} has a NaN or an infinity ({int((~ok).sum())} such rows); nothing was added")
        if hasattr(self.lib, "kci_vec_add_many"):
            no = np.zeros(n, dtype=np.uint8); uid = np.ascontiguousarray(uid, dtype=np.uint64)
            got = self.lib.kci_vec_add_many(self._v, uid.ctypes.data_as(C.POINTER(C.c_uint64)), mat.ctypes.data_as(c_f32p), n, 0, no.ctypes.data_as(C.c_void_p)) if n else 0
            bad = np.flatnonzero(no).tolist() if got >= 0 else list(range(n))      # < 0: refused as a whole (read-only, no memory)
        else:
            bad = self._add_rows(uid, mat, n, d)
        if bad:
            raise ValueError(f"add_many: {len(bad)} rows were not added (first: row {bad[0]}, id {int(uid[bad[0]])})"
                             + ("; l2: longer than max_norm?" if self.metric == "l2" else "") + "; the others were added")

    def _add_rows(self, uid, mat, n, d):
        self.reserve(n + 1)
        base = mat.ctypes.data_as(C.c_void_p).value
        bad = []
        for i, vid in enumerate(uid.tolist()):
            if self.lib.kci_vec_add(self._v, vid, C.cast(base + i * d * 4, c_f32p)) < 0:
                bad.append(i)
        return bad

    def build(self, threads=0, fast=False, graph=True):
        """Build the int8 HNSW graph. Returns the build seconds. graph=False: no graph, only what the exact answer needs.
        search() with nothing else given answers exactly with or without a graph, so it returns the same; the build
        takes a fraction of the time and the index a little less memory. What needs the graph is
        then refused: method='graph', build_qg(), judge(), calibrate(), save_image(); ef / rerank_n are not used.
        build() later makes the graph."""
        self._live("build")
        secs = C.c_double(0.0)
        self.__dict__["_graph"] = bool(graph)
        if not graph:
            if fast:
                raise ValueError("build: fast=True is a way to make the graph, graph=False makes none")
            if not hasattr(self.lib, "kci_vec_build_exact"):
                raise RuntimeError("this libkci_vec has no kci_vec_build_exact (built before 2026-12-18); rebuild it, or use build()")
            if self.lib.kci_vec_build_exact(self._v, int(threads), C.byref(secs)) != 0:
                raise RuntimeError("build(graph=False): needs vectors, the floats kept (rerank > 0) and dedup off")
            self.qg = False; self._lists = False
            self._searcher(reset=True)
            self.exact_short_share = None
            if self.auto_exact_short and self.dim >= 32 and self.lib.kci_vec_exact_by_proof(self._v) == 1:
                self._auto_short(int(threads))
            return secs.value
        if fast and not hasattr(self.lib, "kci_vec_build_fast"):
            raise RuntimeError("this libkci_vec has no kci_vec_build_fast (built before 2026-11-20); rebuild it, or use build()")
        rc = (self.lib.kci_vec_build_fast if fast else self.lib.kci_vec_build)(self._v, threads, C.byref(secs))
        if fast and rc != 0:
            raise RuntimeError("kci_vec_build_fast failed (out of memory, or no vectors)")
        self.qg = False              # a rebuild drops the quantized graph
        self._searcher(reset=True)
        if rc == 0 and hasattr(self.lib, "kci_vec_unreached") and self.lib.kci_vec_unreached(self._v):
            warnings.warn("kci_vec: %d rows cannot be reached by the graph search after this build (search_exact still "
                          "finds them)" % self.lib.kci_vec_unreached(self._v), RuntimeWarning, stacklevel=2)
        nof = not self.rerank
        if (rc == 0 and self.auto_ef and hasattr(self.lib, "kci_vec_calibrate") and (self.rerank or nof)
                and hasattr(self.lib, "kci_vec_has_floats") and (self.lib.kci_vec_has_floats(self._v) == 1 or nof)
                and (not self._small_exact() or self._cells() > _EXACT_SMALL)):
            try:
                ef, rec = self.calibrate(threads=threads)
            except RuntimeError:
                if not (nof and self.metric != "cosine"):
                    raise
                ef, rec = None, 1.0
            if rec < 0.98 - 0.01:
                warnings.warn("kci_vec: at the widest search tried (ef %d) the index finds %.1f %% of the true 10 nearest of "
                              "its own vectors%s; search() will miss some. search_exact() %s; a larger M at creation "
                              "or ef / rerank_n at search raise it." % (ef, 100.0 * rec,
                              " (as its 1-byte rows rank them: no floats kept)" if nof and not self.rerank else "",
                              "scans every row" if nof and not self.rerank else "is exact"), RuntimeWarning, stacklevel=2)
        self.exact_short_share = None
        if (rc == 0 and self.auto_exact_short and hasattr(self.lib, "kci_vec_exact_short_if") and self.dim >= 32
                and self._small_exact() and self.lib.kci_vec_exact_by_proof(self._v) == 1):
            self._auto_short(int(threads))
        return secs.value

    def calibrate(self, k=10, target=0.98, samples=128, threads=0, queries=None):
        """Measure the search width (ef) this index needs and make it the default of search().
        `samples` stored vectors are used as questions against brute force, and the smallest of ef 200 / 400 / 800 /
        1600 / 3200 that finds the share `target` of the true k nearest is kept (the widest when none does). build() calls
        this for an index above exact_cells unless auto_ef is False; save() / load() keep the result. Returns
        (ef, the share found at it); the share is also kept in calibrated_recall. Without the floats (rerank=0) the
        answers are compared with a scan of the stored rows.
        queries: your own questions (8 or more rows of dim floats; at most 4,096 are used) instead of stored vectors,
        for questions of another kind than the stored vectors."""
        if not hasattr(self.lib, "kci_vec_calibrate"):
            raise RuntimeError("this libkci_vec has no kci_vec_calibrate (built before 2026-11-26); rebuild it")
        r = C.c_float(0.0)
        if queries is not None:
            if not hasattr(self.lib, "kci_vec_calibrate_queries"):
                raise RuntimeError("this libkci_vec has no kci_vec_calibrate_queries (built before 2026-11-28); rebuild it")
            Qa = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dim)
            ef = self.lib.kci_vec_calibrate_queries(self._v, Qa.ctypes.data_as(c_f32p), len(Qa), int(k), int(self.rerank or 0), float(target), int(threads), C.byref(r))
        else:
            ef = self.lib.kci_vec_calibrate(self._v, int(k), int(self.rerank or 0), float(target), int(samples), int(threads), C.byref(r))
        if ef < 0:
            raise RuntimeError("calibrate needs a built graph" + (", and 8 or more queries" if queries is not None else ""))
        self.calibrated_recall = float(r.value)
        return ef, float(r.value)

    def judge(self, k=10, target=0.99, samples=4096, queries=None):
        """Let the index decide the search width for each query. After judge(), search() without ef can answer the
        queries that need little with less work; a search with an explicit ef is unchanged.
        The rule is prepared from `samples` stored vectors, or from your own `queries` (200 or more rows; use them
        when your questions do not look like the stored vectors). k: the number of results your searches ask for
        (2..64). target: the share of a wide search's answer to keep.
        Returns (in_use, gain): in_use False means the rule was measured not to help on this index and search()
        stays as it was; gain is the measured ratio of work against a fixed width.
        For graph searches of up to k results without a filter; not for metric "ip". Not saved: call it again after
        load() or build(). judge(samples=0) forgets the rule."""
        if not hasattr(self.lib, "kci_vec_judge"):
            raise RuntimeError("this libkci_vec has no kci_vec_judge (built before 2026-11-28); rebuild it")
        if queries is None and samples == 0:
            self.lib.kci_vec_judge_off(self._v); return False, 0.0
        g = C.c_float(0.0)
        if queries is not None:
            Qa = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dim)
            r = self.lib.kci_vec_judge_queries(self._v, Qa.ctypes.data_as(c_f32p), len(Qa), int(k), float(target), C.byref(g))
        else:
            r = self.lib.kci_vec_judge(self._v, int(k), float(target), int(samples), C.byref(g))
        if r < 0:
            raise RuntimeError("judge: needs a built graph with the floats kept (rerank > 0), cosine or l2, 400 vectors or more, k 2..64, 200 queries or more")
        return bool(r), float(g.value)

    def _use_lists(self, method):
        """True when a search with this method goes through the lists."""
        return method == "lists" or (method == "auto" and self._lists and getattr(self, "_prefer", "lists") != "graph")

    def choose_method(self, k=10, target=0.98, queries=None, samples=1000, nlist=0, threads=0):
        """Measure which way of searching suits this data, the graph or the lists, and make it what search() does when
        no method is given. The lists are built if they are not there (build_lists(nlist, threads=threads)); then
        `samples` stored vectors, or your own `queries`, are searched both ways at growing widths and compared with
        the exact answer, and the faster of the two settings that reach `target` (recall@k) is kept: the method, and
        its ef or nprobe. If neither reaches the target, the one with the higher recall is kept.
        Returns a dict: 'method', and for 'graph' / 'lists' the setting, its recall and its milliseconds a query.
        Times are taken here, on this machine, one thread: run it when the machine is quiet. Needs the floats
        (rerank > 0) and a built graph. Stored vectors stand in for real questions only roughly: give `queries` when
        you have them, or a target a little above what you need. Not saved: call it again after load(). build() and
        calibrate() set the width again."""
        import time
        if (not self.rerank or self.lib.kci_vec_is_built(self._v) in (0, 2)
                or (hasattr(self.lib, "kci_vec_has_floats") and self.lib.kci_vec_has_floats(self._v) != 1)):
            raise RuntimeError("choose_method: needs a built graph with the floats kept (rerank > 0)")
        k1 = int(k) + 1
        if queries is not None:
            Qa = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dim)[:int(samples) if samples else None]
        else:
            if not hasattr(self.lib, "kci_vec_get_float"):
                raise RuntimeError("choose_method: this libkci_vec cannot give stored vectors back; pass queries")
            self.lib.kci_vec_get_float.restype = C.c_int; self.lib.kci_vec_get_float.argtypes = [C.c_void_p, C.c_uint32, c_f32p]
            n = int(self.count); rows = np.unique(np.random.default_rng(12345).integers(0, n, size=int(samples)))
            Qa = np.zeros((len(rows), self.dim), dtype=np.float32); got = 0
            for r in rows:
                if self.lib.kci_vec_get_float(self._v, int(r), Qa[got].ctypes.data_as(c_f32p)) == 0: got += 1
            Qa = Qa[:got]
        if len(Qa) < 8:
            raise RuntimeError("choose_method: 8 or more questions are needed")
        # the best exact hit of a stored vector is itself (or a copy of it): out of the truth, and never counted
        truth = [self.search_exact(q, k=k1, threads=threads) for q in Qa]
        own = [t[0][0] if queries is None and t else None for t in truth]
        truth = [{i for i, _ in t[:int(k)]} if o is None else {i for i, _ in t} - {o} for t, o in zip(truth, own)]
        if not self._lists:
            self.build_lists(nlist=nlist, threads=threads)
        def measure(**kw):
            best = 1e9; hit = 0
            for rep in range(2):
                t0 = time.perf_counter(); res = [self.search(q, k=k1, **kw) for q in Qa]; best = min(best, time.perf_counter() - t0)
            hit = sum(len(t & ({i for i, _ in r[:int(k)]} if o is None else {i for i, _ in r} - {o})) for t, r, o in zip(truth, res, own))
            return hit / max(1, sum(len(t) for t in truth)), 1000.0 * best / len(Qa)
        out = {}
        need = {"graph": target, "lists": target + (min(0.005, (1.0 - target) / 2) if queries is None else 0.0)}
        for name, key, ladder, kw in (("graph", "ef", (16, 24, 32, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200, 1600), dict(method="graph")),
                                      ("lists", "nprobe", (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512), dict(method="lists"))):
            pick = None
            if name == "graph" and queries is None and self.metric != "ip" and hasattr(self.lib, "kci_vec_graph_recall"):
                efs = [x for x in ladder if k1 <= x <= int(self.count) // 4]
                ea = (C.c_int * max(1, len(efs)))(*efs); ra = (C.c_float * max(1, len(efs)))()
                self.lib.kci_vec_graph_recall.restype = C.c_int
                self.lib.kci_vec_graph_recall.argtypes = [C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_int), C.c_int, C.c_int, C.POINTER(C.c_float)]
                if efs and self.lib.kci_vec_graph_recall(self._v, int(k), len(Qa), ea, len(efs), int(threads), ra) >= 8:
                    j = next((j for j in range(len(efs)) if ra[j] >= target), len(efs) - 1)
                    _, ms = measure(ef=efs[j], rerank_n=efs[j], **kw); out[name] = (efs[j], float(ra[j]), ms)
                    continue
            for x in ladder:
                r, ms = measure(**{key: x}, **(dict(kw, rerank_n=max(x, k1)) if name == "graph" else kw)); pick = (x, r, ms)
                if r >= need[name]: break
            out[name] = pick
        g, l = out["graph"], out["lists"]
        g_ok, l_ok = g[1] >= need["graph"], l[1] >= need["lists"]
        if g_ok != l_ok: use = "graph" if g_ok else "lists"
        elif g_ok: use = "graph" if g[2] <= l[2] else "lists"
        else: use = "graph" if g[1] >= l[1] else "lists"
        self._prefer = use; self._graph_rn = 0
        if use == "lists": self.nprobe = int(l[0])
        elif hasattr(self.lib, "kci_vec_set_default_ef") and self.lib.kci_vec_set_default_ef(self._v, int(g[0])) == 0:
            self._graph_rn = int(g[0])
        return {"method": use, "graph": {"ef": g[0], "recall": g[1], "ms": g[2]}, "lists": {"nprobe": l[0], "recall": l[1], "ms": l[2]}}

    def default_ef(self):
        """The ef search() uses when none is given: the calibrated width, or 100 when the index was never calibrated."""
        d = self.lib.kci_vec_default_ef(self._v) if hasattr(self.lib, "kci_vec_default_ef") else 0
        return d if d > 0 else 100

    def default_rerank(self):
        """The shortlist calibrate() found necessary when it is larger than `rerank` (many nearly equal vectors need
        the whole search width re-scored on the floats); 0 when `rerank` is enough. search() uses it when rerank_n is
        not given and ef is not below the calibrated width."""
        return self.lib.kci_vec_default_rerank(self._v) if hasattr(self.lib, "kci_vec_default_rerank") else 0

    def build_qg(self, dims_per_code=1, threads=0, code_dims=0, gate_dims=0, residual=False):
        """Quantized graph lay layer 0 out as blocks of the neighbours' 4-bit codes, so a hop reads one block and scores
        every neighbour with table lookups. Dropped by insert() / compact() / build(); call again after. Returns the
        bytes it takes. code_dims > 0 the codes cover the top code_dims principal directions only (even, 8..dim-1), a
        smaller block per node."""
        if not hasattr(self.lib, "kci_vec_build_qg"):
            raise RuntimeError("this libkci_vec has no kci_vec_build_qg (rebuild the library)")
        if residual:
            if not hasattr(self.lib, "kci_vec_build_qg_res"):
                raise RuntimeError("this libkci_vec has no kci_vec_build_qg_res (rebuild the library)")
            if self.lib.kci_vec_build_qg_res(self._v, int(code_dims), int(gate_dims), int(threads)) != 0:
                raise RuntimeError("kci_vec_build_qg_res failed (no graph yet? code_dims must be even, 8..dim-1, gate_dims even, 8..code_dims; out of memory?)")
        elif int(gate_dims):
            if not hasattr(self.lib, "kci_vec_build_qg_gate"):
                raise RuntimeError("this libkci_vec has no kci_vec_build_qg_gate (rebuild the library)")
            if self.lib.kci_vec_build_qg_gate(self._v, int(dims_per_code), int(code_dims), int(gate_dims), int(threads)) != 0:
                raise RuntimeError("kci_vec_build_qg_gate failed (no graph yet? gate_dims must be even, 8..code_dims; out of memory?)")
        elif int(code_dims):
            if not hasattr(self.lib, "kci_vec_build_qg_ex"):
                raise RuntimeError("this libkci_vec has no kci_vec_build_qg_ex (rebuild the library)")
            if self.lib.kci_vec_build_qg_ex(self._v, int(dims_per_code), int(code_dims), int(threads)) != 0:
                raise RuntimeError("kci_vec_build_qg_ex failed (no graph yet? code_dims must be even, 8..dim-1; out of memory?)")
        elif self.lib.kci_vec_build_qg(self._v, int(dims_per_code), int(threads)) != 0:
            raise RuntimeError("kci_vec_build_qg failed (no graph yet? dims_per_code must be 1 or 2; out of memory?)")
        self.qg = True
        self._searcher(reset=True)
        return int(self.lib.kci_vec_qg_bytes(self._v))

    def build_lists(self, nlist=0, soar=0.0, threads=0, nprobe=None, dims_per_code=0, avq_threshold=0.0,
                    train_iters=0, train_sample=0):
        """Build the partitioned lists (4-bit table lookup) — the fast path. Build the graph first if you want both (the
        graph build renumbers). dims_per_code / avq_threshold how the residuals are coded, 0 = by the dims (one dim
        per code and 0.55 up to 32 dims, else pairs and 0.2); see kci_vec_set_ivf_codes. train_iters / train_sample
        k-means iterations (0 = 10) and sample size (0 = 250,000; -1 = all vectors) for the centroids."""
        if not self.rerank:
            raise RuntimeError("build_lists needs rerank=... (retained floats)")
        if dims_per_code or avq_threshold:
            if not hasattr(self.lib, "kci_vec_set_ivf_codes"):
                raise RuntimeError("this libkci_vec has no kci_vec_set_ivf_codes (built before 2026-11-08)")
            if self.lib.kci_vec_set_ivf_codes(self._v, int(dims_per_code), float(avq_threshold)) != 0:
                raise ValueError("dims_per_code must be 0, 1 or 2 and avq_threshold in [0, 0.98]")
        if train_iters or train_sample:
            if not hasattr(self.lib, "kci_vec_set_ivf_training"):
                raise RuntimeError("this libkci_vec has no kci_vec_set_ivf_training (built before 2026-11-08)")
            smp = 0xFFFFFFFF if train_sample < 0 else int(train_sample)
            if self.lib.kci_vec_set_ivf_training(self._v, int(train_iters), smp) != 0:
                raise ValueError("train_iters must be 0..1000")
        p = _IvfParams(int(nlist), int(threads), float(soar), 0, 0)
        if self.lib.kci_vec_build_ivf_p(self._v, C.byref(p)) != 0:
            raise RuntimeError("kci_vec_build_ivf_p failed")
        self._lists = True
        if nprobe: self.nprobe = int(nprobe); self._prefer = "lists"
        self._searcher(reset=True)

    # ---- query ----
    def set_rerank(self, mode):
        """'float' (exact, default) or 'int8' (1/4 of the bytes; fine for text embeddings at k=100, not for CLIP)."""
        if mode not in ("float", "int8"):
            raise ValueError("mode must be 'float' or 'int8'")
        self.rerank_mode = mode
        self._free_searchers()

    def set_probe_gap(self, gap, min_probe=8):
        """Lists: of the best nprobe, scan only those whose centroid score is within `gap` (cosine) of the nearest one's,
        at least min_probe."""
        if not hasattr(self.lib, "kci_vec_searcher_set_probe_gap"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_probe_gap (rebuild the library)")
        self.probe_gap = (float(gap), int(min_probe))
        self._free_searchers()

    def set_eps(self, eps):
        """Graph: exploration radius (NGT-qg's stop rule). eps > 0 keeps the result set at `ef` entries (use a small ef,
        k..3k) and explores while the next candidate is within (1+eps) x the ef-th best cosine distance. Try
        0.08-0.25."""
        if not hasattr(self.lib, "kci_vec_searcher_set_eps"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_eps (rebuild the library)")
        eps = float(eps)
        if eps != eps:
            raise ValueError("eps must be a number (NaN given)")
        self.eps = eps if eps > 0 else 0.0
        self._free_searchers()

    def set_qg_exact(self, on=True):
        """Worth trying at high dimensions with dims_per_code 2. Off by default. on=2: with build_qg(code_dims=...) score
        them with short int8 rows (code_dims bytes) instead; less to read per hop, a little coarser, so search with a
        wider rerank_n. Without code_dims the same as True."""
        if not hasattr(self.lib, "kci_vec_searcher_set_qg_exact"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_qg_exact (rebuild the library)")
        self.qg_exact = 2 if (on == 2 and on is not True) else (1 if on else 0)
        self._free_searchers()

    def set_qg_stop(self, n=0):
        """With set_qg_exact(True): end the walk when the next candidate is farther than the n-th best row found (n <
        ef); the result set still keeps ef rows. 0 = off."""
        if not hasattr(self.lib, "kci_vec_searcher_set_qg_stop"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_qg_stop (rebuild the library)")
        n = int(n)
        if n < 0 or n > 4096:
            raise ValueError("n must be 0..4096")
        self.qg_stop = n
        self._free_searchers()

    def set_qg_slack(self, slack=0.005):
        """With set_qg_exact(True): neighbours whose estimate is up to `slack` beyond the bound are also checked with
        their int8 rows. 0 = off, at most 0.1."""
        if not hasattr(self.lib, "kci_vec_searcher_set_qg_slack"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_qg_slack (rebuild the library)")
        slack = float(slack)
        if not (0.0 <= slack <= 0.1):
            raise ValueError("slack must be 0..0.1")
        self.qg_slack = slack
        self._free_searchers()

    def set_rerank_band(self, band=16):
        """With set_qg_exact(True): the exact pass reads only the candidates within `band` ranks of the k-th. 0 = off
        (every candidate gets the exact pass), 1..64; used only when k > band."""
        if not hasattr(self.lib, "kci_vec_searcher_set_rerank_band"):
            raise RuntimeError("this libkci_vec has no kci_vec_searcher_set_rerank_band (rebuild the library)")
        band = int(band)
        if band < 0 or band > 64:
            raise ValueError("band must be 0..64")
        self.rerank_band = band
        self._free_searchers()

    @property
    def unique(self):
        """With dedup=True: True = a search answers with one id per distinct vector (k results are k different
        vectors); False (the default) = every id, the ids of one vector one after the other."""
        return self._unique
    @unique.setter
    def unique(self, on):
        self._unique = bool(on)
        self._free_searchers()

    def _t(self):
        t = self.__dict__.get("_tls")
        if t is None:
            t = self.__dict__["_tls"] = _PerThread()
        return t

    @property
    def _s(self):
        t = self._t()
        return t.s if t.gen == self.__dict__.get("_sgen", 0) else None

    @_s.setter
    def _s(self, s):
        t = self._t(); t.s = s; t.gen = self.__dict__.get("_sgen", 0)
        if s:
            with self.__dict__["_slock"]:
                self.__dict__["_alls"].append(s)

    @property
    def _ob(self):
        t = self._t()
        if t.ob is None:
            t.ob = (C.c_uint64 * 4096)(); t.os = (C.c_float * 4096)()
        return t.ob

    @_ob.setter
    def _ob(self, a):
        self._t().ob = a

    @property
    def _os(self):
        t = self._t()
        if t.os is None:
            t.ob = (C.c_uint64 * 4096)(); t.os = (C.c_float * 4096)()
        return t.os

    @_os.setter
    def _os(self, a):
        self._t().os = a

    def _free_searchers(self):
        """Free the searcher of every thread (after a change, or a setting that a searcher holds); each thread makes a
        new one at its next search."""
        lock = self.__dict__.get("_slock")
        if lock is None:
            return
        with lock:
            alls, self.__dict__["_alls"] = self.__dict__["_alls"], []
            self.__dict__["_sgen"] = self.__dict__.get("_sgen", 0) + 1
        for s in alls:
            self.lib.kci_vec_searcher_free(s)

    def _searcher(self, reset=False):
        if reset or self._dirty:
            self._free_searchers()
        self._dirty = False
        if not self._s:
            self._s = self.lib.kci_vec_searcher_new(self._v)
            if self._unique and hasattr(self.lib, "kci_vec_searcher_set_unique"):
                self.lib.kci_vec_searcher_set_unique(self._s, 1)
            if not self.filter_fill and hasattr(self.lib, "kci_vec_searcher_set_filter_fill"):
                self.lib.kci_vec_searcher_set_filter_fill(self._s, 0)
            if self.rerank_mode == "int8":
                self.lib.kci_vec_searcher_set_rerank_int8(self._s, 1)
            if self.probe_gap[0] > 0:
                self.lib.kci_vec_searcher_set_probe_gap(self._s, self.probe_gap[0], self.probe_gap[1])
            if self.eps > 0:
                self.lib.kci_vec_searcher_set_eps(self._s, self.eps)
            if self.qg:
                self.lib.kci_vec_searcher_set_qg(self._s, 1)
            if self.qg_exact:
                self.lib.kci_vec_searcher_set_qg_exact(self._s, int(self.qg_exact))
            if self.qg_stop:
                self.lib.kci_vec_searcher_set_qg_stop(self._s, int(self.qg_stop))
            if self.qg_slack:
                self.lib.kci_vec_searcher_set_qg_slack(self._s, float(self.qg_slack))
            if self.rerank_band:
                self.lib.kci_vec_searcher_set_rerank_band(self._s, int(self.rerank_band))
        return self._s

    def _filter(self, filt):
        """A callable, or ids that do not fit a bitmap: a Python callback, count None."""
        if filt is None:
            return None, None, None, None
        if not callable(filt):
            filt = _filter_ids(filt)
        if not callable(filt) and filt.size and hasattr(self.lib, "kci_vec_filter_id_list"):
            top = int(filt.max())
            if top >= _BITS_MAX or top > 64 * filt.size:
                a = np.ascontiguousarray(filt)
                if a.size > 1 and not (a[1:] > a[:-1]).all():
                    a = np.unique(a)
                st = _IdList(a.ctypes.data, a.size)
                return C.cast(self.lib.kci_vec_filter_id_list, _FILTER), C.cast(C.pointer(st), C.c_void_p), int(a.size), (a, st)
        if not callable(filt) and hasattr(self.lib, "kci_vec_filter_id_bits"):
            b = _id_bits(filt)
            if b is not None:
                bits, nbits, m = b
                st = _IdBits(bits.ctypes.data, nbits)
                return C.cast(self.lib.kci_vec_filter_id_bits, _FILTER), C.cast(C.pointer(st), C.c_void_p), m, (bits, st)
        return _make_filter(filt), None, None, None

    def _query(self, q, k, ef, nprobe, rn, cb, method, ctx=None):
        self._fit(k)
        s = self._searcher()
        use_lists = self._use_lists(method)
        if use_lists:
            if cb is not None:
                return self.lib.kci_vec_search_ivf_filtered(s, q, k, nprobe, rn, cb, ctx, self._ob, self._os)
            return self.lib.kci_vec_search_ivf(s, q, k, nprobe, rn, self._ob, self._os)
        if cb is not None:
            return self.lib.kci_vec_search_filtered(s, q, k, ef, rn, cb, ctx, self._ob, self._os)
        if rn and rn > 0:
            return self.lib.kci_vec_search_rerank(s, q, k, ef, rn, self._ob, self._os)
        return self.lib.kci_vec_search_r(s, q, k, ef, self._ob, self._os)

    def search(self, query, k=10, ef=None, nprobe=None, rerank_n=None, filter=None, method="auto"):
        """A selective filter needs a larger nprobe / rerank_n to find the best k matches.
        Filters that allow few ids: given a set / array, when (allowed ids) x dim <= 10,000,000 the query is compared
        with every allowed vector, whatever the size of the index, and the answer is exact. With any filter, a search
        that finds fewer than k answers is answered again by brute force, so no allowed id is left out when fewer than
        k exist (a callable is then called once per vector). Both need the floats (rerank > 0).
        Exact answers: when the index keeps its floats (rerank > 0) or halves, a search with method 'auto' misses
        no row (with a filter: no row whose id passes; a callable filter is called only for the rows that cannot be
        ruled out); ef / nprobe / rerank_n are not used then. The time grows with the number of rows (above 10 M
        numbers this needs the graph to cover every vector, as it does after build()).
        On an index of more than 40 M numbers (count x dim) all cores are used (exact_threads),
        and the index's own search answers instead when ef / nprobe / rerank_n is given, or after choose_method();
        building lists or a quantized graph alone does not change the answer.
        The index's own search at any size: method='graph' / 'lists', or exact_cells = 0. exact_cells = a number
        limits the exact answer to indexes of at most that many numbers.
        When the index's own search answers and neither ef nor rerank_n is given, the width and the shortlist that
        build() measured for this data are used (see calibrate).
        On a cosine index a query of all zeros is refused: it has no direction."""
        k = _k1(k, "search")
        self._build_if_needed()
        if self._no_graph():
            if method != "auto":
                raise RuntimeError(f"search(method={method!r}): this index was built without a graph (build(graph=False)); call build()")
            return self.search_exact(query, k=k, threads=self.exact_threads or (0 if self._cells() > _EXACT_SMALL else 1), filter=filter)
        if method == "auto" and self._small_exact() and (filter is None or hasattr(self.lib, "kci_vec_search_exact_filtered")):
            big = self._cells() > _EXACT_SMALL
            own = big and (ef is not None or nprobe is not None or rerank_n is not None or getattr(self, "_prefer", None) is not None)
            if not own:
                return self.search_exact(query, k=k, threads=self.exact_threads or (0 if big else 1), filter=filter)
        self._warn_i8(3)
        cb, ctx, m, _keep = self._filter(filter)
        if m == 0:
            return []
        if (method == "auto" and m is not None and m * self.dim <= min(self._cells_limit(), self.exact_cells_floats) and self._exact_ok()
                and hasattr(self.lib, "kci_vec_search_exact_filtered")):
            _, q = self._qvec(query)
            self._fit(k)
            n = self.lib.kci_vec_search_exact_filtered(self._v, q, k, 1, cb, ctx, self._ob, self._os)
            return [(int(self._ob[i]), float(self._os[i])) for i in range(max(n, 0))]
        jd = (ef is None and cb is None and self.rerank and not self._use_lists(method)
              and hasattr(self.lib, "kci_vec_judged") and self.lib.kci_vec_judged(self._v) == 1)
        ef_given = ef; ef = ef or max(k, self.default_ef()); nprobe = int(nprobe or self.nprobe)
        rn = self.rerank if rerank_n is None else rerank_n
        if rerank_n is None and rn:
            wide = self.default_rerank()
            if wide > rn and ef >= wide:
                rn = wide
            g_rn = getattr(self, "_graph_rn", 0)
            if g_rn and ef_given is None and not self._use_lists(method) and self.default_ef() == g_rn:
                rn = max(k, g_rn)
        if self._use_lists(method):
            rn = max(int(rn or 0), 2 * k)
        _, q = self._qvec(query)
        n = self._query(q, k, 0 if jd else ef, nprobe, int(rn or 0), cb, method, ctx)
        return [(int(self._ob[i]), float(self._os[i])) for i in range(max(n, 0))]

    def _no_graph(self):
        return not self._lists and self.lib.kci_vec_is_built(self._v) == 2

    def _small_exact(self):
        """True when search() should answer exactly: built, full floats in the index, and count x dim within
        exact_cells."""
        if not self._exact_ok():
            return (not self.rerank and self.exact_cells != 0 and self._halves_lib()
                    and self.lib.kci_vec_has_floats(self._v) != 1 and not self._halves()
                    and self.lib.kci_vec_is_built(self._v) != 0
                    and self._cells() <= min(self._cells_limit(), self.exact_cells_floats))
        cells = self._cells(); lim = self._cells_limit()
        if cells <= min(lim, self.exact_cells_floats):
            return True
        if (cells <= lim and self._lists and self.lib.kci_vec_is_built(self._v) == 0 and getattr(self, "_prefer", None) is None
                and self.lib.kci_vec_has_floats(self._v) == 1):
            return True
        if cells <= lim and self._halves() and self.lib.kci_vec_has_floats(self._v) != 1:
            return True
        return (cells <= lim and hasattr(self.lib, "kci_vec_exact_by_proof")
                and self.lib.kci_vec_exact_by_proof(self._v) == 1)

    def _cells(self):
        return self.lib.kci_vec_count(self._v) * self.dim

    def _cells_limit(self):
        return float("inf") if self.exact_cells is None else self.exact_cells

    def _exact_ok(self):
        """True when brute force gives this index's scores: exact_cells not 0, built, full floats kept."""
        if (self.exact_cells is not None and not self.exact_cells) or not hasattr(self.lib, "kci_vec_has_floats"):
            return False
        rows = self.lib.kci_vec_has_floats(self._v) == 1 or self._halves()
        return rows and (self.lib.kci_vec_is_built(self._v) != 0 or self._lists)

    def _halves(self):
        return self._halves_lib() and self.lib.kci_vec_has_halves(self._v) > 0

    def _halves_lib(self):
        return hasattr(self.lib, "kci_vec_has_halves")

    def search_many(self, queries, k=10, **kw):
        """Many queries at once. Returns (ids, scores): int64 / float32 arrays [nq, k], -1 / -inf (l2: +inf) where fewer than k."""
        k = _k1(k, "search_many")
        Q = np.ascontiguousarray(queries, dtype=np.float32)
        if Q.ndim == 1: Q = Q[None, :]
        fill = np.inf if self.metric == "l2" else -np.inf
        ids = np.full((len(Q), k), -1, dtype=np.int64); scores = np.full((len(Q), k), fill, dtype=np.float32)
        for i, q in enumerate(Q):
            for j, (vid, sc) in enumerate(self.search(q, k=k, **kw)):
                if vid >= 1 << 63:
                    raise ValueError(f"search_many: id {vid} does not fit its int64 answer (2**63 or more); use search()")
                ids[i, j] = vid; scores[i, j] = sc
        return ids, scores

    def knn_graph(self, k=10, exact=None, ef=None, threads=0):
        """The k nearest neighbours of every id in the index (a kNN graph), for clustering, UMAP / t-SNE, finding
        near-duplicates. Returns (ids, neighbours, scores): int64 [n], int64 [n, k], float32 [n, k]. Line i is the
        id ids[i]; neighbours[i] are its k nearest other ids, best first, with the scores search() gives (cosine,
        |q - x|^2 for "l2", q.x for "ip"). Lines are in the index's row order, which a build may change: go by ids.
        Deleted ids have no line. -1 / -inf (l2: +inf) where an id has fewer than k neighbours.
        exact: True = no neighbour is missed (the exact search for every id; the time grows with the square of the
        count), False = through the graph, which can miss some, None (default) = exact while
        count x count x dim <= 20,000,000,000,000 and the floats are kept, else the graph.
        ef: the width of the graph search (default 3200, or the calibrated width when wider). threads: 0 = all cores.
        The index must be built (build()) unless the answer is exact. Do not add, insert or delete from another
        thread during the call. For the rows of a matrix in one step, as indices and distances, see
        kci_vec.neighbors.knn_graph."""
        self._live("knn_graph")
        if not hasattr(self.lib, "kci_vec_knn_graph"):
            raise RuntimeError("this libkci_vec has no kci_vec_knn_graph; rebuild it from the current kci_vec.c")
        k = _k1(k, "knn_graph")
        if k < 1:
            raise ValueError("knn_graph: k must be 1 or more")
        if ef is not None and (not isinstance(ef, (int, np.integer)) or isinstance(ef, bool) or ef < 1 or ef > 32767):
            raise ValueError("knn_graph: ef must be a whole number from 1 to 32767")
        self._build_if_needed()
        n = int(self.lib.kci_vec_count(self._v))
        floats = hasattr(self.lib, "kci_vec_has_floats") and self.lib.kci_vec_has_floats(self._v) == 1
        if exact is None:
            exact = floats and (self._no_graph() or n * n * self.dim <= _KNN_EXACT)
        elif exact and not floats:
            raise ValueError("knn_graph: exact=True needs the floats (rerank > 0 at creation)")
        own = np.empty(max(n, 1), dtype=np.uint64); nb = np.empty((max(n, 1), k), dtype=np.uint64)
        sc = np.empty((max(n, 1), k), dtype=np.float32)
        r = self.lib.kci_vec_knn_graph(self._v, k, -1 if exact else int(ef or 0), int(threads),
                                       own.ctypes.data_as(c_u64p), nb.ctypes.data_as(c_u64p), sc.ctypes.data_as(c_f32p))
        if r < 0:
            raise RuntimeError("knn_graph: this index cannot answer (no graph: call build(), or give exact=True; "
                               "a search_only() index; or out of memory)")
        own = own[:r].view(np.int64); nb = nb[:r].view(np.int64); sc = sc[:r]
        if (own < 0).any() or (nb < -1).any():      # as search_many: an id of 2**63 or more does not fit int64
            raise ValueError("knn_graph: an id of 2**63 or more does not fit the int64 answer")
        return own, nb, sc

    def bridge(self, queries, answers, k=0, ef=0, per_node=0, passes=2, threads=0):
        """For queries that are unlike the stored vectors (text asking for images...): give a sample of such queries with
        their true nearest ids, and the graph gets edges to the answers a search missed. queries: float32 [nq, dim];
        answers: ids [nq, per_query], nearest first. k: how many of each query's answers count (0 = all given); ef:
        the width searched at (0 = k/2; it may be below k); per_node: most such
        edges a row takes (0 = M). Cosine indexes, after build(). The quantized graph is dropped: call build_qg()
        again after. Saved with the index; build() and compact() make a graph without them. Returns the number of
        edges added."""
        if not hasattr(self.lib, "kci_vec_bridge"):
            raise RuntimeError("this libkci_vec has no kci_vec_bridge (from before 2026-12-09)")
        Qs = np.ascontiguousarray(queries, dtype=np.float32); A = np.ascontiguousarray(answers, dtype=np.uint64)
        if Qs.ndim != 2 or A.ndim != 2 or len(Qs) != len(A) or Qs.shape[1] != self.dim:
            raise ValueError("queries must be [nq, dim] and answers [nq, per_query]")
        k = int(k) or A.shape[1]; ef = int(ef); pn = int(per_node)
        if ef < 0:
            raise ValueError("ef must be 0 (= k/2) or more")
        st = (C.c_uint64 * 6)(); n = 0
        for _ in range(max(1, int(passes))):
            if self.lib.kci_vec_bridge(self._v, Qs.ctypes.data, len(Qs), A.ctypes.data, A.shape[1], k, ef, pn, int(threads), st) != 0:
                raise RuntimeError("kci_vec_bridge failed (index not built? not a cosine index? out of memory?)")
            n += int(st[2]) + int(st[3])
        return n

    def learn(self, queries, answers, nclusters=0, list_cap=0, threads=0, pack=False):
        """Learn lists from a query sample, for data whose queries come from another distribution than the vectors and
        whose answers concentrate on few vectors (e.g. the queries and keys of an attention head). queries: float32
        [nq, dim]; answers: ids [nq, per_query], the (true or approximate) nearest of each query. Needs a built index
        (build() or build_lists()) and rerank > 0."""
        if not hasattr(self.lib, "kci_vec_learn"):
            raise RuntimeError("this libkci_vec has no kci_vec_learn (from before 2026-11-16)")
        Qs = np.ascontiguousarray(queries, dtype=np.float32); A = np.ascontiguousarray(answers, dtype=np.uint64)
        if Qs.ndim != 2 or A.ndim != 2 or len(Qs) != len(A) or Qs.shape[1] != self.dim:
            raise ValueError("queries must be [nq, dim] and answers [nq, per_query]")
        top5 = C.c_float(0.0)
        if self.lib.kci_vec_learn(self._v, Qs.ctypes.data, len(Qs), A.ctypes.data, A.shape[1], int(nclusters), int(list_cap),
                                  int(threads), C.byref(top5)) != 0:
            raise RuntimeError("kci_vec_learn failed (index not built? no answer id is in the index? out of memory?)")
        if pack:
            if not hasattr(self.lib, "kci_vec_learn_pack") or self.lib.kci_vec_learn_pack(self._v) != 0:
                raise RuntimeError("kci_vec_learn_pack failed (out of memory, or a libkci_vec without it)")
        return float(top5.value)

    def search_learned(self, query, k=10, nclusters=4, per_list=1000, ef=0, seeds=0, pages=0, hot=0):
        """Top-k through the learned lists: the nclusters (1..64) nearest query clusters, the first per_list vectors of
        each. ef = 0: those are scored exactly and the best k returned (fast; no fallback for a query unlike the sample).
        ef > 0: they start the graph search (needs build()), which completes what the lists miss.
        ef < 0 (after learn(pack=True)): the lists' int8 copies are scanned and only the -ef best (150 - 500) scored exactly.
        seeds > 0 (ef > 0, packed): only the `seeds` best of the int8 scan start the graph (0: every vector of the prefixes).
        pages > 0: the clusters are chosen in two stages, through the nearest `pages` groups of them (cheaper when
        nclusters is small; 0: compare with every cluster).
        hot > 0: also the first `hot` of the rows most often an answer over the whole sample (learn() keeps up to a
        quarter of the index); for the last answers the nearest lists miss, when the answers are concentrated."""
        _, q = self._qvec(query)
        for f, x in (("kci_vec_searcher_set_learned_seeds", seeds), ("kci_vec_searcher_set_learned_pages", pages),
                     ("kci_vec_searcher_set_learned_hot", hot)):
            if hasattr(self.lib, f):
                if getattr(self.lib, f)(self._searcher(), int(x)) != 0:
                    raise ValueError(f + ": negative value")
            elif x:
                raise RuntimeError(f + ": this libkci_vec does not have it")
        k = _k1(k, "search_learned"); self._fit(k)
        n = self.lib.kci_vec_search_learned(self._searcher(), q, k, int(nclusters), int(per_list), int(ef), self._ob, self._os)
        if n == -2:
            raise RuntimeError("nothing learned (call learn(); build() and compact() drop it; ef < 0 needs learn(pack=True))")
        if n < 0:
            raise RuntimeError("search_learned failed (rerank=... needed; ef > 0 needs build())")
        return [(int(self._ob[i]), float(self._os[i])) for i in range(n)]

    def vote_set(self, answers):
        """For data whose queries come from another distribution and whose answers are NOT concentrated (learn() returns
        a low share): keep the answers of a query sample, answers = ids [nq, per_query], and an int8 copy of every
        vector (dim bytes each). search_voted() then takes the numbers (0 .. nq-1) of the sample queries nearest to a
        query, which the caller finds, for instance with a second KciVec holding the sample queries. Needs a built
        index and rerank > 0. build() and compact() drop it; it is not saved."""
        if not hasattr(self.lib, "kci_vec_vote_set"):
            raise RuntimeError("this libkci_vec has no kci_vec_vote_set (from before 2026-11-17)")
        A = np.ascontiguousarray(answers, dtype=np.uint64)
        if A.ndim != 2:
            raise ValueError("answers must be [nq, per_query]")
        self.lib.kci_vec_vote_set.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_int]
        if self.lib.kci_vec_vote_set(self._v, A.ctypes.data, A.shape[0], A.shape[1]) != 0:
            raise RuntimeError("kci_vec_vote_set failed (index not built? rerank=... needed; out of memory?)")

    def vote_short(self, ids, rows):
        """Optional, after vote_set(): one short vector per stored vector (rows float32 [count, sdim], in the order of
        ids), chosen by the caller so that short query . short row orders the candidates like the score. Kept as int8;
        search_voted(short_query=...) ranks the candidates by it first. For high dimensions."""
        I = np.ascontiguousarray(ids, dtype=np.uint64); R = np.ascontiguousarray(rows, dtype=np.float32)
        if R.ndim != 2 or I.ndim != 1 or len(I) != len(R):
            raise ValueError("rows must be [count, sdim] and ids [count]")
        if not hasattr(self.lib, "kci_vec_vote_short"):
            raise RuntimeError("this libkci_vec has no kci_vec_vote_short (from before 2026-11-17)")
        self.lib.kci_vec_vote_short.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32, C.c_int]
        if self.lib.kci_vec_vote_short(self._v, I.ctypes.data, R.ctypes.data, len(I), R.shape[1]) != 0:
            raise RuntimeError("kci_vec_vote_short failed (vote_set() first; every id of the index exactly once; sdim 1..4096)")
        self._vote_sdim = R.shape[1]

    def search_voted(self, query, voters, k=10, rerank=200, short_query=None, keep=1000):
        """Top-k among the answers of the sample queries numbered in `voters` (see vote_set): the union is scanned on
        int8 copies and the `rerank` best (at most 4096) are scored exactly. With short_query (after vote_short) the
        union is ranked by the short codes first and only the `keep` best go on. No fallback for a query unlike the sample."""
        _, q = self._qvec(query)
        V = np.ascontiguousarray(voters, dtype=np.uint32).reshape(-1)
        if len(V) == 0:
            return []
        k = _k1(k, "search_voted"); self._fit(k)
        if short_query is None:
            self.lib.kci_vec_search_voted.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
            n = self.lib.kci_vec_search_voted(self._searcher(), q, V.ctypes.data, len(V), k, int(rerank), self._ob, self._os)
        else:
            qs = np.ascontiguousarray(np.reshape(short_query, -1), dtype=np.float32)
            if len(qs) != getattr(self, "_vote_sdim", -1):
                raise ValueError("short_query must have the sdim given to vote_short()")
            self.lib.kci_vec_search_voted_short.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
            n = self.lib.kci_vec_search_voted_short(self._searcher(), q, qs.ctypes.data, int(keep), V.ctypes.data, len(V), k, int(rerank), self._ob, self._os)
        if n == -2:
            raise RuntimeError("nothing set (call vote_set(); build() and compact() drop it; short_query needs vote_short())")
        if n < 0:
            raise RuntimeError("search_voted failed")
        return [(int(self._ob[i]), float(self._os[i])) for i in range(n)]

    def _auto_short(self, threads):
        share = C.c_float(0.0); a = self.auto_exact_short
        if a is True and hasattr(self.lib, "kci_vec_exact_short_auto"):
            r = self.lib.kci_vec_exact_short_auto(self._v, threads, C.byref(share))
        else:
            r = self.lib.kci_vec_exact_short_if(self._v, 0, threads, 0.8 if a is True else float(a), C.byref(share))
        if r >= 0:
            self.exact_short_share = float(share.value)

    def exact_short(self, m=0, threads=0):
        """Extra data that makes the exact answer (search_exact, and search() where it answers exactly) faster on
        vectors such as sentence embeddings. The answer does not change. m: its size in bytes a vector (0 = dim / 4);
        memory m + 8 bytes a vector. Returns a number between 0 and 1 that tells how well the data suits it: about 0.8
        and up it helps, well below it does not (call exact_short(-1) to drop the data). Kept by insert, delete,
        forget and compact. build() makes it by itself where it helps (auto_exact_short; a number in its place is the
        line for the number above, with m = dim / 4); save() writes it into the file and load() brings it back, or
        makes it for a file that has none (exact_short_m tells: 0 = none)."""
        if not hasattr(self.lib, "kci_vec_exact_short"):
            raise RuntimeError("this libkci_vec has no kci_vec_exact_short (older than 0.2.23); rebuild it")
        share = C.c_float(0.0)
        if self.lib.kci_vec_exact_short(self._v, int(m), int(threads), C.byref(share)) != 0:
            raise RuntimeError("exact_short: needs a built graph with the floats kept, 4,096 vectors or more, 8 <= m <= dim / 2")
        self.exact_short_share = float(share.value)
        return float(share.value)

    @property
    def exact_short_m(self):
        """The m of the data exact_short() made (bytes a vector); 0 when there is none."""
        if not hasattr(self.lib, "kci_vec_exact_short_m"):
            return 0
        return int(self.lib.kci_vec_exact_short_m(self._v))

    def _warn_i8(self, level):
        """without floats or halves (rerank=0) the rows are compared on their 1-byte codes: said once an index."""
        if (not getattr(self, "_warned_i8", False) and hasattr(self.lib, "kci_vec_has_floats")
                and self.lib.kci_vec_count(self._v) > 0
                and self.lib.kci_vec_has_floats(self._v) != 1 and not self._halves()):
            self._warned_i8 = True
            warnings.warn("kci_vec: this index keeps no floats (rerank=0): search() and search_exact() can miss rows "
                          "the floats would rank in; give rerank > 0 at creation for the exact answer",
                          RuntimeWarning, stacklevel=level)

    def search_exact(self, query, k=10, threads=0, filter=None):
        """The exact answer: no row is missed (ground truth, or when a miss is not acceptable). On a built index with
        the floats kept it costs less than comparing the query with every float vector and returns the same answer.
        filter: as in search(); only the ids that pass are compared, so the answer is the exact top-k under the filter
        (fewer than k when fewer ids pass). A callable filter is called from this thread only (threads is taken as 1
        then)."""
        _, q = self._qvec(query)
        self._warn_i8(3)
        k = _k1(k, "search_exact")
        cb, ctx, m, _keep = self._filter(filter)
        if m == 0:
            return []
        self._fit(k)
        if cb is not None:
            if not hasattr(self.lib, "kci_vec_search_exact_filtered"):
                raise RuntimeError("this libkci_vec has no kci_vec_search_exact_filtered (built before 2026-11-26); rebuild it")
            n = self.lib.kci_vec_search_exact_filtered(self._v, q, int(k), 1, cb, ctx, self._ob, self._os)
        else:
            n = self.lib.kci_vec_search_exact(self._v, q, int(k), int(threads), self._ob, self._os)
        if n < 0:
            raise RuntimeError("kci_vec: this index cannot give the exact answer (no floats or halves, an L2 index that "
                               "is not finished, or a query of NaN)")
        return [(int(self._ob[i]), float(self._os[i])) for i in range(n)]

    def search_within(self, query, score, filter=None, limit=None, band=0.1, min_score=None):
        """Every row at least as near as `score`, best first, none missed: score >= `score` for cosine and ip, |q - x|^2
        <= `score` for l2. No k to choose: len() of the answer is how many such rows there are ("how many past cases
        were like this one"). filter: as in search(). limit: at most this many (None = all). It asks search_exact()
        for 64 rows, then 16 times as many each time the last one still passes, so the cost follows the number of rows
        that pass. Which score marks "alike" depends on the data and the embedding model: look at the scores of a few
        known pairs first. score="auto" (cosine only): the line is put where the scores drop the most, between the
        nearest row and band below it. On Quora's duplicate questions (200 groups of 6 - 60 among 15,000 others,
        multilingual-e5-small) that gave 0.94 of the returned rows right and 0.76 of the alike rows found, the count
        off by 1 (median): as good as the best single line chosen afterwards. An index without its floats (rerank=0)
        compares the 1-byte rows: rows near the line can then be in or out by mistake (a warning says so)."""
        band = _band(band)
        if min_score is not None:
            min_score = float(min_score)
            if not np.isfinite(min_score): raise ValueError("search_within: min_score must be a finite number")
            if not isinstance(score, str): raise ValueError('search_within: min_score is for score="auto" (else give the line as score)')
        if score is None or isinstance(score, bool): raise TypeError('search_within: score is a number or "auto"')
        if limit is not None:
            limit = int(limit)
            if limit < 1: raise ValueError("search_within: limit must be 1 or more (None = all)")
        auto = isinstance(score, str)
        if auto:
            if score != "auto": raise ValueError('search_within: score is a number or "auto"')
            if self.metric != "cosine": raise ValueError('search_within: score="auto" is for cosine only')
        else:
            s = float(score)
            if not np.isfinite(s): raise ValueError("search_within: score must be a finite number")
        self._build_if_needed("search_within()")
        n = int(self.count)
        if n <= 0: return []
        th = self.exact_threads or (0 if self._cells() > _EXACT_SMALL else 1)
        if auto:
            hits = self.search_exact(query, k=min(n, 64), threads=th, filter=filter)
            if not hits or (min_score is not None and hits[0][1] < min_score): return []
            line = hits[0][1] - band
            hits = self._grow(query, lambda x: x >= line, filter, n, th, hits)
            m = sum(1 for _, x in hits if x >= line)            # the band; hits[m], if any, is the first row below it
            rows = hits[:min(m, _gap_cut([x for _, x in hits[:m + 1]]) if len(hits) > m else m)]
            if min_score is not None: rows = [r for r in rows if r[1] >= min_score]
            return rows[:limit]
        cap = n if limit is None else min(n, limit)
        near = (lambda x: x <= s) if self.metric == "l2" else (lambda x: x >= s)
        return [h for h in self._grow(query, near, filter, cap, th) if near(h[1])][:cap]

    def _grow(self, query, near, filter, cap, th, hits=None):
        """search_exact() for 64 rows, then 16 times as many, until the last row fails `near` or `cap` rows are in."""
        k = min(cap, 64)
        if hits is None: hits = self.search_exact(query, k=k, threads=th, filter=filter)
        while len(hits) >= k and near(hits[-1][1]) and k < cap:
            k = min(k * 16, cap); hits = self.search_exact(query, k=k, threads=th, filter=filter)
        return hits

    def score_exact(self, query, vectors):
        """The scores search_exact() would give these vectors if they were in the index (one row per vector, as given to
        add()): for merging vectors kept elsewhere with an answer of this index. A vector that is stored here gets the
        same score as search_exact() returns for it, so the two copies tie. A vector the index could not take (NaN;
        for l2 / ip, longer than it allows) gets NaN. Needs the floats (rerank=...)."""
        if not hasattr(self.lib, "kci_vec_score_exact"):
            raise RuntimeError("this libkci_vec has no kci_vec_score_exact (built before 2026-11-30); rebuild it")
        self.lib.kci_vec_score_exact.restype = C.c_int
        self.lib.kci_vec_score_exact.argtypes = [C.c_void_p, c_f32p, c_f32p, C.c_int, c_f32p]
        _, q = self._qvec(query)
        X, xp = _f32(np.reshape(vectors, (-1, self.dim)))
        out = np.empty(X.shape[0], dtype=np.float32)
        if X.shape[0] == 0:
            return out
        r = self.lib.kci_vec_score_exact(self._v, q, xp, int(X.shape[0]), out.ctypes.data_as(c_f32p))
        if r < 0:
            raise RuntimeError("score_exact needs the floats (rerank=...) and a query without NaN")
        return out

    # ---- incremental update (single-writer) ----
    def _row(self, vec, what):
        """A row for add() / insert(): as float32, of the index's length."""
        if not getattr(self, "_v", None):
            raise ValueError("kci_vec: the index is closed")
        a = np.ascontiguousarray(np.reshape(vec, -1), dtype=np.float32)
        if a.size != self.dim:
            raise ValueError(f"{what}: the vector has {a.size} numbers, the index {self.dim}")
        return a, a.ctypes.data_as(c_f32p)

    def insert(self, id, vec):
        _, p = self._row(vec, "insert")
        if hasattr(self.lib, "kci_vec_is_built") and self.lib.kci_vec_is_built(self._v) == 0 and not self._lists:
            raise RuntimeError("insert: the index is not built yet; use add() / add_many() and then build() (insert() adds "
                               "to a built index without building again)")
        r = self.lib.kci_vec_insert(self._v, _id1(id, "insert"), p)
        if r < 0 and not np.isfinite(_).all():
            raise ValueError(f"insert: the vector of id {id} has a NaN or an infinity")
        if r == -2:
            raise RuntimeError("insert requires rerank=… (retained floats)")
        if r < 0:
            raise RuntimeError("insert failed" + (" (l2: longer or much shorter than the vectors at the build?)" if self.metric == "l2" else
                                                " (ip: longer than the longest vector at the build?)" if self.metric == "ip" else ""))
        self._dirty = True
        self.qg = False
        return r

    def delete(self, id):
        if not getattr(self, "_v", None):
            raise ValueError("kci_vec: the index is closed")
        i = _id1(id, "delete")
        self._build_if_needed("delete()")
        if hasattr(self.lib, "kci_vec_is_search_only") and self.lib.kci_vec_is_search_only(self._v):
            raise RuntimeError("delete: the index is search-only (shrink() / search_only()); change the full index instead")
        return self.lib.kci_vec_delete(self._v, i) == 0

    def forget(self, ids):
        """Take these ids out for good: one id or a list. Returns how many were there. delete() keeps the vector, marked,
        in memory and in every file saved afterwards until compact(); after forget() it is in neither. What stays is
        their share in numbers that describe all rows together (the int8 scale, the mean, the codebooks of
        build_lists(), the directions of exact_short())."""
        self._live("forget")
        a = [ids] if isinstance(ids, (int, np.integer)) else ids if isinstance(ids, np.ndarray) else list(ids)
        a = np.ascontiguousarray(_ids_u64(a, len(a), "forget"))
        if not hasattr(self.lib, "kci_vec_forget_many"):
            raise RuntimeError("this libkci_vec has no kci_vec_forget_many (built before 2026-12-18); rebuild it")
        if hasattr(self.lib, "kci_vec_is_search_only") and self.lib.kci_vec_is_search_only(self._v):
            raise RuntimeError("forget: the index is search-only (shrink() / search_only()); change the full index instead")
        if len(a) == 0:
            return 0
        self._build_if_needed("forget()")
        r = self.lib.kci_vec_forget_many(self._v, a.ctypes.data_as(C.POINTER(C.c_uint64)), len(a))
        self._searcher(reset=True)
        if r == -2:
            raise RuntimeError("forget: this index cannot drop single vectors (float_mmap(), or lists without the floats); "
                               "build it again without them")
        if r < 0:
            raise MemoryError("forget failed")
        if r:
            self._dirty = True
            self.qg = False
        return r

    def compact(self):
        self._live("compact")
        n = self.lib.kci_vec_compact(self._v); self.qg = False; self._searcher(reset=True); return n
    def float_mmap(self, path): return self.lib.kci_vec_float_mmap(self._v, _fs(path)) == 0

    # ---- persistence (encrypted at rest if key given: AES-256-CTR + AES-256-CMAC) ----
    def save(self, path, key=None):
        """Write the index to `path`; key (a passphrase, bytes or str) encrypts it. Returns True, or raises."""
        if not getattr(self, "_v", None):
            raise ValueError("kci_vec: the index is closed")
        key = _key_bytes(key)
        kp = (C.c_char_p(key), len(key)) if key else (None, 0)
        if self.lib.kci_vec_save(self._v, _fs(path), kp[0], kp[1]) != 0:
            raise RuntimeError(f"save failed: cannot write {os.fspath(path)!r}")
        return True

    @classmethod
    def load(cls, path, key=None, rerank=100, exact_short=True):
        """Wrong key, damaged or altered file -> RuntimeError. rerank: the default shortlist for search (the file does
        not carry it). exact_short: a file without the data of exact_short() gets it here when it helps, as build()
        does; this can add seconds to the load, and save() afterwards writes it into the file. False or 0: leave the
        index as the file has it."""
        lib = _lib()
        key = _key_bytes(key)
        if key and _file_encrypted(path) is False:
            raise RuntimeError("load failed: a key was given but the file is not encrypted (it may have been replaced)")
        kp = (C.c_char_p(key), len(key)) if key else (None, 0)
        h = lib.kci_vec_load(_fs(path, True), kp[0], kp[1])
        if not h:
            raise RuntimeError("load failed (wrong key, damaged file, or file missing)")
        v = cls(lib.kci_vec_dim(h), _handle=h, rerank=rerank)
        v.qg = hasattr(lib, "kci_vec_qg_bytes") and lib.kci_vec_qg_bytes(h) > 0
        # the file carries the lists when they were built; a probe tells which path is available
        try:
            s = lib.kci_vec_searcher_new(h); z = np.zeros(v.dim, dtype=np.float32)
            v._lists = lib.kci_vec_search_ivf(s, z.ctypes.data_as(c_f32p), 1, 1, 1, v._ob, v._os) >= 0
            lib.kci_vec_searcher_free(s)
        except Exception:
            v._lists = False
        if not v._lists and v.lib.kci_vec_is_built(h) == 2:
            v.__dict__["_graph"] = False            # built again after add() as it was saved
        v.auto_exact_short = exact_short
        if (exact_short and hasattr(lib, "kci_vec_exact_short_if") and v.exact_short_m == 0 and v.dim >= 32
                and v._small_exact() and lib.kci_vec_exact_by_proof(h) == 1):
            v._auto_short(0)
        return v

    def save_image(self, path):
        """Write the index as a read-only image (kci_vec_image_save): a flat, plaintext file that KciVec.attach() opens
        without parsing or copying. It carries the rows, the floats, the lists, and for an index with a graph the
        graph, the quantized graph (build_qg) and the halves (half_floats). Not encrypted: for an encrypted file use
        save(path, key). For the machine that wrote it (byte order). Returns True, or raises."""
        if not hasattr(self.lib, "kci_vec_image_save"):
            raise RuntimeError("this libkci_vec has no kci_vec_image_save (rebuild the library)")
        if self.lib.kci_vec_image_save(self._v, _fs(path)) != 0:
            raise RuntimeError("kci_vec_image_save failed (cannot write the file, or the floats are mapped from a file)")
        return True

    @classmethod
    def attach(cls, path, rerank=100):
        """Anything that writes (add, insert, delete, build, build_qg...) fails or is refused. rerank: the default
        shortlist for search, as in load(). Missing, damaged or foreign file -> RuntimeError."""
        lib = _lib()
        if not hasattr(lib, "kci_vec_attach"):
            raise RuntimeError("this libkci_vec has no kci_vec_attach (rebuild the library)")
        h = lib.kci_vec_attach(_fs(path, True))
        if not h:
            raise RuntimeError("attach failed (file missing, not an image, or damaged)")
        v = cls(lib.kci_vec_dim(h), _handle=h, rerank=rerank)
        v.attached = True
        try:
            s = lib.kci_vec_searcher_new(h); z = np.zeros(v.dim, dtype=np.float32)
            v._lists = lib.kci_vec_search_ivf(s, z.ctypes.data_as(c_f32p), 1, 1, 1, v._ob, v._os) >= 0
            lib.kci_vec_searcher_free(s)
        except Exception:
            v._lists = False
        v.qg = hasattr(lib, "kci_vec_qg_bytes") and lib.kci_vec_qg_bytes(h) > 0
        return v

    def half_floats(self):
        """Turn the retained floats into 16-bit halves (kci_vec_half_floats): half the memory for them, and
        search_rerank's float pass reads half as much (cosine scores within 1e-4 of the floats'; inner-product / L2
        scores are off by the same relative amount). One way; afterwards the index is as one without floats for
        everything but search_rerank (no insert, a save has no floats). Call after build() and build_qg()."""
        if not hasattr(self.lib, "kci_vec_half_floats"):
            raise RuntimeError("this libkci_vec has no kci_vec_half_floats (rebuild the library)")
        if self.lib.kci_vec_half_floats(self._v) != 0:
            raise RuntimeError("kci_vec_half_floats failed (needs a built index with floats kept in RAM)")

    def byte_floats(self):
        """Turn the retained floats into rows of 1 byte a coordinate (kci_vec_byte_floats), in place of half_floats():
        half the memory of the halves. One way, as half_floats()."""
        if not hasattr(self.lib, "kci_vec_byte_floats"):
            raise RuntimeError("this libkci_vec has no kci_vec_byte_floats (rebuild the library)")
        if self.lib.kci_vec_byte_floats(self._v) != 0:
            raise RuntimeError("kci_vec_byte_floats failed (needs a built index with floats kept in RAM)")

    def shrink(self, low_bits=4, code_dims=0, gate_dims=0, threads=0):
        """Make the index as small as it gets, for searching only (kci_vec_shrink). Call after build(); it builds the
        quantized graph in its memory-first form itself. One way: afterwards only searches work (with a filter too):
        nothing can be added, deleted or rebuilt, so keep a save() of the full index if that may be needed. save()
        then writes the small index and load() gives it back as it is. Needs rerank > 0 at creation and at least 10
        dimensions."""
        if not hasattr(self.lib, "kci_vec_shrink"):
            raise RuntimeError("this libkci_vec has no kci_vec_shrink (rebuild the library)")
        d = int(self.lib.kci_vec_dim(self._v))
        if low_bits not in (2, 4):
            raise ValueError("low_bits must be 2 or 4")
        if d < 10:
            raise ValueError("shrink() needs vectors of at least 10 dimensions")
        cd = int(code_dims) or max(8, (d * 3 // 8 if d >= 1000 else d * 2 // 3) // 2 * 2)
        self.build_qg(code_dims=cd, gate_dims=int(gate_dims) or max(8, cd // 4 // 2 * 2), residual=True, threads=threads)
        if self.lib.kci_vec_shrink(self._v, int(low_bits), int(threads)) != 0:
            raise RuntimeError("kci_vec_shrink failed (needs a built index with the floats kept in RAM: rerank > 0; no lists; out of memory?)")
        self._searcher(reset=True)

    def search_only(self):
        """Give up what a quantized-graph search does not read — the int8 rows and the plain graph's layer-0 links
        (kci_vec_search_only) — for an index that will only be searched. Needs build(), build_qg() and an exact pass
        (half_floats(), or rerank > 0 at creation)."""
        if not hasattr(self.lib, "kci_vec_search_only"):
            raise RuntimeError("this libkci_vec has no kci_vec_search_only (rebuild the library)")
        if self.lib.kci_vec_search_only(self._v) != 0:
            raise RuntimeError("kci_vec_search_only failed (needs a built index with a quantized graph and halves or floats; no lists)")
        self._searcher(reset=True)

    def plain_bytes(self):
        """Plaintext bytes of the index in RAM, by kind (kci_vec_plain_bytes): codes, floats, derived (centroids,
        codebooks), graph, ids, total. Allocated sizes; the last query in a searcher is not counted."""
        out = (C.c_uint64 * 6)()
        if not hasattr(self.lib, "kci_vec_plain_bytes") or self.lib.kci_vec_plain_bytes(self._v, out) != 0:
            raise RuntimeError("kci_vec_plain_bytes not available")
        return dict(zip(("codes", "floats", "derived", "graph", "ids", "total"), (int(x) for x in out)))
    @property
    def count(self): return self.lib.kci_vec_count(self._v)

    def dup_stats(self):
        """How many rows are exact copies of another row (a built index; kci_vec_dup_stats): a dict with rows, groups (of
        2 or more identical rows), rows_in_groups, largest, groups_over_m0 (larger than the layer-0 neighbour list)
        and distinct."""
        if not hasattr(self.lib, "kci_vec_dup_stats"):
            raise RuntimeError("this libkci_vec has no kci_vec_dup_stats; rebuild it from the current kci_vec.c")
        out = (C.c_uint64 * 8)()
        if self.lib.kci_vec_dup_stats(self._v, out) != 0:
            raise RuntimeError("dup_stats: the index is not built (or its int8 rows were given up: search_only)")
        return dict(rows=out[0], groups=out[1], rows_in_groups=out[2], largest=out[3], groups_over_m0=out[4], distinct=out[5],
                    ids_beside_rows=out[6], rows_with_company=out[7])     # the last two: with dedup=True
    def is_built(self): return self.lib.kci_vec_is_built(self._v) != 0
    @property
    def has_lists(self): return self._lists

    def close(self):
        if self.__dict__.get("_slock") is not None and getattr(self, "_v", None): self._free_searchers()
        if getattr(self, "_v", None): self.lib.kci_vec_free(self._v); self._v = None
    def __del__(self):
        try: self.close()
        except Exception: pass
