/*
 test_edges.c — the borders: an empty index, 1 row, k larger than the count, k 0, odd dimensions, a zero or NaN
 * vector, every row deleted, a save file cut at every length.
 *
 *   gcc -O2 -march=native -I. tests/test_edges.c kci_vec.c -lpthread -lm -o test_edges
 *   gcc -O1 -g -fsanitize=address,undefined -march=native -I. tests/test_edges.c kci_vec.c -lpthread -lm -o test_edges_asan
 */
#include "kci_vec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_fail, g_checks;
#define CHECK(c, ...) do { g_checks++; if (!(c)) { g_fail++; if (g_fail <= 60) { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint32_t g_seed = 12345;
static float rnd(void) { g_seed = g_seed * 1664525u + 1013904223u; return (float)((g_seed >> 8) & 0xFFFF) / 65536.0f - 0.5f; }
static const char *MN[3] = { "cos", "l2", "ip" };
static KciVec *make(int metric, int dim) {
    return metric == 0 ? kci_vec_new(dim, 16, 100) : metric == 1 ? kci_vec_new_l2(dim, 16, 100, 0.0f) : kci_vec_new_ip(dim, 16, 100, 0.0f);
}
static int pass_all(uint64_t id, void *ctx) { (void)id; (void)ctx; return 1; }
static int pass_none(uint64_t id, void *ctx) { (void)id; (void)ctx; return 0; }
static int pass_even(uint64_t id, void *ctx) { (void)ctx; return (id & 1) == 0; }

/* the answer of one search: within the bounds, ids stored (1000 .. 1000 + n - 1, or `extra`) and distinct */
static void sane(const char *what, const char *tag, int got, int k, int live, const uint64_t *ids, int n, int want_exact) {
    CHECK(got <= (k < live ? k : live) || got < 0, "%s %s: %d results for k %d, live %d", tag, what, got, k, live);
    CHECK(got >= -2, "%s %s: returned %d", tag, what, got);
    if (want_exact && k >= 0) CHECK(got == (k < live ? k : live), "%s %s: %d results, expected %d (k %d, live %d)", tag, what, got, k < live ? k : live, k, live);
    for (int a = 0; a < got; a++) {
        CHECK(ids[a] >= 1000 && ids[a] < (uint64_t)(1000 + n + 4), "%s %s: id %llu was never stored", tag, what, (unsigned long long)ids[a]);
        for (int b = 0; b < a; b++) CHECK(ids[a] != ids[b], "%s %s: id %llu twice", tag, what, (unsigned long long)ids[a]);
    }
}
static const int KS[] = { 0, 1, 2, 5, 9, 12, 50 }, EFS[] = { 0, 1, 10 };
static void all_searches(KciVec *v, const char *tag, const float *q, int n, int live, int built) {
    uint64_t ids[64]; float sc[64]; KciVecSearcher *s = kci_vec_searcher_new(v);
    CHECK(s != NULL || !built, "%s: no searcher", tag);
    for (size_t ki = 0; ki < sizeof KS / sizeof KS[0]; ki++) {
        int k = KS[ki], g;
        g = kci_vec_search_exact(v, q, k, 1, ids, sc); sane("exact", tag, g, k, live, ids, n, 1);
        g = kci_vec_search_exact(v, q, k, 3, ids, NULL); sane("exact 3 threads", tag, g, k, live, ids, n, 1);
        g = kci_vec_search_exact_filtered(v, q, k, 1, pass_none, NULL, ids, sc); CHECK(g <= 0, "%s exact, nothing passes: %d", tag, g);
        g = kci_vec_search_exact_filtered(v, q, k, 1, pass_all, NULL, ids, sc); sane("exact, all pass", tag, g, k, live, ids, n, 1);
        g = kci_vec_search_exact_filtered(v, q, k, 1, pass_even, NULL, ids, sc); sane("exact, even ids", tag, g, k, live, ids, n, 0);
        for (int a = 0; a < g; a++) CHECK((ids[a] & 1) == 0, "%s exact, even ids: got %llu", tag, (unsigned long long)ids[a]);
        for (size_t ei = 0; ei < sizeof EFS / sizeof EFS[0]; ei++) {
            int ef = EFS[ei], full = built && ef >= 10 && k <= 10;      /* a graph of <= 9 rows must give every row at ef 10 */
            g = kci_vec_search(v, q, k, ef, ids, sc); sane("search", tag, g, k, live, ids, n, full);
            if (!built) CHECK(g < 0 || live == 0 || k == 0, "%s search before the build returned %d", tag, g);
            if (!s) continue;
            g = kci_vec_search_r(s, q, k, ef, ids, sc); sane("search_r", tag, g, k, live, ids, n, full);
            g = kci_vec_search_r(s, q, k, ef, ids, NULL); sane("search_r, no scores", tag, g, k, live, ids, n, full);
            g = kci_vec_search_rerank(s, q, k, ef, ef, ids, sc); sane("rerank", tag, g, k, live, ids, n, full);
            g = kci_vec_search_rerank(s, q, k, ef, 0, ids, sc); sane("rerank, rerank_n 0", tag, g, k, live, ids, n, 0);
            g = kci_vec_search_rerank(s, q, k, ef, 1000, ids, sc); sane("rerank, rerank_n 1000", tag, g, k, live, ids, n, full);
            g = kci_vec_search_filtered(s, q, k, ef, ef, pass_all, NULL, ids, sc); sane("filtered, all pass", tag, g, k, live, ids, n, 0);
            g = kci_vec_search_filtered(s, q, k, ef, 0, pass_none, NULL, ids, sc); CHECK(g <= 0, "%s filtered, nothing passes: %d", tag, g);
            g = kci_vec_search_filtered(s, q, k, ef, ef, pass_even, NULL, ids, sc); sane("filtered, even ids", tag, g, k, live, ids, n, 0);
            for (int a = 0; a < g; a++) CHECK((ids[a] & 1) == 0, "%s filtered, even ids: got %llu", tag, (unsigned long long)ids[a]);
        }
    }
    if (s) kci_vec_searcher_free(s);
}
static long file_size(const char *p) { FILE *f = fopen(p, "rb"); if (!f) return -1; fseek(f, 0, SEEK_END); long n = ftell(f); fclose(f); return n; }

static void one(int metric, int dim, int n) {
    char tag[64]; snprintf(tag, sizeof tag, "[%s dim %d n %d]", MN[metric], dim, n);
    KciVec *v = make(metric, dim); CHECK(v != NULL, "%s: new failed", tag); if (!v) return;
    float *X = malloc(sizeof(float) * (size_t)dim * (size_t)(n + 4)), *q = malloc(sizeof(float) * (size_t)dim);
    for (int i = 0; i < (n + 4) * dim; i++) X[i] = rnd();
    for (int j = 0; j < dim; j++) q[j] = rnd();
    CHECK(kci_vec_keep_float(v, 1) == 0, "%s: keep_float", tag);
    CHECK(kci_vec_count(v) == 0 && kci_vec_dim(v) == dim && !kci_vec_is_built(v), "%s: a new index is not empty", tag);
    all_searches(v, tag, q, n, 0, 0);                                     /* nothing added */
    for (int i = 0; i < n; i++) CHECK(kci_vec_add(v, 1000 + (uint64_t)i, X + (size_t)i * dim) == i + 1, "%s: add %d", tag, i);
    CHECK(kci_vec_count(v) == (uint32_t)n, "%s: count %u", tag, kci_vec_count(v));
    all_searches(v, tag, q, n, n, 0);                                     /* added, not built */
    int rc = kci_vec_build(v, 2, NULL); CHECK(rc == 0 || n == 0, "%s: build returned %d", tag, rc);
    int built = kci_vec_is_built(v); CHECK(built || n == 0, "%s: not built after the build", tag);
    all_searches(v, tag, q, n, n, built);
    if (n > 0 && built && metric != 2 && dim >= 3) {                      /* a stored vector finds itself (not so for the inner product: a longer row can score higher; in 1 - 2 dims rows tie) */
        uint64_t id = 0; float sc = 0;
        CHECK(kci_vec_search_exact(v, X, 1, 1, &id, &sc) == 1 && id == 1000, "%s: row 0 does not find itself (exact): %llu", tag, (unsigned long long)id);
        CHECK(kci_vec_search(v, X, 1, 10, &id, &sc) == 1 && id == 1000, "%s: row 0 does not find itself (graph): %llu", tag, (unsigned long long)id);
    }
    /* save and load, with and without a key; a file cut at any length does not load with a key */
    const uint8_t key[] = "edges-test-key"; const char *path = "_edges.kv", *cut = "_edges_cut.kv";
    for (int enc = 0; enc < 2; enc++) {
        if (enc && dim != 3 && dim != 16 && dim != 257) continue;
        rc = kci_vec_save(v, path, enc ? key : NULL, enc ? (int)sizeof key - 1 : 0);
        if (rc != 0) { CHECK(n == 0 || !built, "%s: save (%s) returned %d", tag, enc ? "key" : "plain", rc); continue; }
        KciVec *w = kci_vec_load(path, enc ? key : NULL, enc ? (int)sizeof key - 1 : 0);
        CHECK(w != NULL, "%s: the saved file (%s) does not load", tag, enc ? "key" : "plain");
        if (w) {
            CHECK(kci_vec_count(w) == (uint32_t)n && kci_vec_dim(w) == dim, "%s: loaded count %u dim %d", tag, kci_vec_count(w), kci_vec_dim(w));
            char t2[80]; snprintf(t2, sizeof t2, "%s loaded", tag); all_searches(w, t2, q, n, n, kci_vec_is_built(w));
            if (n > 0) { uint64_t a = 0, b = 1; kci_vec_search_exact(v, q, 1, 1, &a, NULL); kci_vec_search_exact(w, q, 1, 1, &b, NULL); CHECK(a == b, "%s: best row differs after the load", tag); }
            kci_vec_free(w);
        }
        if (enc) { CHECK(kci_vec_load(path, (const uint8_t *)"wrong", 5) == NULL, "%s: a wrong key loads", tag); CHECK(kci_vec_load(path, NULL, 0) == NULL, "%s: no key loads an encrypted file", tag); }
        long sz = file_size(path); uint8_t *buf = malloc((size_t)sz + 16); FILE *f = fopen(path, "rb"); size_t rd = fread(buf, 1, (size_t)sz, f); fclose(f);
        if (rd == (size_t)sz && n <= 5 && (enc ? (dim == 16 && n >= 1) : dim <= 33)) {
            long step = enc ? sz / 60 + 1 : (sz > 4000 ? sz / 997 + 1 : 1);
            for (long len = 0; len < sz; len += (enc && len >= 48 && len < sz - 48) ? step : 1) {
                f = fopen(cut, "wb"); fwrite(buf, 1, (size_t)len, f); fclose(f);
                w = kci_vec_load(cut, enc ? key : NULL, enc ? (int)sizeof key - 1 : 0);
                CHECK(w == NULL, "%s: a file cut to %ld of %ld bytes (%s) loads", tag, len, sz, enc ? "key" : "plain");
                if (w) kci_vec_free(w);
            }
            if (enc) for (long pos = 0; pos < sz; pos += (sz / 23 + 1)) {       /* one flipped bit */
                buf[pos] ^= 0x10; f = fopen(cut, "wb"); fwrite(buf, 1, (size_t)sz, f); fclose(f); buf[pos] ^= 0x10;
                w = kci_vec_load(cut, key, (int)sizeof key - 1); CHECK(w == NULL, "%s: a file with byte %ld altered loads", tag, pos); if (w) kci_vec_free(w);
            }
        }
        free(buf);
    }
    remove(path); remove(cut);
    if (built && n > 0) {
        /* odd vectors: all zero, NaN, huge. No crash, the bounds hold. */
        float *z = calloc((size_t)dim, sizeof(float)), *bad = malloc(sizeof(float) * (size_t)dim), *big = malloc(sizeof(float) * (size_t)dim);
        for (int j = 0; j < dim; j++) { bad[j] = (j & 1) ? NAN : INFINITY; big[j] = 3.0e38f; }
        char t2[128];
        snprintf(t2, sizeof t2, "%s zero query", tag); all_searches(v, t2, z, n, n, 1);
        snprintf(t2, sizeof t2, "%s NaN query", tag);
        { uint64_t ids[64]; float sc[64]; KciVecSearcher *s = kci_vec_searcher_new(v); int g;
          g = kci_vec_search_exact(v, bad, 5, 1, ids, sc); sane("exact", t2, g, 5, n, ids, n, 0);
          g = kci_vec_search_rerank(s, bad, 5, 10, 10, ids, sc); sane("rerank", t2, g, 5, n, ids, n, 0);
          g = kci_vec_search_r(s, big, 5, 10, ids, sc); sane("search_r huge", t2, g, 5, n, ids, n, 0);
          g = kci_vec_search_exact(v, big, 5, 1, ids, sc); sane("exact huge", t2, g, 5, n, ids, n, 0);
          kci_vec_searcher_free(s); }
        /* insert, then delete every row: searches return nothing; compact leaves an empty index that takes rows again */
        CHECK(kci_vec_delete(v, 999999) == -1, "%s: deleting an unknown id did not fail", tag);
        /* L2 and the inner product fix the range of lengths at the first build (kci_vec.h): with few rows another vector may not fit, -1 is right there */
        int64_t ir = kci_vec_insert(v, 1000 + (uint64_t)n, X + (size_t)n * dim); CHECK(ir == n + 1 || (metric != 0 && ir == -1), "%s: insert returned %lld", tag, (long long)ir);
        int live = n + (ir > 0); snprintf(t2, sizeof t2, "%s +1 inserted", tag); all_searches(v, t2, q, n, live, 1);
        ir = kci_vec_insert(v, 1000 + (uint64_t)n + 1, z);                 /* a zero vector: taken or refused, not a crash */
        if (ir > 0) live++;
        ir = kci_vec_insert(v, 1000 + (uint64_t)n + 2, bad);
        CHECK(ir == -1, "%s: a vector of NaN and inf was inserted (%lld)", tag, (long long)ir);
        if (ir > 0) live++;
        snprintf(t2, sizeof t2, "%s after odd inserts", tag); { uint64_t ids[64]; int g = kci_vec_search_exact(v, q, 50, 1, ids, NULL); sane("exact", t2, g, 50, live, ids, n, 0); }
        int del = 0; for (int i = 0; i < n + 3; i++) del += kci_vec_delete(v, 1000 + (uint64_t)i) == 0;
        CHECK(del == live, "%s: deleted %d of %d live rows", tag, del, live);
        { int d2 = kci_vec_delete(v, 1000); CHECK(d2 == 0 || d2 == -1, "%s: deleting a row twice returned %d", tag, d2); }   /* a tombstone is still known: 0 */
        snprintf(t2, sizeof t2, "%s all deleted", tag); all_searches(v, t2, q, n, 0, 1);
        uint32_t c = kci_vec_compact(v); CHECK(c == 0, "%s: compact of an all-deleted index left %u", tag, c);
        snprintf(t2, sizeof t2, "%s compacted empty", tag); all_searches(v, t2, q, n, 0, kci_vec_is_built(v));
        free(z); free(bad); free(big);
    }
    kci_vec_free(v); free(X); free(q);
}
static void nan_row(int metric) {
    int dim = 16, N = 2000; KciVec *v = make(metric, dim); float x[16], bad[16]; uint64_t id; int hit = 0; uint32_t seed0 = g_seed;
    kci_vec_keep_float(v, 1);
    for (int i = 0; i < N; i++) { for (int j = 0; j < dim; j++) x[j] = rnd(); kci_vec_add(v, 1000 + (uint64_t)i, x); }
    for (int j = 0; j < dim; j++) bad[j] = x[j];
    bad[3] = NAN; CHECK(kci_vec_add(v, 5000, bad) == -1, "%s: add took a vector with a NaN", MN[metric]);
    bad[3] = -INFINITY; CHECK(kci_vec_add(v, 5001, bad) == -1, "%s: add took a vector with an infinity", MN[metric]);
    CHECK(kci_vec_count(v) == (uint32_t)N, "%s: count %u after the refused adds", MN[metric], kci_vec_count(v));
    CHECK(kci_vec_build(v, 1, NULL) == 0, "%s: build", MN[metric]);
    CHECK(kci_vec_set_float(v, 1000, bad) == -1, "%s: set_float took an infinity", MN[metric]);
    g_seed = seed0;
    for (int i = 0; i < N; i++) { for (int j = 0; j < dim; j++) x[j] = rnd(); hit += kci_vec_search_exact(v, x, 1, 1, &id, NULL) == 1 && id == 1000u + (unsigned)i; }
    if (metric != 2) CHECK(hit == N, "%s: %d of %d stored vectors find themselves", MN[metric], hit, N);   /* inner product: a longer row can score higher */
    kci_vec_free(v);
}
/* the other kinds of index on a handful of rows: lists, the quantized graph, calibrate, judge */
static void small_kinds(int metric, int n) {
    int dim = 32; char tag[64]; snprintf(tag, sizeof tag, "[%s kinds n %d]", MN[metric], n);
    KciVec *v = make(metric, dim); float *X = malloc(sizeof(float) * (size_t)dim * (size_t)(n + 1)); uint64_t ids[64]; float sc[64];
    for (int i = 0; i < (n + 1) * dim; i++) X[i] = rnd();
    kci_vec_keep_float(v, 1); for (int i = 0; i < n; i++) kci_vec_add(v, 1000 + (uint64_t)i, X + (size_t)i * dim);
    int rc = kci_vec_build(v, 1, NULL); (void)rc;
    float r = 0; int ef = kci_vec_calibrate(v, 10, 0, 0, 0, 1, &r); CHECK(ef >= -1, "%s: calibrate returned %d", tag, ef);
    float gain = 0; int j = kci_vec_judge(v, 10, 0.95f, 0, &gain); CHECK(j >= -2 && j <= 1, "%s: judge returned %d", tag, j);
    KciVecSearcher *s = kci_vec_searcher_new(v);
    if (s) { int g = kci_vec_search_rerank(s, X, 10, 0, 10, ids, sc); sane("rerank after judge", tag, g, 10, n, ids, n, 0); kci_vec_searcher_free(s); }
    kci_vec_judge_off(v);
    rc = kci_vec_build_qg(v, 0, 1);
    s = kci_vec_searcher_new(v);
    if (s) { kci_vec_searcher_set_qg(s, 1);
        for (int k = 0; k <= 12; k += 4) { int g = kci_vec_search_rerank(s, X, k, 10, 20, ids, sc); sane("quantized graph", tag, g, k, n, ids, n, 0); }
        kci_vec_searcher_free(s); }
    rc = kci_vec_build_ivf(v, 0, 1);
    s = kci_vec_searcher_new(v);
    if (s) { for (int k = 0; k <= 12; k += 4) { int g = kci_vec_search_ivf(s, X, k, 4, 20, ids, sc); sane("lists", tag, g, k, n, ids, n, 0); }
        int g = kci_vec_search_ivf(s, X, 5, 0, 0, ids, sc); sane("lists, nprobe 0", tag, g, 5, n, ids, n, 0);
        g = kci_vec_search_ivf(s, X, 5, 100000, 100000, ids, sc); sane("lists, nprobe huge", tag, g, 5, n, ids, n, 0);
        kci_vec_searcher_free(s); }
    kci_vec_free(v); free(X);
}
int main(void) {
    static const int DIMS[] = { 1, 2, 3, 7, 16, 33, 100, 257 }, NS[] = { 0, 1, 2, 5, 9 };
    /* arguments that must be refused, not crash */
    CHECK(kci_vec_new(0, 16, 100) == NULL, "dim 0 gives an index");
    CHECK(kci_vec_new(-3, 16, 100) == NULL, "dim -3 gives an index");
    CHECK(kci_vec_load("_no_such_file_.kv", NULL, 0) == NULL, "a missing file loads");
    { FILE *f = fopen("_edges_empty.kv", "wb"); fclose(f); CHECK(kci_vec_load("_edges_empty.kv", NULL, 0) == NULL, "an empty file loads");
      CHECK(kci_vec_load("_edges_empty.kv", (const uint8_t *)"k", 1) == NULL, "an empty file loads with a key"); remove("_edges_empty.kv"); }
    kci_vec_free(NULL); kci_vec_searcher_free(NULL);
    for (int m = 0; m < 3; m++)
        for (size_t d = 0; d < sizeof DIMS / sizeof DIMS[0]; d++)
            for (size_t i = 0; i < sizeof NS / sizeof NS[0]; i++) { int before = g_fail; one(m, DIMS[d], NS[i]); if (g_fail != before) printf("  ^ %s dim %d n %d: %d failures\n", MN[m], DIMS[d], NS[i], g_fail - before); }
    for (int m = 0; m < 3; m++) nan_row(m);
    for (int m = 0; m < 3; m++) { static const int N2[] = { 0, 1, 3, 9, 40 }; for (size_t i = 0; i < 5; i++) small_kinds(m, N2[i]); }
    printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "OK", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
