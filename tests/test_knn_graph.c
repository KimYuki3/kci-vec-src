/*
 test_knn_graph.c — kci_vec_knn_graph: the k nearest neighbours of every stored id .
 * Checked against brute force done here in double, for cosine, L2 and inner product:
 *   - ef < 0 (exact): every line holds the true k best (by score, ties allowed), best first, never the id itself
 *   - ef = 0 (the graph): the share of the true neighbours found is printed and must be high
 *   - 1 thread and 8 threads give the same bytes
 *   - k larger than the number of ids pads the line; deleted ids have no line and are nobody's neighbour
 *   - kci_vec_set_dedup: every id has a line, the ids that share its vector come first
 *   - an index without floats, an index that is not built, bad arguments
 * build: gcc -O2 -march=native -I. tests/test_knn_graph.c kci_vec.c -lpthread -lm -o test_knn_graph
 */
#include "kci_vec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0x1234567887654321ull;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static double gauss(void) { double u = rnd() + 1e-12, w = rnd(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * w); }
static const char *MN[3] = { "cosine", "l2", "ip" };

static KciVec *mk(int metric, int dim) {
    return metric == 0 ? kci_vec_new(dim, 16, 200) : metric == 1 ? kci_vec_new_l2(dim, 16, 200, 0.0f) : kci_vec_new_ip(dim, 16, 200, 0.0f);
}
/* clustered rows; cosine rows of length 1, the others of lengths 0.7 .. 1.3 */
static float *rows(int n, int dim, int metric) {
    int nc = 40; float *c = malloc(sizeof(float) * (size_t)nc * dim), *x = malloc(sizeof(float) * (size_t)n * dim);
    for (int i = 0; i < nc * dim; i++) c[i] = (float)gauss();
    for (int i = 0; i < n; i++) {
        int a = (int)(rnd() * nc); double s = 0; float *r = x + (size_t)i * dim;
        for (int d = 0; d < dim; d++) { r[d] = c[a * dim + d] + 0.7f * (float)gauss(); s += (double)r[d] * r[d]; }
        double f = (metric == 0 ? 1.0 : 0.7 + 0.6 * rnd()) / sqrt(s);
        for (int d = 0; d < dim; d++) r[d] = (float)(r[d] * f);
    }
    free(c); return x;
}
/* the score the index reports, larger = better for cosine / ip, smaller = better for l2 */
static double score(const float *a, const float *b, int dim, int metric) {
    double s = 0;
    if (metric == 1) { for (int d = 0; d < dim; d++) { double t = (double)a[d] - b[d]; s += t * t; } return s; }
    for (int d = 0; d < dim; d++) s += (double)a[d] * b[d];
    return s;
}
static int better(double a, double b, int metric) { return metric == 1 ? a < b : a > b; }
/* the true k-th best score of row i among the rows with live[j] != 0, j != i; *cnt = how many rows beat `than` */
static double kth_best(const float *x, const char *live, int n, int dim, int metric, int i, int k, double *buf) {
    int m = 0;
    for (int j = 0; j < n; j++) if (j != i && (!live || live[j])) buf[m++] = score(x + (size_t)i * dim, x + (size_t)j * dim, dim, metric);
    for (int a = 0; a < k && a < m; a++) { int b = a; for (int j = a + 1; j < m; j++) if (better(buf[j], buf[b], metric)) b = j; double t = buf[a]; buf[a] = buf[b]; buf[b] = t; }
    return buf[(k < m ? k : m) - 1];
}

static void one_metric(int metric) {
    enum { N = 3000, D = 24, K = 10 };
    float *x = rows(N, D, metric);
    KciVec *v = mk(metric, D); CHECK(v != NULL, "%s: new", MN[metric]); if (!v) { free(x); return; }
    kci_vec_keep_float(v, 1);
    for (int i = 0; i < N; i++) CHECK(kci_vec_add(v, (uint64_t)i * 7 + 3, x + (size_t)i * D) > 0, "%s: add %d", MN[metric], i);
    uint64_t *self = malloc(8 * N), *ids = malloc(8 * (size_t)N * K), *self2 = malloc(8 * N), *ids2 = malloc(8 * (size_t)N * K);
    float *sc = malloc(4 * (size_t)N * K), *sc2 = malloc(4 * (size_t)N * K); double *buf = malloc(8 * N);
    CHECK(kci_vec_knn_graph(v, K, 0, 0, self, ids, sc) == -1, "%s: the graph's answer without a graph", MN[metric]);
    CHECK(kci_vec_build(v, 4, NULL) == 0, "%s: build", MN[metric]);

    /* exact */
    int64_t n = kci_vec_knn_graph(v, K, -1, 0, self, ids, sc);
    CHECK(n == N, "%s exact: %lld lines, expected %d", MN[metric], (long long)n, N);
    int bad_self = 0, bad_order = 0, bad_score = 0, bad_kth = 0, dup = 0; char *seen = calloc(N, 1);
    for (int64_t l = 0; l < n; l++) {
        int i = (int)((self[l] - 3) / 7);
        if ((self[l] - 3) % 7 || i < 0 || i >= N || seen[i]) { bad_self++; continue; }
        seen[i] = 1;
        double kth = kth_best(x, NULL, N, D, metric, i, K, buf);
        for (int a = 0; a < K; a++) {
            uint64_t id = ids[l * K + a]; int j = (int)((id - 3) / 7);
            if (id == self[l] || (id - 3) % 7 || j < 0 || j >= N) { bad_self++; continue; }
            for (int b = 0; b < a; b++) if (ids[l * K + b] == id) dup++;
            double t = score(x + (size_t)i * D, x + (size_t)j * D, D, metric), tol = 2e-4 * (1 + fabs(t));
            if (fabs(t - sc[l * K + a]) > tol) bad_score++;
            if (a && better(sc[l * K + a], sc[l * K + a - 1], metric) && fabs(sc[l * K + a] - sc[l * K + a - 1]) > 1e-6) bad_order++;
            if (better(kth, t, metric) && fabs(kth - t) > tol) bad_kth++;      /* a row worse than the true k-th */
        }
    }
    CHECK(!bad_self && !dup, "%s exact: %d lines or neighbours with a wrong id, %d repeated", MN[metric], bad_self, dup);
    CHECK(!bad_score, "%s exact: %d scores differ from brute force", MN[metric], bad_score);
    CHECK(!bad_order, "%s exact: %d neighbours out of order", MN[metric], bad_order);
    CHECK(!bad_kth, "%s exact: %d neighbours worse than the true k-th", MN[metric], bad_kth);
    free(seen);
    /* threads: the same bytes */
    int64_t n1 = kci_vec_knn_graph(v, K, -1, 1, self2, ids2, sc2);
    CHECK(n1 == n && !memcmp(self, self2, 8 * (size_t)n) && !memcmp(ids, ids2, 8 * (size_t)n * K) && !memcmp(sc, sc2, 4 * (size_t)n * K),
          "%s exact: 1 thread and all cores differ", MN[metric]);

    /* the graph, default width: how many of the exact neighbours */
    int64_t ng = kci_vec_knn_graph(v, K, 0, 8, self2, ids2, sc2); long hit = 0;
    CHECK(ng == N, "%s graph: %lld lines", MN[metric], (long long)ng);
    for (int64_t l = 0; l < ng && ng == n; l++) {
        if (self2[l] != self[l]) { CHECK(0, "%s graph: line %lld is another id", MN[metric], (long long)l); break; }
        double kth = sc[l * K + K - 1];
        for (int a = 0; a < K; a++) { double t = sc2[l * K + a]; if (!(better(kth, t, metric) && fabs(kth - t) > 2e-4 * (1 + fabs(t)))) hit++; }
    }
    double rec = (double)hit / ((double)N * K);
    printf("%-6s graph (ef 0): %.4f of the true %d neighbours (by score)\n", MN[metric], rec, K);
    CHECK(rec >= 0.97, "%s graph: recall %.4f below 0.97", MN[metric], rec);
    int64_t ng1 = kci_vec_knn_graph(v, K, 0, 1, self, ids, sc);
    CHECK(ng1 == ng && !memcmp(ids, ids2, 8 * (size_t)ng * K), "%s graph: 1 thread and 8 threads differ", MN[metric]);
    /* scores may be left out */
    CHECK(kci_vec_knn_graph(v, K, 0, 2, self, ids, NULL) == N && !memcmp(ids, ids2, 8 * (size_t)N * K), "%s graph: without scores", MN[metric]);

    /* deleted ids: no line, nobody's neighbour */
    char *live = malloc(N); memset(live, 1, N);
    for (int i = 0; i < N; i += 30) { CHECK(kci_vec_delete(v, (uint64_t)i * 7 + 3) == 0, "%s: delete", MN[metric]); live[i] = 0; }
    for (int mode = 0; mode < 2; mode++) {
        int64_t nd = kci_vec_knn_graph(v, K, mode ? -1 : 0, 0, self, ids, sc); int gone = 0, worse = 0;
        CHECK(nd == N - 100, "%s after delete (%s): %lld lines, expected %d", MN[metric], mode ? "exact" : "graph", (long long)nd, N - 100);
        for (int64_t l = 0; l < nd; l++) {
            int i = (int)((self[l] - 3) / 7); if (i < 0 || i >= N || !live[i]) { gone++; continue; }
            double kth = mode ? kth_best(x, live, N, D, metric, i, K, buf) : 0;
            for (int a = 0; a < K; a++) { int j = (int)((ids[l * K + a] - 3) / 7); if (j < 0 || j >= N || !live[j]) gone++;
                else if (mode) { double t = score(x + (size_t)i * D, x + (size_t)j * D, D, metric); if (better(kth, t, metric) && fabs(kth - t) > 2e-4 * (1 + fabs(t))) worse++; } }
        }
        CHECK(!gone, "%s after delete (%s): %d deleted ids in the answer", MN[metric], mode ? "exact" : "graph", gone);
        CHECK(!worse, "%s after delete (exact): %d neighbours worse than the true k-th", MN[metric], worse);
    }
    /* bad arguments */
    CHECK(kci_vec_knn_graph(NULL, K, 0, 0, self, ids, sc) == -1, "NULL index");
    CHECK(kci_vec_knn_graph(v, 0, 0, 0, self, ids, sc) == -1 && kci_vec_knn_graph(v, -1, 0, 0, self, ids, sc) == -1, "k <= 0");
    CHECK(kci_vec_knn_graph(v, 16384, 0, 0, self, ids, sc) == -1, "k too large");
    CHECK(kci_vec_knn_graph(v, K, 0, 0, NULL, ids, sc) == -1 && kci_vec_knn_graph(v, K, 0, 0, self, NULL, sc) == -1, "NULL buffers");
    CHECK(kci_vec_knn_graph(v, K, 0, -1, self, ids, sc) == -1, "threads < 0");
    free(live); free(self); free(ids); free(sc); free(self2); free(ids2); free(sc2); free(buf); free(x); kci_vec_free(v);
}

/* k above the number of ids: the line is padded */
static void small(int metric) {
    enum { N = 5, D = 8, K = 8 };
    float *x = rows(N, D, metric); KciVec *v = mk(metric, D); kci_vec_keep_float(v, 1);
    for (int i = 0; i < N; i++) kci_vec_add(v, 100 + (uint64_t)i, x + (size_t)i * D);
    CHECK(kci_vec_build(v, 1, NULL) == 0, "%s small: build", MN[metric]);
    uint64_t self[N], ids[N * K]; float sc[N * K];
    for (int mode = 0; mode < 2; mode++) {
        int64_t n = kci_vec_knn_graph(v, K, mode ? -1 : 0, 2, self, ids, sc);
        CHECK(n == N, "%s small: %lld lines", MN[metric], (long long)n);
        for (int l = 0; l < n; l++) {
            int real = 0, pad = 0;
            for (int a = 0; a < K; a++) {
                if (ids[l * K + a] == UINT64_MAX) { pad++; CHECK(isinf(sc[l * K + a]) && (sc[l * K + a] > 0) == (metric == 1), "%s small: the score of a padded place", MN[metric]); }
                else { real++; CHECK(pad == 0 && ids[l * K + a] != self[l] && ids[l * K + a] >= 100 && ids[l * K + a] < 100 + N, "%s small: line %d place %d", MN[metric], l, a); }
            }
            CHECK(real == N - 1 && pad == K - (N - 1), "%s small (%s): %d neighbours and %d padded, expected %d and %d", MN[metric], mode ? "exact" : "graph", real, pad, N - 1, K - (N - 1));
        }
    }
    free(x); kci_vec_free(v);
    KciVec *e = mk(metric, D); uint64_t a[1], b[4];
    CHECK(kci_vec_knn_graph(e, 4, 0, 0, a, b, NULL) == 0 && kci_vec_knn_graph(e, 4, -1, 0, a, b, NULL) == 0, "%s: an empty index gives 0 lines", MN[metric]);
    kci_vec_free(e);
}

/* kci_vec_set_dedup: 400 different vectors, the first 60 stored 3 times under 3 ids */
static void dedup(void) {
    enum { U = 400, R = 60, D = 16, K = 6, IDS = U + 2 * R };
    float *x = rows(U, D, 0); KciVec *v = kci_vec_new(D, 16, 200); kci_vec_keep_float(v, 1);
    CHECK(kci_vec_set_dedup(v, 1) == 0, "set_dedup");
    for (int i = 0; i < U; i++) kci_vec_add(v, (uint64_t)i, x + (size_t)i * D);
    for (int c = 1; c <= 2; c++) for (int i = 0; i < R; i++) kci_vec_add(v, (uint64_t)(c * 1000 + i), x + (size_t)i * D);
    CHECK(kci_vec_build(v, 2, NULL) == 0, "dedup: build");
    CHECK(kci_vec_count(v) == IDS, "dedup: count %u", kci_vec_count(v));
    uint64_t *self = malloc(8 * IDS), *ids = malloc(8 * IDS * K); float *sc = malloc(4 * IDS * K); char *seen = calloc(3000, 1);
    for (int mode = 0; mode < 2; mode++) {
        int64_t n = kci_vec_knn_graph(v, K, mode ? -1 : 0, 4, self, ids, sc); int lines = 0, tw_bad = 0, own = 0;
        CHECK(n == IDS, "dedup (%s): %lld lines, expected %d", mode ? "exact" : "graph", (long long)n, IDS);
        memset(seen, 0, 3000);
        for (int64_t l = 0; l < n; l++) {
            uint64_t me = self[l]; if (me >= 3000 || seen[me]) continue;
            seen[me] = 1; lines++;
            uint64_t base = me % 1000;
            for (int a = 0; a < K; a++) if (ids[l * K + a] == me) own++;
            if (base < R) {                                            /* its 2 twins come first, with the score of an identical vector */
                for (int a = 0; a < 2; a++) { uint64_t t = ids[l * K + a]; if (t == me || t % 1000 != base || fabsf(sc[l * K + a] - 1.0f) > 1e-3f) tw_bad++; }
                if (ids[l * K] == ids[l * K + 1]) tw_bad++;
            }
        }
        CHECK(lines == IDS, "dedup (%s): %d different ids have a line, expected %d", mode ? "exact" : "graph", lines, IDS);
        CHECK(!tw_bad, "dedup (%s): %d ids whose twins are not their first neighbours", mode ? "exact" : "graph", tw_bad);
        CHECK(!own, "dedup (%s): %d ids are their own neighbour", mode ? "exact" : "graph", own);
    }
    free(self); free(ids); free(sc); free(seen); free(x); kci_vec_free(v);
}

/* no floats kept: the graph answers on the 1-byte rows */
static void no_floats(void) {
    enum { N = 2000, D = 32, K = 10 };
    float *x = rows(N, D, 0); KciVec *v = kci_vec_new(D, 16, 200);
    for (int i = 0; i < N; i++) kci_vec_add(v, (uint64_t)i, x + (size_t)i * D);
    CHECK(kci_vec_build(v, 2, NULL) == 0, "no floats: build");
    uint64_t *self = malloc(8 * N), *ids = malloc(8 * N * K); double *buf = malloc(8 * N);
    int64_t n = kci_vec_knn_graph(v, K, 0, 0, self, ids, NULL); long hit = 0;
    CHECK(n == N, "no floats: %lld lines", (long long)n);
    for (int64_t l = 0; l < n; l++) {
        int i = (int)self[l]; double kth = kth_best(x, NULL, N, D, 0, i, K, buf);
        for (int a = 0; a < K; a++) { uint64_t j = ids[l * K + a]; if (j < N && j != self[l] && score(x + (size_t)i * D, x + (size_t)j * D, D, 0) >= kth - 1e-6) hit++; }
    }
    double rec = (double)hit / ((double)N * K);
    printf("no floats, graph (ef 0): %.4f of the true %d neighbours\n", rec, K);
    CHECK(rec >= 0.85, "no floats: recall %.4f below 0.85", rec);
    free(self); free(ids); free(buf); free(x); kci_vec_free(v);
}

int main(void) {
    for (int m = 0; m < 3; m++) { one_metric(m); small(m); }
    dedup();
    no_floats();
    printf(fails ? "test_knn_graph: %d FAILED\n" : "test_knn_graph: all OK\n", fails);
    return fails != 0;
}
