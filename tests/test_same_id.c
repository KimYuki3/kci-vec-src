/*
 test_same_id.c - ids are keys: a later row of an id replaces the earlier one.
 *
 *   gcc -O2 -march=native -I. tests/test_same_id.c kci_vec.c -lpthread -lm -o test_same_id
 */
#include "kci_vec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 16
#define N 3000
static int fails = 0;
#define CHECK(c, ...) do{ if(!(c)){ fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } }while(0)
static unsigned rs = 12345u;
static float rnd(void){ rs = rs*1103515245u + 12345u; return ((float)((rs>>8)&0xFFFF)/65535.0f) - 0.5f; }

static int count_id(const uint64_t *ids, int n, uint64_t id){ int c=0; for(int i=0;i<n;i++) c += ids[i]==id; return c; }
/* the score a row gets for a query equal to it (the inner product ranks longer rows first, so the rank says less) */
static float self_score(int metric, const float *x){ if(metric==1) return 1.0f; if(metric==0) return 0.0f;
    float s=0; for(int d=0;d<DIM;d++) s+=x[d]*x[d]; return s; }
static int score_of(const uint64_t *ids, const float *sc, int n, uint64_t id, float want){
    for(int i=0;i<n;i++) if(ids[i]==id) return fabsf(sc[i]-want) <= 1e-3f*(1.0f+fabsf(want)); return 0; }

static void run(int metric, int lists, int dedup){
    char tag[64]; snprintf(tag, sizeof tag, "%s %s dedup %d", metric==0 ? "l2" : metric==2 ? "ip" : "cosine", lists ? "lists" : "graph", dedup);
    float *X = malloc(sizeof(float)*(size_t)(N+2)*DIM);
    for(size_t i=0;i<(size_t)(N+2)*DIM;i++) X[i] = rnd();
    KciVec *v = metric==0 ? kci_vec_new_l2(DIM, 16, 100, 0.0f) : metric==2 ? kci_vec_new_ip(DIM, 16, 100, 0.0f) : kci_vec_new(DIM, 16, 100);
    kci_vec_keep_float(v, 1);
    if(dedup) kci_vec_set_dedup(v, 1);
    /* rows 0..N-1 get ids 100.., but rows 10, 20 and 30 repeat the id of row 0 (5): row 30 is the later one */
    for(int i=0;i<N;i++){ uint64_t id = (i==0 || i==10 || i==20 || i==30) ? 5u : 100u + (uint64_t)i; kci_vec_add(v, id, X+(size_t)i*DIM); }
    int rc = lists ? kci_vec_build_ivf(v, 16, 2) : kci_vec_build(v, 2, NULL);
    CHECK(rc==0, "%s: build %d", tag, rc);
    uint64_t ids[N]; float sc[N];
    int n = kci_vec_search_exact(v, X+(size_t)30*DIM, N, 1, ids, sc);
    CHECK(count_id(ids, n, 5)==1, "%s: after the build id 5 is returned %d times (want 1)", tag, count_id(ids, n, 5));
    CHECK(score_of(ids, sc, n, 5, self_score(metric, X+(size_t)30*DIM)), "%s: the row kept for id 5 is not the later one", tag);
    CHECK(n==N-3, "%s: %d rows answer, want %d", tag, n, N-3);
    /* insert(5) on a live 5: replaces it */
    float y[DIM]; for(int d=0;d<DIM;d++) y[d] = X[(size_t)N*DIM+d]*0.5f;
    int64_t r = kci_vec_insert(v, 5, y);
    CHECK(r>0, "%s: insert %lld", tag, (long long)r);
    n = kci_vec_search_exact(v, y, N, 1, ids, sc);
    CHECK(count_id(ids, n, 5)==1, "%s: after insert(5) id 5 is returned %d times (want 1)", tag, count_id(ids, n, 5));
    CHECK(score_of(ids, sc, n, 5, self_score(metric, y)), "%s: the row of 5 is not the inserted one", tag);
    CHECK(kci_vec_delete(v, 5)==0, "%s: delete(5)", tag);
    n = kci_vec_search_exact(v, X+(size_t)30*DIM, N, 1, ids, sc);
    CHECK(count_id(ids, n, 5)==0, "%s: after delete(5) id 5 is returned %d times (want 0)", tag, count_id(ids, n, 5));
    KciVecSearcher *s = kci_vec_searcher_new(v);
    n = lists ? kci_vec_search_ivf(s, X+(size_t)30*DIM, 10, 16, 100, ids, sc) : kci_vec_search_rerank(s, X+(size_t)30*DIM, 10, 200, 100, ids, sc);
    CHECK(count_id(ids, n, 5)==0, "%s: after delete(5) the approximate search returns 5 %d times", tag, count_id(ids, n, 5));
    kci_vec_searcher_free(s); kci_vec_free(v); free(X);
}

int main(void){
    for(int m=0;m<3;m++) for(int l=0;l<2;l++) for(int d=0;d<2;d++) run(m, l, d);
    printf(fails ? "FAILED (%d)\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}
