/*
 test_readd.c - rows added to a built index, and a build again, keep what was deleted deleted.
 *
 *   gcc -O2 -march=native -I. tests/test_readd.c kci_vec.c -lpthread -lm -o test_readd
 */
#include "kci_vec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DIM 16
#define N 2000
static int fails = 0, checks = 0;
#define CHECK(c, ...) do{ checks++; if(!(c)){ fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } }while(0)
static unsigned rs = 777u;
static float rnd(void){ rs = rs*1103515245u + 12345u; return ((float)((rs>>8)&0xFFFF)/65535.0f) - 0.5f; }

static KciVec *mk(int metric, int dedup){
    KciVec *v = metric==0 ? kci_vec_new_l2(DIM, 16, 100, 0.0f) : metric==2 ? kci_vec_new_ip(DIM, 16, 100, 0.0f) : kci_vec_new(DIM, 16, 100);
    kci_vec_keep_float(v, 1);
    if(dedup) kci_vec_set_dedup(v, 1);
    return v;
}
static int count_id(const uint64_t *ids, int n, uint64_t id){ int c=0; for(int i=0;i<n;i++) c += ids[i]==id; return c; }
/* every id at most once */
static int no_repeats(const uint64_t *ids, int n){ for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) if(ids[i]==ids[j]) return 0; return 1; }
static float self_score(int metric, const float *x){ if(metric==1) return 1.0f; if(metric==0) return 0.0f;
    float s=0; for(int d=0;d<DIM;d++) s+=x[d]*x[d]; return s; }
static int score_is(const uint64_t *ids, const float *sc, int n, uint64_t id, float want){
    for(int i=0;i<n;i++) if(ids[i]==id) return fabsf(sc[i]-want) <= 1e-3f*(1.0f+fabsf(want)); return 0; }

static uint64_t ids[N+16]; static float sc[N+16];

static void run(int metric, int dedup){
    char tag[48]; snprintf(tag, sizeof tag, "%s dedup %d", metric==0 ? "l2" : metric==2 ? "ip" : "cosine", dedup);
    float *X = malloc(sizeof(float)*(size_t)(N+4)*DIM);
    for(size_t i=0;i<(size_t)(N+4)*DIM;i++) X[i] = rnd();
    for(int i=21;i<30;i++) memcpy(X+(size_t)i*DIM, X+(size_t)20*DIM, DIM*sizeof(float));   /* rows 20..29: one vector */
    float y[DIM]; for(int d=0;d<DIM;d++) y[d] = X[(size_t)N*DIM+d]*0.5f;                  /* a new vector, short enough for l2 / ip */
    int n;

    /* A */
    KciVec *v = mk(metric, dedup);
    for(int i=0;i<N;i++) kci_vec_add(v, (uint64_t)i, X+(size_t)i*DIM);
    CHECK(kci_vec_build(v, 2, NULL)==0, "%s A: build", tag);
    CHECK(kci_vec_delete(v, 5)==0 && kci_vec_delete(v, 25)==0, "%s A: delete 5 and 25", tag);
    CHECK(kci_vec_add(v, 5000, y) > 0, "%s A: add 5000", tag);
    CHECK(kci_vec_build(v, 2, NULL)==0, "%s A: build again", tag);
    n = kci_vec_search_exact(v, X+(size_t)7*DIM, N+16, 1, ids, sc);
    CHECK(n==N-1, "%s A: %d ids answer, want %d", tag, n, N-1);
    CHECK(count_id(ids, n, 5)==0 && count_id(ids, n, 25)==0, "%s A: a deleted id is back (5: %d, 25: %d)", tag, count_id(ids, n, 5), count_id(ids, n, 25));
    CHECK(count_id(ids, n, 5000)==1 && no_repeats(ids, n), "%s A: 5000 once, no id twice", tag);
    CHECK(kci_vec_delete(v, 5)==-1 && kci_vec_delete(v, 25)==-1, "%s A: delete of a deleted id is not -1", tag);
    CHECK(kci_vec_delete(v, 5000)==0 && kci_vec_delete(v, 5000)==-1, "%s A: delete 5000 twice: not 0 then -1", tag);
    kci_vec_free(v);

    /* E */
    v = mk(metric, dedup);
    for(int i=0;i<N;i++) kci_vec_add(v, (uint64_t)i, X+(size_t)i*DIM);
    kci_vec_build(v, 2, NULL);
    kci_vec_delete(v, 5); kci_vec_delete(v, 22);
    CHECK(kci_vec_build(v, 2, NULL)==0, "%s E: build again", tag);
    n = kci_vec_search_exact(v, X+(size_t)7*DIM, N+16, 1, ids, sc);
    CHECK(n==N-2 && count_id(ids, n, 5)==0 && count_id(ids, n, 22)==0 && no_repeats(ids, n), "%s E: %d ids, 5 back %d, 22 back %d", tag, n, count_id(ids, n, 5), count_id(ids, n, 22));
    kci_vec_free(v);

    /* F */
    v = mk(metric, dedup);
    for(int i=0;i<N;i++) kci_vec_add(v, (uint64_t)i, X+(size_t)i*DIM);
    kci_vec_build(v, 2, NULL);
    CHECK(kci_vec_add(v, 25, y) > 0, "%s F: add 25 again", tag);
    CHECK(kci_vec_build(v, 2, NULL)==0, "%s F: build", tag);
    n = kci_vec_search_exact(v, y, N+16, 1, ids, sc);
    CHECK(n==N && count_id(ids, n, 25)==1 && no_repeats(ids, n), "%s F: %d ids, 25 returned %d times", tag, n, count_id(ids, n, 25));
    CHECK(score_is(ids, sc, n, 25, self_score(metric, y)), "%s F: 25 is not at its new vector", tag);
    n = kci_vec_search_exact(v, X+(size_t)20*DIM, N+16, 1, ids, sc);
    { int at=1; for(int i=20;i<30;i++) if(i!=25) at &= score_is(ids, sc, n, (uint64_t)i, self_score(metric, X+(size_t)20*DIM));
      CHECK(at, "%s F: an id of the shared row moved", tag); }
    char path[64]; snprintf(path, sizeof path, "/tmp/test_readd_%d.kv", (int)getpid());
    CHECK(kci_vec_save(v, path, NULL, 0)==0, "%s F: save", tag);
    KciVec *w = kci_vec_load(path, NULL, 0);
    CHECK(w!=NULL, "%s F: load refused the file save wrote", tag);
    if(w){ uint64_t i2[N+16]; float s2[N+16];
        int m = kci_vec_search_exact(w, y, N+16, 1, i2, s2);
        n = kci_vec_search_exact(v, y, N+16, 1, ids, sc);
        CHECK(m==n && memcmp(i2, ids, (size_t)n*8)==0, "%s F: the loaded index answers otherwise (%d / %d ids)", tag, m, n);
        kci_vec_free(w); }
    unlink(path);
    kci_vec_free(v);

    /* H */
    v = mk(metric, dedup);
    for(int i=0;i<N;i++) kci_vec_add(v, (uint64_t)i, X+(size_t)i*DIM);
    kci_vec_add(v, 20, y);                         /* id 20 again: its earlier row is the one 21..29 share */
    CHECK(kci_vec_build(v, 2, NULL)==0, "%s H: build", tag);
    n = kci_vec_search_exact(v, y, N+16, 1, ids, sc);
    CHECK(n==N && count_id(ids, n, 20)==1 && no_repeats(ids, n), "%s H: %d ids, 20 returned %d times", tag, n, count_id(ids, n, 20));
    CHECK(score_is(ids, sc, n, 20, self_score(metric, y)), "%s H: 20 is not at its later vector", tag);
    n = kci_vec_search_exact(v, X+(size_t)21*DIM, N+16, 1, ids, sc);
    { int at=1; for(int i=21;i<30;i++) at &= score_is(ids, sc, n, (uint64_t)i, self_score(metric, X+(size_t)21*DIM));
      CHECK(at, "%s H: an id of the shared row moved", tag); }
    kci_vec_free(v);
    free(X);
}

int main(void){
    for(int m=0;m<3;m++) for(int d=0;d<2;d++) run(m, d);
    printf("%s: %d checks, %d failed\n", fails ? "FAILED" : "ALL OK", checks, fails);
    return fails ? 1 : 0;
}
