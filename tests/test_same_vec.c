/* The same vector stored under several ids: every search gives the copies the same score and lists them by id,
 * smallest first; when k cuts through them, the smallest ids are kept. kci_vec_score_exact on the vectors themselves
 * gives every score the exact search returned.
 *   gcc -O2 -march=native -I. tests/test_same_vec.c -lpthread -lm -o test_same_vec */
#include "kci_vec.c"
#include <stdio.h>

static int fails = 0;
#define CHECK(c, ...) do { if(!(c)){ fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while(0)

static uint64_t rs = 88172645463325252ULL;
static float rnd(void){ rs ^= rs<<13; rs ^= rs>>7; rs ^= rs<<17; return (float)((rs>>11)*(1.0/9007199254740992.0)) - 0.5f; }
static int all(uint64_t id, void *ctx){ (void)id; (void)ctx; return 1; }

enum { N = 8000, DIM = 48, NCOPY = 4, KMAX = 60 };
static const uint32_t pos[NCOPY] = { 100, 2000, 4500, 7999 };     /* rows that hold the one vector */
static const uint64_t cid[NCOPY] = { 1001, 5, 999999, 3 };         /* their ids: not in the order of the rows */
static const uint64_t want[NCOPY] = { 3, 5, 1001, 999999 };
static int is_copy(uint64_t id){ for(int c=0;c<NCOPY;c++) if(cid[c]==id) return 1; return 0; }

/* the copies in one answer: together, equal scores, ids ascending. Returns the rank of the first copy, -1 if absent. */
static int look(const char *what, const uint64_t *ids, const float *sc, int n, int need_all){
    int first=-1, cnt=0;
    for(int i=0;i<n;i++) if(is_copy(ids[i])){ if(first<0) first=i; cnt++; }
    if(first<0){ CHECK(!need_all, "%s: no copy in the answer", what); return -1; }
    CHECK(!need_all || cnt==NCOPY, "%s: %d of %d copies", what, cnt, NCOPY);
    for(int i=first;i<first+cnt && i<n;i++){
        CHECK(is_copy(ids[i]), "%s: the copies are not together (rank %d is id %llu)", what, i, (unsigned long long)ids[i]);
        CHECK(ids[i]==want[i-first], "%s: rank %d is id %llu, wanted %llu (smallest id first)", what, i, (unsigned long long)ids[i], (unsigned long long)want[i-first]);
        CHECK(sc[i]==sc[first], "%s: copy at rank %d scores %.9g, the first copy %.9g", what, i, sc[i], sc[first]); }
    return first;
}

static void run(int metric){
    const char *mn = metric==0 ? "l2" : metric==2 ? "ip" : "cosine";
    float *X = malloc(sizeof(float)*(size_t)N*DIM);
    for(int i=0;i<N;i++){ const float len = metric==2 ? 0.8f + 0.4f*(float)(i%5)/4.0f : 1.0f;
        for(int d=0;d<DIM;d++) X[(size_t)i*DIM+d] = rnd()*len; }
    for(int c=1;c<NCOPY;c++) memcpy(X+(size_t)pos[c]*DIM, X+(size_t)pos[0]*DIM, sizeof(float)*DIM);
    KciVec *v = metric==0 ? kci_vec_new_l2(DIM, 16, 100, 0.0f) : metric==2 ? kci_vec_new_ip(DIM, 16, 100, 0.0f) : kci_vec_new(DIM, 16, 100);
    kci_vec_keep_float(v, 1);
    for(int i=0;i<N;i++){ uint64_t id = 10000u + (uint64_t)i; for(int c=0;c<NCOPY;c++) if(pos[c]==(uint32_t)i) id = cid[c];
        kci_vec_add(v, id, X + (size_t)i*DIM); }
    kci_vec_build(v, 4, NULL);
    uint64_t ids[KMAX]; float sc[KMAX]; char w[160]; int checked=0;
    for(int qn=0;qn<12;qn++){
        float q[DIM]; const float noise = qn==0 ? 0.0f : 0.02f*(float)qn;
        for(int d=0;d<DIM;d++) q[d] = X[(size_t)pos[0]*DIM+d] + noise*rnd();
        int n = kci_vec_search_exact(v, q, KMAX, 1, ids, sc);
        snprintf(w, sizeof w, "%s q%d exact 1 thread", mn, qn); int r0 = look(w, ids, sc, n, 0);
        if(r0<0 || r0+NCOPY>KMAX) continue;                       /* the copies are not near enough to this question */
        checked++;
        for(int rep=0;rep<4;rep++){
            n = kci_vec_search_exact(v, q, KMAX, 4, ids, sc);
            snprintf(w, sizeof w, "%s q%d exact 4 threads", mn, qn); look(w, ids, sc, n, 1);
            n = kci_vec_search_exact_filtered(v, q, KMAX, 4, all, NULL, ids, sc);
            snprintf(w, sizeof w, "%s q%d exact filtered", mn, qn); look(w, ids, sc, n, 1);
            if(rep==0){ float xs[KMAX*DIM], es[KMAX];
                for(int i=0;i<n;i++){ uint32_t row = is_copy(ids[i]) ? pos[0] : (uint32_t)(ids[i]-10000);
                    memcpy(xs+(size_t)i*DIM, X+(size_t)row*DIM, sizeof(float)*DIM); }
                int rc = kci_vec_score_exact(v, q, xs, n, es);
                CHECK(rc==0, "%s q%d: kci_vec_score_exact returned %d", mn, qn, rc);
                for(int i=0;i<n;i++) CHECK(es[i]==sc[i], "%s q%d: rank %d id %llu: exact search %.9g, scored from outside %.9g",
                                           mn, qn, i, (unsigned long long)ids[i], sc[i], es[i]); }
            n = kci_vec_search(v, q, KMAX, 400, ids, sc);
            snprintf(w, sizeof w, "%s q%d graph ef 400", mn, qn); look(w, ids, sc, n, 0);
            /* k through the copies: the two smallest ids are kept */
            n = kci_vec_search_exact(v, q, r0+2, 4, ids, sc);
            snprintf(w, sizeof w, "%s q%d exact k = rank + 2", mn, qn);
            CHECK(n==r0+2 && ids[r0]==want[0] && ids[r0+1]==want[1], "%s: kept %llu %llu", w,
                  (unsigned long long)ids[r0], (unsigned long long)ids[r0+1]);
            n = kci_vec_search(v, q, r0+2, 400, ids, sc);
            snprintf(w, sizeof w, "%s q%d graph k = rank + 2", mn, qn);
            CHECK(n==r0+2 && ids[r0]==want[0] && ids[r0+1]==want[1], "%s: kept %llu %llu", w,
                  (unsigned long long)ids[r0], (unsigned long long)ids[r0+1]);
        }
    }
    printf("%s: %d questions with the copies in the top %d\n", mn, checked, KMAX);
    CHECK(checked>=3, "%s: only %d questions reached the copies", mn, checked);
    kci_vec_free(v); free(X);
}

int main(void){
    run(1); run(0); run(2);
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
