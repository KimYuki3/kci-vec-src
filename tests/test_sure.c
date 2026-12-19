/*

 */
#define KV_SS_FLOOR 0
#include "kci_vec.c"
#include <stdio.h>

static int fails = 0;
#define CHECK(c, ...) do { if(!(c)){ fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while(0)

static uint64_t rs = 88172645463325252ULL;
static float rnd(void){ rs ^= rs<<13; rs ^= rs>>7; rs ^= rs<<17; return (float)((rs>>11)*(1.0/9007199254740992.0)) - 0.5f; }
static int even(uint64_t id, void *ctx){ (void)ctx; return (id & 1) == 0; }

/* both ways on nq questions: the scores must be equal one by one (ids too, except among equal scores) */
static void same(KciVec *v, const float *Q, int nq, int dim, int k, int threads, KciVecFilter f, const char *what){
    uint64_t *a = malloc(8u*k), *b = malloc(8u*k); float *sa = malloc(4u*k), *sb = malloc(4u*k);
    long h0 = kv_sure_hits, bad = 0, badid = 0, fc = 0;
    for(int q=0;q<nq;q++){
        long f0 = kv_sure_fcalls;
        kv_sure_on = 1; int n = f ? kci_vec_search_exact_filtered(v, Q + (size_t)q*dim, k, threads, f, NULL, a, sa) : kci_vec_search_exact(v, Q + (size_t)q*dim, k, threads, a, sa);
        fc += kv_sure_fcalls - f0;
        kv_sure_on = 0; int m = f ? kci_vec_search_exact_filtered(v, Q + (size_t)q*dim, k, threads, f, NULL, b, sb) : kci_vec_search_exact(v, Q + (size_t)q*dim, k, threads, b, sb);
        kv_sure_on = 1;
        if(n != m){ bad++; continue; }
        for(int i=0;i<n;i++){
            if(sa[i] != sb[i]) bad++;
            else if(a[i] != b[i]){ int tie = (i>0 && sb[i-1]==sb[i]) || (i+1<n && sb[i+1]==sb[i]) || i==n-1; if(!tie) badid++; } }
    }
    printf("%s: %d questions, k %d, %d threads: answered by proof %ld times, scores that differ %ld, ids that differ %ld\n",
           what, nq, k, threads, kv_sure_hits - h0, bad, badid);
    if(f) printf("    the filter was asked for %.1f rows a question in the scan by proof (of %u rows)\n",
                 (double)fc/nq, kci_vec_count(v));
    CHECK(kv_sure_hits - h0 == nq, "%s: the proof path answered %ld of %d", what, kv_sure_hits - h0, nq);
    CHECK(bad == 0 && badid == 0, "%s: %ld scores and %ld ids differ from the float scan", what, bad, badid);
    free(a); free(b); free(sa); free(sb);
}

static void run(int metric, int dim, int n, int shape){
    const int nc = shape==1 ? n/200 : 64, nq = 60;
    float *c = malloc(sizeof(float)*(size_t)nc*dim), *X = malloc(sizeof(float)*(size_t)n*dim), *Q = malloc(sizeof(float)*(size_t)nq*dim);
    for(int i=0;i<nc*dim;i++) c[i] = rnd();
    for(int i=0;i<n;i++){ const float *g = c + (size_t)(i%nc)*dim, w = shape==1 ? 0.001f : 0.5f;
        float len = shape==2 ? (i%97==0 ? 30.0f : 0.5f + (float)(i%13)*0.1f) : 1.0f;
        for(int d=0;d<dim;d++) X[(size_t)i*dim+d] = (g[d] + w*rnd())*len; }
    for(int i=0;i<nq;i++){ const float *g = c + (size_t)(i%nc)*dim; for(int d=0;d<dim;d++) Q[(size_t)i*dim+d] = g[d] + 0.3f*rnd(); }
    if(shape==3){ const int L = dim/8; float *P = malloc(sizeof(float)*(size_t)L*dim), z[512];
        for(int i=0;i<L*dim;i++) P[i] = rnd();
        for(int i=0;i<n+nq;i++){ float *x = i<n ? X + (size_t)i*dim : Q + (size_t)(i-n)*dim;
            for(int l=0;l<L;l++) z[l] = rnd();
            for(int d=0;d<dim;d++){ float s = 0.02f*rnd(); for(int l=0;l<L;l++) s += z[l]*P[(size_t)l*dim+d]; x[d] = s; } }
        free(P); }
    KciVec *v = metric==0 ? kci_vec_new_l2(dim, 16, 100, 0.0f) : metric==2 ? kci_vec_new_ip(dim, 16, 100, 0.0f) : kci_vec_new(dim, 16, 100);
    kci_vec_keep_float(v, 1);
    for(int i=0;i<n;i++) kci_vec_add(v, (uint64_t)i, X + (size_t)i*dim);
    CHECK(kci_vec_build(v, 8, NULL) == 0, "build");
    char what[96]; snprintf(what, sizeof what, "%s, %d x %d, shape %d", metric==0 ? "l2" : metric==2 ? "ip" : "cosine", n, dim, shape);
    same(v, Q, nq, dim, 10, 1, NULL, what);
    same(v, Q, nq, dim, 100, 4, NULL, what);
    same(v, Q, nq, dim, 10, 4, even, "  with a filter");
    /* stored rows as questions (score ties with themselves, distance 0) */
    same(v, X, 40, dim, 10, 2, NULL, "  stored rows as questions");
    if(dim >= 32){ float share = 0; long s0 = kv_sure_skipped;
        { int rc = kci_vec_exact_short_if(v, 0, 4, 0.8f, &share);
          CHECK((rc == 0 && share >= 0.8f && kci_vec_exact_short_m(v) > 0) || (rc == 1 && share < 0.8f && kci_vec_exact_short_m(v) == 0),
                "%s: kci_vec_exact_short_if %d at share %.3f, m %d", what, rc, share, kci_vec_exact_short_m(v));
          if(shape==3) CHECK(rc == 0, "%s: no short rows on data that spreads along few directions (share %.3f)", what, share);
          if(rc == 0) same(v, Q, nq, dim, 10, 2, NULL, "  with the short rows made by kci_vec_exact_short_if");
          printf("  kci_vec_exact_short_if at 0.8: %s (share %.3f)\n", rc == 0 ? "made" : "not made", share); }
        { const int rc = kci_vec_exact_short_auto(v, 4, &share), am = kci_vec_exact_short_m(v);
          CHECK((rc == 0 && am >= 8 && am <= dim*3/8) || (rc == 1 && am == 0), "%s: kci_vec_exact_short_auto %d, m %d", what, rc, am);
          CHECK(shape != 3 || rc == 0, "%s: kci_vec_exact_short_auto made nothing (share %.3f)", what, share);
          if(rc == 0){ same(v, Q, nq, dim, 10, 2, NULL, "  with the short rows made by kci_vec_exact_short_auto");
                       same(v, Q, nq, dim, 10, 2, even, "  the same with a filter"); }
          printf("  kci_vec_exact_short_auto: m %d (share %.3f)\n", am, share); }
        { KciVec *u = metric==0 ? kci_vec_new_l2(dim, 16, 100, 0.0f) : metric==2 ? kci_vec_new_ip(dim, 16, 100, 0.0f) : kci_vec_new(dim, 16, 100);
          kci_vec_keep_float(u, 1);
          for(int i=0;i<n;i++) kci_vec_add(u, (uint64_t)i, X + (size_t)i*dim);
          CHECK(kci_vec_build_exact(u, 4, NULL) == 0, "%s: kci_vec_build_exact", what);
          kci_vec_delete(u, 1); kci_vec_delete(u, (uint64_t)n/64); kci_vec_delete(u, (uint64_t)n-1);
          for(int T=1;T<=4;T+=3){
              const int rc = kci_vec_exact_short_auto(u, T, &share), am = kci_vec_exact_short_m(u);
              CHECK((rc == 0 && am >= 8 && am <= dim*3/8) || (rc == 1 && am == 0), "%s, no graph: kci_vec_exact_short_auto %d, m %d", what, rc, am);
              CHECK(shape != 3 || rc == 0, "%s, no graph: kci_vec_exact_short_auto made nothing (share %.3f)", what, share);
              same(u, Q, nq, dim, 10, 2, NULL, "  no graph");
              same(u, Q, nq, dim, 10, 2, even, "  no graph, with a filter");
              printf("  no graph, %d threads: m %d (share %.3f)\n", T, am, share); }
          kci_vec_free(u); }
        CHECK(kci_vec_exact_short(v, 0, 4, &share) == 0, "%s: kci_vec_exact_short", what);
        same(v, Q, nq, dim, 10, 1, NULL, "  with the short rows");
        same(v, Q, nq, dim, 100, 4, NULL, "  with the short rows");
        same(v, Q, nq, dim, 10, 4, even, "  with the short rows and a filter");
        printf("  short rows: %.3f of the spread inside dim / 4 directions, rows left out %ld of %ld\n", share, kv_sure_skipped - s0, (long)n*nq*3);
        if(shape==3) CHECK(share > 0.9f && kv_sure_skipped - s0 > (long)n*nq*3/2, "%s: the short rows left out %ld rows only", what, kv_sure_skipped - s0);
        { const char *path = "test_sure_tmp.kvec"; const int enc = (dim + shape + metric) & 1; const int m0 = kci_vec_exact_short_m(v);
          CHECK(m0 == dim/4, "%s: kci_vec_exact_short_m %d", what, m0);
          CHECK(kci_vec_save(v, path, enc ? (const uint8_t*)"key" : NULL, enc ? 3 : 0) == 0, "%s: save", what);
          KciVec *w = kci_vec_load(path, enc ? (const uint8_t*)"key" : NULL, enc ? 3 : 0);
          CHECK(w != NULL, "%s: load", what);
          if(w){ long s1 = kv_sure_skipped;
              CHECK(kci_vec_exact_short_m(w) == m0, "%s: loaded with short rows of %d, saved %d", what, kci_vec_exact_short_m(w), m0);
              same(w, Q, nq, dim, 10, 1, NULL, enc ? "  loaded from an encrypted file" : "  loaded from a plain file");
              same(w, Q, nq, dim, 100, 4, NULL, "  loaded");
              /* the loaded index against the one in memory: the same scores */
              { uint64_t a[10], b[10]; float sa[10], sb[10]; long bad = 0;
                for(int q=0;q<nq;q++){ int na = kci_vec_search_exact(v, Q + (size_t)q*dim, 10, 2, a, sa), nb = kci_vec_search_exact(w, Q + (size_t)q*dim, 10, 2, b, sb);
                    if(na != nb){ bad++; continue; }
                    for(int i=0;i<na;i++) if(sa[i] != sb[i]) bad++; }
                CHECK(bad == 0, "%s: %ld scores differ between the loaded index and the one in memory", what, bad); }
              if(shape==3) CHECK(kv_sure_skipped - s1 > (long)n*nq, "%s: the loaded short rows left out %ld rows only", what, kv_sure_skipped - s1);
              kci_vec_free(w); }
          if(!enc){ FILE *f = fopen(path, "rb"); long len = 0; char *buf = NULL;
              if(f){ fseek(f, 0, SEEK_END); len = ftell(f); fseek(f, 0, SEEK_SET); buf = malloc((size_t)len); if(buf && fread(buf, 1, (size_t)len, f) != (size_t)len) len = 0; fclose(f); }
              if(buf && len > 200){ f = fopen(path, "wb"); fwrite(buf, 1, (size_t)len - 100, f); fclose(f);
                  w = kci_vec_load(path, NULL, 0); CHECK(w == NULL, "%s: a file cut 100 bytes short was loaded", what); if(w) kci_vec_free(w);
                  size_t toff = (size_t)len - (size_t)n*(size_t)m0 - 4; uint32_t nanb = 0x7FC00000u; memcpy(buf + toff, &nanb, 4);
                  f = fopen(path, "wb"); fwrite(buf, 1, (size_t)len, f); fclose(f);
                  w = kci_vec_load(path, NULL, 0); CHECK(w == NULL, "%s: short rows with a NaN length were loaded", what); if(w) kci_vec_free(w); }
              free(buf); }
          CHECK(kci_vec_save_ex(v, path, NULL, 0, KCI_VEC_SAVE_NO_FLOAT) == 0, "%s: save without floats", what);
          w = kci_vec_load(path, NULL, 0);
          CHECK(w != NULL && kci_vec_exact_short_m(w) == 0, "%s: a file without floats came back with short rows", what);
          if(w) kci_vec_free(w);
          remove(path); }
    }
    if(shape != 1){
        for(int i=0;i<n;i+=5) kci_vec_delete(v, (uint64_t)i);
        same(v, Q, nq, dim, 10, 4, NULL, "  after deletes");
        for(int i=0;i<300;i++){ float x[1024]; const float *g = c + (size_t)(i%nc)*dim; for(int d=0;d<dim;d++) x[d] = g[d] + 0.3f*rnd();
            CHECK(kci_vec_insert(v, (uint64_t)(n+i), x) > 0, "insert"); }
        same(v, Q, nq, dim, 10, 4, NULL, "  after inserts");
        for(int i=1;i<600;i+=2){ float x[1024]; const float *g = c + (size_t)((i+7)%nc)*dim; for(int d=0;d<dim;d++) x[d] = g[d] + 0.3f*rnd();
            kci_vec_set_float(v, (uint64_t)i, x); }
        same(v, Q, nq, dim, 10, 4, NULL, "  after floats replaced (codes kept)");
    }
    { KciVecSearcher *s = kci_vec_searcher_new(v); int k = 10; long off = 0, on = 0, miss = 0;
      uint64_t *g0 = malloc(sizeof(uint64_t)*(size_t)nq*4*k), a[64], e[64]; float sa[64], se[64]; int *n0 = malloc(sizeof(int)*(size_t)nq*4);
      CHECK(kci_vec_get_exact(v) == 0, "%s: set_exact is on before anyone set it", what);
      for(int pass=0; pass<3; pass++){
          if(pass == 1) CHECK(kci_vec_set_exact(v, 1, 2) == 0 && kci_vec_get_exact(v) == 1, "%s: set_exact(1) refused", what);
          if(pass == 2) CHECK(kci_vec_set_exact(v, 0, 0) == 0 && kci_vec_get_exact(v) == 0, "%s: set_exact(0) refused", what);
          for(int q=0;q<nq;q++){ const float *qq = Q + (size_t)q*dim;
              for(int w=0; w<4; w++){
                  int n = w == 0 ? kci_vec_search(v, qq, k, 12, a, sa) : w == 1 ? kci_vec_search_r(s, qq, k, 12, a, sa)
                        : w == 2 ? kci_vec_search_rerank(s, qq, k, 12, 12, a, sa) : kci_vec_search_filtered(s, qq, k, 12, 12, even, NULL, a, sa);
                  uint64_t *g = g0 + ((size_t)q*4+w)*k;
                  if(pass == 0){ n0[q*4+w] = n; memcpy(g, a, sizeof(uint64_t)*(size_t)(n>0?n:0)); continue; }
                  if(pass == 2){ off += n != n0[q*4+w] || memcmp(g, a, sizeof(uint64_t)*(size_t)(n>0?n:0)) != 0; continue; }
                  int m = w == 3 ? kci_vec_search_exact_filtered(v, qq, k, 1, even, NULL, e, se) : kci_vec_search_exact(v, qq, k, 1, e, se);
                  on += n != m || memcmp(a, e, sizeof(uint64_t)*(size_t)(m>0?m:0)) != 0 || memcmp(sa, se, sizeof(float)*(size_t)(m>0?m:0)) != 0;
                  miss += n0[q*4+w] != m || memcmp(g, e, sizeof(uint64_t)*(size_t)(m>0?m:0)) != 0; } } }
      printf("  set_exact: %d questions x 4 searches at width 12: on, differ from the exact answer %ld; off again, differ from before %ld (the index's own answer differed from the exact one in %ld)\n", nq, on, off, miss);
      CHECK(on == 0, "%s: set_exact on, %ld answers are not the exact ones", what, on);
      CHECK(off == 0, "%s: set_exact off again, %ld answers changed", what, off);
      kci_vec_searcher_free(s); free(g0); free(n0); }
    { int ivf = kci_vec_build_ivf(v, 16, 2); KciVecSearcher *s = kci_vec_searcher_new(v); int k = 10; long off = 0, on = 0, miss = 0, neg = 0;
      uint64_t *g0 = malloc(sizeof(uint64_t)*(size_t)nq*5*k), a[64], e[64]; float sa[64], se[64]; int *n0 = malloc(sizeof(int)*(size_t)nq*5);
      uint32_t voters[2] = { 0, 1 }; float qs[8] = { 0 };
      for(int pass=0; pass<3; pass++){
          if(pass == 1) CHECK(kci_vec_set_exact(v, 1, 2) == 0, "%s: set_exact(1) refused", what);
          if(pass == 2) CHECK(kci_vec_set_exact(v, 0, 0) == 0, "%s: set_exact(0) refused", what);
          for(int q=0;q<nq;q++){ const float *qq = Q + (size_t)q*dim;
              for(int w=0; w<5; w++){
                  int n = w == 0 ? kci_vec_search_ivf(s, qq, k, 1, 12, a, sa) : w == 1 ? kci_vec_search_ivf_filtered(s, qq, k, 1, 12, even, NULL, a, sa)
                        : w == 2 ? kci_vec_search_learned(s, qq, k, 1, 4, 0, a, sa) : w == 3 ? kci_vec_search_voted(s, qq, voters, 2, k, 12, a, sa)
                        : kci_vec_search_voted_short(s, qq, qs, 12, voters, 2, k, 12, a, sa);
                  uint64_t *g = g0 + ((size_t)q*5+w)*k;
                  if(pass == 0){ n0[q*5+w] = n; neg += n < 0; memcpy(g, a, sizeof(uint64_t)*(size_t)(n>0?n:0)); continue; }
                  if(pass == 2){ off += n != n0[q*5+w] || memcmp(g, a, sizeof(uint64_t)*(size_t)(n>0?n:0)) != 0; continue; }
                  int m = w == 1 ? kci_vec_search_exact_filtered(v, qq, k, 1, even, NULL, e, se) : kci_vec_search_exact(v, qq, k, 1, e, se);
                  on += n != m || memcmp(a, e, sizeof(uint64_t)*(size_t)(m>0?m:0)) != 0 || memcmp(sa, se, sizeof(float)*(size_t)(m>0?m:0)) != 0;
                  miss += n0[q*5+w] != m || memcmp(g, e, sizeof(uint64_t)*(size_t)(m>0?m:0)) != 0; } } }
      printf("  set_exact, lists (built: %s) / learned / voted: %d questions x 5 searches: on, differ from the exact answer %ld; off again, differ from before %ld (off: %ld not exact, %ld refused)\n",
             ivf == 0 ? "yes" : "no", nq, on, off, miss, neg);
      CHECK(on == 0, "%s: set_exact on, %ld list / learned / voted answers are not the exact ones", what, on);
      CHECK(off == 0, "%s: set_exact off again, %ld list / learned / voted answers changed", what, off);
      kci_vec_searcher_free(s); free(g0); free(n0); }
    kci_vec_free(v); free(c); free(X); free(Q);
}

int main(void){
    for(int metric=0; metric<3; metric++){
        run(metric, 64, 20000, 0);
        run(metric, 100, 12000, 1);
    }
    run(0, 64, 20000, 2);
    run(2, 64, 20000, 2);
    run(1, 384, 8000, 0);
    run(1, 7, 6000, 0);              /* few dimensions */
    run(1, 256, 20000, 3);           /* spread along few directions: the short rows do the work */
    run(0, 256, 20000, 3);
    run(2, 256, 20000, 3);
    printf(fails ? "\n%d FAILED\n" : "\nall passed\n", fails);
    return fails != 0;
}
