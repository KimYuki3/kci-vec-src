/*
 test_l2.c — L2 (Euclidean) indexes: kci_vec_new_l2 .
 *
 *   gcc -O2 -march=native -mprefer-vector-width=256 -I. tests/test_l2.c -lpthread -lm -o test_l2   (from the repo root)
 */
#include "kci_vec.c"
#include <stdio.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail = 1; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t g_rs = 88172645463325252ull;
static double urand(void){ g_rs ^= g_rs<<13; g_rs ^= g_rs>>7; g_rs ^= g_rs<<17; return (double)(g_rs>>11)/9007199254740992.0; }
static double grand(void){ double a=urand()+1e-12, b=urand(); return sqrt(-2*log(a))*cos(6.283185307179586*b); }

/* random direction, length lo..hi (log-uniform), shifted so the data is not centred at 0 */
static double g_lo=0.5, g_hi=2.0;
static void mkvec(float *x, int D){
    double n=0; for(int d=0;d<D;d++){ x[d]=(float)grand(); n+=(double)x[d]*x[d]; }
    double len=g_lo*pow(g_hi/g_lo, urand()); n=sqrt(n);
    for(int d=0;d<D;d++) x[d]=(float)(x[d]/n*len + (d%3==0 ? 0.3 : 0.0));
}
static double l2sq(const float *a, const float *b, int D){ double s=0; for(int d=0;d<D;d++){ double t=(double)a[d]-b[d]; s+=t*t; } return s; }
/* exact top-K by L2 over the live ids (dead[i] = 1 skips) */
static void topk(const float *X, int N, const unsigned char *dead, const float *q, int D, int K, int *ids, double *ds){
    for(int j=0;j<K;j++){ ids[j]=-1; ds[j]=1e300; }
    for(int i=0;i<N;i++){ if(dead && dead[i]) continue; double d=l2sq(X+(size_t)i*D,q,D);
        if(d<ds[K-1]){ int j=K-1; while(j>0 && ds[j-1]>d){ ds[j]=ds[j-1]; ids[j]=ids[j-1]; j--; } ds[j]=d; ids[j]=i; } }
}
static int hits(const uint64_t *got, int m, const int *want, int K){
    int h=0; for(int i=0;i<m;i++) for(int j=0;j<K;j++) if((int)got[i]==want[j]){ h++; break; } return h;
}
static int file_magic(const char *p, char out[9]){ FILE *f=fopen(p,"rb"); if(!f) return -1; size_t r=fread(out,1,8,f); fclose(f); out[8]=0; return r==8?0:-1; }

static void run_dim(int D, double lo, double hi){
    enum { N=6000, NQ=60, K=10 };
    g_lo=lo; g_hi=hi; int rec = hi/lo <= 4.01;
    printf("D=%d, lengths %.2f..%.2f\n", D, lo, hi);
    float *X=malloc(sizeof(float)*N*D), *Q=malloc(sizeof(float)*NQ*D);
    for(int i=0;i<N;i++) mkvec(X+(size_t)i*D, D);
    for(int i=0;i<NQ;i++) mkvec(Q+(size_t)i*D, D);
    KciVec *v=kci_vec_new_l2(D, 16, 200, 0);
    CHECK(v && kci_vec_is_l2(v) && kci_vec_dim(v)==D, "new_l2 / is_l2 / dim");
    kci_vec_reserve(v, N); kci_vec_keep_float(v, 1);
    for(int i=0;i<N;i++) CHECK(kci_vec_add(v, (uint64_t)i, X+(size_t)i*D)==i+1, "add %d", i);
    { int8_t c[128]={0}; CHECK(kci_vec_add_i8(v, 99999, c)==-1, "add_i8 refused for L2"); }
    int want[K]; double wd[K]; uint64_t ids[K]; float sc[K];

    int ex_hit=0; double maxrel=0;
    for(int q=0;q<NQ;q++){ topk(X,N,NULL,Q+(size_t)q*D,D,K,want,wd);
        int m=kci_vec_search_exact(v, Q+(size_t)q*D, K, 2, ids, sc); ex_hit+=hits(ids,m,want,K);
        for(int i=0;i<m;i++){ double rel=fabs(sc[i]-wd[i])/(wd[i]+1e-3); if(rel>maxrel) maxrel=rel; } }
    printf("  exact: recall %.4f, max rel. error of |q-x|^2 %.2e\n", (double)ex_hit/(NQ*K), maxrel);
    CHECK(ex_hit>=(rec ? NQ*K : NQ*K*99/100), "exact search: L2 order (%d / %d)", ex_hit, NQ*K);
    CHECK(maxrel<(rec ? 1e-4 : 1e-2), "exact search: squared distances (max rel. error %.2e)", maxrel);
    { float back[128]; CHECK(kci_vec_get_float(v, 17, back)==0, "get_float");
      double e=0, n=0; for(int d=0;d<D;d++){ e+=fabs(back[d]-X[17*D+d]); n+=fabs(X[17*D+d]); }
      CHECK(e/n<1e-5, "get_float gives the vector back (%.2e)", e/n); }

    /* lists: every list probed, large re-rank → exact */
    CHECK(kci_vec_build_ivf(v, 32, 2)==0, "build_ivf");
    KciVecSearcher *s=kci_vec_searcher_new(v);
    int iv_hit=0, iv_np_hit=0;
    for(int q=0;q<NQ;q++){ topk(X,N,NULL,Q+(size_t)q*D,D,K,want,wd);
        int m=kci_vec_search_ivf(s, Q+(size_t)q*D, K, 32, N, ids, sc); iv_hit+=hits(ids,m,want,K);
        for(int i=1;i<m;i++) CHECK(sc[i]>=sc[i-1], "ivf scores ascending");
        m=kci_vec_search_ivf(s, Q+(size_t)q*D, K, 8, 200, ids, sc); iv_np_hit+=hits(ids,m,want,K); }
    /* the same data and queries in a cosine index, unit length (what the lists find on structureless random data
     * at nprobe 8 / R 200, the yardstick for the L2 index) */
    int cos_hit=0;
    { KciVec *c=kci_vec_new(D,16,200); kci_vec_reserve(c,N); kci_vec_keep_float(c,1);
      for(int i=0;i<N;i++) kci_vec_add(c,(uint64_t)i,X+(size_t)i*D);
      kci_vec_build_ivf(c,32,2); KciVecSearcher *cs=kci_vec_searcher_new(c);
      for(int q=0;q<NQ;q++){ const float *y=Q+(size_t)q*D; int w[K]; double ws[K]; double ny=0;
          for(int d=0;d<D;d++) ny+=(double)y[d]*y[d];
          for(int j=0;j<K;j++){ w[j]=-1; ws[j]=-9; }
          for(int i=0;i<N;i++){ const float *x=X+(size_t)i*D; double dt=0,nx=0; for(int d=0;d<D;d++){ dt+=(double)x[d]*y[d]; nx+=(double)x[d]*x[d]; }
              double cv=dt/sqrt(nx*ny); if(cv>ws[K-1]){ int j=K-1; while(j>0&&ws[j-1]<cv){ ws[j]=ws[j-1]; w[j]=w[j-1]; j--; } ws[j]=cv; w[j]=i; } }
          int m=kci_vec_search_ivf(cs,y,K,8,200,ids,sc); cos_hit+=hits(ids,m,w,K); }
      kci_vec_searcher_free(cs); kci_vec_free(c); }
    printf("  lists: all probed %.4f, nprobe 8 / R 200 %.4f (cosine index, same data: %.4f)\n",
           (double)iv_hit/(NQ*K), (double)iv_np_hit/(NQ*K), (double)cos_hit/(NQ*K));
    CHECK(iv_hit>=(rec ? NQ*K : NQ*K*99/100), "lists, all probed: L2 order (%d / %d)", iv_hit, NQ*K);
    if(rec) CHECK(iv_np_hit>=cos_hit*85/100, "lists, nprobe 8: recall %.3f, below 0.85 x the cosine index's %.3f",
                  (double)iv_np_hit/(NQ*K), (double)cos_hit/(NQ*K));

    /* graph + float re-rank */
    CHECK(kci_vec_build(v, 2, NULL)==0, "build");
    CHECK(kci_vec_build_ivf(v, 32, 2)==0, "build_ivf after the graph");
    kci_vec_searcher_free(s); s=kci_vec_searcher_new(v);
    int g_hit=0;
    for(int q=0;q<NQ;q++){ topk(X,N,NULL,Q+(size_t)q*D,D,K,want,wd);
        int m=kci_vec_search_rerank(s, Q+(size_t)q*D, K, 200, 100, ids, sc); g_hit+=hits(ids,m,want,K);
        if(m>0) CHECK(fabs(sc[0]-wd[0])/(wd[0]+1e-3)<(rec ? 1e-3 : 1e-2) || (int)ids[0]!=want[0], "graph score is |q-x|^2"); }
    printf("  graph + re-rank: recall %.4f\n", (double)g_hit/(NQ*K));
    if(rec) CHECK(g_hit>=NQ*K*90/100, "graph recall %.3f", (double)g_hit/(NQ*K));

    /* save / load */
    const uint8_t key[]="test key for the l2 index";
    for(int enc=0;enc<2;enc++){
        const char *p = enc ? "_test_l2_enc.kv" : "_test_l2.kv"; char mg[9];
        CHECK(kci_vec_save(v, p, enc?key:NULL, enc?(int)sizeof key:0)==0, "save enc=%d", enc);
        CHECK(file_magic(p,mg)==0 && strcmp(mg, enc?"KCIVEC0B":"KCIVEC0A")==0, "magic %s", mg);
        KciVec *w=kci_vec_load(p, enc?key:NULL, enc?(int)sizeof key:0);
        CHECK(w && kci_vec_is_l2(w) && kci_vec_dim(w)==D, "load enc=%d", enc);
        if(w){ KciVecSearcher *t=kci_vec_searcher_new(w); int same=1;
            for(int q=0;q<NQ;q++){ uint64_t a[K], b[K]; float sa[K], sb[K];
                int m1=kci_vec_search_ivf(s, Q+(size_t)q*D, K, 8, 200, a, sa), m2=kci_vec_search_ivf(t, Q+(size_t)q*D, K, 8, 200, b, sb);
                if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(a[i]!=b[i] || sa[i]!=sb[i]) same=0; }
            CHECK(same, "loaded index answers the same (enc=%d)", enc);
            kci_vec_searcher_free(t); kci_vec_free(w); }
        remove(p); }

    /* insert / delete / compact */
    { float big[128]; for(int d=0;d<D;d++) big[d]=(float)(10.0*hi);   /* longer than anything added: refused */
      CHECK(kci_vec_insert(v, 50000, big)==-1, "insert longer than the scale refused");
      for(int d=0;d<D;d++) big[d]=(float)(lo*0.01/sqrt((double)D));   /* far shorter than the range fixed at the build */
      CHECK(kci_vec_insert(v, 50001, big)>0, "insert far shorter than the lengths of the build is taken (wide range of lengths)");
      { uint64_t one[1]; float os[1]; int m=kci_vec_search_exact(v, big, 1, 2, one, os);
        CHECK(m==1 && one[0]==50001 && os[0]<1e-3f*(float)(hi*hi), "the short vector is its own nearest (id %llu, dist2 %g)", (unsigned long long)one[0], (double)os[0]); }
      CHECK(kci_vec_delete(v, 50001)==0, "and can be deleted again");
      float *Y=malloc(sizeof(float)*(N+40)*D); memcpy(Y,X,sizeof(float)*N*D);
      unsigned char *dead=calloc(N+40,1); int n=N;
      for(int i=0;i<40;i++){ float *y=Y+(size_t)n*D; mkvec(y,D); for(int d=0;d<D;d++) y[d]*=0.9f;   /* within the range of lengths seen at the build */
          CHECK(kci_vec_insert(v, (uint64_t)n, y)>0, "insert %d", i); n++; }
      for(int i=0;i<300;i++){ int id=i*7; CHECK(kci_vec_delete(v,(uint64_t)id)==0, "delete %d", id); dead[id]=1; }
      int h1=0, h2=0;
      for(int q=0;q<NQ;q++){ topk(Y,n,dead,Q+(size_t)q*D,D,K,want,wd);
          int m=kci_vec_search_exact(v, Q+(size_t)q*D, K, 2, ids, sc); (void)m;
          kci_vec_searcher_free(s); s=kci_vec_searcher_new(v);
          m=kci_vec_search_ivf(s, Q+(size_t)q*D, K, 32, n, ids, sc); h1+=hits(ids,m,want,K); }
      CHECK(kci_vec_compact(v)==(uint32_t)(n-300), "compact");
      kci_vec_searcher_free(s); s=kci_vec_searcher_new(v);
      for(int q=0;q<NQ;q++){ topk(Y,n,dead,Q+(size_t)q*D,D,K,want,wd);
          int m=kci_vec_search_ivf(s, Q+(size_t)q*D, K, 32, n, ids, sc); h2+=hits(ids,m,want,K); }
      printf("  after insert + delete: %.4f, after compact: %.4f\n", (double)h1/(NQ*K), (double)h2/(NQ*K));
      CHECK(h1>=(rec ? NQ*K : NQ*K*99/100), "insert + delete: L2 order (%d / %d)", h1, NQ*K);
      CHECK(h2>=(rec ? NQ*K : NQ*K*99/100), "compact: L2 order, rows not transformed twice (%d / %d)", h2, NQ*K);
      free(Y); free(dead); }
    kci_vec_searcher_free(s); kci_vec_free(v);

    /* max_norm given: a longer vector is refused at add */
    v=kci_vec_new_l2(D, 16, 200, 25.0f);
    { float x[128]; for(int d=0;d<D;d++) x[d]=0; x[0]=24.0f; CHECK(kci_vec_add(v,1,x)==1, "add within max_norm");
      x[0]=26.0f; CHECK(kci_vec_add(v,2,x)==-1, "add longer than max_norm refused"); }
    kci_vec_free(v);
    v=kci_vec_new_l2(D, 16, 200, 0.0f); kci_vec_keep_float(v,1);
    { float x[128]; int ok=1;
      for(int i=0;i<2000;i++){ double n2=0, want=0.9+0.1*(i%11)/10.0; for(int d=0;d<D;d++){ x[d]=(float)grand(); n2+=(double)x[d]*x[d]; }
          for(int d=0;d<D;d++) x[d]=(float)(x[d]/sqrt(n2)*want); ok &= kci_vec_add(v,(uint64_t)i+1,x)>0; }
      CHECK(ok && kci_vec_build_ivf(v, 16, 2)==0, "narrow lengths: build");
      for(int d=0;d<D;d++) x[d]=(float)(0.95/sqrt((double)D)); CHECK(kci_vec_insert(v, 70001, x)>0, "narrow lengths: a vector inside the range is taken");
      for(int d=0;d<D;d++) x[d]=(float)(0.05/sqrt((double)D)); CHECK(kci_vec_insert(v, 70002, x)==-1, "narrow lengths: a far shorter vector is refused");
      for(int d=0;d<D;d++) x[d]=(float)(3.0/sqrt((double)D));  CHECK(kci_vec_insert(v, 70003, x)==-1, "narrow lengths: a longer vector is refused"); }
    kci_vec_free(v);
    v=kci_vec_new_l2(D, 16, 200, 17.0f); kci_vec_keep_float(v,1);
    { float x[128]; int ok=1;
      for(int i=0;i<2000;i++){ mkvec(x,D); for(int d=0;d<D;d++) x[d]*=(float)(1+i%7)/(float)hi; ok &= kci_vec_add(v,(uint64_t)i+1,x)>0; }
      for(int d=0;d<D;d++) x[d]=(float)(16.99/sqrt((double)D)); ok &= kci_vec_add(v, 9000, x)>0;
      CHECK(ok && kci_vec_build_ivf(v, 16, 2)==0, "max_norm with one long vector: build");
      for(int d=0;d<D;d++) x[d]=0; x[0]=0.001f; CHECK(kci_vec_insert(v, 9001, x)>0, "a vector shorter than any of the build is taken");
      { uint64_t one[1]; float os[1]; CHECK(kci_vec_search_exact(v, x, 1, 2, one, os)==1 && one[0]==9001, "and found as its own nearest"); }
      x[0]=0; CHECK(kci_vec_insert(v, 9002, x)>0, "the zero vector is taken");
      x[0]=17.5f; CHECK(kci_vec_insert(v, 9003, x)==-1, "longer than max_norm is still refused"); }
    kci_vec_free(v);
    free(X); free(Q);
}

static void far_from_origin(void){
    enum { D=64, N=8000, NQ=100, K=10 };
    printf("far from the origin: D=%d, coordinates 10 +- 1\n", D);
    float *X=malloc(sizeof(float)*N*D), *Q=malloc(sizeof(float)*NQ*D);
    for(int i=0;i<N*D;i++) X[i]=(float)(10.0+grand());
    for(int i=0;i<NQ*D;i++) Q[i]=(float)(10.0+grand());
    KciVec *c=kci_vec_new_l2(D,16,200,0.0f), *o=kci_vec_new_l2(D,16,200,200.0f);
    kci_vec_keep_float(c,1); kci_vec_keep_float(o,1);
    for(int i=0;i<N;i++){ CHECK(kci_vec_add(c,(uint64_t)i,X+(size_t)i*D)>0 && kci_vec_add(o,(uint64_t)i,X+(size_t)i*D)>0, "add %d", i); }
    CHECK(kci_vec_build(c,2,NULL)==0 && kci_vec_build(o,2,NULL)==0, "build");
    KciVecSearcher *sc_=kci_vec_searcher_new(c), *so=kci_vec_searcher_new(o);
    int want[K]; double wd[K]; uint64_t ids[K]; float sc[K]; int hc=0, ho=0, he=0; double maxrel=0;
    for(int q=0;q<NQ;q++){ const float *y=Q+(size_t)q*D; topk(X,N,NULL,y,D,K,want,wd);
        /* width 19 (< 2k): at 2k and above a search whose 1-byte scores cannot tell the candidates apart widens itself
         * (same day), which lifts the index without the mean from 0.045 to 0.865 at width 40 by searching far wider.
         * Below 2k both are searched at the width given, and the rows themselves are compared. */
        int m=kci_vec_search_rerank(sc_, y, K, 19, 19, ids, sc); hc+=hits(ids,m,want,K);
        for(int i=0;i<m;i++) if((int)ids[i]==want[i]){ double rel=fabs(sc[i]-wd[i])/(wd[i]+1e-3); if(rel>maxrel) maxrel=rel; }
        m=kci_vec_search_rerank(so, y, K, 19, 19, ids, sc); ho+=hits(ids,m,want,K);
        m=kci_vec_search_exact(c, y, K, 2, ids, sc); he+=hits(ids,m,want,K); }
    printf("  graph, ef 19: recall %.4f with the mean taken off, %.4f as the vectors are; exact %.4f; max rel. error of |q-x|^2 %.2e\n",
           (double)hc/(NQ*K), (double)ho/(NQ*K), (double)he/(NQ*K), maxrel);
    CHECK(hc>=ho+NQ*K*30/100, "the mean taken off finds more at the same width (%d against %d of %d)", hc, ho, NQ*K);
    CHECK(he==NQ*K, "exact search: L2 order (%d / %d)", he, NQ*K);
    CHECK(maxrel<1e-3, "scores are |q-x|^2 of the vectors as given (max rel. error %.2e)", maxrel);
    { float back[D]; double e=0; CHECK(kci_vec_get_float(c, 123, back)==0, "get_float"); const size_t id=(size_t)kci_vec_row_id(c, 123);   /* a build reorders the rows */
      for(int d=0;d<D;d++) e+=fabs(back[d]-X[id*D+d]);
      CHECK(e/D<1e-4, "get_float gives the vector back as given (%.2e)", e/D); }
    { float x[D]; for(int d=0;d<D;d++) x[d]=(float)(10.0+grand());
      CHECK(kci_vec_insert(c, 90001, x)>0, "insert after the build");
      uint64_t one[1]; float os[1]; CHECK(kci_vec_search_exact(c, x, 1, 2, one, os)==1 && one[0]==90001 && os[0]<1e-3f, "and it is its own nearest (dist2 %g)", (double)os[0]);
      for(int d=0;d<D;d++) x[d]=1000.0f; CHECK(kci_vec_insert(c, 90002, x)==-1, "a vector far outside is refused");
      CHECK(kci_vec_delete(c, 90001)==0, "delete"); }
    /* files: the mean travels with the index under a magic of its own; the index without a mean keeps 06 / 07 */
    const uint8_t key[]="test key for the l2 index";
    for(int enc=0;enc<2;enc++){ const char *p="_test_l2_c.kv"; char mg[9];
        CHECK(kci_vec_save(c, p, enc?key:NULL, enc?(int)sizeof key:0)==0 && file_magic(p,mg)==0 && strcmp(mg, enc?"KCIVEC0B":"KCIVEC0A")==0, "save: magic %s", mg);
        KciVec *w=kci_vec_load(p, enc?key:NULL, enc?(int)sizeof key:0); CHECK(w && kci_vec_is_l2(w) && kci_vec_dim(w)==D, "load enc=%d", enc);
        if(w){ KciVecSearcher *t=kci_vec_searcher_new(w); int same=1;
            for(int q=0;q<NQ;q++){ uint64_t a[K], b[K]; float sa[K], sb[K]; const float *y=Q+(size_t)q*D;
                int m1=kci_vec_search_rerank(sc_, y, K, 40, 40, a, sa), m2=kci_vec_search_rerank(t, y, K, 40, 40, b, sb);
                if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(a[i]!=b[i] || sa[i]!=sb[i]) same=0; }
            CHECK(same, "the loaded index answers the same, scores too (enc=%d)", enc);
            { float back[D]; double e=0; kci_vec_get_float(w, 7, back); const size_t id=(size_t)kci_vec_row_id(w, 7); for(int d=0;d<D;d++) e+=fabs(back[d]-X[id*D+d]); CHECK(e/D<1e-4, "and gives the vectors back as given"); }
            kci_vec_searcher_free(t); kci_vec_free(w); }
        if(enc){ CHECK(kci_vec_load(p, (const uint8_t*)"wrong", 5)==NULL, "wrong key refused"); }
        else { /* the same bytes under the old magic, as a reader that knew no mean would take them: shown, not asserted */
            FILE *f=fopen(p,"r+b"); if(f){ fwrite("KCIVEC06",1,8,f); fclose(f); }
            KciVec *w2=kci_vec_load(p, NULL, 0);
            if(w2){ uint64_t a[K]; float sa[K]; int h=0; KciVecSearcher *t=kci_vec_searcher_new(w2);
                for(int q=0;q<NQ;q++){ topk(X,N,NULL,Q+(size_t)q*D,D,K,want,wd); int m=kci_vec_search_rerank(t, Q+(size_t)q*D, K, 40, 40, a, sa); h+=hits(a,m,want,K); }
                printf("  (read under the old magic the file loads and finds %.3f: why the magic is new)\n", (double)h/(NQ*K));
                kci_vec_searcher_free(t); kci_vec_free(w2); }
            else printf("  (read under the old magic the file does not load)\n"); }
        remove(p); }
    { const char *p="_test_l2_o.kv"; char mg[9];
      CHECK(kci_vec_save(o, p, NULL, 0)==0 && file_magic(p,mg)==0 && strcmp(mg,"KCIVEC06")==0, "an index with max_norm keeps the magic of before (%s)", mg);
      KciVec *w=kci_vec_load(p, NULL, 0); CHECK(w && kci_vec_is_l2(w), "and loads");
      if(w){ KciVecSearcher *t=kci_vec_searcher_new(w); int same=1;
          for(int q=0;q<NQ;q++){ uint64_t a[K], b[K]; float sa[K], sb[K]; const float *y=Q+(size_t)q*D;
              int m1=kci_vec_search_rerank(so, y, K, 40, 40, a, sa), m2=kci_vec_search_rerank(t, y, K, 40, 40, b, sb);
              if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(a[i]!=b[i] || sa[i]!=sb[i]) same=0; }
          CHECK(same, "with the same answers");
          kci_vec_searcher_free(t); kci_vec_free(w); }
      remove(p); }
    /* image / attach / thaw */
    { const char *p="_test_l2_c.img"; char mg[9];
      CHECK(kci_vec_build_ivf(c, 32, 2)==0 && kci_vec_image_save(c, p)==0 && file_magic(p,mg)==0 && strcmp(mg,"KCIVIMG2")==0, "image: magic %s", mg);
      KciVec *a=kci_vec_attach(p); CHECK(a && kci_vec_is_l2(a), "attach");
      if(a){ KciVecSearcher *t=kci_vec_searcher_new(a), *u=kci_vec_searcher_new(c); int same=1;
          for(int q=0;q<NQ;q++){ uint64_t x[K], y2[K]; float sx[K], sy[K]; const float *y=Q+(size_t)q*D;
              int m1=kci_vec_search_ivf(u, y, K, 8, 200, x, sx), m2=kci_vec_search_ivf(t, y, K, 8, 200, y2, sy);
              if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(x[i]!=y2[i] || sx[i]!=sy[i]) same=0; }
          CHECK(same, "the attached image answers the same");
          KciVec *th=kci_vec_thaw(a); CHECK(th && kci_vec_is_l2(th), "thaw");
          if(th){ float back[D]; double e=0; kci_vec_get_float(th, 9, back); const size_t id=(size_t)kci_vec_row_id(th, 9); for(int d=0;d<D;d++) e+=fabs(back[d]-X[id*D+d]); CHECK(e/D<1e-4, "thawed: the vectors as given");
              kci_vec_free(th); }
          kci_vec_searcher_free(t); kci_vec_searcher_free(u); kci_vec_free(a); }
      CHECK(kci_vec_build_ivf(o, 32, 2)==0 && kci_vec_image_save(o, p)==0 && file_magic(p,mg)==0 && strcmp(mg,"KCIVIMG1")==0, "image of an index with max_norm: the magic of before (%s)", mg);
      remove(p); }
    kci_vec_searcher_free(sc_); kci_vec_searcher_free(so); kci_vec_free(c); kci_vec_free(o); free(X); free(Q);
}

static void lengths_far_apart(void){
    enum { D=96, N=12000, NQ=100, K=10 };
    printf("lengths far apart: D=%d, 97 %% about 1 from the mean, 3 %% up to 12\n", D);
    float *X=malloc(sizeof(float)*N*D), *Q=malloc(sizeof(float)*NQ*D);
    for(int i=0;i<N;i++){ double len = i%33==0 ? 2.0+10.0*urand() : 0.8+0.4*urand(), n=0; float *x=X+(size_t)i*D;
        for(int d=0;d<D;d++){ x[d]=(float)grand(); n+=(double)x[d]*x[d]; }
        for(int d=0;d<D;d++) x[d]=(float)(x[d]/sqrt(n)*len + 3.0); }
    for(int i=0;i<NQ;i++){ double len = i%10==0 ? 2.0+10.0*urand() : 0.8+0.4*urand(), n=0; float *x=Q+(size_t)i*D;   /* some queries out among the long ones */
        for(int d=0;d<D;d++){ x[d]=(float)grand(); n+=(double)x[d]*x[d]; }
        for(int d=0;d<D;d++) x[d]=(float)(x[d]/sqrt(n)*len + 3.0); }
    KciVec *c=kci_vec_new_l2(D,16,200,0.0f), *o=kci_vec_new_l2(D,16,200,60.0f);
    kci_vec_keep_float(c,1); kci_vec_keep_float(o,1);
    for(int i=0;i<N;i++){ CHECK(kci_vec_add(c,(uint64_t)i,X+(size_t)i*D)>0 && kci_vec_add(o,(uint64_t)i,X+(size_t)i*D)>0, "add %d", i); }
    CHECK(kci_vec_build(c,2,NULL)==0 && kci_vec_build(o,2,NULL)==0, "build");
    CHECK(c->clr>0 && c->clr<0.5f && o->clr==0, "the codes' own transform is in use (scale at %.3f of the longest), and not with a max_norm", (double)c->clr);
    KciVecSearcher *sc_=kci_vec_searcher_new(c), *so=kci_vec_searcher_new(o);
    int want[K]; double wd[K]; uint64_t ids[K]; float sc[K]; int hc=0, ho=0, he=0, h8=0; double maxrel=0, rel8=0; int n8=0;
    for(int q=0;q<NQ;q++){ const float *y=Q+(size_t)q*D; topk(X,N,NULL,y,D,K,want,wd);
        /* width 19 (< 2k): no search widens itself there, so the rows themselves are compared */
        int m=kci_vec_search_rerank(sc_, y, K, 19, 19, ids, sc); hc+=hits(ids,m,want,K);
        for(int i=0;i<m;i++) if((int)ids[i]==want[i]){ double rel=fabs(sc[i]-wd[i])/(wd[i]+1e-3); if(rel>maxrel) maxrel=rel; }
        m=kci_vec_search_rerank(so, y, K, 19, 19, ids, sc); ho+=hits(ids,m,want,K);
        m=kci_vec_search_exact(c, y, K, 2, ids, sc); he+=hits(ids,m,want,K);
        for(int i=0;i<m;i++){ double rel=fabs(sc[i]-wd[i])/(wd[i]+1e-3); if(rel>maxrel) maxrel=rel; }
        /* the search without the float pass: its scores are the 1-byte rows'. For a short vector they must be near
         * the true distance (a long one is scored as its shortened copy, so those are left out here) */
        m=kci_vec_search_r(sc_, y, K, 100, ids, sc); h8+=hits(ids,m,want,K);
        if(q%10!=0) for(int i=0;i<m;i++) if(ids[i]%33!=0){ const float *x=X+(size_t)ids[i]*D; double d2=0; for(int d=0;d<D;d++){ double t=(double)y[d]-x[d]; d2+=t*t; }
            double rel=fabs(sc[i]-d2)/(d2+1e-3); if(rel>rel8) rel8=rel; n8++; } }
    printf("  graph, ef 19: recall %.4f with the codes' own transform, %.4f with the rows of before; exact %.4f; without the float pass (ef 100) %.4f, its scores within %.3f of the true distance (%d rows)\n",
           (double)hc/(NQ*K), (double)ho/(NQ*K), (double)he/(NQ*K), (double)h8/(NQ*K), rel8, n8);
    CHECK(hc>=ho+NQ*K*10/100, "the codes' own transform finds more at the same width (%d against %d of %d)", hc, ho, NQ*K);
    CHECK(he==NQ*K, "exact search: L2 order (%d / %d)", he, NQ*K);
    CHECK(maxrel<1e-3, "scores with the float pass are |q-x|^2 of the vectors as given (max rel. error %.2e)", maxrel);
    CHECK(n8>300 && rel8<0.25, "scores without the float pass are near |q-x|^2 for vectors within the scale (max rel. error %.3f)", rel8);
    { float back[D]; double e=0; uint32_t row=5; while(kci_vec_row_id(c,row)%33!=0) row++;        /* a long vector */
      const size_t id=(size_t)kci_vec_row_id(c,row); CHECK(kci_vec_get_float(c, row, back)==0, "get_float");
      for(int d=0;d<D;d++) e+=fabs(back[d]-X[id*D+d]);
      CHECK(e/D<1e-4, "get_float gives a long vector back as given, not shortened (%.2e)", e/D); }
    { float x[D]; double n=0; for(int d=0;d<D;d++){ x[d]=(float)grand(); n+=(double)x[d]*x[d]; }
      for(int d=0;d<D;d++) x[d]=(float)(x[d]/sqrt(n)*9.0 + 3.0);                                   /* a long vector, after the build */
      CHECK(kci_vec_insert(c, 90001, x)>0, "insert a long vector after the build");
      uint64_t one[1]; float os[1]; KciVecSearcher *t=kci_vec_searcher_new(c);
      CHECK(kci_vec_search_exact(c, x, 1, 2, one, os)==1 && one[0]==90001 && os[0]<1e-2f, "the exact search finds it as its own nearest, at distance 0 (id %llu, dist2 %g)", (unsigned long long)one[0], (double)os[0]);
      CHECK(kci_vec_search_rerank(t, x, 1, 2048, 2048, one, os)==1 && one[0]==90001 && os[0]<1e-2f, "a wide graph search finds it too (id %llu, dist2 %g)", (unsigned long long)one[0], (double)os[0]);
      kci_vec_searcher_free(t); CHECK(kci_vec_delete(c, 90001)==0, "delete"); }
    /* files and images carry the codes' transform; loaded, the answers are the same */
    const uint8_t key[]="test key for the l2 index";
    for(int enc=0;enc<2;enc++){ const char *p="_test_l2_f.kv";
        CHECK(kci_vec_save(c, p, enc?key:NULL, enc?(int)sizeof key:0)==0, "save enc=%d", enc);
        KciVec *w=kci_vec_load(p, enc?key:NULL, enc?(int)sizeof key:0); CHECK(w && kci_vec_is_l2(w) && w->clr==c->clr && w->cllam==c->cllam && w->clab==c->clab && w->clM2==c->clM2, "load enc=%d: the codes' transform is the same", enc);
        if(w){ KciVecSearcher *t=kci_vec_searcher_new(w); int same=1;
            for(int q=0;q<NQ;q++){ uint64_t a[K], b[K]; float sa[K], sb[K]; const float *y=Q+(size_t)q*D;
                int m1=kci_vec_search_rerank(sc_, y, K, 40, 40, a, sa), m2=kci_vec_search_rerank(t, y, K, 40, 40, b, sb);
                if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(a[i]!=b[i] || sa[i]!=sb[i]) same=0;
                m1=kci_vec_search_r(sc_, y, K, 40, a, sa); m2=kci_vec_search_r(t, y, K, 40, b, sb);
                if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(a[i]!=b[i] || sa[i]!=sb[i]) same=0; }
            CHECK(same, "the loaded index answers the same, with and without the float pass (enc=%d)", enc);
            kci_vec_searcher_free(t); kci_vec_free(w); }
        remove(p); }
    { const char *p="_test_l2_f.img";
      CHECK(kci_vec_build_ivf(c, 32, 2)==0 && kci_vec_image_save(c, p)==0, "image");
      KciVec *a=kci_vec_attach(p); CHECK(a && kci_vec_is_l2(a) && a->clr==c->clr && a->clM2==c->clM2, "attach: the codes' transform is the same");
      if(a){ KciVecSearcher *t=kci_vec_searcher_new(a), *u=kci_vec_searcher_new(c); int same=1;
          for(int q=0;q<NQ;q++){ uint64_t x[K], y2[K]; float sx[K], sy[K]; const float *y=Q+(size_t)q*D;
              int m1=kci_vec_search_ivf(u, y, K, 8, 200, x, sx), m2=kci_vec_search_ivf(t, y, K, 8, 200, y2, sy);
              if(m1!=m2) same=0; for(int i=0;i<m1 && i<m2;i++) if(x[i]!=y2[i] || sx[i]!=sy[i]) same=0; }
          CHECK(same, "the attached image answers the same");
          KciVec *th=kci_vec_thaw(a); CHECK(th && th->clr==c->clr, "thaw keeps it"); if(th) kci_vec_free(th);
          kci_vec_searcher_free(t); kci_vec_searcher_free(u); kci_vec_free(a); }
      remove(p); }
    kci_vec_searcher_free(sc_); kci_vec_searcher_free(so); kci_vec_free(c); kci_vec_free(o); free(X); free(Q);
}

static double far_u(uint64_t *s){ *s^=*s<<13; *s^=*s>>7; *s^=*s<<17; return (double)(*s>>11)*(1.0/9007199254740992.0); }
static void one_far_row(void){
    int miss=0, miss_loaded=0; static float X[4002][8]; uint64_t ids[4002];
    for(int r=0;r<120;r++){ uint64_t s=0x9E3779B97F4A7C15ull*(uint64_t)(r+1); int n=0;
        for(int i=1;i<=4000;i++){ if(i==12) continue; for(int d=0;d<8;d++) X[n][d]=(float)((far_u(&s)-0.5)*(1+(i%7))); ids[n++]=(uint64_t)i; }
        memcpy(X[n],X[10],sizeof X[n]); ids[n++]=90011; for(int d=0;d<8;d++) X[n][d]=6; ids[n++]=90012;
        double mx=0; for(int i=0;i<n;i++){ double a=0; for(int d=0;d<8;d++) a+=(double)X[i][d]*X[i][d]; if(a>mx) mx=a; }
        KciVec *v=kci_vec_new_l2(8,0,0,(float)(sqrt(mx)*1.0001)); kci_vec_keep_float(v,1);
        for(int i=0;i<n;i++) kci_vec_add(v,ids[i],X[i]);
        if(kci_vec_build_ivf(v,16,4)!=0){ CHECK(0, "far row: build_ivf"); kci_vec_free(v); continue; }
        float q[8]; for(int d=0;d<8;d++) q[d]=6;
        KciVecSearcher *t=kci_vec_searcher_new(v); uint64_t o=0; float sc=0;
        if(kci_vec_search_ivf(t,q,1,16,200,&o,&sc)!=1 || o!=90012) miss++;
        kci_vec_searcher_free(t);
        if(r<20){ const char *p="_test_l2_far.kv"; KciVec *w=NULL;
            if(kci_vec_save(v,p,NULL,0)==0) w=kci_vec_load(p,NULL,0);
            if(w){ t=kci_vec_searcher_new(w); if(kci_vec_search_ivf(t,q,1,16,200,&o,&sc)!=1 || o!=90012) miss_loaded++;
                kci_vec_searcher_free(t); kci_vec_free(w); } else miss_loaded++;
            remove(p); }
        kci_vec_free(v); }
    CHECK(miss==0, "far row: the query that is the long vector finds it, lists all probed, shortlist 200 (missed %d / 120)", miss);
    CHECK(miss_loaded==0, "far row: also after save / load (missed %d / 20)", miss_loaded);
}

int main(void){
    CHECK(kci_vec_new_l2(0,16,200,0)==NULL && kci_vec_new_l2(8,16,200,-1)==NULL && kci_vec_new_l2(8,16,200,NAN)==NULL
          && kci_vec_new_l2(8,16,200,INFINITY)==NULL, "bad args refused");
    { KciVec *c=kci_vec_new(32,16,200); float x[32]; char mg[9];   /* cosine files keep their magic */
      kci_vec_keep_float(c,1); for(int i=0;i<200;i++){ mkvec(x,32); kci_vec_add(c,i,x); }
      CHECK(kci_vec_is_l2(c)==0, "cosine is not l2");
      kci_vec_build_ivf(c,8,1); kci_vec_save(c,"_test_l2_cos.kv",NULL,0);
      CHECK(file_magic("_test_l2_cos.kv",mg)==0 && strcmp(mg,"KCIVEC04")==0, "cosine magic %s", mg);
      remove("_test_l2_cos.kv"); kci_vec_free(c); }
    run_dim(25, 0.5, 2); run_dim(32, 0.5, 2); run_dim(100, 0.5, 2);
    run_dim(32, 0.05, 20);
    far_from_origin();
    lengths_far_apart();
    one_far_row();
    printf(g_fail ? "FAILED\n" : "PASSED\n");
    return g_fail;
}
