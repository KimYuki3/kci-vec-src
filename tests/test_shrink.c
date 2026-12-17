/* kci_vec_shrink: the smallest search-only index.
 *   gcc -O2 -march=native -I. tests/test_shrink.c -lpthread -lm -o test_shrink     (includes kci_vec.c; run under ASan too)
 * Checks, for cosine, L2 and inner product: scores of all rows close to the floats', exact / re-ranked / filtered
 * answers near the ones of the full index, no deleted id, the same index each time; refused without floats and twice;
 * writes refused after. */
#include "../kci_vec.c"
#include <stdio.h>
static int fails;
#define CHECK(c, ...) do{ if(!(c)){ fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static uint32_t rs=4711u;
static float rnd(void){ rs=rs*1664525u+1013904223u; return (float)((rs>>8)&0xFFFF)/65536.0f-0.5f; }
static int even(uint64_t id, void *c){ (void)c; return id%2==0; }
enum { N=8000, NQ=60, K=10, LAT=30 };
static uint64_t rows_bytes(KciVec *v){ uint64_t p[6]; kci_vec_plain_bytes(v,p); return p[5]+(uint64_t)kci_vec_qg_bytes(v)+(v->qg->P8 ? (uint64_t)v->count*v->qg->cd : 0); }

static void one(int D, int metric, int res, int low){
    float *x=malloc(sizeof(float)*N*D), *q=malloc(sizeof(float)*NQ*D), *mix=malloc(sizeof(float)*LAT*D); int cd=D*2/3/2*2, gd=cd/2/2*2;
    for(int i=0;i<LAT*D;i++) mix[i]=rnd();
    for(int i=0;i<N+NQ;i++){ float z[LAT], *o = i<N ? x+(size_t)i*D : q+(size_t)(i-N)*D; for(int a=0;a<LAT;a++) z[a]=rnd()*(1+3.0f/(1+a)); for(int d=0;d<D;d++){ o[d]=0.3f*rnd()+0.2f; for(int a=0;a<LAT;a++) o[d]+=z[a]*mix[a*D+d]; } }
    KciVec *v[2]; static uint64_t id[4][NQ][K]; float sc[K]; double sum[2][3];
    for(int t=0;t<2;t++){                                                           /* halves + search_only, shrink */
        KciVec *w=v[t]= metric==0 ? kci_vec_new(D,16,100) : metric==1 ? kci_vec_new_l2(D,16,100,0.0f) : kci_vec_new_ip(D,16,100,0.0f);
        kci_vec_keep_float(w,1); for(int i=0;i<N;i++) kci_vec_add(w,(uint64_t)i+1,x+(size_t)i*D);
        CHECK(kci_vec_shrink(w,0,0)==-1, "not built: refused"); kci_vec_build(w,1,NULL);
        for(int i=0;i<20;i++) kci_vec_delete(w,(uint64_t)(7+31*i));
        CHECK((res ? kci_vec_build_qg_res(w,cd,gd,0) : kci_vec_build_qg_ex(w,2,cd,0))==0, "build_qg");
        if(t==0) for(int j=0;j<NQ;j++){ CHECK(kci_vec_search_exact(w,q+(size_t)j*D,K,1,id[0][j],sc)==K, "truth"); KciVecSearcher *s=kci_vec_searcher_new(w); kci_vec_searcher_set_qg(s,0); CHECK(kci_vec_search_filtered(s,q+(size_t)j*D,K,600,600,even,NULL,id[1][j],sc)==K, "filtered truth"); kci_vec_searcher_free(s); }
        float *keep=NULL; int dd=w->dim; if(t==1){ keep=malloc(sizeof(float)*N*dd); memcpy(keep,w->vf,sizeof(float)*N*dd); CHECK(kci_vec_shrink(w,3,0)==-1, "low 3: refused"); }
        if(t==0) CHECK(kci_vec_half_floats(w)==0 && kci_vec_shrink(w,low,0)==-1 && kci_vec_search_only(w)==0, "halves");
        else{ CHECK(kci_vec_shrink(w,low,0)==0 && kci_vec_shrink(w,low,0)==-1 && kci_vec_has_halves(w)==3, "shrink");
            float qf[dd]; int16_t hw[KV_HQ_N(w)]; float far=0; for(int d=0;d<dd;d++) qf[d]=rnd(); l2norm(dd,qf,qf); KvHq h=kv_hq(w,qf,hw);
            for(uint32_t i=0;i<N;i++){ float e=fabsf(kv_vh_dot(w,&h,i)-fdot(dd,qf,keep+(size_t)i*dd)); if(e>far) far=e; }
            CHECK(far<(low==4 ? 5e-3f : 8e-3f), "a score off by %.5f", far);
            printf("D %3d metric %d res %d low %d: scores within %.5f; ", D, metric, res, low, far); free(keep); }
        long h0=0,h1=0,h2=0; KciVecSearcher *s=kci_vec_searcher_new(w);
        for(int j=0;j<NQ;j++){ uint64_t a[3][K], b[K]; float sa[K], sb[K]; const float *y=q+(size_t)j*D;
            CHECK(kci_vec_search_exact(w,y,K,1,a[0],sc)==K && kci_vec_search_rerank(s,y,K,150,150,a[1],sa)==K && kci_vec_search_filtered(s,y,K,150,150,even,NULL,a[2],sc)==K, "searches");
            CHECK(kci_vec_search_rerank(s,y,K,150,150,b,sb)==K && !memcmp(b,a[1],sizeof b) && !memcmp(sa,sb,sizeof sa), "the same twice");
            for(int m=0;m<3;m++) for(int c=0;c<K;c++){ if(m==2) CHECK(a[2][c]%2==0, "filter"); for(int i=0;i<20;i++) CHECK(a[m][c]!=(uint64_t)(7+31*i), "a deleted id came back");
                for(int e=0;e<K;e++) if(a[m][c]==id[m==2][j][e]){ if(m==0) h0++; else if(m==1) h1++; else h2++; } } }
        sum[t][0]=h0/(double)(NQ*K); sum[t][1]=h1/(double)(NQ*K); sum[t][2]=h2/(double)(NQ*K);
        CHECK(kci_vec_insert(w,999999,x)<0 && kci_vec_delete(w,3)<0 && kci_vec_build(w,1,NULL)<0 && kci_vec_half_floats(w)<0, "writes refused");
        kci_vec_searcher_free(s); }
    uint64_t b0=rows_bytes(v[0]), b1=rows_bytes(v[1]);
    printf("exact %.3f -> %.3f, graph %.3f -> %.3f, filtered %.3f -> %.3f, %llu -> %llu bytes a row\n", sum[0][0],sum[1][0],sum[0][1],sum[1][1],sum[0][2],sum[1][2], (unsigned long long)b0/N, (unsigned long long)b1/N);
    CHECK(b1<b0 && sum[1][0]>=sum[0][0]-0.03 && sum[1][1]>=sum[0][1]-0.03 && sum[1][2]>=sum[0][2]-0.03, "answers or size");
    kci_vec_free(v[0]); kci_vec_free(v[1]); free(x); free(q); free(mix);
}
int main(void){
    for(int n=1;n<=200;n++) for(int bits=2;bits<=4;bits+=2){ uint8_t a[200]; int16_t w[200]; int32_t s=0; for(int i=0;i<n;i++){ a[i]=(uint8_t)((int)(rnd()*1e5f+6e4f)&((1<<bits)-1)); w[i]=(int16_t)(rnd()*60000); s+=a[i]*w[i]; }
        size_t pb = bits==4 ? kv_pk4(n) : kv_pk2(n); uint8_t *p=malloc(pb); kv_pack(bits,n,a,p); CHECK(kv_dot_i16pk(bits,n,w,p)==s, "packed sum, %d bits, n %d", bits, n); free(p); }
    for(int m=0;m<3;m++) for(int low=2;low<=4;low+=2){ one(96,m,1,low); one(101,m,1,low); }
    one(77,0,0,2); one(96,1,0,4); one(32,0,1,2);
    { KciVec *v=kci_vec_new(16,8,30); float x[16]={1}; for(int i=0;i<300;i++){ for(int d=0;d<16;d++) x[d]=rnd(); kci_vec_add(v,(uint64_t)i+1,x); } kci_vec_build(v,1,NULL);
      CHECK(kci_vec_build_qg_res(v,8,8,1)==0 && kci_vec_shrink(v,0,1)==-1, "no floats: refused"); kci_vec_free(v);
      v=kci_vec_new(16,8,30); kci_vec_keep_float(v,1); for(int i=0;i<300;i++){ for(int d=0;d<16;d++) x[d]=rnd(); kci_vec_add(v,(uint64_t)i+1,x); } kci_vec_build(v,1,NULL);
      CHECK(kci_vec_build_qg(v,2,1)==0 && !kci_vec_is_search_only(v) && kci_vec_shrink(v,0,1)==0 && kci_vec_is_search_only(v) && v->qg->cd==10 && v->qg->gd==8, "no short rows: made here"); kci_vec_free(v); }
    for(int D=6;D<=40;D+=D<12 ? 1 : 14) for(int m=0;m<3;m++){                          /* one call after the build, small dimensions */
      KciVec *v= m==0 ? kci_vec_new(D,8,60) : m==1 ? kci_vec_new_l2(D,8,60,0.0f) : kci_vec_new_ip(D,8,60,0.0f); float x[40]; kci_vec_keep_float(v,1);
      for(int i=0;i<2000;i++){ for(int d=0;d<D;d++) x[d]=rnd(); kci_vec_add(v,(uint64_t)i+1,x); } kci_vec_build(v,1,NULL);
      uint64_t a[K], b[K]; float s[K]; CHECK(kci_vec_search_exact(v,x,K,1,a,s)==K, "truth"); const int r=kci_vec_shrink(v,0,1); CHECK(r==(v->dim>8 ? 0 : -1), "D %d metric %d: %d", D, m, r);
      KciVecSearcher *q=kci_vec_searcher_new(v); int hit=0; CHECK(kci_vec_search_rerank(q,x,K,200,200,b,s)==K, "search"); for(int i=0;i<K;i++) for(int j=0;j<K;j++) hit+=a[i]==b[j];
      CHECK(hit>=K-2, "D %d metric %d: %d of %d", D, m, hit, K); kci_vec_searcher_free(q); kci_vec_free(v); }
    CHECK(kci_vec_shrink(NULL,0,0)==-1, "NULL");
    if(fails){ printf("%d FAILED\n", fails); return 1; }
    printf("ALL PASS\n"); return 0;
}
