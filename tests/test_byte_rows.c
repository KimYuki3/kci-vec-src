/* kci_vec_byte_floats: the rows of the exact pass at 1 byte a coordinate.
 *   gcc -O2 -march=native -I. tests/test_byte_rows.c -lpthread -lm -o test_byte_rows     (includes kci_vec.c)
 * Checks, for cosine, L2 and inner product and for dimensions that are and are not a multiple of the SIMD step:
 * the integer sum against a plain loop, at the largest values too (no overflow at 20,000 coordinates); the score of a row
 * against the float one; the ranking of all rows against the floats', on data with a common offset and coordinates of
 * very different widths, where the index's own int8 rows do worse; a coordinate that never moves, a constant column, equal
 * rows; refused when not built, without floats, after the halves, and twice; the memory is half of the halves'.
 */
#include "../kci_vec.c"
#include <stdio.h>
static int fails;
#define CHECK(c, ...) do{ if(!(c)){ fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static uint32_t rs=99u;
static float rnd(void){ rs=rs*1664525u+1013904223u; return (float)((rs>>8)&0xFFFF)/65536.0f-0.5f; }
enum { N=6000, NQ=60, K=10 };

static void one(int D, int metric){
    float *x=malloc(sizeof(float)*N*D), *q=malloc(sizeof(float)*NQ*D), *off=malloc(sizeof(float)*D), *wd=malloc(sizeof(float)*D);
    for(int d=0;d<D;d++){ off[d]=0.6f*rnd(); wd[d]= d%7==0 ? 1.5f : 0.15f; }
    wd[3]=0;                                                                        /* a column that never moves */
    for(int i=0;i<N;i++) for(int d=0;d<D;d++) x[(size_t)i*D+d]=off[d]+wd[d]*rnd();
    memcpy(x+(size_t)10*D, x+(size_t)11*D, sizeof(float)*D);
    for(int i=0;i<NQ;i++) for(int d=0;d<D;d++) q[(size_t)i*D+d]=off[d]+wd[d]*rnd();
    KciVec *v[3]; static uint64_t id[3][NQ][K]; static float sc[3][NQ][K];
    for(int t=0;t<3;t++){                                                           /* floats, halves, byte rows */
        v[t]= metric==0 ? kci_vec_new(D,16,60) : metric==1 ? kci_vec_new_l2(D,16,60,0.0f) : kci_vec_new_ip(D,16,60,0.0f);
        kci_vec_keep_float(v[t],1);
        for(int i=0;i<N;i++) kci_vec_add(v[t],(uint64_t)i+1,x+(size_t)i*D);
        if(t==2) CHECK(kci_vec_byte_floats(v[t])==-1, "not built: refused");
        kci_vec_build(v[t],0,NULL);
        if(t==1) CHECK(kci_vec_half_floats(v[t])==0 && kci_vec_byte_floats(v[t])==-1, "refused after the halves");
        if(t==2) CHECK(kci_vec_byte_floats(v[t])==0 && kci_vec_byte_floats(v[t])==-1 && kci_vec_half_floats(v[t])==-1, "byte_floats, then refused");
        CHECK(kci_vec_has_halves(v[t])==t, "has_halves %d", t);
        for(int j=0;j<NQ;j++) CHECK(kci_vec_search_exact(v[t],q+(size_t)j*D,K,1,id[t][j],sc[t][j])==K, "exact"); }
    uint64_t pb[2][6]; for(int t=0;t<2;t++) kci_vec_plain_bytes(v[t+1],pb[t]);
    CHECK(pb[1][1]==(uint64_t)N*(v[2]->dim+4) && pb[0][1]==(uint64_t)N*v[1]->dim*2, "bytes %llu, halves %llu", (unsigned long long)pb[1][1], (unsigned long long)pb[0][1]);
    int same=0; float worst=0;
    for(int j=0;j<NQ;j++) for(int a=0;a<K;a++){ for(int b=0;b<K;b++) if(id[2][j][a]==id[0][j][b]) same++;
        float e=fabsf(sc[2][j][a]-sc[0][j][a])/(fabsf(sc[0][j][a])+1e-6f); if(e>worst) worst=e; }
    /* the integer sum is the plain one */
    { int16_t w[v[2]->dim]; float qf[v[2]->dim]; for(int d=0;d<v[2]->dim;d++) qf[d]=rnd(); l2norm(v[2]->dim,qf,qf); KvHq h=kv_hq(v[2],qf,w); int bad=0; float far=0;
      static uint32_t rw[N+1]; for(uint32_t i=0;i<N;i++) rw[v[0]->vid[i]]=i;            /* a build may put the rows in another order */
      for(uint32_t i=0;i<N;i++){ const int8_t *c=(const int8_t*)kv_vh_row(v[2],i); int64_t s=0; for(int d=0;d<v[2]->dim;d++) s+=(int64_t)w[d]*c[d];
          if(s!=kv_dot_i16i8(v[2]->dim,w,c)) bad++;
          float e=fabsf(kv_vh_dot(v[2],&h,i)-fdot(v[2]->dim,qf,v[0]->vf+(size_t)rw[v[2]->vid[i]]*v[2]->dim)); if(e>far) far=e; }
      CHECK(bad==0, "%d sums off", bad); CHECK(far<4e-3f, "a score off by %.5f", far);
      printf("dim %d metric %d: %.4f of the floats' top %d, scores within %.5f (relative) at the top, %.5f over all rows\n", D, metric, (double)same/(NQ*K), K, worst, far); }
    CHECK((double)same/(NQ*K)>=0.97, "only %.4f of the floats' ids", (double)same/(NQ*K));
    for(int t=0;t<3;t++) kci_vec_free(v[t]);
    free(x); free(q); free(off); free(wd);
}
int main(void){
    for(int m=0;m<3;m++){ one(64,m); one(101,m); }
    { enum { B=20000 }; static int16_t w[B]; static int8_t c[B]; float top=2.1e9f/(127.0f*B); int t=(int)lrintf(top);
      for(int s=-1;s<2;s+=2){ for(int i=0;i<B;i++){ w[i]=(int16_t)t; c[i]=(int8_t)(127*s); }
          CHECK(kv_dot_i16i8(B,w,c)==(int32_t)((int64_t)t*127*s*B), "the largest sum"); } }
    { KciVec *v=kci_vec_new(8,8,20); float x[8]={1,0,0,0,0,0,0,0}; uint64_t id[4]; float sc[4]; kci_vec_keep_float(v,1);   /* all rows equal: no width at all */
      for(int i=0;i<50;i++) kci_vec_add(v,(uint64_t)i+1,x);
      kci_vec_build(v,1,NULL); CHECK(kci_vec_byte_floats(v)==0 && kci_vec_search_exact(v,x,4,1,id,sc)==4 && fabsf(sc[0]-1)<1e-4f && fabsf(sc[3]-1)<1e-4f, "equal rows: %f", sc[0]);
      float z[8]={0}; CHECK(kci_vec_search_exact(v,z,4,1,id,sc)==4, "a zero query"); kci_vec_free(v);
      v=kci_vec_new(8,8,20); kci_vec_add(v,1,x); kci_vec_build(v,1,NULL); CHECK(kci_vec_byte_floats(v)==-1, "no floats: refused"); kci_vec_free(v); }
    CHECK(kci_vec_byte_floats(NULL)==-1, "NULL");
    if(fails){ printf("%d FAILED\n", fails); return 1; }
    printf("ALL PASS\n"); return 0;
}
