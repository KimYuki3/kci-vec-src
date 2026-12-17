/* kci_vec_save / kci_vec_load of a search-only index (kci_vec_search_only, kci_vec_shrink).
 *   gcc -O2 -march=native -I. tests/test_so_save.c -lpthread -lm -o test_so_save     (includes kci_vec.c; run under ASan too)
 * Checks, for cosine, L2 and inner product, with halves, byte rows and shrink (low 2 and 4), plain and encrypted: the loaded index
 * gives the same ids and scores, bit for bit, unfiltered, filtered and exact; writes still refused; it can be saved
 * again to the same bytes; smaller than the full file; wrong or missing key refused; cut files refused; plaintext files with
 * damaged bytes never read outside the arrays; refused with the floats still held and with dedup.
 */
#include "../kci_vec.c"
#include <stdio.h>
static int fails;
#define CHECK(c, ...) do{ if(!(c)){ fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static uint32_t rs=99u;
static uint32_t ru(void){ rs=rs*1664525u+1013904223u; return rs>>8; }
static float rnd(void){ return (float)(ru()&0xFFFF)/65536.0f-0.5f; }
static int even(uint64_t id, void *c){ (void)c; return id%2==0; }
enum { N=3000, NQ=30, K=10 };
#define F1 "_so1.kv"
#define F2 "_so2.kv"
static uint8_t *slurp(const char *p, long *n){ FILE *f=fopen(p,"rb"); if(!f){ *n=0; return NULL; } fseek(f,0,SEEK_END); *n=ftell(f); rewind(f); uint8_t *b=malloc((size_t)*n+1); if(fread(b,1,(size_t)*n,f)!=(size_t)*n) *n=0; fclose(f); return b; }
static void spit(const char *p, const uint8_t *b, long n){ FILE *f=fopen(p,"wb"); fwrite(b,1,(size_t)n,f); fclose(f); }
static KciVec *make(int D, int metric){
    KciVec *v= metric==0 ? kci_vec_new(D,8,60) : metric==1 ? kci_vec_new_l2(D,8,60,0.0f) : kci_vec_new_ip(D,8,60,0.0f); float x[D];
    kci_vec_keep_float(v,1); for(int i=0;i<N;i++){ for(int d=0;d<D;d++) x[d]=rnd()*(1+4.0f/(1+d))+0.1f; kci_vec_add(v,(uint64_t)i+1,x); }
    kci_vec_build(v,1,NULL); for(int i=0;i<15;i++) kci_vec_delete(v,(uint64_t)(5+37*i)); return v; }
static void answers(KciVec *v, const float *q, int D, uint64_t *id, float *sc){
    KciVecSearcher *s=kci_vec_searcher_new(v); memset(id,0,sizeof(uint64_t)*NQ*3*K); memset(sc,0,sizeof(float)*NQ*3*K);
    for(int j=0;j<NQ;j++){ const float *y=q+j*D; uint64_t *a=id+j*3*K; float *b=sc+j*3*K;
        CHECK(kci_vec_search_rerank(s,y,K,80,80,a,b)==K, "rerank"); CHECK(kci_vec_search_filtered(s,y,K,80,80,even,NULL,a+K,b+K)==K, "filtered"); CHECK(kci_vec_search_exact(v,y,K,1,a+2*K,b+2*K)==K, "exact"); }
    kci_vec_searcher_free(s); }
static void one(int D, int metric, int kind){
    static uint64_t i0[NQ*3*K], i1[NQ*3*K]; static float s0[NQ*3*K], s1[NQ*3*K]; float q[NQ*D]; for(int i=0;i<NQ*D;i++) q[i]=rnd();
    KciVec *v=make(D,metric); CHECK(kci_vec_build_qg_res(v,D*2/3/2*2,16,1)==0, "qg"); long n0,n1,n2; kci_vec_save(v,F1,NULL,0); free(slurp(F1,&n0));
    int r = kind==0 ? kci_vec_half_floats(v) : kind==1 ? kci_vec_byte_floats(v) : 0; r |= kind<2 ? kci_vec_search_only(v) : kci_vec_shrink(v, kind==2 ? 2 : 4, 1); CHECK(r==0, "cut down");
    answers(v,q,D,i0,s0);
    for(int enc=0;enc<2;enc++){ const uint8_t *key=enc ? (const uint8_t*)"a key" : NULL; int kl=enc ? 5 : 0;
        CHECK(kci_vec_save(v,F1,key,kl)==0, "save"); KciVec *w=kci_vec_load(F1,key,kl); CHECK(w!=NULL, "load metric %d kind %d enc %d", metric, kind, enc); if(!w) continue;
        answers(w,q,D,i1,s1); CHECK(!memcmp(i0,i1,sizeof i0) && !memcmp(s0,s1,sizeof s0), "the same answers, metric %d kind %d", metric, kind);
        CHECK(kci_vec_insert(w,777777,q)<0 && kci_vec_delete(w,3)<0 && kci_vec_build(w,1,NULL)<0 && kci_vec_shrink(w,0,1)<0 && kci_vec_search_only(w)<0 && kci_vec_build_qg(w,2,1)<0, "writes refused");
        uint8_t *a=slurp(F1,&n1);
        if(!enc){ CHECK(kci_vec_save(w,F2,NULL,0)==0, "save again"); uint8_t *b=slurp(F2,&n2); CHECK(n1==n2 && !memcmp(a,b,(size_t)n1), "the same bytes"); free(b);
            CHECK(n1<n0, "smaller: %ld -> %ld", n0, n1); if(metric==0) printf("D %d kind %d: file %ld -> %ld\n", D, kind, n0, n1); }
        else { CHECK(!kci_vec_load(F1,(const uint8_t*)"a kez",5) && !kci_vec_load(F1,NULL,0), "wrong key");
            a[n1/2]^=1; spit(F2,a,n1); CHECK(!kci_vec_load(F2,key,kl), "altered"); a[n1/2]^=1; }
        for(int t=0;t<12;t++){ long m = t<6 ? n1-1-(long)(ru()%64) : (long)(ru()%(uint32_t)n1); spit(F2,a,m); KciVec *z=kci_vec_load(F2,key,kl); CHECK(!z, "cut at %ld of %ld", m, n1); kci_vec_free(z); }
        if(!enc) for(int t=0;t<60;t++){ long at = t<32 ? 8+t : t<50 ? (long)(ru()%(uint32_t)n1) : 8+(long)(ru()%64); uint8_t old=a[at]; a[at]=(uint8_t)(old^(1u<<(ru()%8))); spit(F2,a,n1); a[at]=old;
            KciVec *z=kci_vec_load(F2,NULL,0); if(z){ KciVecSearcher *s=kci_vec_searcher_new(z); uint64_t ii[K]; float ss[K]; if(s) for(int j=0;j<5;j++) kci_vec_search_rerank(s,q+j*D,K,80,80,ii,ss); kci_vec_searcher_free(s); kci_vec_free(z); } }
        free(a); kci_vec_free(w); }
    kci_vec_free(v);
}
int main(void){
    for(int m=0;m<3;m++) for(int k=0;k<4;k++) one(m==1 ? 49 : 48,m,k);
    { KciVec *v=make(32,0); kci_vec_build_qg(v,2,1); CHECK(kci_vec_search_only(v)==0 && kci_vec_save(v,F1,NULL,0)==-1, "floats held: refused"); kci_vec_free(v); }
    { KciVec *v=make(32,0); kci_vec_set_dedup(v,1); kci_vec_build_qg_res(v,20,16,1); CHECK(kci_vec_shrink(v,0,1)==0 && kci_vec_save(v,F1,NULL,0)==-1, "dedup: refused"); kci_vec_free(v); }
    remove(F1); remove(F2);
    if(fails){ printf("%d FAILED\n", fails); return 1; } printf("ALL PASS\n"); return 0;
}
