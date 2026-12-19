/*
 kci_vec_build_exact: an index without the graph answers as the exact search of a built one, through
 * insert / delete / forget / compact / save / load, with and without the short rows; damaged files are refused.
 *   gcc -O2 -march=native -I. tests/test_build_exact.c kci_vec.c -lpthread -lm -o test_build_exact
 */
#include "kci_vec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define OK(c, ...) do{ if(!(c)){ fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static uint64_t rs=88172645463325252ULL;
static float rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (float)((rs>>11)*(1.0/9007199254740992.0))-0.5f; }
static int third(uint64_t id, void *c){ (void)c; return id%3==0; }
static const char *nm[3]={"l2","cosine","ip"};
static KciVec *mk(int m, int dim){ KciVec *v = m==0 ? kci_vec_new_l2(dim,16,60,0.0f) : m==2 ? kci_vec_new_ip(dim,16,60,0.0f) : kci_vec_new(dim,16,60); kci_vec_keep_float(v,1); return v; }
/* a and b hold the same ids: the same answers, score for score */
static void same(KciVec *a, KciVec *b, const float *Q, int nq, int dim, const char *what, int line){
    uint64_t ia[100], ib[100], bits[512]; float sa[100], sb[100]; int bad=0, badf=0, badb=0;
    memset(bits,0,sizeof bits); for(int i=0;i<32768;i+=37) bits[i>>6]|=1ULL<<(i&63);
    KciVecIdBits B; B.bits=bits; B.nbits=32768;
    for(int q=0;q<nq;q++){ const float *x=Q+(size_t)q*dim; int T = q%3==0 ? 4 : 1, k = q%2 ? 10 : 100;
        int n=kci_vec_search_exact(a,x,k,T,ia,sa), m=kci_vec_search_exact(b,x,k,T,ib,sb);
        bad += n!=m || n<1 || memcmp(sa,sb,sizeof(float)*(size_t)n) || memcmp(ia,ib,8*(size_t)n);
        n=kci_vec_search_exact_filtered(a,x,k,T,third,NULL,ia,sa); m=kci_vec_search_exact_filtered(b,x,k,T,third,NULL,ib,sb);
        badf += n!=m || n<1 || memcmp(sa,sb,sizeof(float)*(size_t)n) || memcmp(ia,ib,8*(size_t)n);
        n=kci_vec_search_exact_filtered(a,x,10,1,kci_vec_filter_id_bits,&B,ia,sa); m=kci_vec_search_exact_filtered(b,x,10,1,kci_vec_filter_id_bits,&B,ib,sb);
        badb += n!=m || n<1 || memcmp(sa,sb,sizeof(float)*(size_t)n) || memcmp(ia,ib,8*(size_t)n); }
    if(bad||badf||badb){ fails++; printf("FAIL line %d: %s: %d answers differ, %d with a filter, %d with a bitmap, of %d\n", line, what, bad, badf, badb, nq); }
}
#define SAME(a,b,w) same(a,b,Q,nq,dim,w,__LINE__)
static void run(int metric, int dim, int n){
    const int nq=40, extra=60, L=dim/6; char w[80]; snprintf(w,sizeof w,"%s %d x %d",nm[metric],n,dim);
    float *X=malloc(sizeof(float)*(size_t)(n+extra+nq)*dim), *P=malloc(sizeof(float)*(size_t)L*dim), *Q=X+(size_t)(n+extra)*dim;
    for(int i=0;i<L*dim;i++) P[i]=rnd();
    for(int i=0;i<n+extra+nq;i++){ float z[64], len = metric==1 ? 1.0f : 0.5f+(float)(i%7)*0.2f; for(int l=0;l<L;l++) z[l]=rnd();
        for(int d=0;d<dim;d++){ float s=0.1f*rnd(); for(int l=0;l<L;l++) s+=z[l]*P[(size_t)l*dim+d]; X[(size_t)i*dim+d]=s*len; } }
    KciVec *g=mk(metric,dim), *f=mk(metric,dim); uint64_t id[10]; float sc[10];
    for(int i=0;i<n;i++){ kci_vec_add(g,(uint64_t)i,X+(size_t)i*dim); kci_vec_add(f,(uint64_t)i,X+(size_t)i*dim); }
    double s=-1; OK(kci_vec_build(g,4,NULL)==0,"build"); OK(kci_vec_build_exact(f,4,&s)==0 && s>=0,"%s: build_exact",w);
    OK(kci_vec_is_built(f)==2 && kci_vec_is_built(g)==1,"is_built %d",kci_vec_is_built(f));
    OK(kci_vec_exact_by_proof(f)==(n>=4096),"%s: by proof",w);
    OK(kci_vec_search(f,Q,10,100,id,sc)==-1,"a graph search on no graph must say -1");
    kci_vec_set_exact(f,1,1); OK(kci_vec_search(f,Q,10,100,id,sc)==10,"set_exact"); kci_vec_set_exact(f,0,0);
    SAME(g,f,w);
    if(n>=4096){ OK(kci_vec_exact_short(f,16,4,NULL)==0 && kci_vec_exact_short_m(f)==16,"%s: short rows",w); SAME(g,f,"  with short rows"); }
    for(int i=0;i<extra;i++){ OK(kci_vec_insert(g,(uint64_t)(n+i),X+(size_t)(n+i)*dim)>0 && kci_vec_insert(f,(uint64_t)(n+i),X+(size_t)(n+i)*dim)>0,"insert"); }
    OK(kci_vec_insert(g,5,Q)>0 && kci_vec_insert(f,5,Q)>0,"an id given again");
    SAME(g,f,"  after inserts");
    OK(n<4096 || kci_vec_exact_short_m(f)==16,"%s: the short rows follow the inserts",w);
    for(int i=0;i<n;i+=9) OK(kci_vec_delete(g,(uint64_t)i)==0 && kci_vec_delete(f,(uint64_t)i)==0,"delete");
    OK(kci_vec_delete(f,0)==-1,"deleted twice");
    SAME(g,f,"  after deletes");
    for(int enc=0;enc<2;enc++){ const uint8_t *key = enc ? (const uint8_t*)"secret" : NULL; const int kl = enc ? 6 : 0; const char *path="test_build_exact_tmp.kvec";
        OK(kci_vec_save(f,path,key,kl)==0,"save");
        KciVec *r=kci_vec_load(path,key,kl); OK(r && kci_vec_is_built(r)==2 && (n<4096 || kci_vec_exact_short_m(r)==16),"%s: load (key %d)",w,enc);
        if(r){ SAME(g,r,"  loaded"); OK(kci_vec_insert(r,777777,Q+dim)>0 && kci_vec_search_exact(r,Q+dim,1,1,id,sc)==1 && (metric==2 || id[0]==777777),"insert after a load"); kci_vec_free(r); }
        if(enc){ OK(kci_vec_load(path,(const uint8_t*)"wrong!",6)==NULL,"a wrong key"); OK(kci_vec_load(path,NULL,0)==NULL,"no key"); }
        FILE *h=fopen(path,"rb"); fseek(h,0,SEEK_END); long len=ftell(h); rewind(h); uint8_t *b=malloc((size_t)len); OK(fread(b,1,(size_t)len,h)==(size_t)len,"read"); fclose(h);
        for(int t=0;t<12;t++){ long cut = t<6 ? len*(t+1)/7 : len; h=fopen(path,"wb"); uint8_t keep=0; long at = t<6 ? 0 : 8+(t-6)*4;     /* cut short, then header words changed */
            if(t>=6){ keep=b[at]; b[at]^=0x5A; } fwrite(b,1,(size_t)cut,h); fclose(h); if(t>=6) b[at]=keep;
            KciVec *d=kci_vec_load(path,key,kl); if(t<6 || enc) OK(d==NULL,"a damaged file was loaded (%d, key %d)",t,enc);
            if(d){ kci_vec_search_exact(d,Q,10,1,id,sc); kci_vec_free(d); } }
        free(b); remove(path); }
    uint64_t go[50]; for(int i=0;i<50;i++) go[i]=(uint64_t)(i*9+1);
    OK(kci_vec_forget_many(g,go,50)==50 && kci_vec_forget_many(f,go,50)==50,"forget"); SAME(g,f,"  after forget");
    uint32_t live=kci_vec_compact(f); OK(live==kci_vec_count(f) && kci_vec_is_built(f)==2,"compact"); SAME(g,f,"  after compact");
    OK(kci_vec_image_save(f,"test_build_exact_tmp.img")==-1,"an image needs the graph or lists");
    /* what it can turn into */
    KciVec *a=mk(metric,dim); for(int i=0;i<n;i++) kci_vec_add(a,(uint64_t)i,X+(size_t)i*dim);
    OK(kci_vec_build_exact(a,0,NULL)==0,"build_exact again"); kci_vec_delete(a,3);
    OK(kci_vec_add(a,(uint64_t)n,X+(size_t)n*dim)>0 && kci_vec_is_built(a)==0,"add makes it unbuilt");
    OK(kci_vec_build_exact(a,0,NULL)==0 && kci_vec_count(a)==(uint32_t)n,"rows %u after a delete, an add and a build", kci_vec_count(a));
    OK(kci_vec_build(a,4,NULL)==0 && kci_vec_is_built(a)==1 && kci_vec_search(a,Q,10,100,id,sc)==10,"the graph later");
    OK(kci_vec_build_exact(a,0,NULL)==0 && kci_vec_is_built(a)==2 && kci_vec_search(a,Q,10,100,id,sc)==-1,"and back");
    if(metric==1 && n>=4096){ OK(kci_vec_build_ivf(a,32,0)==0 && kci_vec_is_built(a)==0 && kci_vec_search_exact(a,Q,10,1,id,sc)==10,"lists over it"); }
    kci_vec_free(a); kci_vec_free(g); kci_vec_free(f);
    KciVec *z=mk(metric,dim); kci_vec_add(z,1,X); OK(kci_vec_build_exact(z,0,NULL)==0 && kci_vec_forget(z,1)==1 && kci_vec_count(z)==0,"emptied");
    OK(kci_vec_add(z,2,X)>0 && kci_vec_build_exact(z,0,NULL)==0 && kci_vec_search_exact(z,X,10,1,id,sc)==1 && id[0]==2,"and filled again"); kci_vec_free(z);
    free(X); free(P); printf("%s: done\n",w);
}
int main(void){
    for(int m=0;m<3;m++){ run(m,24,700); run(m,64,9000); }
    KciVec *v=kci_vec_new(8,8,40); float x[8]={1}; kci_vec_add(v,1,x); OK(kci_vec_build_exact(v,0,NULL)==-1,"without the floats it is refused"); kci_vec_free(v);
    printf(fails ? "%d FAILED\n" : "ALL PASS\n", fails); return fails!=0;
}
