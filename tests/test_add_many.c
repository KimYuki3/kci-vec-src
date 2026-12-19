/*
 kci_vec_add_many puts in what kci_vec_add puts in one by one: the same rows refused, the same answers.
 *   gcc -O2 -march=native -I. tests/test_add_many.c kci_vec.c -lpthread -lm -o test_add_many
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
static KciVec *mk(int m, int dim, float lim){ KciVec *v = m==0 ? kci_vec_new_l2(dim,16,60,lim) : m==2 ? kci_vec_new_ip(dim,16,60,lim) : kci_vec_new(dim,16,60); kci_vec_keep_float(v,1); return v; }
static void same(KciVec *a, KciVec *b, const float *Q, int dim, const char *what){
    uint64_t ia[20], ib[20]; float sa[20], sb[20]; int bad=0;
    OK(kci_vec_count(a)==kci_vec_count(b),"%s: %u and %u rows",what,kci_vec_count(a),kci_vec_count(b));
    OK(kci_vec_build_exact(a,2,NULL)==0 && kci_vec_build_exact(b,2,NULL)==0,"%s: build",what);
    for(int q=0;q<30;q++){ int n=kci_vec_search_exact(a,Q+q*dim,20,1,ia,sa), m=kci_vec_search_exact(b,Q+q*dim,20,1,ib,sb);
        bad += n!=m || n<1 || memcmp(ia,ib,8*(size_t)n) || memcmp(sa,sb,4*(size_t)n); }
    OK(!bad,"%s: %d of 30 answers differ",what,bad);
}
int main(void){
    const int dims[2]={24,65}; const size_t sizes[3]={1,500,9000};
    for(int metric=0;metric<3;metric++) for(int di=0;di<2;di++) for(int si=0;si<3;si++) for(int lim=0;lim<2;lim++){
        const int dim=dims[di]; const size_t n=sizes[si]; char w[80]; snprintf(w,sizeof w,"metric %d, %zu x %d, limit %d",metric,n,dim,lim);
        if(lim && metric==1) continue;
        float *X=malloc(sizeof(float)*(n+30)*(size_t)dim), *Q=X+n*(size_t)dim; uint64_t *id=malloc(8*n); uint8_t *no=malloc(n);
        for(size_t i=0;i<(n+30)*(size_t)dim;i++) X[i]=rnd();
        for(size_t i=0;i<n;i++) id[i]=i*3+1;
        if(n>1){ X[5*dim+3]=NAN; X[77*dim]=INFINITY; for(int d=0;d<dim;d++) X[(n-1)*(size_t)dim+d]*=100.0f; id[9]=id[8]; }      /* bad rows, a long one, an id twice */
        const float L = lim ? 0.5f*sqrtf((float)dim) : 0.0f;
        KciVec *a=mk(metric,dim,L), *b=mk(metric,dim,L); size_t in=0, diff=0;
        memset(no,7,n); const int64_t got=kci_vec_add_many(b,id,X,n,4,no);
        for(size_t i=0;i<n;i++){ const int r=kci_vec_add(a,id[i],X+i*(size_t)dim)>=0; in+=(size_t)r; diff += no[i]!=!r; }
        OK(got==(int64_t)in && !diff,"%s: %lld added, one by one %zu; %zu marks differ",w,(long long)got,in,diff);
        OK(n==1 || in==n-2-(size_t)(lim!=0),"%s: %zu of %zu went in",w,in,n);
        same(a,b,Q,dim,w);
        /* onto a built index with a deleted row: the deleted row stays out, the index is unbuilt */
        if(n>1){ kci_vec_delete(a,id[20]); kci_vec_delete(b,id[20]);
            for(size_t i=0;i<200;i++){ id[i]=1000000+i; const int r=kci_vec_add(a,id[i],X+(i+100)*(size_t)dim)>=0; (void)r; }
            OK(kci_vec_add_many(b,id,X+100*(size_t)dim,200,0,NULL)>0 && kci_vec_is_built(b)==0,"%s: added to a built index",w);
            same(a,b,Q,dim,w); }
        OK(kci_vec_add_many(b,id,X,0,0,NULL)==0 && kci_vec_is_built(b)==2,"%s: no rows change nothing",w);
        kci_vec_free(a); kci_vec_free(b); free(X); free(id); free(no); }
    OK(kci_vec_add_many(NULL,NULL,NULL,1,0,NULL)==-1,"NULL");
    printf(fails ? "%d FAILED\n" : "ALL PASS\n", fails); return fails!=0;
}
