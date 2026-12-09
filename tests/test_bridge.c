/* kci_vec_bridge: a sample of queries unlike the rows, with their true answers, adds edges to the graph; searches of
 * such queries then find more of the true rows at the same width. Also: refusals, a second call, save and load.
 *   gcc -O2 -march=native -I. tests/test_bridge.c kci_vec.c -lpthread -lm -o test_bridge && ./test_bridge */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kci_vec.h"

#define N 20000
#define D 64
#define NL 4000
#define NT 300
#define K 10
#define PER 20
static uint64_t rs = 88172645463325252ull;
static double urand(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (double)(rs>>11)/9007199254740992.0; }
static double grand(void){ double u=urand()+1e-12, w=urand(); return sqrt(-2*log(u))*cos(6.283185307179586*w); }
static void unit(float *x){ double n=0; for(int d=0;d<D;d++) n+=(double)x[d]*x[d]; n=1/sqrt(n); for(int d=0;d<D;d++) x[d]=(float)(x[d]*n); }
static float *X, *C;
static void query(float *q){
    int a=(int)(urand()*40), b=(int)(urand()*40); double t=urand();
    for(int d=0;d<D;d++) q[d]=(float)(t*C[a*D+d]+(1-t)*C[b*D+d] + (d<8 ? 0.8 : 0) + 0.15*grand());
    unit(q);
}
static void exact(const float *q, uint64_t *out, int k){
    float best[PER]; for(int i=0;i<k;i++){ best[i]=-9; out[i]=0; }
    for(int i=0;i<N;i++){ double s=0; for(int d=0;d<D;d++) s+=(double)q[d]*X[(size_t)i*D+d];
        if(s<=best[k-1]) continue; int j=k-1; while(j>0 && best[j-1]<s){ best[j]=best[j-1]; out[j]=out[j-1]; j--; } best[j]=(float)s; out[j]=(uint64_t)i; }
}
static double recall(KciVec *v, const float *T, const uint64_t *G, int ef){
    KciVecSearcher *s=kci_vec_searcher_new(v); uint64_t ids[K]; float sc[K]; int hit=0;
    for(int i=0;i<NT;i++){ int n=kci_vec_search_r(s, T+(size_t)i*D, K, ef, ids, sc);
        for(int a=0;a<n;a++) for(int b=0;b<K;b++) hit += ids[a]==G[(size_t)i*PER+b]; }
    kci_vec_searcher_free(s); return (double)hit/(NT*K);
}
int main(void){
    int bad=0;
    X=malloc((size_t)N*D*4); C=malloc(40*D*4);
    float *L=malloc((size_t)NL*D*4), *T=malloc((size_t)NT*D*4);
    uint64_t *LA=malloc((size_t)NL*PER*8), *TG=malloc((size_t)NT*PER*8);
    for(int c=0;c<40;c++){ for(int d=0;d<D;d++) C[c*D+d]=(float)grand(); unit(C+c*D); }
    for(int i=0;i<N;i++){ int c=i%40; for(int d=0;d<D;d++) X[(size_t)i*D+d]=C[c*D+d]+0.35f*(float)grand(); unit(X+(size_t)i*D); }
    for(int i=0;i<NL;i++){ query(L+(size_t)i*D); exact(L+(size_t)i*D, LA+(size_t)i*PER, PER); }
    for(int i=0;i<NT;i++){ query(T+(size_t)i*D); exact(T+(size_t)i*D, TG+(size_t)i*PER, PER); }
    KciVec *v=kci_vec_new(D, 8, 100);
    for(int i=0;i<N;i++) kci_vec_add(v, (uint64_t)i, X+(size_t)i*D);
    if(kci_vec_build(v, 4, NULL)!=0){ printf("FAIL build\n"); return 1; }
    uint64_t st[6]={0};
    if(kci_vec_bridge(v, L, NL, LA, PER, PER+1, 40, 4, 2, st)!=-1){ printf("FAIL k > per_query accepted\n"); bad++; }
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 40, -1, 2, st)!=-1){ printf("FAIL per_node -1 accepted\n"); bad++; }
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 40, 17, 2, st)!=-1){ printf("FAIL per_node > 2M accepted\n"); bad++; }
    if(kci_vec_bridge(NULL, L, NL, LA, PER, 10, 40, 4, 2, st)!=-1){ printf("FAIL NULL accepted\n"); bad++; }
    KciVec *l2=kci_vec_new_l2(D, 8, 100, 0); for(int i=0;i<2000;i++) kci_vec_add(l2,(uint64_t)i,X+(size_t)i*D); kci_vec_build(l2,2,NULL);
    if(kci_vec_bridge(l2, L, NL, LA, PER, 10, 40, 4, 2, st)!=-1){ printf("FAIL L2 accepted\n"); bad++; }
    kci_vec_free(l2);
    double r0[3]={recall(v,T,TG,10),recall(v,T,TG,20),recall(v,T,TG,40)};
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 20, 4, 4, st)!=0){ printf("FAIL bridge\n"); return 1; }
    printf("bridge: wanted %llu distinct %llu added %llu replaced %llu not %llu unreached %llu\n",
        (unsigned long long)st[0],(unsigned long long)st[1],(unsigned long long)st[2],(unsigned long long)st[3],(unsigned long long)st[4],(unsigned long long)st[5]);
    if(st[5]!=0){ printf("FAIL rows left unreachable\n"); bad++; }
    if(st[2]+st[3]==0){ printf("FAIL no edge added\n"); bad++; }
    double r1[3]={recall(v,T,TG,10),recall(v,T,TG,20),recall(v,T,TG,40)};
    printf("recall@10 ef 10/20/40: before %.3f %.3f %.3f  after %.3f %.3f %.3f\n", r0[0],r0[1],r0[2], r1[0],r1[1],r1[2]);
    if(r1[0]+0.005<r0[0] || r1[1]+0.005<r0[1]){ printf("FAIL recall fell\n"); bad++; }
    /* a second bridge on top is accepted and keeps the graph whole */
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 20, 4, 1, st)!=0 || st[5]!=0){ printf("FAIL second bridge\n"); bad++; }
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, -1, 4, 1, st)!=-1){ printf("FAIL ef -1 accepted\n"); bad++; }
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 4, 4, 2, st)!=0 || st[5]!=0 || st[0]<(uint64_t)NL*6){ printf("FAIL narrow bridge (wanted %llu)\n", (unsigned long long)st[0]); bad++; }
    if(kci_vec_bridge(v, L, NL, LA, PER, 10, 0, 4, 2, st)!=0 || st[5]!=0){ printf("FAIL bridge at the default width\n"); bad++; }
    if(kci_vec_save(v, "test_bridge.kvec", NULL, 0)!=0){ printf("FAIL save\n"); bad++; }
    else { KciVec *w=kci_vec_load("test_bridge.kvec", NULL, 0);
        if(!w){ printf("FAIL load\n"); bad++; }
        else { double a=recall(v,T,TG,20), b=recall(w,T,TG,20); if(fabs(a-b)>1e-9){ printf("FAIL load changed recall %.4f %.4f\n",a,b); bad++; } kci_vec_free(w); }
        remove("test_bridge.kvec"); }
    if(kci_vec_build_qg(v, 1, 2)!=0){ printf("FAIL qg after bridge\n"); bad++; }
    kci_vec_free(v); free(X); free(C); free(L); free(T); free(LA); free(TG);
    printf(bad ? "test_bridge: FAILED\n" : "test_bridge: all OK\n");
    return bad!=0;
}
