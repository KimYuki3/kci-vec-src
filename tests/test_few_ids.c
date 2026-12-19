/*
 The exact search with few ids allowed (kci_vec_filter_id_bits / _id_list) looks their rows up; the
 * answer is the scan's, score by score and id by id. Cosine, L2, inner product, halves, shared rows (dedup), deleted
 * ids, ids that are not there, ids given twice, very large ids, an insert after the build, the limit count / 8.
 * gcc -O2 -march=native -I. tests/test_few_ids.c -lpthread -lm -o test_few_ids   (includes kci_vec.c)
 */
#include "kci_vec.c"
#include <stdio.h>
static int fails=0;
#define OK(c, ...) do{ int ok_=(c); printf(ok_ ? "ok   " : "FAIL "); printf(__VA_ARGS__); printf("\n"); fails+=!ok_; }while(0)
static uint64_t rs=88172645463325252ULL;
static uint64_t r64(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static float rnd(void){ return (float)((double)(r64()>>11)/9007199254740992.0)-0.5f; }
enum { D=40, N=9000 };
static int cmpu(const void *a, const void *b){ uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return x<y?-1:x>y; }
static int wrapf(uint64_t id, void *c){ return kci_vec_filter_id_list(id, c); }      /* not known to the library: the scan */
/* m ids of universe ids (mul: id = row * mul + add); returns how many questions differ, *used: answered by the lookup */
static int cmp(KciVec *v, int m, uint64_t mul, uint64_t add, int k, long *used){
    uint64_t *ids=malloc(8u*(size_t)(m+2)); uint64_t a[64], b[64]; float sa[64], sb[64], q[D]; int bad=0; *used=0;
    for(int t=0;t<40;t++){
        for(int i=0;i<m;i++) ids[i]=(r64()%(N+300))*mul+add;      /* some are not in the index, some come twice */
        qsort(ids, (size_t)m, 8, cmpu); for(int d=0;d<D;d++) q[d]=rnd();
        KciVecIdList l={ids,(uint64_t)m}; long h=kv_few_hits;
        int nb=kci_vec_search_exact_filtered(v, q, k, 1, wrapf, &l, b, sb); if(kv_few_hits!=h) bad+=1000;
        int na=kci_vec_search_exact_filtered(v, q, k, 1+t%3, kci_vec_filter_id_list, &l, a, sa); *used+=kv_few_hits-h;
        if(na!=nb || memcmp(a, b, 8u*(size_t)na) || memcmp(sa, sb, 4u*(size_t)na)) bad++;
        if(mul<8){ uint64_t nbits=(m ? ids[m-1] : 0)+1; if(t%2) nbits=(nbits+63)&~63ULL; uint64_t *w=calloc((size_t)(nbits/64+1), 8);
            for(int i=0;i<m;i++) w[ids[i]>>6]|=1ULL<<(ids[i]&63);
            if(nbits%64) w[nbits>>6]|=1ULL<<63;                  /* a bit past nbits: must not count */
            KciVecIdBits bt={w,nbits}; h=kv_few_hits; na=kci_vec_search_exact_filtered(v, q, k, 1, kci_vec_filter_id_bits, &bt, a, sa); *used+=kv_few_hits-h;
            if(na!=nb || memcmp(a, b, 8u*(size_t)na) || memcmp(sa, sb, 4u*(size_t)na)) bad++;
            free(w); } }
    free(ids); return bad; }
int main(void){ static const char *nm[]={"cosine","l2","ip"}; long u;
    for(int metric=0;metric<3;metric++) for(int kind=0;kind<4;kind++){     /* 0 plain, 1 halves, 2 shared rows, 3 large ids */
        KciVec *v = metric==0 ? kci_vec_new(D,16,80) : metric==1 ? kci_vec_new_l2(D,16,80,9) : kci_vec_new_ip(D,16,80,9); kci_vec_keep_float(v,1);
        if(kind==2) kci_vec_set_dedup(v,1);
        const uint64_t mul = kind==3 ? 1000000007ULL*4096 : 1, add = kind==3 ? 1ULL<<60 : 0; float x[D];
        for(int i=0;i<N;i++){ if(!(kind==2 && i%3==1)) for(int d=0;d<D;d++) x[d]=rnd()*(1+(i%7)*0.2f); kci_vec_add(v, (uint64_t)i*mul+add, x); }
        kci_vec_build(v, 4, NULL);
        for(int i=0;i<200;i++) kci_vec_delete(v, (uint64_t)(i*31)*mul+add);
        for(int i=0;i<150;i++){ for(int d=0;d<D;d++) x[d]=rnd(); kci_vec_insert(v, (uint64_t)(N-100+i)*mul+add, x); }      /* new ids and ids again */
        if(kind==1) OK(kci_vec_half_floats(v)==0, "%s: halves", nm[metric]);
        for(int m=0;m<=1100;m = m==0 ? 1 : m*4+3){ int b=cmp(v, m, mul, add, 10, &u); OK(b==0 && (kind==2 || u>0), "%s kind %d, %d ids: the scan's answer (%d differ, %ld by lookup)", nm[metric], kind, m, b, u); }
        { int b=cmp(v, 900, mul, add, 60, &u); OK(b==0, "%s kind %d, top 60", nm[metric], kind); }
        { int b=cmp(v, N/2, mul, add, 10, &u); OK(b==0 && (u==0 || kind!=3), "%s kind %d, half of the rows: the scan (%ld by lookup)", nm[metric], kind, u); }
        kci_vec_free(v); }
    puts(fails ? "FAILED" : "ALL OK"); return fails!=0; }
