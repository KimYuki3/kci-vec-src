/*
 kci_vec_insert and the tables of the exact search (kv_sure_add): after inserts the tables are the ones a
 * whole pass over the rows makes, bit for bit, they are still there (not made again, the short rows not lost), and the
 * exact search returns the float scan's answer. Cosine, L2 and inner product, rows that saturate the 1-byte codes, an
 * id inserted again, deletes, a saved file, small steps over the arrays' room.
 * The same after kci_vec_forget_many: the tables follow the rows that stay; compact makes the short rows again.
 * gcc -O2 -march=native -I. tests/test_insert_sure.c -lpthread -lm -o test_insert_sure   (includes kci_vec.c)
 */
#include "kci_vec.c"
#include <stdio.h>
static int fails=0, fewer=0;      /* fewer: rows were forgotten, so the two maxima may lie above those of a whole pass, not below */
#define OK(c, ...) do{ int ok_=(c); printf(ok_ ? "ok   " : "FAIL "); printf(__VA_ARGS__); printf("\n"); fails+=!ok_; }while(0)
static uint64_t rs=88172645463325252ULL;
static double rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (double)(rs>>11)/9007199254740992.0; }
static float gs_(void){ return (float)(sqrt(-2*log(rnd()+1e-12))*cos(6.283185307*rnd())); }
enum { D=48, N=6000, ADD=1500 };
static float cen[20][D];
static void row(float *x, int i){ const float *c=cen[i%20]; double n=0; for(int d=0;d<D;d++){ x[d]=c[d]+0.35f*gs_(); n+=x[d]*x[d]; }
    if(i%97==5) x[i%D]+=6.0f*(float)sqrt(n); else if(i%211==7) memset(x, 0, sizeof(float)*D), x[3]=1; }   /* one large coordinate: the codes saturate */
static int same(KciVec *v, const char *what){           /* the tables as they are, against a whole pass */
    struct KvSure *a=v->sure; struct KvSureS *x=v->sures; if(!a || a->n!=v->count || (x && x->n!=v->count)){ printf("  %s: no table\n", what); return 0; }
    v->sure=NULL; const struct KvSure *b=kv_sure_get(v, 4); int ok = b && b->nc==a->nc && (fewer ? b->xmax<=a->xmax : b->xmax==a->xmax) && !memcmp(a->e, b->e, sizeof(float)*v->count);
    for(uint32_t i=0; ok && i<a->nc; i++) ok = a->cl[i].row==b->cl[i].row && a->cl[i].d==b->cl[i].d && a->cl[i].rd==b->cl[i].rd && a->cl[i].e2==b->cl[i].e2;
    struct KvSure *bb=v->sure; free(bb->cl); free(bb); v->sure=a;
    if(ok && x){ const uint32_t n=v->count; const int m=x->m; struct KvSureS y=*x; y.eh=malloc(sizeof(float)*n); y.t=malloc(sizeof(float)*n); y.h=malloc((size_t)n*m);
        KvSsJob j; memset(&j, 0, sizeof j); j.v=v; j.x=&y; j.phase=2; kv_par(n, 4, kv_ss_run, &j); double hh=0; for(int i=0;i<64;i++) if(j.hh[i]>hh) hh=j.hh[i];
        ok = !memcmp(x->eh, y.eh, sizeof(float)*n) && !memcmp(x->t, y.t, sizeof(float)*n) && !memcmp(x->h, y.h, (size_t)n*m) && (fewer ? x->hhat>=(float)(hh*(1.0+1e-5)+1e-6) : x->hhat==(float)(hh*(1.0+1e-5)+1e-6));
        free(y.eh); free(y.t); free(y.h); }
    return ok; }
static int agree(KciVec *v){ float q[D]; uint64_t a[10], b[10]; float sa[10], sb[10]; int bad=0;
    for(int t=0;t<60;t++){ row(q, t*7+(t%3==0 ? 5 : 0)); kv_sure_on=1; long h0=kv_sure_hits; int na=kci_vec_search_exact(v, q, 10, 1+t%4, a, sa);
        if(kv_sure_hits==h0) bad++;
        kv_sure_on=0; int nb=kci_vec_search_exact(v, q, 10, 1, b, sb); kv_sure_on=1;
        if(na!=nb || na!=10) bad++; else for(int i=0;i<na;i++) if(sa[i]!=sb[i]){ bad++; break; } }
    return bad; }
int main(void){
    for(int c=0;c<20;c++) for(int d=0;d<D;d++) cen[c][d]=gs_()*(d<12 ? 1.5f : 0.2f);
    static const char *nm[3]={"cosine","l2","ip"};
    for(int metric=0;metric<3;metric++) for(int sh=0;sh<2;sh++){
        KciVec *v = metric==0 ? kci_vec_new(D, 16, 100) : metric==1 ? kci_vec_new_l2(D, 16, 100, 60) : kci_vec_new_ip(D, 16, 100, 60);
        if(!v){ OK(0, "create %s", nm[metric]); continue; }
        kci_vec_keep_float(v, 1); float x[D];
        for(int i=0;i<N;i++){ row(x, i); kci_vec_add(v, (uint64_t)i, x); }
        kci_vec_build(v, 4, NULL);
        if(sh) OK(kci_vec_exact_short(v, 12, 4, NULL)==0, "%s: short rows made", nm[metric]);
        OK(agree(v)==0, "%s%s: the float scan's answer before any insert", nm[metric], sh ? " + short rows" : "");
        int refused=0, n0=(int)v->count;
        for(int i=0;i<ADD;i++){ row(x, N+i); if(kci_vec_insert(v, (uint64_t)(N+i), x)<0) refused++;
            if(i==0 || i==63 || i==700) OK(same(v, "step"), "%s%s: the tables after %d inserts are those of a whole pass", nm[metric], sh ? " + short rows" : "", i+1); }
        OK(refused==0 && (int)v->count==n0+ADD, "%s: %d rows inserted (%d refused)", nm[metric], ADD, refused);
        OK(same(v, "all") && (metric==2 || v->sure->nc>0), "%s: ... after all of them (%u rows with a cut-off coordinate)", nm[metric], v->sure ? v->sure->nc : 0);
        for(int i=0;i<40;i++){ row(x, i); kci_vec_insert(v, (uint64_t)(i*3), x); kci_vec_delete(v, (uint64_t)(i*3+1)); }      /* ids again, deletes */
        OK(same(v, "again") && agree(v)==0, "%s%s: ids inserted again and deletes: the float scan's answer", nm[metric], sh ? " + short rows" : "");
        OK(!sh || kci_vec_exact_short_m(v)==12, "%s: the short rows are still used", nm[metric]);
        OK(kci_vec_save(v, "t_insert_sure.kv", NULL, 0)==0, "saved"); kci_vec_free(v); v=kci_vec_load("t_insert_sure.kv", NULL, 0);
        OK(v && (!sh || kci_vec_exact_short_m(v)==12), "%s: loaded, the short rows with it", nm[metric]);
        if(v){ agree(v); for(int i=0;i<100;i++){ row(x, i); kci_vec_insert(v, (uint64_t)(50000+i), x); }
            OK(same(v, "loaded") && agree(v)==0, "%s%s: inserts into the loaded index", nm[metric], sh ? " + short rows" : "");
            const char *sn=sh ? " + short rows" : ""; fewer=1;
            for(int r=0;r<4;r++){ uint64_t f[1000]; int nf=0; kv_sure_get(v, 4);
                if(r==0) f[nf++]=v->vid[5]; if(r==1) f[nf++]=v->vid[v->count-1];
                if(r==2) for(int i=0;i<300;i++) f[nf++]=v->vid[3+i*17];
                if(r==3) for(int i=0;i<1000;i++) f[nf++]=v->vid[i];
                const uint32_t c0=v->count; const int got=kci_vec_forget_many(v, f, (size_t)nf);
                OK(got>0 && v->count<c0 && v->sure && same(v, "forget") && agree(v)==0, "%s%s: forget %d, the tables follow and the float scan's answer", nm[metric], sn, nf);
                OK(!sh || kci_vec_exact_short_m(v)==12, "%s: the short rows are still there", nm[metric]); }
            for(int i=0;i<100;i++){ row(x, i); kci_vec_insert(v, (uint64_t)(60000+i), x); }
            OK(same(v, "after") && agree(v)==0, "%s%s: inserts after the forgets", nm[metric], sn);
            kci_vec_delete(v, 60000); kci_vec_compact(v);
            OK(agree(v)==0 && (!sh || kci_vec_exact_short_m(v)==12), "%s%s: compact makes the short rows again", nm[metric], sn);
            { uint64_t *f=malloc(8u*v->count); int nf=0; for(uint32_t i=0;i+4000<v->count;i++) f[nf++]=v->vid[i];      /* 4,000 rows stay: no short rows, and the file loads */
              kci_vec_forget_many(v, f, (size_t)nf); free(f);
              OK(v->count==4000 && kci_vec_exact_short_m(v)==0 && kci_vec_save(v, "t_insert_sure.kv", NULL, 0)==0, "%s%s: 4,000 rows left, saved", nm[metric], sn);
              KciVec *w=kci_vec_load("t_insert_sure.kv", NULL, 0); OK(w && w->count==4000, "%s%s: loaded", nm[metric], sn); kci_vec_free(w); }
            fewer=0; kci_vec_free(v); }
        remove("t_insert_sure.kv"); }
    puts(fails ? "FAILED" : "ALL OK"); return fails!=0; }
