/* kci_vec_forget / kci_vec_forget_many on every kind of index: the vector's bytes leave the saved file, the
 * graph stays sound and every row can be reached, the answers are those of an index without the row. Also
 * compact with every row deleted.
 * gcc -O2 -march=native -I. tests/test_forget.c -lpthread -lm -o test_forget */
#include "../kci_vec.c"
static int g_fail, g_ef=200;
#define CHECK(c, ...) do{ if(!(c)){ g_fail++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } }while(0)
static uint32_t rs=2463534242u;
static uint32_t ru(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
static float rf(void){ return (float)(ru()%2000001u)/1000000.0f-1.0f; }
#define IDB 0x5AA5112233000000ull
enum { UD=48 };
static float *data(int n, int ncl, float noise){      /* clusters, so that whole neighbourhoods can leave */
    float *X=malloc((size_t)n*UD*4), *C=malloc((size_t)ncl*UD*4);
    for(int i=0;i<ncl*UD;i++) C[i]=rf();
    for(int i=0;i<n;i++) for(int d=0;d<UD;d++) X[(size_t)i*UD+d]=C[(size_t)(i%ncl)*UD+d]+noise*rf();
    free(C); return X; }
static uint8_t *slurp(const char *p, size_t *n){ FILE *f=fopen(p,"rb"); if(!f) return NULL; fseek(f,0,SEEK_END); *n=(size_t)ftell(f); rewind(f);
    uint8_t *b=malloc(*n+1); if(fread(b,1,*n,f)!=*n) *n=0; fclose(f); return b; }
static int has(const uint8_t *h, size_t n, const void *p, size_t m){
    const uint8_t *e=h+n; for(const uint8_t *q=h; (q=memchr(q,*(const uint8_t*)p,(size_t)(e-q))) && q+m<=e; q++) if(!memcmp(q,p,m)) return 1; return 0; }
enum { GRAPH=1, LISTS=2, QG=4, HALF=8, DEDUP=16 };
static KciVec *mk(int metric){ return metric==1 ? kci_vec_new_l2(UD,16,100,0) : metric==2 ? kci_vec_new_ip(UD,16,100,0) : kci_vec_new(UD,16,100); }
static void sound(KciVec *v, const char *w){
    if(v->built){ CHECK(v->gN==v->count && kv_graph_ok(v, v->count, v->ep, (uint32_t)v->maxlevel), "%s: graph", w);
        CHECK(v->unreached==0, "%s: %u rows out of reach", w, v->unreached);
        for(uint32_t i=0;i<v->count;i++) for(int l=0;l<=v->level[i];l++){ uint32_t *k=g_links(v,i,l);
            for(uint32_t e=1;e<=k[0];e++){ if(k[e]==i){ CHECK(0,"%s: row %u links to itself",w,i); return; }
                for(uint32_t z=1;z<e;z++) if(k[z]==k[e]){ CHECK(0,"%s: row %u links twice to %u",w,i,k[e]); return; } } } }
    uint32_t nd=0; if(v->dead) for(uint32_t i=0;i<v->count;i++) nd+=v->dead[i]; CHECK(nd==v->ndead, "%s: ndead %u, counted %u", w, v->ndead, nd);
    for(uint32_t i=0;i<v->count;i++) if(v->hval && !(v->dead && v->dead[i]) && h_get(v,v->vid[i])!=i){ CHECK(0,"%s: hash of row %u",w,i); break; }
    if(v->ivf) for(int c=0;c<v->ivf->nlist;c++){ KvList *L=&v->ivf->lists[c]; for(uint32_t j=0;j<L->n;j++) if(L->ids[j]!=UINT32_MAX && L->ids[j]>=v->count){ CHECK(0,"%s: list entry past the rows",w); return; } }
}
/* share of the true 10 nearest (by the index's own float rows, or the caller's) found at ef */
static double recall(KciVec *v, const float *X, const uint8_t *out, int n, int metric, int lists){
    KciVecSearcher *s=kci_vec_searcher_new(v); int hit=0, tot=0; int bad=0;
    for(int q=0;q<n;q+=n/100){ const float *y=X+(size_t)q*UD; uint64_t ids[10]; float sc[10];
        double best[10]; int nb=0; double ny=0; for(int d=0;d<UD;d++) ny+=(double)y[d]*y[d];
        for(int i=0;i<n;i++){ if(out[i]) continue; const float *x=X+(size_t)i*UD; double dt=0,nx=0,l2=0;
            for(int d=0;d<UD;d++){ dt+=(double)x[d]*y[d]; nx+=(double)x[d]*x[d]; l2+=((double)x[d]-y[d])*((double)x[d]-y[d]); }
            double z = metric==1 ? -l2 : metric==2 ? dt : dt/sqrt(nx*ny+1e-30);
            int p=nb<10?nb++:10; if(p==10){ if(z<=best[9]) continue; p=9; } while(p>0 && best[p-1]<z){ best[p]=best[p-1]; p--; } best[p]=z; }
        int k = lists ? kci_vec_search_ivf(s,y,10,1<<30,200,ids,sc) : kci_vec_search_rerank(s,y,10,g_ef,g_ef<100?g_ef:100,ids,sc);
        for(int j=0;j<k;j++){ int i=(int)(ids[j]-IDB); if(i<0||i>=n||out[i]){ bad++; continue; }
            const float *x=X+(size_t)i*UD; double dt=0,nx=0,l2=0; for(int d=0;d<UD;d++){ dt+=(double)x[d]*y[d]; nx+=(double)x[d]*x[d]; l2+=((double)x[d]-y[d])*((double)x[d]-y[d]); }
            double z = metric==1 ? -l2 : metric==2 ? dt : dt/sqrt(nx*ny+1e-30); hit += z>=best[nb-1]-1e-5; }
        tot+=nb; }
    kci_vec_searcher_free(s); CHECK(bad==0, "a forgotten id came back %d times", bad);
    return tot ? (double)hit/tot : 1; }
static int wrapf(uint64_t id, void *c){ return kci_vec_filter_id_list(id, c); }      /* not known to the library: the scan */
/* insert 50 of the rows that are out; how many of them a search with the row itself does not return */
static int back(KciVec *v, const float *X, const uint8_t *out, int n, int kind, int all){   /* all: none may be refused; an index of fewer rows refuses an l2 / ip row longer than its longest */
    int at[50], k=0, miss=0; for(int i=0;i<n && k<50;i++) if(out[i]) at[k++]=i;
    for(int j=0;j<k;j++) if(kci_vec_insert(v,IDB+at[j],X+(size_t)at[j]*UD)<=0){ CHECK(!all,"insert again"); at[j]=-1; }
    KciVecSearcher *s=kci_vec_searcher_new(v);
    for(int j=0;j<k;j++){ if(at[j]<0) continue; const float *q=X+(size_t)at[j]*UD; uint64_t id[40]; float sc[40]; int h=0, m=(kind&GRAPH)?kci_vec_search_rerank(s,q,40,200,100,id,sc):kci_vec_search_ivf(s,q,40,1<<30,200,id,sc);
        for(int e=0;e<m;e++) h|=id[e]==IDB+(uint64_t)at[j]; miss+=!h; }
    kci_vec_searcher_free(s); return miss; }
static void run(int metric, int kind, int n, int ncl){
    char w[100]; snprintf(w,sizeof w,"metric %d%s%s%s%s%s", metric, kind&GRAPH?" graph":"", kind&LISTS?" lists":"", kind&QG?" qg":"", kind&HALF?" halves":"", kind&DEDUP?" dedup":"");
    int fail0=g_fail; float *X=data(n,ncl,0.3f); uint8_t *out=calloc(n,1);
    if(kind&DEDUP) for(int i=0;i<n/10;i++) memcpy(X+(size_t)(n-1-i)*UD, X+(size_t)(i/3)*UD, UD*4);   /* groups of 4 ids on one row */
    KciVec *v=mk(metric); kci_vec_keep_float(v,1); if(kind&DEDUP) kci_vec_set_dedup(v,1);
    for(int i=0;i<n;i++) kci_vec_add(v,IDB+i,X+(size_t)i*UD);
    if(kind&GRAPH) CHECK(kci_vec_build(v,2,NULL)==0,"%s: build",w);
    if(kind&LISTS){ KciVecIvfParams P={40,2,0,0,0}; CHECK(kci_vec_build_ivf_p(v,&P)==0,"%s: lists",w); }
    if(kind&QG) CHECK(kci_vec_build_qg(v,0,2)==0,"%s: qg",w);
    if(kind&HALF) CHECK(kci_vec_half_floats(v)==0,"%s: halves",w);
    double r0=recall(v,X,out,n,metric,!(kind&GRAPH));
    CHECK(kci_vec_forget(v,IDB-1)==0,"%s: an id that is not there",w);
    /* round 0: one id. 1: one that was deleted first. 2: a whole cluster. 3: a tenth at random. 4: the entry point's row and half of the rest */
    for(int round=0;round<5;round++){
        uint64_t *f=malloc((size_t)n*8); int nf=0;
        if(round==0) f[nf++]=IDB+7;
        if(round==1){ f[nf++]=IDB+8; CHECK(kci_vec_delete(v,IDB+8)==0,"%s: delete",w); }
        if(round==2) for(int i=3;i<n;i+=ncl) if(!out[i]) f[nf++]=IDB+i;
        if(round==3) for(int i=0;i<n;i++) if(!out[i] && ru()%10==0) f[nf++]=IDB+i;
        if(round==4){ if(v->built) f[nf++]=v->vid[v->ep]; for(int i=0;i<n;i++) if(!out[i] && ru()%2==0 && (!nf || f[0]!=IDB+i)) f[nf++]=IDB+i; }
        /* what must leave the file: float rows, codes, ids of rows nobody shares */
        int np=0; float (*pf)[UD+2]=malloc(sizeof(float[UD+2])*40); int8_t (*pc)[UD+2]=malloc((size_t)40*(UD+2)); uint64_t pid[40]; int D=v->dim;
        if(!(kind&DEDUP)) for(int j=0;j<nf && np<40;j+=1+nf/40){ uint32_t r=h_get(v,f[j]); if(r==KV_HEMPTY) continue;
            if(v->vf) memcpy(pf[np],v->vf+(size_t)r*D,(size_t)D*4); memcpy(pc[np],vrow(v,r),(size_t)D); pid[np]=f[j]; np++; }
        int had_vf=v->vf!=NULL;
        int rc=kci_vec_forget_many(v,f,(size_t)nf); CHECK(rc==nf || (round==1 && (kind&DEDUP) && rc==0),"%s round %d: %d of %d",w,round,rc,nf);
        for(int j=0;j<nf;j++) out[f[j]-IDB]=1;
        sound(v,w);
        { uint64_t al[50]; int na=0, bad=0; for(int i=n-1;i>=0 && na<50;i-=1+n/97) al[na++]=IDB+i;     /* few ids: looked up by number (kv_few_top), forgotten ones among them */
          for(int a=0,b=na-1;a<b;a++,b--){ uint64_t t=al[a]; al[a]=al[b]; al[b]=t; }
          KciVecIdList il={al,(uint64_t)na};
          for(int i=0;i<n && i<60;i++){ uint64_t ia[10], ib[10]; float sa[10], sb[10];
              int ka=kci_vec_search_exact_filtered(v,X+(size_t)i*UD,10,1,kci_vec_filter_id_list,&il,ia,sa), kb=kci_vec_search_exact_filtered(v,X+(size_t)i*UD,10,1,wrapf,&il,ib,sb);
              bad += ka!=kb || (ka>0 && (memcmp(ia,ib,8u*(size_t)ka) || memcmp(sa,sb,4u*(size_t)ka))); }
          CHECK(!bad,"%s round %d: few ids, %d answers differ from the scan's",w,round,bad); }
        CHECK(kci_vec_save(v,"_t_fg.kv",NULL,0)==0,"%s: save",w);
        size_t bn=0; uint8_t *b=slurp("_t_fg.kv",&bn);
        for(int j=0;j<np;j++){ CHECK(!has(b,bn,pid+j,8),"%s round %d: the id is in the file",w,round); CHECK(!has(b,bn,pc[j],(size_t)D),"%s round %d: the codes are in the file",w,round);
            if(had_vf) CHECK(!has(b,bn,pf[j],(size_t)D*4),"%s round %d: the floats are in the file",w,round); }
        free(b); free(pf); free(pc); free(f);
        KciVec *l=kci_vec_load("_t_fg.kv",NULL,0); CHECK(l && l->count==v->count,"%s: load",w); if(l){ sound(l,w); kci_vec_free(l); }
    }
    double r1=recall(v,X,out,n,metric,!(kind&GRAPH)), r2=-1;
    KciVec *z=mk(metric); { kci_vec_keep_float(z,1); if(kind&DEDUP) kci_vec_set_dedup(z,1);
      for(int i=0;i<n;i++) if(!out[i]) kci_vec_add(z,IDB+i,X+(size_t)i*UD);
      if(kind&GRAPH) kci_vec_build(z,2,NULL); else { KciVecIvfParams P={40,2,0,0,0}; kci_vec_build_ivf_p(z,&P); }
      r2=recall(z,X,out,n,metric,!(kind&GRAPH)); }
    CHECK(r1>=r2-0.02,"%s: recall %.4f, built anew %.4f",w,r1,r2);
    /* the ids come back with insert: found as often as in the index built anew. Not always: with 4 clusters, one of them
     * gone and 50 of its rows inserted again, a search of 200 misses 2 (built anew) and 3 (after the forgets) of them */
    if(v->vf){ int m1=back(v,X,out,n,kind,1), m2=back(z,X,out,n,kind,0); sound(v,w); if(metric!=2) CHECK(m1<=m2+2,"%s: %d inserted rows not found, %d in the index built anew",w,m1,m2); }
    kci_vec_free(z);
    { uint64_t *f=malloc((size_t)n*8); for(int i=0;i<n;i++) f[i]=IDB+i;                        /* all of them */
      CHECK(kci_vec_forget_many(v,f,(size_t)n)>0 && v->count==0 && kci_vec_count(v)==0,"%s: forget all leaves %u",w,v->count); free(f);
      KciVecSearcher *s=kci_vec_searcher_new(v); uint64_t id[3]; float sc[3]; if(s){ int k=kci_vec_search_rerank(s,X,3,50,10,id,sc); CHECK(k<=0,"%s: the empty index answers %d",w,k); kci_vec_searcher_free(s); }
      const int na=n<500?n:500; for(int i=0;i<na;i++) CHECK(kci_vec_add(v,IDB+i,X+(size_t)i*UD)>0,"%s: add to the empty index",w);
      CHECK(kci_vec_build(v,2,NULL)==0 && kci_vec_count(v)==(uint32_t)na,"%s: build again",w); sound(v,w); }
    kci_vec_free(v); free(X); free(out); remove("_t_fg.kv");
    printf("%-40s recall %.4f, after %.4f, built anew %.4f  %s\n", w, r0, r1, r2, g_fail==fail0?"OK":"FAIL");
}
static void all_dead(void){
    for(int lists=0;lists<2;lists++){ int n=600, fail0=g_fail; float *X=data(n,10,0.3f); KciVec *v=mk(0); kci_vec_keep_float(v,1);
        for(int i=0;i<n;i++) kci_vec_add(v,IDB+i,X+(size_t)i*UD);
        if(lists){ KciVecIvfParams P={8,1,0,0,0}; kci_vec_build_ivf_p(v,&P); } else kci_vec_build(v,1,NULL);
        for(int i=0;i<n;i++) kci_vec_delete(v,IDB+i);
        CHECK(kci_vec_compact(v)==0 && v->count==0,"compact of an all-deleted index leaves %u rows",v->count);
        CHECK(kci_vec_add(v,IDB,X)>0 && kci_vec_build(v,1,NULL)==0 && kci_vec_count(v)==1,"add after it");
        kci_vec_free(v); free(X); printf("compact with every row deleted%s: %s\n", lists?" (lists)":"", g_fail==fail0?"OK":"FAIL"); } }
static void unbuilt(void){
    for(int kind=0;kind<4;kind++){ int n=900, fail0=g_fail; float *X=data(n,10,0.3f); KciVec *v=mk(0); kci_vec_keep_float(v,1); if(kind==2) kci_vec_set_dedup(v,1);
        for(int i=0;i<600;i++) kci_vec_add(v,IDB+i,X+(size_t)i*UD);
        if(kind!=3){ kci_vec_build(v,2,NULL); if(kind==1){ KciVecIvfParams P={8,1,0,0,0}; kci_vec_build_ivf_p(v,&P); }
            for(int i=0;i<40;i++) kci_vec_delete(v,IDB+i*3);
            for(int i=0;i<20;i++) kci_vec_insert(v,IDB+i*3,X+(size_t)(i*3)*UD); }
        for(int i=600;i<n;i++) kci_vec_add(v,IDB+i,X+(size_t)i*UD);
        uint64_t f[200]; uint8_t out[900]={0}; for(int i=0;i<200;i++){ f[i]=IDB+i*4+1; out[i*4+1]=1; } if(kind!=3) for(int i=20;i<40;i++) out[i*3]=1;
        int rc=kci_vec_forget_many(v,f,200); CHECK(rc>0,"unbuilt %d: forget %d",kind,rc);
        CHECK(kci_vec_build(v,2,NULL)==0,"unbuilt %d: build",kind); sound(v,"unbuilt");
        KciVecSearcher *s=kci_vec_searcher_new(v); int bad=0;
        for(int i=0;i<n;i++){ uint64_t id[5]; float sc[5]; int k=kci_vec_search_rerank(s,X+(size_t)i*UD,5,200,50,id,sc), h=0; for(int j=0;j<k;j++) h|=id[j]==IDB+(uint64_t)i; bad+=h==out[i]; }
        CHECK(!bad,"unbuilt %d: %d rows wrongly there or not there",kind,bad);
        kci_vec_searcher_free(s); kci_vec_free(v); free(X); printf("forget before the next build %d: %s\n",kind,g_fail==fail0?"OK":"FAIL"); } }
int main(void){
    int n=getenv("FG_N")?atoi(getenv("FG_N")):4000;
    for(int m=0;m<3;m++){ run(m,GRAPH,n,40); run(m,LISTS,n,40); run(m,GRAPH|LISTS,n,40); run(m,GRAPH|QG,n,40); }
    run(0,GRAPH|QG|HALF,n,40); run(1,GRAPH|QG|HALF,n,40); run(0,GRAPH|DEDUP,n,40); run(0,LISTS|DEDUP,n,40); run(1,GRAPH|DEDUP,n,40);
    run(0,GRAPH,n,4); run(0,GRAPH,300,10);
    g_ef=20; run(0,GRAPH,3*n,3*n); run(1,GRAPH,3*n,3*n); g_ef=200;
    all_dead(); unbuilt();
    printf("%s\n", g_fail?"FAILED":"all OK"); return g_fail!=0; }
