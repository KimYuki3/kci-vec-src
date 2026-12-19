/* Node.js addon for kci_vec.c (Node-API, plain C, nothing else linked). The policy (ids, defaults, the
 * exact answer when nothing is given) is in index.js; this file only hands the calls over. Every function takes the
 * handle first. One searcher per handle, made at the first search and dropped when the index changes.
 * Build: node build.js (gcc / cc and the node-api-headers package). */
#define NAPI_VERSION 8
#include <node_api.h>
#include <stdlib.h>
#include <string.h>
#include "kci_vec.h"
#include "kci_sparse.h"   /* kci_seal / kci_unseal, for the files Store keeps beside the index */

#define KN_POOL 16
typedef struct { KciVec *v; KciVecSearcher *s; int busy;            /* busy: an async build holds the index */
                 int readers; KciVecSearcher *pool[KN_POOL]; int npool;         /* async searches under way; their searchers, kept for the next */
                 int warm; } Kn;   /* bit 1 / 2: a graph / an exact search has run since the index last changed */
typedef KciVecIdList KnIds;                                         /* a filter: sorted ids */

static napi_value kn_throw(napi_env env, const char *msg){ napi_throw_error(env, NULL, msg); return NULL; }
#define ARGS(N) size_t argc=(N); napi_value a[(N)]; if(napi_get_cb_info(env,info,&argc,a,NULL,NULL)!=napi_ok || argc<(N)) return kn_throw(env,"kci_vec: too few arguments")

static Kn *kn_h(napi_env env, napi_value x){
    void *p=NULL;
    if(napi_get_value_external(env,x,&p)!=napi_ok || !p){ kn_throw(env,"kci_vec: not an index"); return NULL; }
    Kn *h=p;
    if(!h->v){ kn_throw(env,"kci_vec: the index is closed"); return NULL; }
    if(h->busy){ kn_throw(env,"kci_vec: the index is being built (await buildAsync first)"); return NULL; }
    return h;
}
/* for the calls that change the index: not while an async search reads it */
static Kn *kn_w(napi_env env, napi_value x){
    Kn *h=kn_h(env,x);
    if(h && h->readers){ kn_throw(env,"kci_vec: the index is being searched (await the searchAsync calls first)"); return NULL; }
    return h;
}
static void kn_drop_s(Kn *h){
    h->warm=0;
    if(h->s){ kci_vec_searcher_free(h->s); h->s=NULL; }
    while(h->npool>0) kci_vec_searcher_free(h->pool[--h->npool]);
}
static void kn_final(napi_env env, void *data, void *hint){
    (void)env; (void)hint; Kn *h=data;
    if(h->busy) return;                              /* cannot happen: the async work holds a reference */
    kn_drop_s(h); if(h->v) kci_vec_free(h->v); free(h);
}
static napi_value kn_wrap(napi_env env, KciVec *v){
    Kn *h=calloc(1,sizeof(Kn)); if(!h){ kci_vec_free(v); return kn_throw(env,"kci_vec: out of memory"); }
    h->v=v; napi_value r;
    if(napi_create_external(env,h,kn_final,NULL,&r)!=napi_ok){ kci_vec_free(v); free(h); return kn_throw(env,"kci_vec: cannot make the handle"); }
    return r;
}
static int kn_i32(napi_env env, napi_value x, int32_t *o){ return napi_get_value_int32(env,x,o)==napi_ok; }
static int kn_f32a(napi_env env, napi_value x, const float **p, size_t *n){
    napi_typedarray_type t; void *d=NULL;
    if(napi_get_typedarray_info(env,x,&t,n,&d,NULL,NULL)!=napi_ok || t!=napi_float32_array) return 0;
    *p=d; return 1;
}
static int kn_u64a(napi_env env, napi_value x, const uint64_t **p, size_t *n){
    napi_typedarray_type t; void *d=NULL;
    if(napi_get_typedarray_info(env,x,&t,n,&d,NULL,NULL)!=napi_ok || t!=napi_biguint64_array) return 0;
    *p=d; return 1;
}
static int kn_null(napi_env env, napi_value x){ napi_valuetype t; return napi_typeof(env,x,&t)!=napi_ok || t==napi_null || t==napi_undefined; }
static char *kn_str(napi_env env, napi_value x){
    size_t n=0; if(napi_get_value_string_utf8(env,x,NULL,0,&n)!=napi_ok) return NULL;
    char *s=malloc(n+1); if(!s) return NULL;
    if(napi_get_value_string_utf8(env,x,s,n+1,&n)!=napi_ok){ free(s); return NULL; }
    return s;
}
/* A path for kci_vec.c. On Windows it opens files with fopen, which reads the name in the system's code page, not
 * UTF-8: the code page's bytes go in; a name the code page cannot write goes by its short (8.3) name; NULL when
 * neither works. */
#ifdef _WIN32
#include <windows.h>
static char *kn_acp(const wchar_t *w){
    UINT cp=GetACP(); BOOL bad=FALSE, *pb=(cp==CP_UTF8)?NULL:&bad; DWORD fl=(cp==CP_UTF8)?0:WC_NO_BEST_FIT_CHARS;
    int n=WideCharToMultiByte(cp,fl,w,-1,NULL,0,NULL,pb); if(n<=0 || bad) return NULL;
    char *s=malloc((size_t)n); if(!s) return NULL;
    if(WideCharToMultiByte(cp,fl,w,-1,s,n,NULL,pb)<=0 || bad){ free(s); return NULL; }
    return s;
}
static char *kn_path(napi_env env, napi_value x){
    size_t n=0; if(napi_get_value_string_utf16(env,x,NULL,0,&n)!=napi_ok) return NULL;
    wchar_t *w=malloc((n+1)*sizeof(wchar_t)); if(!w) return NULL;
    if(napi_get_value_string_utf16(env,x,(char16_t*)w,n+1,&n)!=napi_ok){ free(w); return NULL; }
    char *s=kn_acp(w); if(s){ free(w); return s; }
    wchar_t *full=malloc(32768*sizeof(wchar_t)), *sh=malloc(32768*sizeof(wchar_t));
    if(full && sh){
        DWORD fn=GetFullPathNameW(w,32768,full,NULL);
        if(fn>0 && fn<32768){
            DWORD k=GetShortPathNameW(full,sh,32768);                     /* the file itself, when it exists */
            if(k>0 && k<32768) s=kn_acp(sh);
            if(!s){                                                       /* its folder by the short name + the file's own name */
                wchar_t *cut=wcsrchr(full,(wchar_t)92);               /* 92: the backslash */
                if(cut){
                    *cut=0; k=GetShortPathNameW(full,sh,32768);
                    if(k>0 && k+wcslen(cut+1)+2<32768){ sh[k]=(wchar_t)92; wcscpy(sh+k+1,cut+1); s=kn_acp(sh); }
                }
            }
        }
    }
    free(full); free(sh); free(w); return s;
}
#define KN_BAD_PATH "kci_vec: this Windows cannot hand the path to the library (characters outside the system's code page, and no short name): use a path in plain letters"
#else
#define kn_path kn_str
#define KN_BAD_PATH "kci_vec: bad path"
#endif
static napi_value kn_num(napi_env env, double d){ napi_value r; napi_create_double(env,d,&r); return r; }
#define kn_idf kci_vec_filter_id_list

/* create(dim, M, efc, metric 0 cosine / 1 l2 / 2 ip, maxNorm, keepFloat, dedup) */
static napi_value kn_create(napi_env env, napi_callback_info info){
    ARGS(7); int32_t dim,M,efc,metric; double mx; bool kf,dd;
    if(!kn_i32(env,a[0],&dim) || !kn_i32(env,a[1],&M) || !kn_i32(env,a[2],&efc) || !kn_i32(env,a[3],&metric)
       || napi_get_value_double(env,a[4],&mx)!=napi_ok || napi_get_value_bool(env,a[5],&kf)!=napi_ok
       || napi_get_value_bool(env,a[6],&dd)!=napi_ok) return kn_throw(env,"kci_vec: bad arguments");
    KciVec *v = metric==1 ? kci_vec_new_l2(dim,M,efc,(float)mx) : metric==2 ? kci_vec_new_ip(dim,M,efc,(float)mx) : kci_vec_new(dim,M,efc);
    if(!v) return kn_throw(env,"kci_vec: cannot make the index (dim must be above 0; l2 / ip: maxNorm 0 or more)");
    if(kf) kci_vec_keep_float(v,1);
    if(dd && kci_vec_set_dedup(v,1)!=0){ kci_vec_free(v); return kn_throw(env,"kci_vec: dedup is not available"); }
    return kn_wrap(env,v);
}
static napi_value kn_close(napi_env env, napi_callback_info info){
    ARGS(1); void *p=NULL; if(napi_get_value_external(env,a[0],&p)!=napi_ok || !p) return kn_throw(env,"kci_vec: not an index");
    Kn *h=p; if(h->busy) return kn_throw(env,"kci_vec: the index is being built (await buildAsync first)");
    if(h->readers) return kn_throw(env,"kci_vec: the index is being searched (await the searchAsync calls first)");
    kn_drop_s(h); if(h->v){ kci_vec_free(h->v); h->v=NULL; }
    return NULL;
}
/* info(h) -> [count, dim, metric, built, floats, by proof, default ef, default rerank, unreached, smaller rows for the exact pass, search-only] */
static napi_value kn_info(napi_env env, napi_callback_info info){
    ARGS(1); Kn *h=kn_h(env,a[0]); if(!h) return NULL;
    double x[11]={ kci_vec_count(h->v), kci_vec_dim(h->v), kci_vec_metric(h->v), kci_vec_is_built(h->v), kci_vec_has_floats(h->v),
                  kci_vec_exact_by_proof(h->v), kci_vec_default_ef(h->v), kci_vec_default_rerank(h->v), kci_vec_unreached(h->v),
                  kci_vec_has_halves(h->v), kci_vec_is_search_only(h->v) };
    napi_value r; napi_create_array_with_length(env,11,&r);
    for(uint32_t i=0;i<11;i++) napi_set_element(env,r,i,kn_num(env,x[i]));
    return r;
}
/* add(h, ids BigUint64Array, rows Float32Array, insert) -> rows taken; -(i+1): row i was refused (-(i+1) - 2e9: no floats) */
static napi_value kn_add(napi_env env, napi_callback_info info){
    ARGS(4); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    const uint64_t *ids; const float *x; size_t n, m; bool ins;
    if(!kn_u64a(env,a[1],&ids,&n) || !kn_f32a(env,a[2],&x,&m) || napi_get_value_bool(env,a[3],&ins)!=napi_ok) return kn_throw(env,"kci_vec: bad arguments");
    size_t dim=(size_t)kci_vec_dim(h->v);
    if(m!=n*dim) return kn_throw(env,"kci_vec: the rows do not hold ids x dim numbers");
    kn_drop_s(h);                                   /* the searcher's scratch is sized for the index as it was */
    if(!ins) kci_vec_reserve(h->v,(uint32_t)(kci_vec_count(h->v)+n+1));
    for(size_t i=0;i<n;i++){
        int64_t r = ins ? kci_vec_insert(h->v,ids[i],x+i*dim) : kci_vec_add(h->v,ids[i],x+i*dim);
        if(r<0) return kn_num(env, -(double)(i+1) - (r==-2 ? 2e9 : 0));
    }
    return kn_num(env,(double)n);
}

/* build + what the Python client does after it: the search width this data needs when the exact answer is not the
 * default (or the index is large), and the short rows for the exact answer where they pay. */
typedef struct { Kn *h; int threads, rerank, flat, rc, ef; double secs; float rec; napi_deferred def; napi_async_work work; napi_ref ref; } KnB;
static void kn_build_all(KnB *b){
    KciVec *v=b->h->v; b->ef=0; b->rec=-1.0f; b->secs=0;
    kn_drop_s(b->h);
    if(b->flat){
        b->rc=kci_vec_build_exact(v,b->threads,&b->secs);
        if(!b->rc && kci_vec_dim(v)>=32 && kci_vec_exact_by_proof(v)==1){ float sh=0; (void)kci_vec_exact_short_auto(v,b->threads,&sh); }
        return; }
    b->rc=kci_vec_build(v,b->threads,&b->secs); if(b->rc) return;
    double cells=(double)kci_vec_count(v)*(double)kci_vec_dim(v);
    int fl=kci_vec_has_floats(v)==1, proof=kci_vec_exact_by_proof(v)==1;
    int small = fl ? (cells<=1e7 || proof) : cells<=1e7;
    if(!small || cells>4e7){ float r=-1.0f; int e=kci_vec_calibrate(v,10,b->rerank,0.98f,128,b->threads,&r); if(e>0){ b->ef=e; b->rec=r; } }
    if(kci_vec_dim(v)>=32 && small && proof){ float sh=0; (void)kci_vec_exact_short_auto(v,b->threads,&sh); }
}
static napi_value kn_build_res(napi_env env, const KnB *b){     /* [seconds, calibrated ef or 0, its recall or -1, unreached] */
    napi_value r; napi_create_array_with_length(env,4,&r);
    napi_set_element(env,r,0,kn_num(env,b->secs)); napi_set_element(env,r,1,kn_num(env,b->ef));
    napi_set_element(env,r,2,kn_num(env,b->rec)); napi_set_element(env,r,3,kn_num(env,kci_vec_unreached(b->h->v)));
    return r;
}
static napi_value kn_build(napi_env env, napi_callback_info info){
    ARGS(4); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    KnB b; memset(&b,0,sizeof b); b.h=h;
    if(!kn_i32(env,a[1],&b.threads) || !kn_i32(env,a[2],&b.rerank) || !kn_i32(env,a[3],&b.flat)) return kn_throw(env,"kci_vec: bad arguments");
    kn_build_all(&b);
    if(b.rc) return kn_throw(env,"kci_vec: build failed (no vectors, or out of memory)");
    return kn_build_res(env,&b);
}
static void kn_build_exec(napi_env env, void *data){ (void)env; kn_build_all(data); }
static void kn_build_done(napi_env env, napi_status st, void *data){
    KnB *b=data; b->h->busy=0;
    if(st!=napi_ok || b->rc){
        napi_value msg, err; napi_create_string_utf8(env,"kci_vec: build failed (no vectors, or out of memory)",NAPI_AUTO_LENGTH,&msg);
        napi_create_error(env,NULL,msg,&err); napi_reject_deferred(env,b->def,err);
    } else napi_resolve_deferred(env,b->def,kn_build_res(env,b));
    napi_delete_reference(env,b->ref); napi_delete_async_work(env,b->work); free(b);
}
static napi_value kn_build_async(napi_env env, napi_callback_info info){
    ARGS(4); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    KnB *b=calloc(1,sizeof(KnB)); if(!b) return kn_throw(env,"kci_vec: out of memory");
    b->h=h; napi_value pr, name;
    if(!kn_i32(env,a[1],&b->threads) || !kn_i32(env,a[2],&b->rerank) || !kn_i32(env,a[3],&b->flat)){ free(b); return kn_throw(env,"kci_vec: bad arguments"); }
    napi_create_string_utf8(env,"kci_vec.build",NAPI_AUTO_LENGTH,&name);
    if(napi_create_promise(env,&b->def,&pr)!=napi_ok || napi_create_reference(env,a[0],1,&b->ref)!=napi_ok
       || napi_create_async_work(env,NULL,name,kn_build_exec,kn_build_done,b,&b->work)!=napi_ok){ free(b); return kn_throw(env,"kci_vec: cannot start the build"); }
    h->busy=1;
    if(napi_queue_async_work(env,b->work)!=napi_ok){ h->busy=0; napi_delete_reference(env,b->ref); napi_delete_async_work(env,b->work); free(b); return kn_throw(env,"kci_vec: cannot start the build"); }
    return pr;
}

/* search(h, q Float32Array, k, mode 0 graph / 1 exact, ef, rerankN, threads, filter ids or null) -> [ids, scores, n]; n < 0: refused */
static napi_value kn_search(napi_env env, napi_callback_info info){
    ARGS(8); Kn *h=kn_h(env,a[0]); if(!h) return NULL;
    const float *q; size_t qn, fn=0; int32_t k,mode,ef,rn,th; KnIds f={NULL,0}; int filt=!kn_null(env,a[7]);
    if(!kn_f32a(env,a[1],&q,&qn) || !kn_i32(env,a[2],&k) || !kn_i32(env,a[3],&mode) || !kn_i32(env,a[4],&ef) || !kn_i32(env,a[5],&rn)
       || !kn_i32(env,a[6],&th) || (filt && !kn_u64a(env,a[7],&f.ids,&fn))) return kn_throw(env,"kci_vec: bad arguments");
    f.n=fn;
    if(qn!=(size_t)kci_vec_dim(h->v)) return kn_throw(env,"kci_vec: the query does not hold dim numbers");
    if(k<1 || k>16000000) return kn_throw(env,"kci_vec: k must be 1 .. 16,000,000");
    napi_value bi, bs, ids, sc, r; void *pi=NULL, *ps=NULL;
    if(napi_create_arraybuffer(env,(size_t)k*8,&pi,&bi)!=napi_ok || napi_create_arraybuffer(env,(size_t)k*4,&ps,&bs)!=napi_ok)
        return kn_throw(env,"kci_vec: out of memory");
    int n;
    if(mode==1) n = filt ? kci_vec_search_exact_filtered(h->v,q,k,th,kn_idf,&f,pi,ps) : kci_vec_search_exact(h->v,q,k,th,pi,ps);
    else {
        if(!h->s) h->s=kci_vec_searcher_new(h->v);
        if(!h->s) return kn_throw(env,"kci_vec: cannot make the searcher (out of memory)");
        n = filt ? kci_vec_search_filtered(h->s,q,k,ef,rn,kn_idf,&f,pi,ps)
          : rn>0 ? kci_vec_search_rerank(h->s,q,k,ef,rn,pi,ps) : kci_vec_search_r(h->s,q,k,ef,pi,ps);
    }
    if(n>=0) h->warm |= mode==1 ? 2 : 1;
    napi_create_typedarray(env,napi_biguint64_array,(size_t)k,bi,0,&ids); napi_create_typedarray(env,napi_float32_array,(size_t)k,bs,0,&sc);
    napi_create_array_with_length(env,3,&r);
    napi_set_element(env,r,0,ids); napi_set_element(env,r,1,sc); napi_set_element(env,r,2,kn_num(env,n));
    return r;
}
/* searchAsync(same arguments as search) -> a Promise of [ids, scores, n]. The search runs on a worker thread with a
 * searcher of its own (taken from the pool here, given back when done), on copies of the query and the filter.
 * Several may run at once; the calls that change the index are refused until all have settled. */
typedef struct { Kn *h; KciVecSearcher *s; float *q; KnIds f; int filt, k, mode, ef, rn, th, n; uint64_t *oi; float *os;
                 napi_deferred def; napi_async_work work; napi_ref ref; } KnS;
static void kn_s_free(KnS *w){ free(w->q); free((void*)w->f.ids); free(w->oi); free(w->os); free(w); }
static void kn_s_exec(napi_env env, void *data){
    (void)env; KnS *w=data; KciVec *v=w->h->v;
    if(w->mode==1) w->n = w->filt ? kci_vec_search_exact_filtered(v,w->q,w->k,w->th,kn_idf,&w->f,w->oi,w->os) : kci_vec_search_exact(v,w->q,w->k,w->th,w->oi,w->os);
    else {
        if(!w->s) w->s=kci_vec_searcher_new(v);
        if(!w->s){ w->n=-2; return; }
        w->n = w->filt ? kci_vec_search_filtered(w->s,w->q,w->k,w->ef,w->rn,kn_idf,&w->f,w->oi,w->os)
             : w->rn>0 ? kci_vec_search_rerank(w->s,w->q,w->k,w->ef,w->rn,w->oi,w->os) : kci_vec_search_r(w->s,w->q,w->k,w->ef,w->oi,w->os);
    }
}
static void kn_s_done(napi_env env, napi_status st, void *data){
    KnS *w=data; Kn *h=w->h; h->readers--;
    if(w->s){ if(h->npool<KN_POOL) h->pool[h->npool++]=w->s; else kci_vec_searcher_free(w->s); }
    int n = st==napi_ok ? w->n : -3; size_t m = n>0 ? (size_t)n : 0;
    napi_value bi, bs, ids, sc, r; void *pi=NULL, *ps=NULL;
    if(napi_create_arraybuffer(env,m*8,&pi,&bi)!=napi_ok || napi_create_arraybuffer(env,m*4,&ps,&bs)!=napi_ok){
        napi_value msg, err; napi_create_string_utf8(env,"kci_vec: out of memory",NAPI_AUTO_LENGTH,&msg);
        napi_create_error(env,NULL,msg,&err); napi_reject_deferred(env,w->def,err);
    } else {
        if(m){ memcpy(pi,w->oi,m*8); memcpy(ps,w->os,m*4); }
        napi_create_typedarray(env,napi_biguint64_array,m,bi,0,&ids); napi_create_typedarray(env,napi_float32_array,m,bs,0,&sc);
        napi_create_array_with_length(env,3,&r);
        napi_set_element(env,r,0,ids); napi_set_element(env,r,1,sc); napi_set_element(env,r,2,kn_num(env,n));
        napi_resolve_deferred(env,w->def,r);
    }
    napi_delete_reference(env,w->ref); napi_delete_async_work(env,w->work); kn_s_free(w);
}
static napi_value kn_search_async(napi_env env, napi_callback_info info){
    ARGS(8); Kn *h=kn_h(env,a[0]); if(!h) return NULL;
    const float *q; size_t qn; const uint64_t *fi=NULL; size_t fn=0; int32_t k,mode,ef,rn,th; int filt=!kn_null(env,a[7]);
    if(!kn_f32a(env,a[1],&q,&qn) || !kn_i32(env,a[2],&k) || !kn_i32(env,a[3],&mode) || !kn_i32(env,a[4],&ef) || !kn_i32(env,a[5],&rn)
       || !kn_i32(env,a[6],&th) || (filt && !kn_u64a(env,a[7],&fi,&fn))) return kn_throw(env,"kci_vec: bad arguments");
    if(qn!=(size_t)kci_vec_dim(h->v)) return kn_throw(env,"kci_vec: the query does not hold dim numbers");
    if(k<1 || k>16000000) return kn_throw(env,"kci_vec: k must be 1 .. 16,000,000");
    KnS *w=calloc(1,sizeof(KnS)); if(!w) return kn_throw(env,"kci_vec: out of memory");
    w->h=h; w->k=k; w->mode=mode; w->ef=ef; w->rn=rn; w->th=th; w->filt=filt; w->f.n=fn;
    w->q=malloc(qn*4); w->oi=malloc((size_t)k*8); w->os=malloc((size_t)k*4);
    uint64_t *fc = filt ? malloc((fn?fn:1)*8) : NULL; w->f.ids=fc;
    if(!w->q || !w->oi || !w->os || (filt && !fc)){ kn_s_free(w); return kn_throw(env,"kci_vec: out of memory"); }
    memcpy(w->q,q,qn*4); if(filt && fn) memcpy(fc,fi,fn*8);
    if(!(h->warm & (mode==1 ? 2 : 1))){
        uint64_t wi; float ws; int wn;
        if(mode==1) wn=kci_vec_search_exact(h->v,w->q,1,1,&wi,&ws);
        else { if(!h->s) h->s=kci_vec_searcher_new(h->v); wn = h->s ? kci_vec_search_r(h->s,w->q,1,ef,&wi,&ws) : -1; }
        if(wn>=0) h->warm |= mode==1 ? 2 : 1;
    }
    napi_value pr, name; napi_create_string_utf8(env,"kci_vec.search",NAPI_AUTO_LENGTH,&name);
    if(napi_create_promise(env,&w->def,&pr)!=napi_ok || napi_create_reference(env,a[0],1,&w->ref)!=napi_ok
       || napi_create_async_work(env,NULL,name,kn_s_exec,kn_s_done,w,&w->work)!=napi_ok){ kn_s_free(w); return kn_throw(env,"kci_vec: cannot start the search"); }
    if(mode!=1 && h->npool>0) w->s=h->pool[--h->npool];
    h->readers++;
    if(napi_queue_async_work(env,w->work)!=napi_ok){
        h->readers--; if(w->s) h->pool[h->npool++]=w->s;
        napi_delete_reference(env,w->ref); napi_delete_async_work(env,w->work); kn_s_free(w); return kn_throw(env,"kci_vec: cannot start the search");
    }
    return pr;
}
/* del(h, id BigInt) -> true when the id was there */
static napi_value kn_del(napi_env env, napi_callback_info info){
    ARGS(2); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    uint64_t id; bool ok;
    if(napi_get_value_bigint_uint64(env,a[1],&id,&ok)!=napi_ok || !ok) return kn_throw(env,"kci_vec: bad id");
    napi_value r; napi_get_boolean(env, kci_vec_delete(h->v,id)==0, &r); return r;
}
static napi_value kn_forget(napi_env env, napi_callback_info info){
    ARGS(2); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    const uint64_t *ids; size_t n; if(!kn_u64a(env,a[1],&ids,&n)) return kn_throw(env,"kci_vec: bad arguments");
    kn_drop_s(h); return kn_num(env,kci_vec_forget_many(h->v,ids,n));
}
static napi_value kn_compact(napi_env env, napi_callback_info info){
    ARGS(1); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    kn_drop_s(h); return kn_num(env,kci_vec_compact(h->v));
}
static napi_value kn_shrink(napi_env env, napi_callback_info info){
    ARGS(3); Kn *h=kn_w(env,a[0]); if(!h) return NULL;
    int32_t low,th; if(!kn_i32(env,a[1],&low) || !kn_i32(env,a[2],&th)) return kn_throw(env,"kci_vec: bad arguments");
    kn_drop_s(h); return kn_num(env,kci_vec_shrink(h->v,low,th));
}
/* save(h, path, key Uint8Array or null) -> 0 or not; load(path, key or null) -> handle */
static int kn_key(napi_env env, napi_value x, const uint8_t **key, size_t *n){
    *key=NULL; *n=0; if(kn_null(env,x)) return 1;
    napi_typedarray_type t; void *d=NULL;
    if(napi_get_typedarray_info(env,x,&t,n,&d,NULL,NULL)!=napi_ok || t!=napi_uint8_array) return 0;
    *key=d; if(!*n) *key=NULL; return 1;
}
static napi_value kn_save(napi_env env, napi_callback_info info){
    ARGS(3); Kn *h=kn_h(env,a[0]); if(!h) return NULL;
    const uint8_t *key; size_t kl; if(!kn_key(env,a[2],&key,&kl)) return kn_throw(env,"kci_vec: bad key");
    char *p=kn_path(env,a[1]); if(!p) return kn_throw(env,KN_BAD_PATH);
    int rc=kci_vec_save(h->v,p,key,(int)kl); free(p);
    return kn_num(env,rc);
}
static napi_value kn_load(napi_env env, napi_callback_info info){
    ARGS(2); const uint8_t *key; size_t kl; if(!kn_key(env,a[1],&key,&kl)) return kn_throw(env,"kci_vec: bad key");
    char *p=kn_path(env,a[0]); if(!p) return kn_throw(env,KN_BAD_PATH);
    KciVec *v=kci_vec_load(p,key,(int)kl); free(p);
    if(!v) return kn_throw(env,"kci_vec: load failed (wrong key, damaged file, or file missing)");
    return kn_wrap(env,v);
}
/* knn(h, k, ef (-1 exact, 0 default), threads) -> [own ids, neighbour ids, scores, lines]; lines < 0: refused */
static napi_value kn_knn(napi_env env, napi_callback_info info){
    ARGS(4); Kn *h=kn_h(env,a[0]); if(!h) return NULL;
    int32_t k,ef,th; if(!kn_i32(env,a[1],&k) || !kn_i32(env,a[2],&ef) || !kn_i32(env,a[3],&th)) return kn_throw(env,"kci_vec: bad arguments");
    if(k<1 || k>16383) return kn_throw(env,"kci_vec: k must be 1 .. 16383");
    size_t n=kci_vec_count(h->v); if(!n) n=1;
    napi_value b0,b1,b2,t0,t1,t2,r; void *p0=NULL,*p1=NULL,*p2=NULL;
    if(napi_create_arraybuffer(env,n*8,&p0,&b0)!=napi_ok || napi_create_arraybuffer(env,n*(size_t)k*8,&p1,&b1)!=napi_ok
       || napi_create_arraybuffer(env,n*(size_t)k*4,&p2,&b2)!=napi_ok) return kn_throw(env,"kci_vec: out of memory");
    int64_t got=kci_vec_knn_graph(h->v,k,ef,th,p0,p1,p2);
    napi_create_typedarray(env,napi_biguint64_array,n,b0,0,&t0); napi_create_typedarray(env,napi_biguint64_array,n*(size_t)k,b1,0,&t1);
    napi_create_typedarray(env,napi_float32_array,n*(size_t)k,b2,0,&t2);
    napi_create_array_with_length(env,4,&r);
    napi_set_element(env,r,0,t0); napi_set_element(env,r,1,t1); napi_set_element(env,r,2,t2); napi_set_element(env,r,3,kn_num(env,(double)got));
    return r;
}

/* seal(bytes, key) -> bytes 40 longer; unseal(bytes, key) -> the bytes back, or throws (wrong key, changed or cut
 * data). The sealing the Python client uses for the files beside the index, so that either reads the other's folder. */
static napi_value kn_seal2(napi_env env, napi_callback_info info, int open){
    ARGS(2); napi_typedarray_type t; size_t n=0,kl=0; void *d=NULL,*k=NULL;
    if(napi_get_typedarray_info(env,a[0],&t,&n,&d,NULL,NULL)!=napi_ok || t!=napi_uint8_array) return kn_throw(env,"kci_vec: seal: the data must be a Uint8Array");
    if(napi_get_typedarray_info(env,a[1],&t,&kl,&k,NULL,NULL)!=napi_ok || t!=napi_uint8_array || !kl) return kn_throw(env,"kci_vec: seal: the key must be a Uint8Array that is not empty");
    if(open && n<40) return kn_throw(env,"kci_vec: unseal failed (wrong key, or the data was changed or cut off)");
    size_t on = open ? n-40 : n+40; void *o=NULL; napi_value b,r;
    if(napi_create_arraybuffer(env,on ? on : 1,&o,&b)!=napi_ok) return kn_throw(env,"kci_vec: out of memory");
    int64_t got = open ? kci_unseal(d,n,k,(int)kl,o) : kci_seal(d,n,k,(int)kl,o);
    if(got!=(int64_t)on) return kn_throw(env, open ? "kci_vec: unseal failed (wrong key, or the data was changed or cut off)" : "kci_vec: seal failed");
    napi_create_typedarray(env,napi_uint8_array,on,b,0,&r); return r;
}
static napi_value kn_seal(napi_env env, napi_callback_info info){ return kn_seal2(env,info,0); }
static napi_value kn_unseal(napi_env env, napi_callback_info info){ return kn_seal2(env,info,1); }

NAPI_MODULE_INIT(){
    /* built for AVX2 + FMA (the default of build.js, and the ready-made binaries): a CPU without them is told so here */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__GNUC__)
    __builtin_cpu_init();
    if(!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")){
        napi_throw_error(env,NULL,"kci_vec: this binary needs a CPU with AVX2 and FMA"); return NULL;
    }
#endif
    static const struct { const char *name; napi_callback fn; } f[] = {
        {"create",kn_create},{"close",kn_close},{"info",kn_info},{"add",kn_add},{"build",kn_build},{"buildAsync",kn_build_async},
        {"search",kn_search},{"searchAsync",kn_search_async},{"del",kn_del},{"compact",kn_compact},{"forget",kn_forget},{"shrink",kn_shrink},{"save",kn_save},{"load",kn_load},{"knn",kn_knn},
        {"seal",kn_seal},{"unseal",kn_unseal} };
    for(size_t i=0;i<sizeof f/sizeof f[0];i++){
        napi_value fn; if(napi_create_function(env,f[i].name,NAPI_AUTO_LENGTH,f[i].fn,NULL,&fn)!=napi_ok) return NULL;
        napi_set_named_property(env,exports,f[i].name,fn);
    }
    return exports;
}
