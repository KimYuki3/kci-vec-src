/*
 * kci_vec.c — KCI-Vec, embeddable approximate nearest-neighbour search (implementation).
 *
 * Dimension-agnostic, multithreaded int8 HNSW with optional AES-256-encrypted,
 * authenticated snapshots. De-globalized so multiple indexes coexist in one process.
 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 15
#pragma GCC optimize ("no-ipa-bit-cp")
#endif
#define _GNU_SOURCE   /* expose clock_gettime/CLOCK_MONOTONIC under -std=c11 on glibc (Linux) */
#include "kci_vec.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <time.h>
#include <fcntl.h>
#include <sys/stat.h>
#ifndef S_ISREG
#define S_ISREG(m) (((m) & S_IFMT) == S_IFREG)
#endif
#ifdef _WIN32
#include "kci_win_compat.h"
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
/* Windows: a file name that is valid UTF-8 is opened as UTF-8 (wide-char calls); any other name as before */
static wchar_t *kv_wname(const char *p){
    UINT cp = CP_UTF8; DWORD fl = MB_ERR_INVALID_CHARS;
    int n = MultiByteToWideChar(cp, fl, p, -1, NULL, 0);
    if(n <= 0){ cp = CP_ACP; fl = 0; n = MultiByteToWideChar(cp, fl, p, -1, NULL, 0); if(n <= 0) return NULL; }
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if(w && MultiByteToWideChar(cp, fl, p, -1, w, n) <= 0){ free(w); w = NULL; }
    return w;
}
static FILE *kv_fopen(const char *p, const char *mode){
    wchar_t wm[8]; size_t i = 0; for(; mode[i] && i < 7; i++) wm[i] = (wchar_t)(unsigned char)mode[i]; wm[i] = 0;
    wchar_t *w = kv_wname(p); FILE *f = w ? _wfopen(w, wm) : NULL; free(w); return f;
}
static int kv_open_rd(const char *p){ wchar_t *w = kv_wname(p); int fd = w ? _wopen(w, _O_RDONLY | _O_BINARY) : -1; free(w); return fd; }
static int kv_remove(const char *p){ wchar_t *w = kv_wname(p); int r = w ? _wremove(w) : -1; free(w); return r; }
#else
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#define kv_fopen fopen
#define kv_remove remove
static int kv_open_rd(const char *p){ return open(p, O_RDONLY); }
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#define KV_A64 1
#else
#define KV_A64 0
#endif
#if defined(__clang__)
#define KV_ONE_BODY __attribute__((noinline))
#elif defined(__GNUC__)
#define KV_ONE_BODY __attribute__((noinline,noclone))
#else
#define KV_ONE_BODY
#endif
#if defined(__AVX2__)
#include <immintrin.h>
/* a*b + c on 8 floats: fused with FMA, multiply then add without (AVX2 does not imply FMA for the compiler) */
#if defined(__FMA__)
#define KV_FMADD256(a,b,c) _mm256_fmadd_ps((a),(b),(c))
#else
#define KV_FMADD256(a,b,c) _mm256_add_ps(_mm256_mul_ps((a),(b)),(c))
#endif
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif


/* L2-normalize src into dst (for cosine: SQ then operates on unit vectors). */
static KV_ONE_BODY void l2norm(int dim, const float *src, float *dst) {
    double ss = 0.0;
    for (int i = 0; i < dim; i++) ss += (double)src[i] * src[i];
    float inv = (ss > 0.0) ? (float)(1.0 / sqrt(ss)) : 0.0f;
    for (int i = 0; i < dim; i++) dst[i] = src[i] * inv;
}

/* ── binary heap of (float key, id) ─────────────────────────────────────── */
typedef struct { float d; uint32_t id; } He;
typedef struct { He *a; int n, cap, ismax; } Heap;
static void hp_init(Heap *h, int cap, int ismax){ h->a=malloc(sizeof(He)*(size_t)(cap>0?cap:1)); h->n=0; h->cap=h->a?(cap>0?cap:1):0; h->ismax=ismax; }
static inline int hp_less(Heap *h, He x, He y){ return h->ismax ? x.d>y.d : x.d<y.d; }
static void hp_push(Heap *h, float d, uint32_t id){
    if(h->n>=h->cap){ int nc = h->cap>0 ? h->cap*2 : 16; He *na = nc>h->cap ? realloc(h->a,sizeof(He)*(size_t)nc) : NULL;
        if(!na) return;
        h->a=na; h->cap=nc; }
    int i=h->n++; h->a[i].d=d; h->a[i].id=id;
    while(i){ int p=(i-1)/2; if(hp_less(h,h->a[i],h->a[p])){He t=h->a[i];h->a[i]=h->a[p];h->a[p]=t;i=p;}else break; }
}
static inline He hp_top(Heap *h){ return h->a[0]; }
static inline void hp_replace_top(Heap *h, float d, uint32_t id){ h->a[0].d=d; h->a[0].id=id; int i=0;
    for(;;){ int l=2*i+1,r=2*i+2,m=i; if(l<h->n&&hp_less(h,h->a[l],h->a[m]))m=l; if(r<h->n&&hp_less(h,h->a[r],h->a[m]))m=r; if(m==i)break; He t=h->a[i];h->a[i]=h->a[m];h->a[m]=t;i=m; } }
static void hp_pop(Heap *h){ h->a[0]=h->a[--h->n]; int i=0;
    for(;;){ int l=2*i+1,r=2*i+2,m=i; if(l<h->n&&hp_less(h,h->a[l],h->a[m]))m=l; if(r<h->n&&hp_less(h,h->a[r],h->a[m]))m=r; if(m==i)break; He t=h->a[i];h->a[i]=h->a[m];h->a[m]=t;i=m; } }

/* ── index ──────────────────────────────────────────────────────────────── */
struct KciVec {
    int dim, M, M0, efc; double mL;
    int def_ef;
    uint32_t unreached;
    int xact, xthr;
    int def_rr;
    int ipcut;
    uint32_t *ipl, nipl, capipl;
    struct KvJudge *jg;
    int8_t   *vq;       /* [cap*dim] signed int8 codes (x*gs), row-major */
    float     gs;       /* global quantization scale: code = round(x*gs), x unit-norm */
    float    *vf;       /* [cap*dim] retained unit floats (re-rank); malloc'd or mmap'd */
    uint16_t *vh;
    uint32_t  vhn;
    float    *vhb;
    struct KvSh *sh;
    int       keepf;    /* user asked to retain floats (rerank); else freed at build */
    int       protect;
    int       vf_mmap;  /* 1 = vf is a read-only mmap of a disk file (RAM stays int8) */
    size_t    vf_maplen;
    size_t    vq_mml, vf_mml;
    int       vf_fd;
    int       building; /* 1 = accepting adds (reserve allocates training vf); 0 = loaded */
    uint64_t *vid;      /* [cap] caller ids */
    uint32_t count, cap;
    /* graph */
    uint8_t  *level;
    uint32_t *l0;
    uint32_t **lu;
    uint32_t  ep; int maxlevel; uint32_t gN;
    uint32_t  flatn;
#define KV_FLAT(v) ((v)->flatn && (v)->flatn==(v)->count)
#define KV_ROWS_OK(v) (KV_FLAT(v) || ((v)->built && (v)->gN==(v)->count))   /* every row has its code: the exact search by proof */
    uint32_t  gcap;     /* allocated graph capacity (>= gN); grows on incremental insert */
    int built;
    uint8_t  *lock;
    uint32_t  bnext, bstep;      /* build: the next turn, and the stride that turns a turn into a row (kv_build_step) */
    pthread_mutex_t epmtx;
    /* incremental update (tombstone delete + live insert) */
    uint8_t  *dead;     /* [gcap] 1 = tombstoned (excluded from results, kept as a graph hop) */
    uint32_t  ndead;
    uint64_t *hkey;     /* id → index open-addressing hash (for delete-by-id) */
    uint32_t *hval;     /* parallel slot: index, or KV_HEMPTY */
    uint32_t  hbits;    /* hash size = 1<<hbits */
    struct KvIvf *ivf;
    struct KvQg  *qg;
    KciVecFloatFn ffn; void *fctx; void (*ffree)(void *);
    struct KvQl *ql; uint32_t rowgen;
    struct KvSureS *sures;
    struct KvSure *sure;
    struct KvVt *vt;
    float *ipm; float ipmax; int ipc;   /* ipc: subtract the mean (kci_vec_set_ip_centre); off = ipm stays 0 */
    int l2, udim, l2fin; float l2s, l2lam, l2ab, l2M2, l2me;
    float clr, cllam, clab, clM2;
    int ivf_dp; float ivf_avqt;
    int ivf_km_iters; uint32_t ivf_km_sample;
    const uint8_t *img; size_t imglen; int img_mmap;
    int dedup;
    struct KvTw *tw;    /* the ids that share a row with another id (NULL = none) */
    int so;
};
#define KV_RO(v) ((v)->img || (v)->so)
struct KvIvf;
static void kv_ivf_free(struct KvIvf *f);
static void kv_ivf_scr_free(void *z);
static int kv_ivf_add(KciVec *v, uint32_t i);
static int kv_ensure_dead(KciVec *v);
static void kv_par(size_t n, int threads, void (*fn)(void*,size_t,size_t), void *ctx);
static void kv_dead_dups(KciVec *v);
struct KvQg;
static void kv_qg_free(struct KvQg *g);
struct KvQl; static void kv_ql_free(struct KvQl *g);
struct KvVt; static void kv_vt_free(struct KvVt *g);
struct KvBq;
static void kv_bq_free(struct KvBq *q);
#define KV_HEMPTY 0xFFFFFFFFu

static inline const int8_t* vrow(const KciVec *v, uint32_t i){ return v->vq + (size_t)i*v->dim; }

static void kv_wipe(void *p, size_t n){
    if(!p || !n) return;
    memset(p, 0, n);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(p) : "memory");
#else
    { volatile unsigned char *q = (volatile unsigned char *)p; (void)q[0]; }
#endif
}
static size_t kv_pagesz(void){
#ifdef _WIN32
    return 4096;
#else
    long ps = sysconf(_SC_PAGESIZE); return ps > 0 ? (size_t)ps : 4096;
#endif
}
static int kv_protect_region(void *p, size_t n){
    if(!p || !n) return 3;                 /* nothing to protect: does not lower the result */
    int r = 0;
#ifdef _WIN32
    if(VirtualLock(p, n)) r |= 2;
#else
    uintptr_t ps = kv_pagesz(), a = ((uintptr_t)p + ps - 1) & ~(ps - 1), e = ((uintptr_t)p + n) & ~(ps - 1);
    if(e <= a) return 3;
    if(e > a){
# ifdef MADV_DONTDUMP
        if(madvise((void *)a, e - a, MADV_DONTDUMP) == 0) r |= 1;
# endif
        if(mlock((void *)a, e - a) == 0) r |= 2;
    }
#endif
    return r;
}
static void kv_unlock_region(void *p, size_t n){
    if(!p || !n) return;
#ifdef _WIN32
    VirtualUnlock(p, n);
#else
    uintptr_t ps = kv_pagesz(), a = ((uintptr_t)p + ps - 1) & ~(ps - 1), e = ((uintptr_t)p + n) & ~(ps - 1);
    if(e > a) munlock((void *)a, e - a);
#endif
}
/* allocate a vector buffer: page-aligned and rounded up to whole pages when the index is protected */
static void *kv_valloc(const KciVec *v, size_t n){
#ifndef _WIN32
    if(v->protect){ size_t ps = kv_pagesz(); void *p = NULL; n = (n + ps - 1) / ps * ps;
        return posix_memalign(&p, ps, n ? n : ps) == 0 ? p : NULL; }
#endif
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(KV_VALLOC_NOHUGE)
    if(!v->protect){ const size_t al=(size_t)2<<20;
        if(n>=4*al){ void *p=NULL; size_t sz=(n+al-1)/al*al; if(posix_memalign(&p,al,sz)==0){ madvise(p,sz,MADV_HUGEPAGE); return p; } } }
#endif
    (void)v; return malloc(n ? n : 1);
}
/* On Linux the large row buffers are anonymous mappings of their own and grow with mremap, so adding rows does not
 * hold two copies of them at once. Elsewhere, and with kci_vec_protect, they are allocated and copied. */
#if defined(__linux__) && !defined(KV_NO_MREMAP) && defined(MREMAP_MAYMOVE) && defined(MREMAP_FIXED)
# define KV_GROW_INPLACE 1
#else
# define KV_GROW_INPLACE 0
#endif
#ifndef KV_MM_MIN
# define KV_MM_MIN ((size_t)64 << 20)   /* -DKV_MM_MIN=1 makes every row buffer take this path (the tests) */
#endif
/* free p, which is v->vq, v->vf or a buffer from kv_valloc */
static void kv_rawfree(KciVec *v, void *p){
    if(!p) return;
#if KV_GROW_INPLACE
    if(p == (void *)v->vf && v->vf_mml){ munmap(p, v->vf_mml); v->vf_mml = 0; return; }
    if(p == (void *)v->vq && v->vq_mml){ munmap(p, v->vq_mml); v->vq_mml = 0; return; }
#endif
    free(p);
}
/* 1 when p is one of our own row mappings (kv_mm_grow) */
static int kv_is_mm(const KciVec *v, const void *p){
    return p && ((p == (const void *)v->vf && v->vf_mml) || (p == (const void *)v->vq && v->vq_mml));
}
/* wipe, unlock and free a vector buffer of n bytes. Our own row mappings go back to the kernel unwiped: munmap
 * leaves no copy in the process, and the kernel zeroes a page before anyone gets it again. */
static void kv_vfree(KciVec *v, void *p, size_t n){
    if(!p) return;
    if(!kv_is_mm(v, p)) kv_wipe(p, n);
    if(v->protect) kv_unlock_region(p, n);
    kv_rawfree(v, p);
}
#if KV_GROW_INPLACE
/* len bytes of address space on a 2 MB boundary (huge pages), readable and writable when rw */
static void *kv_mm_aligned(size_t len, int rw){
    const size_t al = (size_t)2 << 20;
    char *r = mmap(NULL, len + al, rw ? PROT_READ|PROT_WRITE : PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS|(rw ? 0 : MAP_NORESERVE), -1, 0);
    if(r == MAP_FAILED) return NULL;
    char *a = (char *)(((uintptr_t)r + al - 1) & ~(uintptr_t)(al - 1));
    if(a > r) munmap(r, (size_t)(a - r));
    if(r + len + al > a + len) munmap(a + len, (size_t)(r + len + al - (a + len)));
    return a;
}
/* *pp (old_n bytes, *mml bytes mapped by us or 0) becomes n bytes with its first `used` bytes kept. Ours already:
 * mremap to a new 2 MB-aligned place (the pages move, nothing is copied). Else: a new mapping, the used bytes copied
 * once and the old buffer wiped and freed. -1 and nothing changed when memory runs out. */
static int kv_mm_grow(KciVec *v, void **pp, size_t *mml, size_t old_n, size_t used, size_t n){
    const size_t al = (size_t)2 << 20, len = (n + al - 1) / al * al;
    void *p;
    if(*mml){
        if(len <= *mml) return 0;
        void *dst = kv_mm_aligned(len, 0); if(!dst) return -1;
        p = mremap(*pp, *mml, len, MREMAP_MAYMOVE|MREMAP_FIXED, dst);
        if(p == MAP_FAILED){ munmap(dst, len); return -1; }
    } else {
        p = kv_mm_aligned(len, 1); if(!p) return -1;
        if(*pp){ memcpy(p, *pp, used); kv_vfree(v, *pp, old_n); }
    }
# ifdef MADV_HUGEPAGE
    madvise(p, len, MADV_HUGEPAGE);
# endif
    *pp = p; *mml = len;
    return 0;
}
#endif
static void kv_zero_lazy(void *p, size_t n){
#if defined(__linux__) && defined(MADV_DONTNEED)
    size_t ps = kv_pagesz(); uintptr_t a = (uintptr_t)p, e = a + n, pa = (a + ps - 1) / ps * ps, pe = e / ps * ps;
    if(pe > pa && pe - pa >= 64 * ps && madvise((void *)pa, pe - pa, MADV_DONTNEED) == 0){
        memset(p, 0, pa - a); memset((void *)pe, 0, e - pe); return; }
#endif
    memset(p, 0, n);
}

/* ── id → index hash (open addressing, for delete-by-id) ─────────────────── */
static inline uint64_t hmix(uint64_t x){ x^=x>>33; x*=0xff51afd7ed558ccdULL; x^=x>>33; return x; }
static int h_rebuild(KciVec *v, uint32_t bits){
    uint32_t sz=1u<<bits; uint64_t *k=malloc((size_t)sz*8); uint32_t *val=malloc((size_t)sz*4);
    if(!k||!val){ free(k); free(val); return -1; }
    for(uint32_t i=0;i<sz;i++) val[i]=KV_HEMPTY;
    uint32_t m=sz-1;
    for(uint32_t i=0;i<v->count;i++){ uint32_t s=(uint32_t)hmix(v->vid[i])&m;
        int dead_i = v->dead && v->dead[i];
        while(val[s]!=KV_HEMPTY && k[s]!=v->vid[i]) s=(s+1)&m;
        if(val[s]!=KV_HEMPTY && dead_i) continue;     /* keep the row already there over a dead later one */
        k[s]=v->vid[i]; val[s]=i; }
    free(v->hkey); free(v->hval); v->hkey=k; v->hval=val; v->hbits=bits;
    return 0;
}
static void h_put(KciVec *v, uint64_t id, uint32_t idx){
    if(!v->hval) return;
    uint32_t sz=1u<<v->hbits;
    if(((uint64_t)v->count)*4 >= (uint64_t)sz*3){ if(h_rebuild(v, v->hbits+1)!=0) return; sz=1u<<v->hbits; }
    uint32_t m=sz-1, s=(uint32_t)hmix(id)&m;
    while(v->hval[s]!=KV_HEMPTY){ if(v->hkey[s]==id){ v->hval[s]=idx; return; } s=(s+1)&m; }
    v->hkey[s]=id; v->hval[s]=idx;
}
static uint32_t h_get(KciVec *v, uint64_t id){
    if(!v->hval) return KV_HEMPTY;
    uint32_t sz=1u<<v->hbits, m=sz-1, s=(uint32_t)hmix(id)&m;
    while(v->hval[s]!=KV_HEMPTY){ if(v->hkey[s]==id) return v->hval[s]; s=(s+1)&m; }
    return KV_HEMPTY;
}
/* remove id from the id hash (linear probing: the entries after it move up where they may) */
static void h_del(KciVec *v, uint64_t id){
    if(!v->hval) return;
    uint32_t m=(1u<<v->hbits)-1, i=(uint32_t)hmix(id)&m;
    while(v->hval[i]!=KV_HEMPTY && v->hkey[i]!=id) i=(i+1)&m;
    if(v->hval[i]==KV_HEMPTY) return;
    for(uint32_t j=i;;){
        j=(j+1)&m;
        if(v->hval[j]==KV_HEMPTY) break;
        uint32_t h=(uint32_t)hmix(v->hkey[j])&m;
        if(i<=j ? (i<h && h<=j) : (i<h || h<=j)) continue;      /* j's home lies after the hole: it stays */
        v->hkey[i]=v->hkey[j]; v->hval[i]=v->hval[j]; i=j; }
    v->hval[i]=KV_HEMPTY;
}

typedef struct { uint64_t *k, *val; uint8_t *st; uint32_t bits, n, used; } KvM64;   /* u64 -> u64; st: 0 empty, 1 full, 2 deleted */
static void m64_free(KvM64 *m){ free(m->k); free(m->val); free(m->st); memset(m,0,sizeof *m); }
static int m64_put(KvM64 *m, uint64_t k, uint64_t val);
static int m64_resize(KvM64 *m, uint32_t bits){
    KvM64 o=*m; uint32_t sz=1u<<bits;
    m->k=malloc((size_t)sz*8); m->val=malloc((size_t)sz*8); m->st=calloc(sz,1);
    if(!m->k||!m->val||!m->st){ free(m->k); free(m->val); free(m->st); *m=o; return -1; }
    m->bits=bits; m->n=0; m->used=0;
    if(o.st){ uint32_t osz=1u<<o.bits; for(uint32_t i=0;i<osz;i++) if(o.st[i]==1) m64_put(m,o.k[i],o.val[i]); }
    free(o.k); free(o.val); free(o.st);
    return 0;
}
static int m64_put(KvM64 *m, uint64_t k, uint64_t val){
    if(!m->st || ((uint64_t)m->used+1)*4 >= ((uint64_t)1<<m->bits)*3){
        uint32_t bits=4; while(((uint64_t)1<<bits) < ((uint64_t)m->n+1)*2) bits++;
        if(m->st && bits<=m->bits && (uint64_t)m->n*2 >= ((uint64_t)1<<m->bits)) bits=m->bits+1;
        if(m64_resize(m,bits)!=0) return -1; }
    uint32_t mk=(1u<<m->bits)-1, s=(uint32_t)hmix(k)&mk, hole=UINT32_MAX;
    while(m->st[s]){ if(m->st[s]==1 && m->k[s]==k){ m->val[s]=val; return 0; } if(m->st[s]==2 && hole==UINT32_MAX) hole=s; s=(s+1)&mk; }
    if(hole!=UINT32_MAX) s=hole; else m->used++;
    m->st[s]=1; m->k[s]=k; m->val[s]=val; m->n++;
    return 0;
}
static int m64_get(const KvM64 *m, uint64_t k, uint64_t *val){
    if(!m->st) return 0;
    uint32_t mk=(1u<<m->bits)-1, s=(uint32_t)hmix(k)&mk;
    while(m->st[s]){ if(m->st[s]==1 && m->k[s]==k){ if(val) *val=m->val[s]; return 1; } s=(s+1)&mk; }
    return 0;
}
static void m64_del(KvM64 *m, uint64_t k){
    if(!m->st) return;
    uint32_t mk=(1u<<m->bits)-1, s=(uint32_t)hmix(k)&mk;
    while(m->st[s]){ if(m->st[s]==1 && m->k[s]==k){ m->st[s]=2; m->n--; return; } s=(s+1)&mk; }
}
struct KvTw {
    KvM64 rep;          /* id of a representative that has company -> its group */
    KvM64 tw;           /* an id that shares another id's row -> the group */
    KvM64 con;          /* hash of a float row -> the id of the row (made at the first insert: kv_tw_con) */
    int con_ok;
    uint64_t **ids; uint32_t *n, *cap; uint32_t ng, gcap;
    uint64_t ntw;       /* ids held outside the rows */
};
static void kv_tw_free(struct KvTw *w){
    if(!w) return;
    for(uint32_t g=0;g<w->ng;g++) free(w->ids[g]);
    free(w->ids); free(w->n); free(w->cap); m64_free(&w->rep); m64_free(&w->tw); m64_free(&w->con); free(w);
}
static uint64_t kv_row_hash(const void *row, size_t bytes){
    const uint8_t *r=row; uint64_t h=0x9E3779B97F4A7C15ULL; size_t d=0;
    for(; d+8<=bytes; d+=8){ uint64_t w; memcpy(&w, r+d, 8); h=hmix(h^w)+0x9E3779B97F4A7C15ULL; }
    for(; d<bytes; d++) h=hmix(h^r[d])+1;
    return h;
}
/* id joins the row of representative `rp`. 0 / -1 (out of memory) */
static int kv_tw_add(KciVec *v, uint64_t rp, uint64_t id){
    if(!v->tw){ v->tw=calloc(1,sizeof(struct KvTw)); if(!v->tw) return -1; }
    struct KvTw *w=v->tw; uint64_t g;
    if(!m64_get(&w->rep, rp, &g)){
        if(w->ng==w->gcap){ uint32_t nc=w->gcap? w->gcap*2 : 64;
            uint64_t **a=realloc(w->ids,(size_t)nc*sizeof *a); if(!a) return -1; w->ids=a;
            uint32_t *b=realloc(w->n,(size_t)nc*4); if(!b) return -1; w->n=b;
            uint32_t *c=realloc(w->cap,(size_t)nc*4); if(!c) return -1; w->cap=c; w->gcap=nc; }
        g=w->ng; w->ids[g]=NULL; w->n[g]=0; w->cap[g]=0;
        if(m64_put(&w->rep, rp, g)!=0) return -1;
        w->ng++; }
    if(w->n[g]==w->cap[g]){ uint32_t nc=w->cap[g]? w->cap[g]*2 : 4; uint64_t *a=realloc(w->ids[g],(size_t)nc*8); if(!a) return -1; w->ids[g]=a; w->cap[g]=nc; }
    if(m64_put(&w->tw, id, g)!=0) return -1;
    w->ids[g][w->n[g]++]=id; w->ntw++;
    return 0;
}
/* the group of representative rp, or -1 */
static int64_t kv_tw_group(const KciVec *v, uint64_t rp){ uint64_t g; return v->tw && m64_get(&v->tw->rep, rp, &g) ? (int64_t)g : -1; }
/* take an id that shares a row off its list. 1 = it was one, 0 = not */
static int kv_tw_drop(KciVec *v, uint64_t id){
    struct KvTw *w=v->tw; uint64_t g;
    if(!w || !m64_get(&w->tw, id, &g)) return 0;
    uint64_t *a=w->ids[g]; uint32_t n=w->n[g];
    for(uint32_t j=0;j<n;j++) if(a[j]==id){ a[j]=a[n-1]; w->n[g]=n-1; break; }
    m64_del(&w->tw, id); w->ntw--;
    if(w->n[g]==0){                                 /* the representative is alone again: find it and forget the group */
        uint32_t sz=1u<<w->rep.bits; for(uint32_t s=0;s<sz;s++) if(w->rep.st[s]==1 && w->rep.val[s]==g){ w->rep.st[s]=2; w->rep.n--; break; } }
    return 1;
}
/* the representative `rp` (row idx) is deleted but has company: one of the others takes the row over. 1 = done, 0 = rp has no company */
static int kv_tw_promote(KciVec *v, uint64_t rp, uint32_t idx){
    int64_t g=kv_tw_group(v, rp); if(g<0) return 0;
    struct KvTw *w=v->tw; uint64_t heir=w->ids[g][w->n[g]-1];
    w->n[g]--; m64_del(&w->tw, heir); w->ntw--;
    m64_del(&w->rep, rp);
    if(w->n[g]>0) m64_put(&w->rep, heir, (uint64_t)g);
    v->vid[idx]=heir; h_del(v, rp); h_put(v, heir, idx);
    if(w->con_ok && v->vf) m64_put(&w->con, kv_row_hash(v->vf+(size_t)idx*v->dim, (size_t)v->dim*sizeof(float)), heir);
    return 1;
}
/* at a build: rows whose floats are byte for byte another row's leave the row arrays, their ids join that row's list.
 * 0 / -1 (out of memory; nothing is changed then) */
typedef struct { uint64_t h; uint32_t i; } KvTwKey;
static __thread const uint8_t *kv_tw_rows; static __thread size_t kv_tw_rb;
static int kv_tw_cmp_h(const void *a, const void *b){ uint64_t x=((const KvTwKey*)a)->h, y=((const KvTwKey*)b)->h; return x<y ? -1 : x>y; }
static int kv_tw_cmp_row(const void *a, const void *b){
    uint32_t x=((const KvTwKey*)a)->i, y=((const KvTwKey*)b)->i;
    int c=memcmp(kv_tw_rows+(size_t)x*kv_tw_rb, kv_tw_rows+(size_t)y*kv_tw_rb, kv_tw_rb);
    return c ? c : (x<y ? -1 : x>y); }
static int kv_dedup_rows(KciVec *v){
    if(!v->dedup || !v->vf || v->vf_mmap || v->ffn || v->count<2) return 0;
    uint32_t N=v->count; size_t rb=(size_t)v->dim*sizeof(float);
    KvTwKey *k=malloc(sizeof(KvTwKey)*(size_t)N); uint32_t *to=malloc(sizeof(uint32_t)*(size_t)N);   /* to[i] = the row i joins, or i */
    if(!k || !to){ free(k); free(to); return -1; }
    for(uint32_t i=0;i<N;i++){ k[i].h=kv_row_hash(v->vf+(size_t)i*v->dim, rb); k[i].i=i; to[i]=i; }
    qsort(k, N, sizeof(KvTwKey), kv_tw_cmp_h);
    kv_tw_rows=(const uint8_t*)v->vf; kv_tw_rb=rb;
    uint32_t gone=0;
    for(uint32_t a=0;a<N;){
        uint32_t e=a+1; while(e<N && k[e].h==k[a].h) e++;
        if(e-a>1){
            qsort(k+a, e-a, sizeof(KvTwKey), kv_tw_cmp_row);                     /* equal rows side by side, the lowest row number first */
            for(uint32_t s=a;s<e;){ uint32_t z=s+1;
                while(z<e && memcmp(v->vf+(size_t)k[s].i*v->dim, v->vf+(size_t)k[z].i*v->dim, rb)==0){ to[k[z].i]=k[s].i; gone++; z++; }
                s=z; } }
        a=e; }
    free(k);
    if(!gone){ free(to); return 0; }
    int rc=0;
    for(uint32_t i=0;i<N && rc==0;i++) if(to[i]!=i){
        uint64_t rp=v->vid[to[i]], id=v->vid[i];
        if(id==rp) continue;                                                     /* the same id twice: one row is enough */
        int64_t g=kv_tw_group(v, id);
        if(g>=0){                                                                /* this row had company of its own: they all move over */
            struct KvTw *w=v->tw; uint32_t n=w->n[g]; uint64_t *a=malloc((size_t)n*8+8); if(!a){ rc=-1; break; }
            memcpy(a, w->ids[g], (size_t)n*8);
            for(uint32_t j=0;j<n;j++) kv_tw_drop(v, a[j]);
            for(uint32_t j=0;j<n && rc==0;j++) rc=kv_tw_add(v, rp, a[j]);
            free(a); }
        if(rc==0 && !(v->tw && m64_get(&v->tw->tw, id, NULL))) rc=kv_tw_add(v, rp, id); }
    if(rc!=0){ free(to); return -1; }
    uint32_t j=0;
    for(uint32_t i=0;i<N;i++) if(to[i]==i){
        if(j!=i){ memcpy(v->vf+(size_t)j*v->dim, v->vf+(size_t)i*v->dim, rb); v->vid[j]=v->vid[i]; }
        j++; }
    kv_wipe(v->vf+(size_t)j*v->dim, (size_t)(N-j)*rb);
    v->count=j;
    free(to);
    if(v->tw){ m64_free(&v->tw->con); v->tw->con_ok=0; }
    return 0;
}
/* row i (floats written, not yet counted) against the rows there are: 1 = its id joined an identical live row, 0 = it is new, -1 */
static int kv_tw_insert(KciVec *v, uint64_t id, uint32_t i){
    if(!v->dedup || !v->vf || v->vf_mmap) return 0;
    if(!v->tw){ v->tw=calloc(1,sizeof(struct KvTw)); if(!v->tw) return -1; }
    struct KvTw *w=v->tw; size_t rb=(size_t)v->dim*sizeof(float);
    if(!w->con_ok){                                 /* the first insert: every live row's hash -> its id */
        m64_free(&w->con);
        for(uint32_t r=0;r<i;r++) if(!(v->dead && v->dead[r]) && m64_put(&w->con, kv_row_hash(v->vf+(size_t)r*v->dim, rb), v->vid[r])!=0){ m64_free(&w->con); return -1; }
        w->con_ok=1; }
    uint64_t h=kv_row_hash(v->vf+(size_t)i*v->dim, rb), rp;
    if(m64_get(&w->con, h, &rp) && rp!=id){
        uint32_t r=h_get(v, rp);
        if(r!=KV_HEMPTY && r<i && !(v->dead && v->dead[r]) && v->vid[r]==rp && memcmp(v->vf+(size_t)r*v->dim, v->vf+(size_t)i*v->dim, rb)==0){
            if(kv_tw_add(v, rp, id)!=0) return -1;
            kv_wipe(v->vf+(size_t)i*v->dim, rb);
            return 1; } }
    if(m64_put(&w->con, h, id)!=0) return -1;
    return 0;
}
static __thread int kv_tw_depth;
typedef struct { const KciVec *v; KciVecFilter f; void *ctx; } KvTwF;
static int kv_tw_filt(uint64_t id, void *c){        /* a representative passes when it or one that shares its row passes */
    KvTwF *x=c; if(x->f(id, x->ctx)) return 1;
    int64_t g=kv_tw_group(x->v, id); if(g<0) return 0;
    const uint64_t *a=x->v->tw->ids[g]; uint32_t n=x->v->tw->n[g];
    for(uint32_t j=0;j<n;j++) if(x->f(a[j], x->ctx)) return 1;
    return 0;
}
static int kv_tw_expand(const KciVec *v, int uniq, KciVecFilter f, void *ctx, int r, int k, uint64_t *ids, float *sc){
    if(r<=0 || !v || !v->tw || !v->tw->ntw) return r;
    if(uniq && !f) return r;
    if(k<1) k=1;
    int any=0; for(int i=0;i<r && !any;i++) any = kv_tw_group(v, ids[i])>=0;
    if(!any) return r;
    uint64_t *ti=malloc((size_t)r*8); float *ts= sc ? malloc((size_t)r*sizeof(float)) : NULL;
    if(!ti || (sc && !ts)){ free(ti); free(ts); return r; }
    memcpy(ti, ids, (size_t)r*8); if(sc) memcpy(ts, sc, (size_t)r*sizeof(float));
    int o=0;
    for(int i=0;i<r && o<k;i++){
        int took=0;
        if(!f || f(ti[i], ctx)){ ids[o]=ti[i]; if(sc) sc[o]=ts[i]; o++; took=1; }
        int64_t g=kv_tw_group(v, ti[i]); if(g<0) continue;
        const uint64_t *a=v->tw->ids[g]; uint32_t n=v->tw->n[g];
        for(uint32_t j=0;j<n && o<k;j++){
            if(uniq && took) break;
            if(!f || f(a[j], ctx)){ ids[o]=a[j]; if(sc) sc[o]=ts[i]; o++; took=1; } }
    }
    free(ti); free(ts);
    return o;
}
static int kv_tw_out(const KciVec *v, int uniq, KciVecFilter f, void *ctx, int r, int k, uint64_t *ids, float *sc){
    if(--kv_tw_depth>0) return r;
    return kv_tw_expand(v, uniq, f, ctx, r, k, ids, sc);
}
int kci_vec_set_dedup(KciVec *v, int on){ if(!v || v->img) return -1; v->dedup = on?1:0; return 0; }
int kci_vec_searcher_set_unique(KciVecSearcher *s, int on);

static void kv_move(void **dst, void *nb, size_t used, size_t newsz, size_t oldsz){
    if(*dst && used) memcpy(nb, *dst, used);
    memset((char*)nb+used, 0, newsz-used);
    if(*dst){ kv_wipe(*dst, oldsz); free(*dst); }
    *dst=nb;
}

/* grow the graph arrays (level/l0/lu/lock/dead) to hold >= need nodes; new region zeroed. All five are
 * allocated first (a failure changes nothing), then filled, and the old ones wiped and freed (kv_move).
 * The arrays move → caller must be single-writer (no live search). */
static int ensure_graph_cap(KciVec *v, uint32_t need){
    if(need <= v->gcap) return 0;
    uint32_t nc = v->gcap ? v->gcap : need; while(nc<need) nc*=2;
    size_t old=v->gcap, r0=(size_t)(v->M0+1)*sizeof(uint32_t);
    uint8_t  *nlv=malloc(nc);
    uint32_t *nl0=malloc((size_t)nc*r0);
    uint32_t **nlu=malloc((size_t)nc*sizeof(uint32_t*));
    uint8_t  *nlk=malloc(nc);
    uint8_t  *ndd=malloc(nc);
    if(!nlv||!nl0||!nlu||!nlk||!ndd){ free(nlv); free(nl0); free(nlu); free(nlk); free(ndd); return -1; }
    kv_move((void**)&v->level, nlv, old, nc, old);
    kv_move((void**)&v->l0, nl0, old*r0, (size_t)nc*r0, old*r0);
    kv_move((void**)&v->lu, nlu, old*sizeof(uint32_t*), (size_t)nc*sizeof(uint32_t*), old*sizeof(uint32_t*));
    kv_move((void**)&v->lock, nlk, old, nc, old);
    kv_move((void**)&v->dead, ndd, v->dead? old : 0, nc, old);
    v->gcap=nc;
    return 0;
}

static inline int32_t sdot_n(int dim, const int8_t *a, const int8_t *b){
    int i=0; int32_t s=0;
#if defined(__ARM_NEON)
  #if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc=vdupq_n_s32(0);
    if(dim>=64){ int32x4_t a1=acc, a2=acc, a3=acc;
        for(; i+64<=dim; i+=64){ acc=vdotq_s32(acc, vld1q_s8(a+i), vld1q_s8(b+i)); a1=vdotq_s32(a1, vld1q_s8(a+i+16), vld1q_s8(b+i+16));
            a2=vdotq_s32(a2, vld1q_s8(a+i+32), vld1q_s8(b+i+32)); a3=vdotq_s32(a3, vld1q_s8(a+i+48), vld1q_s8(b+i+48)); }
        acc=vaddq_s32(vaddq_s32(acc,a1), vaddq_s32(a2,a3)); }
    for(; i+16<=dim; i+=16) acc=vdotq_s32(acc, vld1q_s8(a+i), vld1q_s8(b+i));
    s=vaddvq_s32(acc);
  #else
    int32x4_t acc=vdupq_n_s32(0);
    { int32x4_t a1=acc;
      for(; i+32<=dim; i+=32){ const int8x16_t x=vld1q_s8(a+i), y=vld1q_s8(b+i), x2=vld1q_s8(a+i+16), y2=vld1q_s8(b+i+16);
        acc=vpadalq_s16(acc, vmlal_s8(vmull_s8(vget_low_s8(x),vget_low_s8(y)), vget_high_s8(x), vget_high_s8(y)));
        a1=vpadalq_s16(a1, vmlal_s8(vmull_s8(vget_low_s8(x2),vget_low_s8(y2)), vget_high_s8(x2), vget_high_s8(y2))); }
      acc=vaddq_s32(acc,a1); }
    for(; i+8<=dim; i+=8){ int16x8_t p=vmull_s8(vld1_s8(a+i), vld1_s8(b+i)); acc=vpadalq_s16(acc,p); }
    s=vaddvq_s32(acc);
  #endif
    for(; i<dim; i++) s += (int32_t)a[i]*b[i];
    return s;
#elif defined(__AVX2__)
    __m256i acc=_mm256_setzero_si256();
    const __m256i ones=_mm256_set1_epi16(1);
    for(; i+32<=dim; i+=32){
        __m256i av=_mm256_loadu_si256((const __m256i*)(a+i)), bv=_mm256_loadu_si256((const __m256i*)(b+i));
        __m256i p=_mm256_maddubs_epi16(_mm256_sign_epi8(av,av), _mm256_sign_epi8(bv,av));
        acc=_mm256_add_epi32(acc, _mm256_madd_epi16(p,ones));
    }
    for(; i+16<=dim; i+=16){
        __m256i av=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a+i)));
        __m256i bv=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+i)));
        acc=_mm256_add_epi32(acc, _mm256_madd_epi16(av,bv));      /* 16×(s16·s16) → 8×s32 */
    }
    __m128i lo=_mm256_castsi256_si128(acc), hi=_mm256_extracti128_si256(acc,1);
    __m128i q=_mm_add_epi32(lo,hi);
    q=_mm_add_epi32(q,_mm_srli_si128(q,8)); q=_mm_add_epi32(q,_mm_srli_si128(q,4));
    s=_mm_cvtsi128_si32(q);
    for(; i<dim; i++) s += (int32_t)a[i]*b[i];
    return s;
#else
    for(; i<dim; i++) s += (int32_t)a[i]*b[i];
    return s;
#endif
}
/* encode a unit-norm float vector to signed int8 codes (caller normalizes first). */
static inline void sq_encode(const KciVec *v, const float *x, int8_t *code){
    float gs=v->gs;
    for(int d=0; d<v->dim; d++){
        int r=(int)lrintf(x[d]*gs);
        code[d]=(int8_t)(r < -127 ? -127 : (r > 127 ? 127 : r));
    }
}
#define KV_CL(v) ((v)->l2==1 && (v)->clr>0)
static inline void kv_cl_row(const KciVec *v, const float *x, float *w){
    const int D=v->udim; const double sM=sqrt((double)v->l2M2), rho=v->clr; double n=0;
    for(int d=0;d<D;d++){ double t=x[d]*sM; n+=t*t; }
    n=sqrt(n);
    const double g=(n>rho ? rho/n : 1.0)/rho, u=(n>rho ? rho : n)/rho, n2=u*u, e=(double)v->cllam*(-n2/2-(double)v->clab),
                 b2=(double)v->clM2-n2-e*e, inv=1.0/sqrt((double)v->clM2), k=sM*g*inv;
    for(int d=0;d<D;d++) w[d]=(float)(x[d]*k);
    w[D]=(float)(e*inv); w[D+1]=(float)(sqrt(b2>0?b2:0)*inv);
}
static inline void sq_encode_row(const KciVec *v, const float *x, int8_t *code){
    if(!KV_CL(v)){ sq_encode(v, x, code); return; }
    float w[v->dim]; kv_cl_row(v, x, w); sq_encode(v, w, code);
}
/* the code of a query. uq: the unit query in the engine's space ([q s, 1/lam, 0] scaled to length 1), or a stored row
 * used as a query (its last coordinate is not 0) */
static inline void kv_cl_q(const KciVec *v, const float *uq, float *w){
    const int D=v->udim;
    if(uq[D+1]!=0.0f || !(uq[D]>0)){ kv_cl_row(v, uq, w); return; }
    const double c=1.0/((double)uq[D]*(double)v->l2lam*(double)v->clr), z=1.0/(double)v->cllam; double n=0;
    for(int d=0;d<D;d++){ double t=uq[d]*c; w[d]=(float)t; n+=t*t; }
    n=1.0/sqrt(n+z*z);
    for(int d=0;d<D;d++) w[d]=(float)(w[d]*n);
    w[D]=(float)(z*n); w[D+1]=0.0f;
}
static inline void sq_encode_q(const KciVec *v, const float *uq, int8_t *code){
    if(!KV_CL(v)){ sq_encode(v, uq, code); return; }
    float w[v->dim]; kv_cl_q(v, uq, w); sq_encode(v, w, code);
}
/* navigation distance: smaller = closer. gs² is constant so ranking == cosine. */
static inline int32_t sdot(const KciVec *v, const int8_t *a, const int8_t *b){ return sdot_n(v->dim, a, b); }
static inline float vdist(const KciVec *v, const int8_t *a, const int8_t *b){ return -(float)sdot(v, a, b); }
static inline uint32_t* g_l0(KciVec *v, uint32_t i){ return v->l0 + (size_t)i*(v->M0+1); }
static inline uint32_t* g_lu(KciVec *v, uint32_t i, int l){ return v->lu[i] + (size_t)(l-1)*(v->M+1); }
static inline uint32_t* g_links(KciVec *v, uint32_t i, int l){ return l==0? g_l0(v,i): g_lu(v,i,l); }
#define KV_LK_GET(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#define KV_LK_SET(p, x) __atomic_store_n((p), (x), __ATOMIC_RELAXED)

static inline void nlock(KciVec *v, uint32_t i){ while(__atomic_test_and_set(&v->lock[i], __ATOMIC_ACQUIRE)){} }
static inline void nunlock(KciVec *v, uint32_t i){ __atomic_clear(&v->lock[i], __ATOMIC_RELEASE); }

/* per-thread search scratch */
typedef struct { Heap C, W; He *jl, *jr; int jn, jcap, jrn, jrcap; uint32_t jskip;   /* jhid / jhsc (at the end of the struct): the float scores of the first pass, so that kv_jg_more does not read those rows again */   /* jskip: row + 1 that the walk must not enter (kci_vec_judge asks stored vectors as questions); */
                 uint64_t *bm; uint32_t *bl; uint32_t bn, visn; uint16_t *vis; uint32_t vis16n; uint16_t epoch; He *tmp; int tmpcap; float eps;   /* eps: see kci_vec_searcher_set_eps */
                 const float *qf; int use_qg; int qgx; float qslk; int qstop; uint8_t *lut; float *lutf; int lutM; struct KvBq *bq;
                 const uint32_t *seeds; int nseeds;
                 int (*filt)(uint64_t, void *); void *fctx; int fbudget, fvis;
                 int jhuse; uint32_t jhid[512]; float jhsc[512];
                 uint32_t ipsd[64]; } Scr;   /* bq: the quantized graph's candidate buckets */
static inline size_t kv_bm_words(uint32_t N){ return ((size_t)N+63)/64+1; }
static inline int scr_ok(const Scr *s){ return s->bm && s->bl && s->C.a && s->W.a && s->tmp; }
static void scr_init(Scr *s, uint32_t N, int wcap){ hp_init(&s->C,4096,0); hp_init(&s->W,wcap,1); s->jl=NULL; s->jr=NULL; s->jn=s->jcap=s->jrn=s->jrcap=0; s->jskip=0; s->bm=calloc(kv_bm_words(N),sizeof(uint64_t)); s->bl=malloc(kv_bm_words(N)*sizeof(uint32_t)); s->bn=0; s->visn=N;
                                                    s->vis=NULL; s->vis16n=0; s->epoch=0; s->tmpcap=wcap+16; s->tmp=malloc(sizeof(He)*s->tmpcap); s->eps=0;
                                                    s->qf=NULL; s->use_qg=0; s->qgx=0; s->filt=NULL; s->fctx=NULL; s->fbudget=0; s->fvis=0; s->lut=NULL; s->lutf=NULL; s->lutM=0; s->bq=NULL; s->seeds=NULL; s->nseeds=0; }
static void scr_free(Scr *s){ free(s->C.a); free(s->W.a); free(s->jl); free(s->jr); free(s->bm); free(s->bl); free(s->vis); free(s->tmp);
                              if(s->lut) kv_wipe(s->lut, (size_t)(s->lutM+4)*16); if(s->lutf) kv_wipe(s->lutf, (size_t)s->lutM*16*sizeof(float)); free(s->lut); free(s->lutf); kv_bq_free(s->bq); }
static inline void scr_next(Scr *s){ for(uint32_t i=0;i<s->bn;i++) s->bm[s->bl[i]]=0; s->bn=0; }
static inline int visited(Scr *s, uint32_t id){ uint64_t *w=&s->bm[id>>6], m=1ULL<<(id&63);
    if(*w&m) return 1;
    if(!*w) s->bl[s->bn++]=id>>6;               /* first bit of this word since scr_next: at most one entry a word */
    *w|=m; return 0; }
static int kv_qg_collect(KciVec *v, Scr *s, const int8_t *q, int ef, int rescore8);
static void kv_ipl_make(KciVec *v);
static void kv_ipl_add(KciVec *v, uint32_t i);
static int kv_qg_has_short(const KciVec *v);
static int scr_fit(Scr *s, uint32_t N){
    if(s->visn>=N) return 0;
    size_t ow=kv_bm_words(s->visn), nw=kv_bm_words(N);
    uint64_t *nb=realloc(s->bm,nw*sizeof(uint64_t)); if(!nb) return -1;
    s->bm=nb; memset(nb+ow,0,(nw-ow)*sizeof(uint64_t));          /* the touched words keep their place */
    uint32_t *nl=realloc(s->bl,nw*sizeof(uint32_t)); if(!nl) return -1;
    s->bl=nl; s->visn=N; return 0;
}

static int default_threads(int t){
    if (t > 0) return t > 64 ? 64 : t;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 4; if (n > 64) n = 64;
    return (int)n;
}

/* ── core graph traversal ───────────────────────────────────────────────── */
static inline float sl_bound(Heap *W, int ef, float k1, float gs2){
    if(W->n<ef) return FLT_MAX;
    float t=hp_top(W).d; return k1>0 ? k1*(gs2+t)-gs2 : t;
}
static inline void kv_jput(He **a, int *n, int *cap, float d, uint32_t id){
    if(*n>=*cap){ int nc=*cap ? *cap*2 : 1024; He *na=realloc(*a,sizeof(He)*(size_t)nc); if(!na) return; *a=na; *cap=nc; }
    (*a)[*n].d=d; (*a)[(*n)++].id=id; }
static inline __attribute__((always_inline)) void sl_go(KciVec *v, const int8_t *q, uint32_t ep, int ef, int layer, Scr *s, const int more, const int rec){
    Heap *C=&s->C, *W=&s->W;
    if(!more){ scr_next(s); C->n=0; W->n=0; if(rec){ s->jn=0; s->jrn=0; } if(s->jskip) (void)visited(s, s->jskip-1); }
    const float gs2=v->gs*v->gs, k1=(layer==0 && s->eps>0) ? 1.0f+s->eps : 0.0f;
    const size_t l0b=(size_t)(v->M0+1)*sizeof(uint32_t); const int dim=v->dim;
    if(!more){ float d0=vdist(v,q,vrow(v,ep)); visited(s,ep);
    hp_push(C,d0,ep); hp_push(W,d0,ep); if(rec) kv_jput(&s->jl,&s->jn,&s->jcap,d0,ep); }
    if(layer==0 && !more) for(int i=0;i<s->nseeds;i++){ uint32_t nb=s->seeds[i]; if(nb>=v->gN || visited(s,nb)) continue;
        float d=vdist(v,q,vrow(v,nb)); hp_push(C,d,nb); if(rec) kv_jput(&s->jl,&s->jn,&s->jcap,d,nb);
        if(W->n<ef || d<hp_top(W).d){ if(W->n<ef) hp_push(W,d,nb); else hp_replace_top(W,d,nb); } }
    while(C->n){
        He c=hp_top(C); hp_pop(C);
        if(c.d>sl_bound(W,ef,k1,gs2)){ if(rec) hp_push(C,c.d,c.id); break; }
        if(layer==0 && C->n){ const char *nx=(const char*)g_l0(v,hp_top(C).id); for(size_t o=0;o<l0b;o+=64) __builtin_prefetch(nx+o); }
        uint32_t *lk=g_links(v,c.id,layer);
        uint32_t cnt=__atomic_load_n(&lk[0], __ATOMIC_ACQUIRE);
        uint32_t cand[256]; int nc=0;
        for(uint32_t e=1;e<=cnt && nc<256;e++){
            uint32_t nb=KV_LK_GET(&lk[e]);
            if(nb>=v->gN) continue;                  /* guard a torn read */
            if(visited(s,nb)) continue;
            const int8_t *r=vrow(v,nb);
            for(int o=0;o<dim;o+=64) __builtin_prefetch(r+o);
            __builtin_prefetch(r+dim-1);
            cand[nc++]=nb;
        }
        float bound=sl_bound(W,ef,k1,gs2);              /* recomputed only when W changes */
        for(int i=0;i<nc;i++){
            uint32_t nb=cand[i];
            float d=vdist(v,q,vrow(v,nb));
            if(rec) kv_jput(&s->jl,&s->jn,&s->jcap,d,nb);
            if(d<bound){                                 /* within the bound: explore from it ... */
                hp_push(C,d,nb);
                if(W->n<ef || d<hp_top(W).d){ if(W->n<ef) hp_push(W,d,nb); else hp_replace_top(W,d,nb); bound=sl_bound(W,ef,k1,gs2); }   /* ... and keep it if among the ef best */
            } else if(rec) kv_jput(&s->jr,&s->jrn,&s->jrcap,d,nb);
        }
    }
}
static void search_layer(KciVec *v, const int8_t *q, uint32_t ep, int ef, int layer, Scr *s){ sl_go(v,q,ep,ef,layer,s,0,0); }

static int select_neighbors(KciVec *v, const int8_t *q, Heap *W, int M, uint32_t *out){
    int m=W->n; He *cand=malloc(sizeof(He)*m); float *cn=malloc(sizeof(float)*(m+1)), on[512];
    const float nq=(float)sdot(v,q,q);
    for(int i=0;i<m;i++){ cand[i]=W->a[i]; const int8_t *re=vrow(v,cand[i].id); cn[i]=(float)sdot(v,re,re); cand[i].d=nq+cn[i]+2.0f*cand[i].d; }
    for(int i=0;i<m;i++){ int mi=i; for(int j=i+1;j<m;j++) if(cand[j].d<cand[mi].d) mi=j;
        He t=cand[i];cand[i]=cand[mi];cand[mi]=t; float tn=cn[i];cn[i]=cn[mi];cn[mi]=tn; }
    int no=0, same=0, cap=M/2; size_t rb=(size_t)v->dim;
    for(int i=0;i<m&&no<M;i++){ uint32_t e=cand[i].id; int good=1; const int8_t *re=vrow(v,e);
        for(int j=0;j<no;j++){ const int8_t *ro=vrow(v,out[j]); if(memcmp(re,ro,rb)==0 || cn[i]+on[j]+2.0f*vdist(v,re,ro)<cand[i].d){ good=0; break; } }
        if(good){ on[no]=cn[i]; out[no++]=e; } }
    free(cn);
    for(int i=0;i<m&&no<M;i++){ uint32_t e=cand[i].id; int dup=0, idn=0; const int8_t *re=vrow(v,e);
        for(int j=0;j<no;j++){ if(out[j]==e){dup=1;break;} if(!idn && memcmp(re,vrow(v,out[j]),rb)==0) idn=1; }
        if(dup || (idn && same>=cap)) continue;
        same+=idn; out[no++]=e; }
    free(cand); return no;
}

static inline void publish(uint32_t *lk, const uint32_t *nbs, int n){
    for(int i=0;i<n;i++) KV_LK_SET(&lk[i+1], nbs[i]);
    __atomic_store_n(&lk[0], (uint32_t)n, __ATOMIC_RELEASE);
}

static void connect(KciVec *v, uint32_t cur, uint32_t *nbs, int n, int layer){
    int Mx = layer==0? v->M0 : v->M;
    nlock(v,cur);
    uint32_t *cl=g_links(v,cur,layer); uint32_t have=cl[0];
    if(have==0){
        publish(cl, nbs, n);
    } else {                                   /* concurrent back-links present → merge, don't clobber */
        Heap W; hp_init(&W, have+n+4, 1);
        for(uint32_t e=1;e<=have;e++) hp_push(&W, vdist(v,vrow(v,cur),vrow(v,cl[e])), cl[e]);
        for(int k=0;k<n;k++){
            int dup=0; for(uint32_t e=1;e<=have;e++) if(cl[e]==nbs[k]){ dup=1; break; }
            if(!dup) hp_push(&W, vdist(v,vrow(v,cur),vrow(v,nbs[k])), nbs[k]);
        }
        uint32_t sel[512]; int ns=select_neighbors(v,vrow(v,cur),&W,Mx,sel);
        publish(cl, sel, ns);
        free(W.a);
    }
    nunlock(v,cur);
    for(int i=0;i<n;i++){
        uint32_t nb=nbs[i];
        nlock(v,nb);
        uint32_t *nl=g_links(v,nb,layer); uint32_t cc=nl[0];
        int has=0; for(uint32_t e=1;e<=cc;e++) if(nl[e]==cur){has=1;break;}
        if(!has){
            if(cc<(uint32_t)Mx){ KV_LK_SET(&nl[cc+1], cur); __atomic_store_n(&nl[0], cc+1, __ATOMIC_RELEASE); }
            else {
                Heap W; hp_init(&W,cc+2,1);
                for(uint32_t e=1;e<=cc;e++) hp_push(&W, vdist(v,vrow(v,nb),vrow(v,nl[e])), nl[e]);
                hp_push(&W, vdist(v,vrow(v,nb),vrow(v,cur)), cur);
                uint32_t sel[512]; int ns=select_neighbors(v,vrow(v,nb),&W,Mx,sel);
                publish(nl, sel, ns);
                free(W.a);
            }
        }
        nunlock(v,nb);
    }
}

static void insert_node(KciVec *v, uint32_t i, Scr *s){
    const int8_t *q=vrow(v,i);
    pthread_mutex_lock(&v->epmtx);
    uint32_t ep=v->ep; int L=v->maxlevel;
    pthread_mutex_unlock(&v->epmtx);
    int lvl=v->level[i];
    for(int l=L;l>lvl;l--){ search_layer(v,q,ep,1,l,s); ep=hp_top(&s->W).id; }
    int top=lvl<L?lvl:L;
    uint32_t stride=(uint32_t)(v->M0>v->M?v->M0:v->M);
    uint32_t *sel=malloc((size_t)(top+1)*stride*sizeof(uint32_t));   /* NULL: connect as we go */
    int nsel[256];
    for(int l=top;l>=0;l--){
        search_layer(v,q,ep,v->efc,l,s);
        int Mx=l==0?v->M0:v->M;
        if(sel) nsel[l]=select_neighbors(v,q,&s->W,Mx,sel+(size_t)l*stride);
        else { uint32_t one[512]; int ns=select_neighbors(v,q,&s->W,Mx,one); connect(v,i,one,ns,l); }
        { const He *wa=s->W.a; int bi=0; for(int z=1;z<s->W.n;z++) if(wa[z].d<wa[bi].d) bi=z; if(s->W.n>0) ep=wa[bi].id; }
    }
    if(sel){ for(int l=0;l<=top;l++) connect(v,i,sel+(size_t)l*stride,nsel[l],l); free(sel); }
    if(lvl>L){
        pthread_mutex_lock(&v->epmtx);
        if(lvl>v->maxlevel){ v->maxlevel=lvl; v->ep=i; }
        pthread_mutex_unlock(&v->epmtx);
    }
}

static uint32_t kv_build_step(uint32_t N){
    if(N<3) return 1;
    uint32_t st=(uint32_t)((double)N*0.6180339887);
    for(;;st++){ uint32_t x=N, y=st%N; while(y){ uint32_t r=x%y; x=y; y=r; } if(x==1) return st%N; }
}
typedef struct { KciVec *v; } BuildArg;
static void* build_worker(void *arg){
    KciVec *v=((BuildArg*)arg)->v;
    Scr s; scr_init(&s, v->gN, v->efc+16);
    for(;;){
        uint32_t i=__atomic_fetch_add(&v->bnext,1,__ATOMIC_RELAXED);
        if(i>=v->gN) break;
        if(i==0) continue;            /* node 0 seeds the graph as initial ep */
        i=(uint32_t)(((uint64_t)i*v->bstep)%v->gN);
        insert_node(v,i,&s);
    }
    scr_free(&s);
    return NULL;
}

/* mark (seen=1) every node reachable on layer 0 from `from`, using queue q;
 * returns how many were newly marked. par[x] = the node x was first reached from. */
static uint32_t reach_mark(KciVec *v, uint32_t from, uint8_t *seen, uint32_t *q, uint32_t *par){
    if(seen[from]) return 0;
    uint32_t h=0,t=0; q[t++]=from; seen[from]=1;
    while(h<t){ uint32_t c=q[h++], *lk=g_l0(v,c);
        for(uint32_t e=1;e<=lk[0];e++) if(!seen[lk[e]]){ seen[lk[e]]=1; par[lk[e]]=c; q[t++]=lk[e]; } }
    return t;
}
static uint32_t repair_reach(KciVec *v){
    uint32_t n=v->gN; if(n<2) return 0;
    uint8_t *seen=malloc(n); uint32_t *q=malloc((size_t)n*sizeof(uint32_t)), *par=malloc((size_t)n*sizeof(uint32_t));
    if(!seen||!q||!par){ free(seen); free(q); free(par); return n; }
    Scr s; scr_init(&s, n, v->efc+16);
    uint32_t left=0, recent[16]; unsigned nrec=0;
    for(int round=0; round<8; round++){
        memset(seen,0,n); par[v->ep]=UINT32_MAX;
        left = n - reach_mark(v, v->ep, seen, q, par);
        if(left==0 || round==7) break;
        for(uint32_t u=0;u<n && left;u++){
            if(seen[u]) continue;
            const int8_t *x=vrow(v,u); uint32_t ep=v->ep;
            for(int l=v->maxlevel;l>0;l--){ search_layer(v,x,ep,1,l,&s); ep=hp_top(&s.W).id; }
            search_layer(v,x,ep,v->efc,0,&s);
            uint32_t best=UINT32_MAX, any=UINT32_MAX; float bd=0, ad=0;
            for(int pass=0; pass<2 && any==UINT32_MAX; pass++){
                if(pass) search_layer(v,x,v->ep,v->efc,0,&s);
                for(int i=0;i<s.W.n;i++){ He c=s.W.a[i];
                    if(c.id==u || !seen[c.id]) continue;
                    if(any==UINT32_MAX || c.d<ad){ any=c.id; ad=c.d; }
                    if(best!=UINT32_MAX && c.d>=bd) continue;
                    uint32_t *ck=g_l0(v,c.id); int ok = ck[0]<(uint32_t)v->M0;
                    for(uint32_t e=1;e<=ck[0] && !ok;e++) ok = par[ck[e]]!=c.id;
                    if(ok){ best=c.id; bd=c.d; } } }
            for(unsigned r=0; best==UINT32_MAX && r<(nrec<16?nrec:16); r++){ uint32_t c=recent[r];
                if(c==u || !seen[c]) continue;
                uint32_t *ck=g_l0(v,c); int ok = ck[0]<(uint32_t)v->M0;
                for(uint32_t e=1;e<=ck[0] && !ok;e++) ok = par[ck[e]]!=c;
                if(!ok) continue;
                float d=vdist(v,x,vrow(v,c));
                for(unsigned r2=r+1; r2<(nrec<16?nrec:16); r2++){ uint32_t c2=recent[r2]; if(c2==u || !seen[c2]) continue;
                    uint32_t *k2=g_l0(v,c2); int ok2 = k2[0]<(uint32_t)v->M0;
                    for(uint32_t e=1;e<=k2[0] && !ok2;e++) ok2 = par[k2[e]]!=c2;
                    if(ok2){ float d2=vdist(v,x,vrow(v,c2)); if(d2<d){ d=d2; c=c2; } } }
                best=c; }
            int safe = best!=UINT32_MAX;
            if(!safe) best=any;
            if(best==UINT32_MAX) continue;
            uint32_t *lk=g_l0(v,best);
            if(lk[0]<(uint32_t)v->M0){ lk[lk[0]+1]=u; lk[0]++; }
            else { uint32_t farthest=0; float fd=0;
                for(uint32_t e=1;e<=lk[0];e++){ if(safe && par[lk[e]]==best) continue;
                    float d=vdist(v,vrow(v,best),vrow(v,lk[e])); if(!farthest || d>fd){ fd=d; farthest=e; } }
                lk[farthest]=u; }
            par[u]=best; recent[nrec++ & 15]=u;
            left -= reach_mark(v, u, seen, q, par);         /* u and all it reaches */
        }
        /* next round re-counts: a replaced edge may have cut another node off */
    }
    scr_free(&s); free(seen); free(q); free(par);
    return left;
}

static void kv_permute_rows(void *rows, size_t row, const uint32_t *order, uint32_t n, uint8_t *done, void *spare){
    char *b=rows;
    for(uint32_t s=0;s<n;s++){ if(done[s]) continue;
        if(order[s]==s){ done[s]=1; continue; }
        memcpy(spare, b+(size_t)s*row, row);
        uint32_t i=s;
        for(;;){ uint32_t o=order[i]; done[i]=1;
            if(o==s){ memcpy(b+(size_t)i*row, spare, row); break; }
            memcpy(b+(size_t)i*row, b+(size_t)o*row, row); i=o; } }
}
static int reorder_bfs(KciVec *v){
    uint32_t n=v->gN;
    if(n<2 || v->count!=n || !v->built || v->vf_mmap) return -1;
    uint32_t *order=malloc((size_t)n*4), *pos=malloc((size_t)n*4); uint8_t *seen=calloc(n,1);
    void *spare=malloc((size_t)v->dim*sizeof(float));
    uint64_t *nid=malloc((size_t)v->cap*sizeof(uint64_t));
    uint8_t *nlv=malloc(v->gcap), *ndd=malloc(v->gcap);
    uint32_t *nl0=malloc((size_t)v->gcap*(v->M0+1)*sizeof(uint32_t));
    uint32_t **nlu=calloc(v->gcap,sizeof(uint32_t*));
    if(!order||!pos||!seen||!spare||!nid||!nlv||!ndd||!nl0||!nlu){
        free(order);free(pos);free(seen);free(spare);free(nid);free(nlv);free(ndd);free(nl0);free(nlu); return -1; }
    uint32_t h=0,t=0; order[t++]=v->ep; seen[v->ep]=1;
    while(h<t){ uint32_t *lk=g_l0(v,order[h++]);
        for(uint32_t e=1;e<=lk[0];e++){ uint32_t nb=lk[e]; if(nb<n && !seen[nb]){ seen[nb]=1; order[t++]=nb; } } }
    for(uint32_t i=0;i<n;i++) if(!seen[i]) order[t++]=i;   /* unreachable (should be none) */
    for(uint32_t i=0;i<n;i++) pos[order[i]]=i;
    memset(nl0+(size_t)n*(v->M0+1),0,(size_t)(v->gcap-n)*(v->M0+1)*sizeof(uint32_t));   /* room for inserts */
    memset(nlv+n,0,v->gcap-n); memset(ndd+n,0,v->gcap-n);
    size_t D=(size_t)v->dim;
    memset(seen,0,n); kv_permute_rows(v->vq, D, order, n, seen, spare);
    if(v->vf){ memset(seen,0,n); kv_permute_rows(v->vf, D*sizeof(float), order, n, seen, spare); }
    kv_wipe(spare, D*sizeof(float)); free(spare);
    for(uint32_t i=0;i<n;i++){ uint32_t o=order[i];
        nid[i]=v->vid[o]; nlv[i]=v->level[o]; ndd[i]=v->dead[o]; nlu[i]=v->lu[o];
        const uint32_t *src=g_l0(v,o); uint32_t *dst=nl0+(size_t)i*(v->M0+1);
        dst[0]=src[0]; for(uint32_t e=1;e<=src[0];e++) dst[e]=pos[src[e]];
        for(int l=1;l<=nlv[i];l++){ uint32_t *u=nlu[i]+(size_t)(l-1)*(v->M+1);
            for(uint32_t e=1;e<=u[0];e++) u[e]=pos[u[e]]; }
    }
    free(v->vid); v->vid=nid;
    kv_wipe(v->level, v->gcap); free(v->level); v->level=nlv; kv_wipe(v->dead, v->gcap); free(v->dead); v->dead=ndd;
    kv_wipe(v->l0, (size_t)v->gcap*(v->M0+1)*sizeof(uint32_t)); free(v->l0); v->l0=nl0;
    kv_wipe(v->lu, (size_t)v->gcap*sizeof(uint32_t*)); free(v->lu); v->lu=nlu;
    v->ep=pos[v->ep];
    h_rebuild(v, v->hbits);
    free(order); free(pos); free(seen);
    return 0;
}

static int kv_graph_ok(const KciVec *v, uint32_t n, uint32_t ep, uint32_t ml){
    if(n==0 || ep>=n || ml>255 || !v->level || (!v->l0 && !v->so) || !v->lu || v->level[ep]<ml) return 0;      /* search-only: no layer 0; the walk bounds the ids of the blocks itself */
    const uint32_t M=(uint32_t)v->M, M0=(uint32_t)v->M0;
    for(uint32_t i=0;i<n;i++){
        if(v->l0){ const uint32_t *r=v->l0+(size_t)i*(M0+1);
            if(r[0]>M0) return 0;
            for(uint32_t j=0;j<r[0];j++) if(r[1+j]>=n) return 0; }
        const uint32_t lvl=v->level[i];
        if(lvl && !v->lu[i]) return 0;
        for(uint32_t l=0;l<lvl;l++){ const uint32_t *u=v->lu[i]+(size_t)l*(M+1);
            if(u[0]>M) return 0;
            for(uint32_t j=0;j<u[0];j++) if(u[1+j]>=n || v->level[u[1+j]]<l+1) return 0; }
    }
    return 1;
}
/* ── public: lifecycle / add ────────────────────────────────────────────── */
struct KvSh { int D, cd, low; int16_t *R16; int8_t *R8; float *ri; const int8_t *p8; };
#define KV_SH_U 32000.0f
static inline size_t kv_pk4(int n){ return (size_t)(n+1)/2; }
static inline size_t kv_pk2(int n){ return (size_t)(n+3)/4; }
static inline size_t kv_sh_rb(const struct KvSh *h){ const int r=h->D-h->cd; return (h->low==4 ? kv_pk4(h->cd) : kv_pk2(h->cd))+kv_pk4(r)+kv_pk2(r)+sizeof(float); }
static void kv_sh_free(struct KvSh *h){ if(!h) return; if(h->R16) kv_wipe(h->R16, (size_t)h->cd*h->D*sizeof(int16_t)); if(h->R8) kv_wipe(h->R8, (size_t)(h->D-h->cd)*h->D); free(h->R16); free(h->R8); free(h->ri); free(h); }
/* bytes of one row of vh: halves, or (vhb) dim codes and the row's scale */
#define KV_VH_RB(v) ((v)->sh ? kv_sh_rb((v)->sh) : (v)->vhb ? (size_t)(v)->dim+sizeof(float) : (size_t)(v)->dim*sizeof(uint16_t))
static int kv_vhb_ok(const KciVec *v){ for(int d=0;d<2*v->dim;d++) if(!isfinite(v->vhb[d]) || (d>=v->dim && !(v->vhb[d]>0))) return 0; return 1; }
static void kv_vh_free(KciVec *v){ if(v->vh){ kv_vfree(v, v->vh, (size_t)v->vhn*KV_VH_RB(v)); v->vh=NULL; v->vhn=0; }
    if(v->vhb){ kv_wipe(v->vhb, 2*(size_t)v->dim*sizeof(float)); free(v->vhb); v->vhb=NULL; }
    kv_sh_free(v->sh); v->sh=NULL; }
static inline double kv_level_u(uint32_t i){
    uint64_t z=((uint64_t)i+42)*0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; z^=z>>31;
    return ((double)(z>>11)+1.0)/9007199254740994.0;
}
static void kv_sure_drop(KciVec *v);
static void kv_sure_add(KciVec *v, uint32_t i);
static void graph_free(KciVec *v){
    kv_sure_drop(v);
    kv_vh_free(v);
    v->rowgen++; kv_ql_free(v->ql); v->ql=NULL;
    free(v->jg); v->jg=NULL;
    kv_vt_free(v->vt); v->vt=NULL;
    kv_qg_free(v->qg); v->qg=NULL;
    if(v->lu){ for(uint32_t i=0;i<v->gN;i++) if(v->lu[i]){
                   kv_wipe(v->lu[i], (size_t)(v->level? v->level[i] : 0)*(v->M+1)*sizeof(uint32_t)); free(v->lu[i]); }
               kv_wipe(v->lu, (size_t)v->gcap*sizeof(uint32_t*)); free(v->lu); v->lu=NULL; }
    kv_wipe(v->level, v->gcap); free(v->level); v->level=NULL;
    kv_wipe(v->l0, (size_t)v->gcap*(v->M0+1)*sizeof(uint32_t)); free(v->l0); v->l0=NULL;
    kv_wipe(v->lock, v->gcap); free(v->lock); v->lock=NULL;
    kv_wipe(v->dead, v->gcap); free(v->dead); v->dead=NULL; v->ndead=0;
    free(v->hkey); v->hkey=NULL; free(v->hval); v->hval=NULL; v->hbits=0;
    v->built=0; v->gN=0; v->gcap=0; v->flatn=0;
}

KciVec *kci_vec_new(int dim, int M, int efc){
    if (dim <= 0) return NULL;   /* any dim: the SDOT kernels handle the remainder with a scalar tail */
    if (M <= 0) M = 16;
    if (efc <= 0) efc = 200;
    if (M < 4) M = 4; if (M > 64) M = 64;
    if (efc < M) efc = M;
    KciVec *v = calloc(1, sizeof(KciVec));
    if (!v) return NULL;
    v->dim=dim; v->M=M; v->M0=2*M; v->efc=efc; v->mL=1.0/log((double)M);
    v->building=1;
    pthread_mutex_init(&v->epmtx, NULL);
    return v;
}
#ifndef KCI_VEC_NO_L2
KciVec *kci_vec_new_l2(int dim, int M, int efc, float max_norm){
    if(dim<=0 || dim>(1<<24) || !(max_norm>=0) || isinf(max_norm)) return NULL;
    KciVec *v=kci_vec_new(dim+2, M, efc);
    if(!v) return NULL;
    v->l2=1; v->udim=dim; v->l2s = max_norm>0 ? 1.0f/max_norm : 0.0f;
    return v;
}
int kci_vec_is_l2(const KciVec *v){ return v && v->l2==1; }
KciVec *kci_vec_new_ip(int dim, int M, int efc, float max_norm){
    if(dim<=0 || dim>(1<<24) || !(max_norm>=0) || isinf(max_norm)) return NULL;
    KciVec *v=kci_vec_new(dim+1, M, efc);
    if(!v) return NULL;
    v->l2=2; v->udim=dim; v->ipmax=max_norm; v->l2s=0.0f;   /* the scale comes from the centred rows (kv_l2_fin) */
    return v;
}
#endif
int kci_vec_set_ip_centre(KciVec *v, int on){ if(!v || v->l2!=2 || v->l2fin) return -1; v->ipc = on!=0; return 0; }
int kci_vec_metric(const KciVec *v){ return v ? v->l2 : -1; }

/* release the float store, whether malloc'd or mmap-backed */
static void vf_free(KciVec *v){
    if(v->vf_mmap){
#ifndef _WIN32
        if(v->vf) munmap(v->vf, v->vf_maplen);
        if(v->vf_fd>=0) close(v->vf_fd);
#else
        if(v->vf) munmap(v->vf, v->vf_maplen);
        if(v->vf_fd>=0) close(v->vf_fd);
#endif
        v->vf_mmap=0; v->vf_maplen=0; v->vf_fd=-1;
    } else {
        kv_rawfree(v, v->vf);
    }
    v->vf=NULL;
}

void kci_vec_free(KciVec *v){
    if(!v) return;
    kv_sure_drop(v);
    free(v->ipl); v->ipl=NULL;
    if(v->img){
        kv_ivf_free(v->ivf); kv_qg_free(v->qg); kv_ql_free(v->ql); kv_vt_free(v->vt); free(v->ipm); free(v->jg); free(v->vhb);
        free(v->lu); free(v->lock);
        free(v->hkey); free(v->hval);
        if(v->img_mmap) munmap((void*)v->img, v->imglen);
        pthread_mutex_destroy(&v->epmtx);
        free(v); return; }
    kv_tw_free(v->tw); v->tw=NULL;
    graph_free(v);
    kv_ivf_free(v->ivf);
    kv_vfree(v, v->vq, (size_t)v->cap * v->dim); v->vq = NULL;
    if(v->vf && !v->vf_mmap && !kv_is_mm(v, v->vf)){ kv_wipe(v->vf, (size_t)v->cap * v->dim * sizeof(float)); if(v->protect) kv_unlock_region(v->vf, (size_t)v->cap * v->dim * sizeof(float)); }
    vf_free(v); free(v->vid);
    if(v->ipm){ kv_wipe(v->ipm, (size_t)v->udim*sizeof(float)); free(v->ipm); }
    if(v->ffree) v->ffree(v->fctx);
    pthread_mutex_destroy(&v->epmtx);
    free(v);
}

/* Move the retained float store to a disk file and mmap it read-only, so the
 * resident set stays int8 (codes + graph) and only the float rows actually touched
 * by re-rank fault in. Call once after build (with kci_vec_keep_float). The float
 * store then becomes read-only: no insert/compact afterwards. Returns 0 on success. */
int kci_vec_float_mmap(KciVec *v, const char *path){
    if(!v || !v->built || !v->keepf || !v->vf || v->vf_mmap || KV_RO(v)) return -1;
    size_t n = (size_t)v->count * v->dim * sizeof(float);
    FILE *f=kv_fopen(path,"wb"); if(!f) return -1;
    if(fwrite(v->vf,1,n,f)!=n){ fclose(f); kv_remove(path); return -1; }
    fclose(f);
    int fd=kv_open_rd(path); if(fd<0) return -1;
    void *m=mmap(NULL, n, PROT_READ, MAP_SHARED, fd, 0);
    if(!m || m==(void*)-1){ close(fd); return -1; }
    kv_rawfree(v, v->vf);
    v->vf=(float*)m; v->vf_mmap=1; v->vf_maplen=n; v->vf_fd=fd;
    return 0;
}

int kci_vec_set_params(KciVec *v, int M, int efc){
    if(!v) return -1;
    if(M>0){ if(M<4)M=4; if(M>64)M=64; v->M=M; v->M0=2*M; v->mL=1.0/log((double)M); }
    if(efc>0) v->efc=efc;
    if(v->efc<v->M) v->efc=v->M;
    return 0;
}

int kci_vec_reserve(KciVec *v, uint32_t need){
    if(!v || KV_RO(v)) return -1;
    if(need <= v->cap) return 0;
    if(need > (1u<<31)) return -1;
    uint32_t nc = v->cap ? v->cap : 1024;
    while(nc < need) nc *= 2;
    int wantf = (v->building || v->keepf) && !v->vf_mmap && !v->ffn;
    size_t nq_b = (size_t)nc * v->dim, nf_b = nq_b * sizeof(float);
    /* the large buffers grow in place (kv_mm_grow), the others as before */
    const int mmq = KV_GROW_INPLACE && !v->protect && (v->vq_mml || nq_b >= KV_MM_MIN);
    const int mmf = KV_GROW_INPLACE && wantf && !v->protect && (v->vf_mml || nf_b >= KV_MM_MIN);
    int8_t   *nq = mmq ? NULL : kv_valloc(v, nq_b);
    uint64_t *ni = malloc((size_t)nc * sizeof(uint64_t));
    float    *nf = wantf && !mmf ? kv_valloc(v, nf_b) : NULL;
    if((!mmq && !nq) || !ni || (wantf && !mmf && !nf)){ free(nq); free(ni); free(nf); return -1; }   /* old buffers untouched */
    size_t oq_b = (size_t)v->cap * v->dim;
#if KV_GROW_INPLACE
    /* the codes hold nothing until the index is built */
    if((mmf && kv_mm_grow(v, (void **)&v->vf, &v->vf_mml, oq_b * sizeof(float), (size_t)v->count * v->dim * sizeof(float), nf_b) != 0)
     || (mmq && kv_mm_grow(v, (void **)&v->vq, &v->vq_mml, oq_b, v->built ? (size_t)v->count * v->dim : 0, nq_b) != 0)){
        free(nq); free(ni); free(nf); return -1; }   /* a buffer that already grew stays larger; cap and the rest as they were */
#endif
    if(!mmq){ if(v->vq){ memcpy(nq, v->vq, (size_t)v->count * v->dim); kv_vfree(v, v->vq, oq_b); } v->vq = nq; }
    if(v->vid){ memcpy(ni, v->vid, (size_t)v->count * sizeof(uint64_t)); free(v->vid); }
    if(wantf && !mmf){
        if(v->vf){ memcpy(nf, v->vf, (size_t)v->count * v->dim * sizeof(float)); kv_vfree(v, v->vf, oq_b * sizeof(float)); }
        v->vf = nf;
        if(v->protect) kv_protect_region(nf, nf_b);
    }
    v->vid = ni;
    if(v->protect) kv_protect_region(v->vq, nq_b);
    v->cap = nc;
    return 0;
}


/* Retain the unit-norm float vectors after build to enable full-precision
 * re-ranking. Otherwise they are freed at build (pure SQ8 codes remain). */
int kci_vec_keep_float(KciVec *v, int on){
    if(!v || v->count>0 || KV_RO(v)) return -1;
    v->keepf = on?1:0;
    return 0;
}

#define KV_L2C(v) ((v)->l2==1 && (v)->ipm)
#define KV_HASMEAN(v) ((v)->l2==2 || KV_L2C(v))   /* the mean is written with the index */
#define KV_MEANBYTES(v) (KV_HASMEAN(v) ? (uint64_t)(v)->udim*sizeof(float) + (KV_L2C(v) ? 4*sizeof(float) : 0) : 0)   /* in an image: the mean, then (L2) the codes' transform */
static __thread int kv_sc8;
#ifndef KCI_VEC_NO_L2
static __thread double kv_ip_qm;
static int kv_l2_fits(const KciVec *v, const float *x){
    if(!v->l2) return 1;
    if(v->l2==2){ double n2=0;
        if(!v->l2fin){ if(!(v->ipmax>0)) return 1;
            for(int d=0;d<v->udim;d++) n2+=(double)x[d]*x[d];
            return n2 <= (double)v->ipmax*v->ipmax*(1.0+1e-5); }
        for(int d=0;d<v->udim;d++){ double t=((double)x[d]-v->ipm[d])*v->l2s; n2+=t*t; }
        return n2 <= 1.0+1e-5; }
    if(!v->l2fin && v->l2s<=0) return 1;
    const float *mm = v->l2fin ? v->ipm : NULL;
    double s=v->l2s, n2=0; for(int d=0;d<v->udim;d++){ double t=((double)x[d]-(mm?mm[d]:0.0f))*s; n2+=t*t; }
    if(!(n2 <= 1.0+1e-5)) return 0;
    if(!v->l2fin || v->l2==2) return 1;
    double e=fabs(-n2/2 - v->l2ab);
    if(e <= v->l2me*(1.0+1e-4) + 1e-7) return 1;
    double le=(double)v->l2lam*e;
    return (double)v->l2M2 - n2 - le*le >= 0.0;
}
static KV_ONE_BODY void kv_l2_row(const KciVec *v, const float *x, float *out){   /* out must not alias x */
    int D=v->udim; double s=v->l2s, n2=0;
    const float *mm = v->l2==1 ? v->ipm : NULL;
    for(int d=0;d<D;d++){ double t=((double)x[d]-(mm?mm[d]:0.0f))*s; n2+=t*t; }
    if(v->l2==2){ double m2=0;
        for(int d=0;d<D;d++){ double t=((double)x[d]-v->ipm[d])*s; out[d]=(float)t; m2+=t*t; }
        out[D]=(float)sqrt(m2<1.0 ? 1.0-m2 : 0.0); return; }
    double e=v->l2lam*(-n2/2 - v->l2ab), b2=v->l2M2-n2-e*e, inv=1.0/sqrt(v->l2M2);
    for(int d=0;d<D;d++) out[d]=(float)(((double)x[d]-(mm?mm[d]:0.0f))*s*inv);
    out[D]=(float)(e*inv); out[D+1]=(float)(sqrt(b2>0?b2:0)*inv);
}
/* the query in the engine's space (out: udim+2 floats); returns |q|^2 for kv_l2_scores */
static KV_ONE_BODY double kv_l2_query(const KciVec *v, const float *q, float *out){
    int D=v->udim; double n2=0;
    if(v->l2==2){ double qm=0;
        for(int d=0;d<D;d++){ n2+=(double)q[d]*q[d]; qm+=(double)q[d]*v->ipm[d]; out[d]=q[d]; }
        out[D]=0.0f; kv_ip_qm=qm; return n2; }
    if(v->ipm){ for(int d=0;d<D;d++){ double t=(double)q[d]-v->ipm[d]; n2+=t*t; out[d]=(float)(t*v->l2s); } }
    else for(int d=0;d<D;d++){ n2+=(double)q[d]*q[d]; out[d]=q[d]*v->l2s; }
    out[D]=(float)(1.0/v->l2lam); out[D+1]=0.0f;
    return n2;
}
/* cosine scores of the transformed query → squared L2 distances (smallest first, the order is kept) */
static KV_ONE_BODY void kv_l2_scores(const KciVec *v, int n, float *sc, double qn2){
    if(!sc || n<=0) return;
    if(v->l2==2){ double f=sqrt(qn2)/v->l2s, qm=kv_ip_qm; for(int i=0;i<n;i++) sc[i]=(float)(sc[i]*f + qm); return; }
    const int c8 = KV_CL(v) && (kv_sc8 || (!v->vf && !v->vh && !v->ffn)); kv_sc8=0;
    if(c8){ double s=(double)v->l2s/(double)v->clr, lam=v->cllam, f=sqrt(qn2*s*s+1.0/(lam*lam))*sqrt((double)v->clM2);
        for(int i=0;i<n;i++){ double h=(sc[i]*f + v->clab)/(s*s); double d=qn2-2.0*h; sc[i]=(float)(d>0?d:0); }
        return; }
    double s=v->l2s, lam=v->l2lam, f=sqrt(qn2*s*s+1.0/(lam*lam))*sqrt(v->l2M2);
    for(int i=0;i<n;i++){ double h=(sc[i]*f + v->l2ab)/(s*s); double d=qn2-2.0*h; sc[i]=(float)(d>0?d:0); }
}
/* fix the transform from the rows added so far and turn them into the engine's unit vectors (once) */
static int cmpf(const void *a, const void *b);
static int kv_l2_fin(KciVec *v){
    if(!v->l2 || v->l2fin) return 0;
    if(!v->vf) return -1;
    int D=v->udim; uint32_t N=v->count;
    if(v->l2==2){
        float *tp=malloc((size_t)D*sizeof(float)); double *acc=calloc((size_t)D,sizeof(double));
        free(v->ipm); v->ipm=calloc((size_t)D,sizeof(float));
        if(!tp || !acc || !v->ipm){ free(tp); free(acc); return -1; }
        if(v->ipc) for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; for(int d=0;d<D;d++) acc[d]+=r[d]; }
        double mn2=0, mx=0;
        for(int d=0;d<D;d++){ v->ipm[d] = (N && v->ipc) ? (float)(acc[d]/N) : 0.0f; mn2+=(double)v->ipm[d]*v->ipm[d]; }
        for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; double n2=0;
            for(int d=0;d<D;d++){ double t=(double)r[d]-v->ipm[d]; n2+=t*t; }
            if(n2>mx) mx=n2; }
        if(v->ipmax>0){ double b=(double)v->ipmax+sqrt(mn2); if(b*b>mx) mx=b*b; }
        v->l2s = mx>0 ? (float)(1.0/(sqrt(mx)*(1.0+1e-6))) : 1.0f;
        v->l2lam=1.0f; v->l2ab=0.0f; v->l2M2=1.0f; v->l2me=1.0f;
        for(uint32_t i=0;i<N;i++){ float *r=v->vf+(size_t)i*v->dim; memcpy(tp,r,(size_t)D*sizeof(float)); kv_l2_row(v,tp,r); }
        kv_wipe(tp,(size_t)D*sizeof(float)); free(tp); free(acc);
        v->l2fin=1;
        return 0; }
    if(v->l2s<=0){ double mx=0;
        if(N){ double *acc=calloc((size_t)D,sizeof(double)); free(v->ipm); v->ipm=malloc((size_t)D*sizeof(float));
            if(!acc || !v->ipm){ free(acc); free(v->ipm); v->ipm=NULL; return -1; }
            for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; for(int d=0;d<D;d++) acc[d]+=r[d]; }
            for(int d=0;d<D;d++) v->ipm[d]=(float)(acc[d]/N);
            free(acc); }
        for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; double n2=0;
            for(int d=0;d<D;d++){ double t=(double)r[d]-(v->ipm?v->ipm[d]:0.0f); n2+=t*t; }
            if(n2>mx) mx=n2; }
        v->l2s = mx>0 ? (float)(1.0/(sqrt(mx)*(1.0+1e-6))) : 1.0f; }
    double s=v->l2s, t2min=1e300, t2max=0, qs=0;
    for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; double n2=0;
        for(int d=0;d<D;d++){ double t=((double)r[d]-(v->ipm?v->ipm[d]:0.0f))*s; n2+=t*t; }
        if(n2<t2min) t2min=n2;
        if(n2>t2max) t2max=n2;
        qs+=sqrt(n2); }
    if(N==0){ t2min=t2max=0; }
    double amin=-t2max/2, amax=-t2min/2, m=(amax-amin)/2, me=2*m+0.005, Q = N ? qs/N : 1.0;
    if(me>0.25) me=0.25;
    if(Q<1e-3) Q=1e-3;
    double lam=1.0/sqrt(me*Q);
    v->l2ab=(float)((amin+amax)/2); v->l2me=(float)me; v->l2lam=(float)lam; v->l2M2=(float)(1.0+lam*lam*me*me);
    v->clr=0.0f;
    if(v->ipm && N>=1000){ float *nn=malloc((size_t)N*sizeof(float)); if(!nn) return -1;
        for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*v->dim; double n2=0;
            for(int d=0;d<D;d++){ double t=((double)r[d]-v->ipm[d])*s; n2+=t*t; }
            nn[i]=(float)sqrt(n2); }
        qsort(nn, N, sizeof(float), cmpf);
        const double rho=nn[(uint32_t)(0.97*(double)(N-1))], top=nn[N-1];
        if(rho>0 && top>1.25*rho){ double umin=1e300, usum=0;
            for(uint32_t i=0;i<N;i++){ double u=(nn[i]>rho ? rho : nn[i])/rho; if(u<umin) umin=u; usum+=u; }
            double cmin=-0.5, cmax=-umin*umin/2, cm=(cmax-cmin)/2, cme=2*cm+0.005, cQ=usum/N;
            if(cme>0.25) cme=0.25;
            if(cQ<1e-3) cQ=1e-3;
            double cl=1.0/sqrt(cme*cQ);
            v->clr=(float)rho; v->cllam=(float)cl; v->clab=(float)((cmin+cmax)/2); v->clM2=(float)(1.0+cl*cl*cme*cme); }
        free(nn); }
    float *tmp=malloc((size_t)D*sizeof(float)); if(!tmp) return -1;
    for(uint32_t i=0;i<N;i++){ float *r=v->vf+(size_t)i*v->dim; memcpy(tmp,r,(size_t)D*sizeof(float)); kv_l2_row(v,tmp,r); }
    kv_wipe(tmp,(size_t)D*sizeof(float)); free(tmp);
    v->l2fin=1;
    return 0;
}
#else
static int kv_l2_fits(const KciVec *v, const float *x){ (void)v; (void)x; return 1; }
static void kv_l2_row(const KciVec *v, const float *x, float *out){ (void)v; (void)x; (void)out; }
static double kv_l2_query(const KciVec *v, const float *q, float *out){ (void)v; (void)q; (void)out; return 0; }
static void kv_l2_scores(const KciVec *v, int n, float *sc, double qn2){ (void)v; (void)n; (void)sc; (void)qn2; }
static int kv_l2_fin(KciVec *v){ (void)v; return 0; }
#endif

/* store a unit-normalized copy of `src` at row `i` of v->vf (training buffer) */
static void store_float_norm_(KciVec *v, uint32_t i, const float *src);
static void store_float_norm(KciVec *v, uint32_t i, const float *src){
    if(v->sure || v->sures) kv_sure_drop(v);
    store_float_norm_(v, i, src);
}
static void store_float_norm_(KciVec *v, uint32_t i, const float *src){      /* the exact search's tables are the caller's matter */
    float *r = v->vf + (size_t)i*v->dim;
    if(v->l2){
        if(v->l2fin) kv_l2_row(v, src, r);
        else { memcpy(r, src, (size_t)v->udim*sizeof(float)); for(int d=v->udim; d<v->dim; d++) r[d]=0; }
        return; }
    l2norm(v->dim, src, r);
}

int64_t kci_vec_add_i8(KciVec *v, uint64_t id, const int8_t *vec){
    if(!v || v->l2) return -1;
    if(kci_vec_reserve(v, v->count+1) != 0) return -1;
    /* legacy symmetric int8 input → reconstruct float into the training buffer */
    float *dst = v->vf + (size_t)v->count*v->dim;
    kv_sure_drop(v);
    for(int d=0;d<v->dim;d++) dst[d]=(float)vec[d]/127.0f;
    v->vid[v->count] = id;
    if(v->built || v->flatn) graph_free(v);
    return ++v->count;
}

static int kv_finite_vec(const KciVec *v, const float *x){
    if(!x) return 0;
    int n = v->l2 ? v->udim : v->dim; float t=0;
    for(int d=0;d<n;d++) t += x[d]-x[d];          /* 0 for a finite x, NaN for NaN and for +-inf */
    return t==0.0f;
}
static int kv_rows_live_only(KciVec *v){
    const int tw = v->tw && v->tw->ntw > 0, dd = (v->built || KV_FLAT(v)) && v->dead && v->ndead > 0;
    if((!tw && !dd) || !v->vf || v->vf_mmap || v->ffn) return 0;
    uint64_t rows=0;
    for(uint32_t i=0;i<v->count;i++) if(!(dd && v->dead[i])){
        rows++; int64_t g = tw ? kv_tw_group(v, v->vid[i]) : -1; if(g>=0) rows += v->tw->n[g]; }
    if(rows > (1u<<31)) return -1;
    float    *nf = malloc((size_t)(rows ? rows : 1)*v->dim*sizeof(float));
    uint64_t *nid= malloc((size_t)(rows ? rows : 1)*sizeof(uint64_t));
    if(!nf||!nid){ free(nf); free(nid); return -1; }
    uint32_t j=0;
    for(uint32_t i=0;i<v->count;i++) if(!(dd && v->dead[i])){
        const float *r = v->vf+(size_t)i*v->dim;
        memcpy(nf+(size_t)j*v->dim, r, (size_t)v->dim*sizeof(float)); nid[j++]=v->vid[i];
        int64_t g = tw ? kv_tw_group(v, v->vid[i]) : -1;
        if(g>=0) for(uint32_t t=0;t<v->tw->n[g];t++){ memcpy(nf+(size_t)j*v->dim, r, (size_t)v->dim*sizeof(float)); nid[j++]=v->tw->ids[g][t]; } }
    v->rowgen++; kv_ql_free(v->ql); v->ql=NULL; kv_vt_free(v->vt); v->vt=NULL; free(v->jg); v->jg=NULL;
    graph_free(v);
    v->built=0; v->gcap=0;
    if(v->tw){ kv_tw_free(v->tw); v->tw=NULL; }
    kv_vfree(v, v->vq, (size_t)v->cap*v->dim); v->vq=NULL;
    kv_vfree(v, v->vf, (size_t)v->cap*v->dim*sizeof(float)); v->vf=NULL;
    vf_free(v); free(v->vid); v->vid=NULL;
    v->count=0; v->cap=0; v->building=1;
    if(kci_vec_reserve(v, j ? j : 1)!=0){ kv_wipe(nf, (size_t)j*v->dim*sizeof(float)); free(nf); free(nid); return -1; }
    /* the rows are already in the engine's space (L2 transformed, cosine unit): copied as they are */
    memcpy(v->vf, nf, (size_t)j*v->dim*sizeof(float));
    memcpy(v->vid, nid, (size_t)j*sizeof(uint64_t));
    v->count=j;
    kv_wipe(nf, (size_t)j*v->dim*sizeof(float)); free(nf); free(nid);
    return 0;
}

static int kv_keep_last_ids(KciVec *v){
    if(!v->dedup || !v->vf || v->vf_mmap || v->ffn || v->count<2) return 0;
    KvM64 m; memset(&m, 0, sizeof m);
    uint8_t *drop = calloc(v->count, 1); if(!drop) return -1;
    uint32_t n=0;
    for(uint32_t i=v->count; i-- > 0;){
        if(m64_get(&m, v->vid[i], NULL)){ drop[i]=1; n++; }
        else if(m64_put(&m, v->vid[i], 1)!=0){ m64_free(&m); free(drop); return -1; } }
    m64_free(&m);
    if(n){ uint32_t j=0; size_t rb=(size_t)v->dim*sizeof(float);
        for(uint32_t i=0;i<v->count;i++) if(!drop[i]){
            if(j!=i){ memcpy(v->vf+(size_t)j*v->dim, v->vf+(size_t)i*v->dim, rb); v->vid[j]=v->vid[i]; }
            j++; }
        kv_wipe(v->vf+(size_t)j*v->dim, (size_t)(v->count-j)*rb);
        v->count=j; }
    free(drop);
    return 0;
}

int64_t kci_vec_add(KciVec *v, uint64_t id, const float *vec){
    if(!v || !kv_finite_vec(v, vec)) return -1;
    if(!kv_l2_fits(v, vec)) return -1;
    if(kv_rows_live_only(v) != 0) return -1;
    if(kci_vec_reserve(v, v->count+1) != 0) return -1;
    store_float_norm(v, v->count, vec);   /* unit-norm float → training buffer */
    v->vid[v->count] = id;
    if(v->built || v->flatn) graph_free(v);
    return ++v->count;
}

typedef struct { KciVec *v; const float *x; uint8_t *bad; const uint32_t *pos; uint32_t base; size_t d; int store; } KvAddM;
static void kv_addm_run(void *a, size_t lo, size_t hi){ KvAddM *j=a;
    for(size_t i=lo;i<hi;i++){ const float *x=j->x+i*j->d;
        if(!j->store) j->bad[i] = !kv_finite_vec(j->v, x) || !kv_l2_fits(j->v, x);
        else if(!j->bad[i]) store_float_norm_(j->v, j->base+j->pos[i], x); } }
int64_t kci_vec_add_many(KciVec *v, const uint64_t *ids, const float *rows, size_t n, int threads, uint8_t *refused){
    if(!v || KV_RO(v) || (n && (!ids || !rows)) || n>((size_t)1<<30) || v->count+n>((size_t)1<<30)) return -1;
    if(n==0) return 0;
    uint8_t *bad=malloc(n); uint32_t *pos=malloc(n*sizeof(uint32_t)); int64_t rc=-1; uint32_t m=0;
    if(!bad || !pos) goto out;
    const int T = n<1024 ? 1 : threads;
    KvAddM j={ v, rows, bad, pos, 0, (size_t)(v->l2 ? v->udim : v->dim), 0 };
    kv_par(n, T, kv_addm_run, &j);
    for(size_t i=0;i<n;i++) if(!bad[i]) pos[i]=m++;
    if(m){
        if(kv_rows_live_only(v)!=0 || kci_vec_reserve(v, v->count+m)!=0 || !v->vf || v->vf_mmap) goto out;
        if(v->sure || v->sures) kv_sure_drop(v);
        j.base=v->count; j.store=1; kv_par(n, T, kv_addm_run, &j);
        for(size_t i=0;i<n;i++) if(!bad[i]) v->vid[j.base+pos[i]]=ids[i];
        if(v->built || v->flatn) graph_free(v);
        v->count+=m; }
    if(refused) memcpy(refused, bad, n);
    rc=m;
out:
    free(bad); free(pos); return rc;
}

/* global scalar-quantization training: a single scale gs = 127/max|x| over all
 * unit-norm training vectors, so codes use the full signed-int8 range. One scale
 * (not per-dim) is what lets the distance be a pure integer dot. */
static int cmpf(const void *a, const void *b){ float x=*(const float*)a,y=*(const float*)b; return x<y?-1:(x>y?1:0); }
static int sq_train(KciVec *v){
    kv_sure_drop(v);
    int dim=v->dim; uint32_t N=v->count;
    float *mx = malloc((size_t)N*sizeof(float));
    if(!mx) return -1;
    float *w = KV_CL(v) ? malloc((size_t)dim*sizeof(float)) : NULL;
    if(KV_CL(v) && !w){ free(mx); return -1; }
    for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*dim; float m=0.0f;
        if(w){ kv_cl_row(v, r, w); r=w; }
        for(int d=0;d<dim;d++){ float a=fabsf(r[d]); if(a>m)m=a; } mx[i]=m; }
    if(w){ kv_wipe(w,(size_t)dim*sizeof(float)); free(w); }
    qsort(mx, N, sizeof(float), cmpf);
    float p = mx[(uint32_t)(0.99*(double)(N-1))];
    free(mx);
    v->gs = (p>1e-12f) ? 127.0f/p : 127.0f;
    return 0;
}

/* ── fast build (kci_vec_build_fast) ────────────────────────────────────── */
#define KV_FAST_MIN 20000u      /* fewer rows: the ordinary build (it takes a second or two there) */
#define KV_FAST_C   512
#define KV_FAST_F0  4
#define KV_FAST_F1  3
#define KV_FAST_K   64
#define KV_FAST_LK  16          /* a leaf gives each of its rows at most this many */
typedef struct { float s; uint32_t id; } KfNb;                 /* larger s = closer */
typedef struct KvFast KvFast;
typedef void (*KfFn)(KvFast *f, uint32_t lo, uint32_t hi);
struct KvFast { KciVec *v; uint32_t N; int dim, T, F0, oom;
    KfNb *L; uint8_t *Ln; char *lk; int32_t *thr;                /* the candidate lists: N x KV_FAST_K, their lengths, a lock and the K-th best a row */
    int l0n; int8_t *l0LD; uint16_t *l0as; uint32_t *l0out; size_t *l0cnt;
    uint32_t *fw, *rv; uint16_t *fn; size_t *ro;               /* the picks (N x M0), their counts, the reverse lists */
    KfFn run; uint32_t n, chunk, next; };
static void *kf_m(KvFast *f, size_t n){ void *p=malloc(n?n:1); if(!p) __atomic_store_n(&f->oom,1,__ATOMIC_RELAXED); return p; }
static void *kf_z(KvFast *f, size_t n, size_t sz){ void *p=calloc(n?n:1,sz); if(!p) __atomic_store_n(&f->oom,1,__ATOMIC_RELAXED); return p; }
static void *kf_work(void *p){ KvFast *f=p;
    for(;;){ uint32_t a=__atomic_fetch_add(&f->next,f->chunk,__ATOMIC_RELAXED); if(a>=f->n) break;
        uint32_t e=f->n-a<f->chunk?f->n:a+f->chunk; f->run(f,a,e); }
    return NULL; }
/* run(lo, hi) over [0, n) in chunks handed out from one counter; a thread that does not start: the others take its share */
static void kf_par(KvFast *f, uint32_t n, uint32_t chunk, KfFn fn){
    f->run=fn; f->n=n; f->chunk=chunk?chunk:1; f->next=0; pthread_t th[64]; int ok[64];
    for(int t=1;t<f->T;t++) ok[t]=pthread_create(&th[t],NULL,kf_work,f)==0;
    kf_work(f); for(int t=1;t<f->T;t++) if(ok[t]) pthread_join(th[t],NULL); }
static inline uint64_t kf_rnd(uint64_t *s){ uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
/* put (id, s) into p's list if it is among the K best */
static inline void kf_upd(KvFast *f, uint32_t p, uint32_t id, float s){
    if(s<=(float)__atomic_load_n(&f->thr[p],__ATOMIC_RELAXED)) return;
    while(__atomic_test_and_set(&f->lk[p],__ATOMIC_ACQUIRE)){}
    KfNb *l=f->L+(size_t)p*KV_FAST_K; int n=f->Ln[p], mi=0;
    for(int i=0;i<n;i++){ if(l[i].id==id){ __atomic_clear(&f->lk[p],__ATOMIC_RELEASE); return; } if(l[i].s<l[mi].s) mi=i; }
    if(n<KV_FAST_K){ l[n].id=id; l[n].s=s; f->Ln[p]=(uint8_t)(n+1);
        if(n+1==KV_FAST_K){ float m=l[0].s; for(int i=1;i<KV_FAST_K;i++) if(l[i].s<m) m=l[i].s; __atomic_store_n(&f->thr[p],(int32_t)m,__ATOMIC_RELAXED); } }
    else if(s>l[mi].s){ l[mi].id=id; l[mi].s=s; float m=l[0].s; for(int i=1;i<KV_FAST_K;i++) if(l[i].s<m) m=l[i].s; __atomic_store_n(&f->thr[p],(int32_t)m,__ATOMIC_RELAXED); }
    __atomic_clear(&f->lk[p],__ATOMIC_RELEASE);
}
/* a thread's scratch for the leaves: short lists of KV_FAST_LK a row, and the leaf's rows side by side */
typedef struct { float *bs, *mn; int *mp, *cn, *bj; int8_t *B; } KfScr;
static int kf_scr_init(KvFast *f, KfScr *S){ size_t C=KV_FAST_C;
    S->bs=kf_m(f,sizeof(float)*C*KV_FAST_LK); S->mn=kf_m(f,sizeof(float)*C); S->mp=kf_m(f,sizeof(int)*C); S->cn=kf_m(f,sizeof(int)*C);
    S->bj=kf_m(f,sizeof(int)*C*KV_FAST_LK); S->B=kf_m(f,C*(size_t)f->dim);
    return S->bs && S->mn && S->mp && S->cn && S->bj && S->B ? 0 : -1; }
static void kf_scr_free(KfScr *S){ free(S->bs); free(S->mn); free(S->mp); free(S->cn); free(S->bj); free(S->B); }
/* all pairs inside a leaf. The rows are copied side by side first and the pairs taken 64 rows at a time, so that the
 * inner loop stays in the cache; every pair goes straight to the two rows' short lists, and those to the lists of K. */
static void kf_leaf(KvFast *f, const uint32_t *ids, int m, KfScr *S){
    if(m<2) return;
    const KciVec *v=f->v; int dim=f->dim, kk=KV_FAST_LK<m-1?KV_FAST_LK:m-1; float *bs=S->bs, *mn=S->mn; int *mp=S->mp, *cn=S->cn, *bj=S->bj; int8_t *B=S->B;
    for(int i=0;i<m;i++){ mn[i]=(float)__atomic_load_n(&f->thr[ids[i]],__ATOMIC_RELAXED); cn[i]=0;      /* a pair below the row's K-th best so far cannot enter its list */
        if(i+6<m){ const char *r=(const char*)vrow(v,ids[i+6]); for(int o=0;o<dim;o+=64) __builtin_prefetch(r+o); }
        memcpy(B+(size_t)i*dim,vrow(v,ids[i]),(size_t)dim); }
#define KF_PUT(I,J,SC) do{ float *b_=bs+(size_t)(I)*KV_FAST_LK; int *j_=bj+(size_t)(I)*KV_FAST_LK; int n_=cn[I]; \
        if(n_<kk){ b_[n_]=(SC); j_[n_]=(J); cn[I]=++n_; if(n_==kk){ int p_=0; for(int x_=1;x_<kk;x_++) if(b_[x_]<b_[p_]) p_=x_; mp[I]=p_; mn[I]=b_[p_]; } } \
        else { int p_=mp[I]; b_[p_]=(SC); j_[p_]=(J); p_=0; for(int x_=1;x_<kk;x_++) if(b_[x_]<b_[p_]) p_=x_; mp[I]=p_; mn[I]=b_[p_]; } }while(0)
    for(int jb=0;jb<m;jb+=64){ int je=jb+64<m?jb+64:m;
        for(int i=0;i<je;i++){ const int8_t *a=B+(size_t)i*dim;
            for(int j=i+1>jb?i+1:jb;j<je;j++){ float s=(float)sdot_n(dim,a,B+(size_t)j*dim); if(s>mn[i]) KF_PUT(i,j,s); if(s>mn[j]) KF_PUT(j,i,s); } } }
#undef KF_PUT
    for(int i=0;i<m;i++){ const float *b=bs+(size_t)i*KV_FAST_LK; const int *jj=bj+(size_t)i*KV_FAST_LK; for(int x=0;x<cn[i];x++) kf_upd(f,ids[i],ids[jj[x]],b[x]); }
}
/* The fz nearest of nl leaders for the rows ids[0..m) (ids == NULL: the rows lo, lo+1, ...). LD: the leaders' rows side by
 * side. 16 rows against 64 leaders at a time, so that both stay in the cache. out[i*fz + x] = the x-th nearest leader of row i. */
static void kf_assign(const KvFast *f, const uint32_t *ids, uint32_t lo, int m, const int8_t *LD, int nl, int fz, uint16_t *out){
    enum { PB=16, LB=64 }; const KciVec *v=f->v; int dim=f->dim;
    for(int i0=0;i0<m;i0+=PB){ int pe=i0+PB<m?i0+PB:m; int32_t bs[PB][8]; int bl[PB][8], nn[PB]; const int8_t *row[PB];
        for(int i=i0;i<pe;i++){ row[i-i0]=vrow(v,ids?ids[i]:lo+(uint32_t)i); nn[i-i0]=0; }
        if(ids) for(int i=pe;i<pe+PB && i<m;i++){ const char *r=(const char*)vrow(v,ids[i]); for(int o=0;o<dim;o+=64) __builtin_prefetch(r+o); }
        for(int l0=0;l0<nl;l0+=LB){ int le=l0+LB<nl?l0+LB:nl;
            for(int i=0;i<pe-i0;i++){ const int8_t *a=row[i]; int32_t *b=bs[i]; int *bb=bl[i]; int n=nn[i];
                for(int l=l0;l<le;l++){ int32_t sc=sdot_n(dim,a,LD+(size_t)l*dim); int p=n; if(n<fz) n++; else if(sc<=b[fz-1]) continue; else p=fz-1;
                    while(p>0 && b[p-1]<sc){ b[p]=b[p-1]; bb[p]=bb[p-1]; p--; } b[p]=sc; bb[p]=l; }
                nn[i]=n; } }
        for(int i=i0;i<pe;i++) for(int x=0;x<fz;x++) out[(size_t)i*fz+x]=(uint16_t)bl[i-i0][x]; }
}
/* split ids[0..m) by nearest leaders (each row goes to its fz nearest), recurse until a piece has at most KV_FAST_C rows */
static void kf_split(KvFast *f, uint32_t *ids, int m, int fz, uint64_t *rs, KfScr *S){
    if(m<=KV_FAST_C){ kf_leaf(f,ids,m,S); return; }
    const KciVec *v=f->v; int dim=f->dim, nl=m/(KV_FAST_C/2); if(nl<2) nl=2; if(nl>1024) nl=1024; if(fz>nl) fz=nl;
    int8_t *ld=kf_m(f,(size_t)nl*dim); uint32_t *out=kf_m(f,sizeof(uint32_t)*(size_t)m*fz); uint16_t *as=kf_m(f,sizeof(uint16_t)*(size_t)m*fz);
    size_t *cnt=kf_z(f,(size_t)nl+1,sizeof(size_t)), *pos=kf_m(f,sizeof(size_t)*nl);
    if(!ld||!out||!as||!cnt||!pos){ free(ld); free(out); free(as); free(cnt); free(pos); return; }
    for(int i=0;i<nl;i++) memcpy(ld+(size_t)i*dim,vrow(v,ids[kf_rnd(rs)%(uint32_t)m]),(size_t)dim);
    kf_assign(f,ids,0,m,ld,nl,fz,as);
    for(size_t i=0;i<(size_t)m*fz;i++) cnt[as[i]+1]++;
    for(int l=0;l<nl;l++) cnt[l+1]+=cnt[l];
    memcpy(pos,cnt,sizeof(size_t)*nl);
    for(int i=0;i<m;i++) for(int x=0;x<fz;x++) out[pos[as[(size_t)i*fz+x]]++]=ids[i];
    free(as); free(ld); free(pos);
    for(int l=0;l<nl;l++){ size_t a=cnt[l], g=cnt[l+1]-a; if(g==0) continue;
        if(g>=(size_t)m){ for(size_t o=0;o<g;o+=KV_FAST_C) kf_leaf(f,out+a+o,(int)(g-o<KV_FAST_C?g-o:KV_FAST_C),S); }     /* no progress (the same row many times): cut it into leaves */
        else kf_split(f,out+a,(int)g,1,rs,S); }
    free(out); free(cnt);
}
static void kf_l0_assign(KvFast *f, uint32_t lo, uint32_t hi){ kf_assign(f,NULL,lo,(int)(hi-lo),f->l0LD,f->l0n,f->F0,f->l0as+(size_t)lo*f->F0); }
static void kf_l0_groups(KvFast *f, uint32_t lo, uint32_t hi){ KfScr S; if(kf_scr_init(f,&S)!=0){ kf_scr_free(&S); return; }
    for(uint32_t l=lo;l<hi;l++){ size_t a=f->l0cnt[l], g=f->l0cnt[l+1]-a; uint64_t rs=0x9E3779B97F4A7C15ULL*(uint64_t)(l+1);
        if(g>0) kf_split(f,f->l0out+a,(int)g,KV_FAST_F1,&rs,&S); }
    kf_scr_free(&S); }
/* step 1: the candidate lists. 0 / -1 (out of memory) */
static int kf_candidates(KvFast *f){
    const KciVec *v=f->v; uint32_t N=f->N; int dim=f->dim;
    f->L=kf_m(f,sizeof(KfNb)*(size_t)N*KV_FAST_K); f->Ln=kf_z(f,N,1); f->lk=kf_z(f,N,1); f->thr=kf_m(f,sizeof(int32_t)*N);
    if(f->oom) return -1;
    for(uint32_t i=0;i<N;i++) f->thr[i]=INT32_MIN;
    uint32_t g0 = N>=1000000u ? 16384u : 2048u;                 /* rows a top group, about */
    f->l0n=(int)(N/g0); if(f->l0n<4) f->l0n=4; if(f->l0n>60000) f->l0n=60000; f->F0=KV_FAST_F0<f->l0n?KV_FAST_F0:f->l0n;
    f->l0LD=kf_m(f,(size_t)f->l0n*dim); f->l0as=kf_m(f,sizeof(uint16_t)*(size_t)N*f->F0); f->l0cnt=kf_z(f,(size_t)f->l0n+1,sizeof(size_t));
    f->l0out=kf_m(f,sizeof(uint32_t)*(size_t)N*f->F0); size_t *pos=kf_m(f,sizeof(size_t)*f->l0n);
    if(f->oom){ free(pos); return -1; }
    { uint64_t rs=1234567; for(int l=0;l<f->l0n;l++) memcpy(f->l0LD+(size_t)l*dim,vrow(v,(uint32_t)(kf_rnd(&rs)%N)),(size_t)dim); }
    kf_par(f,N,2048,kf_l0_assign);
    for(size_t i=0;i<(size_t)N*f->F0;i++) f->l0cnt[f->l0as[i]+1]++;
    for(int l=0;l<f->l0n;l++) f->l0cnt[l+1]+=f->l0cnt[l];
    memcpy(pos,f->l0cnt,sizeof(size_t)*f->l0n);
    for(uint32_t i=0;i<N;i++) for(int x=0;x<f->F0;x++) f->l0out[pos[f->l0as[(size_t)i*f->F0+x]]++]=i;
    free(pos); free(f->l0as); f->l0as=NULL; free(f->l0LD); f->l0LD=NULL;
    kf_par(f,(uint32_t)f->l0n,1,kf_l0_groups);
    free(f->l0out); f->l0out=NULL; free(f->l0cnt); f->l0cnt=NULL; free(f->lk); f->lk=NULL; free(f->thr); f->thr=NULL;
    return f->oom?-1:0;
}
/* step 2, pass 1: the row's candidates best first, and its picks: a candidate is taken unless one already taken is closer to
 * it than the row is (the rule of select_neighbors, without the fill) */
static void kf_pick(KvFast *f, uint32_t lo, uint32_t hi){ KciVec *v=f->v; int M0=v->M0;
    for(uint32_t i=lo;i<hi;i++){ KfNb *l=f->L+(size_t)i*KV_FAST_K; int n=f->Ln[i];
        for(int a=1;a<n;a++){ KfNb x=l[a]; int j=a; while(j>0 && l[j-1].s<x.s){ l[j]=l[j-1]; j--; } l[j]=x; }
        uint32_t *out=f->fw+(size_t)i*M0; int no=0;
        for(int x=0;x<n && no<M0;x++){ int good=1; const int8_t *r=vrow(v,l[x].id);
            for(int j=0;j<no;j++) if((float)sdot(v,r,vrow(v,out[j]))>l[x].s){ good=0; break; }
            if(good) out[no++]=l[x].id; }
        f->fn[i]=(uint16_t)no; } }
/* step 2, pass 2: every row selects once among its candidates and the rows that picked it, and writes its own layer-0 list */
static void kf_link(KvFast *f, uint32_t lo, uint32_t hi){ KciVec *v=f->v; Heap W; hp_init(&W,KV_FAST_K+452,1); if(!W.a){ __atomic_store_n(&f->oom,1,__ATOMIC_RELAXED); return; }
    for(uint32_t i=lo;i<hi;i++){ const int8_t *q=vrow(v,i); const KfNb *l=f->L+(size_t)i*KV_FAST_K; int n=f->Ln[i]; W.n=0;
        for(int k=0;k<n;k++) hp_push(&W,-l[k].s,l[k].id);
        size_t r0=f->ro[i], r1=f->ro[i+1]; if(r1-r0>448) r1=r0+448;
        for(size_t r=r0;r<r1;r++){ uint32_t j=f->rv[r]; int dup=0; for(int k=0;k<n;k++) if(l[k].id==j){ dup=1; break; }
            if(!dup) hp_push(&W,vdist(v,q,vrow(v,j)),j); }
        if(!W.n) continue;
        uint32_t sel[512]; int ns=select_neighbors(v,q,&W,v->M0,sel); publish(g_l0(v,i),sel,ns); }
    free(W.a); }
/* step 3: a row with a level >= 1, on the layers above 0 only (insert_node without layer 0) */
static void kf_upper_one(KciVec *v, uint32_t i, Scr *s){
    const int8_t *q=vrow(v,i);
    pthread_mutex_lock(&v->epmtx); uint32_t ep=v->ep; int L=v->maxlevel; pthread_mutex_unlock(&v->epmtx);
    int lvl=v->level[i];
    for(int l=L;l>lvl;l--){ search_layer(v,q,ep,1,l,s); ep=hp_top(&s->W).id; }
    int top=lvl<L?lvl:L;
    for(int l=top;l>=1;l--){ search_layer(v,q,ep,v->efc,l,s); uint32_t one[512]; int ns=select_neighbors(v,q,&s->W,v->M,one);
        { const He *wa=s->W.a; int bi=0; for(int z=1;z<s->W.n;z++) if(wa[z].d<wa[bi].d) bi=z; if(s->W.n>0) ep=wa[bi].id; }
        connect(v,i,one,ns,l); }
    if(lvl>L){ pthread_mutex_lock(&v->epmtx); if(lvl>v->maxlevel){ v->maxlevel=lvl; v->ep=i; } pthread_mutex_unlock(&v->epmtx); }
}
static void kf_upper(KvFast *f, uint32_t lo, uint32_t hi){ KciVec *v=f->v; Scr s; scr_init(&s,v->gN,v->efc+16);
    for(uint32_t t=lo;t<hi;t++){ if(t==0) continue;               /* row 0 seeds the graph, as in build_worker */
        uint32_t i=(uint32_t)(((uint64_t)t*v->bstep)%v->gN); if(v->level[i]>=1) kf_upper_one(v,i,&s); }
    scr_free(&s); }
static void kf_free(KvFast *f){ free(f->L); free(f->Ln); free(f->lk); free(f->thr); free(f->l0LD); free(f->l0as); free(f->l0out); free(f->l0cnt);
    free(f->fw); free(f->rv); free(f->fn); free(f->ro); }
/* the graph of a fresh build (levels drawn, lists empty, ep = row 0). 0 / -1 (out of memory: the graph is to be thrown away) */
static int kv_fast_graph(KciVec *v, int T){
    KvFast F; memset(&F,0,sizeof F); KvFast *f=&F; uint32_t N=v->gN; int M0=v->M0;
    f->v=v; f->N=N; f->dim=v->dim; f->T=T<1?1:T>64?64:T;
    if(kf_candidates(f)!=0){ kf_free(f); return -1; }
    f->fw=kf_m(f,sizeof(uint32_t)*(size_t)N*M0); f->fn=kf_m(f,sizeof(uint16_t)*N); f->ro=kf_z(f,(size_t)N+2,sizeof(size_t));
    if(f->oom){ kf_free(f); return -1; }
    kf_par(f,N,256,kf_pick);
    size_t tot=0;
    for(uint32_t i=0;i<N;i++){ const uint32_t *o=f->fw+(size_t)i*M0; for(int x=0;x<f->fn[i];x++) f->ro[(size_t)o[x]+2]++; tot+=f->fn[i]; }
    for(uint32_t i=0;i<N;i++) f->ro[(size_t)i+2]+=f->ro[(size_t)i+1];
    f->rv=kf_m(f,sizeof(uint32_t)*(tot+1)); if(f->oom){ kf_free(f); return -1; }
    for(uint32_t i=0;i<N;i++){ const uint32_t *o=f->fw+(size_t)i*M0; for(int x=0;x<f->fn[i];x++) f->rv[f->ro[(size_t)o[x]+1]++]=i; }   /* now ro[i]..ro[i+1] = the rows that picked i */
    free(f->fw); f->fw=NULL; free(f->fn); f->fn=NULL;
    kf_par(f,N,256,kf_link);
    if(f->oom){ kf_free(f); return -1; }
    kf_free(f); memset(&F,0,sizeof F); f->v=v; f->N=N; f->T=T<1?1:T>64?64:T;
    kf_par(f,N,(N+(uint32_t)f->T*8u-1u)/((uint32_t)f->T*8u),kf_upper);
    return 0;
}

/* ── public: build ──────────────────────────────────────────────────────── */
static int kv_build(KciVec *v, int threads, double *out_secs, int fast){
    if(!v || v->count==0 || !v->vf || KV_RO(v)) return -1;
    if(kv_rows_live_only(v)!=0) return -1;
    if(kv_keep_last_ids(v)!=0) return -1;
    if(kv_dedup_rows(v)!=0) return -1;
    if(kv_l2_fin(v)!=0) return -1;
    graph_free(v);
    kv_ivf_free(v->ivf); v->ivf=NULL;
    uint32_t N = v->count;
    v->gN = N;
    /* global SQ: pick one scale, encode every vector to signed int8 codes (vq). */
    if(sq_train(v)!=0) return -1;
    for(uint32_t i=0;i<N;i++) sq_encode_row(v, v->vf+(size_t)i*v->dim, v->vq+(size_t)i*v->dim);
    v->level = calloc(N, 1);
    v->l0    = calloc((size_t)N*(v->M0+1), sizeof(uint32_t));
    v->lu    = calloc(N, sizeof(uint32_t*));
    v->lock  = calloc(N, 1);
    v->dead  = calloc(N, 1);
    if(!v->level || !v->l0 || !v->lu || !v->lock || !v->dead){ graph_free(v); return -1; }
    v->gcap=N; v->ndead=0;
    for(uint32_t i=0;i<N;i++){
        double r=kv_level_u(i);
        int lvl=(int)(-log(r)*v->mL); if(lvl>255)lvl=255; v->level[i]=(uint8_t)lvl;
        if(lvl>0){ v->lu[i]=calloc((size_t)lvl*(v->M+1),sizeof(uint32_t)); if(!v->lu[i]){ graph_free(v); return -1; } }
    }
    v->ep=0; v->maxlevel=v->level[0]; v->bnext=1; v->bstep=kv_build_step(N);
    int T = default_threads(threads);
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    if(fast && N>=KV_FAST_MIN && N<=(1u<<29) && v->M0<=128){
        if(kv_fast_graph(v,T)!=0){ graph_free(v); return -1; }
    } else {
        pthread_t th[64]; BuildArg ba = { v };
        for(int t=0;t<T-1;t++) pthread_create(&th[t],NULL,build_worker,&ba);
        build_worker(&ba);
        for(int t=0;t<T-1;t++) pthread_join(th[t],NULL);
    }
    v->unreached=repair_reach(v);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    v->built=1;
    kv_ipl_make(v);
    uint32_t bits=1; while((1u<<bits) < N*2u) bits++;
    h_rebuild(v, bits);
    kv_dead_dups(v);
    /* drop training floats unless retained for full-precision re-ranking */
    if(!v->keepf){ kv_vfree(v, v->vf, (size_t)v->cap*v->dim*sizeof(float)); v->vf=NULL; }
    reorder_bfs(v);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    if(out_secs) *out_secs=(t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9;
    return 0;
}
int kci_vec_build(KciVec *v, int threads, double *out_secs){ return kv_build(v, threads, out_secs, 0); }
static void kv_enc_rows(void *a, size_t lo, size_t hi){ KciVec *v=a; for(size_t i=lo;i<hi;i++) sq_encode_row(v, v->vf+i*(size_t)v->dim, v->vq+i*(size_t)v->dim); }
int kci_vec_build_exact(KciVec *v, int threads, double *out_secs){
    if(!v || v->count==0 || !v->vf || !v->keepf || v->vf_mmap || v->dedup || v->tw || v->ffn || KV_RO(v)) return -1;
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    if(kv_rows_live_only(v)!=0 || kv_keep_last_ids(v)!=0 || kv_l2_fin(v)!=0) return -1;
    graph_free(v); kv_ivf_free(v->ivf); v->ivf=NULL;
    free(v->ipl); v->ipl=NULL; v->nipl=v->capipl=0;
    if(sq_train(v)!=0) return -1;
    kv_par(v->count, threads, kv_enc_rows, v);
    if(kv_ensure_dead(v)!=0) return -1;
    memset(v->dead, 0, v->gcap); v->ndead=0;
    uint32_t bits=1; while((1u<<bits) < v->count*2u) bits++;
    if(h_rebuild(v, bits)!=0) return -1;
    kv_dead_dups(v);
    v->unreached=0; v->flatn=v->count;
    clock_gettime(CLOCK_MONOTONIC,&t1);
    if(out_secs) *out_secs=(t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9;
    return 0;
}
int kci_vec_build_fast(KciVec *v, int threads, double *out_secs){ return kv_build(v, threads, out_secs, 1); }

/* ── public: search ─────────────────────────────────────────────────────── */
static void kv_ipl_make(KciVec *v){
    free(v->ipl); v->ipl=NULL; v->nipl=v->capipl=0;
    if(v->l2!=2 || v->ipcut<=0 || !v->vq || !v->built || !v->gN) return;
    uint32_t n=0; const int8_t cut=(int8_t)(v->ipcut-1);
    for(uint32_t i=0;i<v->gN;i++) n += v->vq[(size_t)i*v->dim+v->udim] <= cut;
    v->ipl=malloc((size_t)(n?n:1)*sizeof(uint32_t)); if(!v->ipl){ v->ipcut=0; return; }
    for(uint32_t i=0;i<v->gN;i++) if(v->vq[(size_t)i*v->dim+v->udim] <= cut) v->ipl[v->nipl++]=i;
    v->capipl=n?n:1;
}
static void kv_ipl_add(KciVec *v, uint32_t i){   /* an inserted row (kci_vec_insert) */
    if(v->l2!=2 || v->ipcut<=0 || !v->ipl || v->vq[(size_t)i*v->dim+v->udim] > (int8_t)(v->ipcut-1)) return;
    if(v->nipl>=v->capipl){ uint32_t nc=v->capipl*2+16; uint32_t *na=realloc(v->ipl,(size_t)nc*sizeof(uint32_t)); if(!na) return; v->ipl=na; v->capipl=nc; }
    v->ipl[v->nipl++]=i;
}
static void select_smallest(He *t, int m, int n);
/* the 64 long rows nearest the query by their codes, as seeds of layer 0 (s->seeds); 1 when set */
static int kv_ipl_seed(KciVec *v, const int8_t *q, Scr *s){
    if(!v->ipl || !v->nipl || s->nseeds || !s->tmp) return 0;
    int S=64, n=0; He h[64]; float worst=-FLT_MAX; int wi=0;
    for(uint32_t j=0;j<v->nipl;j++){ uint32_t r=v->ipl[j]; if(r>=v->gN) continue;
        float d=vdist(v,q,vrow(v,r));
        if(n<S){ h[n].d=d; h[n].id=r; if(d>worst){ worst=d; wi=n; } n++; }
        else if(d<worst){ h[wi].d=d; h[wi].id=r; worst=h[0].d; wi=0; for(int i=1;i<S;i++) if(h[i].d>worst){ worst=h[i].d; wi=i; } } }
    if(!n) return 0;
    for(int i=0;i<n;i++) s->ipsd[i]=h[i].id;
    s->seeds=s->ipsd; s->nseeds=n; return 1;
}
static int search_collect_(KciVec *v, const int8_t *q, int ef, Scr *s);
static int search_collect(KciVec *v, const int8_t *q, int ef, Scr *s){
    if(scr_fit(s, v->gN)!=0) return 0;
    if(!kv_ipl_seed(v, q, s)) return search_collect_(v, q, ef, s);
    int m=search_collect_(v, q, ef, s); s->seeds=NULL; s->nseeds=0; return m;
}
static int search_collect_(KciVec *v, const int8_t *q, int ef, Scr *s){
    if(s->use_qg && v->qg && s->qf) return kv_qg_collect(v, s, q, ef, 1);
    Heap *W=&s->W;
    uint32_t ep=v->ep; int L=v->maxlevel;
    for(int l=L;l>0;l--){ search_layer(v,q,ep,1,l,s); ep=hp_top(W).id; }
    search_layer(v,q,ep,ef,0,s);
    int m=W->n;
    if(m>s->tmpcap){ He *nt=realloc(s->tmp,sizeof(He)*(size_t)m); if(!nt) return 0; s->tmp=nt; s->tmpcap=m; }
    memcpy(s->tmp, W->a, sizeof(He)*(size_t)m);
    return m;
}
/* Move the `n` smallest of t[0..m) to t[0..n) (any order): quickselect, O(m). */
static void select_smallest(He *t, int m, int n){
    int lo=0, hi=m-1;
    if(n<=0 || n>=m) return;
    while(lo<hi){
        float p=t[lo+(hi-lo)/2].d; int i=lo, j=hi;
        while(i<=j){ while(t[i].d<p) i++; while(t[j].d>p) j--;
            if(i<=j){ He x=t[i]; t[i]=t[j]; t[j]=x; i++; j--; } }
        if(n-1<=j) hi=j; else if(n-1>=i) lo=i; else break;
    }
}
static void select_smallest_f(float *t, int m, int n){
    int lo=0, hi=m-1;
    if(n<=0 || n>=m) return;
    while(lo<hi){
        float p=t[lo+(hi-lo)/2]; int i=lo, j=hi;
        while(i<=j){ while(t[i]<p) i++; while(t[j]>p) j--;
            if(i<=j){ float x=t[i]; t[i]=t[j]; t[j]=x; i++; j--; } }
        if(n-1<=j) hi=j; else if(n-1>=i) lo=i; else break;
    }
}
static void kv_ties_by_id(const KciVec *v, He *t, int n){
    for(int a=0;a<n;){ int b=a+1; while(b<n && t[b].d==t[a].d) b++;
        for(int i=a+1;i<b;i++){ He x=t[i]; int j=i; while(j>a && v->vid[t[j-1].id]>v->vid[x.id]){ t[j]=t[j-1]; j--; } t[j]=x; }
        a=b; }
}
static void kv_edge_by_id(const KciVec *v, He *t, int n, int k){
    if(k<=0 || k>=n) return;
    float e=t[0].d; for(int i=1;i<k;i++) if(t[i].d>e) e=t[i].d;
    int out=0; for(int i=k;i<n;i++) out += t[i].d==e;
    if(!out) return;
    int c=0; for(int i=0;i<n;i++) c += t[i].d==e;
    int *at=malloc(sizeof(int)*(size_t)c); He *x=malloc(sizeof(He)*(size_t)c); if(!at || !x){ free(at); free(x); return; }
    c=0; for(int i=0;i<n;i++) if(t[i].d==e){ at[c]=i; x[c++]=t[i]; }
    for(int i=1;i<c;i++){ He y=x[i]; int j=i; while(j>0 && v->vid[x[j-1].id]>v->vid[y.id]){ x[j]=x[j-1]; j--; } x[j]=y; }
    for(int i=0;i<c;i++) t[at[i]]=x[i];                 /* at[] ascends: the first places (inside k) get the smaller ids */
    free(at); free(x);
}
static int emit_topk(KciVec *v, He *t, int m, int k, float scale, uint64_t *out_ids, float *out_scores){
    int live=m;
    if(v->dead){ live=0; for(int i=0;i<m;i++) if(!v->dead[t[i].id]) t[live++]=t[i]; }
    if(live>k){ select_smallest(t, live, k); kv_edge_by_id(v, t, live, k); live=k; }
    for(int i=live/2-1;i>=0;i--){ int j=i;                                        /* heapify (max on d) ... */
        for(;;){ int l=2*j+1,r=l+1,mx=j; if(l<live&&t[l].d>t[mx].d)mx=l; if(r<live&&t[r].d>t[mx].d)mx=r; if(mx==j)break; He y=t[j];t[j]=t[mx];t[mx]=y; j=mx; } }
    for(int i=live-1;i>0;i--){ He x=t[0]; t[0]=t[i]; t[i]=x; int j=0;             /* ... then heap sort: ascending d */
        for(;;){ int l=2*j+1,r=l+1,mx=j; if(l<i&&t[l].d>t[mx].d)mx=l; if(r<i&&t[r].d>t[mx].d)mx=r; if(mx==j)break; He y=t[j];t[j]=t[mx];t[mx]=y; j=mx; } }
    kv_ties_by_id(v, t, live);
    for(int i=0;i<live;i++){ out_ids[i]=v->vid[t[i].id]; if(out_scores) out_scores[i] = -t[i].d * scale; }
    return live;
}

static int search_with_scr(KciVec *v, const int8_t *q, int k, int ef, Scr *s,
                           uint64_t *out_ids, float *out_scores){
    int m = search_collect(v, q, ef, s);
    /* heap distance is -(integer dot); cosine ≈ dot/gs² (both unit-norm). */
    float invgs2 = (v->gs>0) ? 1.0f/(v->gs*v->gs) : 1.0f;
    return emit_topk(v, s->tmp, m, k, invgs2, out_ids, out_scores);
}

static inline float fdot(int dim, const float *a, const float *b){
    int i=0; float s;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
    for(; i+16<=dim; i+=16){
        s0=KV_FMADD256(_mm256_loadu_ps(a+i),   _mm256_loadu_ps(b+i),   s0);
        s1=KV_FMADD256(_mm256_loadu_ps(a+i+8), _mm256_loadu_ps(b+i+8), s1);
    }
    if(i+8<=dim){ s0=KV_FMADD256(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i), s0); i+=8; }
    s0=_mm256_add_ps(s0,s1);
    __m128 h=_mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0,1));
    h=_mm_add_ps(h,_mm_movehl_ps(h,h)); h=_mm_add_ss(h,_mm_shuffle_ps(h,h,1));
    s=_mm_cvtss_f32(h);
#elif defined(__ARM_NEON) && defined(__aarch64__)
    float32x4_t s0=vdupq_n_f32(0), s1=vdupq_n_f32(0);
    for(; i+8<=dim; i+=8){ s0=vfmaq_f32(s0,vld1q_f32(a+i),vld1q_f32(b+i)); s1=vfmaq_f32(s1,vld1q_f32(a+i+4),vld1q_f32(b+i+4)); }
    s=vaddvq_f32(vaddq_f32(s0,s1));
#else
    float p0=0,p1=0,p2=0,p3=0;
    for(; i+4<=dim; i+=4){ p0+=a[i]*b[i]; p1+=a[i+1]*b[i+1]; p2+=a[i+2]*b[i+2]; p3+=a[i+3]*b[i+3]; }
    s=(p0+p1)+(p2+p3);
#endif
    for(; i<dim; i++) s+=a[i]*b[i];
    return s;
}
static KV_ONE_BODY double kv_dscore_x(const KciVec *v, const float *qf, const float *x, double *val){
    double s=0, n=0;
    if(v->l2==1 && qf[v->udim]>0){                /* qf may have been scaled to length 1: its coordinate udim (1/lam as made) tells by how much */
        const double inv=1.0/(sqrt((double)v->l2M2)*(double)qf[v->udim]*(double)v->l2lam);
        for(int d=0;d<v->udim;d++){ double t=(double)qf[d]*inv-x[d]; s-=t*t; }
        for(int d=0;d<v->dim;d++) n+=(double)qf[d]*x[d];
        *val=n; return s; }
    for(int d=0;d<v->dim;d++){ s+=(double)qf[d]*x[d]; n+=(double)x[d]*x[d]; }
    return *val = (v->l2 || !(n>0)) ? s : s/sqrt(n);
}
static double kv_dscore(const KciVec *v, const float *qf, uint32_t row, double *val){
    return kv_dscore_x(v, qf, v->vf+(size_t)row*v->dim, val); }
static int kv_f_cmp(const void *a, const void *b){ float x=*(const float*)a, y=*(const float*)b; return x<y ? -1 : x>y; }
typedef struct { double d; float f; uint32_t at; uint64_t id; } KvDs;
static int kv_ds_cmp_f(const void *a, const void *b){ float x=((const KvDs*)a)->f, y=((const KvDs*)b)->f; return x<y ? -1 : x>y; }
static int kv_ds_cmp_d(const void *a, const void *b){ const KvDs *p=a, *q=b;
    return p->d>q->d ? -1 : p->d<q->d ? 1 : p->id<q->id ? -1 : p->id>q->id; }
#define KV_RF_MAX 2048
static void kv_refine_close(const KciVec *v, const float *qf, He *t, int m, int k){
    if(!v->vf || v->vh || m<2 || k<1) return;
    float top[64]; int nt=0; const int kt = k<64 ? k : 64;                     /* the kt best d, ascending */
    for(int i=0;i<m;i++){ float d=t[i].d;
        if(v->dead && v->dead[t[i].id]) continue;
        if(nt==kt && d>=top[nt-1]) continue;
        int j = nt<kt ? nt++ : nt-1; while(j>0 && top[j-1]>d){ top[j]=top[j-1]; j--; } top[j]=d; }
    if(nt<2) return;
    const float tol = sqrtf(fdot(v->dim,qf,qf)) * (4e-6f + 1e-6f*sqrtf((float)v->dim));
    float lim;
    if(k<=64){ int any=0; lim=top[nt-1]+tol;                                  /* nothing close at the top or at the edge: done */
        for(int i=1;i<nt && !any;i++) any = top[i]-top[i-1] < tol;
        if(!any){ int c=0; for(int i=0;i<m && c<=nt;i++) c += t[i].d<=lim; if(c<=nt) return; } }
    else { lim=t[0].d; for(int i=1;i<m;i++) if(t[i].d>lim) lim=t[i].d; }        /* a large k: every row is looked at */
    int c=0; for(int i=0;i<m;i++) c += t[i].d<=lim;
    KvDs *ds=malloc(sizeof(KvDs)*(size_t)(c?c:1)); if(!ds) return;
    c=0; for(int i=0;i<m;i++) if(t[i].d<=lim){ ds[c].f=t[i].d; ds[c].at=(uint32_t)i; ds[c].id=v->vid[t[i].id]; c++; }
    qsort(ds,(size_t)c,sizeof(KvDs),kv_ds_cmp_f);
    if(c>KV_RF_MAX) c=KV_RF_MAX;
    for(int a=0;a<c;){ int b=a+1; while(b<c && ds[b].f-ds[b-1].f<tol) b++;
        if(b-a>1){ float fv[64], *f = b-a<=64 ? fv : malloc(sizeof(float)*(size_t)(b-a));
            if(f){ const float flo=ds[a].f, fhi=ds[b-1].f;                 /* the values stay inside the run: the rows around it keep their places */
                for(int i=a;i<b;i++){ double val; ds[i].d=kv_dscore(v,qf,t[ds[i].at].id,&val);
                    float x=-(float)val; f[i-a] = x<flo ? flo : (x>fhi ? fhi : x); }
                qsort(f,(size_t)(b-a),sizeof(float),kv_f_cmp);
                qsort(ds+a,(size_t)(b-a),sizeof(KvDs),kv_ds_cmp_d);
                { int top = b-a-1; if(top>k) top=k; if(top>32) top=32;
                  for(int i=top-1;i>=0;i--){ if(ds[a+i].d==ds[a+i+1].d){ f[i]=f[i+1]; continue; }
                      float lo=nextafterf(f[i+1], -INFINITY); if(f[i]>lo) f[i]=lo; }
                  for(int i=1;i<b-a;i++) if(ds[a+i].d==ds[a+i-1].d) f[i]=f[i-1]; }
                for(int i=a;i<b;i++) t[ds[i].at].d=f[i-a];
                if(f!=fv) free(f); } }
        a=b; }
    free(ds);
}
static inline uint16_t kv_f2h(float f){
    uint32_t x; memcpy(&x,&f,4); uint32_t sg=(x>>16)&0x8000u, m=x&0x7FFFFFu; int e=(int)((x>>23)&0xFF)-127+15;
    if(e>=31) return (uint16_t)(sg | 0x7C00u | (((x>>23)&0xFF)==0xFF && m ? 0x200u : 0));   /* too large / inf / NaN */
    if(e<=0){ if(e<-10) return (uint16_t)sg;                                         /* below half the smallest subnormal */
        m|=0x800000u; unsigned sh=(unsigned)(14-e); uint32_t h=m>>sh, rem=m&((1u<<sh)-1), hf=1u<<(sh-1);
        if(rem>hf || (rem==hf && (h&1))) h++; return (uint16_t)(sg|h); }
    uint32_t h=((uint32_t)e<<10)|(m>>13), rem=m&0x1FFFu;
    if(rem>0x1000u || (rem==0x1000u && (h&1))) h++;                                  /* a carry into the exponent is right as it is */
    return (uint16_t)(sg|h);
}
static inline float kv_h2f(uint16_t h){
    uint32_t sg=(uint32_t)(h&0x8000u)<<16, m=h&0x3FFu, x; int e=(h>>10)&31;
    if(e==0){ if(!m) x=sg; else { e=1; while(!(m&0x400u)){ m<<=1; e--; } x=sg|((uint32_t)(e+112)<<23)|((m&0x3FFu)<<13); } }
    else if(e==31) x=sg|0x7F800000u|(m<<13);
    else x=sg|((uint32_t)(e+112)<<23)|(m<<13);
    float f; memcpy(&f,&x,4); return f;
}
static void kv_f2h_row(int dim, const float *a, uint16_t *o){
    int i=0;
#if defined(__AVX2__) && defined(__F16C__)
    for(; i+8<=dim; i+=8) _mm_storeu_si128((__m128i*)(o+i), _mm256_cvtps_ph(_mm256_loadu_ps(a+i), _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
#elif KV_A64
    for(; i+4<=dim; i+=4) vst1_u16(o+i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(a+i))));
#endif
    for(; i<dim; i++) o[i]=kv_f2h(a[i]);
}
/* float . half row */
static inline float hdot(int dim, const float *a, const uint16_t *b){
    int i=0; float s=0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
    for(; i+16<=dim; i+=16){
        s0=KV_FMADD256(_mm256_loadu_ps(a+i),   _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i))),   s0);
        s1=KV_FMADD256(_mm256_loadu_ps(a+i+8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i+8))), s1);
    }
    if(i+8<=dim){ s0=KV_FMADD256(_mm256_loadu_ps(a+i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b+i))), s0); i+=8; }
    s0=_mm256_add_ps(s0,s1);
    __m128 h=_mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0,1));
    h=_mm_add_ps(h,_mm_movehl_ps(h,h)); h=_mm_add_ss(h,_mm_shuffle_ps(h,h,1));
    s=_mm_cvtss_f32(h);
#elif KV_A64
    float32x4_t t[4]={vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0)};
    for(; i+16<=dim; i+=16) for(int k=0;k<4;k++) t[k]=vfmaq_f32(t[k], vld1q_f32(a+i+4*k), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b+i+4*k))));
    for(; i+4<=dim; i+=4) t[0]=vfmaq_f32(t[0], vld1q_f32(a+i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b+i))));
    s=vaddvq_f32(vaddq_f32(vaddq_f32(t[0],t[1]), vaddq_f32(t[2],t[3])));
#endif
    for(; i<dim; i++) s+=a[i]*kv_h2f(b[i]);
    return s;
}
typedef struct { const float *qf; const int16_t *w; float off, k, k2, off2; } KvHq;
#define KV_HQ_N(v) ((v)->vhb || (v)->sh ? (v)->dim : 1)
/* 4 and 2 bits a value, unsigned. Blocks of 32 (64) values in 16 bytes: byte i holds the values i, i+16 (, i+32, i+48), the first in
 * the low bits; what is left over is packed the same way with G = the bytes it needs in place of 16. */
static void kv_pack(int bits, int n, const uint8_t *a, uint8_t *o){
    const int per=8/bits;
    for(int i=0;i<n;){ int m=n-i, G; if(m>=16*per){ m=16*per; G=16; } else G=(m+per-1)/per;
        memset(o,0,(size_t)G); for(int j=0;j<m;j++) o[j%G]|=(uint8_t)(a[i+j]<<(bits*(j/G)));
        o+=G; i+=m; }
}
static inline __attribute__((always_inline)) int32_t kv_dot_i16pk(int bits, int n, const int16_t *w, const uint8_t *p){
    const int per=8/bits, full=16*per, mask=(1<<bits)-1; int i=0; int32_t s=0;
#if defined(__AVX512BW__)
    { __m512i a5=_mm512_setzero_si512(); const __m256i m5=_mm256_set1_epi8((char)mask);
      for(; i+full<=n; i+=full, p+=16){ const __m128i b=_mm_loadu_si128((const __m128i*)p);
        for(int k=0;k<per;k+=2){ __m256i c=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_srli_epi16(b,bits*k)), _mm_srli_epi16(b,bits*(k+1)), 1);
            a5=_mm512_add_epi32(a5,_mm512_madd_epi16(_mm512_loadu_si512((const void*)(w+i+16*k)), _mm512_cvtepu8_epi16(_mm256_and_si256(c,m5)))); } }
      s=_mm512_reduce_add_epi32(a5); }
#elif defined(__AVX2__)
    __m256i acc=_mm256_setzero_si256(); const __m128i m=_mm_set1_epi8((char)mask);
    for(; i+full<=n; i+=full, p+=16){ const __m128i b=_mm_loadu_si128((const __m128i*)p);
        for(int k=0;k<per;k++) acc=_mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(w+i+16*k)), _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b,bits*k),m)))); }
    __m128i h=_mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc,1));
    h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0x4E)); h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0xB1)); s=_mm_cvtsi128_si32(h);
#elif KV_A64
    { int32x4_t t0=vdupq_n_s32(0), t1=t0; const uint8x16_t m=vdupq_n_u8((uint8_t)mask);
      for(; i+full<=n; i+=full, p+=16){ const uint8x16_t b=vld1q_u8(p);
        for(int k=0;k<per;k++){ const uint8x16_t c=vandq_u8(vshlq_u8(b,vdupq_n_s8((int8_t)(-bits*k))),m);
            const int16x8_t x=vld1q_s16(w+i+16*k), y=vld1q_s16(w+i+16*k+8), cl=vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(c))), ch=vreinterpretq_s16_u16(vmovl_high_u8(c));
            t0=vmlal_s16(t0,vget_low_s16(x),vget_low_s16(cl)); t1=vmlal_high_s16(t1,x,cl);
            t0=vmlal_s16(t0,vget_low_s16(y),vget_low_s16(ch)); t1=vmlal_high_s16(t1,y,ch); } }
      s=vaddvq_s32(vaddq_s32(t0,t1)); }
#endif
    while(i<n){ int m2=n-i, G; if(m2>=full){ m2=full; G=16; } else G=(m2+per-1)/per;
        for(int k=0;k<per;k++){ const int16_t *wk=w+i+k*G; const int lim = m2-k*G<G ? m2-k*G : G; for(int j=0;j<lim;j++) s+=(int32_t)wk[j]*((p[j]>>(bits*k))&mask); }
        p+=G; i+=m2; }
    return s;
}
static inline int32_t kv_dot_i16(int n, const int16_t *a, const int16_t *b){
    int i=0; int32_t s=0;
#if defined(__AVX512BW__)
    { __m512i s0=_mm512_setzero_si512(), s1=s0;
      for(; i+64<=n; i+=64){ s0=_mm512_add_epi32(s0,_mm512_madd_epi16(_mm512_loadu_si512((const void*)(a+i)),   _mm512_loadu_si512((const void*)(b+i))));
                             s1=_mm512_add_epi32(s1,_mm512_madd_epi16(_mm512_loadu_si512((const void*)(a+i+32)),_mm512_loadu_si512((const void*)(b+i+32)))); }
      s=_mm512_reduce_add_epi32(_mm512_add_epi32(s0,s1)); }
#elif defined(__AVX2__)
    __m256i s0=_mm256_setzero_si256(), s1=s0;
    for(; i+32<=n; i+=32){ s0=_mm256_add_epi32(s0,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a+i)),   _mm256_loadu_si256((const __m256i*)(b+i))));
                           s1=_mm256_add_epi32(s1,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a+i+16)),_mm256_loadu_si256((const __m256i*)(b+i+16)))); }
    s0=_mm256_add_epi32(s0,s1);
    __m128i h=_mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0,1));
    h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0x4E)); h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0xB1)); s=_mm_cvtsi128_si32(h);
#elif KV_A64
    { int32x4_t t0=vdupq_n_s32(0), t1=t0, t2=t0, t3=t0;
      for(; i+16<=n; i+=16){ const int16x8_t x=vld1q_s16(a+i), y=vld1q_s16(b+i), x2=vld1q_s16(a+i+8), y2=vld1q_s16(b+i+8);
        t0=vmlal_s16(t0,vget_low_s16(x),vget_low_s16(y));   t1=vmlal_high_s16(t1,x,y);
        t2=vmlal_s16(t2,vget_low_s16(x2),vget_low_s16(y2)); t3=vmlal_high_s16(t3,x2,y2); }
      s=vaddvq_s32(vaddq_s32(vaddq_s32(t0,t1),vaddq_s32(t2,t3))); }
#endif
    for(; i<n; i++) s+=(int32_t)a[i]*b[i];
    return s;
}
/* int8 . int8 where a is used many times (as = the sum of a): 64 a step with AVX-512 VNNI */
static inline int32_t kv_sdot_v(int n, const int8_t *a, int32_t as, const int8_t *b){
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i x=_mm512_set1_epi8((char)0x80); __m512i s0=_mm512_setzero_si512(), s1=s0; int i=0;
    for(; i+128<=n; i+=128){ s0=_mm512_dpbusd_epi32(s0,_mm512_xor_si512(_mm512_loadu_si512((const void*)(b+i)),x),   _mm512_loadu_si512((const void*)(a+i)));
                             s1=_mm512_dpbusd_epi32(s1,_mm512_xor_si512(_mm512_loadu_si512((const void*)(b+i+64)),x),_mm512_loadu_si512((const void*)(a+i+64))); }
    for(; i<n; i+=64){ const __mmask64 k = n-i>=64 ? ~(__mmask64)0 : (((__mmask64)1<<(n-i))-1);
        s0=_mm512_dpbusd_epi32(s0,_mm512_maskz_xor_epi32((__mmask16)-1,_mm512_maskz_loadu_epi8(k,b+i),x),_mm512_maskz_loadu_epi8(k,a+i)); }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(s0,s1))-128*as;      /* b + 128 is unsigned */
#else
    (void)as; return sdot_n(n, a, b);
#endif
}
static float kv_absmax(int n, const float *x){
    int i=0; float mx=0;
#if defined(__AVX2__)
    const __m256 sg=_mm256_set1_ps(-0.0f); __m256 m=_mm256_setzero_ps(); float o[8];
    for(; i+8<=n; i+=8) m=_mm256_max_ps(_mm256_andnot_ps(sg,_mm256_loadu_ps(x+i)), m);      /* a NaN in x is passed over, as below */
    _mm256_storeu_ps(o,m); for(int k=0;k<8;k++) if(o[k]>mx) mx=o[k];
#elif KV_A64
    float32x4_t m0=vdupq_n_f32(0), m1=m0;
    for(; i+8<=n; i+=8){ m0=vmaxnmq_f32(m0,vabsq_f32(vld1q_f32(x+i))); m1=vmaxnmq_f32(m1,vabsq_f32(vld1q_f32(x+i+4))); }      /* maxnm passes a NaN over too */
    mx=vmaxnmvq_f32(vmaxnmq_f32(m0,m1));
#endif
    for(; i<n; i++){ float a=fabsf(x[i]); if(a>mx) mx=a; }
    return mx;
}
static void kv_round16(int n, const float *x, float u, int16_t *w){
    int i=0;
#if defined(__AVX2__)
    for(const __m256 vu=_mm256_set1_ps(u); i+16<=n; i+=16)
        _mm256_storeu_si256((__m256i*)(w+i), _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i),vu)), _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i+8),vu))), 0xD8));
#elif KV_A64
    for(; i+8<=n; i+=8) vst1q_s16(w+i, vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+i),u))), vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+i+4),u)))));
#endif
    for(; i<n; i++) w[i]=(int16_t)lrintf(x[i]*u);
}
static float kv_w16(int n, const float *x, int big, int16_t *w){         /* w = x * u, such that sum |w| * big fits 32 bits; returns 1/u */
    const float mx=kv_absmax(n, x);
    float top=2.1e9f/((float)big*(float)n); if(top>32767.0f) top=32767.0f;
    const float u = mx>0 ? top/mx : 0.0f; kv_round16(n, x, u, w);
    return u>0 ? 1.0f/u : 0.0f;
}
static void kv_sh_hq(const KciVec *v, const float *qf, int16_t *w, KvHq *h);
static float kv_sh_dot(const KciVec *v, const KvHq *h, uint32_t i);
static inline int32_t kv_dot_i16i8(int dim, const int16_t *a, const int8_t *b){
    int i=0; int32_t s=0;
#if defined(__AVX512BW__)
    { __m512i a5=_mm512_setzero_si512();
      for(; i+32<=dim; i+=32) a5=_mm512_add_epi32(a5,_mm512_madd_epi16(_mm512_loadu_si512((const void*)(a+i)), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(b+i)))));
      s=_mm512_reduce_add_epi32(a5); }
#elif defined(__AVX2__)
    __m256i s0=_mm256_setzero_si256(), s1=s0;
    for(; i+32<=dim; i+=32){
        s0=_mm256_add_epi32(s0,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a+i)),    _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+i)))));
        s1=_mm256_add_epi32(s1,_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a+i+16)), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+i+16))))); }
    s0=_mm256_add_epi32(s0,s1);
    __m128i h=_mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0,1));
    h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0x4E)); h=_mm_add_epi32(h,_mm_shuffle_epi32(h,0xB1)); s=_mm_cvtsi128_si32(h);
#elif KV_A64
    { int32x4_t t0=vdupq_n_s32(0), t1=t0, t2=t0, t3=t0;
      for(; i+16<=dim; i+=16){ const int8x16_t c=vld1q_s8(b+i); const int16x8_t x=vld1q_s16(a+i), x2=vld1q_s16(a+i+8), y=vmovl_s8(vget_low_s8(c)), y2=vmovl_high_s8(c);
        t0=vmlal_s16(t0,vget_low_s16(x),vget_low_s16(y));   t1=vmlal_high_s16(t1,x,y);
        t2=vmlal_s16(t2,vget_low_s16(x2),vget_low_s16(y2)); t3=vmlal_high_s16(t3,x2,y2); }
      s=vaddvq_s32(vaddq_s32(vaddq_s32(t0,t1),vaddq_s32(t2,t3))); }
#endif
    for(; i<dim; i++) s+=(int32_t)a[i]*b[i];
    return s;
}
/* the query as the rows of vh want it; w: room for KV_HQ_N(v) values */
static inline KvHq kv_hq(const KciVec *v, const float *qf, int16_t *w){
    KvHq h={ qf, w, 0, 0, 0, 0 };
    if(v->sh){ kv_sh_hq(v, qf, w, &h); return h; }
    if(v->vhb){ const int D=v->dim; const float *m=v->vhb, *g=m+D; float mx=0, off=0;
        for(int d=0;d<D;d++){ off+=qf[d]*m[d]; float a=fabsf(qf[d]*g[d]); if(a>mx) mx=a; }
        float top=2.1e9f/(127.0f*(float)D); if(top>32767.0f) top=32767.0f;      /* the sum fits 32 bits whatever the row is */
        const float u = mx>0 ? top/mx : 0.0f;
        int d=0;
#if defined(__AVX2__)
        for(const __m256 vu=_mm256_set1_ps(u); d+16<=D; d+=16){
            __m256i a=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(qf+d),  _mm256_loadu_ps(g+d)),  vu));
            __m256i b=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(qf+d+8),_mm256_loadu_ps(g+d+8)),vu));
            _mm256_storeu_si256((__m256i*)(w+d), _mm256_permute4x64_epi64(_mm256_packs_epi32(a,b), 0xD8)); }
#endif
        for(; d<D; d++) w[d]=(int16_t)lrintf(qf[d]*g[d]*u);
        h.off=off; h.k = u>0 ? 1.0f/u : 0.0f; }
    return h;
}
static inline const char *kv_vh_row(const KciVec *v, uint32_t i){ return (const char*)v->vh + (size_t)i*KV_VH_RB(v); }
#ifndef KV_RR_AHEAD
#define KV_RR_AHEAD 8
#endif
#define KV_PF_SPAN(p, n) do{ const char *p_=(const char*)(p); const size_t n_=(n); for(size_t o_=0;o_<n_;o_+=64) __builtin_prefetch(p_+o_); __builtin_prefetch(p_+n_-1); }while(0)
#define KV_VH_PF(v, i) do{ KV_PF_SPAN(kv_vh_row((v),(i)), KV_VH_RB(v)); if((v)->sh) KV_PF_SPAN((v)->sh->p8+(size_t)(i)*(v)->sh->cd, (size_t)(v)->sh->cd); }while(0)
#define KV_VF_PF(v, i) KV_PF_SPAN((v)->vf+(size_t)(i)*(v)->dim, (size_t)(v)->dim*sizeof(float))
static inline float kv_vh_dot(const KciVec *v, const KvHq *h, uint32_t i){
    if(v->sh) return kv_sh_dot(v, h, i);
    const char *r=kv_vh_row(v,i);
    if(!v->vhb) return hdot(v->dim, h->qf, (const uint16_t*)r);
    float f; memcpy(&f, r+v->dim, sizeof f);
    return h->off + h->k*f*(float)kv_dot_i16i8(v->dim, h->w, (const int8_t*)r);
}
#define KV_ADC(v) (!((v)->keepf && (v)->vf) && !(v)->vh && !(v)->so && (v)->vq)
static inline float kv_adc(const KciVec *v, const float *qf, const int8_t *c){
    float s=0, n=0;
    for(int d=0;d<v->dim;d++){ float x=(float)c[d]; s+=qf[d]*x; n+=x*x; }
    return n>0 ? s/sqrtf(n) : 0.0f;
}
/* the query kv_adc compares with the codes: uq itself, or (KV_CL) uq in the codes' transform, written to buf */
static inline const float *kv_adc_q(const KciVec *v, const float *uq, float *buf){
    if(!KV_CL(v)) return uq;
    kv_cl_q(v, uq, buf); return buf;
}
static int kv_he_desc(const void *a, const void *b){ float x=((const He*)a)->d, y=((const He*)b)->d; return x>y ? -1 : x<y ? 1 : 0; }
/* encode a query: L2-normalize into tmp, then global SQ into signed int8 code. */
static void enc_query(const KciVec *v, const float *query, float *tmp, int8_t *code){
    l2norm(v->dim, query, tmp);
    sq_encode_q(v, tmp, code);
}

static int kv_search_(KciVec *v, const float *query, int k, int ef,
                      uint64_t *out_ids, float *out_scores){
    if(!v || !v->built) return -1;
    if(k<1) k=1; if(ef<k) ef=k;
    int8_t *q = malloc(v->dim);
    float *tmp = malloc((size_t)v->dim*sizeof(float));
    enc_query(v, query, tmp, q);
    Scr s; scr_init(&s, v->gN, ef+16);
    int no;
    if(KV_ADC(v)){
        int m=search_collect(v, q, ef, &s); He *t=s.tmp; float ab[v->dim]; const float *aq=kv_adc_q(v, tmp, ab);
        for(int i=0;i<m;i++) t[i].d = -kv_adc(v, aq, vrow(v, t[i].id));
        no = emit_topk(v, t, m, k, 1.0f, out_ids, out_scores); }
    else no = search_with_scr(v, q, k, ef, &s, out_ids, out_scores);
    scr_free(&s); free(q); free(tmp);
    return no;
}
static int kci_vec_search_0(KciVec *v, const float *query, int k, int ef,
                   uint64_t *out_ids, float *out_scores){
    if(v && v->so) return -1;
    if(v && v->l2){
        if(!v->built) return -1;
        float *b=malloc((size_t)v->dim*sizeof(float)); if(!b) return -1;
        double qn2=kv_l2_query(v, query, b);
        int r=kv_search_(v, b, k, ef, out_ids, out_scores);
        if(KV_CL(v)) kv_sc8=1;
        kv_l2_scores(v, r, out_scores, qn2);
        kv_wipe(b, (size_t)v->dim*sizeof(float)); free(b);
        return r; }
    return kv_search_(v, query, k, ef, out_ids, out_scores);
}

/* reusable per-thread searcher: amortizes the visited-set allocation */
struct KciVecSearcher { int jmode;
                        int uniq; int nofill; KciVec *v; Scr s; int8_t *q; float *qf; void *ivf; int rerank_i8; KciVecFilter filt; void *fctx; int dim; float gap; int minp; float *l2q; uint32_t *lseed; int lseedcap; int8_t *lq8; int lseedR; int lpages; int lhot; int band; };   /* lseedR: kci_vec_searcher_set_learned_seeds */
static int kv_l2_qs(KciVecSearcher *s, const float **q, double *qn2){
    if(!s || !s->v->l2 || !s->l2q || *q==s->l2q) return 0;
    if(s->v->l2==2 && !s->v->ipm) return 0;
    *qn2 = kv_l2_query(s->v, *q, s->l2q); *q = s->l2q;
    return 1;
}
static int kci_vec_search_ivf_filtered_0(KciVecSearcher *s, const float *query, int k, int nprobe, int rerank_n,
                                KciVecFilter filt, void *ctx, uint64_t *out_ids, float *out_scores){
    if(!s) return -1;
    s->filt=filt; s->fctx=ctx;
    int r=kci_vec_search_ivf(s, query, k, nprobe, rerank_n, out_ids, out_scores);
    s->filt=NULL; s->fctx=NULL;
    return r;
}
int kci_vec_searcher_set_rerank_int8(KciVecSearcher *s, int on){ if(!s) return -1; s->rerank_i8 = on?1:0; return 0; }
int kci_vec_searcher_set_eps(KciVecSearcher *s, float eps){ if(!s || !(eps==eps)) return -1; s->s.eps = eps>0 ? eps : 0; return 0; }
int kci_vec_searcher_set_qg(KciVecSearcher *s, int on){ if(!s) return -1; if(on>0 && !s->v->qg) return -2; s->s.use_qg = on<0 ? -1 : (on?1:0); return 0; }
/* the three below apply to the quantized graph with kci_vec_searcher_set_qg_exact on; see kci_vec.h */
int kci_vec_searcher_set_qg_stop(KciVecSearcher *s, int n){ if(!s || n<0 || n>4096) return -1; s->s.qstop=n; return 0; }
int kci_vec_searcher_set_qg_slack(KciVecSearcher *s, float slack){ if(!s || !(slack>=0) || slack>0.1f) return -1; s->s.qslk=slack; return 0; }
int kci_vec_searcher_set_rerank_band(KciVecSearcher *s, int band){ if(!s || band<0 || band>64) return -1; s->band=band; return 0; }
int kci_vec_searcher_set_qg_exact(KciVecSearcher *s, int on){ if(!s) return -1; s->s.qgx = on<0 ? -1 : (on==2 ? 2 : (on?1:0)); return 0; }
int kci_vec_searcher_set_probe_gap(KciVecSearcher *s, float gap, int min_probe){
    if(!s || !(gap==gap)) return -1;
    s->gap = gap>0 ? gap : 0; s->minp = min_probe>1 ? min_probe : 1; return 0; }
KciVecSearcher *kci_vec_searcher_new(KciVec *v){
    if(!v) return NULL;
    KciVecSearcher *s = calloc(1, sizeof(KciVecSearcher));
    if(!s) return NULL;
    s->v = v;
    scr_init(&s->s, v->gN ? v->gN : v->count, v->efc+16);
    s->s.use_qg=-1; s->s.qgx=-1; s->s.qslk=0; s->s.qstop=0;
    s->dim = v->dim;
    s->q = malloc(v->dim);
    s->qf = malloc((size_t)v->dim*sizeof(float));
    if(v->l2) s->l2q = malloc((size_t)v->dim*sizeof(float));
    if(!scr_ok(&s->s) || !s->q || !s->qf || (v->l2 && !s->l2q)){ kci_vec_searcher_free(s); return NULL; }
    s->s.qf = s->qf;
    return s;
}
void kci_vec_searcher_free(KciVecSearcher *s){
    if(!s) return;
    kv_wipe(s->q, (size_t)s->dim); kv_wipe(s->qf, (size_t)s->dim*sizeof(float));
    if(s->l2q){ kv_wipe(s->l2q, (size_t)s->dim*sizeof(float)); free(s->l2q); }
    scr_free(&s->s); free(s->q); free(s->qf); free(s->lseed); free(s->lq8);
    if(s->ivf) kv_ivf_scr_free(s->ivf);
    free(s);
}
static int kv_search_r_(KciVecSearcher *s, const float *query, int k, int ef,
                        uint64_t *out_ids, float *out_scores){
    if(!s || !s->v->built) return -1;
    if(k<1) k=1; if(ef<k) ef=k;
    enc_query(s->v, query, s->qf, s->q);
    if(KV_ADC(s->v)){
        KciVec *v=s->v; int m=search_collect(v, s->q, ef, &s->s); He *t=s->s.tmp; float ab[v->dim]; const float *aq=kv_adc_q(v, s->qf, ab);
        for(int i=0;i<m;i++) t[i].d = -kv_adc(v, aq, vrow(v, t[i].id));
        return emit_topk(v, t, m, k, 1.0f, out_ids, out_scores); }
    return search_with_scr(s->v, s->q, k, ef, &s->s, out_ids, out_scores);
}

#define KV_JG_F  6
#define KV_JG_NC 16
#define KV_JG_NW 7
typedef struct KvJudge { int ef0, k, on, wmax; float target, gain, rec;
                         float mu[KV_JG_F], sd[KV_JG_F], w[2*KV_JG_F+1], cut[KV_JG_NC-1]; int width[KV_JG_NC]; } KvJudge;
static int kv_jg_score(KciVecSearcher *s, int first){
    KciVec *v=s->v; Scr *S=&s->s; int m=S->W.n;
    if(m>S->tmpcap){ He *nt=realloc(S->tmp,sizeof(He)*(size_t)m); if(!nt) return 0; S->tmp=nt; S->tmpcap=m; }
    memcpy(S->tmp, S->W.a, sizeof(He)*(size_t)m); He *t=S->tmp;
    if(first){ S->jhuse = m<=200; if(S->jhuse) memset(S->jhid, 0xFF, sizeof S->jhid); }
    const int look = !first && S->jhuse; const size_t rb = v->vh ? KV_VH_RB(v) : (size_t)v->dim*sizeof(float);
    int16_t hw[KV_HQ_N(v)]; const KvHq hq=kv_hq(v, s->qf, hw);
    for(int i=0;i<m;i++){ uint32_t id=t[i].id; unsigned p=(id*2654435761u)>>23; t[i].d=2.0f;      /* 2 = not scored yet */
        if(look){ while(S->jhid[p]!=0xFFFFFFFFu){ if(S->jhid[p]==id){ t[i].d=S->jhsc[p]; break; } p=(p+1)&511; } }
        if(t[i].d==2.0f){ const char *r = v->vh ? kv_vh_row(v, id) : (const char*)(v->vf + (size_t)id*v->dim);
            for(size_t o=0;o<rb;o+=64) __builtin_prefetch(r+o); } }
    for(int i=0;i<m;i++){ uint32_t id=t[i].id;
        if(t[i].d!=2.0f) continue;
        t[i].d = v->vh ? -kv_vh_dot(v, &hq, id) : -fdot(v->dim, s->qf, v->vf + (size_t)id*v->dim);
        if(first && S->jhuse){ unsigned p=(id*2654435761u)>>23; while(S->jhid[p]!=0xFFFFFFFFu) p=(p+1)&511; S->jhid[p]=id; S->jhsc[p]=t[i].d; } }
    return m;
}
#define KV_PLAT_MAX 16384
static int kv_unresolved(const KciVec *v, const He *a, int n, int k){
    float w=a[0].d; for(int i=1;i<n;i++) if(a[i].d>w) w=a[i].d;
    w -= 0.8f*v->gs;
    int c=0; for(int i=0;i<n && c<k;i++) c += a[i].d<w;
    return c<k;
}
static int kv_plateau(const KciVec *v, const He *a, int n, int k, int ef){
    return n>=ef && ef>=2*k && ef<KV_PLAT_MAX && kv_unresolved(v, a, n, k);
}
static int kv_jg_first(KciVecSearcher *s, int ef0){
    KciVec *v=s->v; Scr *S=&s->s;
    if(scr_fit(S, v->gN)!=0) return 0;
    uint32_t ep=v->ep;
    for(int l=v->maxlevel;l>0;l--){ search_layer(v,s->q,ep,1,l,S); ep=hp_top(&S->W).id; }
    sl_go(v,s->q,ep,ef0,0,S,0,1);
    return kv_jg_score(s, 1);
}
/* go on to width ef: W becomes the ef best of every row scored so far, the rows that were beyond the old bound join C */
static int kv_jg_more(KciVecSearcher *s, int ef){
    KciVec *v=s->v; Scr *S=&s->s; Heap *W=&S->W;
    W->n=0;
    for(int i=0;i<S->jn;i++){ He e=S->jl[i]; if(W->n<ef) hp_push(W,e.d,e.id); else if(e.d<hp_top(W).d) hp_replace_top(W,e.d,e.id); }
    for(int i=0;i<S->jrn;i++) hp_push(&S->C, S->jr[i].d, S->jr[i].id);
    S->jrn=0;
    sl_go(v,s->q,0,ef,0,S,1,1);
    return kv_jg_score(s, 0);
}
/* the six signs of a first pass. t[0..m): its candidates with float scores; qn2: |q|^2 in the caller's space (L2),
 * qlen: the query's length. 0, or -1 when the pass came back with fewer than ef0 rows */
static int kv_jg_signs(const KciVec *v, const He *t, int m, int k, int ef0, double qn2, double qlen, float *f){
    float d[256];
    if(m<ef0 || ef0>256 || k<2 || ef0<=k) return -1;
    for(int i=0;i<ef0;i++) d[i] = -t[i].d;                       /* cosine */
    if(v->l2==1){ kv_l2_scores(v, ef0, d, qn2); for(int i=0;i<ef0;i++) d[i]=sqrtf(d[i]>0?d[i]:0); }
    else for(int i=0;i<ef0;i++) d[i]=1.0f-d[i];
    for(int i=0;i<ef0;i++) if(!(d[i]>1e-9f)) d[i]=1e-9f;
    for(int i=1;i<ef0;i++){ float x=d[i]; int j=i; while(j>0 && d[j-1]>x){ d[j]=d[j-1]; j--; } d[j]=x; }
    double a=0; for(int i=0;i<ef0-1;i++) a+=log((double)d[i]/d[ef0-1]);
    a/=(double)(ef0-1); if(a>-1e-9) a=-1e-9;
    f[0]=logf(d[0]); f[1]=logf(d[k-1]/d[0]+1e-9f); f[2]=logf((d[ef0-1]-d[k-1])/d[k-1]+1e-6f);
    f[3]=logf((d[k-1]-d[k/2])/d[k-1]+1e-6f); f[4]=(float)(-1.0/a); f[5]=(float)log(qlen+1e-9);
    return 0;
}
static inline double kv_jg_z(const KvJudge *g, const float *f, int j){
    double z=((double)f[j]-g->mu[j])/g->sd[j]; return z>4.0 ? 4.0 : (z<-4.0 ? -4.0 : z); }
static double kv_jg_est(const KvJudge *g, const float *f){
    double p=g->w[2*KV_JG_F];
    for(int j=0;j<KV_JG_F;j++){ double z=kv_jg_z(g,f,j); p += g->w[j]*z + g->w[KV_JG_F+j]*z*z; }
    return p;
}
static int kv_jg_class(const KvJudge *g, double p){ int c=0; while(c<KV_JG_NC-1 && p>g->cut[c]) c++; return c; }
/* |q|^2 in the caller's space from the engine's query (L2: [q s, 1/lam, 0]) and the query's length */
static void kv_jg_qlen(const KciVec *v, const float *query, double *qn2, double *qlen){
    double n2=0; for(int d=0;d<v->dim;d++) n2+=(double)query[d]*query[d];
    *qn2=0; *qlen=sqrt(n2);
    if(v->l2==1){ double q2=(n2-1.0/((double)v->l2lam*v->l2lam))/((double)v->l2s*v->l2s); if(q2<0) q2=0; *qn2=q2; *qlen=sqrt(q2); }
}
/* the search of kv_search_rerank_ with the width judged (enc_query is done). -9 = not for this call: the usual path */
static int kv_jg_search(KciVecSearcher *s, const float *query, int k, uint64_t *out_ids, float *out_scores){
    KciVec *v=s->v; const KvJudge *g=v->jg;
    if(!g || !g->on || k>g->k || v->so || v->l2==2 || (s->s.use_qg && v->qg) || s->s.eps>0 || s->filt || s->s.nseeds
       || (!v->vf && !v->vh) || v->gN<(uint32_t)g->ef0*4) return -9;
    int m=kv_jg_first(s, g->ef0); float f[KV_JG_F]; double qn2, qlen;
    kv_jg_qlen(v, query, &qn2, &qlen);
    int w = kv_jg_signs(v, s->s.tmp, m, g->k, g->ef0, qn2, qlen, f)==0 ? g->width[kv_jg_class(g, kv_jg_est(g, f))] : g->wmax;
    if(w>g->ef0) m=kv_jg_more(s, w); else w=g->ef0;
    while(kv_plateau(v, s->s.W.a, s->s.W.n, k, w)){ w = w*2<KV_PLAT_MAX ? w*2 : KV_PLAT_MAX; m=kv_jg_more(s, w); }
    kv_refine_close(v, s->qf, s->s.tmp, m, k);
    return emit_topk(v, s->s.tmp, m, k, 1.0f, out_ids, out_scores);
}

static int kv_search_rerank_(KciVecSearcher *s, const float *query, int k, int ef,
                             int rerank_n, uint64_t *out_ids, float *out_scores){
    if(!s || !s->v->built) return -1;
    KciVec *v=s->v;
    int jm=s->jmode; s->jmode=0;
    if((!v->keepf || !v->vf) && !v->vh)     /* no retained floats → plain SQ8 search */
        return kci_vec_search_r(s, query, k, ef, out_ids, out_scores);
    if(k<1) k=1;
    if(rerank_n<k) rerank_n=k;
    if(ef<rerank_n) ef=rerank_n;
    if(v->so){
        if(!(s->s.use_qg && v->qg)) return -1;      /* the plain graph is gone */
        if(!kv_qg_has_short(v) && rerank_n<ef) rerank_n=ef; }   /* no short rows: a narrow pass would need the int8 rows to pick its rows */
    enc_query(v, query, s->qf, s->q);       /* s->qf = unit query; s->q = code */
    if(jm){ int jr=kv_jg_search(s, query, k, out_ids, out_scores); if(jr!=-9) return jr; }
    int m;
    if(s->s.use_qg && v->qg){ int sd = scr_fit(&s->s, v->gN)==0 && kv_ipl_seed(v, s->q, &s->s);
        m = kv_qg_collect(v, &s->s, s->q, ef, rerank_n<ef ? 2 : 0); if(sd){ s->s.seeds=NULL; s->s.nseeds=0; } }
    else m = search_collect(v, s->q, ef, &s->s);
    if(!(s->s.use_qg && v->qg))
        while(kv_plateau(v, s->s.tmp, m, k, ef)){ ef = ef*2<KV_PLAT_MAX ? ef*2 : KV_PLAT_MAX; rerank_n=ef; m=search_collect(v, s->q, ef, &s->s); }
    He *t=s->s.tmp;
    int16_t hw[KV_HQ_N(v)]; const KvHq hq=kv_hq(v, s->qf, hw);
    if(s->band>0 && s->s.use_qg && v->qg && s->s.qgx==1 && k>s->band && m>=k){
        const int bd=s->band, lo=k-bd, n2 = m<k+bd ? m : k+bd; double sxx=0, sxy=0;
        if(m>n2) select_smallest(t, m, n2);
        select_smallest(t, n2, lo);
        const size_t rb = v->vh ? KV_VH_RB(v) : (size_t)v->dim*sizeof(float);
        for(int i=lo;i<n2;i++){ const char *r = v->vh ? kv_vh_row(v, t[i].id) : (const char*)(v->vf + (size_t)t[i].id*v->dim);
            for(size_t o=0;o<rb;o+=64) __builtin_prefetch(r+o); }
        for(int i=lo;i<n2;i++){ const double x=t[i].d;
            t[i].d = v->vh ? -kv_vh_dot(v, &hq, t[i].id) : -fdot(v->dim, s->qf, v->vf + (size_t)t[i].id*v->dim);
            sxx+=x*x; sxy+=x*t[i].d; }
        /* both are dot products with the query, so one factor and no offset */
        const double a = sxx>0 && sxy>0 ? sxy/sxx : 1.0;
        for(int i=0;i<lo;i++) t[i].d=(float)(a*t[i].d);
        return emit_topk(v, t, n2, k, 1.0f, out_ids, out_scores); }
    while(m>rerank_n){ select_smallest(t, m, rerank_n);
        if(rerank_n<2*k || (s->s.use_qg && v->qg) || !kv_unresolved(v, t, rerank_n, k)){ m=rerank_n; break; }
        rerank_n*=2; }
    if(v->vh){
        for(int i=0;i<m && i<KV_RR_AHEAD;i++) KV_VH_PF(v, t[i].id);
        for(int i=0;i<m;i++){ if(i+KV_RR_AHEAD<m) KV_VH_PF(v, t[i+KV_RR_AHEAD].id); t[i].d = -kv_vh_dot(v, &hq, t[i].id); }
        return emit_topk(v, t, m, k, 1.0f, out_ids, out_scores); }
    for(int i=0;i<m && i<KV_RR_AHEAD;i++) KV_VF_PF(v, t[i].id);
    for(int i=0;i<m;i++){ if(i+KV_RR_AHEAD<m) KV_VF_PF(v, t[i+KV_RR_AHEAD].id); t[i].d = -fdot(v->dim, s->qf, v->vf + (size_t)t[i].id*v->dim); }
    kv_refine_close(v, s->qf, t, m, k);
    return emit_topk(v, t, m, k, 1.0f, out_ids, out_scores);   /* top-k live by float score */
}

/* ── filtered search: traverse through all nodes, collect only matching ──── */
typedef int (*KciVecFilter)(uint64_t id, void *ctx);
static inline int node_ok(KciVec *v, uint32_t id, KciVecFilter filt, void *ctx){
    if(v->dead && v->dead[id]) return 0;
    return filt ? filt(v->vid[id], ctx) : 1;
}
static int he_cmp(const void *a, const void *b){ float x=((const He*)a)->d, y=((const He*)b)->d; return (x>y)-(x<y); }
static int kv_ipl_seed_f(KciVec *v, const int8_t *q, Scr *s, KciVecFilter filt, void *ctx, int budget){
    if(!v->ipl || !v->nipl || s->nseeds) return 0;
    uint32_t n=v->nipl;
    if((int)n>s->tmpcap){ He *nt=realloc(s->tmp,sizeof(He)*(size_t)n); if(!nt) return 0; s->tmp=nt; s->tmpcap=(int)n; }
    He *t=s->tmp; uint32_t m=0;
    for(uint32_t j=0;j<n;j++){ uint32_t r=v->ipl[j]; if(r>=v->gN) continue; t[m].d=vdist(v,q,vrow(v,r)); t[m].id=r; m++; }
    int got=0, asked=0;
    for(uint32_t off=0; off<m && got<64 && asked<budget; ){
        int c = m-off<256 ? (int)(m-off) : 256;
        select_smallest(t+off, (int)(m-off), c); qsort(t+off, (size_t)c, sizeof(He), he_cmp);
        for(int i=0;i<c && got<64 && asked<budget;i++){ asked++; if(node_ok(v,t[off+i].id,filt,ctx)) s->ipsd[got++]=t[off+i].id; }
        off+=(uint32_t)c; }
    if(!got) return 0;
    s->seeds=s->ipsd; s->nseeds=got; return 1;
}
/* Route through the upper layers unfiltered, then explore the base layer pushing
 * every reachable node onto the frontier C but only filter-passing nodes into the
 * result heap W. `budget` caps base-layer distance evals (selective-filter guard).
 * Returns the matches (unsorted) in s->tmp; the caller selects the top-k. */
static int search_collect_filtered(KciVec *v, const int8_t *q, int ef, Scr *s,
                                   KciVecFilter filt, void *ctx, int budget){
    if(scr_fit(s, v->gN)!=0) return 0;
    Heap *C=&s->C, *W=&s->W; uint32_t ep=v->ep; int L=v->maxlevel;
    for(int l=L;l>0;l--){ search_layer(v,q,ep,1,l,s); ep=hp_top(W).id; }
    scr_next(s); C->n=0; W->n=0; int vis=0;
    const float gs2=v->gs*v->gs, k1=(s->eps>0) ? 1.0f+s->eps : 0.0f;
    float d0=vdist(v,q,vrow(v,ep)); visited(s,ep); vis++;
    hp_push(C,d0,ep);
    if(node_ok(v,ep,filt,ctx)) hp_push(W,d0,ep);
    for(int i=0;i<s->nseeds;i++){ uint32_t nb=s->seeds[i]; if(nb>=v->gN || visited(s,nb)) continue;
        float d=vdist(v,q,vrow(v,nb)); vis++; hp_push(C,d,nb);
        if(node_ok(v,nb,filt,ctx)){ if(W->n<ef) hp_push(W,d,nb); else if(d<hp_top(W).d) hp_replace_top(W,d,nb); } }
    while(C->n){
        He c=hp_top(C); hp_pop(C);
        if(c.d>sl_bound(W,ef,k1,gs2)) break;
        if(vis>=budget) break;
        uint32_t *lk=g_links(v,c.id,0);
        uint32_t cnt=__atomic_load_n(&lk[0], __ATOMIC_ACQUIRE);
        float bound=sl_bound(W,ef,k1,gs2);
        for(uint32_t e=1;e<=cnt;e++){
            uint32_t nb=KV_LK_GET(&lk[e]); if(nb>=v->gN) continue;
            if(visited(s,nb)) continue;
            float d=vdist(v,q,vrow(v,nb)); vis++;
            if(d<bound){
                hp_push(C,d,nb);
                if((W->n<ef || d<hp_top(W).d) && node_ok(v,nb,filt,ctx)){ if(W->n<ef) hp_push(W,d,nb); else hp_replace_top(W,d,nb); bound=sl_bound(W,ef,k1,gs2); }
            }
            if(vis>=budget) break;
        }
    }
    int m=W->n;
    if(m>s->tmpcap){ He *nt=realloc(s->tmp,sizeof(He)*(size_t)m); if(!nt) return 0; s->tmp=nt; s->tmpcap=m; }
    memcpy(s->tmp, W->a, sizeof(He)*(size_t)m);   /* unsorted: the caller selects top-k */
    return m;
}

static int kv_search_filtered_(KciVecSearcher *s, const float *query, int k, int ef,
                               int rerank_n, KciVecFilter filt, void *ctx,
                               uint64_t *out_ids, float *out_scores){
    if(!s || !s->v->built) return -1;
    if(!filt) return kci_vec_search_rerank(s, query, k, ef, rerank_n, out_ids, out_scores);
    KciVec *v=s->v; if(k<1)k=1; if(ef<k)ef=k;
    enc_query(v, query, s->qf, s->q);
    int budget = ef*64; if(budget<4096) budget=4096;
    int reranked = rerank_n>0 && ((v->keepf && v->vf) || v->vh);
    if(v->so && !(s->s.use_qg && v->qg && reranked)) return -1;
    int m, sd = scr_fit(&s->s, v->gN)==0 && kv_ipl_seed_f(v, s->q, &s->s, filt, ctx, budget);
    if(s->s.use_qg && v->qg && scr_fit(&s->s, v->gN)==0){
        s->s.filt=filt; s->s.fctx=ctx; s->s.fbudget=budget;
        m = kv_qg_collect(v, &s->s, s->q, ef, reranked ? 0 : 1);
        s->s.filt=NULL; s->s.fctx=NULL; }
    else m = search_collect_filtered(v, s->q, ef, &s->s, filt, ctx, budget);
    if(sd){ s->s.seeds=NULL; s->s.nseeds=0; }
    He *t=s->s.tmp;
    if(reranked){ if(v->vh){ int16_t hw[KV_HQ_N(v)]; const KvHq hq=kv_hq(v, s->qf, hw);
                           for(int i=0;i<m;i++){ if(i+KV_RR_AHEAD<m) KV_VH_PF(v, t[i+KV_RR_AHEAD].id); t[i].d = -kv_vh_dot(v, &hq, t[i].id); } }
                  else { for(int i=0;i<m;i++) t[i].d = -fdot(v->dim, s->qf, v->vf + (size_t)t[i].id*v->dim);
                         kv_refine_close(v, s->qf, t, m, k); } }
    else if(KV_ADC(v)){ float ab[v->dim]; const float *aq=kv_adc_q(v, s->qf, ab);
        reranked=1; for(int i=0;i<m;i++) t[i].d = -kv_adc(v, aq, vrow(v, t[i].id)); }
    float invgs2 = (v->gs>0) ? 1.0f/(v->gs*v->gs) : 1.0f;
    int no=0;
    for(int slot=0; slot<m && no<k; slot++){
        int mi=slot; for(int j=slot+1;j<m;j++) if(t[j].d<t[mi].d || (t[j].d==t[mi].d && v->vid[t[j].id]<v->vid[t[mi].id])) mi=j;
        He x=t[slot]; t[slot]=t[mi]; t[mi]=x;            /* W already filter+live only */
        out_ids[no]=v->vid[t[slot].id];
        if(out_scores) out_scores[no]= reranked ? -t[slot].d : -t[slot].d*invgs2;
        no++;
    }
    return no;
}

#define KV_IVF_T 0.2
#define KV_LOWDIM 32
#define KV_LOWDIM_T (35.0f/64.0f)
#define KV_LUT_TOP 63
#define KV_PF_NEXT 1024
#define KV_SEL_B 256
#define KV_SOAR_DEFAULT 0.0f

typedef struct { uint32_t n, capb; uint8_t *codes; uint32_t *ids; int own; int8_t *U; int32_t *usum; float uscale, cscale; } KvList;
struct KvIvf {
    int nlist, M, nlistp, D4;
    uint32_t nmax;
    int D;
    double eta;
    int dp; float avqt;
    float soar;
    int d1; float *R, *cent1;
    int lr; size_t bb;
    int ld, LD4;       /* dims the low-rank bases live in (d1 when the residuals are projected first, else dim) and ld/4 rounded up */
    uint8_t *arena; uint32_t *arena_ids;   /* all lists side by side as built / loaded (one walk per list) */
    float *cent;       /* nlist x dim, unit */
    float *pq;
    int8_t *c8;
    int32_t *c8sum;    /* 128 * sum of codes, per centroid */
    float c8scale;
    KvList *lists;
    int ro;
    uint32_t *far, nfar, farcap, farbn; uint8_t *farbit; float farT;
};

static void kv_ivf_free(struct KvIvf *f){
    if(!f) return;
    if(f->ro){ free(f->far); free(f->farbit); free(f->cent1); free(f->lists); free(f->c8); free(f->c8sum); free(f); return; }
    if(f->lists) for(int c=0;c<f->nlist;c++){ KvList *L=&f->lists[c];
        if(L->codes && L->capb) kv_wipe(L->codes, (size_t)L->capb * f->bb);
        if(L->own){ free(L->codes); free(L->ids); }
        if(L->U) kv_wipe(L->U, (size_t)(f->lr/16)*f->LD4*64);
        if(L->usum) kv_wipe(L->usum, (size_t)f->lr*sizeof(int32_t));
        free(L->U); free(L->usum); }
    free(f->arena); free(f->arena_ids);
    if(f->R) kv_wipe(f->R, (size_t)f->D*f->d1*sizeof(float));
    if(f->cent1) kv_wipe(f->cent1, (size_t)f->nlist*f->d1*sizeof(float));
    if(f->cent) kv_wipe(f->cent, (size_t)f->nlist*f->D*sizeof(float));
    if(f->pq) kv_wipe(f->pq, (size_t)(f->M+1)*32*sizeof(float));
    if(f->c8) kv_wipe(f->c8, (size_t)(f->nlistp/16)*f->D4*64);
    if(f->c8sum) kv_wipe(f->c8sum, (size_t)f->nlistp*sizeof(int32_t));
    free(f->far); free(f->farbit);
    free(f->R); free(f->cent1);
    free(f->lists); free(f->cent); free(f->pq); free(f->c8); free(f->c8sum); free(f);
}

/* tiny deterministic generator (no global rand state) */
static uint64_t kv_rng(uint64_t *s){ *s^=*s<<13; *s^=*s>>7; *s^=*s<<17; return *s; }

/* parallel for over [0,n) with the library's thread count */
typedef struct { void (*fn)(void*,size_t,size_t); void *ctx; size_t n; int T, t; } KvPar;
static void *kv_par_run(void *a){ KvPar *p=a; p->fn(p->ctx, p->n*(size_t)p->t/p->T, p->n*(size_t)(p->t+1)/p->T); return NULL; }
static void kv_par(size_t n, int threads, void (*fn)(void*,size_t,size_t), void *ctx){
    int T=default_threads(threads); if((size_t)T>n) T=n?(int)n:1;
    pthread_t th[64]; KvPar p[64];
    for(int t=0;t<T;t++){ p[t]=(KvPar){fn,ctx,n,T,t}; if(t) pthread_create(&th[t],NULL,kv_par_run,&p[t]); }
    kv_par_run(&p[0]);
    for(int t=1;t<T;t++) pthread_join(th[t],NULL);
}

/* derived tables for scoring the centroids */
static int kv_ivf_derive(struct KvIvf *f, int D){
    f->nlistp=(f->nlist+15)/16*16; f->D4=(D+3)/4;
    f->c8=calloc((size_t)(f->nlistp/16)*f->D4*64,1);
    f->c8sum=calloc(f->nlistp,sizeof(int32_t));
    if(!f->c8||!f->c8sum) return -1;
    float amax=0; for(size_t i=0;i<(size_t)f->nlist*D;i++) if(fabsf(f->cent[i])>amax) amax=fabsf(f->cent[i]);
    f->c8scale = amax>0 ? 127.0f/amax : 1.0f;
    for(int c=0;c<f->nlist;c++){ int g=c/16, l=c%16;
        for(int d=0;d<D;d++){ float x=f->cent[(size_t)c*D+d];
            int r=(int)lrintf(x*f->c8scale); int8_t v8=(int8_t)(r<-127?-127:(r>127?127:r));
            f->c8[(((size_t)g*f->D4+d/4)*16+l)*4+(d&3)]=v8; f->c8sum[c]+=128*v8; } }
    return 0;
}

static void kv_encode_res(const float *pq, int M, int dp, double eta, const float *x, const float *ce, int D, uint8_t *cd){
#define KV_PQ(m,k,j) pq[(m)*32+2*(k)+(j)]
    float r[2*M+2]; double p=0;
    for(int m=0;m<M;m++){
        int ia=dp*m, ib=(dp==2 && ia+1<D) ? ia+1 : -1;
        float x0=x[ia]-ce[ia], x1= ib>=0 ? x[ib]-ce[ib] : 0;
        float best=1e30f; int bi=0;
        for(int k=0;k<16;k++){ float a=x0-KV_PQ(m,k,0), b=x1-KV_PQ(m,k,1), e=a*a+b*b; if(e<best){ best=e; bi=k; } }
        cd[m]=(uint8_t)bi; r[2*m]=x0-KV_PQ(m,bi,0); r[2*m+1]=x1-KV_PQ(m,bi,1);
        p+=r[2*m]*x[ia]+(ib>=0 ? r[2*m+1]*x[ib] : 0);
    }
    if(eta<=1.0) return;
    for(int round=0; round<3; round++) for(int m=0;m<M;m++){
        int ia=dp*m, ib=(dp==2 && ia+1<D) ? ia+1 : -1;
        float u0=x[ia], u1= ib>=0 ? x[ib] : 0;
        int cur=cd[m]; float o0=r[2*m]+KV_PQ(m,cur,0), o1=r[2*m+1]+KV_PQ(m,cur,1);
        double pb=p-(r[2*m]*u0+r[2*m+1]*u1), best=1e300; int bi=cur;
        for(int k=0;k<16;k++){ double e0=o0-KV_PQ(m,k,0), e1=o1-KV_PQ(m,k,1), pp=pb+e0*u0+e1*u1;
            double L=e0*e0+e1*e1+(eta-1)*pp*pp; if(L<best){ best=L; bi=k; } }
        cd[m]=(uint8_t)bi; r[2*m]=o0-KV_PQ(m,bi,0); r[2*m+1]=o1-KV_PQ(m,bi,1);
        p=pb+r[2*m]*u0+r[2*m+1]*u1;
    }
#undef KV_PQ
}
static void kv_proj(const struct KvIvf *f, int D, const float *x, float *restrict y){
    const int d1=f->d1; const float *R=f->R; int j0=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(; j0+64<=d1; j0+=64){ __m256 a0=_mm256_setzero_ps(), a1=a0, a2=a0, a3=a0, a4=a0, a5=a0, a6=a0, a7=a0;
        for(int d=0;d<D;d++){ __m256 xd=_mm256_set1_ps(x[d]); const float *r=R+(size_t)d*d1+j0;
            a0=KV_FMADD256(xd,_mm256_loadu_ps(r),a0);    a1=KV_FMADD256(xd,_mm256_loadu_ps(r+8),a1);
            a2=KV_FMADD256(xd,_mm256_loadu_ps(r+16),a2); a3=KV_FMADD256(xd,_mm256_loadu_ps(r+24),a3);
            a4=KV_FMADD256(xd,_mm256_loadu_ps(r+32),a4); a5=KV_FMADD256(xd,_mm256_loadu_ps(r+40),a5);
            a6=KV_FMADD256(xd,_mm256_loadu_ps(r+48),a6); a7=KV_FMADD256(xd,_mm256_loadu_ps(r+56),a7); }
        _mm256_storeu_ps(y+j0,a0); _mm256_storeu_ps(y+j0+8,a1); _mm256_storeu_ps(y+j0+16,a2); _mm256_storeu_ps(y+j0+24,a3);
        _mm256_storeu_ps(y+j0+32,a4); _mm256_storeu_ps(y+j0+40,a5); _mm256_storeu_ps(y+j0+48,a6); _mm256_storeu_ps(y+j0+56,a7); }
    for(; j0+8<=d1; j0+=8){ __m256 a=_mm256_setzero_ps();
        for(int d=0;d<D;d++) a=KV_FMADD256(_mm256_set1_ps(x[d]),_mm256_loadu_ps(R+(size_t)d*d1+j0),a);
        _mm256_storeu_ps(y+j0,a); }
#endif
    for(int j=j0;j<d1;j++) y[j]=0;
    if(j0<d1) for(int d=0;d<D;d++){ float xd=x[d]; const float *r=R+(size_t)d*d1; for(int j=j0;j<d1;j++) y[j]+=xd*r[j]; }
}
/* codes of x in list c: on all dims, or (d1 > 0) on the projected residual */
static void kv_ivf_encode(const struct KvIvf *f, const float *x, int D, int c, uint8_t *cd){
    if(!f->d1){ kv_encode_res(f->pq, f->M, f->dp, f->eta, x, f->cent+(size_t)c*D, D, cd); return; }
    float y[f->d1]; kv_proj(f, D, x, y);
    kv_encode_res(f->pq, f->M, f->dp, f->eta, y, f->cent1+(size_t)c*f->d1, f->d1, cd);
}
static double kv_ivf_code_err(const struct KvIvf *f, const float *x, int D, int c, const uint8_t *cd){
    if(f->d1 || f->lr) return -1;
    const float *ce=f->cent+(size_t)c*D; double e=0;
    for(int m=0;m<f->M;m++){ int ia=f->dp*m, ib=(f->dp==2 && ia+1<D) ? ia+1 : -1; if(ia>=D) break;
        double a=(double)x[ia]-ce[ia]-f->pq[m*32+2*cd[m]]; e+=a*a;
        if(ib>=0){ double b2=(double)x[ib]-ce[ib]-f->pq[m*32+2*cd[m]+1]; e+=b2*b2; } }
    return e;
}
static int kv_far_mark(struct KvIvf *f, uint32_t r){             /* the bit of row r, the map grown to it */
    if(r>=f->farbn){ uint32_t nb=f->farbn ? f->farbn : 1024; while(nb<=r) nb*=2;
        uint8_t *nm=realloc(f->farbit,(size_t)nb/8+1); if(!nm) return -1;
        memset(nm+(f->farbn ? f->farbn/8+1 : 0),0,(size_t)nb/8+1-(f->farbn ? f->farbn/8+1 : 0)); f->farbit=nm; f->farbn=nb; }
    f->farbit[r>>3]|=(uint8_t)(1u<<(r&7)); return 0;
}
static int cmpf(const void *a, const void *b);
static int kv_u32cmp(const void *a, const void *b){ uint32_t x=*(const uint32_t*)a, y=*(const uint32_t*)b; return x<y ? -1 : x>y; }
static int kv_ivf_far(KciVec *v, struct KvIvf *f){
    free(f->far); free(f->farbit); f->far=NULL; f->farbit=NULL; f->nfar=f->farcap=f->farbn=0; f->farT=INFINITY;
    if(!v->vf || f->d1 || f->lr || !f->lists) return 0;
    size_t tot=0; for(int c=0;c<f->nlist;c++) tot+=f->lists[c].n;
    if(tot<64) return 0;
    float *e=malloc(tot*sizeof(float)), *es=malloc(tot*sizeof(float)); uint32_t *rw=malloc(tot*sizeof(uint32_t));
    if(!e || !es || !rw){ free(e); free(es); free(rw); return -1; }
    const int D=v->dim; size_t n=0; uint8_t cd[f->M+1];
    for(int c=0;c<f->nlist;c++){ const KvList *L=&f->lists[c];
        for(uint32_t j=0;j<L->n;j++){ uint32_t r=L->ids[j]; if(r==UINT32_MAX || r>=v->count) continue;
            const uint8_t *blk=L->codes+(size_t)(j/32)*f->bb; uint32_t jj=j%32;
            for(int m=0;m<f->M;m++){ uint8_t by=blk[(size_t)m*16+(jj&15)]; cd[m] = jj<16 ? (uint8_t)(by&15) : (uint8_t)(by>>4); }
            e[n]=(float)sqrt(kv_ivf_code_err(f, v->vf+(size_t)r*D, D, c, cd)); rw[n]=r; n++; } }
    int rc=0;
    if(n>=64){ memcpy(es,e,n*sizeof(float)); qsort(es,n,sizeof(float),cmpf);
        float T=4.0f*es[n*99/100];
        uint32_t cap=64+v->count/1024; if(cap>4096) cap=4096;
        f->farcap=cap;
        if(T>0){ f->farT=T; float lo=T;
            size_t over=0; for(size_t i=0;i<n;i++) over += e[i]>T;
            if(over>cap) lo=es[n-cap];                  /* more than cap: the cap largest (ties may add a few, cut below) */
            f->far=malloc((size_t)cap*sizeof(uint32_t)); if(!f->far) rc=-1;
            for(size_t i=0;i<n && !rc;i++) if(e[i]>T && e[i]>=lo && f->nfar<cap) f->far[f->nfar++]=rw[i];
            if(!rc && f->nfar){ qsort(f->far,f->nfar,sizeof(uint32_t),kv_u32cmp);
                uint32_t w=0; for(uint32_t i=0;i<f->nfar;i++) if(!w || f->far[w-1]!=f->far[i]) f->far[w++]=f->far[i];   /* a row in two lists (SOAR) once */
                f->nfar=w; for(uint32_t i=0;i<w && !rc;i++) rc=kv_far_mark(f, f->far[i]); } } }
    kv_wipe(cd,sizeof cd); free(e); free(es); free(rw);
    if(rc){ free(f->far); free(f->farbit); f->far=NULL; f->farbit=NULL; f->nfar=f->farbn=0; f->farT=INFINITY; }
    return rc;
}
static void kv_ivf_far_add(KciVec *v, struct KvIvf *f, uint32_t r, const float *x, int c, const uint8_t *cd){
    if(!(f->farT<INFINITY) || !v->vf || !f->far || f->nfar>=f->farcap) return;
    double e=kv_ivf_code_err(f, x, v->dim, c, cd); if(!(e>(double)f->farT*f->farT)) return;
    if(r<f->farbn && (f->farbit[r>>3]>>(r&7)&1)) return;
    if(kv_far_mark(f, r)!=0) return;
    uint32_t i=f->nfar; while(i>0 && f->far[i-1]>r){ f->far[i]=f->far[i-1]; i--; } f->far[i]=r; f->nfar++;
}
/* write slot j of block blk: 4-bit codes cd (M pieces), or (lr > 0) the lr int8 coefficients co and their sum */
static void kv_block_put(const struct KvIvf *f, uint8_t *blk, uint32_t j, const uint8_t *cd, const int8_t *co){
    if(!f->lr){
        for(int m=0;m<f->M;m++){ uint8_t *byte=blk+(size_t)m*16+(j&15);
            *byte = j<16 ? (uint8_t)((*byte&0xF0)|cd[m]) : (uint8_t)((*byte&0x0F)|(cd[m]<<4)); }
    } else {
        int32_t s=0; for(int k=0;k<f->lr;k++){ ((int8_t*)blk)[((size_t)(k>>2)*32+j)*4+(k&3)]=co[k]; s+=co[k]; }
        ((int32_t*)(blk+(size_t)f->lr*32))[j]=s;
    }
}
static void kv_block_clear(const struct KvIvf *f, uint8_t *blk, uint32_t j){
    if(!f->lr){
        for(int m=0;m<f->M;m++){ uint8_t *byte=blk+(size_t)m*16+(j&15); *byte &= j<16 ? 0xF0 : 0x0F; }
    } else {
        for(int k=0;k<f->lr;k++) ((int8_t*)blk)[((size_t)(k>>2)*32+j)*4+(k&3)]=0;
        ((int32_t*)(blk+(size_t)f->lr*32))[j]=0;
    }
}
static void kv_list_squeeze(const struct KvIvf *f, KvList *L){
    if(f->lr) return;
    uint8_t cd[f->M+1]; uint32_t n=L->n, i=0;
    for(;;){
        while(n>0 && L->ids[n-1]==UINT32_MAX){ n--; kv_block_clear(f, L->codes+(size_t)(n/32)*f->bb, n%32); }
        while(i<n && L->ids[i]!=UINT32_MAX) i++;
        if(i>=n) break;
        n--;                                         /* i < n: entry n has a row (above), entry i has none */
        uint8_t *from=L->codes+(size_t)(n/32)*f->bb; const uint32_t j=n%32;
        for(int m=0;m<f->M;m++){ uint8_t by=from[(size_t)m*16+(j&15)]; cd[m] = j<16 ? (uint8_t)(by&15) : (uint8_t)(by>>4); }
        kv_block_put(f, L->codes+(size_t)(i/32)*f->bb, i%32, cd, NULL); L->ids[i]=L->ids[n];
        kv_block_clear(f, from, j); L->ids[n]=UINT32_MAX;
    }
    L->n=n; kv_wipe(cd, sizeof cd);
}
/* append row `row` with codes cd (or coefficients co) to list L */
static int kv_list_push(KvList *L, struct KvIvf *f, uint32_t row, const uint8_t *cd, const int8_t *co){
    size_t bb=f->bb; uint32_t slot=L->n, b=slot/32, j=slot%32;
    if(slot+1>f->nmax) f->nmax=slot+1;
    if(b>=L->capb){ uint32_t nc=L->capb?L->capb*2:1;
        if(!L->own){                             /* leaving the arena: own copy from now on */
            uint8_t *c8=malloc((size_t)nc*bb); uint32_t *ii=malloc((size_t)nc*32*sizeof(uint32_t));
            if(!c8||!ii){ free(c8); free(ii); return -1; }
            if(L->capb){ memcpy(c8,L->codes,(size_t)L->capb*bb); memcpy(ii,L->ids,(size_t)L->capb*32*sizeof(uint32_t)); }
            L->codes=c8; L->ids=ii; L->own=1;
        } else {
        uint8_t *nc8=malloc((size_t)nc*bb); uint32_t *ni=malloc((size_t)nc*32*sizeof(uint32_t));
        if(!nc8||!ni){ free(nc8); free(ni); return -1; }
        memcpy(nc8,L->codes,(size_t)L->capb*bb); memcpy(ni,L->ids,(size_t)L->capb*32*sizeof(uint32_t));
        kv_wipe(L->codes,(size_t)L->capb*bb); free(L->codes); free(L->ids);
        L->codes=nc8; L->ids=ni;
        }
        memset(L->codes+(size_t)L->capb*bb,0,(size_t)(nc-L->capb)*bb);
        memset(L->ids+(size_t)L->capb*32,0xFF,(size_t)(nc-L->capb)*32*sizeof(uint32_t));
        L->capb=nc; }
    L->ids[(size_t)b*32+j]=row;
    kv_block_put(f, L->codes+(size_t)b*bb, j, cd, co);
    L->n++;
    return 0;
}

/* lay the lists out side by side: counts[c] vectors in list c */
static int kv_ivf_arena(struct KvIvf *f, const uint32_t *counts){
    size_t nb=0; for(int c=0;c<f->nlist;c++) nb+=(counts[c]+31)/32;
    size_t abytes=(nb?nb:1)*f->bb; f->arena=NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    { void *p=NULL; size_t al=(size_t)2<<20, sz=(abytes+al-1)/al*al;
      if(abytes>=al && posix_memalign(&p,al,sz)==0){ madvise(p,sz,MADV_HUGEPAGE); memset(p,0,abytes); f->arena=p; } }
#endif
    if(!f->arena) f->arena=calloc(nb?nb:1,f->bb);
    f->arena_ids=malloc((nb?nb:1)*32*sizeof(uint32_t));
    if(!f->arena||!f->arena_ids) return -1;
    memset(f->arena_ids,0xFF,(nb?nb:1)*32*sizeof(uint32_t));
    size_t off=0;
    for(int c=0;c<f->nlist;c++){ KvList *L=&f->lists[c]; uint32_t b=(counts[c]+31)/32;
        L->n=0; L->capb=b; L->own=0; L->codes=f->arena+off*f->bb; L->ids=f->arena_ids+off*32; off+=b; }
    return 0;
}

/* move every list into one fresh arena (after a load, or after many inserts) */
static int kv_ivf_pack(struct KvIvf *f){
    uint32_t *cnt=malloc(f->nlist*sizeof(uint32_t)); if(!cnt) return -1;
    KvList *old=malloc(f->nlist*sizeof(KvList)); if(!old){ free(cnt); return -1; }
    memcpy(old,f->lists,f->nlist*sizeof(KvList));
    for(int c=0;c<f->nlist;c++) cnt[c]=old[c].n;
    uint8_t *oa=f->arena; uint32_t *oi=f->arena_ids; f->arena=NULL; f->arena_ids=NULL;
    if(kv_ivf_arena(f,cnt)!=0){ free(f->arena); free(f->arena_ids); f->arena=oa; f->arena_ids=oi;
        memcpy(f->lists,old,f->nlist*sizeof(KvList)); free(old); free(cnt); return -1; }
    for(int c=0;c<f->nlist;c++){ uint32_t b=(cnt[c]+31)/32; KvList *L=&f->lists[c];
        if(b){ memcpy(L->codes,old[c].codes,(size_t)b*f->bb); memcpy(L->ids,old[c].ids,(size_t)b*32*sizeof(uint32_t)); }
        L->n=cnt[c];
        if(old[c].own){ free(old[c].codes); free(old[c].ids); } }
    free(oa); free(oi); free(old); free(cnt);
    return 0;
}

/* build helpers (parallel bodies) */
typedef struct { const float *X; size_t n; int D, k; const float *C; int *as; int *as2; float lam; } KvKm;
#define KV_SOAR_TOP 16
static int kv_soar_second(const float *x, int D, const float *C, const float *top_s, const int *top_c, int nt, int c1, float lam){
    float r1[D]; double n1=0; const float *ce=C+(size_t)c1*D;
    for(int d=0;d<D;d++){ r1[d]=x[d]-ce[d]; n1+=r1[d]*r1[d]; }
    if(n1<=0) return top_c[0]==c1 && nt>1 ? top_c[1] : top_c[0];
    double best=1e300; int bi=-1;
    for(int t=0;t<nt;t++){ int c=top_c[t]; if(c==c1) continue; const float *cc=C+(size_t)c*D;
        double pr=0; for(int d=0;d<D;d++) pr+=r1[d]*(x[d]-cc[d]);        /* r1 . r2 */
        double n2=2.0-2.0*top_s[t];                                        /* |x - c2|^2 for unit vectors */
        double L=n2+lam*pr*pr/n1; if(L<best){ best=L; bi=c; } }
    return bi<0 ? c1 : bi;
}
static void kv_km_assign(void *a, size_t lo, size_t hi){ KvKm *k=a;
    for(size_t i=lo;i<hi;i++){ const float *x=k->X+i*k->D;
        if(!k->as2){ float best=-1e30f; int bi=0;
            for(int c=0;c<k->k;c++){ float s=fdot(k->D,x,k->C+(size_t)c*k->D); if(s>best){best=s;bi=c;} } k->as[i]=bi; continue; }
        float ts[KV_SOAR_TOP]; int tc[KV_SOAR_TOP]; int nt=0; tc[0]=0;     /* the KV_SOAR_TOP best, sorted, best first */
        for(int c=0;c<k->k;c++){ float s=fdot(k->D,x,k->C+(size_t)c*k->D);
            if(nt<KV_SOAR_TOP || s>ts[nt-1]){ int j = nt<KV_SOAR_TOP ? nt++ : nt-1;
                while(j>0 && ts[j-1]<s){ ts[j]=ts[j-1]; tc[j]=tc[j-1]; j--; } ts[j]=s; tc[j]=c; } }
        k->as[i]=tc[0]; k->as2[i]= nt>1 ? kv_soar_second(x,k->D,k->C,ts,tc,nt,tc[0],k->lam) : tc[0]; } }
typedef struct { const struct KvIvf *f; const float *X; int D; const int *as; uint8_t *cv; } KvEnc;
static void kv_enc_run(void *a, size_t lo, size_t hi){ KvEnc *e=a;
    for(size_t i=lo;i<hi;i++) kv_ivf_encode(e->f, e->X+i*e->D, e->D, e->as[i], e->cv+i*e->f->M); }

/* spherical k-means on n unit rows, k centres */
static int kv_kmeans_sph(const float *X, size_t n, int D, int k, int iters, int threads, float *C){
    uint64_t s=0x9E3779B97F4A7C15ULL;
    for(int c=0;c<k;c++) memcpy(C+(size_t)c*D, X+(size_t)(kv_rng(&s)%n)*D, (size_t)D*sizeof(float));
    int *as=malloc(n*sizeof(int)); double *acc=malloc((size_t)k*D*sizeof(double)); int *cnt=malloc(k*sizeof(int));
    if(!as||!acc||!cnt){ free(as); free(acc); free(cnt); return -1; }
    KvKm km={X,n,D,k,C,as,NULL,0};
    for(int it=0; it<iters; it++){
        kv_par(n,threads,kv_km_assign,&km);
        memset(acc,0,(size_t)k*D*sizeof(double)); memset(cnt,0,k*sizeof(int));
        for(size_t i=0;i<n;i++){ int c=as[i]; cnt[c]++; for(int j=0;j<D;j++) acc[(size_t)c*D+j]+=X[i*D+j]; }
        for(int c=0;c<k;c++){
            if(!cnt[c]){ memcpy(C+(size_t)c*D, X+(size_t)(kv_rng(&s)%n)*D, (size_t)D*sizeof(float)); continue; }
            double t=0; for(int j=0;j<D;j++) t+=acc[(size_t)c*D+j]*acc[(size_t)c*D+j]; t=t>0?1.0/sqrt(t):0;
            for(int j=0;j<D;j++) C[(size_t)c*D+j]=(float)(acc[(size_t)c*D+j]*t); }
    }
    free(as); free(acc); free(cnt);
    return 0;
}
/* plain k-means on 2-d points, 16 centres */
static void kv_kmeans2(const float *P, size_t n, float *C, uint64_t seed){
    uint64_t s=seed|1; for(int c=0;c<16;c++){ size_t r=kv_rng(&s)%n; C[2*c]=P[2*r]; C[2*c+1]=P[2*r+1]; }
    for(int it=0; it<25; it++){ double a[32]={0}; int cnt[16]={0};
        for(size_t i=0;i<n;i++){ float x=P[2*i], y=P[2*i+1]; float best=1e30f; int bi=0;
            for(int c=0;c<16;c++){ float dx=x-C[2*c], dy=y-C[2*c+1], e=dx*dx+dy*dy; if(e<best){best=e;bi=c;} }
            cnt[bi]++; a[2*bi]+=x; a[2*bi+1]+=y; }
        for(int c=0;c<16;c++) if(cnt[c]){ C[2*c]=(float)(a[2*c]/cnt[c]); C[2*c+1]=(float)(a[2*c+1]/cnt[c]); } }
}

#define KV_PQ_SAMPLE 16384
typedef struct { const float *RS; size_t np, step; int RD, M; float *pq; int fail; int dp; } KvPqJob;
static void kv_pq_run(void *a, size_t lo, size_t hi){ KvPqJob *j=a;
    float *P2=malloc(j->np*2*sizeof(float)); if(!P2){ j->fail=1; return; }
    for(size_t m=lo;m<hi;m++){
        for(size_t i=0;i<j->np;i++){ const float *r=j->RS+(i*j->step)*(size_t)j->RD;
            if(j->dp==1){ P2[2*i]=r[m]; P2[2*i+1]=0; }
            else { P2[2*i]=r[2*m]; P2[2*i+1]=(2*(int)m+1<j->RD)? r[2*m+1] : 0; } }
        kv_kmeans2(P2, j->np, j->pq+m*32, 0xC0FFEEULL+m);
    }
    free(P2);
}

typedef struct { const float *X; int D; double *cov; } KvCov;
static void kv_cov_run(void *a, size_t lo, size_t hi){ KvCov *c=a; int D=c->D;
    double *acc=calloc((size_t)D*D,sizeof(double)); if(!acc) return;
    for(size_t i=lo;i<hi;i++){ const float *x=c->X+i*D;
        for(int p=0;p<D;p++){ double xp=x[p]; if(xp==0) continue; double *row=acc+(size_t)p*D; for(int q=p;q<D;q++) row[q]+=xp*x[q]; } }
    static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; pthread_mutex_lock(&mu);
    for(size_t i=0;i<(size_t)D*D;i++) c->cov[i]+=acc[i];
    pthread_mutex_unlock(&mu); free(acc); }
static int kv_pca(const float *X, size_t n, int D, int d1, int threads, float *R){
    double *cov=calloc((size_t)D*D,sizeof(double)), *Q=malloc((size_t)D*d1*sizeof(double)), *Z=malloc((size_t)D*d1*sizeof(double));
    if(!cov||!Q||!Z){ free(cov); free(Q); free(Z); return -1; }
    KvCov kc={X,D,cov}; kv_par(n,threads,kv_cov_run,&kc);
    for(int p=0;p<D;p++) for(int q=0;q<p;q++) cov[(size_t)p*D+q]=cov[(size_t)q*D+p];   /* the upper half was accumulated */
    uint64_t s=0x5DEECE66DULL; for(size_t i=0;i<(size_t)D*d1;i++) Q[i]=((double)(kv_rng(&s)>>11)/9007199254740992.0)-0.5;
    for(int it=0; it<40; it++){
        for(int p=0;p<D;p++){ const double *row=cov+(size_t)p*D; double *z=Z+(size_t)p*d1;   /* Z = cov Q */
            for(int j=0;j<d1;j++) z[j]=0;
            for(int q=0;q<D;q++){ double cq=row[q]; const double *qq=Q+(size_t)q*d1; for(int j=0;j<d1;j++) z[j]+=cq*qq[j]; } }
        for(int j=0;j<d1;j++){                                                             /* Gram-Schmidt on the columns */
            for(int k=0;k<j;k++){ double dot=0; for(int p=0;p<D;p++) dot+=Z[(size_t)p*d1+j]*Z[(size_t)p*d1+k];
                for(int p=0;p<D;p++) Z[(size_t)p*d1+j]-=dot*Z[(size_t)p*d1+k]; }
            double nn=0; for(int p=0;p<D;p++) nn+=Z[(size_t)p*d1+j]*Z[(size_t)p*d1+j]; nn = nn>0 ? 1.0/sqrt(nn) : 0;
            for(int p=0;p<D;p++) Z[(size_t)p*d1+j]*=nn; }
        memcpy(Q,Z,(size_t)D*d1*sizeof(double));
    }
    for(size_t i=0;i<(size_t)D*d1;i++) R[i]=(float)Q[i];
    free(cov); free(Q); free(Z);
    return 0;
}

static void kv_lr_coef(const struct KvIvf *f, int D, const KvList *L, const float *r, int8_t *co){
    int lr=f->lr, LD4=f->LD4, ld=f->ld; double inv=1.0/((double)L->uscale*L->cscale);
    float rp[ld]; const float *rr=r;
    if(f->d1){ kv_proj(f, D, r, rp); rr=rp; }                  /* bases live in the projected space */
    for(int k=0;k<lr;k++){ int g=k/16, l=k%16; double s=0;
        for(int d=0;d<ld;d++) s+=(double)rr[d]*L->U[(((size_t)g*LD4+d/4)*16+l)*4+(d&3)];
        int q=(int)lrint(s*inv); co[k]=(int8_t)(q<-127?-127:(q>127?127:q)); }
}
/* build one low-rank list: residuals of its members -> top-lr directions (U, int8) -> int8 coefficients, written
 * straight into the list's blocks (the list was sized by kv_ivf_arena) */
typedef struct { struct KvIvf *f; const KciVec *v; const uint32_t *order, *start; } KvLrB;
static void kv_lr_build_run(void *a, size_t lo, size_t hi){ KvLrB *B=a; struct KvIvf *f=B->f; const KciVec *v=B->v;
    int D=v->dim, lr=f->lr, ld=f->ld, LD4=f->LD4;
    for(size_t c=lo;c<hi;c++){ KvList *L=&f->lists[c]; uint32_t nc=B->start[c+1]-B->start[c]; const uint32_t *rows=B->order+B->start[c];
        L->U=calloc((size_t)(lr/16)*LD4*64,1); L->usum=calloc(lr,sizeof(int32_t)); L->uscale=1; L->cscale=1; L->n=0;
        if(!L->U||!L->usum){ f->lr=-1; return; }                     /* flagged: the build fails */
        if(!nc) continue;
        float *Rm=malloc((size_t)nc*ld*sizeof(float)), *Uf=malloc((size_t)ld*lr*sizeof(float)), *W=malloc((size_t)nc*lr*sizeof(float));
        int8_t co[lr]; float r[D];
        if(!Rm||!Uf||!W){ free(Rm); free(Uf); free(W); f->lr=-1; return; }
        const float *ce=f->cent+(size_t)c*D;
        for(uint32_t i=0;i<nc;i++){ const float *x=v->vf+(size_t)rows[i]*D;
            for(int d=0;d<D;d++) r[d]=x[d]-ce[d];
            if(f->d1) kv_proj(f, D, r, Rm+(size_t)i*ld); else memcpy(Rm+(size_t)i*ld, r, (size_t)D*sizeof(float)); }
        if(kv_pca(Rm, nc, ld, lr, 1, Uf)!=0){ free(Rm); free(Uf); free(W); f->lr=-1; return; }
        float umax=0; for(size_t i=0;i<(size_t)ld*lr;i++) if(fabsf(Uf[i])>umax) umax=fabsf(Uf[i]);
        L->uscale = umax>0 ? 127.0f/umax : 1.0f;
        for(int k=0;k<lr;k++){ int g=k/16, l=k%16;
            for(int d=0;d<ld;d++){ int q=(int)lrintf(Uf[(size_t)d*lr+k]*L->uscale); int8_t u8=(int8_t)(q<-127?-127:(q>127?127:q));
                L->U[(((size_t)g*LD4+d/4)*16+l)*4+(d&3)]=u8; L->usum[k]+=128*u8; } }
        float wmax=0;
        for(uint32_t i=0;i<nc;i++){ const float *rr=Rm+(size_t)i*ld; float *w=W+(size_t)i*lr;
            for(int k=0;k<lr;k++){ double s=0; for(int d=0;d<ld;d++) s+=(double)rr[d]*Uf[(size_t)d*lr+k]; w[k]=(float)s; if(fabsf(w[k])>wmax) wmax=fabsf(w[k]); } }
        L->cscale = wmax>0 ? wmax/127.0f : 1.0f;
        for(uint32_t i=0;i<nc;i++){ const float *w=W+(size_t)i*lr;
            for(int k=0;k<lr;k++){ int q=(int)lrintf(w[k]/L->cscale); co[k]=(int8_t)(q<-127?-127:(q>127?127:q)); }
            kv_block_put(f, L->codes+(size_t)(i/32)*f->bb, i%32, NULL, co); L->ids[i]=rows[i]; }
        L->n=nc;
        free(Rm); free(Uf); free(W);
    }
}

static void kv_dead_dups(KciVec *v){              /* after the hash is made at a build: earlier rows of a repeated id */
    if(!v->hval || !v->dead) return;
    for(uint32_t i=0;i<v->count;i++){
        if(v->dead[i]) continue;
        uint32_t o=h_get(v, v->vid[i]);
        if(o!=i && o!=KV_HEMPTY && o<v->count){ v->dead[i]=1; v->ndead++; }
    }
}
static void kv_supersede(KciVec *v, uint64_t id){
    uint32_t o=h_get(v, id);
    if(o!=KV_HEMPTY && o<v->count && !(v->dead && v->dead[o])) kci_vec_delete(v, id);
}
static int kv_ensure_dead(KciVec *v){            /* tombstones for an index without the graph */
    if(v->built) return 0;                       /* the graph keeps them (gcap) */
    if(v->dead && v->gcap>=v->cap) return 0;
    uint32_t old=v->dead? v->gcap : 0;
    uint8_t *nd=malloc(v->cap); if(!nd) return -1;
    kv_move((void**)&v->dead, nd, old, v->cap, old); v->gcap=v->cap;
    return 0;
}

int kci_vec_build_ivf_p(KciVec *v, const KciVecIvfParams *P){
    if(!v || !v->vf || v->count==0 || v->vf_mmap || KV_RO(v)) return -1;
    if(kv_l2_fin(v)!=0) return -1;
    int nlist = P ? P->nlist : 0, threads = P ? P->threads : 0, d1 = P ? P->code_dims : 0, lr = P ? P->lowrank : 0; float soar = P ? P->soar : 0;
    int D=v->dim; size_t n=v->count;
    if(nlist<=0){ nlist=(int)sqrt((double)n)*2; if(nlist<1) nlist=1; }
    if((size_t)nlist>n) nlist=(int)n;
    if(nlist<2) soar=0;                                      /* no second list to spill to */
    if(lr<0) lr=0; if(lr){ lr=(lr+15)/16*16; if(lr>256) lr=256; if(lr>=D) lr=0; }
    if(d1<0 || d1>=D) d1=0; d1&=~1; if(d1 && d1<8) d1=8;
    if(lr && d1 && lr>=d1) lr=(d1-1)/16*16;                  /* low rank inside the projected space must be below it */
    if(lr && d1 && d1%4) d1&=~3;                             /* the int8 bases are read 4 dims at a time */
    struct KvIvf *f=calloc(1,sizeof *f); if(!f) return -1;
    f->D=D;
    int Dc = d1 ? d1 : D;                                    /* dims the codes describe */
    f->dp = v->ivf_dp ? v->ivf_dp : (Dc<=KV_LOWDIM ? 1 : 2);
    f->avqt = v->ivf_avqt>0 ? v->ivf_avqt : (Dc<=KV_LOWDIM ? KV_LOWDIM_T : (float)KV_IVF_T);
    f->nlist=nlist; f->M = lr ? 0 : (f->dp==2 ? (Dc+1)/2 : Dc); f->eta=(Dc-1)*(double)f->avqt*f->avqt/(1-(double)f->avqt*f->avqt);
    f->soar = soar>0 ? soar : 0; f->d1=d1;
    f->lr=lr; f->D4=(D+3)/4; f->bb = lr ? (size_t)lr*32+128 : (size_t)f->M*16;
    f->ld = d1 ? d1 : D; f->LD4=(f->ld+3)/4;                 /* low-rank bases live in the projected space when there is one (smaller U) */
    f->cent=malloc((size_t)nlist*D*sizeof(float)); f->pq=malloc((size_t)(f->M+1)*32*sizeof(float));
    f->lists=calloc(nlist,sizeof(KvList));
    size_t nsmax = v->ivf_km_sample ? v->ivf_km_sample : 250000; int km_iters = v->ivf_km_iters ? v->ivf_km_iters : 10;
    size_t ns = n<nsmax ? n : nsmax, step=n/ns;              /* training sample: every step-th vector */
    float *S=malloc(ns*D*sizeof(float)); int *as=malloc(n*sizeof(int));
    uint8_t *cv=malloc(n*(size_t)f->M+1);                    /* +1: M = 0 for low-rank lists */
    int *as2 = f->soar>0 ? malloc(n*sizeof(int)) : NULL; uint8_t *cv2 = f->soar>0 ? malloc(n*(size_t)f->M+1) : NULL;
    float *S1=NULL;                                          /* projected residuals of the sample (d1 > 0) */
    if(d1){ f->R=malloc((size_t)D*d1*sizeof(float)); f->cent1=malloc((size_t)nlist*d1*sizeof(float)); S1=malloc(ns*(size_t)d1*sizeof(float)); }
    int ok = f->cent && f->pq && f->lists && S && as && cv && (f->soar<=0 || (as2 && cv2)) && (!d1 || (f->R && f->cent1 && S1));
    if(ok){
        for(size_t i=0;i<ns;i++) memcpy(S+i*D, v->vf+(i*step)*D, (size_t)D*sizeof(float));
        ok = kv_kmeans_sph(S, ns, D, nlist, km_iters, threads, f->cent)==0;
    }
    if(ok){
        KvKm km={v->vf,n,D,nlist,f->cent,as,as2,f->soar}; kv_par(n,threads,kv_km_assign,&km);
        for(size_t i=0;i<ns;i++){ const float *ce=f->cent+(size_t)as[i*step]*D; float *s2=S+i*D; for(int d=0;d<D;d++) s2[d]-=ce[d]; }  /* S = residuals */
        if(d1){                                              /* basis from the residuals, projected centroids and residuals */
            ok = kv_pca(S, ns, D, d1, threads, f->R)==0;
            if(ok){ for(int c=0;c<nlist;c++) kv_proj(f, D, f->cent+(size_t)c*D, f->cent1+(size_t)c*d1);
                    for(size_t i=0;i<ns;i++) kv_proj(f, D, S+i*D, S1+i*d1); }
        }
        const float *RS = d1 ? S1 : S; int RD = Dc;        /* residual sample the codebooks are trained on */
        if(ok && f->M>0){
            size_t np = ns<KV_PQ_SAMPLE ? ns : KV_PQ_SAMPLE;
            KvPqJob pj={RS, np, ns/np, RD, f->M, f->pq, 0, f->dp};
            kv_par((size_t)f->M, threads, kv_pq_run, &pj);
            ok = !pj.fail;
        }
        if(ok && !lr){ KvEnc ke={f,v->vf,D,as,cv}; kv_par(n,threads,kv_enc_run,&ke); }
        if(ok && !lr && as2){ KvEnc ke2={f,v->vf,D,as2,cv2}; kv_par(n,threads,kv_enc_run,&ke2); }
        uint32_t *cnt=calloc(nlist,sizeof(uint32_t)); ok = ok && cnt!=NULL;
        if(ok){ for(size_t i=0;i<n;i++){ cnt[as[i]]++; if(as2) cnt[as2[i]]++; } ok = kv_ivf_arena(f,cnt)==0; }
        if(ok && lr){                                        /* members of each list, then one low-rank basis per list in parallel */
            size_t ne = as2 ? 2*n : n; uint32_t *start=calloc(nlist+1,sizeof(uint32_t)), *order=malloc(ne*sizeof(uint32_t)), *fill=calloc(nlist,sizeof(uint32_t));
            ok = start && order && fill;
            if(ok){ for(int c=0;c<nlist;c++) start[c+1]=start[c]+cnt[c];
                for(size_t i=0;i<n;i++){ order[start[as[i]]+fill[as[i]]++]=(uint32_t)i; if(as2) order[start[as2[i]]+fill[as2[i]]++]=(uint32_t)i; }
                KvLrB B={f,v,order,start}; kv_par(nlist,threads,kv_lr_build_run,&B); ok = f->lr>0; }
            free(start); free(order); free(fill); }
        free(cnt);
        if(!lr) for(size_t i=0;i<n && ok;i++){ ok = kv_list_push(&f->lists[as[i]], f, (uint32_t)i, cv+i*f->M, NULL)==0;
            if(ok && as2) ok = kv_list_push(&f->lists[as2[i]], f, (uint32_t)i, cv2+i*f->M, NULL)==0; }
        if(ok){ f->nmax=0; for(int c=0;c<nlist;c++) if(f->lists[c].n>f->nmax) f->nmax=f->lists[c].n; }
        if(ok && !v->built){ ok = sq_train(v)==0; if(ok) for(size_t i=0;i<n;i++) sq_encode_row(v, v->vf+i*D, v->vq+i*D); }
        ok = ok && kv_ivf_derive(f, D)==0 && kv_ensure_dead(v)==0;
        ok = ok && kv_ivf_far(v, f)==0;
        if(ok && !v->hkey){ uint32_t bits=1; while((1u<<bits) < v->count*2u) bits++; ok = h_rebuild(v,bits)==0; if(ok) kv_dead_dups(v); }
    }
    kv_wipe(S, ns*D*sizeof(float)); if(S1) kv_wipe(S1, ns*(size_t)d1*sizeof(float));
    kv_wipe(cv, n*(size_t)f->M+1); if(cv2) kv_wipe(cv2, n*(size_t)f->M+1);
    free(S); free(S1); free(as); free(cv); free(as2); free(cv2);
    if(!ok){ kv_ivf_free(f); return -1; }
    kv_ivf_free(v->ivf); v->ivf=f; v->flatn=0;
    return 0;
}
int kci_vec_set_ivf_codes(KciVec *v, int dims_per_code, float avq_threshold){
    if(!v || (dims_per_code!=0 && dims_per_code!=1 && dims_per_code!=2) || !(avq_threshold>=0) || !(avq_threshold<0.985f)) return -1;
    v->ivf_dp = dims_per_code;
    float t = avq_threshold>0 ? (float)lrintf(avq_threshold*64.0f)/64.0f : 0.0f;   /* the file keeps it in 1/64 steps */
    v->ivf_avqt = (avq_threshold>0 && t<=0) ? 1.0f/64.0f : t;
    return 0;
}
int kci_vec_set_ivf_training(KciVec *v, int iterations, uint32_t sample){
    if(!v || iterations<0 || iterations>1000) return -1;
    v->ivf_km_iters=iterations; v->ivf_km_sample=sample; return 0;
}
int kci_vec_build_ivf_ex(KciVec *v, int nlist, int threads, float soar){
    KciVecIvfParams p={nlist, threads, soar, 0, 0}; return kci_vec_build_ivf_p(v, &p); }
int kci_vec_build_ivf(KciVec *v, int nlist, int threads){ return kci_vec_build_ivf_ex(v, nlist, threads, KV_SOAR_DEFAULT); }

/* add row i (already stored in vf) to the lists (both lists when the index spills) */
static int kv_ivf_add_x(KciVec *v, uint32_t i, const float *x);
static int kv_ivf_add(KciVec *v, uint32_t i){ return kv_ivf_add_x(v, i, v->vf+(size_t)i*v->dim); }
static int kv_ivf_add_x(KciVec *v, uint32_t i, const float *x){
    struct KvIvf *f=v->ivf;
    int D=v->dim; uint8_t cd[f->M+1]; int8_t co[f->lr+1]; float r[D]; int c, c2;
    { int as, as2=-1; KvKm km={x,1,D,f->nlist,f->cent,&as, f->soar>0 ? &as2 : NULL, f->soar};
      kv_km_assign(&km,0,1); c=as; c2=as2; }
    for(int pass=0; pass<2; pass++){ int cc = pass ? c2 : c; if(pass && (c2<0 || c2==c)) break;
        if(f->lr){ const float *ce=f->cent+(size_t)cc*D; for(int d=0;d<D;d++) r[d]=x[d]-ce[d]; kv_lr_coef(f, D, &f->lists[cc], r, co); }
        else kv_ivf_encode(f,x,D,cc,cd);
        if(kv_list_push(&f->lists[cc], f, i, cd, co)!=0) return -1;
        if(!f->lr) kv_ivf_far_add(v, f, i, x, cc, cd); }
    return 0;
}

/* searcher scratch for the lists */
typedef struct { int n; float *qc; He *lh, *lh2; uint8_t *lut; float *lutf; float *q1; size_t qcb, lutb, lutfb, q1b; He *sl; int slcap; } KvIvfScr;   /* q1: projected query (d1 > 0); *b: bytes, for the wipe */

static void kv_ivf_scr_free(void *p){ KvIvfScr *z=p; if(!z) return;
    kv_wipe(z->qc, z->qcb); kv_wipe(z->lut, z->lutb); kv_wipe(z->lutf, z->lutfb); kv_wipe(z->q1, z->q1b);
    if(z->sl) kv_wipe(z->sl, (size_t)z->slcap*sizeof(He));
    free(z->qc); free(z->lh); free(z->lh2); free(z->lut); free(z->lutf); free(z->q1); free(z->sl); free(z); }

typedef struct { He *a; int n, cap, R; float thr; } KvSl;
static void kv_sl_compact(KvSl *S){
    int n=S->n, R=S->R; He *a=S->a;
    if(n<=R) return;
    float lo, hi;
    { float l4[4], h4[4]; for(int u=0;u<4;u++){ l4[u]=h4[u]=a[0].d; }   /* 4 chains: min/max latency, not a long chain */
      int i=0; for(; i+4<=n; i+=4) for(int u=0;u<4;u++){ float d=a[i+u].d; l4[u] = d<l4[u] ? d : l4[u]; h4[u] = d>h4[u] ? d : h4[u]; }
      for(; i<n; i++){ float d=a[i].d; l4[0] = d<l4[0] ? d : l4[0]; h4[0] = d>h4[0] ? d : h4[0]; }
      lo=l4[0]; hi=h4[0]; for(int u=1;u<4;u++){ lo = l4[u]<lo ? l4[u] : lo; hi = h4[u]>hi ? h4[u] : hi; } }
    int keep;
    if(!(hi>lo)) keep=R;                                  /* all equal: any R */
    else {
        /* one level of 256 buckets, counted in 4 histograms (a run of equal buckets would chain the increments
         * through memory); everything up to the bucket holding the R-th is kept, a few more than R */
        float ks=255.0f/(hi-lo); uint32_t h[4][256]; uint8_t key[n];
        memset(h,0,sizeof h);
        for(int i=0;i<n;i++){ float t=(a[i].d-lo)*ks; uint32_t k = t>=255.0f ? 255u : (uint32_t)t; key[i]=(uint8_t)k; h[i&3][k]++; }
        uint32_t c=0, T=0; for(; T<256; T++){ c+=h[0][T]+h[1][T]+h[2][T]+h[3][T]; if(c>=(uint32_t)R) break; }
        /* thr = the top edge of bucket T (a hair above, for rounding), at most hi: not below the R-th kept, so a new
         * entry that would make the best R still enters; only a little looser than the worst kept. Was the max of
         * the kept, one compare chain over n */
        int w=0; float t = lo+(float)(T+1)/ks+(hi-lo)*1e-5f;
        t = t<hi ? t : hi;
        for(int i=0;i<n;i++){ He x=a[i]; a[w]=x; w += key[i]<=T; }
        if(w<=R+(S->cap-R)/2){ S->n=w; S->thr=t; return; }
        keep=R;                                          /* too many ties at the cut: exact, on the w kept (they hold the R smallest) */
        select_smallest(a, w, R);
    }
    S->n=keep; float t=a[0].d; for(int i=1;i<keep;i++) t = a[i].d>t ? a[i].d : t; S->thr=t;
}

#if defined(__AVX2__)
static const uint32_t kv_cmp8[256]={
    0x00000000u, 0x00000000u, 0x00000001u, 0x00000010u, 0x00000002u, 0x00000020u, 0x00000021u, 0x00000210u,
    0x00000003u, 0x00000030u, 0x00000031u, 0x00000310u, 0x00000032u, 0x00000320u, 0x00000321u, 0x00003210u,
    0x00000004u, 0x00000040u, 0x00000041u, 0x00000410u, 0x00000042u, 0x00000420u, 0x00000421u, 0x00004210u,
    0x00000043u, 0x00000430u, 0x00000431u, 0x00004310u, 0x00000432u, 0x00004320u, 0x00004321u, 0x00043210u,
    0x00000005u, 0x00000050u, 0x00000051u, 0x00000510u, 0x00000052u, 0x00000520u, 0x00000521u, 0x00005210u,
    0x00000053u, 0x00000530u, 0x00000531u, 0x00005310u, 0x00000532u, 0x00005320u, 0x00005321u, 0x00053210u,
    0x00000054u, 0x00000540u, 0x00000541u, 0x00005410u, 0x00000542u, 0x00005420u, 0x00005421u, 0x00054210u,
    0x00000543u, 0x00005430u, 0x00005431u, 0x00054310u, 0x00005432u, 0x00054320u, 0x00054321u, 0x00543210u,
    0x00000006u, 0x00000060u, 0x00000061u, 0x00000610u, 0x00000062u, 0x00000620u, 0x00000621u, 0x00006210u,
    0x00000063u, 0x00000630u, 0x00000631u, 0x00006310u, 0x00000632u, 0x00006320u, 0x00006321u, 0x00063210u,
    0x00000064u, 0x00000640u, 0x00000641u, 0x00006410u, 0x00000642u, 0x00006420u, 0x00006421u, 0x00064210u,
    0x00000643u, 0x00006430u, 0x00006431u, 0x00064310u, 0x00006432u, 0x00064320u, 0x00064321u, 0x00643210u,
    0x00000065u, 0x00000650u, 0x00000651u, 0x00006510u, 0x00000652u, 0x00006520u, 0x00006521u, 0x00065210u,
    0x00000653u, 0x00006530u, 0x00006531u, 0x00065310u, 0x00006532u, 0x00065320u, 0x00065321u, 0x00653210u,
    0x00000654u, 0x00006540u, 0x00006541u, 0x00065410u, 0x00006542u, 0x00065420u, 0x00065421u, 0x00654210u,
    0x00006543u, 0x00065430u, 0x00065431u, 0x00654310u, 0x00065432u, 0x00654320u, 0x00654321u, 0x06543210u,
    0x00000007u, 0x00000070u, 0x00000071u, 0x00000710u, 0x00000072u, 0x00000720u, 0x00000721u, 0x00007210u,
    0x00000073u, 0x00000730u, 0x00000731u, 0x00007310u, 0x00000732u, 0x00007320u, 0x00007321u, 0x00073210u,
    0x00000074u, 0x00000740u, 0x00000741u, 0x00007410u, 0x00000742u, 0x00007420u, 0x00007421u, 0x00074210u,
    0x00000743u, 0x00007430u, 0x00007431u, 0x00074310u, 0x00007432u, 0x00074320u, 0x00074321u, 0x00743210u,
    0x00000075u, 0x00000750u, 0x00000751u, 0x00007510u, 0x00000752u, 0x00007520u, 0x00007521u, 0x00075210u,
    0x00000753u, 0x00007530u, 0x00007531u, 0x00075310u, 0x00007532u, 0x00075320u, 0x00075321u, 0x00753210u,
    0x00000754u, 0x00007540u, 0x00007541u, 0x00075410u, 0x00007542u, 0x00075420u, 0x00075421u, 0x00754210u,
    0x00007543u, 0x00075430u, 0x00075431u, 0x00754310u, 0x00075432u, 0x00754320u, 0x00754321u, 0x07543210u,
    0x00000076u, 0x00000760u, 0x00000761u, 0x00007610u, 0x00000762u, 0x00007620u, 0x00007621u, 0x00076210u,
    0x00000763u, 0x00007630u, 0x00007631u, 0x00076310u, 0x00007632u, 0x00076320u, 0x00076321u, 0x00763210u,
    0x00000764u, 0x00007640u, 0x00007641u, 0x00076410u, 0x00007642u, 0x00076420u, 0x00076421u, 0x00764210u,
    0x00007643u, 0x00076430u, 0x00076431u, 0x00764310u, 0x00076432u, 0x00764320u, 0x00764321u, 0x07643210u,
    0x00000765u, 0x00007650u, 0x00007651u, 0x00076510u, 0x00007652u, 0x00076520u, 0x00076521u, 0x00765210u,
    0x00007653u, 0x00076530u, 0x00076531u, 0x00765310u, 0x00076532u, 0x00765320u, 0x00765321u, 0x07653210u,
    0x00007654u, 0x00076540u, 0x00076541u, 0x00765410u, 0x00076542u, 0x00765420u, 0x00765421u, 0x07654210u,
    0x00076543u, 0x00765430u, 0x00765431u, 0x07654310u, 0x00765432u, 0x07654320u, 0x07654321u, 0x76543210u,
};
#endif

/* scan one list into the shortlist S (entries d = -score, smallest R kept) */
static void kv_scan_list(const struct KvIvf *f, const KvList *Lst, const uint8_t *lut, float base, float invs, KvSl *S, uint32_t tag,
                         uint16_t *vis, uint16_t ep, KciVecFilter filt, void *fctx, const uint64_t *vid){
    int M=f->M; const float sc=1.0f/invs; (void)sc;   /* sc: block skip (SIMD paths) */
    uint32_t nb=(Lst->n+31)/32;
    for(uint32_t b=0;b<nb;b++){
        const uint8_t *blk=Lst->codes+(size_t)b*M*16;
#if defined(__AVX2__)
        __m256i aEl=_mm256_setzero_si256(), aOl=aEl, aEh=aEl, aOh=aEl;
        const __m256i m4=_mm256_set1_epi8(0x0F);
        int m=0;
        if(b+1<nb){ const char *nx=(const char*)(blk+M*16); for(int o=0;o<M*16;o+=64) __builtin_prefetch(nx+o); }
  #if defined(__AVX512BW__)
        { const __m512i z4=_mm512_set1_epi8(0x0F);
          __m512i bEl=_mm512_setzero_si512(), bOl=bEl, bEh=bEl, bOh=bEl;
          for(; m+16<=M; m+=16){
            __m512i vl=_mm512_setzero_si512(), vh=vl;
            for(int u=0;u<4;u++){ __m512i bb=_mm512_loadu_si512((const void*)(blk+m*16+64*u)), L=_mm512_loadu_si512((const void*)(lut+m*16+64*u));
                vl=_mm512_add_epi8(vl,_mm512_shuffle_epi8(L,_mm512_and_si512(bb,z4)));
                vh=_mm512_add_epi8(vh,_mm512_shuffle_epi8(L,_mm512_and_si512(_mm512_srli_epi16(bb,4),z4))); }
            bEl=_mm512_add_epi16(bEl,vl); bOl=_mm512_add_epi16(bOl,_mm512_srli_epi16(vl,8));
            bEh=_mm512_add_epi16(bEh,vh); bOh=_mm512_add_epi16(bOh,_mm512_srli_epi16(vh,8)); }
          for(; m+4<=M; m+=4){
            __m512i bb=_mm512_loadu_si512((const void*)(blk+m*16)), L=_mm512_loadu_si512((const void*)(lut+m*16));
            __m512i vl=_mm512_shuffle_epi8(L,_mm512_and_si512(bb,z4)), vh=_mm512_shuffle_epi8(L,_mm512_and_si512(_mm512_srli_epi16(bb,4),z4));
            bEl=_mm512_add_epi16(bEl,vl); bOl=_mm512_add_epi16(bOl,_mm512_srli_epi16(vl,8));
            bEh=_mm512_add_epi16(bEh,vh); bOh=_mm512_add_epi16(bOh,_mm512_srli_epi16(vh,8)); }
          aEl=_mm256_add_epi16(_mm512_castsi512_si256(bEl),_mm512_extracti64x4_epi64(bEl,1));
          aOl=_mm256_add_epi16(_mm512_castsi512_si256(bOl),_mm512_extracti64x4_epi64(bOl,1));
          aEh=_mm256_add_epi16(_mm512_castsi512_si256(bEh),_mm512_extracti64x4_epi64(bEh,1));
          aOh=_mm256_add_epi16(_mm512_castsi512_si256(bOh),_mm512_extracti64x4_epi64(bOh,1)); }
  #endif
        for(; m+8<=M; m+=8){       /* 4 piece pairs summed as bytes, then widened */
            __m256i vl=_mm256_setzero_si256(), vh=vl;
            for(int u=0;u<4;u++){ __m256i bb=_mm256_loadu_si256((const __m256i*)(blk+m*16+32*u)), L=_mm256_loadu_si256((const __m256i*)(lut+m*16+32*u));
                vl=_mm256_add_epi8(vl,_mm256_shuffle_epi8(L,_mm256_and_si256(bb,m4)));
                vh=_mm256_add_epi8(vh,_mm256_shuffle_epi8(L,_mm256_and_si256(_mm256_srli_epi16(bb,4),m4))); }
            aEl=_mm256_add_epi16(aEl,vl); aOl=_mm256_add_epi16(aOl,_mm256_srli_epi16(vl,8));
            aEh=_mm256_add_epi16(aEh,vh); aOh=_mm256_add_epi16(aOh,_mm256_srli_epi16(vh,8)); }
        for(; m+2<=M; m+=2){       /* raw u16 sums (even byte + 256 * odd byte) and the odd bytes */
            __m256i bb=_mm256_loadu_si256((const __m256i*)(blk+m*16)), L=_mm256_loadu_si256((const __m256i*)(lut+m*16));
            __m256i vl=_mm256_shuffle_epi8(L,_mm256_and_si256(bb,m4)), vh=_mm256_shuffle_epi8(L,_mm256_and_si256(_mm256_srli_epi16(bb,4),m4));
            aEl=_mm256_add_epi16(aEl,vl); aOl=_mm256_add_epi16(aOl,_mm256_srli_epi16(vl,8));
            aEh=_mm256_add_epi16(aEh,vh); aOh=_mm256_add_epi16(aOh,_mm256_srli_epi16(vh,8)); }
        __m128i El=_mm_add_epi16(_mm256_castsi256_si128(aEl),_mm256_extracti128_si256(aEl,1));
        __m128i Ol=_mm_add_epi16(_mm256_castsi256_si128(aOl),_mm256_extracti128_si256(aOl,1));
        __m128i Eh=_mm_add_epi16(_mm256_castsi256_si128(aEh),_mm256_extracti128_si256(aEh,1));
        __m128i Oh=_mm_add_epi16(_mm256_castsi256_si128(aOh),_mm256_extracti128_si256(aOh,1));
        if(m<M){ const __m128i m4s=_mm_set1_epi8(0x0F);
            __m128i bb=_mm_loadu_si128((const __m128i*)(blk+m*16)), L=_mm_loadu_si128((const __m128i*)(lut+m*16));
            __m128i vl=_mm_shuffle_epi8(L,_mm_and_si128(bb,m4s)), vh=_mm_shuffle_epi8(L,_mm_and_si128(_mm_srli_epi16(bb,4),m4s));
            El=_mm_add_epi16(El,vl); Ol=_mm_add_epi16(Ol,_mm_srli_epi16(vl,8));
            Eh=_mm_add_epi16(Eh,vh); Oh=_mm_add_epi16(Oh,_mm_srli_epi16(vh,8)); }
        El=_mm_sub_epi16(El,_mm_slli_epi16(Ol,8)); Eh=_mm_sub_epi16(Eh,_mm_slli_epi16(Oh,8));
        uint32_t cand=0xFFFFFFFFu;             /* bit b: lane b of (El,Ol,Eh,Oh) packed as e0[8] o0[8] e1[8] o1[8] */
        if(S->thr<1e29f){
            /* sums are unsigned 16-bit (up to 65,000): flip the top bit so the signed compare orders them */
            float need=(-S->thr-base)*sc;            /* need < 0: every sum qualifies */
            if(need>=0){ int t = need>65000 ? 65000 : (int)need;
                const __m128i X=_mm_set1_epi16((short)0x8000);
                __m128i T=_mm_xor_si128(_mm_set1_epi16((short)(uint16_t)t),X);
                __m128i cl=_mm_packs_epi16(_mm_cmpgt_epi16(_mm_xor_si128(El,X),T),_mm_cmpgt_epi16(_mm_xor_si128(Ol,X),T));
                __m128i ch=_mm_packs_epi16(_mm_cmpgt_epi16(_mm_xor_si128(Eh,X),T),_mm_cmpgt_epi16(_mm_xor_si128(Oh,X),T));
                cand=(uint32_t)_mm_movemask_epi8(cl) | ((uint32_t)_mm_movemask_epi8(ch)<<16); }
        }
        if(b+1==nb && (Lst->n&31)){            /* last block: drop the unused lanes (codes 0, no row) */
            uint32_t rem=Lst->n&31, ok=0;
            for(int bt=0;bt<32;bt++){ uint32_t j=(uint32_t)((bt&16) + 2*(bt&7) + ((bt>>3)&1)); ok |= (uint32_t)(j<rem)<<bt; }
            cand&=ok; }
        if(!cand) continue;
        { uint16_t sv[32];                      /* sv[0..7]=El, [8..15]=Ol, [16..23]=Eh, [24..31]=Oh */
            _mm_storeu_si128((__m128i*)(sv),El); _mm_storeu_si128((__m128i*)(sv+8),Ol);
            _mm_storeu_si128((__m128i*)(sv+16),Eh); _mm_storeu_si128((__m128i*)(sv+24),Oh);
            if(tag!=UINT32_MAX){                /* positions only; rows are looked up for the survivors */
                const __m256 vb=_mm256_set1_ps(-base), vi=_mm256_set1_ps(-invs);
                const __m256i sh=_mm256_setr_epi32(0,4,8,12,16,20,24,28), s7=_mm256_set1_epi32(7);
                const __m256i pb0=_mm256_set1_epi32((int)(tag|(b*32))), j2=_mm256_setr_epi32(0,2,4,6,8,10,12,14);
                const __m128i grp[4]={El,Ol,Eh,Oh};
                for(int g=0;g<4;g++){ uint32_t m8=(cand>>(8*g))&0xFFu;
                    __m256 dv=KV_FMADD256(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(grp[g])),vi,vb);
                    __m256i pv=_mm256_add_epi32(pb0,_mm256_add_epi32(j2,_mm256_set1_epi32((g&1)+16*(g>>1))));
                    __m256i ix=_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)kv_cmp8[m8]),sh),s7);
                    dv=_mm256_permutevar8x32_ps(dv,ix); __m256 pf=_mm256_castsi256_ps(_mm256_permutevar8x32_epi32(pv,ix));
                    __m256 lo=_mm256_unpacklo_ps(dv,pf), hi=_mm256_unpackhi_ps(dv,pf);   /* d0 p0 d1 p1 | d4 p4 d5 p5 ... */
                    float *o=(float*)(S->a+S->n);
                    _mm256_storeu_ps(o,_mm256_permute2f128_ps(lo,hi,0x20)); _mm256_storeu_ps(o+8,_mm256_permute2f128_ps(lo,hi,0x31));
                    S->n += __builtin_popcount(m8); }
                if(S->n>=S->cap) kv_sl_compact(S);
                continue; }
            const uint32_t *ids=Lst->ids+(size_t)b*32;
            while(cand){ int bt=__builtin_ctz(cand); cand&=cand-1;
                int j=((bt&16)) + 2*(bt&7) + ((bt>>3)&1);       /* lane -> vector index in the block */
                if(ids[j]==UINT32_MAX) continue;
                float d=-(base+(float)sv[bt]*invs);
                if(d>=S->thr) continue;
                if(filt && !filt(vid[ids[j]], fctx)) continue;
                if(vis){ if(vis[ids[j]]==ep) continue; vis[ids[j]]=ep; }
                S->a[S->n].d=d; S->a[S->n].id=ids[j];
                if(++S->n==S->cap) kv_sl_compact(S); } }
#else
        { uint32_t sum[32]; memset(sum,0,sizeof sum);
          for(int m=0;m<M;m++){ const uint8_t *bb=blk+m*16, *L=lut+m*16;
              for(int j=0;j<16;j++){ sum[j]+=L[bb[j]&15]; sum[16+j]+=L[bb[j]>>4]; } }
          const uint32_t *ids=Lst->ids+(size_t)b*32;
          uint32_t nj = b+1==nb && (Lst->n&31) ? (Lst->n&31) : 32;
          for(uint32_t j=0;j<nj;j++){
              float d=-(base+(float)sum[j]*invs);
              if(d>=S->thr) continue;
              uint32_t r;
              if(tag!=UINT32_MAX) r=tag|(b*32+j);
              else {
                  if(ids[j]==UINT32_MAX) continue;
                  if(filt && !filt(vid[ids[j]], fctx)) continue;
                  if(vis){ if(vis[ids[j]]==ep) continue; vis[ids[j]]=ep; }
                  r=ids[j]; }
              S->a[S->n].d=d; S->a[S->n].id=r;
              if(++S->n==S->cap) kv_sl_compact(S); } }
#endif
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define KV_LR_QOFF 128
#else
#define KV_LR_QOFF 64
#endif
/* qu = U^T q for one list (lr values) from the u8 query q8 (D4*4 bytes); qinv = 1 / (query scale x U scale) */
static void kv_lr_project(const struct KvIvf *f, const KvList *L, const uint8_t *q8, float qinv, float *qu){
    int lr=f->lr, D4=f->LD4;                                   /* q8 has ld = LD4*4 entries (the projected query when d1 > 0) */
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    for(int g=0; g<lr/16; g++){ __m512i acc=_mm512_setzero_si512(); const int8_t *ug=L->U+(size_t)g*D4*64;
        for(int d4=0; d4<D4; d4++){ uint32_t w; memcpy(&w,q8+4*d4,4);
            acc=_mm512_dpbusd_epi32(acc,_mm512_set1_epi32((int)w),_mm512_loadu_si512((const void*)(ug+d4*64))); }
        acc=_mm512_sub_epi32(acc,_mm512_loadu_si512((const void*)(L->usum+g*16)));
        _mm512_storeu_ps(qu+g*16,_mm512_mul_ps(_mm512_cvtepi32_ps(acc),_mm512_set1_ps(qinv))); }
#elif defined(__AVX2__)
    const __m256i ones=_mm256_set1_epi16(1);
    for(int g=0; g<lr/16; g++){ __m256i a0=_mm256_setzero_si256(), a1=a0; const int8_t *ug=L->U+(size_t)g*D4*64;
        for(int d4=0; d4<D4; d4++){ uint32_t w; memcpy(&w,q8+4*d4,4); __m256i qv=_mm256_set1_epi32((int)w);
            a0=_mm256_add_epi32(a0,_mm256_madd_epi16(_mm256_maddubs_epi16(qv,_mm256_loadu_si256((const __m256i*)(ug+d4*64))),ones));
            a1=_mm256_add_epi32(a1,_mm256_madd_epi16(_mm256_maddubs_epi16(qv,_mm256_loadu_si256((const __m256i*)(ug+d4*64+32))),ones)); }
        a0=_mm256_sub_epi32(a0,_mm256_srai_epi32(_mm256_loadu_si256((const __m256i*)(L->usum+g*16)),1));
        a1=_mm256_sub_epi32(a1,_mm256_srai_epi32(_mm256_loadu_si256((const __m256i*)(L->usum+g*16+8)),1));
        _mm256_storeu_ps(qu+g*16,_mm256_mul_ps(_mm256_cvtepi32_ps(a0),_mm256_set1_ps(qinv)));
        _mm256_storeu_ps(qu+g*16+8,_mm256_mul_ps(_mm256_cvtepi32_ps(a1),_mm256_set1_ps(qinv))); }
#else
    for(int k=0;k<lr;k++){ int g=k/16, l=k%16; int32_t s=0;
        for(int d4=0; d4<D4; d4++) for(int t=0;t<4;t++) s+=(int32_t)q8[4*d4+t]*L->U[(((size_t)g*D4+d4)*16+l)*4+t];
        qu[k]=(float)(s-L->usum[k]*KV_LR_QOFF/128)*qinv; }
#endif
}
/* scan one low-rank list: raw = sum_k qu8[k] coef[k] per vector (32 at a time), score = base + (raw - qoff csum) sc */
static void kv_scan_lr(const struct KvIvf *f, const KvList *L, const uint8_t *qu8, float sc, float base, Heap *H, int R,
                       uint16_t *vis, uint16_t ep, KciVecFilter filt, void *fctx, const uint64_t *vid){
    int lr=f->lr; size_t bb=f->bb; uint32_t nb=(L->n+31)/32;
    for(uint32_t b=0;b<nb;b++){
        const uint8_t *blk=L->codes+(size_t)b*bb; const int32_t *csum=(const int32_t*)(blk+(size_t)lr*32);
        float sco[32] __attribute__((aligned(64)));   /* explicit: gcc -O1 + ASan turned the 512-bit store into an aligned one */
        if(b+1<nb) for(size_t o=0;o<bb;o+=64) __builtin_prefetch(blk+bb+o);
        /* scores of the 32 vectors in SIMD, then a candidate mask against the shortlist's worst (as the table scan does);
         * a scalar pass over all 32 cost more than the dots themselves */
        float thr = H->n>=R ? -hp_top(H).d : -1e30f; uint32_t cand;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i a0=_mm512_setzero_si512(), a1=a0, b0=a0, b1=a0;                    /* two chains per half: the dpbusd latency was the limit */
        for(int kq=0; kq+2<=lr/4; kq+=2){ uint32_t w0, w1; memcpy(&w0,qu8+4*kq,4); memcpy(&w1,qu8+4*kq+4,4);
            __m512i q0=_mm512_set1_epi32((int)w0), q1=_mm512_set1_epi32((int)w1); const uint8_t *p=blk+(size_t)kq*128;
            a0=_mm512_dpbusd_epi32(a0,q0,_mm512_loadu_si512((const void*)p));     a1=_mm512_dpbusd_epi32(a1,q0,_mm512_loadu_si512((const void*)(p+64)));
            b0=_mm512_dpbusd_epi32(b0,q1,_mm512_loadu_si512((const void*)(p+128))); b1=_mm512_dpbusd_epi32(b1,q1,_mm512_loadu_si512((const void*)(p+192))); }
        a0=_mm512_add_epi32(a0,b0); a1=_mm512_add_epi32(a1,b1);
        a0=_mm512_sub_epi32(a0,_mm512_slli_epi32(_mm512_loadu_si512((const void*)csum),7));         /* qoff = 128 */
        a1=_mm512_sub_epi32(a1,_mm512_slli_epi32(_mm512_loadu_si512((const void*)(csum+16)),7));
        __m512 s0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(a0),_mm512_set1_ps(sc),_mm512_set1_ps(base));
        __m512 s1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(a1),_mm512_set1_ps(sc),_mm512_set1_ps(base));
        _mm512_storeu_ps(sco,s0); _mm512_storeu_ps(sco+16,s1);
        cand=(uint32_t)_mm512_cmp_ps_mask(s0,_mm512_set1_ps(thr),_CMP_GT_OQ) | ((uint32_t)_mm512_cmp_ps_mask(s1,_mm512_set1_ps(thr),_CMP_GT_OQ)<<16);
#elif defined(__AVX2__)
        const __m256i ones=_mm256_set1_epi16(1); __m256i a[4]; for(int t=0;t<4;t++) a[t]=_mm256_setzero_si256();
        for(int kq=0; kq<lr/4; kq++){ uint32_t w; memcpy(&w,qu8+4*kq,4); __m256i qv=_mm256_set1_epi32((int)w); const uint8_t *p=blk+(size_t)kq*128;
            for(int t=0;t<4;t++) a[t]=_mm256_add_epi32(a[t],_mm256_madd_epi16(_mm256_maddubs_epi16(qv,_mm256_loadu_si256((const __m256i*)(p+32*t))),ones)); }
        cand=0;
        for(int t=0;t<4;t++){ __m256i r=_mm256_sub_epi32(a[t],_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(csum+8*t)),6));   /* qoff = 64 */
            __m256 s=KV_FMADD256(_mm256_cvtepi32_ps(r),_mm256_set1_ps(sc),_mm256_set1_ps(base)); _mm256_storeu_ps(sco+8*t,s);
            cand|=(uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s,_mm256_set1_ps(thr),_CMP_GT_OQ))<<(8*t); }
#else
        cand=0;
        for(int j=0;j<32;j++){ int32_t s=0; for(int k=0;k<lr;k++) s+=(int32_t)qu8[k]*(int8_t)blk[((size_t)(k>>2)*32+j)*4+(k&3)];
            sco[j]=base+(float)(s-csum[j]*KV_LR_QOFF)*sc; if(sco[j]>thr) cand|=1u<<j; }
#endif
        const uint32_t *ids=L->ids+(size_t)b*32;
        while(cand){ int j=__builtin_ctz(cand); cand&=cand-1;
            if(ids[j]==UINT32_MAX) continue;
            float d=-sco[j];
            if(H->n>=R && d>=hp_top(H).d) continue;
            if(filt && !filt(vid[ids[j]], fctx)) continue;
            if(vis){ if(vis[ids[j]]==ep) continue; vis[ids[j]]=ep; }
            if(H->n>=R) hp_pop(H);
            hp_push(H,d,ids[j]); }
    }
}

static void kv_lut_build(const float *pqs, int M, int dp, const float *qp, int Dq, float *lutf, uint8_t *lut, float *base, float *invs, int topmax){
    float summin=0, maxrange=0;
    for(int m=0;m<M;m++){ float lo=1e30f, hi=-1e30f, q0=qp[dp*m], q1=(dp==2 && 2*m+1<Dq)? qp[2*m+1] : 0; float *lf=lutf+m*16; const float *pq=pqs+m*32;
#if defined(__AVX2__)
        const __m256 qq=_mm256_setr_ps(q0,q1,q0,q1,q0,q1,q0,q1); const __m256i ix=_mm256_setr_epi32(0,1,4,5,2,3,6,7);
        __m256 t0=_mm256_permutevar8x32_ps(_mm256_hadd_ps(_mm256_mul_ps(qq,_mm256_loadu_ps(pq)),_mm256_mul_ps(qq,_mm256_loadu_ps(pq+8))),ix);
        __m256 t1=_mm256_permutevar8x32_ps(_mm256_hadd_ps(_mm256_mul_ps(qq,_mm256_loadu_ps(pq+16)),_mm256_mul_ps(qq,_mm256_loadu_ps(pq+24))),ix);
        __m256 mn=_mm256_min_ps(t0,t1), mx=_mm256_max_ps(t0,t1);
        __m128 mn4=_mm_min_ps(_mm256_castps256_ps128(mn),_mm256_extractf128_ps(mn,1)), mx4=_mm_max_ps(_mm256_castps256_ps128(mx),_mm256_extractf128_ps(mx,1));
        mn4=_mm_min_ps(mn4,_mm_movehl_ps(mn4,mn4)); mn4=_mm_min_ps(mn4,_mm_shuffle_ps(mn4,mn4,1));
        mx4=_mm_max_ps(mx4,_mm_movehl_ps(mx4,mx4)); mx4=_mm_max_ps(mx4,_mm_shuffle_ps(mx4,mx4,1));
        lo=_mm_cvtss_f32(mn4); hi=_mm_cvtss_f32(mx4);
        _mm256_storeu_ps(lf,_mm256_sub_ps(t0,_mm256_set1_ps(lo))); _mm256_storeu_ps(lf+8,_mm256_sub_ps(t1,_mm256_set1_ps(lo)));
#elif KV_A64
        float32x4_t t[4], mn=vdupq_n_f32(1e30f), mx=vdupq_n_f32(-1e30f);
        for(int j=0;j<4;j++){ const float32x4x2_t c=vld2q_f32(pq+8*j); t[j]=vfmaq_n_f32(vmulq_n_f32(c.val[0],q0), c.val[1], q1); mn=vminq_f32(mn,t[j]); mx=vmaxq_f32(mx,t[j]); }
        lo=vminvq_f32(mn); hi=vmaxvq_f32(mx);
        for(int j=0;j<4;j++) vst1q_f32(lf+4*j, vsubq_f32(t[j],vdupq_n_f32(lo)));
#else
        for(int j=0;j<16;j++){ float t=q0*pq[2*j]+q1*pq[2*j+1]; lf[j]=t; if(t<lo)lo=t; if(t>hi)hi=t; }
        for(int j=0;j<16;j++) lf[j]-=lo;
#endif
        summin+=lo; if(hi-lo>maxrange) maxrange=hi-lo; }
    float top = 65000.0f/M < (float)topmax ? 65000.0f/M : (float)topmax;
    float scale = maxrange>0 ? top/maxrange : 1.0f;
#if defined(__AVX2__)
    { const __m256 vs=_mm256_set1_ps(scale), v255=_mm256_set1_ps(255.0f);
      for(int i=0;i<M*16;i+=16){                       /* 16 entries per step: round, clamp to 255, pack to u8 */
          __m256i a=_mm256_cvtps_epi32(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(lutf+i),vs),v255));
          __m256i b=_mm256_cvtps_epi32(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(lutf+i+8),vs),v255));
          __m256i w=_mm256_permute4x64_epi64(_mm256_packus_epi32(a,b),0xD8);   /* u16 lanes back in order 0..15 */
          __m256i u=_mm256_packus_epi16(w,w);                                    /* u8: lanes 0-7 in the low half, 8-15 in the high */
          _mm_storel_epi64((__m128i*)(lut+i),_mm256_castsi256_si128(u)); _mm_storel_epi64((__m128i*)(lut+i+8),_mm256_extracti128_si256(u,1)); } }
#elif KV_A64
    for(int i=0;i<M*16;i+=16){ uint16x4_t h[4]; for(int j=0;j<4;j++) h[j]=vqmovun_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(lutf+i+4*j),scale)));
        vst1q_u8(lut+i, vcombine_u8(vqmovn_u16(vcombine_u16(h[0],h[1])), vqmovn_u16(vcombine_u16(h[2],h[3])))); }
#else
    for(int i=0;i<M*16;i++){ int r=(int)lrintf(lutf[i]*scale); lut[i]=(uint8_t)(r>255?255:r); }
#endif
    memset(lut+M*16,0,64);
    *base=summin; *invs=1.0f/scale;
}

static int kv_count_ge(const float *qc, int n, float T){
    int c=0, i=0;
#if defined(__AVX2__)
    const __m256 vT=_mm256_set1_ps(T); __m256i A=_mm256_setzero_si256(), B=A;
    for(; i+16<=n; i+=16){
        A=_mm256_sub_epi32(A,_mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(qc+i),vT,_CMP_GE_OQ)));
        B=_mm256_sub_epi32(B,_mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(qc+i+8),vT,_CMP_GE_OQ))); }
    A=_mm256_add_epi32(A,B);
    __m128i a4=_mm_add_epi32(_mm256_castsi256_si128(A),_mm256_extracti128_si256(A,1));
    a4=_mm_add_epi32(a4,_mm_shuffle_epi32(a4,0x4E)); a4=_mm_add_epi32(a4,_mm_shuffle_epi32(a4,0xB1));
    c=_mm_cvtsi128_si32(a4);
#endif
    for(; i<n; i++) c += qc[i]>=T;
    return c;
}

static void kv_minmax(const float *qc, int n, float *mn, float *mx){
    float a=qc[0], b=qc[0]; int i=0;
#if defined(__AVX2__)
    if(n>=8){ __m256 A=_mm256_loadu_ps(qc), B=A;
        for(i=8; i+8<=n; i+=8){ __m256 y=_mm256_loadu_ps(qc+i); A=_mm256_min_ps(A,y); B=_mm256_max_ps(B,y); }
        float ta[8], tb[8]; _mm256_storeu_ps(ta,A); _mm256_storeu_ps(tb,B);
        a=ta[0]; b=tb[0]; for(int u=1;u<8;u++){ a = ta[u]<a ? ta[u] : a; b = tb[u]>b ? tb[u] : b; } }
#endif
    for(; i<n; i++){ a = qc[i]<a ? qc[i] : a; b = qc[i]>b ? qc[i] : b; }
    *mn=a; *mx=b;
}

static int kv_search_ivf_(KciVecSearcher *ks, const float *query, int k, int nprobe, int rerank_n,
                          uint64_t *out_ids, float *out_scores){
    if(!ks || !ks->v->ivf) return -1;
    KciVec *v=ks->v; const struct KvIvf *f=v->ivf; int D=v->dim, M=f->M;
    if(k<1) k=1;
    if(rerank_n<k) rerank_n=k;
    if(nprobe<1) nprobe=1;
    if(nprobe>f->nlist) nprobe=f->nlist;
    KvIvfScr *z=(KvIvfScr*)ks->ivf;
    if(!z || z->n!=f->nlistp){
        if(z) kv_ivf_scr_free(z);
        z=calloc(1,sizeof *z); ks->ivf=z; if(!z) return -1;
        z->n=f->nlistp; z->qcb=f->nlistp*sizeof(float); z->qc=malloc(z->qcb); z->lh=malloc(f->nlistp*sizeof(He)); z->lh2=malloc(f->nlistp*sizeof(He));
        z->lutb=(size_t)(M+4)*16; z->lut=malloc(z->lutb); z->lutfb=(size_t)M*16*sizeof(float); z->lutf=malloc(z->lutfb);
        z->q1b = f->d1 ? (size_t)f->d1*sizeof(float) : 0; z->q1 = f->d1 ? malloc(z->q1b) : NULL;
        if(!z->qc||!z->lh||!z->lh2||!z->lut||!z->lutf||(f->d1&&!z->q1)) return -1;
    }
    l2norm(D, query, ks->qf); const float *q=ks->qf; float *qc=z->qc;
    /* 1. centroid scores */
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    { uint8_t q8[f->D4*4+4]; float qa=0; for(int d=0;d<D;d++) if(fabsf(q[d])>qa) qa=fabsf(q[d]);
      float qs = qa>0 ? 127.0f/qa : 1.0f; memset(q8,128,sizeof q8);
      for(int d=0;d<D;d++){ int r=(int)lrintf(q[d]*qs); q8[d]=(uint8_t)((r<-127?-127:(r>127?127:r))+128); }
      float inv=1.0f/(qs*f->c8scale);
      for(int g=0; g<f->nlistp/16; g++){ __m512i acc=_mm512_setzero_si512(); const int8_t *cg=f->c8+(size_t)g*f->D4*64;
          for(int d4=0; d4<f->D4; d4++){ uint32_t w; memcpy(&w,q8+4*d4,4);
              acc=_mm512_dpbusd_epi32(acc,_mm512_set1_epi32((int)w),_mm512_loadu_si512((const void*)(cg+d4*64))); }
          acc=_mm512_sub_epi32(acc,_mm512_loadu_si512((const void*)(f->c8sum+g*16)));
          _mm512_storeu_ps(qc+g*16,_mm512_mul_ps(_mm512_cvtepi32_ps(acc),_mm512_set1_ps(inv))); } }
#elif defined(__AVX2__)
    { uint8_t q8[f->D4*4+4]; float qa=0; for(int d=0;d<D;d++) if(fabsf(q[d])>qa) qa=fabsf(q[d]);
      float qs = qa>0 ? 63.0f/qa : 1.0f; memset(q8,64,sizeof q8);
      for(int d=0;d<D;d++){ int r=(int)lrintf(q[d]*qs); q8[d]=(uint8_t)((r<-63?-63:(r>63?63:r))+64); }
      float inv=1.0f/(qs*f->c8scale); const __m256i ones=_mm256_set1_epi16(1); const __m256 vinv=_mm256_set1_ps(inv);
      for(int g=0; g<f->nlistp/16; g++){ __m256i a0=_mm256_setzero_si256(), a1=a0; const int8_t *cg=f->c8+(size_t)g*f->D4*64;
          for(int d4=0; d4<f->D4; d4++){ uint32_t w; memcpy(&w,q8+4*d4,4); __m256i qv=_mm256_set1_epi32((int)w);
              a0=_mm256_add_epi32(a0,_mm256_madd_epi16(_mm256_maddubs_epi16(qv,_mm256_loadu_si256((const __m256i*)(cg+d4*64))),ones));
              a1=_mm256_add_epi32(a1,_mm256_madd_epi16(_mm256_maddubs_epi16(qv,_mm256_loadu_si256((const __m256i*)(cg+d4*64+32))),ones)); }
          a0=_mm256_sub_epi32(a0,_mm256_srai_epi32(_mm256_loadu_si256((const __m256i*)(f->c8sum+g*16)),1));
          a1=_mm256_sub_epi32(a1,_mm256_srai_epi32(_mm256_loadu_si256((const __m256i*)(f->c8sum+g*16+8)),1));
          _mm256_storeu_ps(qc+g*16,_mm256_mul_ps(_mm256_cvtepi32_ps(a0),vinv));
          _mm256_storeu_ps(qc+g*16+8,_mm256_mul_ps(_mm256_cvtepi32_ps(a1),vinv)); } }
#else
    for(int c=0;c<f->nlist;c++) qc[c]=fdot(D,q,f->cent+(size_t)c*D);
#endif
    /* 2. the best nprobe lists, nearest first */
    He *lh=z->lh; int cnt=0; float qmax;                     /* qmax: the nearest centroid's score (probe gap) */
    { float T, a, b; kv_minmax(qc, f->nlist, &a, &b); qmax=b;
      if(nprobe>=f->nlist) T=-1e30f;
      else { int goal=nprobe+nprobe/4+8; T=a;
          for(int it=0; it<16 && b>a; it++){ float mid=0.5f*(a+b); int nc=kv_count_ge(qc, f->nlist, mid);
              if(nc>=nprobe){ a=mid; T=mid; if(nc<=goal) break; } else b=mid; } }
#if defined(__AVX512F__)
      { const __m512 vT=_mm512_set1_ps(T);
        for(int c=0;c<f->nlist;c+=16){
            __mmask16 lim = (f->nlist-c>=16) ? (__mmask16)0xFFFF : (__mmask16)((1u<<(f->nlist-c))-1);
            uint32_t m=_mm512_mask_cmp_ps_mask(lim,_mm512_loadu_ps(qc+c),vT,_CMP_GE_OQ);
            while(m){ int b=__builtin_ctz(m); m&=m-1; lh[cnt].d=-qc[c+b]; lh[cnt].id=(uint32_t)(c+b); cnt++; } } }
#elif defined(__AVX2__)
      { const __m256 vT=_mm256_set1_ps(T); int c=0;
        for(; c+8<=f->nlist; c+=8){
            uint32_t m=(uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(qc+c),vT,_CMP_GE_OQ));
            while(m){ int b=__builtin_ctz(m); m&=m-1; lh[cnt].d=-qc[c+b]; lh[cnt].id=(uint32_t)(c+b); cnt++; } }
        for(; c<f->nlist; c++) if(qc[c]>=T){ lh[cnt].d=-qc[c]; lh[cnt].id=(uint32_t)c; cnt++; } }
#else
      for(int c=0;c<f->nlist;c++) if(qc[c]>=T){ lh[cnt].d=-qc[c]; lh[cnt].id=(uint32_t)c; cnt++; }
#endif
    }
    if(cnt<nprobe){ cnt=f->nlist; for(int c=0;c<f->nlist;c++){ lh[c].d=-qc[c]; lh[c].id=(uint32_t)c; } }
    { He *o=z->lh2; float lo=1e30f, hi=-1e30f;
      for(int i=0;i<cnt;i++){ float x=lh[i].d; lo = x<lo ? x : lo; hi = x>hi ? x : hi; }
      float inv = hi>lo ? (float)(KV_SEL_B-1)/(hi-lo) : 0.0f;
      int cntb[KV_SEL_B+1]; memset(cntb,0,sizeof cntb);
      for(int i=0;i<cnt;i++){ int kk=(int)((lh[i].d-lo)*inv); kk = kk<0 ? 0 : (kk>=KV_SEL_B ? KV_SEL_B-1 : kk); cntb[kk+1]++; }
      for(int kk=0;kk<KV_SEL_B;kk++) cntb[kk+1]+=cntb[kk];                  /* cntb[kk] = where bucket kk starts */
      int fill[KV_SEL_B]; memcpy(fill,cntb,sizeof fill);
      for(int i=0;i<cnt;i++){ int kk=(int)((lh[i].d-lo)*inv); kk = kk<0 ? 0 : (kk>=KV_SEL_B ? KV_SEL_B-1 : kk); o[fill[kk]++]=lh[i]; }
      if(nprobe<cnt){ int kb=0; while(cntb[kb+1]<=nprobe) kb++;              /* the bucket the cut falls in */
          if(cntb[kb]<nprobe) select_smallest(o+cntb[kb], cntb[kb+1]-cntb[kb], nprobe-cntb[kb]); }
      z->lh2=lh; z->lh=o; lh=o; }
    if(ks->gap>0){ float lim=-qmax+ks->gap; int mp = ks->minp<nprobe ? ks->minp : nprobe;
        int np2=0; for(int i=0;i<nprobe;i++) np2 += lh[i].d<=lim;
        if(np2<nprobe){
            if(np2<mp){ select_smallest(lh, nprobe, mp); np2=mp; }
            else { He *o=z->lh2; int w=0;
                for(int i=0;i<nprobe;i++) if(lh[i].d<=lim) o[w++]=lh[i];
                for(int i=0;i<nprobe;i++) if(!(lh[i].d<=lim)) o[w++]=lh[i];
                z->lh2=lh; z->lh=o; lh=o; }
            nprobe=np2; } }
    Heap *H=&ks->s.W; H->n=0;
    He *sa=NULL; int sn=0;                          /* the shortlist handed to the re-rank (heap or table-scan buffer) */
    uint16_t *vis=NULL, ep=0;
    if(f->soar>0){
        if(ks->s.vis16n<v->count){ uint16_t *nv=realloc(ks->s.vis,(size_t)v->count*sizeof(uint16_t)); if(!nv) return -1;
            memset(nv,0,(size_t)v->count*sizeof(uint16_t)); ks->s.vis=nv; ks->s.vis16n=v->count; ks->s.epoch=0; }
        if(++ks->s.epoch==0){ memset(ks->s.vis,0,(size_t)ks->s.vis16n*sizeof(uint16_t)); ks->s.epoch=1; }
        vis=ks->s.vis; ep=ks->s.epoch; }
    if(f->lr){
        int lr=f->lr, ld=f->ld; float qu[256] __attribute__((aligned(64))); uint8_t qu8[256]; uint8_t q8[f->LD4*4+4];   /* lr <= 256 */
        const float qtop = KV_LR_QOFF==128 ? 127.0f : 63.0f;
        const float *qq=q; if(f->d1){ kv_proj(f, D, q, z->q1); qq=z->q1; }   /* bases live in the projected space */
        float qa=0; for(int d=0;d<ld;d++) if(fabsf(qq[d])>qa) qa=fabsf(qq[d]);
        float qs = qa>0 ? qtop/qa : 1.0f; memset(q8,KV_LR_QOFF,sizeof q8);
        for(int d=0;d<ld;d++){ int r=(int)lrintf(qq[d]*qs); int t=(int)qtop; q8[d]=(uint8_t)((r<-t?-t:(r>t?t:r))+KV_LR_QOFF); }
        for(int p=0;p<nprobe;p++){ int c=lh[p].id; const KvList *L=&f->lists[c]; if(!L->n) continue;
            if(p+1<nprobe){ const KvList *nx=&f->lists[lh[p+1].id]; if(nx->codes) for(size_t o=0;o<4096 && o<nx->capb*f->bb;o+=64) __builtin_prefetch((const char*)nx->codes+o); }
            kv_lr_project(f, L, q8, 1.0f/(qs*L->uscale), qu);
            float qm=0; for(int t=0;t<lr;t++) if(fabsf(qu[t])>qm) qm=fabsf(qu[t]);
            float qus = qm>0 ? qtop/qm : 1.0f; int tt=(int)qtop;
            for(int t=0;t<lr;t++){ int r=(int)lrintf(qu[t]*qus); qu8[t]=(uint8_t)((r<-tt?-tt:(r>tt?tt:r))+KV_LR_QOFF); }
            kv_scan_lr(f, L, qu8, L->cscale/qus, qc[c], H, rerank_n, vis, ep, ks->filt, ks->fctx, v->vid); }
        sa=H->a; sn=H->n;
    } else {
    const float *qp=q; int Dq=D;
    if(f->d1){ kv_proj(f, D, q, z->q1); qp=z->q1; Dq=f->d1;
        for(int p=0;p<nprobe;p++){ int c=lh[p].id; qc[c]=fdot(f->d1, z->q1, f->cent1+(size_t)c*f->d1); } }   /* qc reused: lists are chosen */
    float summin, invs; kv_lut_build(f->pq, M, f->dp, qp, Dq, z->lutf, z->lut, &summin, &invs, KV_LUT_TOP);
    /* 4. scan the lists into a shortlist of rerank_n */
    int cap = rerank_n<16 ? rerank_n+48 : 3*rerank_n;
    if(z->slcap<cap+32){ He *nb=realloc(z->sl,(size_t)(cap+32)*sizeof(He)); if(!nb) return -1; z->sl=nb; z->slcap=cap+32; }   /* +32: a block's stores past cap */
    KvSl S={z->sl, 0, cap, rerank_n, 1e30f};
    int pb=1; while((1<<pb)<nprobe) pb++;
    uint32_t pmax = pb>=32 ? 0 : (uint32_t)(1ull<<(32-pb));
    int defer = !vis && !ks->filt && pb<24 && f->nmax<=pmax;
    for(int p=0;p<nprobe;p++){ int c=lh[p].id;
        if(p+2<nprobe) __builtin_prefetch(&f->lists[lh[p+2].id]);
        if(p+1<nprobe){ const KvList *nx=&f->lists[lh[p+1].id]; if(nx->codes) for(int o=0;o<KV_PF_NEXT && o<(int)(nx->capb*M*16);o+=64) __builtin_prefetch((const char*)nx->codes+o); }
        kv_scan_list(f, &f->lists[c], z->lut, qc[c]+summin, invs, &S, defer ? (uint32_t)p<<(32-pb) : UINT32_MAX,
                     vis, ep, ks->filt, ks->fctx, v->vid); }
    kv_sl_compact(&S);
    if(defer){                                       /* rows of the survivors; cleared entries (forget) drop out */
        uint32_t lo=pmax-1; int w=0;
        for(int i=0;i<S.n;i++) __builtin_prefetch(f->lists[lh[S.a[i].id>>(32-pb)].id].ids+(S.a[i].id&lo));
        for(int i=0;i<S.n;i++){ uint32_t r=f->lists[lh[S.a[i].id>>(32-pb)].id].ids[S.a[i].id&lo];
            S.a[w].d=S.a[i].d; S.a[w].id=r; w += r!=UINT32_MAX; }
        S.n=w; }
    sa=S.a; sn=S.n;
    }
    /* 5. float re-rank, top-k live */
    int m=sn; He *t=ks->s.tmp;
    if(m+(int)f->nfar>ks->s.tmpcap){ ks->s.tmpcap=m+(int)f->nfar; ks->s.tmp=t=realloc(ks->s.tmp,sizeof(He)*ks->s.tmpcap); if(!t) return -1; }
    memcpy(t,sa,sizeof(He)*m);
    if(f->nfar){ uint8_t seen[f->nfar]; memset(seen,0,f->nfar);
        for(int i=0;i<sn;i++){ uint32_t r=t[i].id;
            if(r<f->farbn && (f->farbit[r>>3]>>(r&7)&1)){ uint32_t lo=0, hi=f->nfar;
                while(lo<hi){ uint32_t md=(lo+hi)/2; if(f->far[md]<r) lo=md+1; else hi=md; }
                if(lo<f->nfar && f->far[lo]==r) seen[lo]=1; } }
        for(uint32_t j=0;j<f->nfar;j++){ uint32_t r=f->far[j];
            if(seen[j] || r>=v->count || (v->dead && v->dead[r])) continue;
            if(ks->filt && !ks->filt(v->vid[r], ks->fctx)) continue;
            t[m].id=r; t[m].d=0; m++; } }
    if(ks->rerank_i8 || (!v->vf && !v->ffn)){
        sq_encode_q(v, q, ks->q); if(KV_CL(v)) kv_sc8=1;
        for(int i=0;i<m;i++){ const char *p=(const char*)(v->vq+(size_t)t[i].id*D); for(int o=0;o<D;o+=64) __builtin_prefetch(p+o); }
        for(int i=0;i<m;i++) t[i].d=-(float)sdot(v, ks->q, v->vq+(size_t)t[i].id*D);
        return emit_topk(v, t, m, k, 1.0f/(v->gs*v->gs), out_ids, out_scores);
    }
    if(!v->vf && v->ffn){
        float x[D], u[D];
        for(int i=0;i<m;i++){
            uint32_t r=t[i].id;
            if(v->dead && v->dead[r]){ t[i].d=1e30f; continue; }
            if(v->ffn(v->vid[r], x, v->fctx)!=0){ t[i].d=1e30f; continue; }   /* gone from the source */
            l2norm(D, x, u);
            t[i].d=-fdot(D, q, u);
        }
        kv_wipe(x, sizeof x); kv_wipe(u, sizeof u);
        int w=0; for(int i=0;i<m;i++) if(t[i].d<1e30f) t[w++]=t[i];
        return emit_topk(v, t, w, k, 1.0f, out_ids, out_scores);
    }
    { size_t rb=(size_t)D*sizeof(float);
      for(int i=0;i<m;i++){ const char *p=(const char*)(v->vf+(size_t)t[i].id*D); for(size_t o=0;o<rb;o+=64) __builtin_prefetch(p+o); } }
    for(int i=0;i<m;i++) t[i].d=-fdot(D, q, v->vf+(size_t)t[i].id*D);
    kv_refine_close(v, q, t, m, k);
    return emit_topk(v, t, m, k, 1.0f, out_ids, out_scores);
}

#ifndef KV_QG_LUT_TOP
#define KV_QG_LUT_TOP 255
#endif
struct KvQg { int M, dp, nblk, nfull, half; size_t stride, hdr; float *pq; double eta; uint8_t *blocks; uint32_t n;
               int cd, D; float *R;
               int8_t *R8; float *r8inv;
               int8_t *P8; float ps;
               int gd;
               int ro;
               float *pst;
               int res; size_t bo; float *wd; };
static int kv_qg_idb(const struct KvQg *g){ return g->res==2 && g->n<=(1u<<24) ? 3 : 4; }
#ifndef KV_QG_TIGHT_AL
#define KV_QG_TIGHT_AL 16
#endif
/* hdr, bo, stride from the other numbers of g (n, M, nfull, half, res) */
static void kv_qg_layout(const struct KvQg *g, size_t M0, size_t *hdr, size_t *bo, size_t *stride){
    const size_t cb=(size_t)g->nfull*g->M*16+(g->half ? (size_t)((g->M+1)/2)*16 : 0);
    if(g->res==2){ *hdr=0; *bo=cb; *stride=(cb+8+M0*(size_t)(kv_qg_idb(g)+1)+KV_QG_TIGHT_AL-1)/KV_QG_TIGHT_AL*KV_QG_TIGHT_AL; return; }
    *bo=4+4*M0; *hdr=(4+(g->res ? 8 : 4)*M0+63)/64*64; *stride=(*hdr+cb+63)/64*64;
}
static inline uint32_t kv_qg_id3(const uint8_t *p, uint32_t j){ return (uint32_t)p[3*j] | (uint32_t)p[3*j+1]<<8 | (uint32_t)p[3*j+2]<<16; }
static void kv_qg_free(struct KvQg *g){
    if(!g) return;
    if(g->ro){ free(g->pst); free(g); return; }
    if(g->blocks && g->n) kv_wipe(g->blocks, (size_t)g->n*g->stride);   /* the vectors' codes, and who is next to whom */
    if(g->pq) kv_wipe(g->pq, (size_t)(g->M+1)*32*sizeof(float));
    if(g->R) kv_wipe(g->R, (size_t)g->D*g->cd*sizeof(float));
    if(g->R8) kv_wipe(g->R8, (size_t)g->D*g->cd);
    if(g->P8 && g->n) kv_wipe(g->P8, (size_t)g->n*g->cd);
    free(g->wd); free(g->pst); free(g->P8); free(g->R8); free(g->r8inv); free(g->R); free(g->blocks); free(g->pq); free(g);
}
/* a node's unit vector: the retained float row, or the int8 row scaled back */
static void kv_qg_row(const KciVec *v, uint32_t i, float *x){
    int D=v->dim;
    if(v->vf){ memcpy(x, v->vf+(size_t)i*D, (size_t)D*sizeof(float)); return; }
    const int8_t *r=vrow(v,i); float inv = v->gs>0 ? 1.0f/v->gs : 1.0f;
    for(int d=0;d<D;d++) x[d]=(float)r[d]*inv;
}
static void kv_qg_proj(const struct KvQg *g, const float *x, float *y){
    const int D=g->D, cd=g->cd;
    for(int j=0;j<cd;j++) y[j]=0;
    for(int p=0;p<D;p++){ const float xp=x[p]; const float *row=g->R+(size_t)p*cd; for(int j=0;j<cd;j++) y[j]+=xp*row[j]; }
}
typedef struct { const KciVec *v; const struct KvQg *g; uint8_t *cv; } KvQgEnc;
static void kv_qg_enc_run(void *a, size_t lo, size_t hi){ KvQgEnc *e=a; int D=e->v->dim;
    float x[D], zero[D]; memset(zero,0,sizeof zero);
    const int cd=e->g->cd; float y[cd ? cd : 1];
    for(size_t i=lo;i<hi;i++){ kv_qg_row(e->v, (uint32_t)i, x);
        if(cd){ kv_qg_proj(e->g, x, y); if(!e->g->res) kv_encode_res(e->g->pq, e->g->M, e->g->dp, e->g->eta, y, zero, e->g->gd, e->cv+i*(size_t)e->g->M);
            if(e->g->P8){ int8_t *r=e->g->P8+i*(size_t)cd; const float ps=e->g->ps;
                for(int j=0;j<cd;j++){ int t=(int)lrintf(e->g->pst ? y[j]/e->g->pst[j] : y[j]*ps); r[j]=(int8_t)(t < -127 ? -127 : (t > 127 ? 127 : t)); } } }
        else kv_encode_res(e->g->pq, e->g->M, e->g->dp, e->g->eta, x, zero, D, e->cv+i*(size_t)e->g->M); }
    kv_wipe(y, sizeof y);
    kv_wipe(x, sizeof x);
}
typedef struct { KciVec *v; struct KvQg *g; const uint8_t *cv; } KvQgFill;
static void kv_qg_fill_run(void *a, size_t lo, size_t hi){ KvQgFill *f=a; KciVec *v=f->v; struct KvQg *g=f->g; int M=g->M;
    for(size_t i=lo;i<hi;i++){
        uint8_t *b=g->blocks+i*g->stride; memset(b,0,g->stride);
        const uint32_t *lk=g_l0(v,(uint32_t)i); uint32_t cnt=lk[0]; if(cnt>(uint32_t)v->M0) cnt=(uint32_t)v->M0;
        uint32_t *ids=(uint32_t*)(b+4), w=0;
        for(uint32_t j=0;j<cnt;j++){ uint32_t nb=lk[1+j]; if(nb>=v->gN) continue;
            ids[w]=nb; const uint8_t *cd=f->cv+(size_t)nb*M;
            if(w < (uint32_t)g->nfull*32){
                uint8_t *codes=b+g->hdr+(size_t)(w>>5)*M*16; int lo16=(w&31)<16;
                for(int m=0;m<M;m++){ uint8_t *byte=codes+(size_t)m*16+(w&15); *byte = lo16 ? (uint8_t)((*byte&0xF0)|cd[m]) : (uint8_t)((*byte&0x0F)|(cd[m]<<4)); }
            } else {
                uint8_t *codes=b+g->hdr+(size_t)g->nfull*M*16; uint32_t j=w-(uint32_t)g->nfull*32;
                for(int m=0;m<M;m++){ uint8_t *byte=codes+(size_t)(m>>1)*16+j; *byte = (m&1) ? (uint8_t)((*byte&0x0F)|(cd[m]<<4)) : (uint8_t)((*byte&0xF0)|cd[m]); }
            }
            w++; }
        *(uint32_t*)b=w;
    }
}
static void kv_qg_resfill_run(void *a, size_t lo, size_t hi){ KvQgFill *f=a; KciVec *v=f->v; struct KvQg *g=f->g; const int M=g->M, G=g->gd, cdn=g->cd;
    uint8_t cd[M]; const float ips=1.0f/g->ps;
    for(size_t i=lo;i<hi;i++){
        uint8_t *b=g->blocks+i*g->stride; memset(b,0,g->stride);
        const int8_t *pc=g->P8+i*(size_t)cdn;
        const uint32_t *lk=g_l0(v,(uint32_t)i); uint32_t cnt=lk[0]; if(cnt>(uint32_t)v->M0) cnt=(uint32_t)v->M0;
        uint32_t idt[g->res==2 ? v->M0 : 1]; float Bt[g->res==2 ? v->M0 : 1];
        uint32_t *ids = g->res==2 ? idt : (uint32_t*)(b+4), w=0; float *B = g->res==2 ? Bt : (float*)(b+g->bo);
        for(uint32_t j=0;j<cnt;j++){ uint32_t nb=lk[1+j]; if(nb>=v->gN) continue;
            ids[w]=nb; const int8_t *po=g->P8+(size_t)nb*cdn; memset(cd,0,(size_t)M); double num=0, den=0;
            for(int d=0;d<G;d++){ float r=(float)(po[d]-pc[d])*(g->pst ? g->pst[d] : ips), wdd=g->wd[d]; int sg=r>0, big=fabsf(r)>wdd; float lev=(big?1.5f:0.5f)*wdd;
                num+=(double)fabsf(r)*lev; den+=(double)lev*lev; cd[d>>1]|=(uint8_t)((sg|(big<<1))<<((d&1)*2)); }
            B[w]= den>0 ? (float)(num/den) : 0.0f;
            if(w < (uint32_t)g->nfull*32){
                uint8_t *codes=b+g->hdr+(size_t)(w>>5)*M*16; int lo16=(w&31)<16;
                for(int m=0;m<M;m++){ uint8_t *byte=codes+(size_t)m*16+(w&15); *byte = lo16 ? (uint8_t)((*byte&0xF0)|cd[m]) : (uint8_t)((*byte&0x0F)|(cd[m]<<4)); }
            } else {
                uint8_t *codes=b+g->hdr+(size_t)g->nfull*M*16; uint32_t jj=w-(uint32_t)g->nfull*32;
                for(int m=0;m<M;m++){ uint8_t *byte=codes+(size_t)(m>>1)*16+jj; *byte = (m&1) ? (uint8_t)((*byte&0x0F)|(cd[m]<<4)) : (uint8_t)((*byte&0xF0)|cd[m]); }
            }
            w++; }
        if(g->res==2){ uint8_t *t=b+g->bo; const int ib=kv_qg_idb(g); float mx=0; for(uint32_t j=0;j<w;j++) if(B[j]>mx) mx=B[j];
            const float st=mx/255.0f, ist = mx>0 ? 255.0f/mx : 0.0f; memcpy(t,&w,4); memcpy(t+4,&st,4); t+=8;
            for(uint32_t j=0;j<w;j++){ for(int k=0;k<ib;k++) t[(size_t)j*ib+k]=(uint8_t)(ids[j]>>(8*k)); t[(size_t)v->M0*ib+j]=(uint8_t)lrintf(B[j]*ist); } }
        else *(uint32_t*)b=w;
    }
}
static int kv_qg_build(KciVec *v, int dims_per_code, int cdims, int gdims, int threads, int res){
    if(!v || !v->built || !v->l0 || v->gN==0 || v->gN!=v->count) return -1;
    if(dims_per_code!=0 && dims_per_code!=1 && dims_per_code!=2) return -1;
    int D=v->dim, dp = dims_per_code ? dims_per_code : 1;
    if(cdims<0 || (cdims && (cdims<8 || (cdims&1) || cdims>=D))) return -1;
    if(gdims<0 || (gdims && (!cdims || gdims<8 || (gdims&1) || gdims>cdims))) return -1;
    if(res && (!cdims || dims_per_code!=2)) return -1;
    if(!gdims) gdims=cdims;
    const int Dc = cdims ? gdims : D;                  /* what the codes cover */
    struct KvQg *g=calloc(1,sizeof *g); if(!g) return -1;
    g->gd=gdims; g->dp=dp; g->M = dp==2 ? (Dc+1)/2 : Dc; g->nblk=(v->M0+31)/32; g->cd=cdims; g->D=D;
    g->nfull=v->M0/32; g->half = v->M0%32>0 && v->M0%32<=16;
    if(!g->half) g->nfull=g->nblk;
    { const char *e=getenv("KCI_VEC_QG_NO_HALF"); if(e && *e=='1'){ g->half=0; g->nfull=g->nblk; } }
    g->res = res ? 2 : 0;
    { const char *e=getenv("KCI_VEC_QG_WIDE"); if(e && *e=='1' && g->res) g->res=1; }
    g->n=v->gN; kv_qg_layout(g, (size_t)v->M0, &g->hdr, &g->bo, &g->stride); g->n=0;
    float t = v->ivf_avqt>0 ? v->ivf_avqt : (float)KV_IVF_T;
    g->eta=(Dc-1)*(double)t*t/(1-(double)t*t);
    size_t N=v->gN, ns = N<65536 ? N : 65536, step=N/ns, bytes=N*g->stride;
    float *S=malloc(ns*(size_t)D*sizeof(float)); uint8_t *cv=malloc(N*(size_t)g->M); g->pq=malloc((size_t)(g->M+1)*32*sizeof(float));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    { void *p=NULL; size_t al=(size_t)2<<20, sz=(bytes+al-1)/al*al;
      if(bytes>=al && posix_memalign(&p,al,sz)==0){ madvise(p,sz,MADV_HUGEPAGE); g->blocks=p; } }
#endif
    if(!g->blocks) g->blocks=malloc(bytes);
    int ok = S && cv && g->pq && g->blocks;
    if(ok){
        for(size_t i=0;i<ns;i++) kv_qg_row(v, (uint32_t)(i*step), S+i*(size_t)D);          /* 1. codebooks from a sample */
        if(cdims){
            g->R=malloc((size_t)D*cdims*sizeof(float)); ok = g->R && kv_pca(S, ns, D, cdims, threads, g->R)==0;
            if(ok){ float y[cdims]; for(size_t i=0;i<ns;i++){ kv_qg_proj(g, S+i*(size_t)D, y); memcpy(S+i*(size_t)cdims, y, (size_t)cdims*sizeof(float)); } }
#ifndef KV_QG_NO_SHORT
            if(ok){ size_t pb=(size_t)v->gN*cdims; float mx=0;
                for(size_t i=0;i<ns*(size_t)cdims;i++){ float a=fabsf(S[i]); if(a>mx) mx=a; }
                if(mx>0){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                    { void *pp=NULL; size_t al=(size_t)2<<20, sz=(pb+al-1)/al*al;
                      if(pb>=al && posix_memalign(&pp,al,sz)==0){ madvise(pp,sz,MADV_HUGEPAGE); g->P8=pp; } }
#endif
                    if(!g->P8) g->P8=malloc(pb);
                    g->ps=127.0f/mx;
                    if(g->res==2 && g->P8 && (g->pst=malloc((size_t)cdims*sizeof(float)))) for(int j=0;j<cdims;j++){ float mj=0;
                        for(size_t i=0;i<ns;i++){ float a=fabsf(S[i*(size_t)cdims+j]); if(a>mj) mj=a; }
                        if(mj<mx*1e-3f) mj=mx*1e-3f;
                        g->pst[j]=sqrtf(mj*mx)/127.0f; } } }
#endif
            if(ok && gdims<cdims) for(size_t i=1;i<ns;i++) memmove(S+i*(size_t)gdims, S+i*(size_t)cdims, (size_t)gdims*sizeof(float));
#ifndef KV_QG_PROJ_FLOAT
            if(ok){ g->R8=malloc((size_t)D*cdims); g->r8inv=malloc((size_t)cdims*sizeof(float)); ok = g->R8 && g->r8inv; }
            if(ok) for(int j=0;j<cdims;j++){ float mx=0;
                for(int pp=0;pp<D;pp++){ float a=fabsf(g->R[(size_t)pp*cdims+j]); if(a>mx) mx=a; }
                float sc = mx>0 ? 127.0f/mx : 1.0f;
                for(int pp=0;pp<D;pp++) g->R8[(size_t)j*D+pp]=(int8_t)lrintf(g->R[(size_t)pp*cdims+j]*sc);
                g->r8inv[j] = v->gs>0 ? 1.0f/(sc*v->gs) : 1.0f/sc; }
#endif
        }
        if(ok && !g->res){ size_t np = ns<KV_PQ_SAMPLE ? ns : KV_PQ_SAMPLE;
        KvPqJob pj={S, np, ns/np, Dc, g->M, g->pq, 0, dp}; kv_par((size_t)g->M, threads, kv_pq_run, &pj); ok=!pj.fail; }
    }
    if(ok){ KvQgEnc e={v,g,cv}; kv_par(N, threads, kv_qg_enc_run, &e); }                   /* 2. every node's codes */
    if(ok && g->res && !g->P8) ok=0;                    /* the residuals are taken between short rows */
    if(ok && g->res){
        const int G=g->gd; double *acc=calloc((size_t)G,sizeof(double)); size_t np=0; g->wd=malloc((size_t)G*sizeof(float)); ok = acc && g->wd;
        if(ok){ size_t st = N>20000 ? N/20000 : 1;
            for(size_t i=0;i<N;i+=st){ const int8_t *pc=g->P8+i*(size_t)cdims; const uint32_t *lk=g_l0(v,(uint32_t)i); uint32_t cnt=lk[0]; if(cnt>(uint32_t)v->M0) cnt=(uint32_t)v->M0;
                for(uint32_t j=0;j<cnt;j++){ uint32_t nb=lk[1+j]; if(nb>=v->gN) continue; const int8_t *po=g->P8+(size_t)nb*cdims;
                    for(int d=0;d<G;d++){ double r=(double)(po[d]-pc[d]); acc[d]+=r*r; } np++; } }
            for(int d=0;d<G;d++) g->wd[d]=(float)(sqrt(acc[d]/(double)(np?np:1))*(g->pst ? g->pst[d] : 1.0/g->ps));
            for(int m=0;m<g->M;m++) for(int k=0;k<16;k++){ float *c=g->pq+(size_t)m*32+2*k;
                c[0]=((k&1)?1.0f:-1.0f)*((k&2)?1.5f:0.5f)*g->wd[2*m];
                c[1]= 2*m+1<G ? ((k&4)?1.0f:-1.0f)*((k&8)?1.5f:0.5f)*g->wd[2*m+1] : 0.0f; }
            KvQgFill fj={v,g,cv}; kv_par(N, threads, kv_qg_resfill_run, &fj); g->n=(uint32_t)N; }
        free(acc); free(g->wd); g->wd=NULL; }
    else
    if(ok){ KvQgFill fj={v,g,cv}; kv_par(N, threads, kv_qg_fill_run, &fj); g->n=(uint32_t)N; } /* 3. the blocks */
    if(S) kv_wipe(S, ns*(size_t)D*sizeof(float)); if(cv) kv_wipe(cv, N*(size_t)g->M);
    free(S); free(cv);
    if(!ok){ kv_qg_free(g); return -1; }
    kv_qg_free(v->qg); v->qg=g;
    return 0;
}
static int kv_pst_ok(const struct KvQg *g){ for(int j=0;j<g->cd;j++) if(!isfinite(g->pst[j]) || !(g->pst[j]>0)) return 0; return 1; }
static int kv_qg_shape_ok(const struct KvQg *g, size_t D, size_t M0){
    const int cd=g->cd, Dc = cd ? g->gd : (int)D; size_t h=0, b=0, st=0;
    if(g->M>0 && g->nfull>=0) kv_qg_layout(g, M0, &h, &b, &st);
    return (g->dp==1 || g->dp==2) && (g->res==0 || ((g->res==1 || g->res==2) && cd && g->dp==2)) && (cd==0 ? g->gd==0 : (cd>=8 && !(cd&1) && cd<(int)D && g->gd>=8 && !(g->gd&1) && g->gd<=cd))
        && g->M==(g->dp==2 ? (Dc+1)/2 : Dc) && g->nblk==(int)((M0+31)/32) && (g->half==0 || g->half==1)
        && (g->half ? (g->nfull==(int)(M0/32) && M0%32>0 && M0%32<=16) : g->nfull==g->nblk)
        && g->hdr==h && g->bo==b && g->stride==st
        && isfinite(g->eta);
}
static void *kv_big_alloc(size_t bytes){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    { void *p=NULL; size_t al=(size_t)2<<20, sz=(bytes+al-1)/al*al;
      if(bytes>=al && posix_memalign(&p,al,sz)==0){ madvise(p,sz,MADV_HUGEPAGE); return p; } }
#endif
    return malloc(bytes ? bytes : 1);
}
typedef struct { KciVec *v; const float *Q; const uint64_t *A; uint32_t nq; int per, k, ef, T; uint64_t **e; size_t *ne, *ce; } KvBr;
static void kv_br_part(void *ctx, size_t lo, size_t hi){
    KvBr *B=ctx; KciVec *v=B->v; const int D=v->dim;
    for(size_t c=lo;c<hi;c++){
        Scr s; scr_init(&s, v->gN, B->ef+16); float *tmp=malloc((size_t)D*sizeof(float)); int8_t *q=malloc((size_t)D);
        uint32_t *rows=malloc((size_t)B->k*sizeof(uint32_t)); He *met=malloc((size_t)(B->ef+16)*sizeof(He));
        if(!scr_ok(&s) || !tmp || !q || !rows || !met){ scr_free(&s); free(tmp); free(q); free(rows); free(met); continue; }
        uint32_t q0=(uint32_t)((uint64_t)B->nq*c/B->T), q1=(uint32_t)((uint64_t)B->nq*(c+1)/B->T);
        for(uint32_t i=q0;i<q1;i++){
            enc_query(v, B->Q+(size_t)i*kci_vec_dim(v), tmp, q);
            int m=search_collect(v, q, B->ef, &s); if(m<=0) continue;
            memcpy(met, s.tmp, (size_t)m*sizeof(He));
            for(int j=0;j<B->k;j++){ uint32_t r=h_get(v, B->A[(size_t)i*B->per+j]); rows[j]=r; }
            for(int j=0;j<B->k;j++){ uint32_t a=rows[j]; if(a==UINT32_MAX || a>=v->gN) continue;
                int seen=0; for(int t=0;t<m && !seen;t++) seen = met[t].id==a;
                if(seen) continue;
                uint32_t best=UINT32_MAX; float bd=0; const int8_t *xa=vrow(v,a);
                for(int t=0;t<m;t++){ float d=vdist(v, xa, vrow(v, met[t].id)); if(best==UINT32_MAX || d<bd){ bd=d; best=met[t].id; } }
                if(best==UINT32_MAX || best==a) continue;
                if(B->ne[c]==B->ce[c]){ size_t nc=B->ce[c]?B->ce[c]*2:4096; uint64_t *ne=realloc(B->e[c], nc*sizeof(uint64_t)); if(!ne) continue; B->e[c]=ne; B->ce[c]=nc; }
                B->e[c][B->ne[c]++] = ((uint64_t)best<<32) | a; }
            scr_next(&s);
        }
        scr_free(&s); free(tmp); free(q); free(rows); free(met);
    }
}
static int kv_u64_cmp(const void *a, const void *b){ uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return x<y?-1:x>y; }
static int kv_br_cmp(const void *a, const void *b){ const uint64_t *x=a, *y=b; return x[1]>y[1]?-1:x[1]<y[1]?1:(x[0]<y[0]?-1:x[0]>y[0]); }
/* see kci_vec.h */
int kci_vec_bridge(KciVec *v, const float *queries, uint32_t nq, const uint64_t *answers, int per_query, int k, int ef,
                   int per_node, int threads, uint64_t *out_stats){
    if(!v || !v->built || v->img || v->so || !v->l0 || v->gN!=v->count || v->gN<2 || v->l2!=0) return -1;
    if(k==0) k=per_query; if(per_node==0) per_node=v->M0/2;   /* the defaults: every answer given, half of a list */
    if(!queries || !answers || nq==0 || per_query<1 || k<1 || k>per_query || per_node<1 || per_node>v->M0) return -1;
    if(ef<0) return -1;
    if(ef==0) ef = k/2>8 ? k/2 : (k<8 ? k : 8);
    int T=default_threads(threads); if(T>64) T=64; if((uint32_t)T>nq) T=(int)nq;
    KvBr B={v,queries,answers,nq,per_query,k,ef,T,calloc(T,sizeof(uint64_t*)),calloc(T,sizeof(size_t)),calloc(T,sizeof(size_t))};
    uint8_t *nb=calloc(v->gN,1); int rc=-1; uint64_t *all=NULL, *uq=NULL;
    if(!B.e || !B.ne || !B.ce || !nb) goto done;
    kv_par((size_t)T, T, kv_br_part, &B);
    size_t n=0; for(int t=0;t<T;t++) n+=B.ne[t];
    all=malloc((n?n:1)*sizeof(uint64_t)); if(!all) goto done;
    n=0; for(int t=0;t<T;t++){ if(B.ne[t]) memcpy(all+n, B.e[t], B.ne[t]*sizeof(uint64_t)); n+=B.ne[t]; free(B.e[t]); B.e[t]=NULL; }
    qsort(all, n, sizeof(uint64_t), kv_u64_cmp);
    size_t nu=0; uq=malloc((n?n:1)*2*sizeof(uint64_t)); if(!uq) goto done;
    for(size_t i=0;i<n;){ size_t j=i; while(j<n && all[j]==all[i]) j++; uq[2*nu]=all[i]; uq[2*nu+1]=j-i; nu++; i=j; }
    qsort(uq, nu, 2*sizeof(uint64_t), kv_br_cmp);
    uint64_t added=0, replaced=0, skipped=0, had=0;
    for(size_t i=0;i<nu;i++){
        uint32_t src=(uint32_t)(uq[2*i]>>32), dst=(uint32_t)uq[2*i]; uint32_t *lk=g_l0(v,src); uint32_t L=lk[0];
        int dup=0; for(uint32_t e=1;e<=L && !dup;e++) dup = lk[e]==dst;
        if(dup){ had++; continue; }
        if(nb[src]>=per_node){ skipped++; continue; }
        if(L<(uint32_t)v->M0){ lk[L+1]=dst; lk[0]=L+1; nb[src]++; added++; continue; }
        uint32_t keep=L-nb[src], far_e=0; float fd=0;
        {
            for(uint32_t e=1;e<=keep;e++){ float ds=vdist(v, vrow(v,src), vrow(v,lk[e])), mn=0; int any=0;
                for(uint32_t f=1;f<=keep;f++){ if(f==e) continue; float d=vdist(v, vrow(v,lk[f]), vrow(v,lk[e])); if(!any || d<mn){ mn=d; any=1; } }
                float sc=ds-mn; if(!far_e || sc>fd){ fd=sc; far_e=e; } } }
        if(!far_e){ skipped++; continue; }
        lk[far_e]=lk[keep]; lk[keep]=dst; nb[src]++; replaced++;
    }
    uint32_t left=repair_reach(v);
    kv_qg_free(v->qg); v->qg=NULL;                  /* made from the old lists: build it again (kci_vec_build_qg) */
    if(out_stats){ out_stats[0]=n; out_stats[1]=nu; out_stats[2]=added; out_stats[3]=replaced; out_stats[4]=skipped+had; out_stats[5]=left; }
    rc=0;
done:
    if(B.e) for(int t=0;t<T;t++) free(B.e[t]);
    free(B.e); free(B.ne); free(B.ce); free(nb); free(all); free(uq);
    return rc;
}
int kci_vec_build_qg(KciVec *v, int dims_per_code, int threads){ return kv_qg_build(v, dims_per_code, 0, 0, threads, 0); }
int kci_vec_build_qg_ex(KciVec *v, int dims_per_code, int code_dims, int threads){ return kv_qg_build(v, dims_per_code, code_dims, 0, threads, 0); }
int kci_vec_build_qg_gate(KciVec *v, int dims_per_code, int code_dims, int gate_dims, int threads){ return kv_qg_build(v, dims_per_code, code_dims, gate_dims, threads, 0); }
int kci_vec_build_qg_res(KciVec *v, int code_dims, int gate_dims, int threads){
    if(code_dims<=0) return -1;
    int r=kv_qg_build(v, 2, code_dims, gate_dims, threads, 1);
    if(r==0 && !v->qg->P8){ kv_qg_free(v->qg); v->qg=NULL; return -1; }   /* needs the short rows */
    return r; }
int64_t kci_vec_qg_bytes(const KciVec *v){ return v && v->qg ? (int64_t)((size_t)v->qg->n*v->qg->stride + (size_t)(v->qg->M+1)*32*sizeof(float)) : 0; }

static inline void kv_qg_sum32(const uint8_t *blk, const uint8_t *lut, int M, uint16_t *out){
#if defined(__AVX2__)
    __m256i aEl=_mm256_setzero_si256(), aOl=aEl, aEh=aEl, aOh=aEl;
    const __m256i m4=_mm256_set1_epi8(0x0F);
    int m=0;
  #if defined(__AVX512BW__)
    { const __m512i z4=_mm512_set1_epi8(0x0F);
      __m512i bEl=_mm512_setzero_si512(), bOl=bEl, bEh=bEl, bOh=bEl;
#if KV_QG_LUT_TOP <= 63
      for(; m+16<=M; m+=16){
        __m512i vl=_mm512_setzero_si512(), vh=vl;
        for(int u=0;u<4;u++){ __m512i bb=_mm512_loadu_si512((const void*)(blk+m*16+64*u)), L=_mm512_loadu_si512((const void*)(lut+m*16+64*u));
            vl=_mm512_add_epi8(vl,_mm512_shuffle_epi8(L,_mm512_and_si512(bb,z4)));
            vh=_mm512_add_epi8(vh,_mm512_shuffle_epi8(L,_mm512_and_si512(_mm512_srli_epi16(bb,4),z4))); }
        bEl=_mm512_add_epi16(bEl,vl); bOl=_mm512_add_epi16(bOl,_mm512_srli_epi16(vl,8));
        bEh=_mm512_add_epi16(bEh,vh); bOh=_mm512_add_epi16(bOh,_mm512_srli_epi16(vh,8)); }
#endif
      for(; m+4<=M; m+=4){
        __m512i bb=_mm512_loadu_si512((const void*)(blk+m*16)), L=_mm512_loadu_si512((const void*)(lut+m*16));
        __m512i vl=_mm512_shuffle_epi8(L,_mm512_and_si512(bb,z4)), vh=_mm512_shuffle_epi8(L,_mm512_and_si512(_mm512_srli_epi16(bb,4),z4));
        bEl=_mm512_add_epi16(bEl,vl); bOl=_mm512_add_epi16(bOl,_mm512_srli_epi16(vl,8));
        bEh=_mm512_add_epi16(bEh,vh); bOh=_mm512_add_epi16(bOh,_mm512_srli_epi16(vh,8)); }
      aEl=_mm256_add_epi16(_mm512_castsi512_si256(bEl),_mm512_extracti64x4_epi64(bEl,1));
      aOl=_mm256_add_epi16(_mm512_castsi512_si256(bOl),_mm512_extracti64x4_epi64(bOl,1));
      aEh=_mm256_add_epi16(_mm512_castsi512_si256(bEh),_mm512_extracti64x4_epi64(bEh,1));
      aOh=_mm256_add_epi16(_mm512_castsi512_si256(bOh),_mm512_extracti64x4_epi64(bOh,1)); }
  #endif
#if KV_QG_LUT_TOP <= 63
    for(; m+8<=M; m+=8){
        __m256i vl=_mm256_setzero_si256(), vh=vl;
        for(int u=0;u<4;u++){ __m256i bb=_mm256_loadu_si256((const __m256i*)(blk+m*16+32*u)), L=_mm256_loadu_si256((const __m256i*)(lut+m*16+32*u));
            vl=_mm256_add_epi8(vl,_mm256_shuffle_epi8(L,_mm256_and_si256(bb,m4)));
            vh=_mm256_add_epi8(vh,_mm256_shuffle_epi8(L,_mm256_and_si256(_mm256_srli_epi16(bb,4),m4))); }
        aEl=_mm256_add_epi16(aEl,vl); aOl=_mm256_add_epi16(aOl,_mm256_srli_epi16(vl,8));
        aEh=_mm256_add_epi16(aEh,vh); aOh=_mm256_add_epi16(aOh,_mm256_srli_epi16(vh,8)); }
#endif
    for(; m+2<=M; m+=2){
        __m256i bb=_mm256_loadu_si256((const __m256i*)(blk+m*16)), L=_mm256_loadu_si256((const __m256i*)(lut+m*16));
        __m256i vl=_mm256_shuffle_epi8(L,_mm256_and_si256(bb,m4)), vh=_mm256_shuffle_epi8(L,_mm256_and_si256(_mm256_srli_epi16(bb,4),m4));
        aEl=_mm256_add_epi16(aEl,vl); aOl=_mm256_add_epi16(aOl,_mm256_srli_epi16(vl,8));
        aEh=_mm256_add_epi16(aEh,vh); aOh=_mm256_add_epi16(aOh,_mm256_srli_epi16(vh,8)); }
    __m128i El=_mm_add_epi16(_mm256_castsi256_si128(aEl),_mm256_extracti128_si256(aEl,1));
    __m128i Ol=_mm_add_epi16(_mm256_castsi256_si128(aOl),_mm256_extracti128_si256(aOl,1));
    __m128i Eh=_mm_add_epi16(_mm256_castsi256_si128(aEh),_mm256_extracti128_si256(aEh,1));
    __m128i Oh=_mm_add_epi16(_mm256_castsi256_si128(aOh),_mm256_extracti128_si256(aOh,1));
    if(m<M){ const __m128i m4s=_mm_set1_epi8(0x0F);
        __m128i bb=_mm_loadu_si128((const __m128i*)(blk+m*16)), L=_mm_loadu_si128((const __m128i*)(lut+m*16));
        __m128i vl=_mm_shuffle_epi8(L,_mm_and_si128(bb,m4s)), vh=_mm_shuffle_epi8(L,_mm_and_si128(_mm_srli_epi16(bb,4),m4s));
        El=_mm_add_epi16(El,vl); Ol=_mm_add_epi16(Ol,_mm_srli_epi16(vl,8));
        Eh=_mm_add_epi16(Eh,vh); Oh=_mm_add_epi16(Oh,_mm_srli_epi16(vh,8)); }
    El=_mm_sub_epi16(El,_mm_slli_epi16(Ol,8)); Eh=_mm_sub_epi16(Eh,_mm_slli_epi16(Oh,8));   /* even slots alone (mod 2^16: exact, sums <= 65,000) */
    _mm_storeu_si128((__m128i*)(out),    _mm_unpacklo_epi16(El,Ol)); _mm_storeu_si128((__m128i*)(out+8),  _mm_unpackhi_epi16(El,Ol));
    _mm_storeu_si128((__m128i*)(out+16), _mm_unpacklo_epi16(Eh,Oh)); _mm_storeu_si128((__m128i*)(out+24), _mm_unpackhi_epi16(Eh,Oh));
#elif KV_A64
    uint16x8_t a0=vdupq_n_u16(0), a1=a0, a2=a0, a3=a0; const uint8x16_t m4=vdupq_n_u8(15); int m=0;
    for(; m+2<=M; m+=2){ const uint8x16_t b=vld1q_u8(blk+m*16), c=vld1q_u8(blk+m*16+16), L=vld1q_u8(lut+m*16), K=vld1q_u8(lut+m*16+16);
        const uint8x16_t bl=vqtbl1q_u8(L,vandq_u8(b,m4)), cl=vqtbl1q_u8(K,vandq_u8(c,m4)), bh=vqtbl1q_u8(L,vshrq_n_u8(b,4)), ch=vqtbl1q_u8(K,vshrq_n_u8(c,4));
        a0=vaddq_u16(a0,vaddl_u8(vget_low_u8(bl),vget_low_u8(cl))); a1=vaddq_u16(a1,vaddl_high_u8(bl,cl));
        a2=vaddq_u16(a2,vaddl_u8(vget_low_u8(bh),vget_low_u8(ch))); a3=vaddq_u16(a3,vaddl_high_u8(bh,ch)); }
    if(m<M){ const uint8x16_t b=vld1q_u8(blk+m*16), L=vld1q_u8(lut+m*16), bl=vqtbl1q_u8(L,vandq_u8(b,m4)), bh=vqtbl1q_u8(L,vshrq_n_u8(b,4));
        a0=vaddw_u8(a0,vget_low_u8(bl)); a1=vaddw_high_u8(a1,bl); a2=vaddw_u8(a2,vget_low_u8(bh)); a3=vaddw_high_u8(a3,bh); }
    vst1q_u16(out,a0); vst1q_u16(out+8,a1); vst1q_u16(out+16,a2); vst1q_u16(out+24,a3);
#else
    uint32_t sum[32]; memset(sum,0,sizeof sum);
    for(int m=0;m<M;m++){ const uint8_t *bb=blk+m*16, *L=lut+m*16; for(int j=0;j<16;j++){ sum[j]+=L[bb[j]&15]; sum[16+j]+=L[bb[j]>>4]; } }
    for(int j=0;j<32;j++) out[j]=(uint16_t)sum[j];
#endif
}
static inline void kv_qg_sum16(const uint8_t *blk, const uint8_t *lutE, const uint8_t *lutO, int P, uint16_t *out){
#if defined(__AVX2__)
    __m256i aE=_mm256_setzero_si256(), aO=aE; const __m256i m4=_mm256_set1_epi8(0x0F);
    int p=0;
    for(; p+2<=P; p+=2){
        __m256i bb=_mm256_loadu_si256((const __m256i*)(blk+p*16));
        __m256i vl=_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(lutE+p*16)),_mm256_and_si256(bb,m4));
        __m256i vh=_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(lutO+p*16)),_mm256_and_si256(_mm256_srli_epi16(bb,4),m4));
        aE=_mm256_add_epi16(aE,vl); aO=_mm256_add_epi16(aO,_mm256_srli_epi16(vl,8));
        aE=_mm256_add_epi16(aE,vh); aO=_mm256_add_epi16(aO,_mm256_srli_epi16(vh,8)); }
    __m128i E=_mm_add_epi16(_mm256_castsi256_si128(aE),_mm256_extracti128_si256(aE,1));
    __m128i O=_mm_add_epi16(_mm256_castsi256_si128(aO),_mm256_extracti128_si256(aO,1));
    if(p<P){ const __m128i m4s=_mm_set1_epi8(0x0F); __m128i bb=_mm_loadu_si128((const __m128i*)(blk+p*16));
        __m128i vl=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(lutE+p*16)),_mm_and_si128(bb,m4s));
        __m128i vh=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(lutO+p*16)),_mm_and_si128(_mm_srli_epi16(bb,4),m4s));
        E=_mm_add_epi16(E,vl); O=_mm_add_epi16(O,_mm_srli_epi16(vl,8));
        E=_mm_add_epi16(E,vh); O=_mm_add_epi16(O,_mm_srli_epi16(vh,8)); }
    E=_mm_sub_epi16(E,_mm_slli_epi16(O,8));                       /* even slots alone, as in sum32 */
    _mm_storeu_si128((__m128i*)(out),   _mm_unpacklo_epi16(E,O)); _mm_storeu_si128((__m128i*)(out+8), _mm_unpackhi_epi16(E,O));
#elif KV_A64
    uint16x8_t a0=vdupq_n_u16(0), a1=a0; const uint8x16_t m4=vdupq_n_u8(15);
    for(int p=0;p<P;p++){ const uint8x16_t b=vld1q_u8(blk+p*16), l=vqtbl1q_u8(vld1q_u8(lutE+p*16),vandq_u8(b,m4)), h=vqtbl1q_u8(vld1q_u8(lutO+p*16),vshrq_n_u8(b,4));
        a0=vaddq_u16(a0,vaddl_u8(vget_low_u8(l),vget_low_u8(h))); a1=vaddq_u16(a1,vaddl_high_u8(l,h)); }
    vst1q_u16(out,a0); vst1q_u16(out+8,a1);
#else
    uint32_t sum[16]; memset(sum,0,sizeof sum);
    for(int p=0;p<P;p++){ const uint8_t *bb=blk+p*16, *LE=lutE+p*16, *LO=lutO+p*16; for(int j=0;j<16;j++) sum[j]+=LE[bb[j]&15]+LO[bb[j]>>4]; }
    for(int j=0;j<16;j++) out[j]=(uint16_t)sum[j];
#endif
}
#define KV_BQ_N 4096
typedef struct { float d; uint32_t id; int32_t next; } KvBqE;
struct KvBq { KvBqE *pool; int n, cap; int32_t head[KV_BQ_N]; uint64_t bits[KV_BQ_N/64]; uint64_t top; };
static void kv_bq_free(struct KvBq *q){ if(q){ free(q->pool); free(q); } }
static struct KvBq *kv_bq_new(void){ struct KvBq *q=malloc(sizeof *q); if(!q) return NULL; q->cap=4096; q->pool=malloc(sizeof(KvBqE)*q->cap); if(!q->pool){ free(q); return NULL; } return q; }
static inline void kv_bq_reset(struct KvBq *q){ memset(q->head,0xFF,sizeof q->head); memset(q->bits,0,sizeof q->bits); q->top=0; q->n=0; }
static inline int kv_bq_idx(float d){ int b=(int)((d+1.0f)*(KV_BQ_N/2.0f)); return b<0 ? 0 : (b>=KV_BQ_N ? KV_BQ_N-1 : b); }
static inline int kv_bq_lowest(const struct KvBq *q){ if(!q->top) return KV_BQ_N; int w=__builtin_ctzll(q->top); return (w<<6)+__builtin_ctzll(q->bits[w]); }
static inline int kv_bq_push(struct KvBq *q, float d, uint32_t id){
    if(q->n>=q->cap){ KvBqE *np=realloc(q->pool,sizeof(KvBqE)*(size_t)q->cap*2); if(!np) return -1; q->pool=np; q->cap*=2; }
    int b=kv_bq_idx(d); KvBqE *e=&q->pool[q->n]; e->d=d; e->id=id; e->next=q->head[b]; q->head[b]=q->n++;
    q->bits[b>>6] |= 1ull<<(b&63); q->top |= 1ull<<(b>>6); return 0;
}
static inline int kv_bq_pop(struct KvBq *q, float *d, uint32_t *id){
    if(!q->top) return 0;
    int w=__builtin_ctzll(q->top), b=(w<<6)+__builtin_ctzll(q->bits[w]);
    KvBqE *e=&q->pool[q->head[b]]; *d=e->d; *id=e->id; q->head[b]=e->next;
    if(e->next<0){ q->bits[w] &= ~(1ull<<(b&63)); if(!q->bits[w]) q->top &= ~(1ull<<w); }
    return 1;
}
/* Layer 0 over the quantized graph. A popped node's block gives the estimated cosine distance -(q.x) of every
 * neighbour at once; only those within the bound look at the visited marks (NGT's order: the marks are random
 * accesses, the estimates are not). W keeps ef estimates; eps (kci_vec_searcher_set_eps) is the radius as in
 * search_layer (gs2 = 1: cosine units). Returns the m entries of W in s->tmp, re-scored with the int8 rows
 * (d = -(int dot), search_layer's units) when rescore8, else left as estimates for the caller's float pass. */
#ifndef KV_QG_PFN_INTEL
#define KV_QG_PFN_INTEL 8
#endif
static size_t kv_qg_pfn_bytes(size_t stride){
    static int lines=-1;
    if(lines<0){ int n=0;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        unsigned a,b,c,d; if(__get_cpuid(0,&a,&b,&c,&d) && b==0x756e6547u && d==0x49656e69u && c==0x6c65746eu) n=KV_QG_PFN_INTEL;   /* "GenuineIntel" */
#endif
        lines=n; }
    return lines>0 && (size_t)lines*64<stride ? (size_t)lines*64 : stride;
}
static int kv_qg_has_short(const KciVec *v){ return v->qg && v->qg->P8 != NULL; }
static inline float kv_so_dot(const KciVec *v, const KvHq *h, uint32_t i){
    return v->vh ? kv_vh_dot(v, h, i) : fdot(v->dim, h->qf, v->vf+(size_t)i*v->dim);
}
static uint32_t kv_so_upper(const KciVec *v, const KvHq *h, uint32_t ep){
    float best=kv_so_dot(v, h, ep);
    for(int l=v->maxlevel;l>0;l--){
        for(int moved=1; moved; ){ moved=0;
            const uint32_t *lk=v->lu[ep]+(size_t)(l-1)*(v->M+1); uint32_t cnt=lk[0]; if(cnt>(uint32_t)v->M) cnt=(uint32_t)v->M;
            uint32_t to=ep;
            for(uint32_t e=1;e<=cnt;e++){ uint32_t nb=lk[e]; if(nb>=v->gN) continue;
                float d=kv_so_dot(v, h, nb); if(d>best){ best=d; to=nb; moved=1; } }
            ep=to; } }
    return ep;
}
/* xs: a max-heap of the n smallest distances seen (xs[0] the largest of them) */
static inline void kv_xs_add(float *xs, int *xn, int cap, float d){
    if(*xn<cap){ int i=(*xn)++; while(i>0){ int p=(i-1)/2; if(xs[p]>=d) break; xs[i]=xs[p]; i=p; } xs[i]=d; return; }
    if(!(d<xs[0])) return;
    int i=0; for(;;){ int l=2*i+1, r=l+1, m=l; if(l>=cap) break; if(r<cap && xs[r]>xs[l]) m=r; if(xs[m]<=d) break; xs[i]=xs[m]; i=m; } xs[i]=d; }
static int kv_qg_collect(KciVec *v, Scr *s, const int8_t *q, int ef, int rescore8){
    const struct KvQg *g=v->qg; const int M=g->M;
    if(scr_fit(s, v->gN)!=0) return 0;
    if(s->lutM!=M){
        if(s->lut) kv_wipe(s->lut,(size_t)(s->lutM+4)*16); if(s->lutf) kv_wipe(s->lutf,(size_t)s->lutM*16*sizeof(float));
        free(s->lut); free(s->lutf); s->lut=malloc((size_t)(M+4)*16); s->lutf=malloc((size_t)M*16*sizeof(float)); s->lutM=M;
        if(!s->lut||!s->lutf){ s->lutM=0; return 0; } }
    float base, invs, qp[g->cd ? g->cd : 1];
    if(g->cd){
        if(g->R8) for(int j=0;j<g->cd;j++) qp[j]=(float)sdot_n(g->D, q, g->R8+(size_t)j*g->D)*g->r8inv[j];
        else kv_qg_proj(g, s->qf, qp); }
    kv_lut_build(g->pq, M, g->dp, g->cd ? qp : s->qf, g->cd ? g->gd : v->dim, s->lutf, s->lut, &base, &invs, KV_QG_LUT_TOP);
    uint32_t ep=v->ep;
    if(!v->so) for(int l=v->maxlevel;l>0;l--){ search_layer(v,q,ep,1,l,s); ep=hp_top(&s->W).id; }   /* upper layers: int8 rows */
    Heap *W=&s->W; scr_next(s); W->n=0;
    const float k1 = s->eps>0 ? 1.0f+s->eps : 0.0f;
    if(!s->bq && !(s->bq=kv_bq_new())) return 0; struct KvBq *BQ=s->bq; kv_bq_reset(BQ);
#define KV_QG_KEEP(row) (!s->filt || ((!v->dead || !v->dead[row]) && s->filt(v->vid[row], s->fctx)))
    s->fvis=1;
    int qgx_ = s->qgx<0 ? (g->P8 ? 2 : 0) : s->qgx;
    if(v->so && qgx_ && !g->P8) qgx_ = 0;
    if(v->so && qgx_==1) qgx_ = 2;
    if(g->res) qgx_ = 2;
    const int qgx = qgx_;
    const float slk = qgx ? s->qslk : 0.0f;
    const int qstop = qgx && s->qstop>0 && s->qstop<ef ? s->qstop : 0; float xs[qstop>0 ? qstop : 1]; int xn=0;
    const int shortr = qgx==2 && g->P8; const int cdn = shortr ? g->cd : 1; int8_t qp8[cdn]; float pinv=0;
    if(shortr){ if(g->pst) for(int j=0;j<cdn;j++) qp[j]*=g->pst[j];
        float mx=0; for(int j=0;j<cdn;j++){ float a=fabsf(qp[j]); if(a>mx) mx=a; }
        float qs = mx>0 ? 127.0f/mx : 1.0f;
        for(int j=0;j<cdn;j++){ int t=(int)lrintf(qp[j]*qs); qp8[j]=(int8_t)(t < -127 ? -127 : (t > 127 ? 127 : t)); }
        pinv=1.0f/(g->pst ? qs : qs*g->ps); }
    const int sod = v->so && !shortr;
    int16_t hw[sod ? KV_HQ_N(v) : 1]; KvHq hq={ s->qf, hw, 0, 0, 0, 0 }; if(sod) hq=kv_hq(v, s->qf, hw);
    if(v->so){
        if(shortr){ int best=sdot_n(cdn,qp8,g->P8+(size_t)ep*cdn);
            for(int l=v->maxlevel;l>0;l--) for(int moved=1; moved; ){ moved=0;
                const uint32_t *lk=v->lu[ep]+(size_t)(l-1)*(v->M+1); uint32_t cnt=lk[0], to=ep; if(cnt>(uint32_t)v->M) cnt=(uint32_t)v->M;
                for(uint32_t e=1;e<=cnt;e++) if(lk[e]<v->gN) __builtin_prefetch(g->P8+(size_t)lk[e]*cdn);
                for(uint32_t e=1;e<=cnt;e++){ uint32_t nb=lk[e]; if(nb>=v->gN) continue;
                    int d=sdot_n(cdn,qp8,g->P8+(size_t)nb*cdn); if(d>best){ best=d; to=nb; moved=1; } }
                ep=to; } }
        else ep=kv_so_upper(v, &hq, ep); }
    float d0 = v->so ? (shortr ? -(float)sdot_n(cdn,qp8,g->P8+(size_t)ep*cdn)*pinv : -kv_so_dot(v, &hq, ep))
                     : -(float)sdot(v,q,vrow(v,ep)) / (v->gs*v->gs);   /* the entry point exactly, in cosine units */
    visited(s,ep); kv_bq_push(BQ,d0,ep); if(KV_QG_KEEP(ep)) hp_push(W,d0,ep);
    if(qstop && KV_QG_KEEP(ep)) kv_xs_add(xs,&xn,qstop,d0);
    for(int i=0;i<s->nseeds;i++){ uint32_t nb=s->seeds[i]; if(nb>=v->gN || visited(s,nb)) continue;
        float d = v->so ? (shortr ? -(float)sdot_n(cdn,qp8,g->P8+(size_t)nb*cdn)*pinv : -kv_so_dot(v, &hq, nb))
                        : -(float)sdot(v,q,vrow(v,nb)) / (v->gs*v->gs);
        if(kv_bq_push(BQ,d,nb)<0) return 0;
        s->fvis++; if(!KV_QG_KEEP(nb)) continue;
        if(W->n<ef) hp_push(W,d,nb); else if(d<hp_top(W).d) hp_replace_top(W,d,nb); }
    uint16_t sums[g->nblk*32];
    const size_t pfn=kv_qg_pfn_bytes(g->stride);
    const int P=(M+1)/2; uint8_t lutE[g->half ? P*16 : 1], lutO[g->half ? P*16 : 1];
    if(g->half) for(int p=0;p<P;p++){ memcpy(lutE+p*16, s->lut+(size_t)(2*p)*16, 16);
        if(2*p+1<M) memcpy(lutO+p*16, s->lut+(size_t)(2*p+1)*16, 16); else memset(lutO+p*16, 0, 16); }
    const uint32_t full32=(uint32_t)g->nfull*32;
    const int tight = g->res==2, idb=kv_qg_idb(g); float Bt[tight ? g->nblk*32 : 1];
    for(He c; kv_bq_pop(BQ,&c.d,&c.id); ){
        if(c.d>sl_bound(W,ef,k1,1.0f)) break;
        if(qstop && xn>=qstop && c.d>xs[0]) break;
        if(s->filt && s->fvis>=s->fbudget) break;
        const uint8_t *b=g->blocks+(size_t)c.id*g->stride;
        for(size_t o=0;o<g->stride;o+=64) __builtin_prefetch(b+o);   /* every line of the block at once */
#ifndef KV_QG_NO_PFNEXT
        { int lb=kv_bq_lowest(BQ); if(lb<KV_BQ_N){ const uint8_t *nx=g->blocks+(size_t)BQ->pool[BQ->head[lb]].id*g->stride; for(size_t o=0;o<pfn;o+=64) __builtin_prefetch(nx+o); } }
#endif
        const uint8_t *hd = tight ? b+g->bo : b, *idp = hd+(tight ? 8 : 4);
        uint32_t cnt=*(const uint32_t*)hd;
#define KV_QG_ID(j) (idb==3 ? kv_qg_id3(idp,j) : ((const uint32_t*)idp)[j])
        if(cnt>(uint32_t)v->M0) cnt=(uint32_t)v->M0;
        for(uint32_t k=0;k<(uint32_t)g->nfull && k*32<cnt;k++) kv_qg_sum32(b+g->hdr+(size_t)k*M*16, s->lut, M, sums+k*32);
        if(g->half && cnt>full32) kv_qg_sum16(b+g->hdr+(size_t)g->nfull*M*16, lutE, lutO, P, sums+full32);
        float bound=sl_bound(W,ef,k1,1.0f);
        const float *Bf = g->res==1 ? (const float*)(b+g->bo) : tight ? Bt : NULL;
        if(tight){ float st; memcpy(&st, hd+4, 4); const uint8_t *bp=idp+(size_t)v->M0*idb; uint32_t j=0;
#if defined(__AVX2__)
            for(const __m256 vs=_mm256_set1_ps(st); j+8<=cnt; j+=8)
                _mm256_storeu_ps(Bt+j, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(bp+j))))));
#elif KV_A64
            for(; j+8<=cnt; j+=8){ const uint16x8_t x=vmovl_u8(vld1_u8(bp+j));
                vst1q_f32(Bt+j, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(x))),st)); vst1q_f32(Bt+j+4, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(x)),st)); }
#endif
            for(; j<cnt; j++) Bt[j]=st*(float)bp[j]; }
#define KV_QG_EST(j) (Bf ? c.d - Bf[j]*(base+(float)sums[j]*invs) : -(base+(float)sums[j]*invs))
#if defined(__AVX2__) || KV_A64
        {
#if KV_A64
          const float32x4_t vb=vdupq_n_f32(-base), vi=vdupq_n_f32(-invs), vbound=vdupq_n_f32(bound+slk); const uint16x8_t bit={1,2,4,8,16,32,64,128};
#else
          const __m256 vb=_mm256_set1_ps(-base), vi=_mm256_set1_ps(-invs), vbound=_mm256_set1_ps(bound+slk);
#endif
          for(uint32_t k0=0;k0<cnt;k0+=32){ uint32_t mask=0, lim = cnt-k0<32 ? cnt-k0 : 32;
#if KV_A64
            for(uint32_t u=0;u<lim;u+=8){ const uint16x8_t x=vld1q_u16(sums+k0+u);
                float32x4_t d0=vfmaq_f32(vb,vcvtq_f32_u32(vmovl_u16(vget_low_u16(x))),vi), d1=vfmaq_f32(vb,vcvtq_f32_u32(vmovl_high_u16(x)),vi);
                if(Bf){ d0=vfmaq_f32(vdupq_n_f32(c.d),vld1q_f32(Bf+k0+u),d0); d1=vfmaq_f32(vdupq_n_f32(c.d),vld1q_f32(Bf+k0+u+4),d1); }
                mask |= (uint32_t)vaddvq_u16(vandq_u16(vcombine_u16(vmovn_u32(vcltq_f32(d0,vbound)),vmovn_u32(vcltq_f32(d1,vbound))),bit))<<u; }
#else
            for(uint32_t u=0;u<lim;u+=8){
                __m256 dv=KV_FMADD256(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(sums+k0+u)))),vi,vb);
                if(Bf) dv=KV_FMADD256(_mm256_loadu_ps(Bf+k0+u),dv,_mm256_set1_ps(c.d));
                mask |= (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(dv,vbound,_CMP_LT_OQ))<<u; }
#endif
            if(lim<32) mask &= (1u<<lim)-1;
            if(qgx){ uint32_t cand[32]; int nc=0; const float gg=v->gs*v->gs;
                while(mask){ uint32_t j=k0+(uint32_t)__builtin_ctz(mask); mask&=mask-1;
                    if(!(KV_QG_EST(j)<bound+slk)) continue;
                    uint32_t nb=KV_QG_ID(j);
                    if(nb>=v->gN || visited(s,nb)) continue;
                    cand[nc++]=nb;
                    if(shortr){ const char *r=(const char*)(g->P8+(size_t)nb*cdn); for(int o=0;o<cdn;o+=64) __builtin_prefetch(r+o); }
                    else { const char *r=(const char*)vrow(v,nb); for(int o=0;o<v->dim;o+=64) __builtin_prefetch(r+o); } }
                for(int c2=0;c2<nc;c2++){ uint32_t nb=cand[c2];
                    float d = shortr ? -(float)sdot_n(cdn,qp8,g->P8+(size_t)nb*cdn)*pinv : -(float)sdot(v,q,vrow(v,nb))/gg;   /* as the entry point */
                    if(!(d<bound)) continue;
                    if(kv_bq_idx(d)<=kv_bq_lowest(BQ)){ const uint8_t *nx=g->blocks+(size_t)nb*g->stride; for(size_t o=0;o<pfn;o+=64) __builtin_prefetch(nx+o); }
                    if(kv_bq_push(BQ,d,nb)<0) return 0;
                    s->fvis++; if(!KV_QG_KEEP(nb)) continue;
                    if(qstop) kv_xs_add(xs,&xn,qstop,d);
                    if(W->n<ef){ hp_push(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); } else if(d<hp_top(W).d){ hp_replace_top(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); } }
                continue; }
            while(mask){ uint32_t j=k0+(uint32_t)__builtin_ctz(mask); mask&=mask-1;
                float d=KV_QG_EST(j);
                if(!(d<bound)) continue;
                uint32_t nb=KV_QG_ID(j);
                if(nb>=v->gN || visited(s,nb)) continue;
                if(kv_bq_idx(d)<=kv_bq_lowest(BQ)){ const uint8_t *nx=g->blocks+(size_t)nb*g->stride; for(size_t o=0;o<pfn;o+=64) __builtin_prefetch(nx+o); }
                if(kv_bq_push(BQ,d,nb)<0) return 0;
                s->fvis++; if(!KV_QG_KEEP(nb)) continue;
                if(W->n<ef){ hp_push(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); } else if(d<hp_top(W).d){ hp_replace_top(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); }
            } } }
#else
        for(uint32_t j=0;j<cnt;j++){
            float d=KV_QG_EST(j);
            if(!(d<bound+slk)) continue;
            uint32_t nb=KV_QG_ID(j);
            if(nb>=v->gN || visited(s,nb)) continue;
            if(qgx){ d = shortr ? -(float)sdot_n(cdn,qp8,g->P8+(size_t)nb*cdn)*pinv : -(float)sdot(v,q,vrow(v,nb))/(v->gs*v->gs);
                if(!(d<bound)) continue; }
            if(kv_bq_push(BQ,d,nb)<0) return 0;
            s->fvis++; if(!KV_QG_KEEP(nb)) continue;
            if(qstop) kv_xs_add(xs,&xn,qstop,d);
            if(W->n<ef){ hp_push(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); } else if(d<hp_top(W).d){ hp_replace_top(W,d,nb); bound=sl_bound(W,ef,k1,1.0f); }
        }
#endif
    }
    int m=W->n;
    if(m>s->tmpcap){ He *nt=realloc(s->tmp,sizeof(He)*(size_t)m); if(!nt) return 0; s->tmp=nt; s->tmpcap=m; }
    memcpy(s->tmp, W->a, sizeof(He)*(size_t)m);
    if(rescore8==1 && qgx && !shortr){ He *t=s->tmp; const float gg=v->gs*v->gs; for(int i=0;i<m;i++) t[i].d=(float)lrintf(t[i].d*gg); }
    else if(!v->so && (rescore8==1 || (rescore8 && !qgx))){ He *t=s->tmp;
        for(int i=0;i<m;i++){ const int8_t *r=vrow(v,t[i].id); __builtin_prefetch(r); __builtin_prefetch(r+v->dim-1); }
        for(int i=0;i<m;i++) t[i].d=vdist(v,q,vrow(v,t[i].id)); }
    return m;
}

int kci_vec_half_floats(KciVec *v){
    if(!v || !v->built || !v->keepf || !v->vf || v->vf_mmap || KV_RO(v) || v->ffn || v->vh || v->gN!=v->count || v->count==0) return -1;
    size_t n=v->count, hb=n*(size_t)v->dim*sizeof(uint16_t);
    uint16_t *h=kv_valloc(v, hb); if(!h) return -1;
    if(v->protect) kv_protect_region(h, hb);
    for(size_t i=0;i<n;i++) kv_f2h_row(v->dim, v->vf+i*(size_t)v->dim, h+i*(size_t)v->dim);
    kv_vfree(v, v->vf, (size_t)v->cap*v->dim*sizeof(float)); v->vf=NULL;       /* wiped; no float is left in RAM */
    v->vh=h; v->vhn=(uint32_t)n; v->keepf=0; v->building=0;
    return 0;
}

int kci_vec_byte_floats(KciVec *v){
    if(!v || !v->built || !v->keepf || !v->vf || v->vf_mmap || KV_RO(v) || v->ffn || v->vh || v->gN!=v->count || v->count==0) return -1;
    const size_t n=v->count, D=(size_t)v->dim, rb=D+sizeof(float);
    float *b=malloc(2*D*sizeof(float)), *y=malloc(D*sizeof(float)); double *m=calloc(2*D, sizeof(double));
    char *h = b && y && m ? (char*)kv_valloc(v, n*rb) : NULL;
    if(!h){ free(b); free(y); free(m); return -1; }
    if(v->protect) kv_protect_region(h, n*rb);
    double *q=m+D;
    for(size_t i=0;i<n;i++){ const float *x=v->vf+i*D; for(size_t d=0;d<D;d++){ m[d]+=x[d]; q[d]+=(double)x[d]*x[d]; } }
    double wm=0;
    for(size_t d=0;d<D;d++){ m[d]/=(double)n; double s=q[d]/(double)n-m[d]*m[d]; q[d]= s>0 ? sqrt(s) : 0; wm+=q[d]; }
    wm/=(double)D;
    /* a coordinate that hardly moves keeps a width: a row that does differ there must not push its other codes to 0 */
    for(size_t d=0;d<D;d++){ double w=q[d]; if(w<wm*0.05) w=wm*0.05; if(!(w>0)) w=1.0; b[d]=(float)m[d]; b[D+d]=(float)w; }
    for(size_t i=0;i<n;i++){ const float *x=v->vf+i*D; int8_t *c=(int8_t*)(h+i*rb); float mx=0; double a=0, e=0;
        for(size_t d=0;d<D;d++){ y[d]=(x[d]-b[d])/b[D+d]; float t=fabsf(y[d]); if(t>mx) mx=t; }
        const float u = mx>0 ? 127.0f/mx : 0.0f;
        for(size_t d=0;d<D;d++){ c[d]=(int8_t)lrintf(y[d]*u); const double z=(double)c[d]*b[D+d]; a+=((double)x[d]-b[d])*z; e+=z*z; }
        const float f = e>0 ? (float)(a/e) : 0.0f; memcpy(c+D, &f, sizeof f); }
    kv_wipe(y, D*sizeof(float)); kv_wipe(m, 2*D*sizeof(double)); free(y); free(m);
    kv_vfree(v, v->vf, (size_t)v->cap*D*sizeof(float)); v->vf=NULL;            /* wiped; no float is left in RAM */
    v->vh=(uint16_t*)(void*)h; v->vhb=b; v->vhn=(uint32_t)n; v->keepf=0; v->building=0;
    return 0;
}

int kci_vec_search_only(KciVec *v){
    if(!v || !v->built || KV_RO(v) || !v->qg || v->qg->n!=v->count || v->gN!=v->count || v->count==0) return -1;
    if(v->ivf || v->ql || v->vt || v->vf_mmap || v->ffn) return -1;        /* lists, learned lists, votes, floats elsewhere: they read the rows */
    if(!v->vh && !(v->keepf && v->vf)) return -1;                          /* an exact pass is needed: halves or floats */
    kv_vfree(v, v->vq, (size_t)v->cap*v->dim); v->vq=NULL;                 /* wiped */
    kv_wipe(v->l0, (size_t)v->gcap*(v->M0+1)*sizeof(uint32_t)); free(v->l0); v->l0=NULL;
    if(!v->tw && v->hval){ kv_wipe(v->hkey, ((size_t)1<<v->hbits)*sizeof *v->hkey); free(v->hkey); free(v->hval); v->hkey=NULL; v->hval=NULL; v->hbits=0; }
    v->so=1;
    return 0;
}

int kci_vec_is_search_only(const KciVec *v){ return v && v->so ? 1 : 0; }

typedef struct { KciVec *v; const struct KvQg *g; const struct KvSh *h; char *out; size_t rb; const float *B; } KvShJob;
static void kv_sh_run(void *a, size_t lo, size_t hi){ KvShJob *J=a; const struct KvQg *g=J->g; const int D=J->h->D, cd=J->h->cd, r=D-cd, low=J->h->low;
    float y[cd], z[r]; uint8_t t[D]; const float m=(float)(1<<low);
    for(size_t i=lo;i<hi;i++){ const float *x=J->v->vf+i*(size_t)D; uint8_t *o=(uint8_t*)J->out+i*J->rb; const int8_t *c=g->P8+i*(size_t)cd;
        kv_qg_proj(g, x, y);
        for(int j=0;j<cd;j++){ int u=(int)floorf((y[j]/(g->pst ? g->pst[j] : 1.0f/g->ps)-(float)c[j]+0.5f)*m); t[j]=(uint8_t)(u<0 ? 0 : u>=(1<<low) ? (1<<low)-1 : u); }
        kv_pack(low, cd, t, o); o += low==4 ? kv_pk4(cd) : kv_pk2(cd);
        float mx=0; for(int j=0;j<r;j++){ z[j]=fdot(D, x, J->B+(size_t)j*D); float b=fabsf(z[j]); if(b>mx) mx=b; }
        const float u = mx>0 ? 31.5f/mx : 0.0f; double num=0, den=0;
        for(int j=0;j<r;j++){ int q=(int)floorf(z[j]*u+32.0f); q = q<0 ? 0 : q>63 ? 63 : q; t[j]=(uint8_t)(q>>2); const double e=(double)q-31.5; num+=e*z[j]; den+=e*e; z[j]=(float)(q&3); }
        kv_pack(4, r, t, o); o+=kv_pk4(r); for(int j=0;j<r;j++) t[j]=(uint8_t)z[j]; kv_pack(2, r, t, o); o+=kv_pk2(r);
        const float f = den>0 && mx>0 ? (float)(num/den) : 0.0f; memcpy(o, &f, sizeof f); }
    kv_wipe(y, sizeof y); kv_wipe(z, sizeof z); kv_wipe(t, sizeof t);
}
/* B: r orthonormal rows spanning what the cd directions of R (D x cd, columns) leave. -1 when they cannot be made. */
static int kv_sh_basis(const float *R, int D, int cd, float *B){
    const int r=D-cd; double *A=malloc((size_t)D*D*sizeof(double)); if(!A) return -1;
    for(int j=0;j<cd;j++) for(int p=0;p<D;p++) A[(size_t)j*D+p]=R[(size_t)p*cd+j];
    uint64_t s=0x9E3779B97F4A7C15ULL; int rc=0;
    for(int j=cd;j<D && !rc;j++){ double *a=A+(size_t)j*D; int tries=0;
        for(;;){ for(int p=0;p<D;p++) a[p]=((double)(kv_rng(&s)>>11)/9007199254740992.0)-0.5;
            double n0=0, n1=0; for(int p=0;p<D;p++) n0+=a[p]*a[p];
            for(int pass=0;pass<2;pass++) for(int k=0;k<j;k++){ const double *b=A+(size_t)k*D; double t=0; for(int p=0;p<D;p++) t+=a[p]*b[p]; for(int p=0;p<D;p++) a[p]-=t*b[p]; }
            for(int p=0;p<D;p++) n1+=a[p]*a[p];
            if(n1>n0*1e-8){ n1=1.0/sqrt(n1); for(int p=0;p<D;p++) a[p]*=n1; break; }
            if(++tries>20){ rc=-1; break; } } }
    if(!rc) for(size_t i=0;i<(size_t)r*D;i++) B[i]=(float)A[(size_t)cd*D+i];
    free(A); return rc;
}
static void kv_sh_hq(const KciVec *v, const float *qf, int16_t *w, KvHq *h){
    const struct KvSh *S=v->sh; const struct KvQg *g=v->qg; const int D=S->D, cd=S->cd, r=D-cd; int16_t q[D]; float y[D]; int8_t q8[D];
    int top=0; for(int d=1;d<D;d++) if(fabsf(qf[d])>fabsf(qf[top])) top=d;
    const float qt=qf[top]; float rq[D]; memcpy(rq, qf, sizeof rq); rq[top]=0; const float mx=kv_absmax(D, rq), iu=mx/127.0f; int32_t q8s=0;
    kv_round16(D, rq, mx>0 ? 127.0f/mx : 0.0f, q); for(int d=0;d<D;d++){ q8[d]=(int8_t)q[d]; q8s+=q[d]; }
    kv_round16(D, qf, KV_SH_U, q);                            /* unit vectors on both sides: the sum stays below KV_SH_U^2 */
    for(int j=0;j<cd;j++) y[j]=(float)kv_dot_i16(D, q, S->R16+(size_t)j*D)*(1.0f/(KV_SH_U*KV_SH_U));
    for(int j=0;j<r;j++){ const int8_t *e=S->R8+(size_t)j*D; y[cd+j]=((float)kv_sdot_v(D, q8, q8s, e)*iu + qt*(float)e[top])*S->ri[j]; }
    kv_wipe(rq, sizeof rq);
    for(int j=0;j<cd;j++) y[j]*= g->pst ? g->pst[j] : 1.0f/g->ps;
    h->k=kv_w16(cd, y, 127, w); h->k2=kv_w16(r, y+cd, 15, w+cd);
    int64_t a=0, b=0; for(int j=0;j<cd;j++) a+=w[j]; for(int j=cd;j<D;j++) b+=w[j];
    const float m=(float)(1<<S->low);
    h->off=h->k*(float)a*(0.5f/m-0.5f);          /* a coordinate is step (c + (u + 1/2) / m - 1/2) */
    h->off2=-31.5f*(float)b;
    kv_wipe(q, sizeof q); kv_wipe(q8, sizeof q8); kv_wipe(y, sizeof y);
}
static float kv_sh_dot(const KciVec *v, const KvHq *h, uint32_t i){
    const struct KvSh *S=v->sh; const int cd=S->cd, r=S->D-cd, low=S->low; const uint8_t *p=(const uint8_t*)kv_vh_row(v,i);
    const int32_t c=kv_dot_i16i8(cd, h->w, v->qg->P8+(size_t)i*cd), u = low==4 ? kv_dot_i16pk(4, cd, h->w, p) : kv_dot_i16pk(2, cd, h->w, p); p += low==4 ? kv_pk4(cd) : kv_pk2(cd);
    const int32_t hi=kv_dot_i16pk(4, r, h->w+cd, p); p+=kv_pk4(r);
    const int32_t lo=kv_dot_i16pk(2, r, h->w+cd, p); p+=kv_pk2(r);
    float f; memcpy(&f, p, sizeof f);
    return h->off + h->k*((float)c + (float)u/(float)(1<<low)) + h->k2*f*(4.0f*(float)hi + (float)lo + h->off2);
}
int kci_vec_shrink(KciVec *v, int low, int threads){
    if(low==0) low=4;
    if(!v || (low!=2 && low!=4) || !v->built || !v->keepf || !v->vf || v->vf_mmap || KV_RO(v) || v->ffn || v->vh || v->gN!=v->count || v->count==0) return -1;
    if(v->ivf || v->ql || v->vt || !v->vq) return -1;
    if(!v->qg || v->qg->n!=v->count || !v->qg->P8 || !v->qg->R){ const int d = v->l2 ? v->udim : v->dim; int cd = (d>=1000 ? d*3/8 : d*2/3)/2*2, gd; if(cd<8) cd=8; gd=cd/4/2*2; if(gd<8) gd=8;
        if(kci_vec_build_qg_res(v, cd, gd, threads)!=0) return -1; }
    if(v->qg->n!=v->count || !v->qg->P8 || !v->qg->R || v->qg->cd>=v->dim) return -1;
    const struct KvQg *g=v->qg; const size_t n=v->count, D=(size_t)v->dim; const int cd=g->cd, r=v->dim-cd;
    struct KvSh *h=calloc(1,sizeof *h); float *B=malloc((size_t)r*D*sizeof(float)); char *o=NULL; size_t rb=0;
    if(h){ h->D=v->dim; h->cd=cd; h->low=low; h->R16=malloc((size_t)cd*D*sizeof(int16_t)); h->R8=malloc((size_t)r*D); h->ri=malloc((size_t)r*sizeof(float)); rb=kv_sh_rb(h); }
    if(!h || !B || !h->R16 || !h->R8 || !h->ri || kv_sh_basis(g->R, v->dim, cd, B)!=0 || !(o=(char*)kv_valloc(v, n*rb))){ free(B); kv_sh_free(h); return -1; }
    if(v->protect) kv_protect_region(o, n*rb);
    for(size_t j=0;j<(size_t)cd;j++) for(size_t p=0;p<D;p++){ float t=g->R[p*cd+j]*KV_SH_U; h->R16[j*D+p]=(int16_t)lrintf(t<-KV_SH_U ? -KV_SH_U : t>KV_SH_U ? KV_SH_U : t); }
    for(size_t j=0;j<(size_t)r;j++){ const float *b=B+j*D, mx=kv_absmax((int)D, b), u = mx>0 ? 127.0f/mx : 1.0f;
        h->ri[j]=1.0f/u; for(size_t p=0;p<D;p++) h->R8[j*D+p]=(int8_t)lrintf(b[p]*u); }
    KvShJob J={v,g,h,o,rb,B}; kv_par(n, default_threads(threads), kv_sh_run, &J);
    kv_wipe(B, (size_t)r*D*sizeof(float)); free(B);
    kv_vfree(v, v->vf, (size_t)v->cap*D*sizeof(float)); v->vf=NULL; v->keepf=0; v->building=0;
    h->p8=g->P8; v->vh=(uint16_t*)(void*)o; v->vhn=(uint32_t)n; v->sh=h;
    return kci_vec_search_only(v);
}

int kci_vec_set_float_source(KciVec *v, KciVecFloatFn fn, void *ctx, void (*ctx_free)(void *)){
    if(!v || !fn || !v->ivf || v->built || v->vf_mmap || v->l2 || KV_RO(v)) return -1;
    if(v->ffree) v->ffree(v->fctx);
    v->ffn=fn; v->fctx=ctx; v->ffree=ctx_free;
    if(v->vf){ if(!kv_is_mm(v, v->vf)) kv_wipe(v->vf, (size_t)v->cap*v->dim*sizeof(float));
        if(v->protect) kv_unlock_region(v->vf, (size_t)v->cap*v->dim*sizeof(float));
        vf_free(v); v->vf=NULL; }
    v->keepf=0; v->building=0;
    return 0;
}

/* ── public: exact brute-force (ground truth), multithreaded ─────────────── */
typedef struct { KciVec *v; const int8_t *q; const float *qf; uint32_t lo, hi; int k; Heap h; KciVecFilter filt; void *fctx; int half; } ExactJob;
static void* exact_worker(void *arg){
    ExactJob *j=arg; KciVec *v=j->v; int k=j->k;
    int usef = j->qf != NULL;
    if(usef && j->half){
        hp_init(&j->h, k, 0);
        int16_t hw[KV_HQ_N(v)]; const KvHq hq=kv_hq(v, j->qf, hw);
        for(uint32_t i=j->lo;i<j->hi;i++){
            if(v->dead && v->dead[i]) continue;
            if(j->filt && !j->filt(v->vid[i], j->fctx)) continue;
            float sc = kv_vh_dot(v, &hq, i);
            if(j->h.n<k) hp_push(&j->h, sc, i);
            else if(sc>hp_top(&j->h).d){ hp_pop(&j->h); hp_push(&j->h, sc, i); } }
        return NULL; }
    hp_init(&j->h, k, 0);                       /* min-heap of top-k by score */
    for(uint32_t i=j->lo;i<j->hi;i++){
        if(v->dead && v->dead[i]) continue;
        if(j->filt && !j->filt(v->vid[i], j->fctx)) continue;
        float sc = usef ? fdot(v->dim, j->qf, v->vf+(size_t)i*v->dim) : (float)sdot(v, j->q, vrow(v,i));
        if(j->h.n<k) hp_push(&j->h, sc, i);
        else if(sc>hp_top(&j->h).d){ hp_pop(&j->h); hp_push(&j->h, sc, i); }
    }
    return NULL;
}
#define KV_SURE_EPS 2e-5f                 /* float rounding of the dots and of the bounds */
typedef struct { uint32_t row; int d; float rd, e2; } KvSureC;
struct KvSure { uint32_t n, xbits, nc, cap; float gs, xmax; KvSureC *cl; float e[]; };   /* xbits: xmax while it is made (a float >= 0 orders as its bits) */
static int kv_sure_on = 1;
static long kv_sure_hits;                 /* searches answered this way (the tests look) */
static long kv_sure_fcalls;
static long kv_sure_skipped;              /* rows left out by the short rows, all searches */
struct KvSureS { int m; uint32_t n, cap; float gs, g2, hhat; float *mu, *B, *eh, *t; int8_t *h; };   /* B: m rows of dim; h: n rows of m; eh, t: per row */
static void kv_sures_free(struct KvSureS *x){ if(!x) return; free(x->mu); free(x->B); free(x->eh); free(x->t); free(x->h); free(x); }
static void kv_sure_drop(KciVec *v){ struct KvSure *p=__atomic_exchange_n(&v->sure, NULL, __ATOMIC_ACQ_REL); if(p) free(p->cl); free(p);
    if(v->sures){ kv_sures_free(v->sures); v->sures=NULL; } }
typedef struct { KciVec *v; struct KvSure *u; } KvSureMk;
static void kv_sure_mk_run(void *a, size_t lo, size_t hi){ KvSureMk *m=a; KciVec *v=m->v; const int D=v->dim; const double inv=1.0/(double)v->gs;
    double xm=0;
    for(size_t i=lo;i<hi;i++){ const float *x=v->vf+i*D; const int8_t *c=v->vq+i*D; double s=0, n=0, w=0;
        for(int d=0;d<D;d++){ double t=(double)x[d]-(double)c[d]*inv; s+=t*t; n+=(double)x[d]*x[d]; if(fabs(t)>w) w=fabs(t); }
        m->u->e[i]=(float)(sqrt(s)*(1.0+1e-6)+1e-7); if(n>xm) xm=n;
        if(w>0.75*inv) m->u->e[i]=-m->u->e[i]; }      /* a coordinate lost more than rounding can: marked for the side list */
    xm=sqrt(xm)*(1.0+1e-6);
    float f=(float)xm; uint32_t fb, o=__atomic_load_n(&m->u->xbits, __ATOMIC_RELAXED); memcpy(&fb, &f, 4);
    while(fb>o && !__atomic_compare_exchange_n(&m->u->xbits, &o, fb, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)){ }
}
static void kv_sure_side(KciVec *v, struct KvSure *u, uint32_t i, KvSureC *o){      /* a marked row: its worst coordinate apart */
    const int D=v->dim; const double inv=1.0/(double)v->gs;
    const float *x=v->vf+(size_t)i*D; const int8_t *c=v->vq+(size_t)i*D; double s=0, w=0, wt=0; int wd=0;
    u->e[i]=-u->e[i];
    for(int d=0;d<D;d++){ double t=(double)x[d]-(double)c[d]*inv; s+=t*t; if(fabs(t)>w){ w=fabs(t); wt=t; wd=d; } }
    s-=wt*wt; if(s<0) s=0;
    o->row=i; o->d=wd; o->rd=(float)wt; o->e2=(float)(sqrt(s)*(1.0+1e-6)+fabs(wt)*1e-6+1e-7);
}
static const struct KvSure *kv_sure_get(KciVec *v, int threads){
    struct KvSure *p=__atomic_load_n(&v->sure, __ATOMIC_ACQUIRE);
    if(p && p->n==v->count && p->gs==v->gs) return p;
    struct KvSure *u=malloc(sizeof(struct KvSure)+(size_t)v->count*sizeof(float)); if(!u) return NULL;
    u->n=v->count; u->cap=v->count; u->gs=v->gs; u->xmax=0; u->xbits=0;
    KvSureMk m; m.v=v; m.u=u;
    kv_par(v->count, threads, kv_sure_mk_run, &m);
    memcpy(&u->xmax, &u->xbits, 4);
    u->nc=0; u->cl=NULL;
    { uint32_t nc=0;
      for(uint32_t i=0;i<u->n;i++) nc += u->e[i]<0;
      KvSureC *cl = nc ? malloc(sizeof(KvSureC)*(size_t)nc) : NULL; uint32_t k=0;
      for(uint32_t i=0;i<u->n;i++){ if(!(u->e[i]<0)) continue;
          if(!cl){ u->e[i]=-u->e[i]; continue; }              /* no memory for the list: the plain bound, still true */
          kv_sure_side(v, u, i, &cl[k++]); }
      u->cl=cl; u->nc=cl ? k : 0; }
    if(__atomic_compare_exchange_n(&v->sure, &p, u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)){ if(p) free(p->cl); free(p); return u; }
    free(u->cl); free(u);                       /* another search made it meanwhile */
    p=__atomic_load_n(&v->sure, __ATOMIC_ACQUIRE);
    return (p && p->n==v->count && p->gs==v->gs) ? p : NULL;
}
static inline float kv_fi8dot(int dim, const float *a, const int8_t *b){
    int i=0; float s=0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0=_mm256_setzero_ps(), s1=s0;
    for(; i+16<=dim; i+=16){ const __m128i c=_mm_loadu_si128((const __m128i*)(b+i));
        s0=KV_FMADD256(_mm256_loadu_ps(a+i),   _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), s0);
        s1=KV_FMADD256(_mm256_loadu_ps(a+i+8), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c,8))), s1); }
    s0=_mm256_add_ps(s0,s1);
    __m128 h=_mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0,1));
    h=_mm_add_ps(h,_mm_movehl_ps(h,h)); h=_mm_add_ss(h,_mm_shuffle_ps(h,h,1)); s=_mm_cvtss_f32(h);
#elif KV_A64
    float32x4_t s0=vdupq_n_f32(0), s1=s0;
    for(; i+8<=dim; i+=8){ const int16x8_t c=vmovl_s8(vld1_s8(b+i));
        s0=vfmaq_f32(s0,vld1q_f32(a+i),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))));
        s1=vfmaq_f32(s1,vld1q_f32(a+i+4),vcvtq_f32_s32(vmovl_high_s16(c))); }
    s=vaddvq_f32(vaddq_f32(s0,s1));
#endif
    for(; i<dim; i++) s+=a[i]*(float)b[i];
    return s; }
typedef struct { KciVec *v; const float *uq; const struct KvSure *u; He *c; float *low; double inv; float qlen; } KvSureP;
static void kv_sure_p2(void *a, size_t lo, size_t hi){ KvSureP *j=a; KciVec *v=j->v; const struct KvSure *u=j->u; const int D=v->dim;
    for(size_t i=lo;i<hi;i++){ const uint32_t r=j->c[i].id;
        if(i+6<hi) KV_PF_SPAN(vrow(v, j->c[i+6].id), (size_t)D);
        float b=(float)((double)kv_fi8dot(D, j->uq, vrow(v, r))*j->inv), er=u->e[r];
        if(u->nc){ uint32_t a0=0, a1=u->nc;                   /* a row with a cut-off coordinate: that coordinate exactly */
            while(a0<a1){ uint32_t am=(a0+a1)/2; if(u->cl[am].row<r) a0=am+1; else a1=am; }
            if(a0<u->nc && u->cl[a0].row==r){ b+=j->uq[u->cl[a0].d]*u->cl[a0].rd; er=u->cl[a0].e2; } }
        const float sl=j->qlen*er+KV_SURE_EPS; j->low[i]=b-sl; j->c[i].d=b+sl; } }
static void kv_sure_p3(void *a, size_t lo, size_t hi){ KvSureP *j=a; KciVec *v=j->v; const int D=v->dim;
    for(size_t i=lo;i<hi;i++){ if(i+4<hi) KV_VF_PF(v, j->c[i+4].id);
        j->c[i].d=fdot(D, j->uq, v->vf+(size_t)j->c[i].id*D); } }
typedef struct { KciVec *v; const int8_t *q; const float *e; double inv2; float eqn, xmax, qr; int qd; uint32_t lo, hi; int K; float nearw; Heap h; He *c; int cn, oom;
                 const struct KvSureS *sh; const int8_t *qh; double inv2h; float cq, s0, qhn, qpn; long skip0; float seed; int has_seed;
                 KciVecFilter filt; void *fctx; long fcalls; const float *uq; float *est; Heap top; int ntop; } SureJob;
static void *sure_estimate(void *arg){
    SureJob *j=arg; KciVec *v=j->v; const float *e=j->e; const struct KvSureS *sh=j->sh; float *est=j->est;
    hp_init(&j->top, j->ntop, 0); if(!j->top.a) return NULL;
    for(uint32_t i=j->lo;i<j->hi;i++){ float mid;
        if(v->dead && v->dead[i]){ est[i]=-INFINITY; continue; }
        if(sh){ mid=j->cq + (float)((double)sdot_n(sh->m, j->qh, sh->h+(size_t)i*sh->m)*j->inv2h); est[i]=mid + j->s0 + j->qhn*sh->eh[i] + j->qpn*sh->t[i]; }
        else { const int8_t *ci=vrow(v,i); mid=(float)((double)sdot(v, j->q, ci)*j->inv2) + (j->qd>=0 ? j->qr*(float)ci[j->qd] : 0.0f);
            est[i]=mid + (j->eqn*(j->xmax+e[i])+e[i]+KV_SURE_EPS); }
        if(j->top.n<j->ntop || mid>hp_top(&j->top).d){
            if(j->filt){ j->fcalls++; if(!j->filt(v->vid[i], j->fctx)) continue; }
            if(j->top.n==j->ntop) hp_pop(&j->top);
            hp_push(&j->top, mid, i); } }
    return NULL;
}
static void *sure_worker(void *arg){
    SureJob *j=arg; KciVec *v=j->v; const int K=j->K; const float *e=j->e; int cap=0; const struct KvSureS *sh=j->sh;
    j->skip0=0; j->fcalls=0;
    hp_init(&j->h, K, 0); j->c=NULL; j->cn=0; j->oom=0;      /* min-heap: the K best lower ends */
    if(!j->h.a){ j->oom=1; return NULL; }
    for(uint32_t i=j->lo;i<j->hi;i++){
        if(j->est && j->has_seed && j->est[i]<j->seed-j->nearw){ j->skip0+=sh!=NULL; continue; }
        if(v->dead && v->dead[i]) continue;
        /* the line a row must reach */
        float line=j->seed; int has=j->has_seed;
        if(j->h.n==K && (!has || hp_top(&j->h).d>line)){ line=hp_top(&j->h).d; has=1; }
        if(sh && has && !j->est){                             /* pass 0: the short rotated row and the length of the rest */
            const float up0=j->cq + (float)((double)sdot_n(sh->m, j->qh, sh->h+(size_t)i*sh->m)*j->inv2h) + j->s0 + j->qhn*sh->eh[i] + j->qpn*sh->t[i];
            if(up0<line-j->nearw){ j->skip0++; continue; } }
        const int8_t *ci=vrow(v,i);
        const float mid=(float)((double)sdot(v, j->q, ci)*j->inv2) + (j->qd>=0 ? j->qr*(float)ci[j->qd] : 0.0f), sl=j->eqn*(j->xmax+e[i])+e[i]+KV_SURE_EPS; float up=mid+sl, lw=mid-sl;
        if(has && up<line-j->nearw) continue;                  /* K rows are proven better */
        if(j->filt){ j->fcalls++; if(!j->filt(v->vid[i], j->fctx)) continue; }
        if(j->uq){ const float f=fdot(v->dim, j->uq, v->vf+(size_t)i*v->dim); up=f+KV_SURE_EPS; lw=f-KV_SURE_EPS; if(has && up<line-j->nearw) continue; }
        if(j->cn==cap){ int nc=cap ? cap*2 : 4096; He *t=realloc(j->c, sizeof(He)*(size_t)nc); if(!t){ j->oom=1; return NULL; } j->c=t; cap=nc; }
        j->c[j->cn].d=up; j->c[j->cn++].id=i;
        if(j->h.n<K) hp_push(&j->h, lw, i);
        else if(lw>hp_top(&j->h).d){ hp_pop(&j->h); hp_push(&j->h, lw, i); }
    }
    return NULL;
}
static int kv_sure_top(KciVec *v, const float *uq, int K, int kk, int T, KciVecFilter filt, void *fctx, Heap *g){
    if(!kv_sure_on || !KV_ROWS_OK(v) || !v->vq || !(v->gs>0) || v->count<4096u) return -1;
    const struct KvSure *u=kv_sure_get(v, T); if(!u) return -1;
    const int D=v->dim; const double inv=1.0/(double)v->gs;
    int8_t *q=malloc((size_t)D); if(!q) return -1;
    sq_encode_q(v, uq, q);
    double s=0, qn=0, qw=0, qwt=0; int qd=-1;
    for(int d=0;d<D;d++){ double t=(double)uq[d]-(double)q[d]*inv; s+=t*t; qn+=(double)uq[d]*uq[d]; if(fabs(t)>qw){ qw=fabs(t); qwt=t; qd=d; } }
    if(qw>0.75*inv){ s-=qwt*qwt; if(s<0) s=0; s=sqrt(s)+qw*2e-6; } else { qd=-1; s=sqrt(s); }   /* the question's cut-off coordinate: exact in pass 1 */
    const float eqn=(float)(s*(1.0+1e-6)+1e-7), qlen=(float)(sqrt(qn)*(1.0+1e-6));
    const float nearw=16.0f*qlen*(4e-6f + 1e-6f*sqrtf((float)D));
    if((uint32_t)T>v->count/4096u) T=(int)(v->count/4096u);
    if(T<1) T=1;
    const struct KvSureS *sh=v->sures; int8_t *qhc=NULL; float cq=0, s0=0, qhn=0, qpn=0;
    if(sh && (sh->n!=v->count || sh->gs!=v->gs)) sh=NULL;
    if(sh){ const int m=sh->m; float *qh=malloc(sizeof(float)*(size_t)(m+D)); qhc=malloc((size_t)m);
        if(!qh || !qhc){ free(qh); free(qhc); qhc=NULL; sh=NULL; }
        else { float *qp=qh+m; double a=0, b=0, c0=0, e0=0;
            for(int d=0;d<D;d++){ c0+=(double)uq[d]*sh->mu[d]; qp[d]=uq[d]; }
            for(int i=0;i<m;i++){ qh[i]=fdot(D, sh->B+(size_t)i*D, uq); a+=(double)qh[i]*qh[i]; }
            for(int i=0;i<m;i++){ const float *bi=sh->B+(size_t)i*D, f=qh[i]; for(int d=0;d<D;d++) qp[d]-=f*bi[d]; }
            for(int d=0;d<D;d++) b+=(double)qp[d]*qp[d];
            for(int i=0;i<m;i++){ int r=(int)lrintf(qh[i]*sh->g2); r = r<-127 ? -127 : r>127 ? 127 : r; qhc[i]=(int8_t)r;
                double t=(double)qh[i]-(double)r/(double)sh->g2; e0+=t*t; }
            cq=(float)c0; qhn=(float)(sqrt(a)*(1.0+1e-5)+1e-6); qpn=(float)(sqrt(b)*(1.0+1e-5)+1e-6);
            s0=(float)(sqrt(e0)*(1.0+1e-5)*sh->hhat) + 2.0f*KV_SURE_EPS + 1e-5f*(float)fabs(c0);
            kv_wipe(qh, sizeof(float)*(size_t)(m+D)); free(qh); } }
    float seed=0; int has_seed=0;
    if(v->built){ const int ef = K<32 ? 64 : 2*K; uint64_t *sid=malloc(sizeof(uint64_t)*(size_t)ef); float *ssc=malloc(sizeof(float)*(size_t)ef);
      Scr sc; scr_init(&sc, v->gN, ef+16);
      if(sid && ssc && sc.bm && ef<=4096){
          int no=search_with_scr(v, q, ef, ef, &sc, sid, ssc), c=0;
          for(int i=0;i<no;i++){ uint32_t r=h_get(v, sid[i]);
              if(r==KV_HEMPTY || r>=v->count || (v->dead && v->dead[r]) || v->vid[r]!=sid[i]) continue;
              if(filt && !filt(v->vid[r], fctx)) continue;
              ssc[c++]=fdot(D, uq, v->vf+(size_t)r*D); }
          if(c>=K){ qsort(ssc, (size_t)c, sizeof(float), kv_f_cmp); seed=ssc[c-K]-KV_SURE_EPS; has_seed=1; } }
      scr_free(&sc); free(sid); free(ssc); }
    pthread_t th[64]; SureJob jobs[64]; uint32_t per=v->count/(uint32_t)T; int bad=0, rc=-1;
    float *est = v->built ? NULL : kv_big_alloc(sizeof(float)*(size_t)v->count);      /* none: the scan finds its line as it goes */
    for(int t=0;t<T;t++){
        jobs[t].v=v; jobs[t].q=q; jobs[t].e=u->e; jobs[t].inv2=inv*inv; jobs[t].eqn=eqn; jobs[t].xmax=u->xmax; jobs[t].K=K; jobs[t].nearw=nearw;
        jobs[t].qd=qd; jobs[t].qr=(float)(qwt*inv);
        jobs[t].seed=seed; jobs[t].has_seed=has_seed; jobs[t].uq = v->built ? NULL : uq;
        jobs[t].sh=sh; jobs[t].qh=qhc; jobs[t].inv2h=sh ? 1.0/((double)sh->g2*sh->g2) : 0; jobs[t].cq=cq; jobs[t].s0=s0; jobs[t].qhn=qhn; jobs[t].qpn=qpn;
        jobs[t].filt=filt; jobs[t].fctx=fctx; jobs[t].lo=(uint32_t)t*per; jobs[t].hi=(t==T-1) ? v->count : (uint32_t)(t+1)*per;
        jobs[t].est=est; jobs[t].top.a=NULL; jobs[t].top.n=0; jobs[t].ntop = K<32 ? 64 : 2*K; jobs[t].fcalls=0;
    }
    if(est){                                                     /* the line from the rows that look best */
        for(int t=0;t<T-1;t++) pthread_create(&th[t], NULL, sure_estimate, &jobs[t]);
        sure_estimate(&jobs[T-1]);
        for(int t=0;t<T-1;t++) pthread_join(th[t], NULL);
        size_t nt=0, c=0; int good=1; for(int t=0;t<T;t++){ nt+=(size_t)jobs[t].top.n; good &= jobs[t].top.a!=NULL; }
        float *ssc=malloc(sizeof(float)*(nt ? nt : 1));
        if(ssc && good) for(int t=0;t<T;t++) for(int i=0;i<jobs[t].top.n;i++) ssc[c++]=fdot(D, uq, v->vf+(size_t)jobs[t].top.a[i].id*D);
        if(c>=(size_t)K){ qsort(ssc, c, sizeof(float), kv_f_cmp); seed=ssc[c-(size_t)K]-KV_SURE_EPS; has_seed=1; }
        free(ssc);
        for(int t=0;t<T;t++){ free(jobs[t].top.a); jobs[t].top.a=NULL; jobs[t].seed=seed; jobs[t].has_seed=has_seed; if(!good) jobs[t].est=NULL; }
        if(!good){ free(est); est=NULL; } }
    for(int t=0;t<T-1;t++) pthread_create(&th[t], NULL, sure_worker, &jobs[t]);
    sure_worker(&jobs[T-1]);
    for(int t=0;t<T-1;t++) pthread_join(th[t], NULL);
    size_t tot=0; for(int t=0;t<T;t++){ bad|=jobs[t].oom; tot+=(size_t)jobs[t].cn; __atomic_fetch_add(&kv_sure_fcalls, jobs[t].fcalls, __ATOMIC_RELAXED); }
    Heap lw; lw.a=NULL; He *c=NULL; Heap l2; l2.a=NULL; float *low=NULL;
    if(bad) goto out;
    hp_init(&lw, K, 0); if(!lw.a) goto out;
    for(int t=0;t<T;t++) for(int i=0;i<jobs[t].h.n;i++){ float d=jobs[t].h.a[i].d;
        if(lw.n<K) hp_push(&lw, d, 0); else if(d>hp_top(&lw).d){ hp_pop(&lw); hp_push(&lw, d, 0); } }
    int full=lw.n==K; float thr=full ? hp_top(&lw).d-nearw : 0.0f;
    if(has_seed && (!full || seed-nearw>thr)){ full=1; thr=seed-nearw; }
    c=malloc(sizeof(He)*(tot ? tot : 1)); if(!c) goto out;
    hp_init(&l2, K, 0); if(!l2.a) goto out;
    size_t m=0;
    for(int t=0;t<T;t++) for(int i=0;i<jobs[t].cn;i++){ He x=jobs[t].c[i]; if(!(full && x.d<thr)) c[m++]=x; }
    low=malloc(sizeof(float)*(m ? m : 1)); if(!low) goto out;
    KvSureP pj={ v, uq, u, c, low, inv, qlen };
    #define KV_SURE_T(n) ((size_t)T>(n)/512 ? (int)((n)/512)+1 : T)        /* a thread for at least 512 rows */
    kv_par(m, KV_SURE_T(m), kv_sure_p2, &pj);
    for(size_t i=0;i<m;i++){ if(l2.n<K) hp_push(&l2, low[i], 0); else if(low[i]>hp_top(&l2).d){ hp_pop(&l2); hp_push(&l2, low[i], 0); } }
    int full2=l2.n==K; float thr2=full2 ? hp_top(&l2).d-nearw : 0.0f;
    if(has_seed && (!full2 || seed-nearw>thr2)){ full2=1; thr2=seed-nearw; }
    hp_init(g, kk, 0); if(!g->a) goto out;
    size_t m3=0; for(size_t i=0;i<m;i++) if(!(full2 && c[i].d<thr2)) c[m3++]=c[i];
    kv_par(m3, KV_SURE_T(m3), kv_sure_p3, &pj);
    for(size_t i=0;i<m3;i++){ const float sc=c[i].d;
        if(g->n<kk) hp_push(g, sc, c[i].id);
        else if(sc>hp_top(g).d){ hp_pop(g); hp_push(g, sc, c[i].id); } }
    { long sk=0; for(int t=0;t<T;t++) sk+=jobs[t].skip0; __atomic_fetch_add(&kv_sure_skipped, sk, __ATOMIC_RELAXED); }
    if(getenv("KV_SURE_V")){ long sk=0; for(int t=0;t<T;t++) sk+=jobs[t].skip0;
        fprintf(stderr, "kv_sure: %u rows, after the integer pass %zu, after the line %zu, after the float question %zu, left out by the short rows %ld\n", v->count, tot, m, m3, sk); }
    __atomic_fetch_add(&kv_sure_hits, 1, __ATOMIC_RELAXED);
    rc=0;
out:
    for(int t=0;t<T;t++){ free(jobs[t].h.a); free(jobs[t].c); }
    free(lw.a); free(l2.a); free(c); free(low); free(est); kv_wipe(q, (size_t)D); free(q);
    if(qhc){ kv_wipe(qhc, (size_t)sh->m); free(qhc); }
    return rc;
}
typedef struct { KciVec *v; struct KvSureS *x; const float *A; float *Y; uint32_t S; int phase; double share[64], hmax[64], hh[64]; } KvSsJob;
static void kv_ss_run(void *a, size_t lo, size_t hi){ KvSsJob *j=a; KciVec *v=j->v; struct KvSureS *x=j->x; const int D=v->dim, m=x->m;
    if(j->phase==0){ for(size_t s=lo;s<hi;s++) for(int i=0;i<m;i++) j->Y[s*m+i]=fdot(D, j->A+s*D, x->B+(size_t)i*D); return; }   /* Y = A B' */
    if(j->phase==1){ for(size_t i=lo;i<hi;i++){ float *z=x->B+i*D; memset(z, 0, sizeof(float)*(size_t)D);              /* B = Y' A */
            for(uint32_t s=0;s<j->S;s++){ const float f=j->Y[(size_t)s*m+i], *as=j->A+(size_t)s*D; for(int d=0;d<D;d++) z[d]+=f*as[d]; } } return; }
    /* phase 2: every row: h = code of B(x-mu), eh = |B(x-mu) - h/g2| + |B r|, t = |r| */
    float *xc=malloc(sizeof(float)*(size_t)(2*D+m)); if(!xc) return;
    float *r=xc+D, *h=r+D; const double ig=1.0/(double)x->g2; double hh=0;
    for(size_t i=lo;i<hi;i++){ const float *xi=v->vf+i*D; int8_t *c=x->h+i*m; double e=0, t=0, br=0, hn=0;
        for(int d=0;d<D;d++){ xc[d]=xi[d]-x->mu[d]; r[d]=xc[d]; }
        for(int k=0;k<m;k++) h[k]=fdot(D, x->B+(size_t)k*D, xc);
        for(int k=0;k<m;k++){ const float *bk=x->B+(size_t)k*D, f=h[k]; for(int d=0;d<D;d++) r[d]-=f*bk[d]; }
        for(int d=0;d<D;d++) t+=(double)r[d]*r[d];
        for(int k=0;k<m;k++){ double b=fdot(D, x->B+(size_t)k*D, r); br+=b*b;
            int q=(int)lrintf(h[k]*x->g2); q = q<-127 ? -127 : q>127 ? 127 : q; c[k]=(int8_t)q;
            double w=(double)h[k]-(double)q*ig; e+=w*w; hn+=((double)q*ig)*((double)q*ig); }
        x->eh[i]=(float)((sqrt(e)+sqrt(br))*(1.0+1e-5)+1e-6); x->t[i]=(float)(sqrt(t)*(1.0+1e-5)+1e-6);
        if(hn>hh) hh=hn; }
    { int w=(int)(lo*64/(v->count ? v->count : 1)); if(w>63) w=63; if(sqrt(hh)>j->hh[w]) j->hh[w]=sqrt(hh); }
    kv_wipe(xc, sizeof(float)*(size_t)(2*D+m)); free(xc);
}
static void kv_ss_orth(float *B, int m, int D){
    for(int pass=0;pass<2;pass++) for(int i=0;i<m;i++){ float *bi=B+(size_t)i*D;
        for(int k=0;k<i;k++){ const float *bk=B+(size_t)k*D, f=fdot(D, bi, bk); for(int d=0;d<D;d++) bi[d]-=f*bk[d]; }
        double n=0; for(int d=0;d<D;d++) n+=(double)bi[d]*bi[d];
        const float g = n>1e-30 ? (float)(1.0/sqrt(n)) : 0.0f;
        for(int d=0;d<D;d++) bi[d]*=g; }
}
#ifndef KV_SS_FLOOR
#define KV_SS_FLOOR 2e7                /* a test may set it */
#endif
#define KV_SS_OUT 1.5                     /* a whole row out of order costs this many times its bytes */
#define KV_SS_NQ 32
#define KV_SS_TOP 24                      /* kept per question by their 1-byte scores, then scored with the floats */
typedef struct { KciVec *v; const int8_t *qc; const uint32_t *own; int nq; Heap top[KV_SS_NQ]; pthread_mutex_t mu; int oom; } KvSsTop;
static void kv_ss_top_run(void *a, size_t lo, size_t hi){ KvSsTop *J=a; KciVec *v=J->v; const size_t D=(size_t)v->dim; Heap h[KV_SS_NQ]; int bad=0;
    for(int t=0;t<J->nq;t++){ hp_init(&h[t], KV_SS_TOP, 0); bad |= !h[t].a; }
    if(!bad) for(size_t b=lo;b<hi;b+=256){ const size_t e = b+256<hi ? b+256 : hi;
        for(int t=0;t<J->nq;t++) for(size_t i=b;i<e;i++){
            const float d=(float)sdot(v, J->qc+(size_t)t*D, vrow(v,(uint32_t)i));
            if(h[t].n==KV_SS_TOP && d<=hp_top(&h[t]).d) continue;
            if((uint32_t)i==J->own[t] || (v->dead && v->dead[i])) continue;
            if(h[t].n==KV_SS_TOP) hp_pop(&h[t]);
            hp_push(&h[t], d, (uint32_t)i); } }
    pthread_mutex_lock(&J->mu); J->oom |= bad;
    if(!bad) for(int t=0;t<J->nq;t++) for(int i=0;i<h[t].n;i++){ Heap *g=&J->top[t]; const He c=h[t].a[i];
        if(g->n<KV_SS_TOP) hp_push(g, c.d, c.id); else if(c.d>hp_top(g).d){ hp_pop(g); hp_push(g, c.d, c.id); } }
    pthread_mutex_unlock(&J->mu);
    for(int t=0;t<J->nq;t++) free(h[t].a);
}
static int kv_ss_choose(KciVec *v, const struct KvSureS *x, const float *A, const float *Y, uint32_t S, int M, int step, int threads){
    const int D=v->dim, NQ=KV_SS_NQ, ng=M/step; const uint32_t n=v->count; int best=0;
    double *left=calloc((size_t)ng, sizeof(double)), *rr=malloc(sizeof(double)*(size_t)S); float *q=malloc(sizeof(float)*(size_t)(D+M)), *qh=q ? q+D : NULL;
    int8_t *qc=malloc((size_t)D*(size_t)NQ); uint32_t own[KV_SS_NQ]; KvSsTop J; memset(&J, 0, sizeof J); Scr sc; scr_init(&sc, v->built ? v->gN : 1, 80); uint64_t sid[64]; float ssc[64]; int used=0;
    if(!left || !rr || !q || !qc || !sc.bm){ best=-1; goto out; }
    for(int pass=v->built ? 1 : 0; pass<2; pass++){              /* pass 0, without a graph: the codes of all the questions */
    if(pass==1 && !v->built){
        J.v=v; J.qc=qc; J.own=own; J.nq=NQ; pthread_mutex_init(&J.mu, NULL);
        for(int t=0;t<NQ;t++){ hp_init(&J.top[t], KV_SS_TOP, 0); J.oom |= !J.top[t].a; }
        if(!J.oom) kv_par(n, threads, kv_ss_top_run, &J);
        pthread_mutex_destroy(&J.mu);
        if(J.oom){ best=-1; goto out; }
        (void)kv_sure_get(v, default_threads(threads)); }
    for(int t=0;t<NQ;t++){ const uint32_t r=(uint32_t)(((uint64_t)n*(2u*(uint32_t)t+1))/(2u*(uint32_t)NQ)); int8_t *qt=qc+(size_t)t*D;
        own[t]=r;
        if(v->dead && v->dead[r]){ memset(qt, 0, (size_t)D); continue; }
        memcpy(q, v->vf+(size_t)r*D, sizeof(float)*(size_t)D);
        if(v->l2) for(int d=v->udim; d<D; d++) q[d]=0;          /* a question has nothing in the engine's own coordinates */
        l2norm(D, q, q); sq_encode_q(v, q, qt);
        if(pass==0) continue;
        int c=0;
        if(v->built){ const int no=search_with_scr(v, qt, 64, 64, &sc, sid, ssc);
            for(int i=0;i<no;i++){ const uint32_t k=h_get(v, sid[i]); if(k!=KV_HEMPTY && k<n && k!=r) ssc[c++]=fdot(D, q, v->vf+(size_t)k*D); } }
        else for(int i=0;i<J.top[t].n;i++) ssc[c++]=fdot(D, q, v->vf+(size_t)J.top[t].a[i].id*D);
        if(c<10) continue;
        qsort(ssc, (size_t)c, sizeof(float), kv_f_cmp); const double line=ssc[c-10];
        double qm=0, qq=0; for(int d=0;d<D;d++){ qm+=(double)q[d]*x->mu[d]; qq+=(double)q[d]*q[d]; }
        for(int i=0;i<M;i++) qh[i]=fdot(D, x->B+(size_t)i*D, q);
        for(uint32_t s=0;s<S;s++){ const float *a=A+(size_t)s*D; double e=0; if(!used){ for(int d=0;d<D;d++) e+=(double)a[d]*a[d]; rr[s]=e; } }
        used++;
        for(uint32_t s=0;s<S;s++){ const float *y=Y+(size_t)s*M; double in=qm, rest=rr[s], qr=qq;
            for(int g=0;g<ng;g++){ double f=0, yy=0, hh=0;
                for(int i=g*step;i<(g+1)*step;i++){ f+=(double)qh[i]*y[i]; yy+=(double)y[i]*y[i]; hh+=(double)qh[i]*qh[i]; }
                in+=f; rest-=yy; qr-=hh;
                left[g] += in + sqrt(rest>0 && qr>0 ? rest*qr : 0) + 0.6*sqrt((double)(g+1)*step)/x->g2 >= line; } } } }
    if(used<8) goto out;
    double low=0.8*D;
    for(int g=0;g<ng;g++){ const double c=(g+1)*step + 8 + KV_SS_OUT*D*left[g]/((double)used*S); if(c<low){ low=c; best=(g+1)*step; } }
out:
    for(int t=0;t<NQ;t++) free(J.top[t].a);
    scr_free(&sc); free(left); free(rr); if(q) kv_wipe(q, sizeof(float)*(size_t)(D+M)); free(q); if(qc) kv_wipe(qc, (size_t)D*(size_t)NQ); free(qc);
    return best;
}
#define KV_SS_AUTO 0x7fffffff
static int kv_exact_short_(KciVec *v, int m, int threads, float min_share, float *out_share){
    const int choose = m==KV_SS_AUTO; int grid=0;
    if(!v || KV_RO(v)) return -1;
    kv_sures_free(v->sures); v->sures=NULL;
    if(m<0) return 0;                                                  /* dropped */
    if(v->so || !(v->keepf && v->vf) || !KV_ROWS_OK(v) || !(v->gs>0) || v->count<4096u) return -1;
    const int D=v->dim; const uint32_t n=v->count;
    if(choose && (double)n*D<KV_SS_FLOOR){ if(out_share) *out_share=0; return 1; }
    if(choose){ grid = D>=256 ? D/256*16 : 8; m=D*3/8/grid*grid; while(m>1024) m-=grid; }
    if(m==0) m=D/4;
    if(m<8 || m>D/2 || m>1024) return -1;
    const uint32_t S = n<4096u ? n : 4096u; const size_t step=n/S;
    struct KvSureS *x=calloc(1, sizeof *x); float *A=malloc(sizeof(float)*(size_t)S*D), *Y=malloc(sizeof(float)*(size_t)S*m);
    if(x){ x->m=m; x->n=n; x->gs=v->gs; x->mu=calloc((size_t)D, sizeof(float)); x->B=malloc(sizeof(float)*(size_t)m*D); }
    if(!x || !A || !Y || !x->mu || !x->B){ kv_sures_free(x); free(A); free(Y); return -1; }
    { double *mu=calloc((size_t)D, sizeof(double)); if(!mu){ kv_sures_free(x); free(A); free(Y); return -1; }
      for(uint32_t s=0;s<S;s++){ const float *r=v->vf+(size_t)s*step*D; for(int d=0;d<D;d++) mu[d]+=r[d]; }
      for(int d=0;d<D;d++) x->mu[d]=(float)(mu[d]/S);
      free(mu); }
    for(uint32_t s=0;s<S;s++){ const float *r=v->vf+(size_t)s*step*D; float *a=A+(size_t)s*D; for(int d=0;d<D;d++) a[d]=r[d]-x->mu[d]; }
    { uint64_t z=0x9E3779B97F4A7C15ULL; for(size_t i=0;i<(size_t)m*D;i++){ z^=z<<13; z^=z>>7; z^=z<<17; x->B[i]=(float)((double)(z>>11)*(1.0/9007199254740992.0))-0.5f; } }
    kv_ss_orth(x->B, m, D);
    KvSsJob j; memset(&j, 0, sizeof j); j.v=v; j.x=x; j.A=A; j.Y=Y; j.S=S;
    for(int it=0; it<6; it++){
        j.phase=0; kv_par(S, threads, kv_ss_run, &j);
        j.phase=1; kv_par((size_t)m, threads, kv_ss_run, &j);
        kv_ss_orth(x->B, m, D); }
    /* the scale of the short codes, and how much of the sample's spread the basis holds */
    j.phase=0; kv_par(S, threads, kv_ss_run, &j);
    { double in=0, all=0; float *mx=malloc(sizeof(float)*(size_t)S);
      if(!mx){ kv_sures_free(x); free(A); free(Y); return -1; }
      for(uint32_t s=0;s<S;s++){ float w=0; for(int i=0;i<m;i++){ float y=Y[(size_t)s*m+i]; in+=(double)y*y; if(fabsf(y)>w) w=fabsf(y); }
          mx[s]=w; const float *a=A+(size_t)s*D; for(int d=0;d<D;d++) all+=(double)a[d]*a[d]; }
      qsort(mx, S, sizeof(float), cmpf);
      float p=mx[(uint32_t)(0.99*(double)(S-1))]; free(mx);
      x->g2 = p>1e-12f ? 127.0f/p : 127.0f;
      if(choose){ const int M=m, mm=kv_ss_choose(v, x, A, Y, S, M, grid, threads); double h=0; const int at = mm>0 ? mm : D/4<M ? D/4 : M;
          for(uint32_t s=0;s<S;s++) for(int i=0;i<at;i++){ const double y=Y[(size_t)s*M+i]; h+=y*y; }
          if(out_share) *out_share = all>0 ? (float)(h/all) : 0.0f;
          if(mm<=0){ kv_sures_free(x); kv_wipe(A, sizeof(float)*(size_t)S*D); free(A); kv_wipe(Y, sizeof(float)*(size_t)S*M); free(Y); return mm<0 ? -1 : 1; }
          kv_wipe(Y, sizeof(float)*(size_t)S*M); m=x->m=mm; }        /* the first m rows of B: the strongest directions come first */
      const float share = all>0 ? (float)(in/all) : 0.0f;
      if(out_share && !choose) *out_share = share;
      if(min_share>0 && !(share>=min_share)){ kv_sures_free(x); kv_wipe(A, sizeof(float)*(size_t)S*D); free(A); kv_wipe(Y, sizeof(float)*(size_t)S*m); free(Y); return 1; } }
    kv_wipe(A, sizeof(float)*(size_t)S*D); free(A); kv_wipe(Y, sizeof(float)*(size_t)S*m); free(Y);
    x->eh=kv_big_alloc(sizeof(float)*(size_t)n); x->t=kv_big_alloc(sizeof(float)*(size_t)n); x->h=kv_big_alloc((size_t)n*m);
    if(!x->eh || !x->t || !x->h){ kv_sures_free(x); return -1; }
    j.phase=2; kv_par(n, threads, kv_ss_run, &j);
    { double hh=0; for(int i=0;i<64;i++) if(j.hh[i]>hh) hh=j.hh[i]; x->hhat=(float)(hh*(1.0+1e-5)+1e-6); }
    v->sures=x;
    return 0;
}
static void kv_sure_add(KciVec *v, uint32_t i){
    struct KvSure *u=v->sure; struct KvSureS *x=v->sures;
    if(!u && !x) return;
    const uint32_t room = i+1+(i>>3)+64;
    if(room<=i || (u && (u->n!=i || u->gs!=v->gs)) || (x && (x->n!=i || x->gs!=v->gs))) goto drop;
    if(u){
        if(u->cap<i+1){ struct KvSure *t=realloc(u, sizeof(struct KvSure)+(size_t)room*sizeof(float)); if(!t) goto drop;
            t->cap=room; v->sure=u=t; }
        KvSureMk m; m.v=v; m.u=u; kv_sure_mk_run(&m, i, (size_t)i+1); memcpy(&u->xmax, &u->xbits, 4);
        if(u->e[i]<0){ KvSureC c, *t=realloc(u->cl, sizeof(KvSureC)*((size_t)u->nc+1));
            kv_sure_side(v, u, i, &c);
            if(t){ u->cl=t; t[u->nc++]=c; } }          /* no memory: the plain bound, still true */
        u->n=i+1; }
    if(x){ const size_t m=(size_t)x->m;
        if(x->cap<i+1){ float *a=realloc(x->eh, sizeof(float)*(size_t)room); if(!a) goto drop; x->eh=a;
            a=realloc(x->t, sizeof(float)*(size_t)room); if(!a) goto drop; x->t=a;
            int8_t *h=realloc(x->h, (size_t)room*m); if(!h) goto drop; x->h=h; x->cap=room; }
        KvSsJob j; memset(&j, 0, sizeof j); j.v=v; j.x=x; j.phase=2; x->eh[i]=-1.0f;
        kv_ss_run(&j, i, (size_t)i+1);
        if(x->eh[i]<0) goto drop;                       /* it had no memory for its work space */
        for(int w=0;w<64;w++){ const float hh=(float)(j.hh[w]*(1.0+1e-5)+1e-6); if(j.hh[w]>0 && hh>x->hhat) x->hhat=hh; }
        x->n=i+1; }
    return;
drop: kv_sure_drop(v);
}
int kci_vec_exact_short(KciVec *v, int m, int threads, float *out_share){ return m==KV_SS_AUTO ? -1 : kv_exact_short_(v, m, threads, 0.0f, out_share); }
int kci_vec_exact_short_auto(KciVec *v, int threads, float *out_share){ return kv_exact_short_(v, KV_SS_AUTO, threads, 0.0f, out_share); }
int kci_vec_exact_short_if(KciVec *v, int m, int threads, float min_share, float *out_share){
    return m<0 || m==KV_SS_AUTO || !(min_share>0) ? -1 : kv_exact_short_(v, m, threads, min_share, out_share); }
#define KV_FEW 8u
static int kv_few_on = 1;                 /* 0: never (the tests compare the two) */
static long kv_few_hits;                  /* searches answered this way (the tests look) */
typedef struct { KciVec *v; const float *uq; const KvHq *hq; int kk, n; Heap *g; uint32_t rows[64]; } KvFew;
static void kv_few_flush(KvFew *f){ KciVec *v=f->v; const size_t D=(size_t)v->dim; Heap *g=f->g;
    for(int i=0;i<f->n;i++){ const uint32_t r=f->rows[i];
        if(!f->hq && i+2<f->n) for(size_t o=16;o<D && o<128;o+=16) __builtin_prefetch(v->vf+(size_t)f->rows[i+2]*D+o);
        const float sc = f->hq ? kv_vh_dot(v, f->hq, r) : fdot(v->dim, f->uq, v->vf+(size_t)r*D);
        if(g->n<f->kk) hp_push(g, sc, r);
        else if(sc>hp_top(g).d){ hp_pop(g); hp_push(g, sc, r); } }
    f->n=0; }
static inline void kv_few_id(KvFew *f, uint64_t id){ KciVec *v=f->v; const uint32_t r=h_get(v, id);
    if(r==KV_HEMPTY || r>=v->count || v->vid[r]!=id || (v->dead && v->dead[r])) return;
    if(!f->hq) __builtin_prefetch(v->vf+(size_t)r*v->dim);
    f->rows[f->n++]=r; if(f->n==64) kv_few_flush(f); }
static int kv_few_top(KciVec *v, const float *uq, int half, int kk, KciVecFilter filt, void *fctx, Heap *g){
    if(!kv_few_on || !fctx || !KV_ROWS_OK(v) || !v->hval || (v->tw && v->tw->ntw)) return -1;
    const KciVecIdBits *b = filt==kci_vec_filter_id_bits ? fctx : NULL; const KciVecIdList *l = filt==kci_vec_filter_id_list ? fctx : NULL;
    const uint64_t most=v->count/KV_FEW, nw = b ? b->nbits/64 + (b->nbits%64!=0) : 0; uint64_t m=0;
    if(b){ if(!b->bits) return -1;
        for(uint64_t w=0;w<nw;w++){ m+=(uint64_t)__builtin_popcountll(b->bits[w]); if(m>most) return -1; } }
    else if(!l || l->n>most || (l->n && !l->ids)) return -1;
    int16_t hw[KV_HQ_N(v)]; KvHq hq; if(half) hq=kv_hq(v, uq, hw);
    hp_init(g, kk, 0); if(!g->a) return -1;
    KvFew f; f.v=v; f.uq=uq; f.hq=half ? &hq : NULL; f.kk=kk; f.n=0; f.g=g;
    if(b) for(uint64_t w=0;w<nw;w++){ uint64_t x=b->bits[w];
            if(w+1==nw && b->nbits%64) x &= (1ULL<<(b->nbits%64))-1;
            for(;x;x&=x-1) kv_few_id(&f, w*64+(uint64_t)__builtin_ctzll(x)); }
    else for(uint64_t i=0;i<l->n;i++) if(!i || l->ids[i]!=l->ids[i-1]) kv_few_id(&f, l->ids[i]);
    kv_few_flush(&f);
    __atomic_fetch_add(&kv_few_hits, 1, __ATOMIC_RELAXED);
    return 0;
}
static int kv_search_exact_(KciVec *v, const float *query, int k, int threads, KciVecFilter filt, void *fctx,
                            uint64_t *out_ids, float *out_scores){
    if(!v || v->count==0) return -1;
    int usef = v->keepf && v->vf;               /* floats are unit vectors: fdot = cosine */
    const int useh = !usef && v->vh;
    if(!usef && !useh && !v->built && !v->ivf) return -1; /* no floats and no codes yet */
    if(k<1) k=1;
    int8_t *q = malloc(v->dim);
    float *tmp = malloc((size_t)v->dim*sizeof(float));
    if(usef || useh) l2norm(v->dim, query, tmp); else enc_query(v, query, tmp, q);
    int T = default_threads(threads);
    if((uint32_t)T > v->count) T = 1;
    const int adc = !usef && !useh && KV_ADC(v);
    const int kk = (usef && v->vf && k <= 1<<20) ? k+1024 : (adc && k <= 1<<20) ? k+128 : k;
    Heap g; g.a=NULL;
    const int sure = ((usef || useh) && filt && kv_few_top(v, tmp, useh, kk, filt, fctx, &g)==0)
                     || (usef && !v->so && kv_sure_top(v, tmp, k, kk, T, filt, fctx, &g)==0);
    pthread_t th[64]; ExactJob jobs[64];
    uint32_t per = v->count / T;
    if(!sure){
    for(int t=0;t<T;t++){
        jobs[t].v=v; jobs[t].q=q; jobs[t].qf=(usef||useh)?tmp:NULL; jobs[t].half=useh; jobs[t].k=kk; jobs[t].filt=filt; jobs[t].fctx=fctx;
        jobs[t].lo = (uint32_t)t*per;
        jobs[t].hi = (t==T-1)? v->count : (uint32_t)(t+1)*per;
        if(t<T-1) pthread_create(&th[t],NULL,exact_worker,&jobs[t]);
    }
    exact_worker(&jobs[T-1]);
    for(int t=0;t<T-1;t++) pthread_join(th[t],NULL);
    /* merge per-thread heaps into a global top-k */
    hp_init(&g, kk, 0);
    for(int t=0;t<T;t++) for(int i=0;i<jobs[t].h.n;i++){
        He e=jobs[t].h.a[i];
        if(g.n<kk) hp_push(&g, e.d, e.id);
        else if(e.d>hp_top(&g).d){ hp_pop(&g); hp_push(&g, e.d, e.id); }
    }
    for(int t=0;t<T;t++) free(jobs[t].h.a);
    }
    int total=g.n;
    /* extract ascending then reverse → best (largest score) first */
    He *arr=malloc(sizeof(He)*total);
    for(int i=total-1;i>=0;i--){ arr[i]=hp_top(&g); hp_pop(&g); }
    if(adc){ float ab[v->dim]; const float *aq=kv_adc_q(v, tmp, ab);
        for(int i=0;i<total;i++) arr[i].d=kv_adc(v, aq, vrow(v, arr[i].id));
        qsort(arr, (size_t)total, sizeof(He), kv_he_desc);
        kv_ties_by_id(v, arr, total);
        if(total>k) total=k; }
    else if(kk>k){ for(int i=0;i<total;i++) arr[i].d=-arr[i].d;
        kv_refine_close(v, tmp, arr, total, k);
        for(int i=1;i<total;i++){ He x=arr[i]; int j=i; while(j>0 && arr[j-1].d>x.d){ arr[j]=arr[j-1]; j--; } arr[j]=x; }   /* nearly sorted already */
        for(int i=0;i<total;i++) arr[i].d=-arr[i].d;
        kv_ties_by_id(v, arr, total);
        if(total>k) total=k;
        if(!v->vh){ double dp=0;
            for(int i=0;i<total;i++){ double val, d=kv_dscore(v, tmp, arr[i].id, &val); float f=(float)val;
                if(i>0){ if(f>arr[i-1].d) f=arr[i-1].d;
                    if(f==arr[i-1].d && d!=dp) f=nextafterf(arr[i-1].d, -INFINITY); }
                arr[i].d=f; dp=d; } } }
    else kv_ties_by_id(v, arr, total);
    for(int i=0;i<total;i++){ out_ids[i]=v->vid[arr[i].id]; if(out_scores) out_scores[i]=arr[i].d; }
    free(arr); free(g.a);
    free(q); free(tmp);
    return total;
}

/* ── public: incremental update (single-writer; no concurrent search) ──────
 * Insert one vector into the already-built graph, delete-by-id via tombstone, and
 * compact (rebuild) to reclaim tombstoned slots. These mutate the graph in place
 * (realloc may move it), so they must not run concurrently with searches — pause
 * serving, batch the updates, resume. Bulk loads should still use add()+build(). */
int64_t kci_vec_insert(KciVec *v, uint64_t id, const float *vec){
    if(!v || (!v->built && !v->ivf && !KV_FLAT(v)) || KV_RO(v)) return -1;
    if(!kv_finite_vec(v, vec)) return -1;
    if(v->l2 && (v->ffn || !v->l2fin || !kv_l2_fits(v, vec))) return -1;
    if(v->ffn && !v->built){
        kv_supersede(v, id);
        uint32_t i = v->count;
        if(kci_vec_reserve(v, i+1) != 0 || kv_ensure_dead(v) != 0) return -1;
        float x[v->dim]; l2norm(v->dim, vec, x);
        sq_encode(v, x, v->vq+(size_t)i*v->dim);
        v->vid[i]=id; v->dead[i]=0; v->count=i+1;
        int rc = kv_ivf_add_x(v, i, x);
        kv_wipe(x, sizeof x);
        if(rc != 0) return -1;
        h_put(v, id, i);
        return v->count;
    }
    if(!v->keepf || !v->vf || v->vf_mmap) return -2;   /* need retained, writable floats */
    kv_supersede(v, id);
    if(v->tw) kv_tw_drop(v, id);
    uint32_t i = v->count;
    if(kci_vec_reserve(v, i+1) != 0) return -1;   /* grows vq/vid/vf (keepf) */
    if(KV_FLAT(v)){
        if(kv_ensure_dead(v) != 0) return -1;
        store_float_norm_(v, i, vec);
        sq_encode_row(v, v->vf+(size_t)i*v->dim, v->vq+(size_t)i*v->dim);
        v->vid[i]=id; v->dead[i]=0; v->count=v->flatn=i+1;
        kv_sure_add(v, i);
        h_put(v, id, i);
        return v->count;
    }
    if(!v->built){
        if(kv_ensure_dead(v) != 0) return -1;
        store_float_norm(v, i, vec);
        { int tw=kv_tw_insert(v, id, i); if(tw<0) return -1; if(tw) return v->count; }
        sq_encode_row(v, v->vf+(size_t)i*v->dim, v->vq+(size_t)i*v->dim);
        v->vid[i]=id; v->dead[i]=0; v->count=i+1;
        if(kv_ivf_add(v, i) != 0) return -1;
        h_put(v, id, i);
        return v->count;
    }
    if(ensure_graph_cap(v, i+1) != 0) return -1;  /* grows level/l0/lu/lock/dead */
    store_float_norm_(v, i, vec);                 /* vf[i] = unit(vec); the exact search's tables: kv_sure_add below */
    { int tw=kv_tw_insert(v, id, i); if(tw<0) return -1; if(tw) return v->count; }
    sq_encode_row(v, v->vf+(size_t)i*v->dim, v->vq+(size_t)i*v->dim);
    v->vid[i] = id;
    v->dead[i] = 0;
    double r=kv_level_u(i);
    int lvl=(int)(-log(r)*v->mL); if(lvl>255)lvl=255; v->level[i]=(uint8_t)lvl;
    v->lu[i]=NULL;
    if(lvl>0){ v->lu[i]=calloc((size_t)lvl*(v->M+1),sizeof(uint32_t)); if(!v->lu[i]) return -1; }
    v->count = i+1; v->gN = v->count;             /* node is now addressable */
    kv_ipl_add(v, i);
    kv_sure_add(v, i);
    Scr s; scr_init(&s, v->gN, v->efc+16);
    if(!scr_ok(&s)){ scr_free(&s); return -1; }
    insert_node(v, i, &s);                        /* greedy connect into the live graph */
    scr_free(&s);
    if(v->qg){ kv_qg_free(v->qg); v->qg=NULL; }
    h_put(v, id, i);
    if(v->ivf && kv_ivf_add(v, i) != 0) return -1;
    return v->count;
}

/* Tombstone the vector with caller id. Returns 0 on success, -1 if not found (also when it was deleted already).
 * The node stays in the graph as a routing hop but is excluded from results. */
int kci_vec_delete(KciVec *v, uint64_t id){
    if(!v || (!v->built && !v->ivf && !KV_FLAT(v)) || KV_RO(v)) return -1;
    if(v->tw && kv_tw_drop(v, id)) return 0;
    uint32_t idx = h_get(v, id);
    if(idx==KV_HEMPTY || idx>=v->count) return -1;
    if(v->dead && v->dead[idx]) return -1;
    if(v->tw && kv_tw_promote(v, id, idx)) return 0;   /* others share the row: one of them keeps it */
    if(v->dead && !v->dead[idx]){ v->dead[idx]=1; v->ndead++; }
    return 0;
}

/* a row's unit vector: from vf, or from the float source (normalized). 0 / -1 */
static int kv_row_float(KciVec *v, uint32_t r, float *out){
    int D=v->dim;
    if(v->vf){ memcpy(out, v->vf+(size_t)r*D, (size_t)D*sizeof(float)); return 0; }
    if(!v->ffn) return -1;
    float x[D];
    int rc = v->ffn(v->vid[r], x, v->fctx);
    if(rc==0) l2norm(D, x, out);
    kv_wipe(x, sizeof x);
    return rc==0 ? 0 : -1;
}

static int kv_ivf_recenter(KciVec *v, int c){
    struct KvIvf *f=v->ivf; int D=v->dim; KvList *L=&f->lists[c];
    double acc[D]; float x[D]; uint8_t cd[f->M+1]; int nlive=0;
    for(int d=0;d<D;d++) acc[d]=0;
    for(uint32_t j=0;j<L->n;j++){ uint32_t r=L->ids[j];
        if(r==UINT32_MAX || r>=v->count || (v->dead && v->dead[r])) continue;
        if(kv_row_float(v, r, x)!=0) continue;
        for(int d=0;d<D;d++) acc[d]+=x[d];
        nlive++; }
    float *ce=f->cent+(size_t)c*D; double n2=0;
    for(int d=0;d<D;d++) n2+=acc[d]*acc[d];
    for(int d=0;d<D;d++) ce[d] = nlive && n2>0 ? (float)(acc[d]/sqrt(n2)) : 0.0f;
    if(f->d1) kv_proj(f, D, ce, f->cent1+(size_t)c*f->d1);
    for(uint32_t j=0;j<L->n;j++){ uint32_t r=L->ids[j];
        if(r==UINT32_MAX || r>=v->count) continue;
        if(v->dead && v->dead[r]){ kv_block_clear(f, L->codes+(size_t)(j/32)*f->bb, j%32); L->ids[j]=UINT32_MAX; continue; }
        if(kv_row_float(v, r, x)!=0) continue;
        kv_ivf_encode(f, x, D, c, cd);
        kv_block_clear(f, L->codes+(size_t)(j/32)*f->bb, j%32);
        kv_block_put(f, L->codes+(size_t)(j/32)*f->bb, j%32, cd, NULL); }
    kv_wipe(acc, sizeof acc); kv_wipe(x, sizeof x);
    return 0;
}

#define KV_FG_POOL 256
typedef struct { uint32_t *stamp, *via; Heap W; } KvFgScr;
typedef struct { KciVec *v; const uint8_t *gone; KvFgScr z[64]; int next; } KvFgJob;
static void kv_fg_run(void *a, size_t lo, size_t hi){   /* writes the lists of rows lo..hi-1 only, reads those and the leaving rows' (which nobody writes) */
    KvFgJob *j=a; KciVec *v=j->v; const uint8_t *gone=j->gone; KvFgScr *z=&j->z[__atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)];
    uint32_t *stamp=z->stamp, *via=z->via, t=0; Heap *W=&z->W;
    for(size_t r=lo;r<hi;r++){ const uint32_t i=(uint32_t)r; if(gone[i]) continue;
        for(int l=0;l<=v->level[i];l++){
            uint32_t *lk=g_links(v,i,l); int hit=0;
            for(uint32_t e=1;e<=lk[0] && !hit;e++) hit=gone[lk[e]];
            if(!hit) continue;
            const int8_t *x=vrow(v,i); const int Mx = l==0 ? v->M0 : v->M;
            uint32_t nv=0; W->n=0; t++; stamp[i]=t;
            for(uint32_t e=1;e<=lk[0];e++){ uint32_t c=lk[e]; if(stamp[c]==t) continue; stamp[c]=t;
                if(gone[c]){ if(nv<KV_FG_POOL) via[nv++]=c; } else hp_push(W, vdist(v,x,vrow(v,c)), c); }
            for(uint32_t h=0;h<nv && W->n<KV_FG_POOL;h++){ const uint32_t *gk=g_links(v,via[h],l);
                for(uint32_t e=1;e<=gk[0];e++){ uint32_t c=gk[e]; if(stamp[c]==t) continue; stamp[c]=t;
                    if(gone[c]){ if(nv<KV_FG_POOL) via[nv++]=c; } else hp_push(W, vdist(v,x,vrow(v,c)), c); } }
            uint32_t sel[512]; int ns = W->n ? select_neighbors(v, x, W, Mx, sel) : 0;
            publish(lk, sel, ns);
            for(int e=ns+1;e<=Mx;e++) lk[e]=0;      /* a shorter list leaves no old row number behind it */
        } }
}
static int kv_forget_links(KciVec *v, const uint8_t *gone, uint32_t ngone){
    const uint32_t n=v->count; int ok=1, T = ngone<256 || n<20000 ? 1 : default_threads(0); if(T>64) T=64;
    KvFgJob *j=calloc(1, sizeof *j); if(!j) return -1;
    j->v=v; j->gone=gone;
    for(int t=0;t<T;t++){ KvFgScr *z=&j->z[t]; z->stamp=calloc(n, sizeof(uint32_t)); z->via=malloc(KV_FG_POOL*sizeof(uint32_t));
        hp_init(&z->W, KV_FG_POOL+512, 1); ok &= z->stamp && z->via && z->W.a; }
    if(ok) kv_par(n, T, kv_fg_run, j);
    for(int t=0;t<T;t++){ free(j->z[t].stamp); free(j->z[t].via); free(j->z[t].W.a); }
    free(j);
    if(!ok) return -1;
    if(gone[v->ep]){ uint32_t best=UINT32_MAX;
        for(uint32_t i=0;i<n;i++) if(!gone[i] && (best==UINT32_MAX || v->level[i]>v->level[best])) best=i;
        v->ep=best; v->maxlevel=v->level[best]; }
    return 0;
}

static int kv_sure_c_cmp(const void *a, const void *b){ const uint32_t x=((const KvSureC*)a)->row, y=((const KvSureC*)b)->row; return x<y ? -1 : x>y; }
static void kv_sure_moved(KciVec *v, const uint8_t *gone, const uint32_t *pos, uint32_t n, uint32_t m){
    struct KvSure *u=v->sure; struct KvSureS *x=v->sures;
    if((u && (u->n!=n || u->gs!=v->gs)) || (x && (x->n!=n || x->gs!=v->gs || m<4096u))){ kv_sure_drop(v); return; }
    for(uint32_t i=m;i<n;i++){ const uint32_t to=pos[i]; if(gone[i]) continue;      /* a row past the new end: it filled a hole */
        if(u) u->e[to]=u->e[i];
        if(x){ x->eh[to]=x->eh[i]; x->t[to]=x->t[i]; memcpy(x->h+(size_t)to*x->m, x->h+(size_t)i*x->m, (size_t)x->m); } }
    if(u){ uint32_t k=0;
        for(uint32_t i=0;i<u->nc;i++) if(!gone[u->cl[i].row]){ u->cl[k]=u->cl[i]; u->cl[k].row=pos[u->cl[i].row]; k++; }
        if(u->nc>k) kv_wipe(u->cl+k, sizeof(KvSureC)*(size_t)(u->nc-k));
        u->nc=k; if(k>1) qsort(u->cl, k, sizeof(KvSureC), kv_sure_c_cmp);       /* looked up by halving */
        kv_wipe(u->e+m, sizeof(float)*(size_t)(n-m)); u->n=m; }
    if(x){ kv_wipe(x->eh+m, sizeof(float)*(size_t)(n-m)); kv_wipe(x->t+m, sizeof(float)*(size_t)(n-m));
        kv_wipe(x->h+(size_t)m*x->m, (size_t)(n-m)*x->m); x->n=m; }
}

static int kv_drop_rows(KciVec *v, uint8_t *gone, uint32_t ngone){
    const uint32_t n=v->count, m=n-ngone; const size_t D=(size_t)v->dim; const int flat=KV_FLAT(v);
    if(!ngone) return 0;
    if(m==0){                                        /* nothing stays: an empty index, ready for add() */
        kv_ivf_free(v->ivf); v->ivf=NULL;
        graph_free(v); free(v->ipl); v->ipl=NULL; v->nipl=v->capipl=0;
        kv_vfree(v, v->vq, (size_t)v->cap*D); v->vq=NULL;
        if(v->vf){ if(!kv_is_mm(v, v->vf)) kv_wipe(v->vf, (size_t)v->cap*D*sizeof(float)); vf_free(v); }
        kv_wipe(v->vid, (size_t)v->cap*sizeof(uint64_t)); free(v->vid); v->vid=NULL;
        if(v->tw){ m64_free(&v->tw->con); v->tw->con_ok=0; }
        v->count=v->cap=0; v->building=1;
        return 0; }
    uint32_t *pos=malloc((size_t)n*sizeof(uint32_t)); uint8_t *aff = v->ivf ? calloc((size_t)v->ivf->nlist, 1) : NULL;
    if(!pos || (v->ivf && !aff) || (v->built && kv_forget_links(v, gone, ngone)!=0)){ free(pos); free(aff); return -1; }
    v->rowgen++; kv_ql_free(v->ql); v->ql=NULL; kv_vt_free(v->vt); v->vt=NULL; free(v->jg); v->jg=NULL;
    if(v->qg){ kv_qg_free(v->qg); v->qg=NULL; }
    for(uint32_t i=0;i<n;i++) pos[i]=i;
    const size_t vb = v->vh && v->vhn==n ? KV_VH_RB(v) : 0;
    uint32_t last=n;
    for(uint32_t i=0;i<m;i++){ if(!gone[i]) continue;
        do last--; while(gone[last]);                /* there is one: i < m leaves, so a row >= m stays */
        memcpy(v->vq+(size_t)i*D, v->vq+(size_t)last*D, D);
        if(v->vf) memcpy(v->vf+(size_t)i*D, v->vf+(size_t)last*D, D*sizeof(float));
        if(vb) memcpy((char*)v->vh+(size_t)i*vb, (char*)v->vh+(size_t)last*vb, vb);
        if(v->dead){ if(v->dead[i]) v->ndead--; v->dead[i]=v->dead[last]; v->dead[last]=0; }
        v->vid[i]=v->vid[last]; pos[last]=i;
        if(v->built){
            kv_wipe(v->lu[i], v->lu[i] ? (size_t)v->level[i]*(v->M+1)*sizeof(uint32_t) : 0); free(v->lu[i]);
            v->lu[i]=v->lu[last]; v->lu[last]=NULL; v->level[i]=v->level[last];
            memcpy(g_l0(v,i), g_l0(v,last), (size_t)(v->M0+1)*sizeof(uint32_t)); } }
    for(uint32_t i=m;i<n;i++){                       /* the tail: leaving rows that had no hole to fill, and moved ones */
        if(v->dead && v->dead[i]){ v->ndead--; v->dead[i]=0; }
        if(v->built){ kv_wipe(v->lu[i], v->lu[i] ? (size_t)v->level[i]*(v->M+1)*sizeof(uint32_t) : 0); free(v->lu[i]); v->lu[i]=NULL; v->level[i]=0; } }
    kv_wipe(v->vq+(size_t)m*D, (size_t)ngone*D);
    if(v->vf) kv_wipe(v->vf+(size_t)m*D, (size_t)ngone*D*sizeof(float));
    if(vb){ kv_wipe((char*)v->vh+(size_t)m*vb, (size_t)ngone*vb); }
    kv_wipe(v->vid+m, (size_t)ngone*sizeof(uint64_t));
    if(v->built){
        kv_wipe(g_l0(v,m), (size_t)ngone*(v->M0+1)*sizeof(uint32_t));
        for(uint32_t i=0;i<m;i++) for(int l=0;l<=v->level[i];l++){ uint32_t *lk=g_links(v,i,l);
            for(uint32_t e=1;e<=lk[0];e++) lk[e]=pos[lk[e]]; }
        v->ep=pos[v->ep]; v->gN=m; }
    if(v->ivf){ struct KvIvf *f=v->ivf;
        for(int c=0;c<f->nlist;c++){ KvList *L=&f->lists[c];
            for(uint32_t j=0;j<L->n;j++){ uint32_t r=L->ids[j];
                if(r==UINT32_MAX || r>=n) continue;
                if(gone[r]){ L->ids[j]=UINT32_MAX; kv_block_clear(f, L->codes+(size_t)(j/32)*f->bb, j%32); aff[c]=1; }
                else L->ids[j]=pos[r]; } } }
    kv_sure_moved(v, gone, pos, n, m);
    free(pos);
    v->count=m; if(flat) v->flatn=m;
    /* kv_vh_free wipes and unmaps vhn rows: the buffer stays as long as it was made */
    if(vb){ void *nh=kv_valloc(v, (size_t)m*vb); if(nh){ memcpy(nh, v->vh, (size_t)m*vb); kv_vfree(v, v->vh, (size_t)n*vb); v->vh=nh; v->vhn=m; } else kv_vh_free(v); }
    if(v->tw){ m64_free(&v->tw->con); v->tw->con_ok=0; }
    int rc = v->hval ? h_rebuild(v, v->hbits) : 0;
    kv_ipl_make(v);
    if(v->ivf){ struct KvIvf *f=v->ivf;
        for(int c=0;c<f->nlist;c++) if(aff[c]){ kv_ivf_recenter(v, c); kv_list_squeeze(f, &f->lists[c]); }
        f->nmax=0; for(int c=0;c<f->nlist;c++) if(f->lists[c].n>f->nmax) f->nmax=f->lists[c].n;
        kv_wipe(f->c8, (size_t)(f->nlistp/16)*f->D4*64); free(f->c8); free(f->c8sum); f->c8=NULL; f->c8sum=NULL;
        if(kv_ivf_derive(f, v->dim)!=0 || kv_ivf_far(v, f)!=0) rc=-1; }
    free(aff);
    if(v->built) v->unreached=repair_reach(v);       /* every row that stays must be findable */
    return rc;
}

int kci_vec_forget_many(KciVec *v, const uint64_t *ids, size_t nids){
    if(!v || KV_RO(v) || (nids && !ids)) return -1;
    if(v->vf_mmap) return -2;
    if(v->ivf && (v->ivf->lr || (!v->vf && !v->ffn))) return -2;
    KvM64 want; memset(&want, 0, sizeof want);
    uint32_t removed=0, ngone=0; uint8_t *gone=calloc(v->count ? v->count : 1, 1);
    if(!gone) return -1;
    for(size_t j=0;j<nids;j++) if(m64_put(&want, ids[j], 1)!=0){ m64_free(&want); free(gone); return -1; }
    if(v->tw) for(size_t j=0;j<nids;j++){
        if(kv_tw_drop(v, ids[j])){ removed++; continue; }
        uint32_t ix=h_get(v, ids[j]);
        if(ix!=KV_HEMPTY && ix<v->count && v->vid[ix]==ids[j] && !(v->dead && v->dead[ix]) && kv_tw_promote(v, ids[j], ix)) removed++; }
    if(nids) for(uint32_t i=0;i<v->count;i++) if(m64_get(&want, v->vid[i], NULL)){ gone[i]=1; ngone++; }
    m64_free(&want);
    int rc=kv_drop_rows(v, gone, ngone);
    free(gone);
    return rc!=0 ? -1 : (int)(removed+ngone);
}
int kci_vec_forget(KciVec *v, uint64_t id){ return kci_vec_forget_many(v, &id, 1); }

/* Rebuild the graph over only the live (non-tombstoned) vectors, reclaiming
 * tombstoned slots. Returns the new live count. Requires retained floats. */
uint32_t kci_vec_compact(KciVec *v){
    if(v){ v->rowgen++; kv_ql_free(v->ql); v->ql=NULL; kv_vt_free(v->vt); v->vt=NULL; free(v->jg); v->jg=NULL; }
    if(!v || (!v->built && !v->ivf && !KV_FLAT(v))) return 0;
    if(KV_RO(v)) return v->count;
    if(v->ndead==0) return v->count;
    if(!v->keepf || !v->vf) return v->count;      /* cannot rebuild without floats */
    uint32_t live=0; for(uint32_t i=0;i<v->count;i++) if(!v->dead[i]) live++;
    if(live==0){ uint8_t *all=malloc(v->count); if(!all) return 0; memset(all, 1, v->count); kv_drop_rows(v, all, v->count); free(all); return 0; }
    if(KV_FLAT(v)){ uint8_t *g=malloc(v->count); if(g){ memcpy(g, v->dead, v->count); kv_drop_rows(v, g, v->count-live); free(g); } return v->count; }
    float    *nf = malloc((size_t)live*v->dim*sizeof(float));
    uint64_t *nid= malloc((size_t)live*sizeof(uint64_t));
    if(!nf||!nid){ free(nf); free(nid); return v->count; }
    uint32_t j=0;
    for(uint32_t i=0;i<v->count;i++) if(!v->dead[i]){
        memcpy(nf+(size_t)j*v->dim, v->vf+(size_t)i*v->dim, (size_t)v->dim*sizeof(float));
        nid[j]=v->vid[i]; j++; }
    int had_graph=v->built, nl=v->ivf? v->ivf->nlist : 0, ssm=v->sures ? v->sures->m : 0;
    kv_ivf_free(v->ivf); v->ivf=NULL;
    graph_free(v);                                 /* frees level/l0/lu/lock/dead/hash */
    v->built=0; v->gcap=0;
    kv_vfree(v, v->vq, (size_t)v->cap*v->dim); v->vq=NULL;
    if(v->vf && !v->vf_mmap){ kv_vfree(v, v->vf, (size_t)v->cap*v->dim*sizeof(float)); v->vf=NULL; }
    vf_free(v); free(v->vid); v->vid=NULL;
    v->count=0; v->cap=0; v->building=1;
    if(kci_vec_reserve(v, live)!=0){ free(nf); free(nid); return 0; }
    for(uint32_t i=0;i<live;i++){
        if(v->l2) memcpy(v->vf+(size_t)i*v->dim, nf+(size_t)i*v->dim, (size_t)v->dim*sizeof(float));
        else store_float_norm(v,i,nf+(size_t)i*v->dim);
        v->vid[i]=nid[i]; }
    v->count=live;
    kv_wipe(nf, (size_t)live*v->dim*sizeof(float)); free(nf); free(nid);
    if(v->tw){ m64_free(&v->tw->con); v->tw->con_ok=0; }
    double secs;
    if(had_graph) kci_vec_build(v, 0, &secs);
    if(nl) kci_vec_build_ivf(v, nl, 0);
    if(ssm) (void)kv_exact_short_(v, ssm, 0, 0.0f, NULL);
    return v->count + (v->tw ? (uint32_t)v->tw->ntw : 0);
}

#define CC_ROT(x,n) (((x)<<(n))|((x)>>(32-(n))))
static void cc20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]){
    static const uint32_t C[4]={0x61707865,0x3320646e,0x79622d32,0x6b206574};
    uint32_t s[16],x[16];
    s[0]=C[0];s[1]=C[1];s[2]=C[2];s[3]=C[3];
    for(int i=0;i<8;i++) s[4+i]=(uint32_t)key[i*4]|(uint32_t)key[i*4+1]<<8|(uint32_t)key[i*4+2]<<16|(uint32_t)key[i*4+3]<<24;
    s[12]=counter;
    for(int i=0;i<3;i++) s[13+i]=(uint32_t)nonce[i*4]|(uint32_t)nonce[i*4+1]<<8|(uint32_t)nonce[i*4+2]<<16|(uint32_t)nonce[i*4+3]<<24;
    memcpy(x,s,sizeof x);
    for(int r=0;r<10;r++){
        #define QR(a,b,c,d) x[a]+=x[b];x[d]^=x[a];x[d]=CC_ROT(x[d],16); x[c]+=x[d];x[b]^=x[c];x[b]=CC_ROT(x[b],12); x[a]+=x[b];x[d]^=x[a];x[d]=CC_ROT(x[d],8); x[c]+=x[d];x[b]^=x[c];x[b]=CC_ROT(x[b],7);
        QR(0,4,8,12);QR(1,5,9,13);QR(2,6,10,14);QR(3,7,11,15);
        QR(0,5,10,15);QR(1,6,11,12);QR(2,7,8,13);QR(3,4,9,14);
        #undef QR
    }
    for(int i=0;i<16;i++){ uint32_t v=x[i]+s[i]; out[i*4]=v;out[i*4+1]=v>>8;out[i*4+2]=v>>16;out[i*4+3]=v>>24; }
}
/* XOR ChaCha20 keystream over buf. `chunk_id` becomes the nonce so each snapshot
 * chunk has a unique keystream; the block counter runs within the chunk. */
static void cc20_crypt(uint8_t *buf, uint32_t len, const uint8_t key[32], uint32_t chunk_id){
    uint8_t nonce[12]={0}; nonce[0]=(uint8_t)chunk_id; nonce[1]=(uint8_t)(chunk_id>>8);
    nonce[2]=(uint8_t)(chunk_id>>16); nonce[3]=(uint8_t)(chunk_id>>24);
    uint8_t ks[64]; uint32_t ctr=0, done=0;
    while(done<len){ cc20_block(key,ctr++,nonce,ks);
        uint32_t c=len-done<64?len-done:64;
        for(uint32_t i=0;i<c;i++) buf[done+i]^=ks[i];
        done+=c; }
}
/* derive a 32-byte key from an arbitrary caller key (PBKDF2-HMAC-SHA256, below). */
#include "kci_crypt.h"

#define KV_ENC_CHUNK (256u*1024*1024)
typedef struct { int kind; const uint8_t *cc; KvAes aes; KvCmac mac; uint32_t chunk; } KvIO;
static int kv_wraw(FILE *f, const void *p, size_t n, KvIO *io){   /* header bytes: written as is, MAC'd */
    if(io->kind==2) kv_cmac_update(&io->mac,p,n);
    return fwrite(p,1,n,f)==n ? 0 : -1;
}
static int enc_fwrite(FILE *f, const void *src, size_t n, KvIO *io){
    if(n==0) return 0;
    if(io->kind==0) return fwrite(src,1,n,f)==n ? 0 : -1;
    uint8_t *tmp=malloc(n<KV_ENC_CHUNK?n:KV_ENC_CHUNK); if(!tmp) return -1;
    const uint8_t *p=src; size_t off=0; int ok=1;
    while(off<n){ size_t c=n-off<KV_ENC_CHUNK?n-off:KV_ENC_CHUNK;
        memcpy(tmp,p+off,c); kv_ctr(&io->aes,io->chunk++,tmp,c); kv_cmac_update(&io->mac,tmp,c);
        if(fwrite(tmp,1,c,f)!=c){ ok=0; break; } off+=c; }
    free(tmp); return ok?0:-1;
}
static int enc_fread(FILE *f, void *dst, size_t n, KvIO *io){
    if(n==0) return 0;
    if(fread(dst,1,n,f)!=n) return -1;
    if(io->kind==0) return 0;
    uint8_t *p=dst; size_t off=0;
    while(off<n){ size_t c=n-off<KV_ENC_CHUNK?n-off:KV_ENC_CHUNK;
        if(io->kind==1) cc20_crypt(p+off,(uint32_t)c,io->cc,io->chunk++);
        else kv_ctr(&io->aes,io->chunk++,p+off,c);
        off+=c; }
    return 0;
}
#ifdef _WIN32
#define kv_fseek _fseeki64
#define kv_ftell _ftelli64
#else
#define kv_fseek fseeko
#define kv_ftell ftello
#endif
/* the file's contents on the disk before it replaces the old one (F_FULLFSYNC on macOS, where fsync only reaches
 * the drive's cache); on POSIX the folder is synced after the rename. A failed sync fails the save. */
static int kv_sync_file(FILE *f){
    if(fflush(f)!=0) return -1;
    int fd=fileno(f); if(fd<0) return -1;
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    if(fcntl(fd, F_FULLFSYNC)==0) return 0;   /* some file systems refuse it: fall back to fsync */
#endif
    return fsync(fd)==0 ? 0 : -1;
}
#ifdef _WIN32
static int kv_replace_file(const char *from, const char *to){
    wchar_t *wf = kv_wname(from), *wt = kv_wname(to);
    int r = (wf && wt && MoveFileExW(wf, wt, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) ? 0 : -1;
    free(wf); free(wt); return r;
}
#else
static int kv_replace_file(const char *from, const char *to){
    if(rename(from, to)!=0) return -1;
    const char *sl=strrchr(to, '/');
    char dir[4096];
    if(!sl){ dir[0]='.'; dir[1]=0; }
    else if(sl==to){ dir[0]='/'; dir[1]=0; }
    else { size_t n=(size_t)(sl-to); if(n>=sizeof dir) return 0; memcpy(dir, to, n); dir[n]=0; }
    int fd=open(dir, O_RDONLY);
    if(fd>=0){ (void)fsync(fd); close(fd); }   /* the rename is done; a folder that cannot be synced does not undo it */
    return 0;
}
#endif
static int kv_verify_file(FILE *f, KvCmac *m){
    int64_t here=(int64_t)kv_ftell(f);
    if(here<0 || kv_fseek(f,0,SEEK_END)!=0) return -1;
    int64_t size=(int64_t)kv_ftell(f);
    if(size<16+8+32 || kv_fseek(f,0,SEEK_SET)!=0) return -1;
    uint8_t *buf=malloc(1u<<20); if(!buf) return -1;
    int64_t left=size-16; int ok=1;
    while(left>0){ size_t c=left<(1<<20)?(size_t)left:(1u<<20);
        if(fread(buf,1,c,f)!=c){ ok=0; break; }
        kv_cmac_update(m,buf,c); left-=(int64_t)c; }
    uint8_t want[16], tag[16];
    if(ok && fread(want,1,16,f)!=16) ok=0;
    free(buf);
    if(!ok) return -1;
    kv_cmac_final(m,tag);
    uint8_t d=0; for(int i=0;i<16;i++) d|=(uint8_t)(tag[i]^want[i]);   /* constant time */
    if(kv_fseek(f,here,SEEK_SET)!=0) return -1;
    return d==0 ? 0 : -1;
}

#define KCIVEC_MAGIC  "KCIVEC04"   /* 04: signed int8 + global scale gs + tombstone bitmap */
#define KCIVEC_MAGIC5 "KCIVEC05"   /* 05: same layout, AES-256-CTR + CMAC */
#define KCIVEC_MAGIC6 "KCIVEC06"   /* 06: L2, plaintext */
#define KCIVEC_MAGIC7 "KCIVEC07"   /* 07: L2, AES-256-CTR + CMAC */
#define KCIVEC_MAGIC8 "KCIVEC08"   /* 08: inner product, plaintext */
#define KCIVEC_MAGIC9 "KCIVEC09"   /* 09: inner product, AES-256-CTR + CMAC */
#define KCIVEC_MAGICA "KCIVEC0A"   /* 0A: L2 minus the mean, plaintext */
#define KCIVEC_MAGICB "KCIVEC0B"   /* 0B: L2 minus the mean, AES-256-CTR + CMAC */
#define KCIVEC_KEYCHK "KCIVEC-KEYCHECK!"   /* 16 bytes, encrypted as a key probe */
#define KV_FLAG_ENC   1u
#define KV_FLAG_GRAPH 2u
#define KV_FLAG_FLOAT 4u
#define KV_FLAG_IVF   8u
#define KV_FLAG_FLOAT_EXT 16u
#define KV_FLAG_QG 64u
#define KV_QG_SEC 0x4751564Bu      /* 'KVQG' */
#define KV_TW_SEC 0x5754564Bu
#define KV_FLAG_RAWKEY 32u
#define KV_FLAG_SS 128u
#define KV_SS_SEC 0x5353564Bu      /* 'KVSS' */
#define KV_KC_TWEAK   0xFFFFFFFEu           /* keycheck CTR nonce (≠ payload chunks) */
#define KV_LABEL_ENC  "KCIVEC05 encryption key"
#define KV_LABEL_MAC  "KCIVEC05 mac key"

int kci_vec_save(KciVec *v, const char *path, const uint8_t *key, int keylen){
    return kci_vec_save_ex(v, path, key, keylen, 0);
}
int kci_vec_save_ex(KciVec *v, const char *path, const uint8_t *key, int keylen, int sflags){
    if(!v || kv_l2_fin(v)!=0 || (v->so && (!v->vh || !v->qg || v->vf || v->dedup || v->tw))) return -1;
    int nofloat = (sflags & KCI_VEC_SAVE_NO_FLOAT) && v->vf && !v->vf_mmap;
    int rawkey = (sflags & KCI_VEC_SAVE_RAW_KEY) != 0;
    const int wfl = KV_FLAT(v);
    if(wfl && (nofloat || !v->vf || !v->dead || v->dedup)) return -1;
    if(rawkey && (!key || keylen != 32)) return -1;
    KvIO io; memset(&io,0,sizeof io);
    uint8_t salt[16];
    if(key && keylen>0){
        uint8_t mk[32], ek[32], ak[32];
        if(kv_randbytes(salt,16)!=0) return -1;
        if(rawkey) hmac_sha256(key,32,salt,16,mk);
        else kdf_derive(key,keylen,salt,16,mk);
        kv_subkey(mk,KV_LABEL_ENC,ek); kv_subkey(mk,KV_LABEL_MAC,ak);
        kv_aes_init(&io.aes,ek); kv_cmac_init(&io.mac,ak); io.kind=2;
        memset(mk,0,32); memset(ek,0,32); memset(ak,0,32);
    }
    /* atomic save: write to <path>.tmp then rename, so a crash mid-save never
     * corrupts an existing good snapshot. */
    char tmp[1100];
    if(snprintf(tmp,sizeof(tmp),"%s.tmp",path) >= (int)sizeof(tmp)) return -1;
    FILE *f=kv_fopen(tmp,"wb");
    if(!f) return -1;
    const int wqg = v->built && v->qg && v->qg->n==v->count && v->count>0, wvh = v->built && v->vh && v->vhn==v->count && v->count>0;
    const int wtw = v->dedup || (v->tw && v->tw->ntw);
    const int wss = v->sures && KV_ROWS_OK(v) && v->vf && !nofloat && v->sures->n==v->count && v->sures->gs==v->gs && v->count>=4096u;
    uint32_t flags = (io.kind?KV_FLAG_ENC:0) | (v->built?KV_FLAG_GRAPH:0) | (v->vf && !nofloat?KV_FLAG_FLOAT:0) | (v->ivf?KV_FLAG_IVF:0)
                   | (nofloat?KV_FLAG_FLOAT_EXT:0) | (rawkey && io.kind?KV_FLAG_RAWKEY:0) | (wqg || wvh ? KV_FLAG_QG : 0) | (wss ? KV_FLAG_SS : 0);
    if(v->l2==2 && v->ipcut>0 && v->ipcut<256 && v->built) flags |= (uint32_t)v->ipcut<<8;
    uint32_t hdr[8] = { flags | ((uint32_t)(v->def_ef>0 && v->def_ef<32768 ? v->def_ef | (v->def_rr ? 0x8000 : 0) : 0) << 16), (uint32_t)v->dim, (uint32_t)v->M, (uint32_t)v->efc,
                        v->count, v->built?(uint32_t)v->maxlevel:0, v->ep, 0 };
    memcpy(&hdr[7], &v->gs, sizeof(float));            /* global SQ scale */
    int ok=1;
    { char m8[8]; memcpy(m8, v->l2==2 ? (io.kind?KCIVEC_MAGIC9:KCIVEC_MAGIC8) : KV_L2C(v) ? (io.kind?KCIVEC_MAGICB:KCIVEC_MAGICA) : v->l2 ? (io.kind?KCIVEC_MAGIC7:KCIVEC_MAGIC6) : (io.kind?KCIVEC_MAGIC5:KCIVEC_MAGIC), 8);
      if(wtw){ m8[4]='T'; m8[5]='W'; }
      if(v->so){ m8[4]='S'; m8[5]='O'; }
      if(wfl){ m8[4]='F'; m8[5]='L'; }
      ok &= kv_wraw(f, m8, 8, &io)==0; }
    ok &= kv_wraw(f, hdr, sizeof(hdr), &io)==0;
    if(v->l2){ uint32_t lh[6]={ (uint32_t)v->udim }; float p5[5]={ v->l2s, v->l2lam, v->l2ab, v->l2M2, v->l2me };
        memcpy(&lh[1], p5, sizeof p5);
        ok &= kv_wraw(f, lh, sizeof lh, &io)==0; }
    if(io.kind) ok &= kv_wraw(f, salt, 16, &io)==0;   /* PBKDF2 salt (plaintext, not secret) */
    { uint8_t kc[16]; memcpy(kc,KCIVEC_KEYCHK,16);    /* key-check probe */
      if(io.kind) kv_ctr(&io.aes,KV_KC_TWEAK,kc,16);
      ok &= kv_wraw(f, kc, 16, &io)==0; }
    if(KV_HASMEAN(v)) ok &= enc_fwrite(f, v->ipm, (size_t)v->udim*sizeof(float), &io)==0;
    if(KV_L2C(v)){ float c4[4]={ v->clr, v->cllam, v->clab, v->clM2 }; ok &= enc_fwrite(f, c4, sizeof c4, &io)==0; }
    ok &= enc_fwrite(f, v->vid, (size_t)v->count*sizeof(uint64_t), &io)==0;
    if(!v->so) ok &= enc_fwrite(f, v->vq,  (size_t)v->count*v->dim, &io)==0;
    if(v->vf && !nofloat) ok &= enc_fwrite(f, v->vf, (size_t)v->count*v->dim*sizeof(float), &io)==0;
    if(wfl) ok &= enc_fwrite(f, v->dead, v->count, &io)==0;
    if(v->built){
        ok &= enc_fwrite(f, v->level, v->count, &io)==0;
        if(!v->so) ok &= enc_fwrite(f, v->l0, (size_t)v->count*(v->M0+1)*sizeof(uint32_t), &io)==0;
        for(uint32_t i=0;i<v->count && ok;i++){ int lvl=v->level[i];
            if(lvl>0) ok &= enc_fwrite(f, v->lu[i], (size_t)lvl*(v->M+1)*sizeof(uint32_t), &io)==0; }
        ok &= enc_fwrite(f, v->dead, v->count, &io)==0;   /* tombstone bitmap */
    }
    if(v->ivf){                                     /* lists: centroids, codewords, per list n + blocks */
        struct KvIvf *iv=v->ivf;
        uint32_t tc = fabsf(iv->avqt-(float)KV_IVF_T)<1e-6f ? 0u : (uint32_t)lrintf(iv->avqt*64.0f);
        uint32_t ih[4]={ (uint32_t)iv->nlist, (uint32_t)iv->M, (uint32_t)lrintf(iv->soar*1000.0f),
                         (uint32_t)iv->d1 | ((uint32_t)iv->lr<<16) | ((uint32_t)(iv->dp==1)<<25) | (tc<<26) };
        ok &= enc_fwrite(f, ih, sizeof ih, &io)==0;
        ok &= enc_fwrite(f, iv->cent, (size_t)iv->nlist*v->dim*sizeof(float), &io)==0;
        ok &= enc_fwrite(f, iv->pq, (size_t)iv->M*32*sizeof(float), &io)==0;
        if(iv->d1) ok &= enc_fwrite(f, iv->R, (size_t)v->dim*iv->d1*sizeof(float), &io)==0;
        for(int c=0;c<iv->nlist && ok;c++){ KvList *L=&iv->lists[c]; uint32_t nb=(L->n+31)/32;
            ok &= enc_fwrite(f, &L->n, 4, &io)==0;
            ok &= enc_fwrite(f, L->codes, (size_t)nb*iv->bb, &io)==0;
            ok &= enc_fwrite(f, L->ids, (size_t)nb*32*sizeof(uint32_t), &io)==0;
            if(iv->lr){ ok &= enc_fwrite(f, L->U, (size_t)(iv->lr/16)*iv->LD4*64, &io)==0;     /* the list's basis, sums, scales */
                ok &= enc_fwrite(f, L->usum, (size_t)iv->lr*sizeof(int32_t), &io)==0;
                float sc2[2]={L->uscale,L->cscale}; ok &= enc_fwrite(f, sc2, sizeof sc2, &io)==0; } }
        if(!v->built) ok &= enc_fwrite(f, v->dead, v->count, &io)==0;   /* no graph: tombstones here */
    }
    if(wqg || wvh){
        const struct KvQg *g = wqg ? v->qg : NULL;
        uint32_t qh[12]={ KV_QG_SEC, (g ? 1u : 0u) | (g && g->P8 ? 2u : 0u) | (g && g->R8 && g->r8inv ? 4u : 0u) | (wvh ? (v->sh ? 64u : v->vhb ? 16u : 8u) : 0u) | (g && g->pst ? 32u : 0u),
                          g ? (uint32_t)g->M : 0, g ? (uint32_t)g->dp : 0, g ? (uint32_t)g->nblk : 0, g ? (uint32_t)g->nfull : 0,
                          g ? (uint32_t)g->half : 0, g ? (uint32_t)g->cd : 0, g ? (uint32_t)g->gd : 0, g ? (uint32_t)g->res : 0, wvh && v->sh ? (uint32_t)v->sh->low : 0, 0 };
        uint64_t q8[2]={ g ? (uint64_t)g->stride : 0, g ? (uint64_t)g->hdr : 0 }; double qe = g ? g->eta : 0; float qp = g ? g->ps : 0;
        ok &= enc_fwrite(f, qh, sizeof qh, &io)==0 && enc_fwrite(f, q8, sizeof q8, &io)==0 && enc_fwrite(f, &qe, sizeof qe, &io)==0 && enc_fwrite(f, &qp, sizeof qp, &io)==0;
        if(g){ const size_t n=v->count, D=(size_t)v->dim;
            ok &= enc_fwrite(f, g->blocks, n*g->stride, &io)==0;
            ok &= enc_fwrite(f, g->pq, (size_t)(g->M+1)*32*sizeof(float), &io)==0;
            if(g->cd){ if(g->R8 && g->r8inv){ ok &= enc_fwrite(f, g->R8, D*(size_t)g->cd, &io)==0; ok &= enc_fwrite(f, g->r8inv, (size_t)g->cd*sizeof(float), &io)==0; }
                       else ok &= enc_fwrite(f, g->R, D*(size_t)g->cd*sizeof(float), &io)==0;
                       if(g->P8) ok &= enc_fwrite(f, g->P8, n*(size_t)g->cd, &io)==0;
                       if(g->pst) ok &= enc_fwrite(f, g->pst, (size_t)g->cd*sizeof(float), &io)==0; } }
        if(wvh && v->vhb) ok &= enc_fwrite(f, v->vhb, 2*(size_t)v->dim*sizeof(float), &io)==0;
        if(wvh && v->sh){ const struct KvSh *h=v->sh; const size_t D=(size_t)h->D, r=(size_t)(h->D-h->cd);
            ok &= enc_fwrite(f, h->R16, (size_t)h->cd*D*sizeof(int16_t), &io)==0 && enc_fwrite(f, h->R8, r*D, &io)==0 && enc_fwrite(f, h->ri, r*sizeof(float), &io)==0; }
        if(wvh) ok &= enc_fwrite(f, v->vh, (size_t)v->count*KV_VH_RB(v), &io)==0;
    }
    if(wtw){                                        /* 'KVTW', 0, groups, ids; then per group: the row's id, n, the n ids */
        const struct KvTw *w=v->tw; uint64_t ng=w ? w->rep.n : 0, nt=w ? w->ntw : 0;
        uint32_t th[2]={ KV_TW_SEC, 0 }; uint64_t t8[2]={ ng, nt };
        ok &= enc_fwrite(f, th, sizeof th, &io)==0 && enc_fwrite(f, t8, sizeof t8, &io)==0;
        if(w && ng){ uint32_t sz=1u<<w->rep.bits;
            for(uint32_t s=0;s<sz && ok;s++) if(w->rep.st[s]==1){ uint64_t g=w->rep.val[s], rp=w->rep.k[s]; uint32_t n=w->n[g];
                ok &= enc_fwrite(f, &rp, 8, &io)==0 && enc_fwrite(f, &n, 4, &io)==0 && enc_fwrite(f, w->ids[g], (size_t)n*8, &io)==0; } }
    }
    if(wss){ const struct KvSureS *x=v->sures; const size_t n=v->count, D=(size_t)v->dim, m=(size_t)x->m;
        uint32_t s4[4]={ KV_SS_SEC, (uint32_t)x->m, x->n, 0 }; float sf[4]={ x->gs, x->g2, x->hhat, 0 };
        ok &= enc_fwrite(f, s4, sizeof s4, &io)==0 && enc_fwrite(f, sf, sizeof sf, &io)==0
           && enc_fwrite(f, x->mu, D*sizeof(float), &io)==0 && enc_fwrite(f, x->B, m*D*sizeof(float), &io)==0
           && enc_fwrite(f, x->eh, n*sizeof(float), &io)==0 && enc_fwrite(f, x->t, n*sizeof(float), &io)==0
           && enc_fwrite(f, x->h, n*m, &io)==0;
    }
    if(io.kind){ uint8_t tag[16]; kv_cmac_final(&io.mac,tag); ok &= fwrite(tag,16,1,f)==1; }
    memset(&io,0,sizeof io);
    if(kv_sync_file(f)!=0) ok=0;
    fclose(f);
    if(ok && kv_replace_file(tmp, path)==0) return 0;   /* atomic publish */
    kv_remove(tmp);                            /* failed: leave existing snapshot intact */
    return -1;
}

static KciVec *kv_load(FILE *f, const uint8_t *key, int keylen, KvIO *io, int lflags){
    char magic[8]; uint32_t hdr[8];
    if(fread(magic,8,1,f)!=1) return NULL;
    int twf = magic[4]=='T' && magic[5]=='W';
    const int sof = magic[4]=='S' && magic[5]=='O';
    const int flf = magic[4]=='F' && magic[5]=='L';
    if(twf || sof || flf){ magic[4]='E'; magic[5]='C'; }
    int l2 = memcmp(magic,KCIVEC_MAGIC6,8)==0 || memcmp(magic,KCIVEC_MAGIC7,8)==0;
    if(memcmp(magic,KCIVEC_MAGIC8,8)==0 || memcmp(magic,KCIVEC_MAGIC9,8)==0) l2=2;
    const int l2c = memcmp(magic,KCIVEC_MAGICA,8)==0 || memcmp(magic,KCIVEC_MAGICB,8)==0;
    if(l2c) l2=1;
#ifdef KCI_VEC_NO_L2
    if(l2) return NULL;
#endif
    int v5 = memcmp(magic,KCIVEC_MAGIC5,8)==0 || memcmp(magic,KCIVEC_MAGIC7,8)==0 || memcmp(magic,KCIVEC_MAGIC9,8)==0 || memcmp(magic,KCIVEC_MAGICB,8)==0;
    if(!v5 && !l2 && memcmp(magic,KCIVEC_MAGIC,8)!=0) return NULL;
    if(fread(hdr,sizeof(hdr),1,f)!=1) return NULL;
    if((lflags & KCI_VEC_LOAD_AUTH_ONLY) && !(v5 && (hdr[0] & KV_FLAG_ENC))) return NULL;
    uint32_t flags=hdr[0]; int dim=hdr[1], M=hdr[2], efc=hdr[3];
    uint32_t count=hdr[4], ml=hdr[5], ep=hdr[6];
    float gs; memcpy(&gs,&hdr[7],sizeof(float));
    if(dim<=0 || dim>(1<<16) || M<2 || M>4096 || count>(1u<<30)) return NULL;
    { struct stat st; if(fstat(fileno(f),&st)==0 && S_ISREG(st.st_mode) && (uint64_t)count*((sof ? 0 : (uint64_t)dim)+8) > (uint64_t)st.st_size) return NULL; }
    if(sof && (flags & (KV_FLAG_GRAPH|KV_FLAG_QG|KV_FLAG_FLOAT|KV_FLAG_IVF|KV_FLAG_FLOAT_EXT|KV_FLAG_SS))!=(KV_FLAG_GRAPH|KV_FLAG_QG)) return NULL;
    if(flf && ((flags & (KV_FLAG_GRAPH|KV_FLAG_QG|KV_FLAG_FLOAT|KV_FLAG_IVF|KV_FLAG_FLOAT_EXT))!=KV_FLAG_FLOAT || !isfinite(gs) || !(gs>0) || count==0)) return NULL;
    int udim=0; float p5[5]={0};
    if(l2){ uint32_t lh[6];
        if(fread(lh,sizeof lh,1,f)!=1) return NULL;
        udim=(int)lh[0]; memcpy(p5,&lh[1],sizeof p5);
        for(int i=0;i<5;i++) if(!isfinite(p5[i])) return NULL;
        if(udim<=0 || udim+(l2==2?1:2)!=dim || !(p5[0]>0) || !(p5[1]>0) || !(p5[3]>=1.0f) || !(p5[4]>0)) return NULL;
        if(!v5 && (flags & KV_FLAG_ENC)) return NULL; }      /* 06 is plaintext, never ChaCha20 */
    uint8_t mk[32];
    if(flags & KV_FLAG_ENC){
        if(!key || keylen<=0){ fprintf(stderr,"kci_vec_load: snapshot is encrypted, key required\n"); return NULL; }
        uint8_t salt[16];
        if(fread(salt,16,1,f)!=1) return NULL;       /* PBKDF2 salt */
        int raw_file = (flags & KV_FLAG_RAWKEY) != 0, raw_call = (lflags & KCI_VEC_LOAD_RAW_KEY) != 0;
        if(raw_file != raw_call || (raw_call && keylen != 32)){ fprintf(stderr,"kci_vec_load: key kind does not match the file\n"); return NULL; }
        if(raw_file) hmac_sha256(key,32,salt,16,mk); else kdf_derive(key,keylen,salt,16,mk);
        if(v5){ uint8_t ek[32], ak[32];
            kv_subkey(mk,KV_LABEL_ENC,ek); kv_subkey(mk,KV_LABEL_MAC,ak);
            kv_aes_init(&io->aes,ek); kv_cmac_init(&io->mac,ak); io->kind=2;
            memset(ek,0,32); memset(ak,0,32); }
        else { io->cc=mk; io->kind=1; }              /* KCIVEC04: ChaCha20 keyed by the master */
    } else if(v5) return NULL;                       /* 05 is always encrypted */
    uint8_t kc[16];
    if(fread(kc,16,1,f)!=1) return NULL;
    if(io->kind){
        if(io->kind==1) cc20_crypt(kc,16,mk,KV_KC_TWEAK); else kv_ctr(&io->aes,KV_KC_TWEAK,kc,16);
        if(memcmp(kc,KCIVEC_KEYCHK,16)!=0){ fprintf(stderr,"kci_vec_load: wrong key\n"); return NULL; }
    }
    if(io->kind==2 && kv_verify_file(f,&io->mac)!=0){
        fprintf(stderr,"kci_vec_load: snapshot failed authentication (damaged or altered)\n"); return NULL; }
    KciVec *v=kci_vec_new(dim,M,efc);
    if(!v) return NULL;
    if(l2){ v->l2=l2; v->udim=udim; v->l2s=p5[0]; v->l2lam=p5[1]; v->l2ab=p5[2]; v->l2M2=p5[3]; v->l2me=p5[4]; v->l2fin=1; }
    v->building=0;                                  /* loaded: no training vf */
    if(kci_vec_reserve(v,count)!=0){ kci_vec_free(v); return NULL; }
    int ok=1;
    if(l2==2 || l2c){ v->ipm=malloc((size_t)udim*sizeof(float));
        ok &= v->ipm && enc_fread(f, v->ipm, (size_t)udim*sizeof(float), io)==0;
        for(int d=0;ok && d<udim;d++) if(!isfinite(v->ipm[d])) ok=0; }
    if(l2c){ float c4[4]={0};
        ok &= enc_fread(f, c4, sizeof c4, io)==0;
        for(int i=0;i<4;i++) if(!isfinite(c4[i])) ok=0;
        if(ok && c4[0]!=0.0f && !(c4[0]>0 && c4[0]<1.0f && c4[1]>0 && c4[3]>=1.0f)) ok=0;
        if(ok){ v->clr=c4[0]; v->cllam=c4[1]; v->clab=c4[2]; v->clM2=c4[3]; } }
    ok &= enc_fread(f, v->vid, (size_t)count*sizeof(uint64_t), io)==0;
    if(sof){ kv_rawfree(v, v->vq); v->vq=NULL; v->so=1; }                /* no rows in the file; never touched, nothing to wipe */
    else ok &= enc_fread(f, v->vq,  (size_t)count*dim, io)==0;
    if(flags & KV_FLAG_FLOAT){
        v->keepf=1; v->vf=kv_valloc(v, (size_t)v->cap*dim*sizeof(float));
        if(!v->vf){ kci_vec_free(v); return NULL; }
        if(v->cap>count) kv_zero_lazy(v->vf+(size_t)count*dim, (size_t)(v->cap-count)*dim*sizeof(float));
        ok &= enc_fread(f, v->vf, (size_t)count*dim*sizeof(float), io)==0;
    } else if(flags & KV_FLAG_FLOAT_EXT){                /* the caller fills the floats (kci_vec_set_float) */
        v->keepf=1; v->vf=kv_valloc(v, (size_t)v->cap*dim*sizeof(float));
        if(!v->vf){ kci_vec_free(v); return NULL; }
        kv_zero_lazy(v->vf, (size_t)v->cap*dim*sizeof(float));
    }
    v->count=count; v->gs=gs; v->def_ef=(int)((flags>>16)&0x7fff); v->def_rr=(int)(flags>>31);
    if(flf && ok){
        ok = kv_ensure_dead(v)==0;
        if(ok) memset(v->dead, 0, v->gcap);
        ok = ok && enc_fread(f, v->dead, count, io)==0;
        for(uint32_t i=0; ok && i<count; i++){ if(v->dead[i]>1) ok=0; v->ndead += v->dead[i]; }
        uint32_t bits=1; while((1u<<bits) < count*2u) bits++;
        ok = ok && h_rebuild(v, bits)==0;
        if(ok) v->flatn=count; }
    if(flags & KV_FLAG_GRAPH){
        v->gN=count;
        v->level=calloc(count,1);
        if(!sof) v->l0=calloc((size_t)count*(v->M0+1),sizeof(uint32_t));
        v->lu=calloc(count,sizeof(uint32_t*));
        v->lock=calloc(count,1);
        v->dead=calloc(count,1);
        if(!v->level||(!v->l0&&!sof)||!v->lu||!v->lock||!v->dead){ kci_vec_free(v); return NULL; }
        v->gcap=count;
        ok &= enc_fread(f, v->level, count, io)==0;
        if(!sof) ok &= enc_fread(f, v->l0, (size_t)count*(v->M0+1)*sizeof(uint32_t), io)==0;
        for(uint32_t i=0;i<count && ok;i++){ int lvl=v->level[i];
            if(lvl>0){ v->lu[i]=calloc((size_t)lvl*(v->M+1),sizeof(uint32_t));
                ok &= v->lu[i] && enc_fread(f, v->lu[i], (size_t)lvl*(v->M+1)*sizeof(uint32_t), io)==0; } }
        ok &= enc_fread(f, v->dead, count, io)==0;       /* tombstone bitmap */
        if(ok) ok = kv_graph_ok(v, count, ep, ml);
        if(ok){ for(uint32_t i=0;i<count;i++) if(v->dead[i]) v->ndead++;
            uint32_t bits=1; while((1u<<bits) < count*2u) bits++; if(!sof) h_rebuild(v, bits); }
        v->ep=ep; v->maxlevel=(int)ml; v->built=1;
        if(ok && v->l2==2){ v->ipcut=(int)((flags>>8)&0xff); kv_ipl_make(v); }
    }
    if(ok && (flags & KV_FLAG_IVF)){
        uint32_t ih[4]; struct KvIvf *iv=calloc(1,sizeof *iv);
        if(iv) iv->D=dim;
        ok = iv && enc_fread(f, ih, sizeof ih, io)==0 && ih[0]>0 && ih[0]<=(1u<<20);
        if(ok){ int d1=(int)(ih[3]&0xFFFF), lr=(int)((ih[3]>>16)&0x1FF), Dc = d1 ? d1 : dim;
            int dp = (ih[3]>>25)&1 ? 1 : 2; uint32_t tc = ih[3]>>26;
            iv->dp=dp; iv->avqt = tc ? (float)tc/64.0f : (float)KV_IVF_T;
            ok = (d1==0 || (d1%2==0 && d1>=8 && d1<dim)) && (lr==0 || (lr%16==0 && lr<=256 && lr<Dc)) && iv->avqt<1.0f
              && ih[1]==(uint32_t)(lr ? 0 : (dp==2 ? (Dc+1)/2 : Dc));
            v->ivf_dp = dp; v->ivf_avqt = iv->avqt;   /* compact rebuilds with the same codes */
            iv->nlist=(int)ih[0]; iv->M=(int)ih[1]; iv->d1=d1; iv->lr=lr; iv->D4=(dim+3)/4; iv->eta=(Dc-1)*(double)iv->avqt*iv->avqt/(1-(double)iv->avqt*iv->avqt);
            iv->bb = lr ? (size_t)lr*32+128 : (size_t)iv->M*16; iv->ld=Dc; iv->LD4=(Dc+3)/4;
            iv->soar=(float)ih[2]/1000.0f;
            iv->cent=malloc((size_t)iv->nlist*dim*sizeof(float)); iv->pq=malloc((size_t)(iv->M+1)*32*sizeof(float));
            iv->lists=calloc(iv->nlist,sizeof(KvList));
            ok = ok && iv->cent && iv->pq && iv->lists
              && enc_fread(f, iv->cent, (size_t)iv->nlist*dim*sizeof(float), io)==0
              && enc_fread(f, iv->pq, (size_t)iv->M*32*sizeof(float), io)==0;
            if(ok && d1){ iv->R=malloc((size_t)dim*d1*sizeof(float)); iv->cent1=malloc((size_t)iv->nlist*d1*sizeof(float));
                ok = iv->R && iv->cent1 && enc_fread(f, iv->R, (size_t)dim*d1*sizeof(float), io)==0;
                if(ok) for(int c=0;c<iv->nlist;c++) kv_proj(iv, dim, iv->cent+(size_t)c*dim, iv->cent1+(size_t)c*d1); } }
        for(int c=0; ok && c<iv->nlist; c++){ KvList *L=&iv->lists[c];
            ok = enc_fread(f, &L->n, 4, io)==0 && L->n<=count;
            if(!ok) break;
            uint32_t nb=(L->n+31)/32; L->capb=nb; L->own=1;
            if(nb){ L->codes=malloc((size_t)nb*iv->bb); L->ids=malloc((size_t)nb*32*sizeof(uint32_t));
                ok = L->codes && L->ids && enc_fread(f, L->codes, (size_t)nb*iv->bb, io)==0
                  && enc_fread(f, L->ids, (size_t)nb*32*sizeof(uint32_t), io)==0;
                for(uint32_t j=0; ok && j<nb*32; j++) if(L->ids[j]!=UINT32_MAX && L->ids[j]>=count) ok=0; }
            if(ok && iv->lr){ L->U=malloc((size_t)(iv->lr/16)*iv->LD4*64); L->usum=malloc((size_t)iv->lr*sizeof(int32_t)); float sc2[2];
                ok = L->U && L->usum && enc_fread(f, L->U, (size_t)(iv->lr/16)*iv->LD4*64, io)==0
                  && enc_fread(f, L->usum, (size_t)iv->lr*sizeof(int32_t), io)==0 && enc_fread(f, sc2, sizeof sc2, io)==0;
                L->uscale=sc2[0]; L->cscale=sc2[1]; if(!(L->uscale>0) || !(L->cscale>0)) ok=0; } }
        if(ok) for(int c=0;c<iv->nlist;c++) kv_list_squeeze(iv, &iv->lists[c]);
        if(ok){ iv->nmax=0; for(int c=0;c<iv->nlist;c++) if(iv->lists[c].n>iv->nmax) iv->nmax=iv->lists[c].n; }
        ok = ok && kv_ivf_derive(iv, dim)==0;
        if(ok) kv_ivf_pack(iv);                     /* side by side, as after a build (failure: lists stay as read) */
        ok = ok && kv_ivf_far(v, iv)==0;
        if(ok && !(flags & KV_FLAG_GRAPH)){
            v->dead=calloc(v->cap,1); v->gcap=v->cap;
            ok = v->dead && enc_fread(f, v->dead, count, io)==0;
            if(ok){ for(uint32_t i=0;i<count;i++) if(v->dead[i]) v->ndead++;
                uint32_t bits=1; while((1u<<bits) < count*2u) bits++; ok = h_rebuild(v, bits)==0; } }
        if(ok) v->ivf=iv; else kv_ivf_free(iv);
    }
    if(ok && (flags & KV_FLAG_QG)){
        uint32_t qh[12]; uint64_t q8[2]; double qe; float qp;
        ok = (flags & KV_FLAG_GRAPH) && count>0
          && enc_fread(f, qh, sizeof qh, io)==0 && enc_fread(f, q8, sizeof q8, io)==0 && enc_fread(f, &qe, sizeof qe, io)==0 && enc_fread(f, &qp, sizeof qp, io)==0
          && qh[0]==KV_QG_SEC && (qh[1]&~127u)==0 && (!(qh[1]&32u) || (qh[1]&3u)==3u) && (qh[1]&89u)
          && ((qh[1]&88u)==0 || (qh[1]&88u)==8u || (qh[1]&88u)==16u || (qh[1]&88u)==64u)      /* one kind of rows for the exact pass */
          && (!(qh[1]&64u) || (sof && (qh[1]&3u)==3u && (qh[10]==2 || qh[10]==4))) && (!sof || ((qh[1]&1u) && (qh[1]&88u)));
        const size_t n=count, D=(size_t)dim;
        if(ok && (qh[1]&1)){
            struct KvQg *g=calloc(1,sizeof *g); ok = g!=NULL;
            if(ok){ g->M=(int)qh[2]; g->dp=(int)qh[3]; g->nblk=(int)qh[4]; g->nfull=(int)qh[5]; g->half=(int)qh[6]; g->cd=(int)qh[7]; g->gd=(int)qh[8]; g->res=(int)qh[9];
                g->D=dim; g->stride=(size_t)q8[0]; g->hdr=(size_t)q8[1]; g->eta=qe; g->ps=qp; g->n=count;
                { size_t h,st; if(g->M<=(1<<16) && g->nfull>=0 && g->nfull<=64) kv_qg_layout(g, (size_t)v->M0, &h, &g->bo, &st); }
                ok = qh[2]<=(1u<<16) && qh[4]<=64 && q8[0]<=((uint64_t)1<<24) && qh[9]<=2 && (!qh[9] || (qh[1]&2)) && kv_qg_shape_ok(g, D, (size_t)v->M0)
                  && ((qh[1]&6)==0 || g->cd) && (!(qh[1]&2) || (isfinite(g->ps) && g->ps>0));
                if(ok){ g->blocks=kv_big_alloc(n*g->stride); g->pq=malloc((size_t)(g->M+1)*32*sizeof(float));
                    ok = g->blocks && g->pq && enc_fread(f, g->blocks, n*g->stride, io)==0 && enc_fread(f, g->pq, (size_t)(g->M+1)*32*sizeof(float), io)==0; }
                if(ok && g->cd){
                    if(qh[1]&4){ g->R8=malloc(D*(size_t)g->cd); g->r8inv=malloc((size_t)g->cd*sizeof(float));
                        ok = g->R8 && g->r8inv && enc_fread(f, g->R8, D*(size_t)g->cd, io)==0 && enc_fread(f, g->r8inv, (size_t)g->cd*sizeof(float), io)==0; }
                    else { g->R=malloc(D*(size_t)g->cd*sizeof(float)); ok = g->R && enc_fread(f, g->R, D*(size_t)g->cd*sizeof(float), io)==0; }
                    if(ok && (qh[1]&2)){ g->P8=kv_big_alloc(n*(size_t)g->cd); ok = g->P8 && enc_fread(f, g->P8, n*(size_t)g->cd, io)==0; }
                    if(ok && (qh[1]&32)){ g->pst=malloc((size_t)g->cd*sizeof(float)); ok = g->pst && enc_fread(f, g->pst, (size_t)g->cd*sizeof(float), io)==0 && kv_pst_ok(g); } }
                if(ok) v->qg=g; else { g->n=0; kv_qg_free(g); } }
        }
        if(ok && (qh[1]&16)){ v->vhb=malloc(2*D*sizeof(float)); ok = v->vhb && enc_fread(f, v->vhb, 2*D*sizeof(float), io)==0 && kv_vhb_ok(v); }
        if(ok && (qh[1]&64)){ const struct KvQg *g=v->qg; struct KvSh *h=calloc(1,sizeof *h); ok = h!=NULL;
            if(ok){ const size_t cd=(size_t)g->cd, r=D-cd; h->D=dim; h->cd=g->cd; h->low=(int)qh[10]; h->p8=g->P8;
                h->R16=malloc(cd*D*sizeof(int16_t)); h->R8=malloc(r*D); h->ri=malloc(r*sizeof(float)); v->sh=h;
                ok = h->R16 && h->R8 && h->ri && enc_fread(f, h->R16, cd*D*sizeof(int16_t), io)==0 && enc_fread(f, h->R8, r*D, io)==0 && enc_fread(f, h->ri, r*sizeof(float), io)==0;
                for(size_t j=0; ok && j<r; j++) if(!isfinite(h->ri[j]) || !(h->ri[j]>0)) ok=0;
                /* kv_dot_i16 adds dim products in 32 bits: only with directions about as long as a unit vector */
                for(size_t j=0; ok && j<cd; j++){ int64_t s=0; for(size_t p=0;p<D;p++) s+=(int64_t)h->R16[j*D+p]*h->R16[j*D+p]; if(s>(int64_t)1200000000) ok=0; } } }
        if(ok && (qh[1]&88)){ size_t hb=n*KV_VH_RB(v);
            v->vh=kv_valloc(v, hb); v->vhn = v->vh ? count : 0;
            ok = v->vh && !v->vf && enc_fread(f, v->vh, hb, io)==0; }
    }
    if(ok && twf){
        uint32_t th[2]; uint64_t t8[2];
        ok = enc_fread(f, th, sizeof th, io)==0 && enc_fread(f, t8, sizeof t8, io)==0 && th[0]==KV_TW_SEC && th[1]==0
          && t8[0]<=count && t8[1]<=((uint64_t)1<<32) && t8[0]<=t8[1];
        if(ok){ struct stat st; if(fstat(fileno(f),&st)==0 && S_ISREG(st.st_mode) && t8[1]*8 > (uint64_t)st.st_size) ok=0; }
        if(ok && !v->hval){ uint32_t bits=1; while((1u<<bits) < count*2u) bits++; ok = h_rebuild(v, bits)==0; }
        v->dedup=1;
        uint64_t seen=0;
        for(uint64_t g=0; ok && g<t8[0]; g++){ uint64_t rp; uint32_t n;
            ok = enc_fread(f, &rp, 8, io)==0 && enc_fread(f, &n, 4, io)==0 && n>0 && seen+n<=t8[1];
            if(!ok) break;
            uint32_t r=h_get(v, rp);
            ok = r!=KV_HEMPTY && r<count && !(v->dead && v->dead[r]) && kv_tw_group(v, rp)<0 && !(v->tw && m64_get(&v->tw->tw, rp, NULL));
            uint64_t *a = ok ? malloc((size_t)n*8) : NULL; ok = ok && a && enc_fread(f, a, (size_t)n*8, io)==0;
            for(uint32_t j=0; ok && j<n; j++)
                ok = h_get(v, a[j])==KV_HEMPTY && !(v->tw && (m64_get(&v->tw->tw, a[j], NULL) || m64_get(&v->tw->rep, a[j], NULL))) && kv_tw_add(v, rp, a[j])==0;
            free(a); seen+=n; }
        ok = ok && seen==t8[1];
    }
    if(ok && (flags & KV_FLAG_SS)){
        uint32_t s4[4]; float sf[4]; struct KvSureS *x=NULL;
        ok = ((flags & KV_FLAG_GRAPH) || flf) && (flags & KV_FLAG_FLOAT) && count>=4096u
          && enc_fread(f, s4, sizeof s4, io)==0 && enc_fread(f, sf, sizeof sf, io)==0
          && s4[0]==KV_SS_SEC && s4[3]==0 && s4[1]>=8 && s4[1]<=(uint32_t)dim/2 && s4[1]<=1024 && s4[2]==count
          && gs>0 && sf[0]==gs && isfinite(sf[1]) && sf[1]>0 && isfinite(sf[2]) && sf[2]>=0;
        if(ok){ struct stat st; if(fstat(fileno(f),&st)==0 && S_ISREG(st.st_mode) && (uint64_t)count*((uint64_t)s4[1]+8) > (uint64_t)st.st_size) ok=0; }
        if(ok){ const size_t n=count, D=(size_t)dim, m=(size_t)s4[1];
            x=calloc(1, sizeof *x); ok = x!=NULL;
            if(ok){ x->m=(int)m; x->n=count; x->gs=sf[0]; x->g2=sf[1]; x->hhat=sf[2];
                x->mu=malloc(D*sizeof(float)); x->B=malloc(m*D*sizeof(float)); x->eh=kv_big_alloc(n*sizeof(float)); x->t=kv_big_alloc(n*sizeof(float)); x->h=kv_big_alloc(n*m);
                ok = x->mu && x->B && x->eh && x->t && x->h
                  && enc_fread(f, x->mu, D*sizeof(float), io)==0 && enc_fread(f, x->B, m*D*sizeof(float), io)==0
                  && enc_fread(f, x->eh, n*sizeof(float), io)==0 && enc_fread(f, x->t, n*sizeof(float), io)==0
                  && enc_fread(f, x->h, n*m, io)==0; }
            /* the bounds must be numbers a proof can stand on: finite, and the two lengths not negative */
            for(size_t i=0; ok && i<D; i++) if(!isfinite(x->mu[i])) ok=0;
            for(size_t i=0; ok && i<m*D; i++) if(!isfinite(x->B[i])) ok=0;
            for(size_t i=0; ok && i<n; i++) if(!isfinite(x->eh[i]) || !isfinite(x->t[i]) || x->eh[i]<0 || x->t[i]<0) ok=0; }
        if(ok) v->sures=x; else kv_sures_free(x);
    }
    memset(mk,0,32);
    if(!ok){ kci_vec_free(v); return NULL; }
    return v;
}

KciVec *kci_vec_load(const char *path, const uint8_t *key, int keylen){
    return kci_vec_load_ex(path, key, keylen, 0);
}

#define KV_IMG_MAGIC "KCIVIMG1"
#define KV_IMG_MAGIC2 "KCIVIMG2"
#define KV_IMG_AL 64
enum { KVI_VID, KVI_VQ, KVI_VF, KVI_DEAD, KVI_CENT, KVI_PQ, KVI_R, KVI_LN, KVI_CODES, KVI_IDS, KVI_U, KVI_USUM, KVI_SC, KVI_N };
typedef struct {
    char magic[8];
    uint32_t dim, M, efc, count, flags;           /* flags: 1 floats kept, 2 lists, 4 L2 */
    uint32_t nlist, ivfM, d1, lr, dp, tc, soar1000, nmax;
    float gs, avqt;
    uint32_t udim; float l2p[5];                  /* L2 (flags & 4): udim, l2s, l2lam, l2ab, l2M2, l2me */
    uint64_t off[KVI_N], len[KVI_N], total;
} KvImg;
static uint64_t kv_img_al(uint64_t x){ return (x + KV_IMG_AL - 1) / KV_IMG_AL * KV_IMG_AL; }
#define KV_IMGG_MAGIC "KCIVIGR1"
enum { KVG_LEVEL, KVG_L0, KVG_UP, KVG_BLOCKS, KVG_PQ, KVG_R, KVG_R8, KVG_R8INV, KVG_P8, KVG_VH, KVG_N };
typedef struct {
    char magic[8];
    uint32_t n, M, M0, ep, maxlevel, flags;       /* flags: 1 quantized graph, 2 halves */
    uint32_t qM, qdp, qnblk, qnfull, qhalf, qcd, qgd, pad;
    uint64_t qstride, qhdr; double qeta; float qps, pad2;
    uint64_t off[KVG_N], len[KVG_N], total;
} KvImgG;
#define KV_IMGF_MAGIC "KCIVIFL1"
typedef struct { char magic[8]; uint32_t n, nc; float gs, xmax; uint64_t total; } KvImgF;

int kci_vec_image_save(const KciVec *v, const char *path){
    if(!v || !path || v->vf_mmap || v->so) return -1;
    if(v->tw && v->tw->ntw) return -1;
    if(v->l2 && !v->l2fin) return -1;
    const struct KvIvf *f = v->ivf;
    KvImg h; memset(&h, 0, sizeof h);
    memcpy(h.magic, KV_L2C(v) ? KV_IMG_MAGIC2 : KV_IMG_MAGIC, 8);
    h.dim=(uint32_t)v->dim; h.M=(uint32_t)v->M; h.efc=(uint32_t)v->efc; h.count=v->count; h.gs=v->gs;
    const int wg = v->built && v->l0 && v->lu && v->level && v->count>0 && v->gN==v->count;
    const int fl = !wg && !f && KV_FLAT(v) && v->vf && v->keepf;
    h.flags = (v->vf ? 1u : 0u) | (f ? 2u : 0u) | (v->l2 ? 4u : 0u) | (v->l2==2 ? 8u : 0u) | (wg ? 16u : 0u) | (KV_L2C(v) ? 32u : 0u) | (fl ? 64u : 0u);
    if(v->l2){ h.udim=(uint32_t)v->udim; h.l2p[0]=v->l2s; h.l2p[1]=v->l2lam; h.l2p[2]=v->l2ab; h.l2p[3]=v->l2M2; h.l2p[4]=v->l2me; }
    size_t D=(size_t)v->dim, n=v->count;
    h.len[KVI_VID]=n*sizeof(uint64_t); h.len[KVI_VQ]=n*D; h.len[KVI_VF]= v->vf ? n*D*sizeof(float) : 0; h.len[KVI_DEAD]=n;
    uint64_t nbsum=0;
    if(f){
        h.nlist=(uint32_t)f->nlist; h.ivfM=(uint32_t)f->M; h.d1=(uint32_t)f->d1; h.lr=(uint32_t)f->lr; h.dp=(uint32_t)f->dp;
        h.avqt=f->avqt; h.tc=(uint32_t)lrintf(f->avqt*64.0f); h.soar1000=(uint32_t)lrintf(f->soar*1000.0f); h.nmax=f->nmax;
        for(int c=0;c<f->nlist;c++) nbsum += (f->lists[c].n+31)/32;
        h.len[KVI_CENT]=(size_t)f->nlist*D*sizeof(float); h.len[KVI_PQ]=(size_t)f->M*32*sizeof(float);
        h.len[KVI_R]= f->d1 ? D*(size_t)f->d1*sizeof(float) : 0; h.len[KVI_LN]=(size_t)f->nlist*sizeof(uint32_t);
        h.len[KVI_CODES]=nbsum*f->bb; h.len[KVI_IDS]=nbsum*32*sizeof(uint32_t);
        if(f->lr){ h.len[KVI_U]=(size_t)f->nlist*(size_t)(f->lr/16)*f->LD4*64; h.len[KVI_USUM]=(size_t)f->nlist*f->lr*sizeof(int32_t);
                   h.len[KVI_SC]=(size_t)f->nlist*2*sizeof(float); }
    }
    uint64_t off=kv_img_al(sizeof h);
    for(int i=0;i<KVI_N;i++){ h.off[i]=off; off=kv_img_al(off+h.len[i]); }
    h.total=off;
    const uint64_t tail0 = h.total+KV_MEANBYTES(v), gbase=kv_img_al(tail0);
    KvImgG x; memset(&x, 0, sizeof x);
    const struct KvQg *g = wg ? v->qg : NULL;
    if(g && g->n!=v->count) g=NULL;
    if(wg){
        memcpy(x.magic, KV_IMGG_MAGIC, 8);
        x.n=v->count; x.M=(uint32_t)v->M; x.M0=(uint32_t)v->M0; x.ep=v->ep; x.maxlevel=(uint32_t)v->maxlevel;
        x.len[KVG_LEVEL]=n; x.len[KVG_L0]=n*(size_t)(v->M0+1)*sizeof(uint32_t);
        for(size_t i=0;i<n;i++) x.len[KVG_UP] += (uint64_t)v->level[i]*(v->M+1)*sizeof(uint32_t);
        if(g){ x.flags|=1u; x.qM=(uint32_t)g->M; x.qdp=(uint32_t)g->dp; x.qnblk=(uint32_t)g->nblk; x.qnfull=(uint32_t)g->nfull;
            x.qhalf=(uint32_t)g->half; x.qcd=(uint32_t)g->cd; x.qgd=(uint32_t)g->gd; x.pad=(uint32_t)g->res; x.qstride=g->stride; x.qhdr=g->hdr; x.qeta=g->eta; x.qps=g->ps;
            x.len[KVG_BLOCKS]=n*g->stride; x.len[KVG_PQ]=(size_t)(g->M+1)*32*sizeof(float);
            if(g->cd){ if(g->R8 && g->r8inv){ x.len[KVG_R8]=D*(size_t)g->cd; x.len[KVG_R8INV]=(size_t)g->cd*sizeof(float); }
                       else x.len[KVG_R]=D*(size_t)g->cd*sizeof(float);
                       if(g->P8) x.len[KVG_P8]=n*(size_t)g->cd+(g->pst ? (size_t)g->cd*sizeof(float) : 0); if(g->pst) x.flags|=8u; } }
        if(v->vh && v->vhn==v->count){ x.flags|=v->vhb ? 4u : 2u; x.len[KVG_VH]=n*KV_VH_RB(v)+(v->vhb ? 2*D*sizeof(float) : 0); }
        uint64_t o2=kv_img_al(gbase+sizeof x);
        for(int i=0;i<KVG_N;i++){ x.off[i]=o2; o2=kv_img_al(o2+x.len[i]); }
        x.total=o2;
    }
    KvImgF y; memset(&y, 0, sizeof y); uint64_t yeo=0, yco=0;
    const struct KvSure *su = fl ? kv_sure_get((KciVec*)v, 0) : NULL;         /* made now if no search has made it yet */
    if(fl){
        memcpy(y.magic, KV_IMGF_MAGIC, 8);
        if(su){ y.n=su->n; y.nc=su->nc; y.gs=su->gs; y.xmax=su->xmax; }
        yeo=kv_img_al(gbase+sizeof y); yco=kv_img_al(yeo+(uint64_t)y.n*sizeof(float)); y.total=kv_img_al(yco+(uint64_t)y.nc*sizeof(KvSureC));
    }
    char tmp[1100]; if(snprintf(tmp,sizeof tmp,"%s.tmp",path) >= (int)sizeof tmp) return -1;
    FILE *fp=kv_fopen(tmp,"wb"); if(!fp) return -1;
    int ok=1; uint64_t pos=0;
    static const uint8_t zero[KV_IMG_AL]={0};
#define KVI_PUT(p, nbytes) do{ size_t _n=(size_t)(nbytes); if(_n && ok && fwrite((p),1,_n,fp)!=_n) ok=0; pos+=_n; }while(0)
#define KVI_PAD(to) do{ while(ok && pos<(to)){ size_t _pad=(size_t)((to)-pos); if(_pad>KV_IMG_AL) _pad=KV_IMG_AL; KVI_PUT(zero,_pad); } }while(0)
    KVI_PUT(&h, sizeof h);
    KVI_PAD(h.off[KVI_VID]); KVI_PUT(v->vid, h.len[KVI_VID]);
    KVI_PAD(h.off[KVI_VQ]); KVI_PUT(v->vq, h.len[KVI_VQ]);
    if(v->vf){ KVI_PAD(h.off[KVI_VF]); KVI_PUT(v->vf, h.len[KVI_VF]); }
    KVI_PAD(h.off[KVI_DEAD]);
    if(v->dead) KVI_PUT(v->dead, n); else KVI_PAD(h.off[KVI_DEAD]+n);       /* no tombstones yet: all live */
    if(f){
        KVI_PAD(h.off[KVI_CENT]); KVI_PUT(f->cent, h.len[KVI_CENT]);
        KVI_PAD(h.off[KVI_PQ]); KVI_PUT(f->pq, h.len[KVI_PQ]);
        if(f->d1){ KVI_PAD(h.off[KVI_R]); KVI_PUT(f->R, h.len[KVI_R]); }
        KVI_PAD(h.off[KVI_LN]); for(int c=0;c<f->nlist;c++) KVI_PUT(&f->lists[c].n, sizeof(uint32_t));
        KVI_PAD(h.off[KVI_CODES]); for(int c=0;c<f->nlist;c++){ uint32_t nb=(f->lists[c].n+31)/32; if(nb) KVI_PUT(f->lists[c].codes, (size_t)nb*f->bb); }
        KVI_PAD(h.off[KVI_IDS]); for(int c=0;c<f->nlist;c++){ uint32_t nb=(f->lists[c].n+31)/32; if(nb) KVI_PUT(f->lists[c].ids, (size_t)nb*32*sizeof(uint32_t)); }
        if(f->lr){
            KVI_PAD(h.off[KVI_U]); for(int c=0;c<f->nlist;c++) KVI_PUT(f->lists[c].U, (size_t)(f->lr/16)*f->LD4*64);
            KVI_PAD(h.off[KVI_USUM]); for(int c=0;c<f->nlist;c++) KVI_PUT(f->lists[c].usum, (size_t)f->lr*sizeof(int32_t));
            KVI_PAD(h.off[KVI_SC]); for(int c=0;c<f->nlist;c++){ float sc2[2]={f->lists[c].uscale,f->lists[c].cscale}; KVI_PUT(sc2, sizeof sc2); } }
    }
    KVI_PAD(h.total);
    if(KV_L2C(v)){ float c4[4]={ v->clr, v->cllam, v->clab, v->clM2 }; KVI_PUT(v->ipm, (size_t)v->udim*sizeof(float)); KVI_PUT(c4, sizeof c4); }
    else if(KV_HASMEAN(v)) KVI_PUT(v->ipm, (size_t)v->udim*sizeof(float));
    if(wg){
        KVI_PAD(gbase); KVI_PUT(&x, sizeof x);
        KVI_PAD(x.off[KVG_LEVEL]); KVI_PUT(v->level, n);
        KVI_PAD(x.off[KVG_L0]); KVI_PUT(v->l0, x.len[KVG_L0]);
        KVI_PAD(x.off[KVG_UP]); for(size_t i=0;i<n;i++) if(v->level[i]) KVI_PUT(v->lu[i], (size_t)v->level[i]*(v->M+1)*sizeof(uint32_t));
        if(g){
            KVI_PAD(x.off[KVG_BLOCKS]); KVI_PUT(g->blocks, x.len[KVG_BLOCKS]);
            KVI_PAD(x.off[KVG_PQ]); KVI_PUT(g->pq, x.len[KVG_PQ]);
            if(x.len[KVG_R]){ KVI_PAD(x.off[KVG_R]); KVI_PUT(g->R, x.len[KVG_R]); }
            if(x.len[KVG_R8]){ KVI_PAD(x.off[KVG_R8]); KVI_PUT(g->R8, x.len[KVG_R8]); KVI_PAD(x.off[KVG_R8INV]); KVI_PUT(g->r8inv, x.len[KVG_R8INV]); }
            if(x.len[KVG_P8]){ KVI_PAD(x.off[KVG_P8]); KVI_PUT(g->P8, n*(size_t)g->cd); if(g->pst) KVI_PUT(g->pst, (size_t)g->cd*sizeof(float)); } }
        if(x.len[KVG_VH]){ KVI_PAD(x.off[KVG_VH]); KVI_PUT(v->vh, n*KV_VH_RB(v)); if(v->vhb) KVI_PUT(v->vhb, 2*D*sizeof(float)); }
        KVI_PAD(x.total);
    }
    if(fl){
        KVI_PAD(gbase); KVI_PUT(&y, sizeof y);
        KVI_PAD(yeo); if(y.n) KVI_PUT(su->e, (size_t)y.n*sizeof(float));
        KVI_PAD(yco); if(y.nc) KVI_PUT(su->cl, (size_t)y.nc*sizeof(KvSureC));
        KVI_PAD(y.total);
    }
#undef KVI_PUT
#undef KVI_PAD
    if(kv_sync_file(fp)!=0) ok=0;
    fclose(fp);
    if(ok && pos==(wg ? x.total : fl ? y.total : tail0) && kv_replace_file(tmp, path)==0) return 0;
    kv_remove(tmp); return -1;
}

static int kv_img_graph(KciVec *v, const uint8_t *p, size_t len, uint64_t base){
    KvImgG x; if(base%KV_IMG_AL || base>len || len-base<sizeof x) return -1;
    memcpy(&x, p+base, sizeof x);
    const size_t n=v->count, D=(size_t)v->dim, M=(size_t)v->M, M0=(size_t)v->M0;
    if(memcmp(x.magic, KV_IMGG_MAGIC, 8)!=0 || x.total>len || n==0 || x.n!=n || x.M!=M || x.M0!=M0 || x.ep>=n || x.maxlevel>255) return -1;
    for(int i=0;i<KVG_N;i++) if(x.off[i]%KV_IMG_AL || x.off[i]<base || x.off[i]-base<sizeof x || x.off[i]>x.total || x.len[i]>x.total-x.off[i]) return -1;   /* no sums (review) */
    if(x.len[KVG_LEVEL]!=n || x.len[KVG_L0]!=n*(M0+1)*sizeof(uint32_t) || x.len[KVG_UP]%sizeof(uint32_t)) return -1;
    const uint8_t *lev=p+x.off[KVG_LEVEL]; const uint32_t *l0=(const uint32_t*)(p+x.off[KVG_L0]), *up=(const uint32_t*)(p+x.off[KVG_UP]);
    if(lev[x.ep]<x.maxlevel) return -1;
    uint32_t **lu=calloc(n, sizeof *lu); uint8_t *lock=calloc(n, 1);
    if(!lu || !lock){ free(lu); free(lock); return -1; }
    size_t upw=0; const size_t upn=(size_t)(x.len[KVG_UP]/sizeof(uint32_t)); int ok=1;
    for(size_t i=0;i<n && ok;i++){
        const uint32_t *r=l0+i*(M0+1);
        if(r[0]>M0){ ok=0; break; }
        for(uint32_t j=0;j<r[0];j++) if(r[1+j]>=n){ ok=0; break; }
        const size_t lvl=lev[i];
        if(lvl){ const size_t w=lvl*(M+1);
            if(w>upn-upw){ ok=0; break; }
            for(size_t l=0;l<lvl && ok;l++){ const uint32_t *u=up+upw+l*(M+1);
                if(u[0]>M){ ok=0; break; }
                for(uint32_t j=0;j<u[0];j++) if(u[1+j]>=n || lev[u[1+j]]<l+1){ ok=0; break; } }   /* a link at layer l+1 leads to a node that has that layer */
            lu[i]=(uint32_t*)(up+upw); upw+=w; }
    }
    if(ok && upw!=upn) ok=0;
    struct KvQg *g=NULL;
    if(ok && (x.flags&1)){
        g=calloc(1, sizeof *g); ok = g!=NULL;
        if(ok){ g->ro=1; g->M=(int)x.qM; g->dp=(int)x.qdp; g->nblk=(int)x.qnblk; g->nfull=(int)x.qnfull; g->half=(int)x.qhalf; g->cd=(int)x.qcd; g->gd=(int)x.qgd; g->res=(int)x.pad;
            g->D=(int)D; g->stride=(size_t)x.qstride; g->hdr=(size_t)x.qhdr; g->eta=x.qeta; g->ps=x.qps; g->n=(uint32_t)n;
            { size_t h,st; if(g->M>0 && g->M<=(1<<16) && g->nfull>=0 && g->nfull<=64) kv_qg_layout(g, M0, &h, &g->bo, &st); }
            const int cd=g->cd;
            ok = x.pad<=2 && kv_qg_shape_ok(g, D, M0) && x.len[KVG_BLOCKS]==n*g->stride && x.len[KVG_PQ]==(size_t)(g->M+1)*32*sizeof(float);
            if(ok && cd){
                if(x.len[KVG_R8]){ ok = x.len[KVG_R8]==D*(size_t)cd && x.len[KVG_R8INV]==(size_t)cd*sizeof(float);
                    g->R8=(int8_t*)(p+x.off[KVG_R8]); g->r8inv=(float*)(p+x.off[KVG_R8INV]); }
                else { ok = x.len[KVG_R]==D*(size_t)cd*sizeof(float); g->R=(float*)(p+x.off[KVG_R]); }
                if(ok && x.len[KVG_P8]){ const size_t sb = x.flags&8 ? (size_t)cd*sizeof(float) : 0;
                    if(sb && x.len[KVG_P8]==n*(size_t)cd+sb && (g->pst=malloc(sb))){ memcpy(g->pst, p+x.off[KVG_P8]+n*(size_t)cd, sb); ok=kv_pst_ok(g); } else if(sb) ok=0;
                    ok = ok && x.len[KVG_P8]==n*(size_t)cd+sb && isfinite(g->ps) && g->ps>0; g->P8=(int8_t*)(p+x.off[KVG_P8]); } }
            else if(ok) ok = !x.len[KVG_R] && !x.len[KVG_R8] && !x.len[KVG_P8];
            if(ok && g->res && !g->P8) ok=0;
            g->blocks=(uint8_t*)(p+x.off[KVG_BLOCKS]); g->pq=(float*)(p+x.off[KVG_PQ]); }
    }
    if(ok && (x.flags&2)) ok = !(x.flags&4) && x.len[KVG_VH]==n*D*sizeof(uint16_t);
    if(ok && (x.flags&4)){ const size_t rb=n*(D+sizeof(float)), cb=2*D*sizeof(float);
        ok = x.len[KVG_VH]==rb+cb && (v->vhb=malloc(cb))!=NULL;
        if(ok){ memcpy(v->vhb, p+x.off[KVG_VH]+rb, cb); ok = kv_vhb_ok(v); } }
    if(!ok){ free(lu); free(lock); if(g) free(g->pst); free(g); return -1; }
    v->level=(uint8_t*)lev; v->l0=(uint32_t*)l0; v->lu=lu; v->lock=lock;
    v->gN=(uint32_t)n; v->gcap=(uint32_t)n; v->ep=x.ep; v->maxlevel=(int)x.maxlevel; v->built=1;
    v->qg=g;
    if(x.flags&6){ v->vh=(uint16_t*)(p+x.off[KVG_VH]); v->vhn=(uint32_t)n; }
    return 0;
}

KciVec *kci_vec_attach_mem(const void *image, size_t len){
    if(!image || len < sizeof(KvImg)) return NULL;
    const uint8_t *p=image; KvImg h; memcpy(&h, p, sizeof h);
    const int img2 = memcmp(h.magic, KV_IMG_MAGIC2, 8)==0;
    if((!img2 && memcmp(h.magic, KV_IMG_MAGIC, 8)!=0) || img2 != ((h.flags&44u)==36u) || h.total>len || h.dim==0 || h.dim>(1u<<16)) return NULL;
    for(int i=0;i<KVI_N;i++) if(h.off[i]%KV_IMG_AL || h.off[i]>h.total || h.len[i]>h.total-h.off[i]) return NULL;
    size_t D=h.dim, n=h.count;
    if(h.len[KVI_VID]!=n*sizeof(uint64_t) || h.len[KVI_VQ]!=n*D || h.len[KVI_DEAD]!=n
       || ((h.flags&1) && h.len[KVI_VF]!=n*D*sizeof(float))) return NULL;
#ifdef KCI_VEC_NO_L2
    if(h.flags&4) return NULL;
#endif
    KciVec *v=kci_vec_new((int)h.dim, (int)h.M, (int)h.efc); if(!v) return NULL;
    v->img=p; v->imglen=len; v->building=0;
    v->vid=(uint64_t*)(p+h.off[KVI_VID]); v->vq=(int8_t*)(p+h.off[KVI_VQ]);
    if(h.flags&1){ v->vf=(float*)(p+h.off[KVI_VF]); v->keepf=1; }
    v->dead=(uint8_t*)(p+h.off[KVI_DEAD]); for(size_t i=0;i<n;i++) v->ndead += v->dead[i]!=0;
    v->count=(uint32_t)n; v->cap=(uint32_t)n; v->gcap=(uint32_t)n; v->gs=h.gs;
    if(h.flags&4){ v->l2 = (h.flags&8) ? 2 : 1; v->udim=(int)h.udim; v->l2s=h.l2p[0]; v->l2lam=h.l2p[1]; v->l2ab=h.l2p[2]; v->l2M2=h.l2p[3]; v->l2me=h.l2p[4]; v->l2fin=1;
        if(v->udim<=0 || v->udim+(v->l2==2?1:2)!=(int)D || !(v->l2s>0) || !(v->l2lam>0) || !(v->l2M2>=1.0f) || !(v->l2me>0)){ kci_vec_free(v); return NULL; }
        if(v->l2==2 || img2){ size_t mb=(size_t)v->udim*sizeof(float);
            if(mb>len-h.total || !(v->ipm=malloc(mb))){ kci_vec_free(v); return NULL; }
            memcpy(v->ipm, p+h.total, mb);
            for(int d=0;d<v->udim;d++) if(!isfinite(v->ipm[d])){ kci_vec_free(v); return NULL; }
            if(img2){ float c4[4];
                if(len-h.total-mb < sizeof c4){ kci_vec_free(v); return NULL; }
                memcpy(c4, p+h.total+mb, sizeof c4);
                for(int i=0;i<4;i++) if(!isfinite(c4[i])){ kci_vec_free(v); return NULL; }
                if(c4[0]!=0.0f && !(c4[0]>0 && c4[0]<1.0f && c4[1]>0 && c4[3]>=1.0f)){ kci_vec_free(v); return NULL; }
                v->clr=c4[0]; v->cllam=c4[1]; v->clab=c4[2]; v->clM2=c4[3]; } } }
    if(h.flags&2){
        struct KvIvf *f=calloc(1,sizeof *f); if(!f){ kci_vec_free(v); return NULL; }
        f->ro=1; f->D=(int)D; f->nlist=(int)h.nlist; f->M=(int)h.ivfM; f->d1=(int)h.d1; f->lr=(int)h.lr; f->dp = h.dp==1 ? 1 : 2;
        f->avqt = h.tc ? (float)h.tc/64.0f : (float)KV_IVF_T;
        int Dc = f->d1 ? f->d1 : (int)D;
        int ok = h.nlist>0 && h.nlist<=(1u<<20) && (f->d1==0 || (f->d1%2==0 && f->d1>=8 && f->d1<(int)D))
              && (f->lr==0 || (f->lr%16==0 && f->lr<=256 && f->lr<Dc)) && f->avqt<1.0f
              && h.ivfM==(uint32_t)(f->lr ? 0 : (f->dp==2 ? (Dc+1)/2 : Dc));
        f->eta=(Dc-1)*(double)f->avqt*f->avqt/(1-(double)f->avqt*f->avqt);
        f->bb = f->lr ? (size_t)f->lr*32+128 : (size_t)f->M*16; f->ld=Dc; f->LD4=(Dc+3)/4; f->D4=(int)((D+3)/4);
        f->soar=(float)h.soar1000/1000.0f;
        ok = ok && h.len[KVI_CENT]==(size_t)f->nlist*D*sizeof(float) && h.len[KVI_PQ]==(size_t)f->M*32*sizeof(float)
                && h.len[KVI_R]==(f->d1 ? D*(size_t)f->d1*sizeof(float) : 0) && h.len[KVI_LN]==(size_t)f->nlist*sizeof(uint32_t);
        if(!ok){ free(f); kci_vec_free(v); return NULL; }
        f->cent=(float*)(p+h.off[KVI_CENT]); f->pq=(float*)(p+h.off[KVI_PQ]); if(f->d1) f->R=(float*)(p+h.off[KVI_R]);
        f->lists=calloc((size_t)f->nlist, sizeof(KvList));
        if(f->d1) f->cent1=malloc((size_t)f->nlist*f->d1*sizeof(float));
        if(!f->lists || (f->d1 && !f->cent1)){ kv_ivf_free(f); kci_vec_free(v); return NULL; }
        const uint32_t *ln=(const uint32_t*)(p+h.off[KVI_LN]);
        uint64_t nb=0; uint32_t nmax=0;
        uint64_t ubytes=(size_t)(f->lr/16)*f->LD4*64;
        for(int c=0; ok && c<f->nlist; c++){ KvList *L=&f->lists[c]; uint32_t b=(ln[c]+31)/32;
            if(ln[c]>n || (nb+b)*f->bb>h.len[KVI_CODES] || (nb+b)*32*sizeof(uint32_t)>h.len[KVI_IDS]){ ok=0; break; }
            L->n=ln[c]; L->capb=b; L->own=0;
            L->codes=(uint8_t*)(p+h.off[KVI_CODES]+nb*f->bb); L->ids=(uint32_t*)(p+h.off[KVI_IDS]+nb*32*sizeof(uint32_t));
            for(uint32_t j=0;j<b*32;j++) if(L->ids[j]!=UINT32_MAX && L->ids[j]>=n){ ok=0; break; }   /* a damaged file must not crash */
            if(f->lr){
                if((size_t)(c+1)*ubytes>h.len[KVI_U] || (size_t)(c+1)*f->lr*sizeof(int32_t)>h.len[KVI_USUM] || (size_t)(c+1)*2*sizeof(float)>h.len[KVI_SC]){ ok=0; break; }
                L->U=(int8_t*)(p+h.off[KVI_U]+(size_t)c*ubytes); L->usum=(int32_t*)(p+h.off[KVI_USUM]+(size_t)c*f->lr*sizeof(int32_t));
                const float *sc=(const float*)(p+h.off[KVI_SC]+(size_t)c*2*sizeof(float)); L->uscale=sc[0]; L->cscale=sc[1];
                if(!(L->uscale>0) || !(L->cscale>0)) ok=0; }
            if(L->n>nmax) nmax=L->n; nb+=b; }
        if(ok){ f->nmax=nmax;
            if(f->d1) for(int c=0;c<f->nlist;c++) kv_proj(f, (int)D, f->cent+(size_t)c*D, f->cent1+(size_t)c*f->d1);
            ok = kv_ivf_derive(f,(int)D)==0 && kv_ivf_far(v, f)==0; }
        if(!ok){ kv_ivf_free(f); kci_vec_free(v); return NULL; }
        v->ivf=f;
    }
    if(h.flags&16){
        const uint64_t tail=KV_MEANBYTES(v);
        if(tail>len-h.total || len-h.total-tail<KV_IMG_AL){ kci_vec_free(v); return NULL; }   /* room for the next 64-byte offset, no sum that can wrap */
        uint64_t gbase=kv_img_al(h.total+tail);
        if(kv_img_graph(v, p, len, gbase)!=0){ kci_vec_free(v); return NULL; } }
    if(h.flags&64){
        const uint64_t tail=KV_MEANBYTES(v); KvImgF y; int ok = !(h.flags&18u) && (h.flags&1) && n>0;
        ok = ok && tail<=len-h.total && len-h.total-tail>=KV_IMG_AL;
        const uint64_t fb = ok ? kv_img_al(h.total+tail) : 0;
        ok = ok && fb<=len && len-fb>=sizeof y;
        if(ok){ memcpy(&y, p+fb, sizeof y); ok = memcmp(y.magic, KV_IMGF_MAGIC, 8)==0 && y.total<=len && y.total>=fb+sizeof y && (y.n==0 || y.n==n); }
        if(ok && y.n){                              /* the file is plain and unsigned: every value is looked at */
            const uint64_t eo=kv_img_al(fb+sizeof y), eb=(uint64_t)n*sizeof(float), cb=(uint64_t)y.nc*sizeof(KvSureC);
            ok = eo<=y.total && eb<=y.total-eo;
            const uint64_t co = ok ? kv_img_al(eo+eb) : 0;
            ok = ok && co<=y.total && cb<=y.total-co && y.nc<=n && y.gs==v->gs && isfinite(y.xmax) && y.xmax>=0;
            struct KvSure *u = ok ? malloc(sizeof(struct KvSure)+(size_t)eb) : NULL; ok = ok && u!=NULL;
            if(ok){ u->n=(uint32_t)n; u->cap=(uint32_t)n; u->gs=y.gs; u->xmax=y.xmax; memcpy(&u->xbits, &y.xmax, 4); u->nc=0; u->cl=NULL;
                memcpy(u->e, p+eo, (size_t)eb);
                for(size_t i=0;i<n && ok;i++) ok = isfinite(u->e[i]) && u->e[i]>=0;
                if(ok && y.nc){ u->cl=malloc((size_t)cb); ok = u->cl!=NULL;
                    if(ok){ memcpy(u->cl, p+co, (size_t)cb); u->nc=y.nc; }
                    for(uint32_t i=0;i<y.nc && ok;i++) ok = u->cl[i].row<n && u->cl[i].d>=0 && (size_t)u->cl[i].d<D && isfinite(u->cl[i].rd) && isfinite(u->cl[i].e2) && u->cl[i].e2>=0; }
                if(ok) v->sure=u; else { free(u->cl); free(u); } }
        }
        if(ok){ uint32_t bits=1; while((1u<<bits) < (uint32_t)n*2u) bits++; ok = h_rebuild(v, bits)==0; }   /* ids to rows: for kci_vec_search_exact_filtered with few ids */
        if(!ok){ kci_vec_free(v); return NULL; }
        v->flatn=(uint32_t)n; }
    return v;
}

KciVec *kci_vec_attach(const char *path){
    if(!path) return NULL;
    int fd=kv_open_rd(path); if(fd<0) return NULL;
    struct stat st;
    if(fstat(fd,&st)!=0 || st.st_size<(off_t)sizeof(KvImg)){ close(fd); return NULL; }
    size_t len=(size_t)st.st_size;
    void *p=mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if(!p || p==(void*)-1) return NULL;
    KciVec *v=kci_vec_attach_mem(p, len);
    if(!v){ munmap(p,len); return NULL; }
    v->img_mmap=1;
    return v;
}
/* lane sj of block src into lane dj of block dst (table codes or low-rank coefficients) */
static void kv_block_copy(const struct KvIvf *f, uint8_t *dst, uint32_t dj, const uint8_t *src, uint32_t sj){
    if(!f->lr){
        for(int m=0;m<f->M;m++){ uint8_t s=src[(size_t)m*16+(sj&15)]; uint8_t cd = sj<16 ? (s&0x0F) : (s>>4);
            uint8_t *byte=dst+(size_t)m*16+(dj&15);
            *byte = dj<16 ? (uint8_t)((*byte&0xF0)|cd) : (uint8_t)((*byte&0x0F)|(cd<<4)); }
    } else {
        for(int k=0;k<f->lr;k++) ((int8_t*)dst)[((size_t)(k>>2)*32+dj)*4+(k&3)] = ((const int8_t*)src)[((size_t)(k>>2)*32+sj)*4+(k&3)];
        ((int32_t*)(dst+(size_t)f->lr*32))[dj] = ((const int32_t*)(src+(size_t)f->lr*32))[sj];
    }
}

int kci_vec_attach_ids(KciVec *v){
    if(!v) return -1;
    if(v->hval || v->count==0) return 0;
    uint32_t bits=1; while((1u<<bits) < v->count*2u) bits++;
    return h_rebuild(v, bits)==0 ? 0 : -1;
}
KciVec *kci_vec_thaw(const KciVec *a){
    if(!a || !a->img) return NULL;
    size_t D=(size_t)a->dim, n=a->count;
    KciVec *v=kci_vec_new(a->dim, a->M, a->efc); if(!v) return NULL;
    v->building=0; v->keepf = a->vf ? 1 : 0;
    if(a->l2){ v->l2=a->l2; v->udim=a->udim; v->l2s=a->l2s; v->l2lam=a->l2lam; v->l2ab=a->l2ab; v->l2M2=a->l2M2; v->l2me=a->l2me; v->l2fin=1;
        v->clr=a->clr; v->cllam=a->cllam; v->clab=a->clab; v->clM2=a->clM2; }
    int ok = kci_vec_reserve(v, n ? (uint32_t)n : 1)==0;
    if(ok && a->ipm){ v->ipm=malloc((size_t)a->udim*sizeof(float)); ok = v->ipm!=NULL; if(ok) memcpy(v->ipm, a->ipm, (size_t)a->udim*sizeof(float)); }
    if(ok){
        memcpy(v->vid, a->vid, n*sizeof(uint64_t)); memcpy(v->vq, a->vq, n*D);
        if(a->vf) memcpy(v->vf, a->vf, n*D*sizeof(float));
        v->count=(uint32_t)n; v->gs=a->gs;
        v->dead=calloc(v->cap,1); ok = v->dead!=NULL;
        if(ok){ memcpy(v->dead, a->dead, n); v->ndead=a->ndead; v->gcap=v->cap; }
    }
    const struct KvIvf *s=a->ivf;
    if(ok && s){
        struct KvIvf *f=calloc(1,sizeof *f); ok = f!=NULL;
        if(ok){
            *f=*s; f->ro=0; f->far=NULL; f->farbit=NULL; f->nfar=f->farbn=0; f->R=NULL; f->cent1=NULL; f->cent=NULL; f->pq=NULL; f->c8=NULL; f->c8sum=NULL; f->lists=NULL; f->arena=NULL; f->arena_ids=NULL;
            f->cent=malloc((size_t)f->nlist*D*sizeof(float)); f->pq=malloc((size_t)(f->M+1)*32*sizeof(float));
            f->lists=calloc((size_t)f->nlist, sizeof(KvList));
            uint32_t *cnt=malloc((size_t)f->nlist*sizeof(uint32_t));
            ok = f->cent && f->pq && f->lists && cnt;
            if(ok){ memcpy(f->cent, s->cent, (size_t)f->nlist*D*sizeof(float)); memcpy(f->pq, s->pq, (size_t)f->M*32*sizeof(float)); }
            if(ok && f->d1){ f->R=malloc(D*(size_t)f->d1*sizeof(float)); f->cent1=malloc((size_t)f->nlist*f->d1*sizeof(float)); ok = f->R && f->cent1;
                if(ok){ memcpy(f->R, s->R, D*(size_t)f->d1*sizeof(float)); memcpy(f->cent1, s->cent1, (size_t)f->nlist*f->d1*sizeof(float)); } }
            if(ok){ for(int c=0;c<f->nlist;c++) cnt[c]=s->lists[c].n; ok = kv_ivf_arena(f, cnt)==0; }
            size_t ub=(size_t)(f->lr/16)*f->LD4*64;
            for(int c=0; ok && c<f->nlist; c++){ KvList *L=&f->lists[c]; const KvList *S=&s->lists[c]; uint32_t b=(S->n+31)/32;
                if(b){ memcpy(L->codes, S->codes, (size_t)b*f->bb); memcpy(L->ids, S->ids, (size_t)b*32*sizeof(uint32_t)); }
                L->n=S->n;
                if(f->lr){ L->U=malloc(ub); L->usum=malloc((size_t)f->lr*sizeof(int32_t)); ok = L->U && L->usum;
                    if(ok){ memcpy(L->U, S->U, ub); memcpy(L->usum, S->usum, (size_t)f->lr*sizeof(int32_t)); L->uscale=S->uscale; L->cscale=S->cscale; } } }
            free(cnt);
            if(ok) for(int c=0;c<f->nlist;c++) kv_list_squeeze(f, &f->lists[c]);
            if(ok){ f->nmax=s->nmax; ok = kv_ivf_derive(f, (int)D)==0 && kv_ivf_far(v, f)==0; }
            if(ok){ v->ivf=f; v->ivf_dp=f->dp; v->ivf_avqt=f->avqt; } else kv_ivf_free(f);
        }
    }
    if(ok){ uint32_t bits=1; while((1u<<bits) < v->count*2u) bits++; ok = h_rebuild(v, bits)==0; }
    if(!ok){ kci_vec_free(v); return NULL; }
    if(KV_FLAT(a)) v->flatn=v->count;
    return v;
}

int64_t kci_vec_squeeze(KciVec *v){
    if(!v || KV_RO(v)) return -1;
    kv_sure_drop(v);
    if(v->built || !v->ivf) return -2;
    if(v->ndead==0 || !v->dead) return 0;
    struct KvIvf *f=v->ivf; size_t D=(size_t)v->dim; uint32_t n=v->count, live=0;
    uint32_t *map=malloc((size_t)n*sizeof(uint32_t)); uint32_t *cnt=calloc((size_t)f->nlist, sizeof(uint32_t));
    KvList *old=malloc((size_t)f->nlist*sizeof(KvList));
    if(!map || !cnt || !old){ free(map); free(cnt); free(old); return -1; }
    for(uint32_t i=0;i<n;i++) map[i] = v->dead[i] ? UINT32_MAX : live++;
    /* live entries per list, then the lists again in a fresh arena (the old one, and own blocks, wiped) */
    for(int c=0;c<f->nlist;c++){ const KvList *L=&f->lists[c];
        for(uint32_t j=0;j<L->n;j++){ uint32_t r=L->ids[j]; if(r!=UINT32_MAX && r<n && map[r]!=UINT32_MAX) cnt[c]++; } }
    memcpy(old, f->lists, (size_t)f->nlist*sizeof(KvList));
    uint8_t *oa=f->arena; uint32_t *oi=f->arena_ids; f->arena=NULL; f->arena_ids=NULL;
    if(kv_ivf_arena(f, cnt)!=0){ free(f->arena); free(f->arena_ids); f->arena=oa; f->arena_ids=oi;
        memcpy(f->lists, old, (size_t)f->nlist*sizeof(KvList)); free(map); free(cnt); free(old); return -1; }
    f->nmax=0;
    for(int c=0;c<f->nlist;c++){ KvList *L=&f->lists[c]; const KvList *O=&old[c];
        L->U=O->U; L->usum=O->usum; L->uscale=O->uscale; L->cscale=O->cscale;   /* the list's basis stays */
        for(uint32_t j=0;j<O->n;j++){ uint32_t r=O->ids[j]; if(r==UINT32_MAX || r>=n || map[r]==UINT32_MAX) continue;
            uint32_t k=L->n; L->ids[(size_t)k]=map[r];
            kv_block_copy(f, L->codes+(size_t)(k/32)*f->bb, k%32, O->codes+(size_t)(j/32)*f->bb, j%32); L->n++; }
        if(L->n>f->nmax) f->nmax=L->n;
        if(O->capb) kv_wipe(O->codes, (size_t)O->capb*f->bb);
        if(O->own){ free(O->codes); free(O->ids); } }
    free(oa); free(oi); free(old); free(cnt);
    /* rows down into the holes (a row never moves up, so one forward pass), the tail wiped */
    for(uint32_t i=0;i<n;i++){ uint32_t t=map[i]; if(t==UINT32_MAX || t==i) continue;
        memcpy(v->vq+(size_t)t*D, v->vq+(size_t)i*D, D);
        if(v->vf) memcpy(v->vf+(size_t)t*D, v->vf+(size_t)i*D, D*sizeof(float));
        v->vid[t]=v->vid[i]; }
    kv_wipe(v->vq+(size_t)live*D, (size_t)(n-live)*D);
    if(v->vf) kv_wipe(v->vf+(size_t)live*D, (size_t)(n-live)*D*sizeof(float));
    memset(v->dead, 0, n); v->count=live; v->ndead=0;
    free(map);
    { uint32_t bits=1; while((1u<<bits) < v->count*2u) bits++; if(h_rebuild(v, bits)!=0) return -1; }
    return (int64_t)(n-live);
}

KciVec *kci_vec_load_ex(const char *path, const uint8_t *key, int keylen, int lflags){
    FILE *f=kv_fopen(path,"rb");
    if(!f) return NULL;
    KvIO io; memset(&io,0,sizeof io);
    KciVec *v=kv_load(f,key,keylen,&io,lflags);
    memset(&io,0,sizeof io);
    fclose(f);
    return v;
}

/* Reconstruct a float (unit-norm) view of stored vector `i`: the exact float if
 * keep_float is on, else the int8 row dequantized (/127). For queries/probes. */
int kci_vec_plain_bytes(const KciVec *v, uint64_t out[6]){
    if(!v || !out) return -1;
    memset(out, 0, 6*sizeof(uint64_t));
    size_t D=(size_t)v->dim;
    if(v->vq) out[0] += (uint64_t)v->cap*D;
    if(v->vf && !v->vf_mmap) out[1] += (uint64_t)v->cap*D*sizeof(float);
    if(v->vh) out[1] += (uint64_t)v->vhn*KV_VH_RB(v);
    const struct KvIvf *f=v->ivf;
    if(f){
        if(f->lists) for(int c=0;c<f->nlist;c++){ const KvList *L=&f->lists[c];
            out[0] += (uint64_t)L->capb*f->bb;
            if(L->U) out[2] += (uint64_t)(f->lr/16)*f->LD4*64 + (uint64_t)f->lr*sizeof(int32_t); }
        if(f->cent) out[2] += (uint64_t)f->nlist*f->D*sizeof(float);
        if(f->cent1) out[2] += (uint64_t)f->nlist*f->d1*sizeof(float);
        if(f->R) out[2] += (uint64_t)f->D*f->d1*sizeof(float);
        if(f->pq) out[2] += (uint64_t)(f->M+1)*32*sizeof(float);
        if(f->c8) out[2] += (uint64_t)(f->nlistp/16)*f->D4*64 + (uint64_t)f->nlistp*sizeof(int32_t);
    }
    if(v->l0) out[3] += (uint64_t)v->gcap*(v->M0+1)*sizeof(uint32_t) + v->gcap*2u;   /* + level, lock */
    if(v->lu) for(uint32_t i=0;i<v->gN;i++) if(v->lu[i]) out[3] += (uint64_t)v->level[i]*(v->M+1)*sizeof(uint32_t);
    if(v->dead) out[3] += v->gcap;
    if(v->vid) out[4] += (uint64_t)v->cap*sizeof(uint64_t);
    if(v->hkey) out[4] += ((uint64_t)1<<v->hbits)*(sizeof(uint64_t)+sizeof(uint32_t));
    out[5] = out[0]+out[1]+out[2]+out[3]+out[4];
    return 0;
}

int kci_vec_protect(KciVec *v){
    if(!v || KV_RO(v)) return -1;
    int r = 3;                      /* bits that held for every buffer */
    v->protect = 1;
    size_t q_b = (size_t)v->cap * v->dim, ps = kv_pagesz();
#ifndef _WIN32
    /* move vector buffers that are not page-aligned (malloc'd by a build, a reorder or a load) to aligned memory */
    if(v->vq && ((uintptr_t)v->vq % ps)){ int8_t *n = kv_valloc(v, q_b); if(!n) return -1;
        memcpy(n, v->vq, q_b); kv_wipe(v->vq, q_b); kv_rawfree(v, v->vq); v->vq = n; }
    if(v->vf && !v->vf_mmap && ((uintptr_t)v->vf % ps)){ float *n = kv_valloc(v, q_b * sizeof(float)); if(!n) return -1;
        memcpy(n, v->vf, q_b * sizeof(float)); kv_wipe(v->vf, q_b * sizeof(float)); kv_rawfree(v, v->vf); v->vf = n; }
#else
    (void)ps;
#endif
#ifndef _WIN32
    if(v->vh && ((uintptr_t)v->vh % ps)){ size_t hb=(size_t)v->vhn*KV_VH_RB(v); uint16_t *n = kv_valloc(v, hb); if(!n) return -1;
        memcpy(n, v->vh, hb); kv_wipe(v->vh, hb); free(v->vh); v->vh = n; }
#endif
    if(v->vh) r &= kv_protect_region(v->vh, (size_t)v->vhn*KV_VH_RB(v));
    if(v->vq) r &= kv_protect_region(v->vq, q_b);
    if(v->vf && !v->vf_mmap) r &= kv_protect_region(v->vf, q_b * sizeof(float));
    if(v->ivf && v->ivf->arena){ struct KvIvf *f = v->ivf; size_t ab = 0;   /* the arena: all lists side by side */
        for(int c = 0; c < f->nlist; c++) if(!f->lists[c].own) ab += (size_t)f->lists[c].capb * f->bb;
#ifndef _WIN32
        if(ab && ((uintptr_t)f->arena % ps)){
            uint8_t *na = kv_valloc(v, ab);
            if(na){ memcpy(na, f->arena, ab);
                for(int c = 0; c < f->nlist; c++){ KvList *L = &f->lists[c];
                    if(!L->own && L->codes) L->codes = na + (L->codes - f->arena); }
                kv_wipe(f->arena, ab); free(f->arena); f->arena = na; }
        }
#endif
        if(ab) r &= kv_protect_region(f->arena, ab);
        for(int c = 0; c < f->nlist; c++){ KvList *L = &f->lists[c];   /* lists grown out of the arena: best effort */
            if(L->own && L->codes) kv_protect_region(L->codes, (size_t)L->capb * f->bb); } }
    return r;
}

int kci_vec_set_float(KciVec *v, uint64_t id, const float *vec){
    if(!v || !vec || !v->keepf || !v->vf || v->vf_mmap || KV_RO(v) || !kv_finite_vec(v, vec) || !kv_l2_fits(v, vec)) return -1;
    uint32_t i = h_get(v, id);
    if(i==KV_HEMPTY || i>=v->count) return -1;
    store_float_norm(v, i, vec);
    return 0;
}

int kci_vec_get_float(const KciVec *v, uint32_t i, float *out){
    if(!v || i>=v->count || v->so) return -1;
    if(v->l2){
        const float *r = v->keepf && v->vf ? v->vf+(size_t)i*v->dim : NULL;
        if(r && !v->l2fin){ memcpy(out, r, (size_t)v->udim*sizeof(float)); return 0; }
        double f = sqrt(v->l2M2)/v->l2s;
        if(r){ for(int d=0;d<v->udim;d++) out[d]=(float)(r[d]*f + (v->ipm ? v->ipm[d] : 0.0f)); return 0; }
        if(KV_CL(v)) f = sqrt((double)v->clM2)*(double)v->clr/(double)v->l2s;
        if(v->built && v->gs>0){ const int8_t *c=vrow(v,i); for(int d=0;d<v->udim;d++) out[d]=(float)(c[d]/v->gs*f + (v->ipm ? v->ipm[d] : 0.0f)); return 0; }
        return -1; }
    if(v->keepf && v->vf){ memcpy(out, v->vf+(size_t)i*v->dim, (size_t)v->dim*sizeof(float)); return 0; }
    if(v->built && v->gs>0){ const int8_t *c=vrow(v,i); float inv=1.0f/v->gs; for(int d=0;d<v->dim;d++) out[d]=c[d]*inv; return 0; }
    return -1;
}

static int kci_vec_search_r_0(KciVecSearcher *s, const float *query, int k, int ef, uint64_t *out_ids, float *out_scores){
    if(s && s->v->so) return -1;
    double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    int r=kv_search_r_(s, query, k, ef, out_ids, out_scores);
    if(t && KV_CL(s->v)) kv_sc8=1;
    if(t) kv_l2_scores(s->v, r, out_scores, qn2);
    return r;
}
static int kci_vec_search_rerank_0(KciVecSearcher *s, const float *query, int k, int ef, int rerank_n,
                          uint64_t *out_ids, float *out_scores){
    double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    int r=kv_search_rerank_(s, query, k, ef, rerank_n, out_ids, out_scores);
    if(t) kv_l2_scores(s->v, r, out_scores, qn2);
    return r;
}
static int kci_vec_search_filtered_0(KciVecSearcher *s, const float *query, int k, int ef, int rerank_n,
                            KciVecFilter filt, void *ctx, uint64_t *out_ids, float *out_scores){
    double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    int r=kv_search_filtered_(s, query, k, ef, rerank_n, filt, ctx, out_ids, out_scores);
    if(t) kv_l2_scores(s->v, r, out_scores, qn2);
    return r;
}
static int kci_vec_search_ivf_0(KciVecSearcher *s, const float *query, int k, int nprobe, int rerank_n,
                       uint64_t *out_ids, float *out_scores){
    double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    int r=kv_search_ivf_(s, query, k, nprobe, rerank_n, out_ids, out_scores);
    if(t) kv_l2_scores(s->v, r, out_scores, qn2);
    return r;
}
static int kci_vec_search_exact_0(KciVec *v, const float *query, int k, int threads, KciVecFilter filt, void *fctx, uint64_t *out_ids, float *out_scores){
    if(v && v->so && !v->vh && !(v->keepf && v->vf)) return -1;
    if(v && v->l2){
        if(kv_l2_fin(v)!=0) return -1;
        float *b=malloc((size_t)v->dim*sizeof(float)); if(!b) return -1;
        double qn2=kv_l2_query(v, query, b);
        int r=kv_search_exact_(v, b, k, threads, filt, fctx, out_ids, out_scores);
        kv_l2_scores(v, r, out_scores, qn2);
        kv_wipe(b, (size_t)v->dim*sizeof(float)); free(b);
        return r; }
    return kv_search_exact_(v, query, k, threads, filt, fctx, out_ids, out_scores);
}
int kci_vec_score_exact(KciVec *v, const float *query, const float *xs, int n, float *out_scores){
    if(!v || !query || n<0 || (n>0 && (!xs || !out_scores))) return -1;
    if(v->so || !v->keepf || !v->vf || v->vh) return -1;
    if(v->l2 && kv_l2_fin(v)!=0) return -1;
    if(!kv_finite_vec(v, query)) return -1;
    const int ud = v->l2 ? v->udim : v->dim;
    float *b=malloc((size_t)v->dim*sizeof(float)), *qf=malloc((size_t)v->dim*sizeof(float)), *row=malloc((size_t)v->dim*sizeof(float));
    char *bad = n ? calloc((size_t)n, 1) : NULL;
    if(!b || !qf || !row || (n && !bad)){ free(b); free(qf); free(row); free(bad); return -1; }
    double qn2=0;
    if(v->l2){ qn2=kv_l2_query(v, query, b); l2norm(v->dim, b, qf); }
    else l2norm(v->dim, query, qf);
    int nbad=0;
    for(int i=0;i<n;i++){ const float *x=xs+(size_t)i*ud; double val;
        if(!kv_finite_vec(v, x) || (v->l2 && !kv_l2_fits(v, x))){ bad[i]=1; nbad++; out_scores[i]=0; continue; }
        if(v->l2) kv_l2_row(v, x, row); else l2norm(v->dim, x, row);
        (void)kv_dscore_x(v, qf, row, &val); out_scores[i]=(float)val; }
    if(v->l2) kv_l2_scores(v, n, out_scores, qn2);
    for(int i=0;i<n;i++) if(bad[i]) out_scores[i]=NAN;
    kv_wipe(b, (size_t)v->dim*sizeof(float)); kv_wipe(qf, (size_t)v->dim*sizeof(float)); kv_wipe(row, (size_t)v->dim*sizeof(float));
    free(b); free(qf); free(row); free(bad);
    return nbad;
}


/* si / mean / sis (kci_vec_learn_pack): the lists' vectors themselves, in list order, as int8 rows of (row - mean) * sis */
struct KvQl { int C, D; float *cen; uint32_t *off, *rows; uint32_t gen; int8_t *si; float *mean; float sis; int sdim;
              int S; float *pcen; uint32_t *poff, *pmem;
              uint32_t hot; };
static void kv_ql_free(struct KvQl *g){ if(!g) return;
    if(g->si && g->off) kv_wipe(g->si, ((size_t)g->off[g->C]+g->hot)*g->sdim);      /* vectors: wiped like the rows */
    free(g->cen); free(g->off); free(g->rows); free(g->si); free(g->mean); free(g->pcen); free(g->poff); free(g->pmem); free(g); }
typedef struct { uint32_t c, r; } KvQlP;
static int kv_qlp_cmp(const void *a, const void *b){ const KvQlP *x=a, *y=b;
    return x->c<y->c ? -1 : x->c>y->c ? 1 : (x->r<y->r ? -1 : x->r>y->r); }
static int kv_qlf_cmp(const void *a, const void *b){ const KvQlP *x=a, *y=b;   /* c = count here: most frequent first, then by row */
    return x->c>y->c ? -1 : x->c<y->c ? 1 : (x->r<y->r ? -1 : x->r>y->r); }

int kci_vec_learn(KciVec *v, const float *queries, uint32_t nq, const uint64_t *answers, int per_query,
                  int nclusters, int list_cap, int threads, float *out_top5){
    if(!v || !queries || !answers || nq==0 || per_query<=0 || KV_RO(v) || (!v->built && !v->ivf) || !v->hval) return -1;
    int D=kci_vec_dim(v), T=default_threads(threads);
    if(nclusters<=0) nclusters=1024;
    if((uint32_t)nclusters>nq) nclusters=(int)nq;
    if(list_cap<=0) list_cap=4000;
    int C=nclusters, ok=0;
    struct KvQl *g=calloc(1,sizeof *g);
    int big = (size_t)nq > (size_t)64*nclusters;
    float *U = big ? NULL : malloc((size_t)nq*D*sizeof(float)), *samp=NULL; int *as=malloc((size_t)nq*sizeof(int));
    KvQlP *pr=malloc((size_t)nq*per_query*sizeof(KvQlP)), *fr=NULL; uint32_t *cnt=NULL;
    if(!g || (!big && !U) || !as || !pr) goto done;
    g->C=C; g->D=D; g->cen=malloc((size_t)C*D*sizeof(float)); g->off=calloc((size_t)C+1,sizeof(uint32_t));
    if(!g->cen || !g->off) goto done;
    if(U) for(uint32_t i=0;i<nq;i++) l2norm(D, queries+(size_t)i*D, U+(size_t)i*D);
    { size_t ns=nq; const float *TR=U;                    /* centroids from at most 64 queries per cluster, evenly taken */
      if(big){ ns=(size_t)64*C; samp=malloc(ns*D*sizeof(float)); if(!samp) goto done;
          for(size_t i=0;i<ns;i++) l2norm(D, queries+(size_t)((double)i*nq/ns)*D, samp+i*D); TR=samp; }
      if(kv_kmeans_sph(TR, ns, D, C, 15, T, g->cen)!=0) goto done; }
    { KvKm km={U ? U : queries,nq,D,C,g->cen,as,NULL,0}; kv_par(nq,T,kv_km_assign,&km); }
    if(C>=64){ int S=(int)lrint(sqrt((double)C)); int *pa=malloc((size_t)C*sizeof(int));
        g->pcen=malloc((size_t)S*D*sizeof(float)); g->poff=calloc((size_t)S+1,sizeof(uint32_t)); g->pmem=malloc((size_t)C*sizeof(uint32_t));
        if(pa && g->pcen && g->poff && g->pmem && kv_kmeans_sph(g->cen,(size_t)C,D,S,15,1,g->pcen)==0){
            KvKm km={g->cen,(size_t)C,D,S,g->pcen,pa,NULL,0}; kv_km_assign(&km,0,(size_t)C);
            for(int c=0;c<C;c++) g->poff[pa[c]+1]++;
            for(int p=0;p<S;p++) g->poff[p+1]+=g->poff[p];
            uint32_t *fill=calloc((size_t)S,sizeof(uint32_t));
            if(fill){ for(int c=0;c<C;c++) g->pmem[g->poff[pa[c]]+fill[pa[c]]++]=(uint32_t)c; g->S=S; free(fill); } }
        free(pa); }
    size_t np=0;
    for(uint32_t i=0;i<nq;i++) for(int k=0;k<per_query;k++){ uint32_t r=h_get(v, answers[(size_t)i*per_query+k]);
        if(r==KV_HEMPTY || r>=v->count) continue;        /* an answer that is not (or no longer) in the index */
        pr[np].c=(uint32_t)as[i]; pr[np].r=r; np++; }
    if(np==0) goto done;
    qsort(pr, np, sizeof(KvQlP), kv_qlp_cmp);
    size_t mxc=0; for(size_t i=0,j;i<np;i=j){ for(j=i;j<np && pr[j].c==pr[i].c;) j++; if(j-i>mxc) mxc=j-i; }
    g->rows=malloc((np+(size_t)v->count/4+1)*sizeof(uint32_t)); fr=malloc(mxc*sizeof(KvQlP)); cnt=calloc(v->count,sizeof(uint32_t));
    if(!g->rows || !fr || !cnt) goto done;
    uint32_t tot=0; size_t a=0;
    for(int c=0;c<C;c++){ size_t nf=0;
        while(a<np && pr[a].c==(uint32_t)c){ size_t b=a; while(b<np && pr[b].c==(uint32_t)c && pr[b].r==pr[a].r) b++;
            fr[nf].c=(uint32_t)(b-a); fr[nf].r=pr[a].r; nf++; cnt[pr[a].r]+=(uint32_t)(b-a); a=b; }
        qsort(fr, nf, sizeof(KvQlP), kv_qlf_cmp);
        if(nf>(size_t)list_cap) nf=(size_t)list_cap;
        for(size_t i=0;i<nf;i++) g->rows[tot++]=fr[i].r;
        g->off[c+1]=tot; }
    if(out_top5){
        uint32_t n=v->count, m=n/20 ? n/20 : 1; double all=0, top=0;
        for(uint32_t i=0;i<n;i++) all+=cnt[i];
        /* the m largest counts: counting sort over the count values is overkill; partial selection by threshold search */
        uint32_t lo=0, hi=0; for(uint32_t i=0;i<n;i++) if(cnt[i]>hi) hi=cnt[i];
        while(lo<hi){ uint32_t mid=lo+(hi-lo+1)/2, c2=0; for(uint32_t i=0;i<n;i++) if(cnt[i]>=mid) c2++; if(c2>=m) lo=mid; else hi=mid-1; }
        uint32_t taken=0; for(uint32_t i=0;i<n;i++) if(cnt[i]>lo){ top+=cnt[i]; taken++; }
        top += (double)(m>taken ? m-taken : 0)*lo;
        *out_top5 = all>0 ? (float)(top/all) : 0.0f; }
    { uint32_t n=v->count, hc=n/4 ? n/4 : 1, nh=0; KvQlP *hp=malloc((size_t)n*sizeof(KvQlP));
      if(hp){ for(uint32_t i=0;i<n;i++) if(cnt[i]){ hp[nh].c=cnt[i]; hp[nh].r=i; nh++; }
          qsort(hp, nh, sizeof(KvQlP), kv_qlf_cmp); if(nh>hc) nh=hc;
          for(uint32_t i=0;i<nh;i++) g->rows[tot+i]=hp[i].r;
          g->hot=nh; free(hp); } }
    { uint32_t *sh=realloc(g->rows,((size_t)tot+g->hot+1)*sizeof(uint32_t)); if(sh) g->rows=sh; }
    g->gen=v->rowgen;
    kv_ql_free(v->ql); v->ql=g; g=NULL; ok=1;
done:
    kv_ql_free(g); free(U); free(samp); free(as); free(pr); free(fr); free(cnt);
    return ok ? 0 : -1;
}
int kci_vec_has_learned(const KciVec *v){ return v && v->ql && v->ql->gen==v->rowgen; }
int kci_vec_searcher_set_learned_seeds(KciVecSearcher *s, int best){ if(!s || best<0) return -1; s->lseedR=best; return 0; }
int kci_vec_searcher_set_learned_pages(KciVecSearcher *s, int pages){ if(!s || pages<0) return -1; s->lpages=pages; return 0; }
int kci_vec_searcher_set_learned_hot(KciVecSearcher *s, int rows){ if(!s || rows<0) return -1; s->lhot=rows; return 0; }

int kci_vec_learn_pack(KciVec *v){
    if(!v || !v->ql || v->ql->gen!=v->rowgen || !v->vf || KV_RO(v)) return -1;
    struct KvQl *g=v->ql; int D=v->dim; uint32_t N=v->count, tot=g->off[g->C]+g->hot;
    if(tot==0 || N==0) return -1;
    double *acc=calloc((size_t)D,sizeof(double)); float *mean=malloc((size_t)D*sizeof(float)), *smp=NULL;
    int8_t *si=NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(KV_QL_NOHUGE)
    { size_t al=(size_t)2<<20, sz=(((size_t)tot*D)+al-1)/al*al; void *pp=NULL;
      if(posix_memalign(&pp,al,sz)==0){ madvise(pp,sz,MADV_HUGEPAGE); si=pp; } }
#endif
    if(!si) si=malloc((size_t)tot*D);
    if(!acc || !mean || !si){ free(acc); free(mean); free(si); return -1; }
    for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*D; for(int d=0;d<D;d++) acc[d]+=r[d]; }
    for(int d=0;d<D;d++) mean[d]=(float)(acc[d]/N);
    /* scale: the 99.9th percentile of |row - mean| over a sample of the listed rows' components; the rest saturates */
    size_t ns = (size_t)tot*D < 400000 ? (size_t)tot*D : 400000; smp=malloc(ns*sizeof(float));
    if(!smp){ free(acc); free(mean); free(si); return -1; }
    { uint64_t rs=0x9E3779B97F4A7C15ULL; for(size_t i=0;i<ns;i++){ uint32_t e=(uint32_t)(kv_rng(&rs)%tot); int d=(int)(kv_rng(&rs)%(uint64_t)D);
          smp[i]=fabsf(v->vf[(size_t)g->rows[e]*D+d]-mean[d]); } }
    qsort(smp, ns, sizeof(float), cmpf);
    float p=smp[(size_t)(0.999*(double)(ns-1))], sis = p>1e-20f ? 127.0f/p : 1.0f;
    for(uint32_t e=0;e<tot;e++){ const float *r=v->vf+(size_t)g->rows[e]*D; int8_t *o=si+(size_t)e*D;
        for(int d=0;d<D;d++){ float x=(r[d]-mean[d])*sis; o[d]=(int8_t)(x>127.0f ? 127 : x<-127.0f ? -127 : lrintf(x)); } }
    free(acc); free(smp);
    if(g->si) kv_wipe(g->si, (size_t)tot*g->sdim);
    free(g->si); free(g->mean); g->si=si; g->mean=mean; g->sis=sis; g->sdim=D;
    return 0;
}

static int kv_search_learned_(KciVecSearcher *s, const float *uq, const float *query, int k, int ncl, int per_list, int ef,
                              uint64_t *out_ids, float *out_scores){
    KciVec *v=s->v; struct KvQl *g=v->ql;
    if(!v->keepf || !v->vf) return -1;
    if(k<1) k=1;
    if(ncl<1) ncl=1;
    if(ncl>64) ncl=64;
    if(ncl>g->C) ncl=g->C;
    if(per_list<1) per_list=1;
    int top[64]; float ts[64]; int nt=0, D=g->D;
#define KV_QL_TOP(c_, sc_) do{ float sc=(sc_); if(nt<ncl || sc>ts[nt-1]){ int j = nt<ncl ? nt++ : nt-1; \
        while(j>0 && ts[j-1]<sc){ ts[j]=ts[j-1]; top[j]=top[j-1]; j--; } ts[j]=sc; top[j]=(int)(c_); } }while(0)
    if(s->lpages>0 && g->S>0 && s->lpages<g->S){
        int pg[64]; float ps[64]; int np=0, P=s->lpages>64 ? 64 : s->lpages;
        for(int p=0;p<g->S;p++){ float sc=fdot(D,uq,g->pcen+(size_t)p*D);
            if(np<P || sc>ps[np-1]){ int j = np<P ? np++ : np-1; while(j>0 && ps[j-1]<sc){ ps[j]=ps[j-1]; pg[j]=pg[j-1]; j--; } ps[j]=sc; pg[j]=p; } }
        for(int i=0;i<np;i++) for(uint32_t m=g->poff[pg[i]]; m<g->poff[pg[i]+1]; m++){ uint32_t c=g->pmem[m]; KV_QL_TOP(c, fdot(D,uq,g->cen+(size_t)c*D)); }
    } else
    for(int c=0;c<g->C;c++) KV_QL_TOP(c, fdot(D,uq,g->cen+(size_t)c*D));     /* the query's length does not change the order */
#undef KV_QL_TOP
    uint32_t lo[65], ln[65]; int nl=0;                   /* the stretches of g->rows to read: list prefixes, then the hot rows */
    for(int t=0;t<nt;t++){ uint32_t o=g->off[top[t]], len=g->off[top[t]+1]-o; lo[nl]=o; ln[nl++] = len>(uint32_t)per_list ? (uint32_t)per_list : len; }
    if(s->lhot>0 && g->hot){ lo[nl]=g->off[g->C]; ln[nl++] = (uint32_t)s->lhot<g->hot ? (uint32_t)s->lhot : g->hot; }
    size_t need=0; for(int t=0;t<nl;t++) need+=ln[t];
    if((size_t)s->lseedcap<need){ uint32_t *nb=realloc(s->lseed,(need+64)*sizeof(uint32_t)); if(!nb) return -1; s->lseed=nb; s->lseedcap=(int)(need+64); }
    if(scr_fit(&s->s, v->gN>v->count ? v->gN : v->count)!=0) return -1;
    scr_next(&s->s);
    int ns=0;
    int packed_seeds = ef>0 && s->lseedR>0 && g->si && g->sdim==v->dim;
    if(ef>=0 && !packed_seeds) for(int t=0;t<nl;t++){ const uint32_t *l=g->rows+lo[t]; uint32_t len=ln[t];
        for(uint32_t i=0;i<len;i++){ uint32_t r=l[i]; if(r<v->count && !visited(&s->s,r)) s->lseed[ns++]=r; } }
    int pscan = ef<0 ? -ef : (ef>0 && s->lseedR>0 && g->si && g->sdim==v->dim) ? s->lseedR : 0;
    if(ef<0 && (!g->si || g->sdim!=v->dim)) return -2;
    if(pscan){
        int R=pscan, dim=v->dim; if(R<k) R=k; if(R>4096) R=4096;
        if(R>s->s.tmpcap){ He *nt2=realloc(s->s.tmp,sizeof(He)*(size_t)R); if(!nt2) return -1; s->s.tmp=nt2; s->s.tmpcap=R; }
        if(!s->lq8){ s->lq8=malloc((size_t)dim+64); if(!s->lq8) return -1; }
        enc_query(v, query, s->qf, s->q);
        { float qm=0; for(int d=0;d<dim;d++){ float a=fabsf(s->qf[d]); if(a>qm) qm=a; }
          float qs = qm>0 ? 127.0f/qm : 1.0f; for(int d=0;d<dim;d++) s->lq8[d]=(int8_t)lrintf(s->qf[d]*qs); }
        He *h=s->s.tmp; int hn=0;                         /* min-heap on the integer score (kept in d), the R largest */
        for(int t=0;t<nl;t++){ uint32_t o=lo[t], len=ln[t];
            const uint32_t *l=g->rows+o; const int8_t *rows=g->si+(size_t)o*dim;
            for(uint32_t i=0;i<len;i++){ uint32_t r=l[i]; if(r>=v->count || visited(&s->s,r)) continue;
                float sc=(float)sdot(v, s->lq8, rows+(size_t)i*dim);
                if(hn<R){ int j=hn++; while(j>0){ int pp=(j-1)/2; if(h[pp].d<=sc) break; h[j]=h[pp]; j=pp; } h[j].d=sc; h[j].id=r; }
                else if(sc>h[0].d){ int j=0; for(;;){ int c=2*j+1; if(c>=R) break; if(c+1<R && h[c+1].d<h[c].d) c++; if(h[c].d>=sc) break; h[j]=h[c]; j=c; }
                    h[j].d=sc; h[j].id=r; } } }
        if(ef<0){                                        /* ... and scored exactly */
            for(int i=0;i<hn;i++) __builtin_prefetch(v->vf+(size_t)h[i].id*dim);
            for(int i=0;i<hn;i++) h[i].d=-fdot(dim, s->qf, v->vf+(size_t)h[i].id*dim);
            kv_refine_close(v, s->qf, h, hn, k);
            return emit_topk(v, h, hn, k, 1.0f, out_ids, out_scores); }
        if((size_t)s->lseedcap<(size_t)hn){ uint32_t *nb=realloc(s->lseed,((size_t)hn+64)*sizeof(uint32_t)); if(!nb) return -1; s->lseed=nb; s->lseedcap=hn+64; }
        for(int i=0;i<hn;i++) s->lseed[i]=h[i].id;
        ns=hn; }
    if(ef==0){                                           /* the lists alone, scored exactly */
        if(ns>s->s.tmpcap){ He *nt2=realloc(s->s.tmp,sizeof(He)*(size_t)ns); if(!nt2) return -1; s->s.tmp=nt2; s->s.tmpcap=ns; }
        enc_query(v, query, s->qf, s->q);
        He *t=s->s.tmp; const int dim=v->dim;
        for(int i=0;i<ns;i++){ uint32_t r=s->lseed[i];
            if(i+4<ns) __builtin_prefetch(v->vf+(size_t)s->lseed[i+4]*dim);
            t[i].id=r; t[i].d=-fdot(dim, s->qf, v->vf+(size_t)r*dim); }
        kv_refine_close(v, s->qf, t, ns, k);
        return emit_topk(v, t, ns, k, 1.0f, out_ids, out_scores); }
    if(!v->built) return -1;                             /* seeds for the graph */
    s->s.seeds=s->lseed; s->s.nseeds=ns;
    int r=kv_search_rerank_(s, query, k, ef, ef, out_ids, out_scores);
    s->s.seeds=NULL; s->s.nseeds=0;
    return r;
}
static int kci_vec_search_learned_0(KciVecSearcher *s, const float *query, int k, int nclusters, int per_list, int ef,
                           uint64_t *out_ids, float *out_scores){
    if(!s || !query || !out_ids || s->v->so) return -1;
    if(!s->v->ql || s->v->ql->gen!=s->v->rowgen) return -2;
    const float *uq=query; double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    int r=kv_search_learned_(s, uq, query, k, nclusters, per_list, ef, out_ids, out_scores);
    if(t) kv_l2_scores(s->v, r, out_scores, qn2);
    return r;
}

struct KvVt { uint32_t nq; int per, dim; uint32_t *rows; int8_t *si; float sis; uint32_t gen; size_t n;
    int sd; int8_t *ss; };                           /* the short codes (kci_vec_vote_short): sd bytes per row */
static void kv_vt_free(struct KvVt *g){ if(!g) return;
    if(g->si) kv_wipe(g->si, g->n*(size_t)g->dim);
    if(g->ss) kv_wipe(g->ss, g->n*(size_t)g->sd);
    free(g->rows); free(g->si); free(g->ss); free(g); }
int kci_vec_vote_set(KciVec *v, const uint64_t *answers, uint32_t nq, int per_query){
    if(!v || !answers || nq==0 || per_query<=0 || KV_RO(v) || (!v->built && !v->ivf) || !v->hval || !v->vf || !v->keepf) return -1;
    int D=v->dim; uint32_t N=v->count; if(N==0) return -1;
    struct KvVt *g=calloc(1,sizeof *g); double *acc=calloc((size_t)D,sizeof(double)); float *mean=malloc((size_t)D*sizeof(float)), *smp=NULL;
    if(!g || !acc || !mean){ free(g); free(acc); free(mean); return -1; }
    g->nq=nq; g->per=per_query; g->dim=D; g->n=N; g->rows=malloc((size_t)nq*per_query*sizeof(uint32_t));
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(KV_QL_NOHUGE)
    { size_t al=(size_t)2<<20, sz=(((size_t)N*D)+al-1)/al*al; void *pp=NULL;
      if(posix_memalign(&pp,al,sz)==0){ madvise(pp,sz,MADV_HUGEPAGE); g->si=pp; } }
#endif
    if(!g->si) g->si=malloc((size_t)N*D);
    size_t ns = (size_t)N*D < 400000 ? (size_t)N*D : 400000; smp=malloc(ns*sizeof(float));
    if(!g->rows || !g->si || !smp){ kv_vt_free(g); free(acc); free(mean); free(smp); return -1; }
    for(size_t i=0;i<(size_t)nq*per_query;i++){ uint32_t r=h_get(v, answers[i]); g->rows[i] = (r==KV_HEMPTY || r>=N) ? 0xFFFFFFFFu : r; }
    for(uint32_t i=0;i<N;i++){ const float *r=v->vf+(size_t)i*D; for(int d=0;d<D;d++) acc[d]+=r[d]; }
    for(int d=0;d<D;d++) mean[d]=(float)(acc[d]/N);
    { uint64_t rs=0x9E3779B97F4A7C15ULL; for(size_t i=0;i<ns;i++){ uint32_t e=(uint32_t)(kv_rng(&rs)%N); int d=(int)(kv_rng(&rs)%(uint64_t)D);
          smp[i]=fabsf(v->vf[(size_t)e*D+d]-mean[d]); } }
    qsort(smp, ns, sizeof(float), cmpf);
    float p=smp[(size_t)(0.999*(double)(ns-1))]; g->sis = p>1e-20f ? 127.0f/p : 1.0f;
    for(uint32_t e=0;e<N;e++){ const float *r=v->vf+(size_t)e*D; int8_t *o=g->si+(size_t)e*D;
        for(int d=0;d<D;d++){ float x=(r[d]-mean[d])*g->sis; o[d]=(int8_t)(x>127.0f ? 127 : x<-127.0f ? -127 : lrintf(x)); } }
    free(acc); free(mean); free(smp);
    g->gen=v->rowgen; kv_vt_free(v->vt); v->vt=g;
    return 0;
}
int kci_vec_vote_short(KciVec *v, const uint64_t *ids, const float *rows, uint32_t n, int sdim){
    if(!v || !ids || !rows || sdim<1 || sdim>4096 || !v->vt || v->vt->gen!=v->rowgen || n!=v->count || (size_t)n!=v->vt->n) return -1;
    struct KvVt *g=v->vt; uint32_t N=n; int D=sdim;
    double *acc=calloc((size_t)D,sizeof(double)); float *mean=malloc((size_t)D*sizeof(float)), *smp=NULL; int8_t *ss=NULL;
    uint8_t *got=calloc(N,1);
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(KV_QL_NOHUGE)
    { size_t al=(size_t)2<<20, sz=(((size_t)N*D)+al-1)/al*al; void *pp=NULL;
      if(posix_memalign(&pp,al,sz)==0){ madvise(pp,sz,MADV_HUGEPAGE); ss=pp; } }
#endif
    if(!ss) ss=malloc((size_t)N*D);
    size_t ns = (size_t)N*D < 400000 ? (size_t)N*D : 400000; smp=malloc(ns*sizeof(float));
    int ok = acc && mean && ss && smp && got;
    for(uint32_t i=0;ok && i<N;i++){ uint32_t r=h_get(v, ids[i]); if(r==KV_HEMPTY || r>=N || got[r]) ok=0; else got[r]=1; }   /* every row once */
    if(!ok){ free(acc); free(mean); free(ss); free(smp); free(got); return -1; }
    for(uint32_t i=0;i<N;i++){ const float *r=rows+(size_t)i*D; for(int d=0;d<D;d++) acc[d]+=r[d]; }
    for(int d=0;d<D;d++) mean[d]=(float)(acc[d]/N);
    { uint64_t rs=0x9E3779B97F4A7C15ULL; for(size_t i=0;i<ns;i++){ uint32_t e=(uint32_t)(kv_rng(&rs)%N); int d=(int)(kv_rng(&rs)%(uint64_t)D);
          smp[i]=fabsf(rows[(size_t)e*D+d]-mean[d]); } }
    qsort(smp, ns, sizeof(float), cmpf);
    float p=smp[(size_t)(0.999*(double)(ns-1))], sc = p>1e-20f ? 127.0f/p : 1.0f;
    for(uint32_t i=0;i<N;i++){ const float *r=rows+(size_t)i*D; int8_t *o=ss+(size_t)h_get(v, ids[i])*D;
        for(int d=0;d<D;d++){ float x=(r[d]-mean[d])*sc; o[d]=(int8_t)(x>127.0f ? 127 : x<-127.0f ? -127 : lrintf(x)); } }
    free(acc); free(mean); free(smp); free(got);
    if(g->ss){ kv_wipe(g->ss, g->n*(size_t)g->sd); free(g->ss); }
    g->ss=ss; g->sd=D;
    return 0;
}
static int kv_search_voted_(KciVecSearcher *s, const float *query, const float *qshort, int keep, const uint32_t *voters, int nvoters,
                            int k, int rerank, uint64_t *out_ids, float *out_scores);
static int kci_vec_search_voted_0(KciVecSearcher *s, const float *query, const uint32_t *voters, int nvoters, int k, int rerank,
                         uint64_t *out_ids, float *out_scores){
    if(s && s->v->so) return -1;
    return kv_search_voted_(s, query, NULL, 0, voters, nvoters, k, rerank, out_ids, out_scores);
}
static int kci_vec_search_voted_short_0(KciVecSearcher *s, const float *query, const float *qshort, int keep, const uint32_t *voters, int nvoters,
                               int k, int rerank, uint64_t *out_ids, float *out_scores){
    if(!qshort || keep<1 || (s && s->v->so)) return -1;
    return kv_search_voted_(s, query, qshort, keep, voters, nvoters, k, rerank, out_ids, out_scores);
}
static int kv_search_voted_(KciVecSearcher *s, const float *query, const float *qshort, int keep, const uint32_t *voters, int nvoters,
                            int k, int rerank, uint64_t *out_ids, float *out_scores){
    if(!s || !query || !voters || nvoters<=0 || !out_ids) return -1;
    KciVec *v=s->v; struct KvVt *g=v->vt;
    if(!g || g->gen!=v->rowgen) return -2;
    if(qshort && !g->ss) return -2;
    if(!v->keepf || !v->vf || g->dim!=v->dim) return -1;
    double qn2=0; int t=kv_l2_qs(s, &query, &qn2);
    if(k<1) k=1;
    int R=rerank, dim=v->dim; if(R<k) R=k; if(R>4096) R=4096;
    if(scr_fit(&s->s, v->gN>v->count ? v->gN : v->count)!=0) return -1;
    scr_next(&s->s);
    if(R>s->s.tmpcap){ He *nt2=realloc(s->s.tmp,sizeof(He)*(size_t)R); if(!nt2) return -1; s->s.tmp=nt2; s->s.tmpcap=R; }
    if(!s->lq8){ s->lq8=malloc((size_t)dim+64); if(!s->lq8) return -1; }
    enc_query(v, query, s->qf, s->q);
    { float qm=0; for(int d=0;d<dim;d++){ float a=fabsf(s->qf[d]); if(a>qm) qm=a; }
      float qs = qm>0 ? 127.0f/qm : 1.0f; for(int d=0;d<dim;d++) s->lq8[d]=(int8_t)lrintf(s->qf[d]*qs); }
    He *h=s->s.tmp; int hn=0; const int per=g->per;
    if(qshort){                                          /* the union ranked by the short codes; the best `keep` go on */
        int sd=g->sd, K2=keep; if(K2<R) K2=R; if(K2>65536) K2=65536;
        if((size_t)s->lseedcap<(size_t)2*K2+(size_t)sd+64){ uint32_t *nb=realloc(s->lseed,((size_t)2*K2+(size_t)sd+64)*sizeof(uint32_t)); if(!nb) return -1; s->lseed=nb; s->lseedcap=2*K2+sd+64; }
        uint32_t *hid=s->lseed; int32_t *hsc=(int32_t*)(s->lseed+K2); int8_t *q8=(int8_t*)(s->lseed+2*K2); int n2=0;
        { float qm=0; for(int d=0;d<sd;d++){ float a=fabsf(qshort[d]); if(a>qm) qm=a; }
          float qs = qm>0 ? 127.0f/qm : 1.0f; for(int d=0;d<sd;d++) q8[d]=(int8_t)lrintf(qshort[d]*qs); }
        for(int a=0;a<nvoters;a++){ if(voters[a]>=g->nq) continue;
            const uint32_t *l=g->rows+(size_t)voters[a]*per;
            if(a+1<nvoters && voters[a+1]<g->nq) __builtin_prefetch(g->rows+(size_t)voters[a+1]*per);
            for(int i=0;i<per;i++){ uint32_t r=l[i];
                if(i+6<per && l[i+6]<v->count) __builtin_prefetch(g->ss+(size_t)l[i+6]*sd);
                if(r>=v->count || visited(&s->s,r)) continue;
                int32_t sc=sdot_n(sd, q8, g->ss+(size_t)r*sd);
                if(n2<K2){ int j=n2++; while(j>0){ int pp=(j-1)/2; if(hsc[pp]<=sc) break; hsc[j]=hsc[pp]; hid[j]=hid[pp]; j=pp; } hsc[j]=sc; hid[j]=r; }
                else if(sc>hsc[0]){ int j=0; for(;;){ int c=2*j+1; if(c>=K2) break; if(c+1<K2 && hsc[c+1]<hsc[c]) c++; if(hsc[c]>=sc) break; hsc[j]=hsc[c]; hid[j]=hid[c]; j=c; }
                    hsc[j]=sc; hid[j]=r; } } }
        for(int i=0;i<n2;i++){ uint32_t r=hid[i];
            if(i+4<n2){ const int8_t *pf=g->si+(size_t)hid[i+4]*dim; __builtin_prefetch(pf); __builtin_prefetch(pf+64); }
            float sc=(float)sdot(v, s->lq8, g->si+(size_t)r*dim);
            if(hn<R){ int j=hn++; while(j>0){ int pp=(j-1)/2; if(h[pp].d<=sc) break; h[j]=h[pp]; j=pp; } h[j].d=sc; h[j].id=r; }
            else if(sc>h[0].d){ int j=0; for(;;){ int c=2*j+1; if(c>=R) break; if(c+1<R && h[c+1].d<h[c].d) c++; if(h[c].d>=sc) break; h[j]=h[c]; j=c; }
                h[j].d=sc; h[j].id=r; } }
    } else
    for(int a=0;a<nvoters;a++){ if(voters[a]>=g->nq) continue;
        const uint32_t *l=g->rows+(size_t)voters[a]*per;
        if(a+1<nvoters && voters[a+1]<g->nq) __builtin_prefetch(g->rows+(size_t)voters[a+1]*per);
        for(int i=0;i<per;i++){ uint32_t r=l[i];
            if(i+6<per && l[i+6]<v->count){ const int8_t *pf=g->si+(size_t)l[i+6]*dim; __builtin_prefetch(pf); __builtin_prefetch(pf+64); }
            if(r>=v->count || visited(&s->s,r)) continue;
            float sc=(float)sdot(v, s->lq8, g->si+(size_t)r*dim);
            if(hn<R){ int j=hn++; while(j>0){ int pp=(j-1)/2; if(h[pp].d<=sc) break; h[j]=h[pp]; j=pp; } h[j].d=sc; h[j].id=r; }
            else if(sc>h[0].d){ int j=0; for(;;){ int c=2*j+1; if(c>=R) break; if(c+1<R && h[c+1].d<h[c].d) c++; if(h[c].d>=sc) break; h[j]=h[c]; j=c; }
                h[j].d=sc; h[j].id=r; } } }
    for(int i=0;i<hn;i++) __builtin_prefetch(v->vf+(size_t)h[i].id*dim);
    for(int i=0;i<hn;i++) h[i].d=-fdot(dim, s->qf, v->vf+(size_t)h[i].id*dim);
    kv_refine_close(v, s->qf, h, hn, k);
    int r=emit_topk(v, h, hn, k, 1.0f, out_ids, out_scores);
    if(t) kv_l2_scores(v, r, out_scores, qn2);
    return r;
}

uint32_t kci_vec_count(const KciVec *v){ return v ? v->count + (v->tw ? (uint32_t)v->tw->ntw : 0) : 0; }

typedef struct { uint64_t h; uint32_t i; } KvDupKey;
static __thread const int8_t *kv_dup_rows; static __thread int kv_dup_dim;
static int kv_dup_cmp_h(const void *a, const void *b){ uint64_t x=((const KvDupKey*)a)->h, y=((const KvDupKey*)b)->h; return x<y ? -1 : x>y; }
static int kv_dup_cmp_row(const void *a, const void *b){
    uint32_t x=((const KvDupKey*)a)->i, y=((const KvDupKey*)b)->i;
    int c=memcmp(kv_dup_rows+(size_t)x*kv_dup_dim, kv_dup_rows+(size_t)y*kv_dup_dim, (size_t)kv_dup_dim);
    return c ? c : (x<y ? -1 : x>y); }
int kci_vec_dup_stats(const KciVec *v, uint64_t out[8]){
    if(!v || !out || !v->vq || (!v->built && !v->ivf && !KV_FLAT(v))) return -1;
    for(int j=0;j<8;j++) out[j]=0;
    uint32_t N=v->count, n=0; int dim=v->dim;
    KvDupKey *k=(KvDupKey*)malloc(sizeof(KvDupKey)*((size_t)N+1)); if(!k) return -1;
    for(uint32_t i=0;i<N;i++){
        if(v->dead && v->dead[i]) continue;
        const uint8_t *r=(const uint8_t*)v->vq+(size_t)i*dim; uint64_t h=0x9E3779B97F4A7C15ULL; int d=0;
        for(; d+8<=dim; d+=8){ uint64_t w; memcpy(&w, r+d, 8); h=hmix(h^w)+0x9E3779B97F4A7C15ULL; }
        for(; d<dim; d++) h=hmix(h^r[d])+1;
        k[n].h=h; k[n].i=i; n++; }
    qsort(k, n, sizeof(KvDupKey), kv_dup_cmp_h);
    kv_dup_rows=v->vq; kv_dup_dim=dim;
    uint64_t groups=0, in_groups=0, largest=0, over=0;
    for(uint32_t a=0;a<n;){
        uint32_t b=a+1; while(b<n && k[b].h==k[a].h) b++;
        if(b-a>1){
            qsort(k+a, b-a, sizeof(KvDupKey), kv_dup_cmp_row);
            for(uint32_t s=a;s<b;){ uint32_t e=s+1;
                while(e<b && memcmp(v->vq+(size_t)k[s].i*dim, v->vq+(size_t)k[e].i*dim, (size_t)dim)==0) e++;
                if(e-s>1){ uint64_t g=e-s; groups++; in_groups+=g; if(g>largest) largest=g; if(g>(uint64_t)v->M0) over++; }
                s=e; } }
        a=b; }
    free(k);
    out[0]=n; out[1]=groups; out[2]=in_groups; out[3]=largest; out[4]=over; out[5]=(uint64_t)n-in_groups+groups;
    if(v->tw){ out[6]=v->tw->ntw; out[7]=v->tw->rep.n; }
    return 0;
}
int kci_vec_dim(const KciVec *v){ return v ? (v->l2 ? v->udim : v->dim) : 0; }
int kci_vec_is_built(const KciVec *v){ return !v ? 0 : v->built ? v->built : KV_FLAT(v) ? 2 : 0; }
int kci_vec_has_floats(const KciVec *v){ return v && v->keepf && v->vf ? 1 : 0; }
int kci_vec_has_halves(const KciVec *v){ return v && v->vh ? (v->sh ? 3 : v->vhb ? 2 : 1) : 0; }
int kci_vec_exact_by_proof(const KciVec *v){
    return v && !v->so && v->keepf && v->vf && v->vq && kv_sure_on && KV_ROWS_OK(v) && v->gs>0 && v->count>=4096u ? 1 : 0; }

int kci_vec_exact_short_m(const KciVec *v){
    return v && v->sures && v->sures->n==v->count && v->sures->gs==v->gs && kci_vec_exact_by_proof(v) ? v->sures->m : 0; }

#define KV_TW_S(s) ((s) ? (s)->v : NULL), ((s) ? (s)->uniq : 0)
int kci_vec_searcher_set_unique(KciVecSearcher *s, int on){ if(!s) return -1; s->uniq = on?1:0; return 0; }
int kci_vec_searcher_set_filter_fill(KciVecSearcher *s, int on){ if(!s) return -1; s->nofill = on?0:1; return 0; }
static int kv_filt_fill(KciVecSearcher *s, const float *query, int k, int r, KciVecFilter filt, void *ctx,
                        uint64_t *out_ids, float *out_scores){
    if(!s || !filt || r<0 || r>=(k<1?1:k) || s->nofill) return r;
    KciVec *v=s->v;
    if(v->so || !(v->keepf && v->vf)) return r;
    int e=kci_vec_search_exact_0(v, query, k, 1, filt, ctx, out_ids, out_scores);
    return e<0 ? r : e;
}
int kci_vec_set_exact(KciVec *v, int on, int threads){
    if(!v || threads<0) return -1;
    if(on && (v->so || !v->keepf)) return -1;                 /* no floats: the exact score cannot be given */
    v->xact = on ? 1 : 0; v->xthr = threads; return 0; }
int kci_vec_get_exact(const KciVec *v){ return v ? v->xact : 0; }
#define KV_XACT(v) ((v) && (v)->xact && !(v)->so && (v)->keepf && (v)->vf && (v)->count)
int kci_vec_search(KciVec *v, const float *query, int k, int ef, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(KV_XACT(v)){ int e=kci_vec_search_exact(v, query, k, v->xthr, out_ids, out_scores); if(e>=0) return e; }
    kv_tw_depth++; int r=kci_vec_search_0(v, query, k, ef, out_ids, out_scores);
    return kv_tw_out(v, 0, NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_exact(KciVec *v, const float *query, int k, int threads, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(v && v->count==0) return 0;
    kv_tw_depth++; int r=kci_vec_search_exact_0(v, query, k, threads, NULL, NULL, out_ids, out_scores);
    return kv_tw_out(v, 0, NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_exact_filtered(KciVec *v, const float *query, int k, int threads, KciVecFilter filt, void *ctx,
                                  uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(v && v->count==0) return 0;
    if(!filt) return kci_vec_search_exact(v, query, k, threads, out_ids, out_scores);
    KvTwF w={ v, filt, ctx };
    int wrap = v && v->tw && v->tw->ntw && kv_tw_depth==0;
    kv_tw_depth++;
    int r=kci_vec_search_exact_0(v, query, k, threads, wrap ? kv_tw_filt : filt, wrap ? (void*)&w : ctx, out_ids, out_scores);
    return kv_tw_out(v, 0, wrap ? filt : NULL, ctx, r, k, out_ids, out_scores); }
int kci_vec_filter_id_bits(uint64_t id, void *ctx){
    const KciVecIdBits *b=(const KciVecIdBits*)ctx;
    return b && id < b->nbits && ((b->bits[id>>6] >> (id&63)) & 1); }
int kci_vec_filter_id_list(uint64_t id, void *ctx){
    const KciVecIdList *l=(const KciVecIdList*)ctx; uint64_t lo=0, hi=l ? l->n : 0;
    while(lo<hi){ const uint64_t m=lo+(hi-lo)/2; if(l->ids[m]<id) lo=m+1; else hi=m; }
    return l && lo<l->n && l->ids[lo]==id; }

int kci_vec_default_ef(const KciVec *v){ return v ? v->def_ef : 0; }
int kci_vec_ip_long_rows(const KciVec *v){ return v && v->ipl ? (int)v->nipl : 0; }
int kci_vec_default_rerank(const KciVec *v){ return v && v->def_rr ? v->def_ef : 0; }
int kci_vec_set_default_ef(KciVec *v, int ef){ if(!v || ef<0 || ef>32767) return -1; v->def_ef=ef; v->def_rr=0; return 0; }
static float kv_cal_recall(KciVecSearcher *s, const float *q, int S, int ud, int k, int ef, int rr,
                           const uint64_t *tr, const int *tn, const uint64_t *own, uint64_t *got){
    long hit=0, tot=0; int k1=k+1;
    for(int i=0;i<S;i++){
        int n=kci_vec_search_rerank(s, q+(size_t)i*ud, k1, ef, rr>k1 ? rr : k1, got, NULL), m=0;
        if(n>k1) n=k1;
        for(int j=0;j<n && m<tn[i];j++){ if(got[j]==own[i]) continue;
            m++;
            for(int t=0;t<tn[i];t++) if(tr[(size_t)i*k+t]==got[j]){ hit++; break; } }
        tot+=tn[i];
    }
    return tot ? (float)hit/(float)tot : 0;
}
static int kv_calibrate(KciVec *v, const float *queries, int nq, int k, int rerank_n, float target, int samples, int threads, float *out_recall){
    static const int efs[5]={ 200, 400, 800, 1600, 3200 };
    const int nof = !(v && v->keepf && v->vf);
    if(!v || !v->built || v->so || v->count<2) return -1;
    if(nof && (!v->vq || v->vh)) return -1;
    if(queries){ if(nq<8) return -1;
        samples = nq>4096 ? 4096 : nq; }
    if(k<1) k=10;
    if(k>100) k=100;
    if(!(target>0) || target>1) target=0.98f;
    if(samples<=0) samples=128;
    if((uint32_t)samples>v->count) samples=(int)v->count;
    int ud=kci_vec_dim(v), k1=k+1, cap=k1+64, S=0, pick=-1;
    float *q=malloc((size_t)samples*(size_t)ud*sizeof(float));
    uint64_t *tr=malloc((size_t)samples*(size_t)k*sizeof(uint64_t)), *own=malloc((size_t)samples*sizeof(uint64_t)), *got=malloc((size_t)cap*sizeof(uint64_t)*8);
    int *tn=malloc((size_t)samples*sizeof(int));
    KciVecSearcher *s=kci_vec_searcher_new(v);
    if(!q || !tr || !own || !got || !tn || !s) goto done;
    uint64_t x=0x9E3779B97F4A7C15ull;
    if(queries){
        memcpy(q, queries, (size_t)samples*(size_t)ud*sizeof(float));
        for(int i=0;i<samples;i++){
            int n=kci_vec_search_exact(v, q+(size_t)i*ud, k, threads, got, NULL);
            if(n<0) n=0;
            if(n>k) n=k;
            for(int j=0;j<n;j++) tr[(size_t)i*k+j]=got[j];
            own[i]=UINT64_MAX; tn[i]=n; }
        S=samples;
    }
    else for(int tries=0; S<samples && tries<samples*8; tries++){
        x = x*6364136223846793005ull + 1442695040888963407ull;
        uint32_t row=(uint32_t)((x>>33) % v->count);
        if(v->dead && v->dead[row]) continue;
        float *qs=q+(size_t)S*ud;
        if(nof && !v->l2){ const int8_t *c=v->vq+(size_t)row*v->dim; for(int d=0;d<ud;d++) qs[d]=(float)c[d]; }   /* L2 / ip: get_float reads the code back */
        else if(kci_vec_get_float(v, row, qs)!=0) continue;
        int n=kci_vec_search_exact(v, qs, k1, threads, got, NULL), m=0;   /* got has room for the ids that share rows */
        if(n<2) continue;
        if(n>k1) n=k1;
        for(int i=0;i<n && m<k;i++) if(got[i]!=v->vid[row]) tr[(size_t)S*k + m++]=got[i];
        own[S]=v->vid[row]; tn[S]=m; S++;
    }
    if(S<8) goto done;
    float rec=0; int wide=0;
    if(v->l2==2 && v->gN){
        uint32_t hist[256]={0}; for(uint32_t i=0;i<v->gN;i++) hist[(uint8_t)(v->vq[(size_t)i*v->dim+v->udim]+128)]++;
        static const double share[5]={ 0.01, 0.02, 0.05, 0.10, 0.20 };
        int cuts[6]={0}; uint32_t ncut[6]={0}; int nc=1;
        for(int j=0;j<5;j++){ uint32_t want=(uint32_t)(share[j]*v->gN), acc=0; int c=-1;
            for(int x=0;x<256;x++){ acc+=hist[x]; if(acc>=want && acc>0){ c=x; break; } }
            int code=c-128; if(c<0 || code<0 || code>=127) continue;   /* the last coordinate is >= 0; 127 = the short rows */
            int ipc=code+1; if(nc>1 && cuts[nc-1]==ipc) continue;     /* ipcut: 1 + the code (1 .. 127) */
            cuts[nc]=ipc; ncut[nc]=acc; nc++; }
        int ce[30], cc[30], nca=0; double cost[30];
        for(int e=0;e<5;e++) for(int j=0;j<nc;j++){ ce[nca]=efs[e]; cc[nca]=j; cost[nca]=(double)efs[e]*v->M0+ncut[j]; nca++; }
        for(int i=1;i<nca;i++) for(int j=i;j>0 && cost[j]<cost[j-1];j--){ double t=cost[j]; cost[j]=cost[j-1]; cost[j-1]=t;
            int a=ce[j]; ce[j]=ce[j-1]; ce[j-1]=a; a=cc[j]; cc[j]=cc[j-1]; cc[j-1]=a; }
        float best=-1; int bi=0;
        for(int i=0;i<nca;i++){
            v->ipcut = cuts[cc[i]]; kv_ipl_make(v);
            float r=kv_cal_recall(s, q, S, ud, k, ce[i], rerank_n, tr, tn, own, got);
            if(r>best+1e-6f){ best=r; bi=i; }
            if(r>=target){ bi=i; best=r; break; } }
        v->ipcut = cuts[cc[bi]]; kv_ipl_make(v);
        pick=ce[bi]; rec=best; wide=0;
        goto picked;
    }
    for(int e=0;e<5;e++){
        rec=kv_cal_recall(s, q, S, ud, k, efs[e], rerank_n, tr, tn, own, got);
        pick=efs[e]; wide=0;
        if(rec>=target) break;
        if(!nof && efs[e]>rerank_n && efs[e]>k1){               /* the same width, every row of it to the floats */
            float rw=kv_cal_recall(s, q, S, ud, k, efs[e], efs[e], tr, tn, own, got);
            if(rw>=target || (e==4 && rw>rec+0.005f)){ rec=rw; wide=1; }
            if(rw>=target) break;
        }
    }
picked:
    v->def_ef=pick; v->def_rr=wide;
    if(out_recall) *out_recall=rec;
done:
    if(s) kci_vec_searcher_free(s);
    free(q); free(tr); free(own); free(got); free(tn);
    return pick;
}
int kci_vec_calibrate(KciVec *v, int k, int rerank_n, float target, int samples, int threads, float *out_recall){
    return kv_calibrate(v, NULL, 0, k, rerank_n, target, samples, threads, out_recall); }
int kci_vec_calibrate_queries(KciVec *v, const float *queries, int nq, int k, int rerank_n, float target, int threads, float *out_recall){
    if(!queries) return -1;
    return kv_calibrate(v, queries, nq, k, rerank_n, target, 0, threads, out_recall); }
static int kv_jg_topk(const He *t, int m, int k, uint32_t *out){      /* the k best ids (smallest d) of t[0..m) */
    int n=0;
    for(int i=0;i<m;i++){ int p=n;
        if(n<k) n++; else if(t[i].d>=t[out[k-1]].d) continue; else p=k-1;
        while(p>0 && t[out[p-1]].d>t[i].d){ out[p]=out[p-1]; p--; }
        out[p]=(uint32_t)i; }
    for(int i=0;i<n;i++) out[i]=t[out[i]].id;
    return n;
}
static int kv_jg_solve(double *A, double *b, int n){                    /* A x = b, Gaussian elimination, x in b */
    for(int c=0;c<n;c++){ int p=c;
        for(int r=c+1;r<n;r++) if(fabs(A[r*n+c])>fabs(A[p*n+c])) p=r;
        if(fabs(A[p*n+c])<1e-12) return -1;
        if(p!=c){ for(int j=0;j<n;j++){ double t=A[c*n+j]; A[c*n+j]=A[p*n+j]; A[p*n+j]=t; } double t=b[c]; b[c]=b[p]; b[p]=t; }
        for(int r=c+1;r<n;r++){ double f=A[r*n+c]/A[c*n+c]; if(f==0) continue;
            for(int j=c;j<n;j++) A[r*n+j]-=f*A[c*n+j];
            b[r]-=f*b[c]; } }
    for(int c=n-1;c>=0;c--){ double x=b[c]; for(int j=c+1;j<n;j++) x-=A[c*n+j]*b[j]; b[c]=x/A[c*n+c]; }
    return 0;
}
static int kv_jg_cmpd(const void *a, const void *b){ double x=*(const double*)a, y=*(const double*)b; return x<y?-1:(x>y?1:0); }
/* the rule from the samples i with i % 2 == par: the line (signs centred and scaled first; a little ridge keeps the
 * squares tame), the classes' bounds, and a width for every class. pr[i]: the rule's estimate for every sample */
static int kv_jg_fit(KvJudge *g, const float *Fm, const double *y, const uint8_t *hit, int S, int ns, const int *st, int k, int par, double *pr, double *srt){
    enum { F=KV_JG_F, NC=KV_JG_NC, P=2*KV_JG_F+1 };
    int nA=0; for(int i=par;i<S;i+=2) nA++;
    if(nA<50) return -1;
    for(int j=0;j<F;j++){ double m1=0, m2=0;
        for(int i=par;i<S;i+=2) m1+=Fm[(size_t)i*F+j];
        m1/=nA;
        for(int i=par;i<S;i+=2){ double d=Fm[(size_t)i*F+j]-m1; m2+=d*d; }
        g->mu[j]=(float)m1; g->sd[j] = sqrt(m2/nA) > 1e-4*(fabs(m1)+1.0) ? (float)sqrt(m2/nA) : 1e30f; }   /* 1e30: a sign without spread is left out (kv_jg_z) */
    { double A[P*P], b[P]; memset(A,0,sizeof A); memset(b,0,sizeof b);
      for(int i=par;i<S;i+=2){ double r[P];
          for(int j=0;j<F;j++){ double z=kv_jg_z(g, Fm+(size_t)i*F, j); r[j]=z; r[F+j]=z*z; }
          r[P-1]=1;
          for(int a=0;a<P;a++){ b[a]+=r[a]*y[i]; for(int c=0;c<P;c++) A[a*P+c]+=r[a]*r[c]; } }
      for(int a=0;a<P-1;a++) A[a*P+a]+=1e-4*nA;
      if(kv_jg_solve(A, b, P)!=0) return -1;
      for(int a=0;a<P;a++) g->w[a]=(float)b[a]; }
    for(int i=0;i<S;i++) pr[i]=kv_jg_est(g, Fm+(size_t)i*F);
    { int n=0; for(int i=par;i<S;i+=2) srt[n++]=pr[i];
      qsort(srt, (size_t)n, sizeof(double), kv_jg_cmpd);
      for(int c=0;c<NC-1;c++) g->cut[c]=(float)srt[(size_t)(c+1)*n/NC]; }
    /* a width for every class: the first stage whose share of the answer, over the class's samples, reaches the target */
    for(int c=0;c<NC;c++){ long h[KV_JG_NW]={0}, n=0; int pick=ns-1;
        for(int i=par;i<S;i+=2) if(kv_jg_class(g, pr[i])==c){ n++; for(int j=0;j<ns;j++) h[j]+=hit[(size_t)i*ns+j]; }
        for(int j=0;j<ns && n;j++) if((double)h[j]>=(double)g->target*(double)(n*k)){ pick=j; break; }
        g->width[c] = pick==0 ? 0 : st[pick]; }
    return 0;
}
/* the check on the samples i % 2 == par, added to acc: [0] samples, [1] the rule's hits, [2] its cost, then every
 * fixed stage's hits and costs */
static void kv_jg_check(const KvJudge *g, const double *pr, const uint8_t *hit, const float *cost, int S, int ns, const int *st, int par, double *acc){
    for(int i=par;i<S;i+=2){ int w=g->width[kv_jg_class(g, pr[i])], j=0;
        while(j<ns-1 && st[j]<w) j++;
        acc[0]+=1; acc[1]+=hit[(size_t)i*ns+j]; acc[2]+=cost[(size_t)i*ns+j];
        for(int a=0;a<ns;a++){ acc[3+a]+=hit[(size_t)i*ns+a]; acc[3+KV_JG_NW+a]+=cost[(size_t)i*ns+a]; } }
}
static int kv_judge(KciVec *v, const float *queries, int nq, int k, float target, int samples, float *out_gain){
    static const int wide[KV_JG_NW-1]={ 50, 100, 200, 400, 800, 1600 };
    enum { F=KV_JG_F, NC=KV_JG_NC, P=2*KV_JG_F+1 };
    if(!v || !v->built || v->so || !(v->keepf && v->vf) || v->l2==2 || KV_RO(v)) return -1;
    if(k<=0) k=10;
    if(k<2 || k>64) return -1;
    if(!(target>0) || target>1) target=0.99f;
    int ef0 = 3*k>32 ? 3*k : 32, st[KV_JG_NW], ns=0;
    st[ns++]=ef0;
    for(int i=0;i<KV_JG_NW-1;i++) if(wide[i]>ef0 && (uint32_t)wide[i]<=v->gN) st[ns++]=wide[i];
    if(ns<3 || v->gN<(uint32_t)ef0*4) return -1;                        /* too small an index to judge anything */
    if(queries){ if(nq<200) return -1; samples = nq>8192 ? 8192 : nq; }
    else { if(samples<=0) samples=4096;
           if(samples<200) samples=200;
           if((uint32_t)samples>v->count/2) samples=(int)(v->count/2); }
    if(samples<200) return -1;
    int ud=kci_vec_dim(v), S=0, ret=-1;
    float *qb=malloc((size_t)ud*sizeof(float)), *Fm=malloc((size_t)samples*F*sizeof(float));
    uint8_t *hit=malloc((size_t)samples*ns); float *cost=malloc((size_t)samples*ns*sizeof(float));
    double *y=malloc((size_t)samples*sizeof(double)), *pr=malloc((size_t)samples*sizeof(double)), *srt=malloc((size_t)samples*sizeof(double));
    uint32_t *ids=malloc((size_t)ns*k*sizeof(uint32_t));
    KvJudge *g=calloc(1,sizeof(KvJudge));
    KciVecSearcher *s=kci_vec_searcher_new(v);
    if(!qb || !Fm || !hit || !cost || !y || !pr || !srt || !ids || !g || !s) goto done;
    s->s.use_qg=0;
    uint64_t x=0x9E3779B97F4A7C15ull;
    for(int tries=0; S<samples && tries<samples*8; tries++){
        const float *q; uint32_t mask=0;
        if(queries){ if(tries>=samples) break; q=queries+(size_t)tries*ud; }
        else { x = x*6364136223846793005ull + 1442695040888963407ull;
               uint32_t row=(uint32_t)((x>>33) % v->count);
               if(row>=v->gN || row==v->ep || (v->dead && v->dead[row])) continue;
               if(kci_vec_get_float(v, row, qb)!=0) continue;
               q=qb; mask=row+1; }
        double qn2=0, qlen; (void)kv_l2_qs(s, &q, &qn2);
        enc_query(v, q, s->qf, s->q);
        s->s.jskip=mask;
        int m=kv_jg_first(s, ef0), ok;
        kv_jg_qlen(v, q, &qn2, &qlen);
        ok = kv_jg_signs(v, s->s.tmp, m, k, ef0, qn2, qlen, Fm+(size_t)S*F)==0 && kv_jg_topk(s->s.tmp, m, k, ids)==k;
        cost[(size_t)S*ns] = (float)s->s.jn + 3.0f*(float)ef0;
        for(int j=1;j<ns && ok;j++){
            m=kv_jg_more(s, st[j]);
            ok = kv_jg_topk(s->s.tmp, m, k, ids+(size_t)j*k)==k;
            cost[(size_t)S*ns+j] = (float)s->s.jn + 3.0f*(float)st[j]; }
        s->s.jskip=0;
        if(!ok) continue;
        const uint32_t *tr=ids+(size_t)(ns-1)*k; int need=ns-1;
        for(int j=ns-1;j>=0;j--){ int h=0;
            for(int a=0;a<k;a++) for(int b=0;b<k;b++) if(ids[(size_t)j*k+a]==tr[b]){ h++; break; }
            hit[(size_t)S*ns+j]=(uint8_t)h;
            if(h==k) need=j; }
        y[S]=log2((double)st[need]); S++;
    }
    if(S<200) goto done;
    g->ef0=ef0; g->k=k; g->wmax=st[ns-1]; g->target=target;
    { double acc[3+2*KV_JG_NW]; memset(acc,0,sizeof acc);
      if(kv_jg_fit(g, Fm, y, hit, S, ns, st, k, 1, pr, srt)!=0) goto done;
      kv_jg_check(g, pr, hit, cost, S, ns, st, 0, acc);
      if(kv_jg_fit(g, Fm, y, hit, S, ns, st, k, 0, pr, srt)!=0) goto done;      /* the rule that is kept */
      kv_jg_check(g, pr, hit, cost, S, ns, st, 1, acc);
      double n=acc[0], rj, cj, rf[KV_JG_NW], cf[KV_JG_NW];
      if(!(n>0)) goto done;
      rj=acc[1]/(n*k); cj=acc[2]/n;
      for(int a=0;a<ns;a++){ rf[a]=acc[3+a]/(n*k); cf[a]=acc[3+KV_JG_NW+a]/n; }
      double cfx=cf[ns-1];
      if(rj<=rf[0]) cfx=cf[0];
      else for(int a=1;a<ns;a++) if(rj<=rf[a]){ double t = rf[a]>rf[a-1] ? (rj-rf[a-1])/(rf[a]-rf[a-1]) : 1.0;
              cfx=exp(log(cf[a-1])+t*(log(cf[a])-log(cf[a-1]))); break; }
      g->rec=(float)rj; g->gain=(float)(cfx/cj);
      g->on = g->gain>=1.20f && rj>=(double)target-0.01; }
    if(out_gain) *out_gain=g->gain;
    free(v->jg); v->jg=g; g=NULL; ret=v->jg->on;
done:
    if(s) kci_vec_searcher_free(s);
    if(qb) kv_wipe(qb,(size_t)ud*sizeof(float));
    free(qb); free(Fm); free(hit); free(cost); free(y); free(pr); free(srt); free(ids); free(g);
    return ret;
}
int kci_vec_judge(KciVec *v, int k, float target, int samples, float *out_gain){ return kv_judge(v, NULL, 0, k, target, samples, out_gain); }
int kci_vec_judge_queries(KciVec *v, const float *queries, int nq, int k, float target, float *out_gain){
    if(!queries) return -1;
    return kv_judge(v, queries, nq, k, target, 0, out_gain); }
uint64_t kci_vec_row_id(const KciVec *v, uint32_t i){ return (v && i<v->count && v->vid) ? v->vid[i] : UINT64_MAX; }
int kci_vec_judged(const KciVec *v){ return v && v->jg && v->jg->on; }
int kci_vec_judge_off(KciVec *v){ if(!v) return -1; free(v->jg); v->jg=NULL; return 0; }
int kci_vec_graph_recall(KciVec *v, int k, int samples, const int *ef, int n, int threads, float *out_recall){
    if(!v || !v->built || v->so || !(v->keepf && v->vf) || v->l2==2 || !ef || !out_recall || n<1 || n>64) return -1;
    if(k<1 || k>64) return -1;
    for(int j=0;j<n;j++) if(ef[j]<=k || (uint32_t)ef[j]>v->gN || ef[j]>32767 || (j && ef[j]<=ef[j-1])) return -1;
    if(samples<=0) samples=1000;
    if((uint32_t)samples>v->count/2) samples=(int)(v->count/2);
    if(samples<8) return -1;
    int ud=kci_vec_dim(v), k1=k+1, S=0, ret=-1;
    float *qb=malloc((size_t)ud*sizeof(float));
    uint64_t *got=malloc((size_t)(k1+64)*sizeof(uint64_t)*8), tr[65];
    long *hit=calloc((size_t)n,sizeof(long)), tot=0; uint32_t ids[64];
    KciVecSearcher *s=kci_vec_searcher_new(v);
    if(!qb || !got || !hit || !s) goto done;
    s->s.use_qg=0;
    uint64_t x=0xD1B54A32D192ED03ull;
    for(int tries=0; S<samples && tries<samples*8; tries++){
        x = x*6364136223846793005ull + 1442695040888963407ull;
        uint32_t row=(uint32_t)((x>>33) % v->count);
        if(row>=v->gN || row==v->ep || (v->dead && v->dead[row])) continue;
        if(kci_vec_get_float(v, row, qb)!=0) continue;
        int nt=kci_vec_search_exact(v, qb, k1, threads, got, NULL), m=0;
        if(nt<2) continue;
        if(nt>k1) nt=k1;
        for(int i=0;i<nt && m<k;i++) if(got[i]!=v->vid[row]) tr[m++]=got[i];
        const float *q=qb; double qn2=0; (void)kv_l2_qs(s, &q, &qn2);
        enc_query(v, q, s->qf, s->q);
        s->s.jskip=row+1;
        for(int j=0;j<n;j++){
            int c = j ? kv_jg_more(s, ef[j]) : kv_jg_first(s, ef[0]), g=kv_jg_topk(s->s.tmp, c, k, ids);
            for(int a=0;a<g;a++){ uint64_t id=v->vid[ids[a]]; for(int t=0;t<m;t++) if(tr[t]==id){ hit[j]++; break; } } }
        s->s.jskip=0;
        tot+=m; S++;
    }
    if(S<8 || tot==0) goto done;
    for(int j=0;j<n;j++) out_recall[j]=(float)hit[j]/(float)tot;
    ret=S;
done:
    if(s) kci_vec_searcher_free(s);
    free(qb); free(got); free(hit);
    return ret;
}
uint32_t kci_vec_unreached(const KciVec *v){ return v ? v->unreached : 0; }
static inline void kv_def_width(const KciVecSearcher *s, int *ef, int *rerank_n){
    if(*ef>0 || !s || !s->v || s->v->def_ef<=0) return;
    *ef=s->v->def_ef;
    if(s->v->def_rr && *rerank_n<*ef) *rerank_n=*ef;
}
int kci_vec_search_r(KciVecSearcher *s, const float *query, int k, int ef, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(s && KV_XACT(s->v)){ int e=kci_vec_search_exact(s->v, query, k, s->v->xthr, out_ids, out_scores); if(e>=0) return e; }
    kv_tw_depth++; int r=kci_vec_search_r_0(s, query, k, ef, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_rerank(KciVecSearcher *s, const float *query, int k, int ef, int rerank_n, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(s && KV_XACT(s->v)){ int e=kci_vec_search_exact(s->v, query, k, s->v->xthr, out_ids, out_scores); if(e>=0) return e; }
    const int judged = ef<=0 && s && s->v && s->v->jg && s->v->jg->on;
    kv_def_width(s, &ef, &rerank_n);
    if(s) s->jmode=judged;
    kv_tw_depth++; int r=kci_vec_search_rerank_0(s, query, k, ef, rerank_n, out_ids, out_scores);
    if(s) s->jmode=0;
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
#define KV_XACT_S(s) ((s) && KV_XACT((s)->v))
#define KV_XACT_GO(s) do{ if(KV_XACT_S(s)){ int e_=kci_vec_search_exact((s)->v, query, k, (s)->v->xthr, out_ids, out_scores); if(e_>=0) return e_; } }while(0)
int kci_vec_search_ivf(KciVecSearcher *s, const float *query, int k, int nprobe, int rerank_n, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    KV_XACT_GO(s);
    kv_tw_depth++; int r=kci_vec_search_ivf_0(s, query, k, nprobe, rerank_n, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_learned(KciVecSearcher *s, const float *query, int k, int nclusters, int per_list, int ef, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    KV_XACT_GO(s);
    kv_tw_depth++; int r=kci_vec_search_learned_0(s, query, k, nclusters, per_list, ef, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_voted(KciVecSearcher *s, const float *query, const uint32_t *voters, int nvoters, int k, int rerank, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    KV_XACT_GO(s);
    kv_tw_depth++; int r=kci_vec_search_voted_0(s, query, voters, nvoters, k, rerank, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
int kci_vec_search_voted_short(KciVecSearcher *s, const float *query, const float *qshort, int keep, const uint32_t *voters, int nvoters,
                               int k, int rerank, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    KV_XACT_GO(s);
    kv_tw_depth++; int r=kci_vec_search_voted_short_0(s, query, qshort, keep, voters, nvoters, k, rerank, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), NULL, NULL, r, k, out_ids, out_scores); }
/* with a filter: inside, a row passes when any id on it passes (kv_tw_filt); outside, only the ids that pass are given */
int kci_vec_search_filtered(KciVecSearcher *s, const float *query, int k, int ef, int rerank_n,
                            KciVecFilter filt, void *ctx, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(s && KV_XACT(s->v)){                                   /* the filter is called from this thread only */
        int e=kci_vec_search_exact_filtered(s->v, query, k, filt ? 1 : s->v->xthr, filt, ctx, out_ids, out_scores); if(e>=0) return e; }
    if(s && filt && ef<=0 && !s->v->so && ((s->v->keepf && s->v->vf) || s->v->vh)){
        int e=kci_vec_search_exact_filtered(s->v, query, k, 1, filt, ctx, out_ids, out_scores); if(e>=0) return e; }
    KvTwF w={ s ? s->v : NULL, filt, ctx };
    int wrap = s && filt && s->v->tw && s->v->tw->ntw && kv_tw_depth==0;
    kv_def_width(s, &ef, &rerank_n);
    kv_tw_depth++;
    int r=kci_vec_search_filtered_0(s, query, k, ef, rerank_n, wrap ? kv_tw_filt : filt, wrap ? (void*)&w : ctx, out_ids, out_scores);
    r=kv_filt_fill(s, query, k, r, wrap ? kv_tw_filt : filt, wrap ? (void*)&w : ctx, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), wrap ? filt : NULL, ctx, r, k, out_ids, out_scores); }
int kci_vec_search_ivf_filtered(KciVecSearcher *s, const float *query, int k, int nprobe, int rerank_n,
                                KciVecFilter filt, void *ctx, uint64_t *out_ids, float *out_scores){
    if(k<=0) return 0;
    if(KV_XACT_S(s)){                                         /* as kci_vec_search_filtered */
        int e=kci_vec_search_exact_filtered(s->v, query, k, filt ? 1 : s->v->xthr, filt, ctx, out_ids, out_scores); if(e>=0) return e; }
    KvTwF w={ s ? s->v : NULL, filt, ctx };
    int wrap = s && filt && s->v->tw && s->v->tw->ntw && kv_tw_depth==0;
    kv_tw_depth++;
    int r=kci_vec_search_ivf_filtered_0(s, query, k, nprobe, rerank_n, wrap ? kv_tw_filt : filt, wrap ? (void*)&w : ctx, out_ids, out_scores);
    r=kv_filt_fill(s, query, k, r, wrap ? kv_tw_filt : filt, wrap ? (void*)&w : ctx, out_ids, out_scores);
    return kv_tw_out(KV_TW_S(s), wrap ? filt : NULL, ctx, r, k, out_ids, out_scores); }

/* kci_vec_knn_graph (see kci_vec.h): each row's vector is asked as a question for k + 1 answers through the public
 * searches, on `threads` threads with a searcher each, and the id itself is left out of its answer. The first live
 * row is done on the calling thread before the others start. */
typedef struct { KciVec *v; int k, ef, rn, exact, err; const size_t *off; uint64_t *self, *ids; float *sc; } KvKg;
static int kv_kg_row(KvKg *g, KciVecSearcher *s, uint32_t i, float *q, uint64_t *got, float *gs){
    KciVec *v=g->v; const int k=g->k, K=k+1;
    if(v->dead && v->dead[i]) return 0;
    if(kci_vec_get_float(v, i, q)!=0) return -1;
    int r = g->exact ? kci_vec_search_exact(v, q, K, 1, got, gs)
          : g->rn    ? kci_vec_search_rerank(s, q, K, g->ef, g->rn, got, gs)
          :            kci_vec_search_r(s, q, K, g->ef, got, gs);
    if(r<0) return -1;
    const float pad = v->l2==1 ? INFINITY : -INFINITY;
    const int64_t grp=kv_tw_group(v, v->vid[i]); const uint32_t m = 1 + (grp>=0 ? v->tw->n[grp] : 0);
    size_t o=g->off[i];
    for(uint32_t a=0;a<m;a++,o++){
        const uint64_t me = a ? v->tw->ids[grp][a-1] : v->vid[i]; int w=0;
        g->self[o]=me;
        for(int j=0;j<r && w<k;j++) if(got[j]!=me){ g->ids[o*k+w]=got[j]; if(g->sc) g->sc[o*k+w]=gs[j]; w++; }
        for(;w<k;w++){ g->ids[o*k+w]=UINT64_MAX; if(g->sc) g->sc[o*k+w]=pad; } }
    return 0;
}
static void kv_kg_run(void *c, size_t lo, size_t hi){
    KvKg *g=c; KciVec *v=g->v; const int K=g->k+1; const size_t nd=(size_t)(v->dim>kci_vec_dim(v) ? v->dim : kci_vec_dim(v));
    float *q=malloc(nd*sizeof(float)), *gs=malloc((size_t)K*sizeof(float)); uint64_t *got=malloc((size_t)K*8);
    KciVecSearcher *s = g->exact ? NULL : kci_vec_searcher_new(v);
    if(!q || !gs || !got || (!g->exact && !s)) __atomic_store_n(&g->err, 1, __ATOMIC_RELAXED);
    else for(size_t i=lo;i<hi;i++){
        if(__atomic_load_n(&g->err, __ATOMIC_RELAXED)) break;
        if(kv_kg_row(g, s, (uint32_t)i, q, got, gs)!=0){ __atomic_store_n(&g->err, 1, __ATOMIC_RELAXED); break; } }
    if(s) kci_vec_searcher_free(s);
    if(q) kv_wipe(q, nd*sizeof(float));
    free(q); free(gs); free(got);
}
int64_t kci_vec_knn_graph(KciVec *v, int k, int ef, int threads, uint64_t *out_self, uint64_t *out_ids, float *out_scores){
    if(!v || !out_self || !out_ids || k<1 || k>16383 || ef>32767 || threads<0 || v->so) return -1;
    if(v->count==0) return 0;
    KvKg g; memset(&g, 0, sizeof g);
    g.v=v; g.k=k; g.self=out_self; g.ids=out_ids; g.sc=out_scores; g.exact = ef<0;
    if(!g.exact){
        if(ef==0) ef = v->def_ef>3200 ? v->def_ef : 3200;      /* the width when none is given */
        if(ef<2*(k+1)) ef=2*(k+1);
        if(ef>32767) ef=32767;
        g.ef=ef; g.rn = (v->keepf && v->vf) ? ef : 0; }        /* with the floats, every row of the width is scored on them */
    size_t *off=malloc((size_t)v->count*sizeof(size_t)), total=0; uint32_t first=UINT32_MAX;
    if(!off) return -1;
    for(uint32_t i=0;i<v->count;i++){
        off[i]=total;
        if(v->dead && v->dead[i]) continue;
        if(first==UINT32_MAX) first=i;
        const int64_t grp=kv_tw_group(v, v->vid[i]);
        total += 1 + (grp>=0 ? v->tw->n[grp] : 0); }
    g.off=off;
    if(first!=UINT32_MAX){
        kv_kg_run(&g, first, (size_t)first+1);
        if(!g.err) kv_par(v->count, threads, kv_kg_run, &g); }
    free(off);
    return g.err ? -1 : (int64_t)total;
}
