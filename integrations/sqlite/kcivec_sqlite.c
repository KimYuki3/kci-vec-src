/*
 kcivec_sqlite.c - a small SQLite extension on top of kci_vec.c .
 *
 *   CREATE VIRTUAL TABLE docs USING kcivec(embedding float[384]);              -- L2 distance, as sqlite-vec's vec0
 *   CREATE VIRTUAL TABLE docs USING kcivec(embedding float[384] distance_metric=cosine, lang text, year integer, +note text);
 *   INSERT INTO docs(rowid, embedding, lang, year) VALUES (1, ?, 'ja', 2026);  -- a float32 blob, or text '[0.1, 0.2, ...]'
 *   SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k = 10;       -- or: ... ORDER BY distance LIMIT 10
 *   SELECT rowid, distance, lang FROM docs WHERE embedding MATCH ? AND k = 10 AND lang = 'ja' AND year >= 2020;
 *   SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k = 10 AND rowid IN (SELECT id FROM t WHERE ...);
 *   UPDATE / DELETE by rowid; SELECT rowid, embedding, lang FROM docs [WHERE rowid = ?].
 *   INSERT INTO docs(docs) VALUES ('save-index');   -- keep the index in a file next to the database; 'drop-index' removes it
 *
 * Build (Linux): gcc -O2 -march=native -fPIC -shared -I. integrations/sqlite/kcivec_sqlite.c kci_vec.c -lpthread -lm -o kcivec.so
 */
#include <sqlite3ext.h>
SQLITE_EXTENSION_INIT1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <pthread.h>
#include "kci_vec.h"

#ifndef SQLITE_INDEX_CONSTRAINT_LIMIT
#define SQLITE_INDEX_CONSTRAINT_LIMIT 73
#define SQLITE_INDEX_CONSTRAINT_OFFSET 74
#endif
#ifndef SQLITE_INDEX_CONSTRAINT_REGEXP
#define SQLITE_INDEX_CONSTRAINT_REGEXP 67
#endif
#ifndef SQLITE_DIRECTONLY
#define SQLITE_DIRECTONLY 0x000080000
#endif
#define MAXMETA 16
#define MAXSUB 3             /* vector columns after the first */
#ifndef CHUNK_BYTES
#define CHUNK_BYTES 65536
#endif

typedef struct Sk {
    sqlite3_int64 ver, nslot;
    unsigned gen;
    int cos;                 /* the copy is of the rows made 1 long: cosine distance = (L2 distance of those)^2 / 2 */
    uint64_t *id;            /* rowid of a place */
    unsigned char *used;
    signed char *code;
    float *sc, *err, *nn;    /* the copy of a row is code x sc; err: its L2 distance from the row (infinite: always read); nn: its length squared */
} Sk;

typedef struct {
    sqlite3_vtab base;
    sqlite3 *db;
    char *schema, *name;
    char *rows, *chunks, *freet, *metat, *info;   /* "schema"."name_rows" ..., quoted */
    char *meta[MAXMETA];     /* names of the other columns, quoted */
    char indexed[MAXMETA];
    char mtype[MAXMETA];     /* what the column was declared as: i r t b, 0 = anything (see type_ok) */
    int nmeta;
    int pk;
    int nbefore;
    sqlite3_int64 uid;
    int gone;
    int dim, l2;
    int i8, bit, vb;
    int chunk;               /* vectors a chunk */
    KciVec *ix;              /* NULL = not loaded */
    int dirty;               /* the table changed in a way the index did not follow: load again */
    int built;               /* ix has rows and is ready for the exact search */
    int nofloat;
    int attached;
    char *enc_bad; int enc_bad_gen;
    int loaded;
    int wrote;               /* this connection wrote to the table in the open transaction */
    int dels, del_acc;
    sqlite3_int64 ver;       /* the version of the table the index stands for */
    int tail_known, tail_dirty, tail_n;
    sqlite3_int64 tail_c, nfree;
    sqlite3_blob *bl;        /* one chunk open for reading */
    sqlite3_int64 bl_c;
    unsigned char *buf;      /* as the chunk is stored: esz bytes a value */
    sqlite3_int64 buf_c;
    int buf_new, buf_lo, buf_hi;
    sqlite3_stmt *ins, *del, *get, *updr, *qver, *insm, *delm, *getm, *updm, *newc, *popf, *delf, *pushf, *getk, *updk, *keyq;
    /* the rowids the last condition on the other columns left, for the same condition again (see meta_ids) */
    char *fc_key;
    uint64_t *fc_ids;
    size_t fc_n;
    sqlite3_int64 fc_ver;
    /* the index being made on another thread while the searches read the table themselves (see scan_table) */
    struct Bg *bg;
    unsigned gen, bg_gen;    /* gen: goes up with every change this connection makes or undoes */
    sqlite3_int64 bg_ver;
    int bg_fail;
    int nscan;               /* searches answered by reading the table since the last index */
    KciVecSearcher *sr;      /* for the graph search; made at the first one, dropped with the index and after a delete */
    int ef;                  /* the width of the graph search: the command 'ef=N', else KCIVEC_EF, else 128 */
    double maxmb;            /* < 0: not read yet */
    int forget;              /* -1: not read yet */
    int purge;               /* this transaction took a vector out or replaced one */
    char *chg;               /* "schema"."name_changes" */
    sqlite3_stmt *logi;
    int log_known, logging, log_fail;   /* per transaction: is there a saved index to keep the log for */
    int delta;               /* ix is the saved image and the log is read with it */
    int dl_stale;            /* the log may have grown since it was read */
    int no_attach;           /* ensure_index makes the index from the table (while a command saves it) */
    char *att_end;           /* saved_file of the image in use */
    uint64_t *dl_ids, *dl_live;   /* every changed rowid, rising; those of them that are rows now */
    float *dl_vf;            /* the vectors of dl_live */
    size_t dl_n, dl_nl;
    sqlite3_int64 no_att_ver;     /* the log was too long at this version: not tried again until it changes */
    int want_graph;          /* ensure_index makes the index with a graph, from the table (set by 'build-graph' only) */
    Sk *sk;                  /* see Sk */
    void *sub[MAXSUB];
    int nsub, sub_pos[MAXSUB], is_sub;
    sqlite3_int64 sk_ver;    /* the last search that read the whole table saw this version and gen: the next one of the same makes the copy */
    unsigned sk_gen;
    int sk_seen;
    int capped;              /* the last ensure_index made no index because of the memory limit */
} Tab;

typedef struct Bg {
    pthread_t th;
    int dim, l2, done, stop, ok;
    uint32_t n;
    uint64_t *ids;
    float **vb;
    uint32_t per, nb;        /* rows a block, blocks */
    KciVec *ix;
} Bg;
static void bg_free_vf(Bg *b) {
    uint32_t i;
    if (b->vb) for (i = 0; i < b->nb; i++) free(b->vb[i]);
    free(b->vb); b->vb = NULL;
}

typedef struct {
    sqlite3_vtab_cursor base;
    int mode;                /* 1 = nearest, 2 = one rowid, 3 = one text key, 0 = every row */
    int n, i;
    uint64_t *ids;
    float *dist;
    sqlite3_stmt *scan;      /* modes 0 and 2 */
    int eof;
    /* a nearest search with no k and no LIMIT (see x_next): what the next, longer search needs */
    float *q;
    uint64_t *allow, *seen;
    size_t nallow, nseen;
    int filtered;
    sqlite3_int64 lazy, kmax;
    Tab *st;
} Cur;

static int g_ef = 128;       /* KCIVEC_EF */
static int g_graph = 1;      /* 0 (KCIVEC_GRAPH=0): an index that has a graph is searched exactly all the same */
static int g_bg = 1;
#define KCIVEC_DEFAULT_MB 256.0
static double g_maxmb = KCIVEC_DEFAULT_MB;   /* 0: no limit */
static int g_threads = 0;    /* threads of one search: 0 = kci_vec.c decides; the environment variable KCIVEC_THREADS sets it */

static int tab_err(Tab *t, const char *msg) {
    sqlite3_free(t->base.zErrMsg);
    t->base.zErrMsg = sqlite3_mprintf("kcivec: %s", msg);
    return SQLITE_ERROR;
}

/* A number as JSON writes it; strtod is not used because it follows the locale. Returns the end, NULL when no number. */
static const char *read_num(const char *p, double *out) {
    double v = 0, sign = 1;
    int digits = 0, e = 0;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p == '-') { sign = -1; p++; } else if (*p == '+') p++;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; digits++; }
    if (*p == '.') {
        double f = 0.1;
        p++;
        while (*p >= '0' && *p <= '9') { v += (*p - '0') * f; f *= 0.1; p++; digits++; }
    }
    if (!digits) return NULL;
    if (*p == 'e' || *p == 'E') {
        int es = 1, ed = 0;
        p++;
        if (*p == '-') { es = -1; p++; } else if (*p == '+') p++;
        while (*p >= '0' && *p <= '9') { if (e < 1000) e = e * 10 + (*p - '0'); p++; ed++; }
        if (!ed) return NULL;
        v *= pow(10.0, es * e);
    }
    *out = sign * v;
    return p;
}

/* A vector from a value: a blob of dim float32, or text '[a, b, ...]'. out has room for dim floats. 0 = ok. */
static int read_vec(Tab *t, sqlite3_value *val, float *out) {
    int ty = sqlite3_value_type(val), i;
    if (ty == SQLITE_BLOB && t->bit) {
        const unsigned char *b = sqlite3_value_blob(val);
        if (sqlite3_value_bytes(val) != t->vb) return tab_err(t, "the vector column is bit: a blob for it is 1 bit a value");
        for (i = 0; i < t->dim; i++) out[i] = (float)(b[i >> 3] >> (i & 7) & 1);
    } else if (ty == SQLITE_BLOB && t->i8) {
        const signed char *b = sqlite3_value_blob(val);
        if (sqlite3_value_bytes(val) != t->dim) return tab_err(t, "the vector column is int8: a blob for it is 1 byte a value");
        for (i = 0; i < t->dim; i++) out[i] = (float)b[i];
    } else if (ty == SQLITE_BLOB) {
        if (sqlite3_value_bytes(val) != t->dim * 4) return tab_err(t, "the vector blob has the wrong size for this table");
        memcpy(out, sqlite3_value_blob(val), (size_t)t->dim * 4);
    } else if (ty == SQLITE_TEXT) {
        const char *p = (const char *)sqlite3_value_text(val);
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p != '[') return tab_err(t, "a vector as text must look like [1.0, 2.0, ...]");
        p++;
        for (i = 0; i < t->dim; i++) {
            double d;
            p = read_num(p, &d);
            if (!p) return tab_err(t, "the vector text has fewer numbers than the table's dimension, or one that is not a number");
            out[i] = (float)d;
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (i + 1 < t->dim) { if (*p != ',') return tab_err(t, "the vector text has fewer numbers than the table's dimension"); p++; }
        }
        if (*p != ']') return tab_err(t, "the vector text has more numbers than the table's dimension");
    } else return tab_err(t, "a vector must be a float32 blob or text like [1.0, 2.0, ...]");
    for (i = 0; i < t->dim; i++) if (!isfinite(out[i])) return tab_err(t, "a vector may not hold NaN or an infinity");
    if (t->bit) for (i = 0; i < t->dim; i++) if (out[i] != 0 && out[i] != 1) return tab_err(t, "the vector column is bit: every value must be 0 or 1");
    if (t->i8) for (i = 0; i < t->dim; i++) if (out[i] < -128 || out[i] > 127 || out[i] != (float)(int)out[i]) return tab_err(t, "the vector column is int8: every value must be a whole number from -128 to 127");
    return SQLITE_OK;
}

static void drop_index(Tab *t) {
    if (t->sr) { kci_vec_searcher_free(t->sr); t->sr = NULL; }
    if (t->ix) kci_vec_free(t->ix);
    t->ix = NULL; t->dirty = 0; t->built = 0; t->attached = 0; t->loaded = 0; t->nofloat = 0;
    t->delta = 0; t->dl_stale = 0; t->dl_n = t->dl_nl = 0;
    sqlite3_free(t->att_end); sqlite3_free(t->dl_ids); sqlite3_free(t->dl_live); sqlite3_free(t->dl_vf);
    t->att_end = NULL; t->dl_ids = t->dl_live = NULL; t->dl_vf = NULL;
}

static int prep(Tab *t, sqlite3_stmt **st, const char *fmt, const char *table) {
    char *sql;
    int rc;
    if (*st) return SQLITE_OK;
    sql = sqlite3_mprintf(fmt, table);
    rc = sql ? sqlite3_prepare_v3(t->db, sql, -1, SQLITE_PREPARE_PERSISTENT, st, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    return rc;
}
static int one_int(Tab *t, const char *fmt, const char *table, sqlite3_int64 *out) {
    sqlite3_stmt *st = NULL;
    char *sql = sqlite3_mprintf(fmt, table);
    int rc;
    *out = 0;
    if (!sql) return SQLITE_NOMEM;
    rc = sqlite3_prepare_v2(t->db, sql, -1, &st, NULL);
    sqlite3_free(sql);
    if (rc != SQLITE_OK) return rc;
    if (sqlite3_step(st) == SQLITE_ROW) *out = sqlite3_column_int64(st, 0);
    return sqlite3_finalize(st);
}
static char *info_text(Tab *t, const char *key) {            /* sqlite3_free the answer; NULL when not there */
    sqlite3_stmt *st = NULL;
    char *sql = sqlite3_mprintf("SELECT value FROM %s WHERE key = %Q", t->info, key), *out = NULL;
    if (!sql) return NULL;
    if (sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW && sqlite3_column_text(st, 0))
        out = sqlite3_mprintf("%s", sqlite3_column_text(st, 0));
    sqlite3_free(sql);
    sqlite3_finalize(st);
    return out;
}
static int info_text_has(Tab *t, const char *key) { char *v = info_text(t, key); int has = v != NULL; sqlite3_free(v); return has; }
static int info_exec(Tab *t, const char *fmt, const char *a, sqlite3_int64 b) {
    char *sql = sqlite3_mprintf(fmt, t->info, a, b);
    int rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    return rc;
}
static char *saved_path(Tab *t) {                            /* sqlite3_free the answer; NULL when none */
    char *v = info_text(t, "saved_file"), *path;
    const char *file;
    if (!v || v[0] != '-') return v;
    file = sqlite3_db_filename(t->db, t->schema);
    path = file && file[0] ? sqlite3_mprintf("%s%s", file, v) : NULL;
    sqlite3_free(v);
    return path;
}
static int file_sum(const char *path, int sum_too, sqlite3_int64 *size, sqlite3_uint64 *sum) {   /* 0 = read */
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    sqlite3_uint64 h = 1469598103934665603ULL;
    sqlite3_int64 n = 0;
    size_t got;
    if (!f) return -1;
    if (!sum_too) {
#ifdef _WIN32
        _fseeki64(f, 0, SEEK_END); n = _ftelli64(f);
#else
        fseeko(f, 0, SEEK_END); n = (sqlite3_int64)ftello(f);
#endif
        fclose(f);
        *size = n;
        return n < 0 ? -1 : 0;
    }
    buf = sqlite3_malloc(1 << 20);
    if (!buf) { fclose(f); return -1; }
    while ((got = fread(buf, 1, 1 << 20, f)) > 0) {
        size_t i = 0;
        for (; i + 8 <= got; i += 8) { sqlite3_uint64 w; memcpy(&w, buf + i, 8); h = (h ^ w) * 1099511628211ULL; h ^= h >> 29; }
        for (; i < got; i++) h = (h ^ buf[i]) * 1099511628211ULL;
        n += (sqlite3_int64)got;
    }
    got = (size_t)ferror(f);
    fclose(f); sqlite3_free(buf);
    *size = n; *sum = h;
    return got ? -1 : 0;
}
static int read_version(Tab *t, sqlite3_int64 *out) {
    int rc = prep(t, &t->qver, "SELECT value FROM %s WHERE key = 'version'", t->info);
    *out = 0;
    if (rc != SQLITE_OK) return rc;
    if (sqlite3_step(t->qver) == SQLITE_ROW) *out = sqlite3_column_int64(t->qver, 0);
    return sqlite3_reset(t->qver);
}

static void close_blob(Tab *t) { if (t->bl) { sqlite3_blob_close(t->bl); t->bl = NULL; } }
static int chunk_write(Tab *t, sqlite3_int64 c, int p, int n, const void *v) {   /* n places from p of a chunk that is in the database; v as stored */
    sqlite3_blob *b = NULL;
    char *tab = sqlite3_mprintf("%s_chunks", t->name);
    int rc = tab ? sqlite3_blob_open(t->db, t->schema, tab, "v", c, 1, &b) : SQLITE_NOMEM;
    sqlite3_free(tab);
    if (rc == SQLITE_OK) rc = sqlite3_blob_write(b, v, n * t->vb, p * t->vb);
    if (b) { int rc2 = sqlite3_blob_close(b); if (rc == SQLITE_OK) rc = rc2; }
    if (t->bl && t->bl_c == c) close_blob(t);
    return rc;
}
static int flush_chunk(Tab *t) {
    int rc = SQLITE_OK;
    if (!t->buf_c) return SQLITE_OK;
    if (t->buf_new) {
        if (!t->newc) {
            char *sql = sqlite3_mprintf("INSERT INTO %s VALUES (?, ?)", t->chunks);
            rc = sql ? sqlite3_prepare_v3(t->db, sql, -1, SQLITE_PREPARE_PERSISTENT, &t->newc, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            if (rc != SQLITE_OK) return rc;
        }
        sqlite3_bind_int64(t->newc, 1, t->buf_c);
        sqlite3_bind_blob64(t->newc, 2, t->buf, (sqlite3_uint64)t->chunk * t->vb, SQLITE_STATIC);
        sqlite3_step(t->newc);
        rc = sqlite3_reset(t->newc);
        sqlite3_clear_bindings(t->newc);
        if (rc == SQLITE_OK) t->buf_new = 0;
    } else if (t->buf_lo < t->buf_hi) rc = chunk_write(t, t->buf_c, t->buf_lo, t->buf_hi - t->buf_lo, t->buf + (size_t)t->buf_lo * t->vb);
    if (rc == SQLITE_OK) t->buf_lo = t->buf_hi = 0;
    return rc;
}
/* Make chunk c the one in memory. is_new: it is not in the database yet (all places zero). */
static int buf_take(Tab *t, sqlite3_int64 c, int is_new) {
    int rc = flush_chunk(t);
    if (rc != SQLITE_OK) return rc;
    if (!t->buf) t->buf = sqlite3_malloc64((sqlite3_uint64)t->chunk * t->vb);
    if (!t->buf) return SQLITE_NOMEM;
    if (is_new) memset(t->buf, 0, (size_t)t->chunk * t->vb);
    t->buf_c = c; t->buf_new = is_new; t->buf_lo = t->buf_hi = 0;
    return SQLITE_OK;
}
static void to_raw(const Tab *t, const float *v, unsigned char *out) {   /* a vector as the chunks hold it */
    int i;
    if (t->bit) for (i = 0; i < t->dim; i++) { int on = v[i] != 0; if (!(i & 7)) out[i >> 3] = 0; out[i >> 3] |= (unsigned char)(on << (i & 7)); }   /* v[i] is read first: out may be the start of v */
    else if (!t->i8) memcpy(out, v, (size_t)t->dim * 4);
    else for (i = 0; i < t->dim; i++) out[i] = (unsigned char)(signed char)(int)v[i];
}
static void from_raw(const Tab *t, const unsigned char *raw, float *out) {
    int i;
    if (t->bit) for (i = t->dim - 1; i >= 0; i--) out[i] = (float)(raw[i >> 3] >> (i & 7) & 1);
    else if (!t->i8) memcpy(out, raw, (size_t)t->dim * 4);
    else for (i = t->dim - 1; i >= 0; i--) out[i] = (float)(signed char)raw[i];   /* from the end: raw may be the start of out */
}
static int vec_write(Tab *t, sqlite3_int64 c, int p, const float *v) {
    int rc;
    if (c != t->buf_c) {
        if (!t->tail_known || c != t->tail_c) {              /* a place a deleted row left, an update */
            unsigned char *raw;
            if (!t->i8 && !t->bit) return chunk_write(t, c, p, 1, v);
            if (!(raw = sqlite3_malloc64((sqlite3_uint64)t->vb))) return SQLITE_NOMEM;
            to_raw(t, v, raw);
            rc = chunk_write(t, c, p, 1, raw);
            sqlite3_free(raw);
            return rc;
        }
        rc = buf_take(t, c, 0);
        if (rc != SQLITE_OK) return rc;
    }
    /* for a chunk that is in the database only buf_lo..buf_hi-1 hold vectors: keep that one stretch without holes */
    if (!t->buf_new && t->buf_lo < t->buf_hi && (p < t->buf_lo - 1 || p > t->buf_hi)) { rc = flush_chunk(t); if (rc != SQLITE_OK) return rc; }
    to_raw(t, v, t->buf + (size_t)p * t->vb);
    if (t->buf_lo >= t->buf_hi) { t->buf_lo = p; t->buf_hi = p + 1; }
    else { if (p < t->buf_lo) t->buf_lo = p; if (p >= t->buf_hi) t->buf_hi = p + 1; }
    return SQLITE_OK;
}
/* Read the vector at chunk c, place p. One chunk stays open for the reads of a search; closed when it is done. */
static int vec_read(Tab *t, sqlite3_int64 c, int p, float *out) {
    int rc = SQLITE_OK, again;
    char *tab;
    if (c == t->buf_c && (t->buf_new || (p >= t->buf_lo && p < t->buf_hi))) { from_raw(t, t->buf + (size_t)p * t->vb, out); return SQLITE_OK; }
    for (again = 0; again < 2; again++) {
        if (t->bl && t->bl_c != c) { if (sqlite3_blob_reopen(t->bl, c) != SQLITE_OK) close_blob(t); else t->bl_c = c; }
        if (!t->bl) {
            tab = sqlite3_mprintf("%s_chunks", t->name);
            rc = tab ? sqlite3_blob_open(t->db, t->schema, tab, "v", c, 0, &t->bl) : SQLITE_NOMEM;
            sqlite3_free(tab);
            if (rc != SQLITE_OK) { close_blob(t); return rc; }
            t->bl_c = c;
        }
        rc = sqlite3_blob_read(t->bl, out, t->vb, p * t->vb);
        if (rc == SQLITE_OK) { if (t->i8 || t->bit) from_raw(t, (const unsigned char *)out, out); return rc; }
        close_blob(t);                                       /* the handle may have gone stale: once more with a new one */
    }
    return rc;
}
static int load_tail(Tab *t) {
    int rc;
    sqlite3_int64 v;
    if (t->tail_known) return SQLITE_OK;
    rc = one_int(t, "SELECT value FROM %s WHERE key = 'tail_c'", t->info, &t->tail_c);
    if (rc == SQLITE_OK) { rc = one_int(t, "SELECT value FROM %s WHERE key = 'tail_n'", t->info, &v); t->tail_n = (int)v; }
    if (rc == SQLITE_OK) rc = one_int(t, "SELECT count(*) FROM %s", t->freet, &t->nfree);
    if (rc == SQLITE_OK) { t->tail_known = 1; t->tail_dirty = 0; }
    return rc;
}
static int still_mine(Tab *t) {
    sqlite3_int64 v = 0;
    return one_int(t, "SELECT value FROM %s WHERE key = 'uid'", t->info, &v) == SQLITE_OK && v == t->uid;
}
static int flush_tail1(Tab *t) {
    int rc = flush_chunk(t);
    if (rc != SQLITE_OK || !t->tail_known || !t->tail_dirty) return rc;
    rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('tail_c', %.0s%lld)", "", t->tail_c);
    if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('tail_n', %.0s%lld)", "", t->tail_n);
    if (rc == SQLITE_OK) t->tail_dirty = 0;
    return rc;
}
static int flush_tail(Tab *t) {
    int rc;
    if (t->gone) return SQLITE_OK;
    rc = flush_tail1(t);
    if (rc != SQLITE_OK && !still_mine(t)) { t->gone = 1; t->buf_c = 0; t->tail_dirty = 0; t->wrote = 0; rc = SQLITE_OK; }
    return rc;
}
static int run1(sqlite3_stmt *st) { sqlite3_step(st); return sqlite3_reset(st); }
/* A place for a new vector: one a deleted row left, or the next of the last chunk, or the first of a new chunk. */
static int alloc_slot(Tab *t, sqlite3_int64 *c, int *p) {
    int rc = load_tail(t);
    if (rc != SQLITE_OK) return rc;
    if (t->nfree > 0) {
        sqlite3_int64 id;
        rc = prep(t, &t->popf, "SELECT id, c, p FROM %s LIMIT 1", t->freet);
        if (rc == SQLITE_OK) rc = prep(t, &t->delf, "DELETE FROM %s WHERE id = ?", t->freet);
        if (rc != SQLITE_OK) return rc;
        if (sqlite3_step(t->popf) != SQLITE_ROW) { sqlite3_reset(t->popf); t->nfree = 0; }
        else {
            id = sqlite3_column_int64(t->popf, 0); *c = sqlite3_column_int64(t->popf, 1); *p = sqlite3_column_int(t->popf, 2);
            sqlite3_reset(t->popf);
            sqlite3_bind_int64(t->delf, 1, id);
            rc = run1(t->delf);
            if (rc == SQLITE_OK) t->nfree--;
            return rc;
        }
    }
    if (t->tail_c == 0 || t->tail_n >= t->chunk) {
        rc = buf_take(t, t->tail_c + 1, 1);                  /* a new chunk: it goes to the database when it is written out */
        if (rc != SQLITE_OK) return rc;
        t->tail_c++; t->tail_n = 0;
    }
    *c = t->tail_c; *p = t->tail_n++; t->tail_dirty = 1;
    return SQLITE_OK;
}
/* Where the vector of a row is. SQLITE_NOTFOUND when there is no such row. */
static int find_slot(Tab *t, sqlite3_int64 id, sqlite3_int64 *c, int *p) {
    int rc = prep(t, &t->get, "SELECT c, p FROM %s WHERE rowid = ?", t->rows), found = 0;
    if (rc != SQLITE_OK) return rc;
    sqlite3_bind_int64(t->get, 1, id);
    if (sqlite3_step(t->get) == SQLITE_ROW) { *c = sqlite3_column_int64(t->get, 0); *p = sqlite3_column_int(t->get, 1); found = 1; }
    rc = sqlite3_reset(t->get);
    return rc != SQLITE_OK ? rc : found ? SQLITE_OK : SQLITE_NOTFOUND;
}

static void *bg_run(void *a) {
    Bg *b = (Bg *)a;
    KciVec *v = b->l2 ? kci_vec_new_l2(b->dim, 0, 0, 0) : kci_vec_new(b->dim, 0, 0);
    uint32_t i;
    float *q0 = malloc((size_t)b->dim * 4);
    int ok = v != NULL && q0 != NULL && b->n > 0 && kci_vec_keep_float(v, 1) == 0 && kci_vec_reserve(v, b->n) == 0;
    if (ok) memcpy(q0, b->vb[0], (size_t)b->dim * 4);
    for (i = 0; ok && i < b->n; i++) {
        if ((i & 1023) == 0 && __atomic_load_n(&b->stop, __ATOMIC_RELAXED)) ok = 0;
        else if (kci_vec_add(v, b->ids[i], b->vb[i / b->per] + (size_t)(i % b->per) * b->dim) < 0) ok = 0;
        if (ok && (i % b->per == b->per - 1 || i == b->n - 1)) { free(b->vb[i / b->per]); b->vb[i / b->per] = NULL; }
    }
    if (ok) ok = kci_vec_build_exact(v, 0, NULL) == 0;
    if (ok && !__atomic_load_n(&b->stop, __ATOMIC_RELAXED)) { uint64_t id; float sc; kci_vec_search_exact(v, q0, 1, 1, &id, &sc); }   /* what the first search makes */
    free(b->ids); bg_free_vf(b); free(q0); b->ids = NULL;
    if (!ok && v) { kci_vec_free(v); v = NULL; }
    b->ix = v; b->ok = ok;
    __atomic_store_n(&b->done, 1, __ATOMIC_RELEASE);
    return NULL;
}
static KciVec *bg_take(Tab *t) {                             /* waits for the thread; the index it made, or NULL */
    Bg *b = t->bg;
    KciVec *v;
    if (!b) return NULL;
    __atomic_store_n(&b->stop, 1, __ATOMIC_RELAXED);
    pthread_join(b->th, NULL);
    v = b->ok ? b->ix : NULL;
    free(b);
    t->bg = NULL;
    return v;
}
#if defined(__GNUC__) && !defined(__clang__)
#define KCIVEC_HOT __attribute__((optimize("O3")))
#else
#define KCIVEC_HOT
#endif
KCIVEC_HOT static float dist_l2(const float *a, const float *b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, r;
    int i = 0, j;
    for (; i + 8 <= n; i += 8) for (j = 0; j < 8; j++) { float d = a[i + j] - b[i + j]; s[j] += d * d; }
    r = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    for (; i < n; i++) { float d = a[i] - b[i]; r += d * d; }
    return sqrtf(r);
}
KCIVEC_HOT static float dist_cos(const float *a, const float *b, int n, float aa) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, w[8] = {0, 0, 0, 0, 0, 0, 0, 0}, r, bb;
    int i = 0, j;
    for (; i + 8 <= n; i += 8) for (j = 0; j < 8; j++) { s[j] += a[i + j] * b[i + j]; w[j] += b[i + j] * b[i + j]; }
    r = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]); bb = (w[0] + w[1]) + (w[2] + w[3]) + (w[4] + w[5]) + (w[6] + w[7]);
    for (; i < n; i++) { r += a[i] * b[i]; bb += b[i] * b[i]; }
    return aa > 0 && bb > 0 ? 1.0f - r / sqrtf(aa * bb) : 1.0f;
}
KCIVEC_HOT static float dist_l2_i8(const float *a, const signed char *b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, r;
    int i = 0, j;
    for (; i + 8 <= n; i += 8) for (j = 0; j < 8; j++) { float d = a[i + j] - (float)b[i + j]; s[j] += d * d; }
    r = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    for (; i < n; i++) { float d = a[i] - (float)b[i]; r += d * d; }
    return sqrtf(r);
}
KCIVEC_HOT static float dist_cos_i8(const float *a, const signed char *b, int n, float aa) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0}, w[8] = {0, 0, 0, 0, 0, 0, 0, 0}, r, bb;
    int i = 0, j;
    for (; i + 8 <= n; i += 8) for (j = 0; j < 8; j++) { float x = (float)b[i + j]; s[j] += a[i + j] * x; w[j] += x * x; }
    r = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]); bb = (w[0] + w[1]) + (w[2] + w[3]) + (w[4] + w[5]) + (w[6] + w[7]);
    for (; i < n; i++) { float x = (float)b[i]; r += a[i] * x; bb += x * x; }
    return aa > 0 && bb > 0 ? 1.0f - r / sqrtf(aa * bb) : 1.0f;
}
KCIVEC_HOT static float dist_bit(const unsigned char *a, const unsigned char *b, int n) {
    unsigned long long x, y, s = 0;
    int i = 0;
    for (; i + 8 <= n; i += 8) { memcpy(&x, a + i, 8); memcpy(&y, b + i, 8); s += (unsigned)__builtin_popcountll(x ^ y); }
    for (; i < n; i++) s += (unsigned)__builtin_popcount((unsigned)(a[i] ^ b[i]));
    return sqrtf((float)s);
}
typedef struct Conn { sqlite3 *db; unsigned char *key; int n; int gen; struct Conn *next; } Conn;   /* gen: counts the calls of kcivec_key */
static Conn *g_conn;
static pthread_mutex_t g_conn_mu = PTHREAD_MUTEX_INITIALIZER;
static sqlite3_int64 g_ix[3];    /* counted for the tests: saved indexes mapped, read with a key, refused with a key */
static void conn_free(void *p) {
    Conn *c = p, **q;
    pthread_mutex_lock(&g_conn_mu);
    for (q = &g_conn; *q; q = &(*q)->next) if (*q == c) { *q = c->next; break; }
    pthread_mutex_unlock(&g_conn_mu);
    if (c->key) { memset(c->key, 0, (size_t)c->n); sqlite3_free(c->key); }
    sqlite3_free(c);
}
/* A copy of the key of db (sqlite3_free it after zeroing); NULL when none is set. */
static unsigned char *conn_key2(sqlite3 *db, int *n, int *gen) {
    Conn *c;
    unsigned char *out = NULL;
    pthread_mutex_lock(&g_conn_mu);
    for (c = g_conn; c; c = c->next) if (c->db == db) break;
    if (c && gen) *gen = c->gen;
    if (c && c->key && c->n > 0 && (out = sqlite3_malloc(c->n)) != NULL) { memcpy(out, c->key, (size_t)c->n); *n = c->n; }
    pthread_mutex_unlock(&g_conn_mu);
    return out;
}
static unsigned char *conn_key(sqlite3 *db, int *n) { return conn_key2(db, n, NULL); }
static void key_done(unsigned char *k, int n) { if (k) { memset(k, 0, (size_t)n); sqlite3_free(k); } }
static sqlite3_int64 g_sk[4];   /* counted for the tests: copies made, searches by a copy, rows read for them, searches that read the table after all */
static void sk_count(int i, sqlite3_int64 n) { __atomic_fetch_add(&g_sk[i], n, __ATOMIC_RELAXED); }
static void sk_free(Tab *t) {
    Sk *s = t->sk;
    if (!s) return;
    sqlite3_free(s->id); sqlite3_free(s->used); sqlite3_free(s->code); sqlite3_free(s->sc); sqlite3_free(s->err); sqlite3_free(s->nn); sqlite3_free(s);
    t->sk = NULL;
}
KCIVEC_HOT static float dot_f_i8(const float *a, const signed char *b, int n) {
    float s[32], r = 0;
    int i = 0, j;
    for (j = 0; j < 32; j++) s[j] = 0;
    for (; i + 32 <= n; i += 32) for (j = 0; j < 32; j++) s[j] += a[i + j] * (float)b[i + j];
    for (j = 0; j < 32; j++) r += s[j];
    for (; i < n; i++) r += a[i] * (float)b[i];
    return r;
}
/* the copy of one row (x: its floats) at a place */
KCIVEC_HOT static void sk_put(const Tab *t, Sk *s, sqlite3_int64 slot, const float *x, const unsigned char *raw) {
    signed char *c = s->code + (size_t)slot * t->dim;
    const int dim = t->dim;
    float m = 0, inv = 1, e = 0, nn = 0, sc, r;
    int j;
    if (t->i8 && !s->cos) {                                  /* the row itself */
        int w = 0;
        memcpy(c, raw, (size_t)dim);
        for (j = 0; j < dim; j++) w += (int)c[j] * (int)c[j];
        s->sc[slot] = 1; s->err[slot] = 0; s->nn[slot] = (float)w;
        return;
    }
    if (s->cos) {
        for (j = 0; j < dim; j++) nn += x[j] * x[j];
        if (!(nn > 0) || !isfinite(nn)) { memset(c, 0, (size_t)dim); s->sc[slot] = 0; s->nn[slot] = 0; s->err[slot] = INFINITY; return; }
        inv = 1.0f / sqrtf(nn); nn = 0;
    }
    {
        float mm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (j = 0; j + 8 <= dim; j += 8) { int u; for (u = 0; u < 8; u++) { float a = fabsf(x[j + u]); mm[u] = a > mm[u] ? a : mm[u]; } }
        for (; j < dim; j++) { float a = fabsf(x[j]); if (a > m) m = a; }
        for (j = 0; j < 8; j++) if (mm[j] > m) m = mm[j];
    }
    m *= inv;
    if (!(m > 0) || !isfinite(m)) { memset(c, 0, (size_t)dim); s->sc[slot] = 0; s->nn[slot] = 0; s->err[slot] = m > 0 ? INFINITY : 0; return; }
    sc = m / 127.0f; r = 127.0f / m;
    {
        float ee[8] = {0, 0, 0, 0, 0, 0, 0, 0}, ww[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (j = 0; j + 8 <= dim; j += 8) {
            int u;
            int ci[8];
            for (u = 0; u < 8; u++) {                        /* |y r| <= 127 up to rounding: no clamp needed, 127.5 still gives 127 */
                float y = x[j + u] * inv, v = y * r, xp;
                ci[u] = (int)(v + (v < 0 ? -0.5f : 0.5f));
                xp = (float)ci[u] * sc; ee[u] += (y - xp) * (y - xp); ww[u] += xp * xp;
            }
            for (u = 0; u < 8; u++) c[j + u] = (signed char)ci[u];
        }
        for (; j < dim; j++) {
            float y = x[j] * inv, v = y * r, xp;
            int ci = (int)(v + (v < 0 ? -0.5f : 0.5f));
            c[j] = (signed char)ci; xp = (float)ci * sc; e += (y - xp) * (y - xp); nn += xp * xp;
        }
        for (j = 0; j < 8; j++) { e += ee[j]; nn += ww[j]; }
    }
    s->sc[slot] = sc; s->nn[slot] = nn; s->err[slot] = sqrtf(e) * 1.001f + (s->cos ? 1e-5f : 1e-9f * m);
}
static void hit_put(float *hd, uint64_t *hi, int *n, int kk, float d, uint64_t id) {   /* the kk smallest; the largest at [0]; hi may be NULL */
    int i;
    if (*n < kk) {
        i = (*n)++;
        while (i > 0 && hd[(i - 1) / 2] < d) { hd[i] = hd[(i - 1) / 2]; if (hi) hi[i] = hi[(i - 1) / 2]; i = (i - 1) / 2; }
    } else if (d < hd[0]) {
        i = 0;
        for (;;) {
            int l = 2 * i + 1, m;
            if (l >= *n) break;
            m = l + 1 < *n && hd[l + 1] > hd[l] ? l + 1 : l;
            if (hd[m] <= d) break;
            hd[i] = hd[m]; if (hi) hi[i] = hi[m]; i = m;
        }
    } else return;
    hd[i] = d; if (hi) hi[i] = id;
}
static int vec_read(Tab *t, sqlite3_int64 c, int p, float *out);
/* The kk nearest by the copy. -2: read the table instead (too many rows are left to compare). -1: *prc is set. */
static int sk_search(Tab *t, const float *q, float qq, int kk, const KciVecIdList *allow, uint64_t *out_ids, float *out_d, int *prc) {
    Sk *s = t->sk;
    const int dim = t->dim;
    float *lo = sqlite3_malloc64((sqlite3_uint64)s->nslot * 4), *hh = sqlite3_malloc64((sqlite3_uint64)kk * 4), *x = sqlite3_malloc64((sqlite3_uint64)dim * 4 * 2), *qn = x ? x + dim : NULL;
    const float *qv = q;
    float qs = qq, U;
    sqlite3_int64 i, nc = 0;
    int nh = 0, n = 0, rc = SQLITE_OK, j;
    if (!lo || !hh || !x) { sqlite3_free(lo); sqlite3_free(hh); sqlite3_free(x); *prc = SQLITE_NOMEM; return -1; }
    if (s->cos) {
        float inv;
        if (!(qq > 0) || !isfinite(qq)) { sqlite3_free(lo); sqlite3_free(hh); sqlite3_free(x); return -2; }
        inv = 1.0f / sqrtf(qq); qs = 0;
        for (j = 0; j < dim; j++) { qn[j] = q[j] * inv; qs += qn[j] * qn[j]; }
        qv = qn;
    }
    for (i = 0; i < s->nslot; i++) {
        float a2, dl, l, h;
        if (!s->used[i] || (allow && !kci_vec_filter_id_list(s->id[i], (void *)allow))) { lo[i] = INFINITY; continue; }
        if (!(s->err[i] < INFINITY)) { lo[i] = -1; hit_put(hh, NULL, &nh, kk, INFINITY, 0); continue; }
        a2 = qs - 2.0f * s->sc[i] * dot_f_i8(qv, s->code + (size_t)i * dim, dim) + s->nn[i];
        dl = 1e-5f * (qs + s->nn[i]) + 1e-30f;               /* what the float sums may be off by */
        l = a2 - dl; l = l > 0 ? sqrtf(l) : 0; l -= s->err[i];
        h = a2 + dl; h = (h > 0 ? sqrtf(h) : 0) + s->err[i];
        lo[i] = l;
        hit_put(hh, NULL, &nh, kk, h, 0);
    }
    U = nh < kk ? INFINITY : hh[0];                          /* kk rows are no farther than this */
    for (i = 0; i < s->nslot; i++) if (lo[i] <= U) nc++;
    if (nc > s->nslot / 10 + 100) { sqlite3_free(lo); sqlite3_free(hh); sqlite3_free(x); sk_count(3, 1); return -2; }
    sk_count(1, 1); sk_count(2, nc);
    for (i = 0; i < s->nslot && rc == SQLITE_OK; i++) {
        if (!(lo[i] <= U)) continue;
        rc = vec_read(t, i / t->chunk + 1, (int)(i % t->chunk), x);
        if (rc == SQLITE_OK) hit_put(out_d, out_ids, &n, kk, t->l2 ? dist_l2(q, x, dim) : dist_cos(q, x, dim, qq), s->id[i]);
    }
    close_blob(t);
    sqlite3_free(lo); sqlite3_free(hh); sqlite3_free(x);
    if (rc != SQLITE_OK) { *prc = rc; return -1; }
    return n;
}
/* The kk nearest rows by reading every vector of the table; the largest distance is kept at hd[0] (a heap).
 * allow: only these rowids (sorted), or NULL. snap: also start the thread that makes the index. Returns the number
 * found, in no order (the caller works the distances out again and sorts), or -1 with *prc set. */
static int scan_table(Tab *t, const float *q, int kk, const KciVecIdList *allow, int snap, sqlite3_int64 ver, uint64_t *out_ids, float *out_d, int *prc) {
    sqlite3_stmt *st = NULL;
    sqlite3_int64 nchunk = 0, cnt = 0, c;
    uint64_t *slot_id = NULL;
    unsigned char *used = NULL;                              /* 1: a row, 3: a row the condition lets through */
    Bg *b = NULL;
    char *sql;
    float qq = 0, *f8 = NULL;
    unsigned char *qb = NULL;                                /* the query as bits */
    Sk *mk = NULL;                                           /* the small copy, made on the way (see Sk) */
    int rc, p, n = 0, i;
    for (i = 0; i < t->dim; i++) qq += q[i] * q[i];
    rc = flush_chunk(t);
    if (t->sk && (!t->capped || t->sk->ver != ver || t->sk->gen != t->gen || t->sk->cos != !t->l2)) sk_free(t);
    if (rc == SQLITE_OK && t->sk && kk > 0) {
        n = sk_search(t, q, qq, kk, allow, out_ids, out_d, &rc);
        if (n >= 0) return n;
        if (n == -1) { *prc = rc; return -1; }
        n = 0; rc = SQLITE_OK;
    }
    if (rc == SQLITE_OK && t->bit) { if ((qb = sqlite3_malloc64((sqlite3_uint64)t->vb))) to_raw(t, q, qb); else rc = SQLITE_NOMEM; }
    if (rc == SQLITE_OK) rc = one_int(t, "SELECT max(id) FROM %s", t->chunks, &nchunk);
    if (rc == SQLITE_OK && nchunk > 0) {
        slot_id = sqlite3_malloc64((sqlite3_uint64)nchunk * t->chunk * 8); used = sqlite3_malloc64((sqlite3_uint64)nchunk * t->chunk);
        if (!slot_id || !used) rc = SQLITE_NOMEM;
        else {
            memset(used, 0, (size_t)nchunk * t->chunk);
            sql = sqlite3_mprintf("SELECT rowid, c, p FROM %s", t->rows);
            rc = sql ? sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) {
                uint64_t id = (uint64_t)sqlite3_column_int64(st, 0);
                c = sqlite3_column_int64(st, 1); p = sqlite3_column_int(st, 2);
                if (c >= 1 && c <= nchunk && p >= 0 && p < t->chunk && !used[(c - 1) * t->chunk + p]) {
                    slot_id[(c - 1) * t->chunk + p] = id; cnt++;
                    used[(c - 1) * t->chunk + p] = !allow || kci_vec_filter_id_list(id, (void *)allow) ? 3 : 1;
                }
                rc = SQLITE_OK;
            }
            sqlite3_finalize(st); st = NULL;
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        }
        if (rc == SQLITE_OK && !t->sk && t->capped && !t->bit && !snap && cnt > 0 && t->maxmb > 0 && t->sk_seen && t->sk_ver == ver && t->sk_gen == t->gen && (double)nchunk * t->chunk * (t->dim + 21.0) / 1048576.0 <= t->maxmb) {
            const sqlite3_uint64 ns = (sqlite3_uint64)nchunk * t->chunk;
            mk = sqlite3_malloc64(sizeof(*mk));
            if (mk) {
                memset(mk, 0, sizeof(*mk));
                mk->nslot = (sqlite3_int64)ns; mk->ver = ver; mk->gen = t->gen; mk->cos = !t->l2;
                mk->code = sqlite3_malloc64(ns * t->dim); mk->sc = sqlite3_malloc64(ns * 4); mk->err = sqlite3_malloc64(ns * 4); mk->nn = sqlite3_malloc64(ns * 4);
                if (t->i8 && mk->cos) f8 = sqlite3_malloc64((sqlite3_uint64)t->dim * 4);
                if (!mk->code || !mk->sc || !mk->err || !mk->nn || (t->i8 && mk->cos && !f8)) { sqlite3_free(mk->code); sqlite3_free(mk->sc); sqlite3_free(mk->err); sqlite3_free(mk->nn); sqlite3_free(mk); mk = NULL; }
            }
        }
        if (rc == SQLITE_OK && snap && cnt > 0 && cnt < 0x7fffffff) {
            b = calloc(1, sizeof(*b));
            if (b) {
                b->dim = t->dim; b->l2 = t->l2;
                b->per = (uint32_t)((16u << 20) / ((size_t)t->dim * 4)); if (!b->per) b->per = 1;
                b->nb = (uint32_t)((cnt + b->per - 1) / b->per);
                b->ids = malloc((size_t)cnt * 8); b->vb = calloc(b->nb, sizeof(float *));
            }
            if (b && (!b->ids || !b->vb)) { free(b->ids); free(b->vb); free(b); b = NULL; }
        }
        if (rc == SQLITE_OK) {
            sql = sqlite3_mprintf("SELECT id, v FROM %s", t->chunks);
            rc = sql ? sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) {
                const unsigned char *v = sqlite3_column_blob(st, 1);
                const unsigned char *u;
                c = sqlite3_column_int64(st, 0);
                rc = SQLITE_OK;
                if (c < 1 || c > nchunk || sqlite3_column_bytes(st, 1) != t->chunk * t->vb) { rc = SQLITE_CORRUPT; break; }
                u = used + (c - 1) * t->chunk;
                for (p = 0; p < t->chunk; p++) {
                    const unsigned char *xr = v + (size_t)p * t->vb;
                    const float *x = (const float *)xr;      /* read as floats only when the column is float */
                    float d;
                    if (!u[p]) continue;
                    if (mk) { if (f8) from_raw(t, xr, f8); sk_put(t, mk, (c - 1) * t->chunk + p, f8 ? f8 : x, xr); }
                    if (b && b->n < (uint32_t)cnt) {
                        float **blk = &b->vb[b->n / b->per];
                        if (!*blk && !(*blk = malloc((size_t)b->per * t->dim * 4))) { free(b->ids); bg_free_vf(b); free(b); b = NULL; t->bg_fail = 1; }
                        else { b->ids[b->n] = slot_id[(c - 1) * t->chunk + p]; from_raw(t, xr, *blk + (size_t)(b->n % b->per) * t->dim); b->n++; }
                    }
                    if (u[p] != 3 || kk <= 0) continue;
                    if (t->bit) d = dist_bit(qb, xr, t->vb);
                    else if (t->i8) d = t->l2 ? dist_l2_i8(q, (const signed char *)xr, t->dim) : dist_cos_i8(q, (const signed char *)xr, t->dim, qq);
                    else d = t->l2 ? dist_l2(q, x, t->dim) : dist_cos(q, x, t->dim, qq);
                    if (n < kk) {                            /* up */
                        i = n++;
                        while (i > 0 && out_d[(i - 1) / 2] < d) { out_d[i] = out_d[(i - 1) / 2]; out_ids[i] = out_ids[(i - 1) / 2]; i = (i - 1) / 2; }
                        out_d[i] = d; out_ids[i] = slot_id[(c - 1) * t->chunk + p];
                    } else if (d < out_d[0]) {               /* in place of the largest, down */
                        uint64_t id = slot_id[(c - 1) * t->chunk + p];
                        i = 0;
                        for (;;) {
                            int l = 2 * i + 1, m;
                            if (l >= n) break;
                            m = l + 1 < n && out_d[l + 1] > out_d[l] ? l + 1 : l;
                            if (out_d[m] <= d) break;
                            out_d[i] = out_d[m]; out_ids[i] = out_ids[m]; i = m;
                        }
                        out_d[i] = d; out_ids[i] = id;
                    }
                }
            }
            sqlite3_finalize(st);
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        }
    }
    sqlite3_free(f8);
    t->sk_seen = 1; t->sk_ver = ver; t->sk_gen = t->gen;
    if (mk) {
        if (rc == SQLITE_OK) { sqlite3_int64 j; for (j = 0; j < mk->nslot; j++) if (used[j]) used[j] = 1; mk->id = slot_id; mk->used = used; slot_id = NULL; used = NULL; t->sk = mk; sk_count(0, 1); }
        else { sqlite3_free(mk->code); sqlite3_free(mk->sc); sqlite3_free(mk->err); sqlite3_free(mk->nn); sqlite3_free(mk); }
    }
    sqlite3_free(slot_id); sqlite3_free(used); sqlite3_free(qb);
    if (b) {
        if (rc == SQLITE_OK && b->n == (uint32_t)cnt && pthread_create(&b->th, NULL, bg_run, b) == 0) { t->bg = b; t->bg_gen = t->gen; t->bg_ver = ver; }
        else { free(b->ids); bg_free_vf(b); free(b); t->bg_fail = 1; }
    } else if (snap && cnt > 0) t->bg_fail = 1;
    if (rc != SQLITE_OK) { *prc = rc == SQLITE_CORRUPT ? tab_err(t, "a stored vector could not be read") : rc; return -1; }
    return n;
}

/* Make the in-memory index true for the table as this connection sees it: keep it, map the saved one, or read the rows. */
/* scan (may be NULL: the index is needed now): set to 1 when the caller should read the table itself this time, to 2
 * when it should also start the thread that makes the index; t->ix is then NULL. */
static int find_slot(Tab *t, sqlite3_int64 id, sqlite3_int64 *c, int *p);
static int flush_chunk(Tab *t);
/* The changed rowids and the vectors they have now. SQLITE_FULL: no log, or too long for this to pay. */
static int delta_load(Tab *t) {
    sqlite3_stmt *st = NULL;
    sqlite3_int64 nd = 0, cnt = 0, lim;
    char *sql;
    size_t i;
    int rc;
    sqlite3_free(t->dl_ids); sqlite3_free(t->dl_live); sqlite3_free(t->dl_vf);
    t->dl_ids = t->dl_live = NULL; t->dl_vf = NULL; t->dl_n = t->dl_nl = 0;
    if (one_int(t, "SELECT count(DISTINCT id) FROM %s", t->chg, &nd) != SQLITE_OK) return SQLITE_FULL;
    rc = one_int(t, "SELECT count(*) FROM %s", t->rows, &cnt);
    if (rc != SQLITE_OK) return rc;
    lim = cnt / 10 + 1000; if (lim > 50000) lim = 50000;
    if (nd > lim) return SQLITE_FULL;
    t->dl_stale = 0;
    if (nd == 0) return SQLITE_OK;
    t->dl_ids = sqlite3_malloc64((sqlite3_uint64)nd * 8); t->dl_live = sqlite3_malloc64((sqlite3_uint64)nd * 8); t->dl_vf = sqlite3_malloc64((sqlite3_uint64)nd * t->dim * 4);
    if (!t->dl_ids || !t->dl_live || !t->dl_vf) return SQLITE_NOMEM;
    sql = sqlite3_mprintf("SELECT DISTINCT id FROM %s ORDER BY id", t->chg);
    rc = sql ? sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) { if (t->dl_n < (size_t)nd) t->dl_ids[t->dl_n++] = (uint64_t)sqlite3_column_int64(st, 0); rc = SQLITE_OK; }
    sqlite3_finalize(st);
    if (rc == SQLITE_DONE) rc = flush_chunk(t);
    for (i = 0; i < t->dl_n && rc == SQLITE_OK; i++) {
        sqlite3_int64 cc;
        int pp;
        rc = find_slot(t, (sqlite3_int64)t->dl_ids[i], &cc, &pp);
        if (rc == SQLITE_NOTFOUND) { rc = SQLITE_OK; continue; }
        if (rc == SQLITE_OK) rc = vec_read(t, cc, pp, t->dl_vf + t->dl_nl * t->dim);
        if (rc == SQLITE_OK) t->dl_live[t->dl_nl++] = t->dl_ids[i];
    }
    close_blob(t);
    return rc;
}
static int ensure_index(Tab *t, int *scan) {
    sqlite3_stmt *st = NULL;
    sqlite3_int64 ver, sv, cnt, nchunk, c;
    uint64_t *slot_id = NULL;
    unsigned char *used = NULL;
    char *sql;
    float *f8 = NULL;
    int rc, p, logd;
    rc = read_version(t, &ver);
    if (rc != SQLITE_OK) return rc;
    t->capped = 0;
    if (t->ix && !t->dirty && t->delta && !t->want_graph && !t->no_attach) {
        char *end;
        if (ver == t->ver && !t->dl_stale) return SQLITE_OK;
        end = info_text(t, "saved_file");                    /* still the file that is mapped? then only the log is read again */
        rc = end && t->att_end && !strcmp(end, t->att_end) ? delta_load(t) : SQLITE_FULL;
        sqlite3_free(end);
        if (rc == SQLITE_OK) { t->ver = ver; return SQLITE_OK; }
        if (rc != SQLITE_FULL) return rc;
    } else if (t->ix && !t->dirty && ver == t->ver) return SQLITE_OK;
    drop_index(t);
    /* The saved index stands for the committed table at saved_version: not usable while this connection has rows of its own
     * that are not committed. The file name holds a random stamp kept in the database, so a file from another state of
     * the database is not taken for this one. */
    logd = one_int(t, "SELECT value FROM %s WHERE key = 'saved_log'", t->info, &sv) == SQLITE_OK && sv == 1 && !(ver == t->no_att_ver && !t->wrote);
    if (!t->want_graph && !t->no_attach && ver > 0 && one_int(t, "SELECT value FROM %s WHERE key = 'saved_version'", t->info, &sv) == SQLITE_OK && (logd || (!t->wrote && sv == ver))) {
        char *path = saved_path(t);
        sqlite3_int64 want = 0, have = 0;
        if (path && one_int(t, "SELECT value FROM %s WHERE key = 'saved_size'", t->info, &want) == SQLITE_OK && want > 0 &&
            (file_sum(path, 0, &have, NULL) != 0 || have != want)) { sqlite3_free(path); path = NULL; }   /* not the file that was saved */
        if (path) {
            sqlite3_int64 enc = 0;
            KciVec *v;
            int isl = 0;
            if (one_int(t, "SELECT value FROM %s WHERE key = 'saved_enc'", t->info, &enc) == SQLITE_OK && enc == 1) {
                int kn = 0, kg = 0;
                unsigned char *key = conn_key2(t->db, &kn, &kg);   /* no key: as with no saved index */
                const int tried = key && t->enc_bad && t->enc_bad_gen == kg && !strcmp(t->enc_bad, path);
                v = key && !tried ? kci_vec_load_ex(path, key, kn, KCI_VEC_LOAD_AUTH_ONLY) : NULL;
                if (key && !tried) __atomic_fetch_add(&g_ix[v ? 1 : 2], 1, __ATOMIC_RELAXED);
                if (key && !tried && !v) { sqlite3_free(t->enc_bad); t->enc_bad = sqlite3_mprintf("%s", path); t->enc_bad_gen = kg; }
                key_done(key, kn); isl = 1;
            } else { v = kci_vec_attach(path); if (v) __atomic_fetch_add(&g_ix[0], 1, __ATOMIC_RELAXED); }
            if (v && one_int(t, logd ? "SELECT value FROM %s WHERE key = 'saved_count'" : "SELECT count(*) FROM %s", logd ? t->info : t->rows, &cnt) == SQLITE_OK &&
                kci_vec_dim(v) == t->dim && kci_vec_is_l2(v) == t->l2 && (sqlite3_int64)kci_vec_count(v) == cnt && cnt > 0) {
                if (kci_vec_is_built(v) == 1) kci_vec_attach_ids(v);
                t->ix = v; t->built = 1; t->attached = 1; t->loaded = isl; t->ver = ver; t->nofloat = !kci_vec_has_floats(v);
                rc = SQLITE_OK;
                if (logd) { t->delta = 1; t->att_end = info_text(t, "saved_file"); rc = t->att_end ? delta_load(t) : SQLITE_NOMEM; }
                sqlite3_free(path);
                if (rc == SQLITE_OK) return SQLITE_OK;
                drop_index(t);
                if (rc != SQLITE_FULL) return rc;
                t->no_att_ver = ver;                         /* the log is too long: as with no saved index */
                v = NULL; path = NULL;
            }
            if (v) kci_vec_free(v);
            sqlite3_free(path);
        }
    }
    if (t->want_graph) scan = NULL;
    if (scan && t->maxmb < 0) { sqlite3_int64 kb = 0; t->maxmb = one_int(t, "SELECT coalesce((SELECT value FROM %s WHERE key = 'max_memory_kb'), -1)", t->info, &kb) != SQLITE_OK || kb < 0 ? g_maxmb : kb / 1024.0; }
    if (scan && t->bit && !t->bg) { *scan = 1; return SQLITE_OK; }
    if (scan && t->maxmb > 0 && !t->bg && one_int(t, "SELECT count(*) FROM %s", t->rows, &cnt) == SQLITE_OK && (double)cnt * t->dim * 5.0 / 1048576.0 > t->maxmb) { *scan = 1; t->capped = 1; return SQLITE_OK; }
    if (t->bg && (!scan || t->wrote || __atomic_load_n(&t->bg->done, __ATOMIC_ACQUIRE))) {
        KciVec *v = bg_take(t);                              /* done, or not to be waited for: the table changed under it */
        if (v && !t->wrote && t->gen == t->bg_gen && ver == t->bg_ver) { t->ix = v; t->built = 1; t->ver = ver; t->nscan = 0; return SQLITE_OK; }
        if (v) kci_vec_free(v);
        t->bg_fail = 1;
    }
    if (scan && g_bg && !t->wrote && !t->bg_fail) { *scan = t->bg || t->nscan++ == 0 ? 1 : 2; return SQLITE_OK; }
    t->ix = t->l2 ? kci_vec_new_l2(t->dim, 0, 0, 0) : kci_vec_new(t->dim, 0, 0);
    if (!t->ix) return SQLITE_NOMEM;
    kci_vec_keep_float(t->ix, t->want_graph != 2);
    t->nofloat = t->want_graph == 2;
    rc = flush_chunk(t);
    if (rc == SQLITE_OK) rc = one_int(t, "SELECT max(id) FROM %s", t->chunks, &nchunk);
    if (rc == SQLITE_OK && nchunk > 0) {
        slot_id = sqlite3_malloc64((sqlite3_uint64)nchunk * t->chunk * 8); used = sqlite3_malloc64((sqlite3_uint64)nchunk * t->chunk);
        if (!slot_id || !used) rc = SQLITE_NOMEM;
        else {
            memset(used, 0, (size_t)nchunk * t->chunk);
            sql = sqlite3_mprintf("SELECT rowid, c, p FROM %s", t->rows);
            rc = sql ? sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) {
                c = sqlite3_column_int64(st, 1); p = sqlite3_column_int(st, 2);
                if (c >= 1 && c <= nchunk && p >= 0 && p < t->chunk) { slot_id[(c - 1) * t->chunk + p] = (uint64_t)sqlite3_column_int64(st, 0); used[(c - 1) * t->chunk + p] = 1; }
                rc = SQLITE_OK;
            }
            sqlite3_finalize(st); st = NULL;
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        }
        if (rc == SQLITE_OK) {
            sql = sqlite3_mprintf("SELECT id, v FROM %s", t->chunks);
            rc = sql ? sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) {
                const unsigned char *v = sqlite3_column_blob(st, 1);
                c = sqlite3_column_int64(st, 0);
                rc = SQLITE_OK;
                if (c < 1 || c > nchunk || sqlite3_column_bytes(st, 1) != t->chunk * t->vb) { rc = SQLITE_CORRUPT; break; }
                if ((t->i8 || t->bit) && !f8 && !(f8 = sqlite3_malloc64((sqlite3_uint64)t->dim * 4))) { rc = SQLITE_NOMEM; break; }
                for (p = 0; p < t->chunk; p++) {
                    const unsigned char *xr = v + (size_t)p * t->vb;
                    if (!used[(c - 1) * t->chunk + p]) continue;
                    if (f8) from_raw(t, xr, f8);
                    if (kci_vec_add(t->ix, slot_id[(c - 1) * t->chunk + p], f8 ? f8 : (const float *)xr) < 0) { rc = SQLITE_CORRUPT; break; }
                }
            }
            sqlite3_free(f8);
            sqlite3_finalize(st);
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        }
    }
    sqlite3_free(slot_id); sqlite3_free(used);
    if (rc != SQLITE_OK) { drop_index(t); return rc == SQLITE_CORRUPT ? tab_err(t, "a stored vector could not be read into the index") : rc; }
    if (kci_vec_count(t->ix) > 0) {
        if ((t->want_graph ? kci_vec_build(t->ix, 0, NULL) : kci_vec_build_exact(t->ix, 0, NULL)) != 0) { drop_index(t); return tab_err(t, "the index could not be made"); }
        t->built = 1;
    }
    t->ver = ver;
    return SQLITE_OK;
}

static void fin_all(Tab *t) {
    sqlite3_stmt **s[] = { &t->ins, &t->del, &t->get, &t->updr, &t->qver, &t->insm, &t->delm, &t->getm, &t->updm, &t->newc, &t->popf, &t->delf, &t->pushf, &t->getk, &t->updk, &t->keyq, &t->logi };
    size_t i;
    close_blob(t);
    for (i = 0; i < sizeof(s) / sizeof(s[0]); i++) { sqlite3_finalize(*s[i]); *s[i] = NULL; }
}
static void tab_free(Tab *t) {
    int i;
    sqlite3_free(t->enc_bad); t->enc_bad = NULL;
    for (i = 0; i < t->nsub; i++) if (t->sub[i]) tab_free((Tab *)t->sub[i]);
    sk_free(t);
    fin_all(t);
    { KciVec *v = bg_take(t); if (v) kci_vec_free(v); }
    drop_index(t);
    sqlite3_free(t->fc_key); sqlite3_free(t->fc_ids);
    for (i = 0; i < t->nmeta; i++) sqlite3_free(t->meta[i]);
    sqlite3_free(t->buf);
    sqlite3_free(t->schema); sqlite3_free(t->name); sqlite3_free(t->rows); sqlite3_free(t->chunks); sqlite3_free(t->freet); sqlite3_free(t->metat); sqlite3_free(t->info); sqlite3_free(t->chg);
    sqlite3_free(t);
}

static int metric_of(const char *spec) {
    const char *p;
    int n = 0;
    for (p = spec; *p; p++) if (!sqlite3_strnicmp(p, "distance_metric", 15)) break;
    if (!*p) return -1;
    p += 15;
    while (*p == ' ') p++;
    if (*p != '=') return -2;
    p++;
    while (*p == ' ') p++;
    while (p[n] && p[n] != ' ' && p[n] != ',' && p[n] != ')') n++;
    if (n == 6 && !sqlite3_strnicmp(p, "cosine", 6)) return 0;
    if (n == 2 && !sqlite3_strnicmp(p, "l2", 2)) return 1;
    if (n == 2 && !sqlite3_strnicmp(p, "l1", 2)) return 2;
    if (n == 7 && !sqlite3_strnicmp(p, "hamming", 7)) return 3;
    return -2;
}
static int is_vec_arg(const char *a) { return !sqlite3_strlike("%float%[%", a, 0) || !sqlite3_strlike("% int8%[%", a, 0) || !sqlite3_strlike("% bit%[%", a, 0); }
/* aux: NULL, or not NULL for the table object of a further vector column (no declaration to SQLite, see Tab.sub) */
static int tab_init(sqlite3 *db, void *aux, int argc, const char *const *argv, sqlite3_vtab **out, char **err, int create) {
    Tab *t;
    const char *spec = argc > 3 ? argv[3] : "", *b;
    char col[64], pkn[64] = "";
    sqlite3_str *decl, *mk;
    sqlite3_int64 v;
    char *sql;
    int dim = 0, i = 0, a, rc, pk = 0, a0 = 3, iv = -1, nopt = 0, i8 = 0, met, subarg[MAXSUB];
    const int is_sub = aux != NULL;
    if (argc > 4 && !sqlite3_strlike("%primary key%", argv[3], 0)) {   /* the key column comes first, as sqlite-vec users write it */
        const char *p = argv[3];
        while (*p == ' ') p++;
        while (*p && *p != ' ' && i < 63) pkn[i++] = *p++;
        pkn[i] = 0; i = 0;
        pk = !sqlite3_strlike("%int%", p, 0) ? 1 : (!sqlite3_strlike("%text%", p, 0) || !sqlite3_strlike("%char%", p, 0)) ? 2 : -1;
        a0 = 4;
    }
    for (a = a0; a < argc && iv < 0; a++) if (is_vec_arg(argv[a])) iv = a;   /* the vector column, wherever it is written */
    for (a = a0; a < argc; a++) if (!sqlite3_strlike("chunk_size=%", argv[a] + strspn(argv[a], " "), 0)) nopt++;
    spec = iv >= 0 ? argv[iv] : "";
    while (*spec == ' ') spec++;
    while (spec[i] && spec[i] != ' ' && spec[i] != '[' && i < 63) { col[i] = spec[i]; i++; }
    col[i] = 0;
    b = strchr(spec, '[');
    if (b) dim = atoi(b + 1);
    i8 = !b || !sqlite3_strlike("%float%[%", spec, 0) ? 0 : !sqlite3_strlike("% int8%[%", spec, 0) ? 1 : !sqlite3_strlike("% bit%[%", spec, 0) ? 2 : 0;   /* 1: int8, 2: bit */
    met = metric_of(spec);
    if (i8 == 2 && (dim % 8 || (met != -1 && met != 3))) {
        *err = sqlite3_mprintf("kcivec: a bit[N] column needs N to be a multiple of 8, and its distance is the Hamming distance");
        return SQLITE_ERROR;
    }
    if (argc < 4 || argc - nopt > a0 + 1 + MAXMETA + MAXSUB || iv < 0 || !col[0] || (!i8 && sqlite3_strlike("%float%[%", spec, 0)) || dim <= 0 || dim > 65536 || pk < 0 || (pk && (!pkn[0] || !sqlite3_stricmp(pkn, col) || !sqlite3_stricmp(pkn, "rowid")))) {
        *err = sqlite3_mprintf("kcivec: write the vector column as  name float[N] ,  name int8[N]  or  name bit[N]  (optionally followed by distance_metric=cosine or l2), before it optionally  name integer primary key  or  name text primary key , after it up to %d other columns as  name type", MAXMETA);
        return SQLITE_ERROR;
    }
    if (met == 2) { *err = sqlite3_mprintf("kcivec: distance_metric=L1 is not there for a table column (cosine and L2 are; vec_distance_l1() works in a query)"); return SQLITE_ERROR; }
    if (met == -2 || (met == 3 && i8 != 2)) { *err = sqlite3_mprintf("kcivec: distance_metric is cosine or L2 (hamming for a bit[N] column)"); return SQLITE_ERROR; }
    t = sqlite3_malloc(sizeof(*t));
    if (!t) return SQLITE_NOMEM;
    memset(t, 0, sizeof(*t));
    if (!is_sub) sqlite3_vtab_config(db, SQLITE_VTAB_CONSTRAINT_SUPPORT, 1);
    t->maxmb = -1; t->forget = -1; t->is_sub = is_sub;
    t->db = db; t->pk = pk; t->dim = dim; t->l2 = met == 0 ? 0 : 1;
    t->i8 = i8 == 1; t->bit = i8 == 2; t->vb = i8 == 1 ? dim : i8 == 2 ? dim / 8 : dim * 4;
    t->chunk = CHUNK_BYTES / t->vb > 0 ? CHUNK_BYTES / t->vb : 1;
    t->schema = sqlite3_mprintf("%s", argv[1]); t->name = sqlite3_mprintf("%s", argv[2]);
    t->rows = sqlite3_mprintf("\"%w\".\"%w_rows\"", argv[1], argv[2]);
    t->chunks = sqlite3_mprintf("\"%w\".\"%w_chunks\"", argv[1], argv[2]);
    t->freet = sqlite3_mprintf("\"%w\".\"%w_free\"", argv[1], argv[2]);
    t->metat = sqlite3_mprintf("\"%w\".\"%w_meta\"", argv[1], argv[2]);
    t->info = sqlite3_mprintf("\"%w\".\"%w_info\"", argv[1], argv[2]);
    t->chg = sqlite3_mprintf("\"%w\".\"%w_changes\"", argv[1], argv[2]);
    decl = sqlite3_str_new(db); mk = sqlite3_str_new(db);
    sqlite3_str_appendall(decl, "CREATE TABLE x(");
    if (pk) sqlite3_str_appendf(decl, "\"%w\" %s, ", pkn, pk == 1 ? "INTEGER" : "TEXT");
    sqlite3_str_appendf(mk, "CREATE TABLE %s(rowid INTEGER PRIMARY KEY", t->metat);
    for (a = a0; a < argc; a++) {                            /* the other columns:  name type ; with a leading + no index is made */
        const char *p = argv[a];
        char nm[64], ty[32];
        int j = 0, k = 0, plus = 0;
        if (a == iv) { sqlite3_str_appendf(decl, "%s\"%w\"", a > a0 ? ", " : "", col); t->nbefore = t->nmeta; continue; }
        if (!sqlite3_strlike("chunk_size=%", p + strspn(p, " "), 0)) continue;   /* an option of sqlite-vec: nothing to set here */
        if (is_vec_arg(p)) {                                 /* a further vector column */
            while (*p == ' ') p++;
            while (*p && *p != ' ' && *p != '[' && j < 63) nm[j++] = *p++;
            nm[j] = 0;
            if (is_sub || t->nsub == MAXSUB || !nm[0] || !sqlite3_stricmp(nm, "distance") || !sqlite3_stricmp(nm, "k") || !sqlite3_stricmp(nm, "rowid") || !sqlite3_stricmp(nm, col) || !sqlite3_stricmp(nm, argv[2]) || (pk && !sqlite3_stricmp(nm, pkn))) {
                sqlite3_free(sqlite3_str_finish(decl)); sqlite3_free(sqlite3_str_finish(mk)); tab_free(t);
                *err = sqlite3_mprintf("kcivec: up to %d vector columns, each with a name of its own", MAXSUB + 1);
                return SQLITE_ERROR;
            }
            t->sub_pos[t->nsub] = t->nmeta + (a > iv ? 1 : 0) + t->nsub; subarg[t->nsub] = a; t->sub[t->nsub++] = NULL;
            sqlite3_str_appendf(decl, "%s\"%w\"", a > a0 ? ", " : "", nm);
            continue;
        }
        if (t->nmeta == MAXMETA) {
            sqlite3_free(sqlite3_str_finish(decl)); sqlite3_free(sqlite3_str_finish(mk)); tab_free(t);
            *err = sqlite3_mprintf("kcivec: up to %d other columns", MAXMETA);
            return SQLITE_ERROR;
        }
        while (*p == ' ' || *p == '+') { if (*p == '+') plus = 1; p++; }
        while (*p && *p != ' ' && j < 63) nm[j++] = *p++;
        nm[j] = 0;
        while (*p == ' ') p++;
        while (((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) && k < 31) ty[k++] = *p++;
        ty[k] = 0;
        if (!nm[0] || !sqlite3_stricmp(nm, "distance") || !sqlite3_stricmp(nm, "k") || !sqlite3_stricmp(nm, "rowid") || !sqlite3_stricmp(nm, col) || !sqlite3_stricmp(nm, argv[2]) || (pk && !sqlite3_stricmp(nm, pkn))) {
            sqlite3_free(sqlite3_str_finish(decl)); sqlite3_free(sqlite3_str_finish(mk)); tab_free(t);
            *err = sqlite3_mprintf("kcivec: a column needs a name of its own (not distance, k, rowid, the vector column or the table)");
            return SQLITE_ERROR;
        }
        t->mtype[t->nmeta] = !sqlite3_strlike("%int%", ty, 0) ? 'i' : (!sqlite3_strlike("%char%", ty, 0) || !sqlite3_strlike("%text%", ty, 0) || !sqlite3_strlike("%clob%", ty, 0)) ? 't'
                             : !sqlite3_strlike("%blob%", ty, 0) ? 'b' : (!sqlite3_strlike("%real%", ty, 0) || !sqlite3_strlike("%floa%", ty, 0) || !sqlite3_strlike("%doub%", ty, 0)) ? 'r' : 0;
        t->indexed[t->nmeta] = !plus;
        t->meta[t->nmeta++] = sqlite3_mprintf("\"%w\"", nm);
        sqlite3_str_appendf(decl, "%s\"%w\" %s", a > a0 ? ", " : "", nm, ty);
        sqlite3_str_appendf(mk, ", \"%w\" %s", nm, ty);
    }
    sqlite3_str_appendf(decl, ", distance HIDDEN, k HIDDEN, \"%w\" HIDDEN)", argv[2]);
    sqlite3_str_appendall(mk, ")");
    rc = SQLITE_OK;
    if (create) {
        sql = sqlite3_mprintf("CREATE TABLE %s(rowid INTEGER PRIMARY KEY, c INTEGER, p INTEGER%s);"
                              "CREATE TABLE %s(id INTEGER PRIMARY KEY, v BLOB);"
                              "CREATE TABLE %s(id INTEGER PRIMARY KEY, c INTEGER, p INTEGER);"
                              "CREATE TABLE %s(key TEXT PRIMARY KEY, value);"
                              "INSERT INTO %s VALUES ('chunk', %d);"
                              "INSERT INTO %s VALUES ('uid', abs(random()) + 1)", t->rows, pk == 2 ? ", key TEXT UNIQUE" : "", t->chunks, t->freet, t->info, t->info, t->chunk, t->info);
        rc = sql ? sqlite3_exec(db, sql, NULL, NULL, err) : SQLITE_NOMEM;
        sqlite3_free(sql);
        if (rc == SQLITE_OK && t->nmeta) {
            sql = sqlite3_str_finish(mk); mk = NULL;
            rc = sql ? sqlite3_exec(db, sql, NULL, NULL, err) : SQLITE_NOMEM;
            sqlite3_free(sql);
            for (i = 0; i < t->nmeta && rc == SQLITE_OK; i++) if (t->indexed[i]) {
                int taken = 1, n;
                char suf[16] = "";
                for (n = 0; n < 1000 && taken && rc == SQLITE_OK; n++) {
                    sqlite3_stmt *st = NULL;
                    if (n) sqlite3_snprintf(sizeof(suf), suf, "_%d", n);
                    sql = sqlite3_mprintf("SELECT 1 FROM \"%w\".sqlite_master WHERE name = '%q_meta_i%d%s'", argv[1], argv[2], i, suf);
                    rc = sql ? sqlite3_prepare_v2(db, sql, -1, &st, NULL) : SQLITE_NOMEM;
                    sqlite3_free(sql);
                    if (rc == SQLITE_OK) taken = sqlite3_step(st) == SQLITE_ROW;
                    sqlite3_finalize(st);
                }
                if (rc != SQLITE_OK) break;
                sql = sqlite3_mprintf("CREATE INDEX \"%w\".\"%w_meta_i%d%s\" ON \"%w_meta\"(%s)", argv[1], argv[2], i, suf, argv[2], t->meta[i]);
                rc = sql ? sqlite3_exec(db, sql, NULL, NULL, err) : SQLITE_NOMEM;
                sqlite3_free(sql);
            }
        }
    } else if (one_int(t, "SELECT value FROM %s WHERE key = 'chunk'", t->info, &v) == SQLITE_OK && v > 0) t->chunk = (int)v;
    if (rc == SQLITE_OK) one_int(t, "SELECT value FROM %s WHERE key = 'uid'", t->info, &t->uid);
    if (mk) sqlite3_free(sqlite3_str_finish(mk));
    sql = sqlite3_str_finish(decl);
    if (rc == SQLITE_OK && !is_sub) rc = sql ? sqlite3_declare_vtab(db, sql) : SQLITE_NOMEM;
    sqlite3_free(sql);
    for (i = 0; i < t->nsub && rc == SQLITE_OK; i++) {
        char *nm = sqlite3_mprintf("%s_v%d", argv[2], i + 1);
        const char *av[4];
        sqlite3_vtab *sv = NULL;
        av[0] = argv[0]; av[1] = argv[1]; av[2] = nm; av[3] = argv[subarg[i]];
        rc = nm ? tab_init(db, (void *)t, 4, av, &sv, err, create) : SQLITE_NOMEM;
        sqlite3_free(nm);
        t->sub[i] = sv;
    }
    if (rc != SQLITE_OK) { tab_free(t); return rc; }
    *out = &t->base;
    return SQLITE_OK;
}
static int x_create(sqlite3 *db, void *aux, int argc, const char *const *argv, sqlite3_vtab **out, char **err) { return tab_init(db, aux, argc, argv, out, err, 1); }
static int x_connect(sqlite3 *db, void *aux, int argc, const char *const *argv, sqlite3_vtab **out, char **err) { return tab_init(db, aux, argc, argv, out, err, 0); }
static int x_disconnect(sqlite3_vtab *vt) { tab_free((Tab *)vt); return SQLITE_OK; }

static int forget_is_on(Tab *t);
static void remove_saved(Tab *t) {
    char *path = saved_path(t);
    if (path) { remove(path); sqlite3_free(path); }
}
static int x_destroy(sqlite3_vtab *vt) {
    Tab *t = (Tab *)vt;
    char *sql;
    int rc;
    for (rc = 0; rc < t->nsub; rc++) if (t->sub[rc]) { x_destroy((sqlite3_vtab *)t->sub[rc]); t->sub[rc] = NULL; }
    forget_is_on(t);
    fin_all(t);
    drop_index(t);
    remove_saved(t);
    sql = sqlite3_mprintf("DROP TABLE IF EXISTS %s; DROP TABLE IF EXISTS %s; DROP TABLE IF EXISTS %s; DROP TABLE IF EXISTS %s; DROP TABLE IF EXISTS %s; DROP TABLE IF EXISTS %s",
                          t->rows, t->chunks, t->freet, t->metat, t->info, t->chg);
    rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    if (rc != SQLITE_OK) return rc;
    return x_disconnect(vt);
}

/* What x_filter gets is told in idxStr, two letters a value, in the order of the values:
 *   M- the query vector, K- k, L- LIMIT, R- rowid IN (...), r- rowid = ?, P- one rowid (no nearest),
 *   and for the other columns an operator and the column (a = the first): = ! < l > g  i (IN)  k (LIKE)  b (GLOB)  n (IS NULL)  N (NOT NULL). */
/* The column SQLite names, as the code below counts them: 0 the vector, 1.. the others; -1 the rowid (and an integer
 * key column), -2 a text key column. */
/* col among the columns the user wrote (a key column taken out): *sub = which further vector column it is (else -1);
 * returns the place it has with those columns taken out. */
static int ucol(Tab *t, int col, int *sub) {
    int j, before = 0;
    *sub = -1;
    for (j = 0; j < t->nsub; j++) { if (col == t->sub_pos[j]) { *sub = j; return 0; } if (col > t->sub_pos[j]) before++; }
    return col - before;
}
static int vcol(Tab *t, int col) {                           /* 1000 + j: the further vector column j */
    int sj;
    if (col < 0) return col;
    if (t->pk) { if (col == 0) return t->pk == 1 ? -1 : -2; col--; }
    col = ucol(t, col, &sj);
    if (sj >= 0) return 1000 + sj;
    return col < t->nbefore ? col + 1 : col == t->nbefore ? 0 : col;
}
static int x_best_index(sqlite3_vtab *vt, sqlite3_index_info *info) {
    Tab *t = (Tab *)vt;
    int i, im = -1, imv = 0, ioff = -1, match_seen = 0, n = 0, can_in = sqlite3_libversion_number() >= 3038000;
    char *s;
    for (i = 0; i < info->nConstraint; i++) {
        const struct sqlite3_index_constraint *c = &info->aConstraint[i];
        const int v = vcol(t, c->iColumn);
        if ((v == 0 || v >= 1000) && c->op == SQLITE_INDEX_CONSTRAINT_MATCH) { match_seen = 1; if (c->usable && im < 0) { im = i; imv = v; } }
        if (c->usable && c->op == SQLITE_INDEX_CONSTRAINT_OFFSET) ioff = i;
    }
    if (match_seen && im < 0) return SQLITE_CONSTRAINT;      /* the query vector is not known in this plan */
    s = sqlite3_malloc(2 * info->nConstraint + 4);
    if (!s) return SQLITE_NOMEM;
    if (im >= 0) {
        int left = 0, il = -1;
        s[2 * n] = imv >= 1000 ? (char)('1' + imv - 1000) : 'M'; s[2 * n + 1] = '-'; info->aConstraintUsage[im].argvIndex = ++n;   /* 1 2 3: the query vector is for that further vector column */ info->aConstraintUsage[im].omit = 1;
        for (i = 0; i < info->nConstraint; i++) {
            const struct sqlite3_index_constraint *c = &info->aConstraint[i];
            char op = 0, colc = '-';
            int col = vcol(t, c->iColumn);
            if (i == im || c->op == SQLITE_INDEX_CONSTRAINT_OFFSET) continue;
            if (c->op == SQLITE_INDEX_CONSTRAINT_LIMIT) { if (c->usable) il = i; continue; }
            if (!c->usable) { left = 1; continue; }
            if (col == t->nmeta + 2 && c->op == SQLITE_INDEX_CONSTRAINT_EQ) op = 'K';
            else if (col == -1 && c->op == SQLITE_INDEX_CONSTRAINT_EQ && can_in && sqlite3_vtab_in(info, i, -1)) { op = 'R'; sqlite3_vtab_in(info, i, 1); }
            else if (col == -1 && c->op == SQLITE_INDEX_CONSTRAINT_EQ) op = 'r';   /* one rowid: the inner side of a JOIN on it */
            else if (col == -1 && (c->op == SQLITE_INDEX_CONSTRAINT_NE || c->op == SQLITE_INDEX_CONSTRAINT_LT || c->op == SQLITE_INDEX_CONSTRAINT_LE ||
                                   c->op == SQLITE_INDEX_CONSTRAINT_GT || c->op == SQLITE_INDEX_CONSTRAINT_GE)) {
                colc = '@';
                op = c->op == SQLITE_INDEX_CONSTRAINT_NE ? '!' : c->op == SQLITE_INDEX_CONSTRAINT_LT ? '<' : c->op == SQLITE_INDEX_CONSTRAINT_LE ? 'l' : c->op == SQLITE_INDEX_CONSTRAINT_GT ? '>' : 'g';
            }
            else if (col == -2 && (c->op == SQLITE_INDEX_CONSTRAINT_EQ || c->op == SQLITE_INDEX_CONSTRAINT_NE || c->op == SQLITE_INDEX_CONSTRAINT_LT || c->op == SQLITE_INDEX_CONSTRAINT_LE ||
                                   c->op == SQLITE_INDEX_CONSTRAINT_GT || c->op == SQLITE_INDEX_CONSTRAINT_GE || c->op == SQLITE_INDEX_CONSTRAINT_LIKE || c->op == SQLITE_INDEX_CONSTRAINT_GLOB)) {
                colc = '$';
                if (c->op == SQLITE_INDEX_CONSTRAINT_EQ && can_in && sqlite3_vtab_in(info, i, -1)) { op = 'i'; sqlite3_vtab_in(info, i, 1); }
                else op = c->op == SQLITE_INDEX_CONSTRAINT_EQ ? '=' : c->op == SQLITE_INDEX_CONSTRAINT_NE ? '!' : c->op == SQLITE_INDEX_CONSTRAINT_LT ? '<' : c->op == SQLITE_INDEX_CONSTRAINT_LE ? 'l' :
                          c->op == SQLITE_INDEX_CONSTRAINT_GT ? '>' : c->op == SQLITE_INDEX_CONSTRAINT_GE ? 'g' : c->op == SQLITE_INDEX_CONSTRAINT_LIKE ? 'k' : 'b';
            }
            else if (col >= 1 && col <= t->nmeta) {
                colc = (char)('a' + col - 1);
                switch (c->op) {
                    case SQLITE_INDEX_CONSTRAINT_EQ: if (can_in && sqlite3_vtab_in(info, i, -1)) { op = 'i'; sqlite3_vtab_in(info, i, 1); } else op = '='; break;
                    case SQLITE_INDEX_CONSTRAINT_NE: op = '!'; break;
                    case SQLITE_INDEX_CONSTRAINT_LT: op = '<'; break;
                    case SQLITE_INDEX_CONSTRAINT_LE: op = 'l'; break;
                    case SQLITE_INDEX_CONSTRAINT_GT: op = '>'; break;
                    case SQLITE_INDEX_CONSTRAINT_GE: op = 'g'; break;
                    case SQLITE_INDEX_CONSTRAINT_LIKE: op = 'k'; break;
                    case SQLITE_INDEX_CONSTRAINT_GLOB: op = 'b'; break;
                    case SQLITE_INDEX_CONSTRAINT_ISNULL: op = 'n'; break;
                    case SQLITE_INDEX_CONSTRAINT_ISNOTNULL: op = 'N'; break;
                    /* IS and IS NOT with a value are applied before the search, like = and != */
                    case SQLITE_INDEX_CONSTRAINT_IS: op = 'I'; break;
                    case SQLITE_INDEX_CONSTRAINT_ISNOT: op = 'J'; break;
                    case SQLITE_INDEX_CONSTRAINT_REGEXP: op = 'x'; break;
                    default: break;
                }
            }
            if (!op) { left = 1; continue; }                 /* SQLite will test this one on the rows we return */
            s[2 * n] = op; s[2 * n + 1] = colc; info->aConstraintUsage[i].argvIndex = ++n; info->aConstraintUsage[i].omit = 1;
        }
        /* LIMIT may stand for k only when nothing is left for SQLite to test afterwards and there is no OFFSET. */
        if (info->nOrderBy == 1 && vcol(t, info->aOrderBy[0].iColumn) == t->nmeta + 1 && !info->aOrderBy[0].desc) info->orderByConsumed = 1;
        if (il >= 0 && ioff < 0 && !left && (info->nOrderBy == 0 || info->orderByConsumed)) { s[2 * n] = 'L'; s[2 * n + 1] = '-'; info->aConstraintUsage[il].argvIndex = ++n; }
        info->estimatedCost = 10.0; info->estimatedRows = 10;
    } else {
        int ir = -1, ik = -1;
        for (i = 0; i < info->nConstraint; i++) {
            const struct sqlite3_index_constraint *c = &info->aConstraint[i];
            if (c->usable && vcol(t, c->iColumn) == -1 && c->op == SQLITE_INDEX_CONSTRAINT_EQ && !(can_in && sqlite3_vtab_in(info, i, -1))) ir = i;
            if (c->usable && vcol(t, c->iColumn) == -2 && c->op == SQLITE_INDEX_CONSTRAINT_EQ && !(can_in && sqlite3_vtab_in(info, i, -1))) ik = i;
        }
        if (ir >= 0) {
            s[0] = 'P'; s[1] = '-'; n = 1; info->aConstraintUsage[ir].argvIndex = 1; info->aConstraintUsage[ir].omit = 1;
            info->estimatedCost = 1.0; info->estimatedRows = 1; info->idxFlags = SQLITE_INDEX_SCAN_UNIQUE;
        } else if (ik >= 0) {                                /* one text key */
            s[0] = 'Q'; s[1] = '-'; n = 1; info->aConstraintUsage[ik].argvIndex = 1; info->aConstraintUsage[ik].omit = 1;
            info->estimatedCost = 1.0; info->estimatedRows = 1; info->idxFlags = SQLITE_INDEX_SCAN_UNIQUE;
        } else { info->estimatedCost = 1e6; info->estimatedRows = 100000; }
    }
    s[2 * n] = 0;
    info->idxStr = s; info->needToFreeIdxStr = 1;
    return SQLITE_OK;
}

static int x_open(sqlite3_vtab *vt, sqlite3_vtab_cursor **out) {
    Cur *c = sqlite3_malloc(sizeof(*c));
    (void)vt;
    if (!c) return SQLITE_NOMEM;
    memset(c, 0, sizeof(*c));
    *out = &c->base;
    return SQLITE_OK;
}
static void cur_clear(Cur *c) {
    sqlite3_free(c->ids); sqlite3_free(c->dist); sqlite3_finalize(c->scan); sqlite3_free(c->q); sqlite3_free(c->allow); sqlite3_free(c->seen);
    c->ids = NULL; c->dist = NULL; c->scan = NULL; c->n = c->i = 0; c->eof = 1;
    c->q = NULL; c->allow = NULL; c->seen = NULL; c->nallow = c->nseen = 0; c->filtered = 0; c->lazy = c->kmax = 0;
}
static int x_close(sqlite3_vtab_cursor *vc) {
    Tab *t = (Tab *)vc->pVtab;
    cur_clear((Cur *)vc);
    close_blob(t);                                           /* a chunk left open would keep the read open */
    sqlite3_free(vc);
    return SQLITE_OK;
}

static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
typedef struct { uint64_t *p; size_t n, cap; } Ids;
static int ids_push(Ids *a, uint64_t x) {
    if (a->n == a->cap) {
        uint64_t *p = sqlite3_realloc64(a->p, (a->cap = a->cap ? a->cap * 2 : 256) * 8);
        if (!p) return SQLITE_NOMEM;
        a->p = p;
    }
    a->p[a->n++] = x;
    return SQLITE_OK;
}
static void ids_sort(Ids *a) {
    size_t j, w = 1;
    uint64_t lo, hi;
    if (!a->n) return;
    for (j = 1; j < a->n; j++) if (a->p[j] <= a->p[j - 1]) break;
    if (j == a->n) return;
    lo = hi = a->p[0];
    for (j = 1; j < a->n; j++) { if (a->p[j] < lo) lo = a->p[j]; if (a->p[j] > hi) hi = a->p[j]; }
    if (a->n >= 256 && hi - lo < (uint64_t)a->n * 64) {
        size_t words = (size_t)((hi - lo) / 64 + 1), x;
        uint64_t *bits = sqlite3_malloc64((sqlite3_uint64)words * 8);
        if (bits) {
            memset(bits, 0, words * 8);
            for (j = 0; j < a->n; j++) { uint64_t d = a->p[j] - lo; bits[d >> 6] |= (uint64_t)1 << (d & 63); }
            for (x = 0, w = 0; x < words; x++) { uint64_t m = bits[x]; for (; m; m &= m - 1) a->p[w++] = lo + (uint64_t)x * 64 + (uint64_t)__builtin_ctzll(m); }
            a->n = w;
            sqlite3_free(bits);
            return;
        }
    }
    qsort(a->p, a->n, 8, cmp_u64);
    for (j = 1, w = 1; j < a->n; j++) if (a->p[j] != a->p[w - 1]) a->p[w++] = a->p[j];
    a->n = w;
}

/* One value of a condition into the key of the remembered rowids: its type, its length, its text. 0: not to be kept.
 * Call after the value is bound: asking for the text may change what the value holds. */
static int key_add(sqlite3_str *key, sqlite3_value *v) {
    int ty = sqlite3_value_type(v);
    const char *tx;
    if (ty == SQLITE_BLOB) return 0;
    if (ty == SQLITE_NULL) { sqlite3_str_appendall(key, "\x01N"); return 1; }
    tx = (const char *)sqlite3_value_text(v);
    if (!tx) return 0;
    sqlite3_str_appendf(key, "\x01%d:%d:", ty, (int)strlen(tx));
    sqlite3_str_appendall(key, tx);
    return 1;
}
/* The rowids that pass the conditions on the other columns: one SELECT on <name>_meta. */
static int range_ids(Tab *t, const char *str, int argc, sqlite3_value **argv, Ids *out) {
    sqlite3_str *q = sqlite3_str_new(t->db);
    sqlite3_stmt *st = NULL;
    sqlite3_value *v;
    char *sql;
    int a, rc = SQLITE_OK, bind = 0;
    sqlite3_str_appendf(q, "SELECT rowid FROM %s WHERE 1", t->rows);
    for (a = 0; a < argc && rc == SQLITE_OK; a++) {
        char op = str[2 * a], cc = str[2 * a + 1];
        if (cc != '@' && cc != '$') continue;
        if (op == 'i') {                                     /* key IN: as many ? as there are values */
            int cnt = 0;
            sqlite3_str_appendall(q, " AND key IN (");
            for (rc = sqlite3_vtab_in_first(argv[a], &v); rc == SQLITE_OK && v; rc = sqlite3_vtab_in_next(argv[a], &v)) sqlite3_str_appendall(q, cnt++ ? ",?" : "?");
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
            sqlite3_str_appendall(q, ")");
        } else sqlite3_str_appendf(q, " AND %s %s ?", cc == '@' ? "rowid" : "key", op == '=' ? "=" : op == '!' ? "!=" : op == '<' ? "<" : op == 'l' ? "<=" : op == '>' ? ">" : op == 'g' ? ">=" : op == 'k' ? "LIKE" : "GLOB");
    }
    sqlite3_str_appendall(q, " ORDER BY rowid");
    sql = sqlite3_str_finish(q);
    if (rc != SQLITE_OK || !sql) { sqlite3_free(sql); return rc != SQLITE_OK ? rc : SQLITE_NOMEM; }
    rc = sqlite3_prepare_v2(t->db, sql, -1, &st, NULL);
    sqlite3_free(sql);
    for (a = 0; a < argc && rc == SQLITE_OK; a++) {
        if (str[2 * a + 1] != '@' && str[2 * a + 1] != '$') continue;
        if (str[2 * a] == 'i') {
            for (rc = sqlite3_vtab_in_first(argv[a], &v); rc == SQLITE_OK && v; rc = sqlite3_vtab_in_next(argv[a], &v)) sqlite3_bind_value(st, ++bind, v);
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        } else sqlite3_bind_value(st, ++bind, argv[a]);
    }
    while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) rc = ids_push(out, (uint64_t)sqlite3_column_int64(st, 0));
    sqlite3_finalize(st);
    return rc == SQLITE_DONE ? SQLITE_OK : rc;
}
static void ids_both(Ids *a, const Ids *b) {                 /* a = the ids in both (the two in rising order) */
    size_t x = 0, y = 0, w = 0;
    while (x < a->n && y < b->n) { if (a->p[x] < b->p[y]) x++; else if (a->p[x] > b->p[y]) y++; else { a->p[w++] = a->p[x]; x++; y++; } }
    a->n = w;
}
static int meta_ids(Tab *t, const char *str, int argc, sqlite3_value **argv, Ids *out) {
    sqlite3_str *q = sqlite3_str_new(t->db);
    sqlite3_stmt *st = NULL;
    sqlite3_value *v;
    sqlite3_str *key = sqlite3_str_new(t->db);
    sqlite3_int64 ver = -1;
    char *sql, *ks;
    int a, rc = SQLITE_OK, terms = 0, bind = 0, keyok = 1;
    sqlite3_str_appendf(q, "SELECT rowid FROM %s WHERE ", t->metat);
    for (a = 0; a < argc && rc == SQLITE_OK; a++) {
        char op = str[2 * a], cc = str[2 * a + 1];
        const char *col, *o = NULL;
        if (cc == '-' || cc == '@' || cc == '$') continue;
        col = t->meta[cc - 'a'];
        if (terms++) sqlite3_str_appendall(q, " AND ");
        switch (op) {
            case '=': o = "= ?"; break;   case '!': o = "!= ?"; break;  case '<': o = "< ?"; break;   case 'l': o = "<= ?"; break;
            case '>': o = "> ?"; break;   case 'g': o = ">= ?"; break;  case 'k': o = "LIKE ?"; break; case 'b': o = "GLOB ?"; break;
            case 'n': o = "IS NULL"; break; case 'N': o = "IS NOT NULL"; break;
            case 'I': o = "IS ?"; break; case 'J': o = "IS NOT ?"; break; case 'x': o = "REGEXP ?"; keyok = 0; break; default: break;
        }
        if (o) sqlite3_str_appendf(q, "%s %s", col, o);
        else {                                               /* IN: as many ? as there are values */
            int cnt = 0;
            sqlite3_str_appendf(q, "%s IN (", col);
            for (rc = sqlite3_vtab_in_first(argv[a], &v); rc == SQLITE_OK && v; rc = sqlite3_vtab_in_next(argv[a], &v)) sqlite3_str_appendall(q, cnt++ ? ",?" : "?");
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
            sqlite3_str_appendall(q, ")");
        }
    }
    sql = sqlite3_str_finish(q);
    if (rc != SQLITE_OK || !sql) { sqlite3_free(sql); sqlite3_free(sqlite3_str_finish(key)); return rc != SQLITE_OK ? rc : SQLITE_NOMEM; }
    rc = sqlite3_prepare_v2(t->db, sql, -1, &st, NULL);
    sqlite3_str_appendall(key, sql);
    sqlite3_free(sql);
    for (a = 0; a < argc && rc == SQLITE_OK; a++) {
        char op = str[2 * a], cc = str[2 * a + 1];
        if (cc == '-' || cc == '@' || cc == '$' || op == 'n' || op == 'N') continue;
        if (op == 'i') {
            for (rc = sqlite3_vtab_in_first(argv[a], &v); rc == SQLITE_OK && v; rc = sqlite3_vtab_in_next(argv[a], &v)) {
                sqlite3_bind_value(st, ++bind, v);
                if (!key_add(key, v)) keyok = 0;
            }
            if (rc == SQLITE_DONE) rc = SQLITE_OK;
        } else {
            sqlite3_bind_value(st, ++bind, argv[a]);
            if (!key_add(key, argv[a])) keyok = 0;
        }
    }
    ks = sqlite3_str_finish(key);
    if (rc == SQLITE_OK && (!ks || t->wrote || read_version(t, &ver) != SQLITE_OK)) keyok = 0;
    if (rc == SQLITE_OK && keyok && t->fc_key && t->fc_ver == ver && !strcmp(t->fc_key, ks)) {
        sqlite3_finalize(st); sqlite3_free(ks);
        if (t->fc_n) { out->p = sqlite3_malloc64((sqlite3_uint64)t->fc_n * 8); if (!out->p) return SQLITE_NOMEM; memcpy(out->p, t->fc_ids, t->fc_n * 8); }
        out->n = out->cap = t->fc_n;
        return SQLITE_OK;
    }
    sqlite3_free(t->fc_key); sqlite3_free(t->fc_ids); t->fc_key = NULL; t->fc_ids = NULL; t->fc_n = 0;
    while (rc == SQLITE_OK && (rc = sqlite3_step(st)) == SQLITE_ROW) rc = ids_push(out, (uint64_t)sqlite3_column_int64(st, 0));
    sqlite3_finalize(st);
    if (rc != SQLITE_DONE) { sqlite3_free(ks); return rc == SQLITE_OK ? SQLITE_ERROR : rc; }
    ids_sort(out);
    if (keyok && (out->n == 0 || (t->fc_ids = sqlite3_malloc64((sqlite3_uint64)out->n * 8)) != NULL)) {
        if (out->n) memcpy(t->fc_ids, out->p, out->n * 8);
        t->fc_n = out->n; t->fc_key = ks; t->fc_ver = ver; ks = NULL;
    }
    sqlite3_free(ks);
    return SQLITE_OK;
}

typedef struct { float d; uint64_t id; } DlHit;
static int cmp_dlhit(const void *a, const void *b) { const DlHit *x = a, *y = b; return x->d < y->d ? -1 : x->d > y->d ? 1 : x->id < y->id ? -1 : x->id > y->id; }
static int not_listed(uint64_t id, void *ctx) { return !kci_vec_filter_id_list(id, ctx); }
static KciVecIdList *al_list(KciVecIdList *l, const Ids *a) { l->ids = a->p; l->n = a->n; return l; }
static int knn_search(Tab *t, Cur *c, const float *q, const Ids *al, int filtered, sqlite3_int64 k, sqlite3_int64 *kmax) {
    float *x = sqlite3_malloc64((sqlite3_uint64)t->dim * 4), *sc = NULL;
    Ids allow = *al;
    int n = 0, i, scan = 0, rc, dl = 0;
    sqlite3_int64 cnt = 0, ver = 0, kk, nd = 0;
    Ids sub = {0, 0, 0};                                     /* the allowed rowids the log does not name: what the index is asked for */
    KciVecIdList dlist;
    if (!x) return SQLITE_NOMEM;
    sqlite3_free(c->ids); sqlite3_free(c->dist); c->ids = NULL; c->dist = NULL; c->n = 0;
    rc = ensure_index(t, &scan);
    if (rc == SQLITE_OK && scan) { rc = one_int(t, "SELECT count(*) FROM %s", t->rows, &cnt); if (rc == SQLITE_OK) rc = read_version(t, &ver); }
    else if (rc == SQLITE_OK) cnt = kci_vec_count(t->ix);
    if (rc == SQLITE_OK && !scan && t->delta && t->dl_n > 0) {
        dl = 1; dlist.ids = t->dl_ids; dlist.n = t->dl_n;
        rc = one_int(t, "SELECT count(*) FROM %s", t->rows, &cnt);
        if (rc == SQLITE_OK && filtered && allow.n > 0) {
            size_t a2 = 0, y = 0;
            sub.p = sqlite3_malloc64((sqlite3_uint64)allow.n * 8);
            if (!sub.p) rc = SQLITE_NOMEM;
            else while (a2 < allow.n) {
                while (y < t->dl_n && t->dl_ids[y] < allow.p[a2]) y++;
                if (y < t->dl_n && t->dl_ids[y] == allow.p[a2]) a2++; else sub.p[sub.n++] = allow.p[a2++];
            }
        }
    }
    if (rc == SQLITE_OK) {
        if (k > cnt) k = cnt;
        if (filtered && k > (sqlite3_int64)allow.n) k = (sqlite3_int64)allow.n;
        *kmax = filtered && cnt > (sqlite3_int64)allow.n ? (sqlite3_int64)allow.n : cnt;
    }
    if (rc == SQLITE_OK && scan) {
        /* by reading the table: 16 more than k are taken by the float32 distance, and the k nearest of them by
         * the distance worked out again below */
        sqlite3_int64 kk = k > 0 ? k + 16 : 0;
        KciVecIdList list;
        list.ids = allow.p; list.n = allow.n;
        if (kk > cnt) kk = cnt;
        c->ids = sqlite3_malloc64((sqlite3_uint64)(kk + 1) * 8); sc = sqlite3_malloc64((sqlite3_uint64)(kk + 1) * 4);
        if (!c->ids || !sc) rc = SQLITE_NOMEM;
        else n = scan_table(t, q, (int)kk, filtered ? &list : NULL, scan == 2, ver, c->ids, sc, &rc);
        if (n < 0) n = 0;
    }
    if (rc == SQLITE_OK && k > 0 && (scan || t->built)) {
        kk = k;
        if (!scan && t->nofloat) {                           /* as many candidates as the search is wide: put in order from the table below */
            sqlite3_int64 ef;
            if (t->ef <= 0) t->ef = one_int(t, "SELECT value FROM %s WHERE key = 'ef'", t->info, &ef) == SQLITE_OK && ef >= 1 && ef <= 100000 ? (int)ef : g_ef;
            kk = 4 * k > 32 ? 4 * k : 32;
            if (kk > cnt) kk = cnt;
            if (filtered && kk > (sqlite3_int64)allow.n) kk = (sqlite3_int64)allow.n;
        }
        if (dl) { nd = k < (sqlite3_int64)t->dl_nl ? k : (sqlite3_int64)t->dl_nl; if (kk > (sqlite3_int64)kci_vec_count(t->ix)) kk = (sqlite3_int64)kci_vec_count(t->ix); }
        if (scan) { /* found above */ }
        else if (!(c->ids = sqlite3_malloc64((sqlite3_uint64)(kk + nd + 1) * 8)) || !(sc = sqlite3_malloc64((sqlite3_uint64)(kk + nd + 1) * 4))) rc = SQLITE_NOMEM;
        else {
            /* what the index is asked: the allowed rowids (without the ones the log names), or every row but the ones the log names */
            const Ids *ia = dl && filtered ? &sub : &allow;
            const int fi = filtered || dl;
            KciVecFilter cb = filtered ? kci_vec_filter_id_list : not_listed;
            KciVecIdList list;
            void *ctx = filtered ? (void *)&list : (void *)&dlist;
            list.ids = ia->p; list.n = ia->n;
            if (filtered && kk > (sqlite3_int64)ia->n) kk = (sqlite3_int64)ia->n;
            if (kk <= 0) n = 0;
            else if (g_graph && kci_vec_is_built(t->ix) == 1 && (!filtered || ia->n > (size_t)cnt / 8) &&
                     (t->sr || (t->sr = kci_vec_searcher_new(t->ix)) != NULL)) {
                /* by the graph; a condition that leaves an eighth of the rows or less is answered exactly below, in less time */
                sqlite3_int64 ef;
                if (t->ef <= 0) t->ef = one_int(t, "SELECT value FROM %s WHERE key = 'ef'", t->info, &ef) == SQLITE_OK && ef >= 1 && ef <= 100000 ? (int)ef : g_ef;
                ef = t->ef;
                if (ef < 2 * k) ef = 2 * k;
                if (ef < kk) ef = kk;
                if (ef > (sqlite3_int64)kci_vec_count(t->ix)) ef = (sqlite3_int64)kci_vec_count(t->ix);
                if (t->nofloat) n = fi ? kci_vec_search_filtered(t->sr, q, (int)kk, (int)ef, 0, cb, ctx, c->ids, sc)
                                       : kci_vec_search_r(t->sr, q, (int)kk, (int)ef, c->ids, sc);
                else n = fi ? kci_vec_search_filtered(t->sr, q, (int)kk, (int)ef, (int)ef, cb, ctx, c->ids, sc)
                            : kci_vec_search_rerank(t->sr, q, (int)kk, (int)ef, (int)ef, c->ids, sc);
                if (n < 0) n = fi ? kci_vec_search_exact_filtered(t->ix, q, (int)kk, g_threads, cb, ctx, c->ids, sc)
                                  : kci_vec_search_exact(t->ix, q, (int)kk, g_threads, c->ids, sc);
            } else if (fi) n = kci_vec_search_exact_filtered(t->ix, q, (int)kk, g_threads, cb, ctx, c->ids, sc);
            else n = kci_vec_search_exact(t->ix, q, (int)kk, g_threads, c->ids, sc);
            if (n >= 0 && nd > 0) {                          /* the nd nearest of the changed rows, by the vectors they have now */
                DlHit *h = sqlite3_malloc64((sqlite3_uint64)t->dl_nl * sizeof(DlHit));
                size_t m = 0, j;
                float qq = 0;
                if (!h) rc = SQLITE_NOMEM;
                else {
                    for (i = 0; i < t->dim; i++) qq += q[i] * q[i];
                    for (j = 0; j < t->dl_nl; j++) {
                        const float *v = t->dl_vf + j * t->dim;
                        if (filtered && !kci_vec_filter_id_list(t->dl_live[j], (void *)al_list(&list, &allow))) continue;
                        h[m].d = t->l2 ? dist_l2(q, v, t->dim) : dist_cos(q, v, t->dim, qq); h[m].id = t->dl_live[j]; m++;
                    }
                    qsort(h, m, sizeof(DlHit), cmp_dlhit);
                    for (j = 0; j < m && j < (size_t)nd; j++) { c->ids[n] = h[j].id; sc[n] = h[j].d; n++; }
                    sqlite3_free(h);
                }
            }
        }
        if (rc == SQLITE_OK && n < 0) rc = tab_err(t, "the search failed");
        for (i = 0; i < n && rc == SQLITE_OK; i++) {
            sqlite3_int64 cc;
            int pp, j;
            rc = find_slot(t, (sqlite3_int64)c->ids[i], &cc, &pp);
            if (rc == SQLITE_NOTFOUND) { rc = SQLITE_OK; continue; }
            if (rc == SQLITE_OK) rc = vec_read(t, cc, pp, x);
            if (rc == SQLITE_OK) {
                double s = 0, qq = 0, xx = 0;
                if (t->l2) { for (j = 0; j < t->dim; j++) { double d = (double)q[j] - x[j]; s += d * d; } sc[i] = (float)sqrt(s); }
                else {
                    for (j = 0; j < t->dim; j++) { s += (double)q[j] * x[j]; qq += (double)q[j] * q[j]; xx += (double)x[j] * x[j]; }
                    sc[i] = qq > 0 && xx > 0 ? (float)(1.0 - s / sqrt(qq * xx)) : 1.0f;
                }
            }
        }
        close_blob(t);
        if (rc == SQLITE_OK) {
            for (i = 1; i < n; i++) {
                float d = sc[i]; uint64_t id = c->ids[i]; int j = i;
                while (j > 0 && sc[j - 1] > d) { sc[j] = sc[j - 1]; c->ids[j] = c->ids[j - 1]; j--; }
                sc[j] = d; c->ids[j] = id;
            }
            c->dist = sc; sc = NULL; c->n = n > k ? (int)k : n;
        }
    }
    sqlite3_free(sc); sqlite3_free(x); sqlite3_free(sub.p);
    return rc;
}

static void sub_msg(Tab *t, Tab *s) {                        /* what a further column's table object said, as the table's own message */
    if (s != t && s->base.zErrMsg) { sqlite3_free(t->base.zErrMsg); t->base.zErrMsg = s->base.zErrMsg; s->base.zErrMsg = NULL; }
}
static int x_filter(sqlite3_vtab_cursor *vc, int num, const char *str, int argc, sqlite3_value **argv) {
    Cur *c = (Cur *)vc;
    Tab *t = (Tab *)vc->pVtab;
    int rc, a;
    (void)num;
    cur_clear(c);
    if (!str) str = "";
    c->mode = str[0] == 'M' || (str[0] >= '1' && str[0] <= '3') ? 1 : str[0] == 'P' ? 2 : str[0] == 'Q' ? 3 : 0;
    c->st = t;
    if (c->mode == 1) {
        Tab *s = str[0] >= '1' && str[0] < '1' + t->nsub ? (Tab *)t->sub[str[0] - '1'] : t;   /* the vector column asked */
        float *q = sqlite3_malloc64((sqlite3_uint64)s->dim * 4);
        sqlite3_int64 k = -1;
        Ids allow = {0, 0, 0}, rin = {0, 0, 0}, rng = {0, 0, 0};
        int has_meta = 0, has_rin = 0, has_rng = 0, filtered;
        if (!q) return SQLITE_NOMEM;
        c->st = s;
        rc = read_vec(s, argv[0], q);
        for (a = 1; a < argc && rc == SQLITE_OK; a++) {
            char op = str[2 * a];
            if (op == 'K') k = sqlite3_value_int64(argv[a]);
            else if (op == 'L') { sqlite3_int64 l = sqlite3_value_int64(argv[a]); if (k < 0 || (l >= 0 && l < k)) k = l; }
            else if (op == 'R') {
                sqlite3_value *v;
                has_rin = 1;
                for (rc = sqlite3_vtab_in_first(argv[a], &v); rc == SQLITE_OK && v; rc = sqlite3_vtab_in_next(argv[a], &v))
                    if (sqlite3_value_type(v) == SQLITE_INTEGER && ids_push(&rin, (uint64_t)sqlite3_value_int64(v)) != SQLITE_OK) { rc = SQLITE_NOMEM; break; }
                if (rc == SQLITE_DONE) rc = SQLITE_OK;
            } else if (op == 'r') {
                has_rin = 1;
                if (sqlite3_value_type(argv[a]) == SQLITE_INTEGER && ids_push(&rin, (uint64_t)sqlite3_value_int64(argv[a])) != SQLITE_OK) rc = SQLITE_NOMEM;
            } else if (str[2 * a + 1] == '@' || str[2 * a + 1] == '$') has_rng = 1;
            else if (str[2 * a + 1] != '-') has_meta = 1;
        }
        if (rc == SQLITE_OK && has_meta) rc = meta_ids(t, str, argc, argv, &allow);
        if (rc == SQLITE_OK && has_rin) {
            ids_sort(&rin);
            if (!has_meta) { allow = rin; rin.p = NULL; rin.n = 0; }
            else ids_both(&allow, &rin);                     /* both: the rowids in the two lists */
        }
        if (rc == SQLITE_OK && has_rng) {
            rc = range_ids(t, str, argc, argv, &rng);
            if (rc == SQLITE_OK) { if (!has_meta && !has_rin) { allow = rng; rng.p = NULL; rng.n = 0; } else ids_both(&allow, &rng); }
        }
        filtered = has_meta || has_rin || has_rng;
        if (rc == SQLITE_OK) {
            c->lazy = k < 0 ? 64 : 0;
            rc = knn_search(s, c, q, &allow, filtered, k < 0 ? c->lazy : k, &c->kmax);
        }
        if (rc == SQLITE_OK && c->lazy) { c->q = q; q = NULL; c->allow = allow.p; c->nallow = allow.n; allow.p = NULL; c->filtered = filtered; }
        sqlite3_free(allow.p); sqlite3_free(rin.p); sqlite3_free(rng.p); sqlite3_free(q);
        if (rc != SQLITE_OK) { sub_msg(t, s); return rc; }
        c->eof = c->i >= c->n;
        return SQLITE_OK;
    } else {
        sqlite3_str *s = sqlite3_str_new(t->db);                 /* rowid, where the vector is, then the other columns */
        char *sql;
        sqlite3_str_appendall(s, "SELECT r.rowid, r.c, r.p");
        for (a = 0; a < t->nmeta; a++) sqlite3_str_appendf(s, ", m.%s", t->meta[a]);
        if (t->pk == 2) sqlite3_str_appendall(s, ", r.key");
        sqlite3_str_appendf(s, " FROM %s r", t->rows);
        if (t->nmeta) sqlite3_str_appendf(s, " LEFT JOIN %s m ON m.rowid = r.rowid", t->metat);
        if (c->mode == 2) sqlite3_str_appendall(s, " WHERE r.rowid = ?");
        if (c->mode == 3) sqlite3_str_appendall(s, " WHERE r.key = ?");
        sql = sqlite3_str_finish(s);
        if (!sql) return SQLITE_NOMEM;
        rc = sqlite3_prepare_v2(t->db, sql, -1, &c->scan, NULL);
        sqlite3_free(sql);
        if (rc != SQLITE_OK) return rc;
        if (c->mode == 2 || c->mode == 3) sqlite3_bind_value(c->scan, 1, argv[0]);
        rc = sqlite3_step(c->scan);
        c->eof = rc != SQLITE_ROW;
        return rc == SQLITE_ROW || rc == SQLITE_DONE ? SQLITE_OK : rc;
    }
}
static int x_next(sqlite3_vtab_cursor *vc) {
    Cur *c = (Cur *)vc;
    if (c->mode == 1) {
        c->i++;
        while (c->i >= c->n && c->lazy && c->lazy < c->kmax) {   /* no k, no LIMIT: the rows after the ones given so far */
            Ids al;
            int rc, j, w = 0;
            uint64_t *s2 = sqlite3_realloc64(c->seen, (sqlite3_uint64)(c->nseen + (size_t)c->n + 1) * 8);
            if (!s2) return SQLITE_NOMEM;
            c->seen = s2;
            if (c->n > 0) memcpy(s2 + c->nseen, c->ids, (size_t)c->n * 8);
            c->nseen += (size_t)c->n;
            qsort(s2, c->nseen, 8, cmp_u64);
            c->lazy *= 4;
            al.p = c->allow; al.n = c->nallow; al.cap = 0;
            rc = knn_search(c->st, c, c->q, &al, c->filtered, c->lazy, &c->kmax);
            if (rc != SQLITE_OK) { sub_msg((Tab *)vc->pVtab, c->st); return rc; }
            for (j = 0; j < c->n; j++) if (!bsearch(&c->ids[j], c->seen, c->nseen, 8, cmp_u64)) { c->ids[w] = c->ids[j]; c->dist[w] = c->dist[j]; w++; }
            c->n = w; c->i = 0;
        }
        c->eof = c->i >= c->n;
        return SQLITE_OK;
    }
    else { int rc = sqlite3_step(c->scan); c->eof = rc != SQLITE_ROW; return rc == SQLITE_ROW || rc == SQLITE_DONE ? SQLITE_OK : rc; }
}
static int x_eof(sqlite3_vtab_cursor *vc) { return ((Cur *)vc)->eof; }
static int x_rowid(sqlite3_vtab_cursor *vc, sqlite3_int64 *out) {
    Cur *c = (Cur *)vc;
    *out = c->mode == 1 ? (sqlite3_int64)c->ids[c->i] : sqlite3_column_int64(c->scan, 0);
    return SQLITE_OK;
}
/* Columns of the table: 0 the vector, 1..nmeta the others, then distance, k, the command column. */
static int x_column(sqlite3_vtab_cursor *vc, sqlite3_context *ctx, int col) {
    Cur *c = (Cur *)vc;
    Tab *t = (Tab *)vc->pVtab, *vt2 = NULL;
    int rc;
    if (t->pk) {
        if (col == 0) {                                      /* the key column */
            if (t->pk == 1) sqlite3_result_int64(ctx, c->mode == 1 ? (sqlite3_int64)c->ids[c->i] : sqlite3_column_int64(c->scan, 0));
            else if (c->mode != 1) sqlite3_result_value(ctx, sqlite3_column_value(c->scan, 3 + t->nmeta));
            else {
                rc = prep(t, &t->keyq, "SELECT key FROM %s WHERE rowid = ?", t->rows);
                if (rc != SQLITE_OK) return rc;
                sqlite3_bind_int64(t->keyq, 1, (sqlite3_int64)c->ids[c->i]);
                if (sqlite3_step(t->keyq) == SQLITE_ROW) sqlite3_result_value(ctx, sqlite3_column_value(t->keyq, 0));
                sqlite3_reset(t->keyq);
            }
            return SQLITE_OK;
        }
        col--;
    }
    {
        int sj;
        col = ucol(t, col, &sj);
        if (sj >= 0) { vt2 = (Tab *)t->sub[sj]; col = 0; }
        else col = col < t->nbefore ? col + 1 : col == t->nbefore ? 0 : col;
    }
    if (col == 0) {                                          /* the vector: read from its chunk only when asked for */
        sqlite3_int64 cc;
        int pp;
        float *x;
        if (vt2) { Tab *m = t; t = vt2; rc = find_slot(t, c->mode == 1 ? (sqlite3_int64)c->ids[c->i] : sqlite3_column_int64(c->scan, 0), &cc, &pp); (void)m; if (rc != SQLITE_OK) return rc == SQLITE_NOTFOUND ? SQLITE_OK : rc; }
        else if (c->mode == 1) { rc = find_slot(t, (sqlite3_int64)c->ids[c->i], &cc, &pp); if (rc != SQLITE_OK) return rc == SQLITE_NOTFOUND ? SQLITE_OK : rc; }
        else { cc = sqlite3_column_int64(c->scan, 1); pp = sqlite3_column_int(c->scan, 2); }
        x = sqlite3_malloc64((sqlite3_uint64)t->dim * 4);
        if (!x) return SQLITE_NOMEM;
        rc = vec_read(t, cc, pp, x);
        if (rc != SQLITE_OK) { sqlite3_free(x); return rc; }
        if (t->i8 || t->bit) to_raw(t, x, (unsigned char *)x);          /* forward: byte i is written after float i was read */
        sqlite3_result_blob(ctx, x, t->vb, sqlite3_free);
    } else if (col <= t->nmeta) {
        if (c->mode == 1) {
            rc = prep(t, &t->getm, "SELECT * FROM %s WHERE rowid = ?", t->metat);
            if (rc != SQLITE_OK) return rc;
            sqlite3_bind_int64(t->getm, 1, (sqlite3_int64)c->ids[c->i]);
            if (sqlite3_step(t->getm) == SQLITE_ROW) sqlite3_result_value(ctx, sqlite3_column_value(t->getm, col));
            sqlite3_reset(t->getm);
        } else sqlite3_result_value(ctx, sqlite3_column_value(c->scan, col + 2));
    } else if (col == t->nmeta + 1 && c->mode == 1) sqlite3_result_double(ctx, c->st->bit ? floor((double)c->dist[c->i] * c->dist[c->i] + 0.5) : c->dist[c->i]);   /* bit: the places that differ */
    return SQLITE_OK;
}

/* Keep a loaded index in step with one change; when it cannot follow, it is made again at the next search. */
static void own_copy(Tab *t) {                               /* the saved image is read-only: change a copy of it */
    KciVec *w;
    if (!t->ix || !t->attached) return;
    if (t->loaded) { t->attached = 0; t->loaded = 0; return; }   /* read from an encrypted file: already this connection's own */
    w = kci_vec_thaw(t->ix);
    if (t->sr) { kci_vec_searcher_free(t->sr); t->sr = NULL; }
    kci_vec_free(t->ix);
    t->ix = w; t->attached = 0;
    if (!w) { t->built = 0; t->dirty = 0; }
}
static void log_change(Tab *t, sqlite3_int64 id) {
    sqlite3_int64 v = 0;
    if (!t->log_known) { t->logging = one_int(t, "SELECT value FROM %s WHERE key = 'saved_log'", t->info, &v) == SQLITE_OK && v == 1; t->log_known = 1; }
    if (!t->logging || t->log_fail) return;
    if (prep(t, &t->logi, "INSERT INTO %s(id) VALUES (?)", t->chg) != SQLITE_OK) { t->log_fail = 1; return; }
    sqlite3_bind_int64(t->logi, 1, id);
    sqlite3_step(t->logi);
    if (sqlite3_reset(t->logi) != SQLITE_OK) t->log_fail = 1;   /* x_sync then takes the saved index out of use */
    t->dl_stale = 1;
}
static void follow_delete(Tab *t, sqlite3_int64 id) {
    if (forget_is_on(t)) t->purge = 1;
    log_change(t, id);
    if (t->delta) return;                                    /* the mapped index stays as it is: the log says what changed */
    own_copy(t);
    if (t->sr) { kci_vec_searcher_free(t->sr); t->sr = NULL; }   /* a searcher does not outlive kci_vec_forget */
    if (t->ix && !t->dirty && (!t->built || kci_vec_forget(t->ix, (uint64_t)id) != 1)) t->dirty = 1;
}
static void follow_insert(Tab *t, sqlite3_int64 id, const float *v) {
    log_change(t, id);
    if (t->delta) return;
    own_copy(t);
    if (t->ix && !t->dirty && (!t->built || kci_vec_insert(t->ix, (uint64_t)id, v) < 0)) t->dirty = 1;
}

/* The saved index goes: the one in memory, the file, the log of changes, what <name>_info says of it. */
static int drop_saved(Tab *t) {
    drop_index(t);
    remove_saved(t);
    t->logging = 0; t->log_known = 1;
    sqlite3_finalize(t->logi); t->logi = NULL;
    { char *sql = sqlite3_mprintf("DELETE FROM %s", t->chg); if (sql) sqlite3_exec(t->db, sql, NULL, NULL, NULL); sqlite3_free(sql); }
    return info_exec(t, "DELETE FROM %s WHERE key IN ('saved_version', 'saved_file', 'saved_size', 'saved_sum', 'saved_log', 'saved_count', 'saved_kind', 'saved_enc')", NULL, 0);
}
static void forget_left(Tab *t) {
    sqlite3_stmt *st = NULL;
    const char *file = sqlite3_db_filename(t->db, t->schema);
    char *sql = sqlite3_mprintf("SELECT key FROM %s WHERE key LIKE 'left:%%'", t->info);
    sqlite3_str *gone = sqlite3_str_new(t->db);
    char *g;
    if (sql && file && file[0] && sqlite3_prepare_v2(t->db, sql, -1, &st, NULL) == SQLITE_OK)
        while (sqlite3_step(st) == SQLITE_ROW) {
            const char *k = (const char *)sqlite3_column_text(st, 0);
            char *path = k ? sqlite3_mprintf("%s%s", file, k + 5) : NULL;
            FILE *f;
            if (!path) continue;
            remove(path);
            f = fopen(path, "rb");
            if (f) fclose(f); else sqlite3_str_appendf(gone, "DELETE FROM %s WHERE key = %Q;", t->info, k);
            sqlite3_free(path);
        }
    sqlite3_finalize(st); sqlite3_free(sql);
    g = sqlite3_str_finish(gone);
    if (g) sqlite3_exec(t->db, g, NULL, NULL, NULL);
    sqlite3_free(g);
}
/* Is 'forget=on' set for this table? The first answer of a connection also turns secure_delete on when it is. */
static int forget_is_on(Tab *t) {
    if (t->forget < 0) {
        sqlite3_int64 v = 0;
        t->forget = one_int(t, "SELECT coalesce((SELECT value FROM %s WHERE key = 'forget'), 0)", t->info, &v) == SQLITE_OK && v == 1;
        if (t->forget) {
            char *sql = sqlite3_mprintf("PRAGMA \"%w\".secure_delete = ON", t->schema);
            if (sql) sqlite3_exec(t->db, sql, NULL, NULL, NULL);
            sqlite3_free(sql);
        }
    }
    return t->forget;
}
/* The saved index holds a vector that has to go: take the index away, and keep the name of a file that would not go. */
static int forget_saved(Tab *t) {
    char *end = info_text(t, "saved_file"), *path = saved_path(t);
    int rc;
    FILE *f;
    forget_left(t);
    rc = drop_saved(t);
    if (rc == SQLITE_OK && path && end && end[0] == '-' && (f = fopen(path, "rb")) != NULL) {
        char *key = sqlite3_mprintf("left:%s", end);
        fclose(f);
        rc = key ? info_exec(t, "INSERT OR REPLACE INTO %s VALUES (%Q, 1)", key, 0) : SQLITE_NOMEM;
        sqlite3_free(key);
    }
    sqlite3_free(end); sqlite3_free(path);
    return rc;
}

/* INSERT INTO t(t) VALUES ('save-index' | 'drop-index') */
static int command(Tab *t, const char *cmd) {
    int rc;
    if (!strcmp(cmd, "drop-index")) { rc = drop_saved(t); return rc == SQLITE_OK ? info_exec(t, "DELETE FROM %s WHERE key = 'index_key'", NULL, 0) : rc; }
    if (!strcmp(cmd, "forget=on") || !strcmp(cmd, "forget=off")) {
        const int on = cmd[8] == 'n';
        sqlite3_int64 nlog = 0;
        rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('forget', %.0s%lld)", "", on);
        if (rc != SQLITE_OK) return rc;
        t->forget = -1;
        if (!on) { t->forget = 0; return SQLITE_OK; }        /* secure_delete stays as it is for this connection */
        forget_is_on(t);
        if (one_int(t, "SELECT count(*) FROM %s", t->chg, &nlog) == SQLITE_OK && nlog > 0) return forget_saved(t);
        forget_left(t);
        return SQLITE_OK;
    }
    if (!strncmp(cmd, "max-memory=", 11)) {
        double mb = atof(cmd + 11);
        if (mb < 0 || mb > 1e9) return tab_err(t, "max-memory: megabytes, 0 for no limit");
        t->maxmb = mb; sk_free(t);
        if (mb > 0 && t->ix && !t->attached) drop_index(t);
        return info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('max_memory_kb', %.0s%lld)", "", (sqlite3_int64)(mb * 1024.0 + 0.5));
    }
    if (!strncmp(cmd, "ef=", 3)) {
        int ef = atoi(cmd + 3);
        if (ef < 1 || ef > 100000) return tab_err(t, "ef: a number from 1 to 100000");
        t->ef = ef;
        return info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('ef', %.0s%lld)", "", ef);
    }
    if (!strcmp(cmd, "save-index") || !strcmp(cmd, "build-graph") || !strcmp(cmd, "build-graph-small")) {
        int graph = cmd[0] == 'b' ? (cmd[11] ? 2 : 1) : 0;
        sqlite3_int64 kind = 0, nlog = 0;
        const char *file = sqlite3_db_filename(t->db, t->schema);
        sqlite3_uint64 stamp, sum = 0;
        sqlite3_int64 size = 0, was = 0;
        unsigned char *key;
        int kn = 0;
        char *path, *end;
        if (t->wrote) return tab_err(t, "save-index: commit the changes to the table first");
        if (!file || !file[0]) return tab_err(t, "save-index needs a database that is a file");
        /* 'save-index' keeps the kind that is saved (a graph stays a graph). The index is made again from the table when
         * the one in memory is not of that kind or not up to date, or when the mapped one has changes in the log. */
        if (!graph && one_int(t, "SELECT value FROM %s WHERE key = 'saved_kind'", t->info, &kind) == SQLITE_OK && kind >= 1 && kind <= 2) graph = (int)kind;
        if (t->attached && t->delta) one_int(t, "SELECT count(*) FROM %s", t->chg, &nlog);
        if (t->attached && (nlog > 0 || t->dirty || (graph && (kci_vec_is_built(t->ix) != 1 || t->nofloat != (graph == 2))))) drop_index(t);
        if (graph && !(t->ix && !t->dirty && t->built && kci_vec_is_built(t->ix) == 1 && t->nofloat == (graph == 2))) { drop_index(t); t->want_graph = graph; }
        t->no_attach = 1;
        rc = ensure_index(t, NULL);
        t->want_graph = 0; t->no_attach = 0;
        if (rc != SQLITE_OK) return rc;
        if (!t->built || t->ver <= 0) return tab_err(t, "save-index: the table has no rows");
        if (t->attached) return SQLITE_OK;                   /* the index in use is the saved one: nothing newer to save */
        sqlite3_randomness(sizeof(stamp), &stamp);
        end = sqlite3_mprintf("-kcivec-%s-%016llx.idx", t->name, (unsigned long long)stamp);
        path = end ? sqlite3_mprintf("%s%s", file, end) : NULL;
        if (!path) { sqlite3_free(end); return SQLITE_NOMEM; }
        key = conn_key(t->db, &kn);
        if (!key && one_int(t, "SELECT value FROM %s WHERE key = 'index_key'", t->info, &was) == SQLITE_OK && was == 1) {
            sqlite3_free(path); sqlite3_free(end);
            return tab_err(t, "save-index: this table's index is saved with a key: give it with kcivec_key() first ('drop-index' ends that)");
        }
        was = key != NULL;
        rc = key ? kci_vec_save(t->ix, path, key, kn) : kci_vec_image_save(t->ix, path);
        key_done(key, kn);
        if (rc != 0 || file_sum(path, 1, &size, &sum) != 0) {
            remove(path); sqlite3_free(path); sqlite3_free(end);
            return tab_err(t, "save-index: the file could not be written");
        }
        remove_saved(t);
        rc = info_exec(t, was ? "INSERT OR REPLACE INTO %s VALUES ('saved_enc', 1), ('index_key', 1)" : "DELETE FROM %s WHERE key IN ('saved_enc', 'index_key')", NULL, 0);
        if (rc != SQLITE_OK) { sqlite3_free(path); sqlite3_free(end); return rc; }
        rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_file', %Q)", end, 0);
        if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_size', %.0s%lld)", "", size);
        if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_sum', %.0s%lld)", "", (sqlite3_int64)sum);
        sqlite3_free(end);
        if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_version', %.0s%lld)", "", t->ver);
        if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_count', %.0s%lld)", "", (sqlite3_int64)kci_vec_count(t->ix));
        if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_kind', %.0s%lld)", "", kci_vec_is_built(t->ix) == 1 ? (t->nofloat ? 2 : 1) : 0);
        if (rc == SQLITE_OK) {                               /* from here on the changes are written down */
            char *sql = sqlite3_mprintf("CREATE TABLE IF NOT EXISTS %s(seq INTEGER PRIMARY KEY, id INTEGER); DELETE FROM %s", t->chg, t->chg);
            sqlite3_finalize(t->logi); t->logi = NULL;
            rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
            sqlite3_free(sql);
            if (rc == SQLITE_OK) rc = info_exec(t, "INSERT OR REPLACE INTO %s VALUES ('saved_log', 1)", NULL, 0);
            if (rc == SQLITE_OK) { t->logging = 1; t->log_known = 1; }
        }
        sqlite3_free(path);
        return rc;
    }
    /* 'check-index': reads the whole saved file and compares it with the sum taken when it was saved */
    if (!strcmp(cmd, "check-index")) {
        char *path = saved_path(t);
        sqlite3_int64 size = 0, wsize = 0, wsum = 0;
        sqlite3_uint64 sum = 0;
        int bad;
        if (!path) return tab_err(t, "check-index: there is no saved index");
        bad = file_sum(path, 1, &size, &sum) != 0 || one_int(t, "SELECT value FROM %s WHERE key = 'saved_size'", t->info, &wsize) != SQLITE_OK ||
              one_int(t, "SELECT value FROM %s WHERE key = 'saved_sum'", t->info, &wsum) != SQLITE_OK || size != wsize || (sqlite3_int64)sum != wsum;
        if (!bad && one_int(t, "SELECT value FROM %s WHERE key = 'saved_enc'", t->info, &wsize) == SQLITE_OK && wsize == 1) {
            int kn = 0;
            unsigned char *key = conn_key(t->db, &kn);
            KciVec *v = key ? kci_vec_load_ex(path, key, kn, KCI_VEC_LOAD_AUTH_ONLY) : NULL;
            key_done(key, kn);
            if (v) kci_vec_free(v);
            else { sqlite3_free(path); return tab_err(t, key ? "check-index: the saved index does not open with this connection's key (another key, or the file was changed)" : "check-index: the saved index is encrypted: give its key with kcivec_key() first"); }
        }
        sqlite3_free(path);
        return bad ? tab_err(t, "check-index: the saved index file is missing or not as it was saved; 'drop-index' removes it, 'save-index' or 'build-graph' makes a new one") : SQLITE_OK;
    }
    return tab_err(t, "the commands are 'save-index', 'build-graph', 'build-graph-small', 'ef=N', 'max-memory=N', 'forget=on', 'forget=off', 'check-index' and 'drop-index'");
}

static sqlite3_stmt *prep_meta(Tab *t, int update) {
    sqlite3_str *q = sqlite3_str_new(t->db);
    sqlite3_stmt *st = NULL;
    char *sql;
    int i;
    if (update) {
        sqlite3_str_appendf(q, "UPDATE %s SET rowid = ?2", t->metat);
        for (i = 0; i < t->nmeta; i++) sqlite3_str_appendf(q, ", %s = ?%d", t->meta[i], 4 + i);
        sqlite3_str_appendall(q, " WHERE rowid = ?1");
    } else {
        sqlite3_str_appendf(q, "INSERT INTO %s VALUES(?2", t->metat);
        for (i = 0; i < t->nmeta; i++) sqlite3_str_appendf(q, ", ?%d", 4 + i);
        sqlite3_str_appendall(q, ")");
    }
    sql = sqlite3_str_finish(q);
    if (sql) sqlite3_prepare_v3(t->db, sql, -1, SQLITE_PREPARE_PERSISTENT, &st, NULL);
    sqlite3_free(sql);
    return st;
}

/* DELETE of one row: the place is zeroed and goes to the free list. A rowid that is not there is not an error. */
static int del_row(Tab *t, sqlite3_int64 id) {
    sqlite3_int64 c = 0;
    float *v;
    int rc, p = 0;
    forget_is_on(t);
    t->dels++;
    rc = find_slot(t, id, &c, &p);
    if (rc == SQLITE_NOTFOUND) return SQLITE_OK;
    if (rc == SQLITE_OK) rc = load_tail(t);
    if (rc == SQLITE_OK) rc = prep(t, &t->del, "DELETE FROM %s WHERE rowid = ?", t->rows);
    if (rc == SQLITE_OK) rc = prep(t, &t->pushf, "INSERT INTO %s(c, p) VALUES (?, ?)", t->freet);
    if (rc == SQLITE_OK && t->nmeta) rc = prep(t, &t->delm, "DELETE FROM %s WHERE rowid = ?", t->metat);
    if (rc != SQLITE_OK) return rc;
    sqlite3_bind_int64(t->del, 1, id);
    rc = run1(t->del);
    if (rc == SQLITE_OK) { sqlite3_bind_int64(t->pushf, 1, c); sqlite3_bind_int(t->pushf, 2, p); rc = run1(t->pushf); }
    if (rc == SQLITE_OK) t->nfree++;
    if (rc == SQLITE_OK && t->nmeta) { sqlite3_bind_int64(t->delm, 1, id); rc = run1(t->delm); }
    if (rc == SQLITE_OK) {
        v = sqlite3_malloc64((sqlite3_uint64)t->dim * 4);
        if (!v) return SQLITE_NOMEM;
        memset(v, 0, (size_t)t->dim * 4);
        rc = vec_write(t, c, p, v);
        sqlite3_free(v);
    }
    t->wrote = 1;
    if (rc == SQLITE_OK) follow_delete(t, id); else if (t->ix) t->dirty = 1;
    { int j; for (j = 0; j < t->nsub && rc == SQLITE_OK; j++) { Tab *s = (Tab *)t->sub[j]; s->gen++; rc = del_row(s, id); } }   /* the row's other vectors go with it */
    return rc;
}

static int whole(sqlite3_value *v) {
    double d;
    if (sqlite3_value_type(v) != SQLITE_FLOAT) return 0;
    d = sqlite3_value_double(v);
    return d >= -9007199254740992.0 && d <= 9007199254740992.0 && d == (double)(sqlite3_int64)d;
}
static int type_ok(Tab *t, sqlite3_value **vals) {
    int i;
    for (i = 0; i < t->nmeta; i++) {
        int ty = sqlite3_value_type(vals[i]), ok = 1;
        if (ty == SQLITE_NULL) continue;
        switch (t->mtype[i]) {
            case 'i': ok = ty == SQLITE_INTEGER || whole(vals[i]); break;
            case 'r': ok = ty == SQLITE_INTEGER || ty == SQLITE_FLOAT; break;
            case 't': ok = ty == SQLITE_TEXT; break;
            case 'b': ok = ty == SQLITE_BLOB; break;
            default: break;
        }
        if (!ok) {
            sqlite3_free(t->base.zErrMsg);
            t->base.zErrMsg = sqlite3_mprintf("kcivec: the value for column %s is not of the type the column was declared with", t->meta[i]);
            return SQLITE_CONSTRAINT;
        }
    }
    return SQLITE_OK;
}

static int key_free(Tab *t, sqlite3_value *key, int has_self, sqlite3_int64 self) {
    sqlite3_int64 other = 0;
    int found = 0, rc = prep(t, &t->getk, "SELECT rowid FROM %s WHERE key = ?", t->rows);
    if (rc != SQLITE_OK) return rc;
    sqlite3_bind_value(t->getk, 1, key);
    if (sqlite3_step(t->getk) == SQLITE_ROW) { other = sqlite3_column_int64(t->getk, 0); found = 1; }
    rc = sqlite3_reset(t->getk);
    sqlite3_bind_null(t->getk, 1);
    if (rc != SQLITE_OK || !found || (has_self && other == self)) return rc;
    if (sqlite3_vtab_on_conflict(t->db) == SQLITE_REPLACE) return del_row(t, other);
    tab_err(t, "a row with this key is already there");
    return SQLITE_CONSTRAINT;
}

static int x_update1(sqlite3_vtab *vt, int argc, sqlite3_value **argv, sqlite3_int64 *rowid) {
    Tab *t = (Tab *)vt;
    sqlite3_stmt *sm = NULL;
    sqlite3_int64 id, c = 0;
    float *v;
    int rc, i, insert, p = 0;
    sqlite3_value *sh[MAXMETA + 8], *pkv = NULL;
    t->gen++;
    if (argc == 1) return del_row(t, sqlite3_value_int64(argv[0]));
    insert = sqlite3_value_type(argv[0]) == SQLITE_NULL;
    if (t->pk || t->nbefore) {                               /* the key column is taken out and the vector comes first: the rest is as without them */
        sqlite3_value **a = argv + 2 + (t->pk ? 1 : 0);
        if (t->pk) pkv = argv[2];
        sh[0] = argv[0]; sh[1] = argv[1]; sh[2] = a[t->nbefore];
        for (i = 0; i < t->nmeta; i++) sh[3 + i] = i < t->nbefore ? a[i] : a[i + 1];
        for (i = 0; i < 3; i++) sh[3 + t->nmeta + i] = a[t->nmeta + 1 + i];
        argv = sh; argc = 2 + 1 + t->nmeta + 3;
    }
    if (insert && sqlite3_value_type(argv[2 + t->nmeta + 3]) != SQLITE_NULL) {
        const char *cmd = (const char *)sqlite3_value_text(argv[2 + t->nmeta + 3]);
        return command(t, cmd ? cmd : "");
    }
    if (t->pk == 1 && sqlite3_value_type(pkv) != SQLITE_NULL) {
        if (sqlite3_value_type(pkv) != SQLITE_INTEGER && !whole(pkv)) { tab_err(t, "the key column takes whole numbers"); return SQLITE_CONSTRAINT; }
        if (insert ? sqlite3_value_type(argv[1]) == SQLITE_NULL : sqlite3_value_int64(pkv) != sqlite3_value_int64(argv[0])) sh[1] = pkv;
    }
    if (t->pk == 2 && sqlite3_value_type(pkv) != SQLITE_TEXT) { tab_err(t, "the key column needs a text value"); return SQLITE_CONSTRAINT; }
    v = sqlite3_malloc64((sqlite3_uint64)t->dim * 4);
    if (!v) return SQLITE_NOMEM;
    rc = read_vec(t, argv[2], v);
    if (rc == SQLITE_OK) rc = type_ok(t, argv + 3);
    if (rc == SQLITE_OK && t->nmeta) {
        if (insert) { if (!t->insm) t->insm = prep_meta(t, 0); sm = t->insm; }
        else { if (!t->updm) t->updm = prep_meta(t, 1); sm = t->updm; }
        if (!sm) rc = SQLITE_NOMEM;
    }
    if (rc == SQLITE_OK && insert) {
        /* what alloc_slot changes in memory is put back when the row does not go in after all */
        sqlite3_int64 tc, nf;
        int tn, td;
        if (sqlite3_value_type(argv[1]) != SQLITE_NULL) {
            rc = find_slot(t, sqlite3_value_int64(argv[1]), &c, &p);
            if (rc == SQLITE_OK && sqlite3_vtab_on_conflict(t->db) == SQLITE_REPLACE) rc = del_row(t, sqlite3_value_int64(argv[1]));
            else if (rc == SQLITE_OK) { tab_err(t, "a row with this rowid is already there"); rc = SQLITE_CONSTRAINT; }
            else if (rc == SQLITE_NOTFOUND) rc = SQLITE_OK;
        }
        if (rc == SQLITE_OK && t->pk == 2) rc = key_free(t, pkv, 0, 0);
        if (rc == SQLITE_OK) rc = load_tail(t);
        tc = t->tail_c; tn = t->tail_n; td = t->tail_dirty; nf = t->nfree;
        if (rc == SQLITE_OK) rc = prep(t, &t->ins, t->pk == 2 ? "INSERT INTO %s(rowid, c, p, key) VALUES (?, ?, ?, ?)" : "INSERT INTO %s VALUES (?, ?, ?)", t->rows);
        if (rc == SQLITE_OK) {
            t->wrote = 1;
            rc = alloc_slot(t, &c, &p);
            if (rc == SQLITE_OK) {
                sqlite3_bind_value(t->ins, 1, argv[1]); sqlite3_bind_int64(t->ins, 2, c); sqlite3_bind_int(t->ins, 3, p);
                if (t->pk == 2) sqlite3_bind_value(t->ins, 4, pkv);
                rc = run1(t->ins);
                if (t->pk == 2) sqlite3_bind_null(t->ins, 4);
            }
            id = sqlite3_last_insert_rowid(t->db);
            if (rc == SQLITE_OK) rc = vec_write(t, c, p, v);
            if (rc == SQLITE_OK && sm) {
                sqlite3_bind_int64(sm, 2, id);
                for (i = 0; i < t->nmeta; i++) sqlite3_bind_value(sm, 4 + i, argv[3 + i]);
                rc = run1(sm);
                sqlite3_clear_bindings(sm);
            }
            if (rc == SQLITE_OK) { *rowid = id; follow_insert(t, id, v); }
            else { if (t->buf_new && t->buf_c > tc) t->buf_c = 0; t->tail_c = tc; t->tail_n = tn; t->tail_dirty = td; t->nfree = nf; if (t->ix) t->dirty = 1; }
        }
    } else if (rc == SQLITE_OK) {                            /* UPDATE: the vector stays in its place */
        sqlite3_int64 old = sqlite3_value_int64(argv[0]);
        forget_is_on(t);
        id = sqlite3_value_int64(argv[1]);
        rc = find_slot(t, old, &c, &p);
        if (rc == SQLITE_NOTFOUND) rc = tab_err(t, "the row to update is not there");
        if (rc == SQLITE_OK && t->pk == 2) rc = key_free(t, pkv, 1, old);
        if (rc == SQLITE_OK && id != old && sqlite3_vtab_on_conflict(t->db) == SQLITE_REPLACE) rc = del_row(t, id);   /* UPDATE OR REPLACE onto a rowid in use */
        if (rc == SQLITE_OK && id != old) {
            rc = prep(t, &t->updr, "UPDATE %s SET rowid = ?2 WHERE rowid = ?1", t->rows);
            if (rc == SQLITE_OK) {
                sqlite3_bind_int64(t->updr, 1, old); sqlite3_bind_int64(t->updr, 2, id);
                rc = run1(t->updr);
                if (rc == SQLITE_CONSTRAINT) tab_err(t, "a row with this rowid is already there");
            }
        }
        if (rc == SQLITE_OK) {
            t->wrote = 1;
            rc = vec_write(t, c, p, v);
            if (rc == SQLITE_OK && t->pk == 2) rc = prep(t, &t->updk, "UPDATE %s SET key = ?2 WHERE rowid = ?1", t->rows);
            if (rc == SQLITE_OK && t->pk == 2) { sqlite3_bind_int64(t->updk, 1, id); sqlite3_bind_value(t->updk, 2, pkv); rc = run1(t->updk); sqlite3_bind_null(t->updk, 2); }
            if (rc == SQLITE_OK && sm) {
                sqlite3_bind_int64(sm, 1, old); sqlite3_bind_int64(sm, 2, id);
                for (i = 0; i < t->nmeta; i++) sqlite3_bind_value(sm, 4 + i, argv[3 + i]);
                rc = run1(sm);
                sqlite3_clear_bindings(sm);
            }
            if (rc == SQLITE_OK) { follow_delete(t, old); follow_insert(t, id, v); }
            else if (t->ix) t->dirty = 1;
        }
    }
    sqlite3_free(v);
    return rc;
}

static int sub_put(Tab *s, int has_old, sqlite3_int64 old, sqlite3_int64 id, const float *v) {
    sqlite3_int64 c = 0, tc, nf;
    int rc, p = 0, tn, td;
    s->gen++;
    if (has_old && old != id) {
        rc = del_row(s, id);
        if (rc == SQLITE_OK) rc = find_slot(s, old, &c, &p);
        if (rc == SQLITE_OK) {
            rc = prep(s, &s->updr, "UPDATE %s SET rowid = ?2 WHERE rowid = ?1", s->rows);
            if (rc == SQLITE_OK) { sqlite3_bind_int64(s->updr, 1, old); sqlite3_bind_int64(s->updr, 2, id); rc = run1(s->updr); }
        }
    } else { old = id; rc = find_slot(s, id, &c, &p); }
    if (rc == SQLITE_OK) {
        s->wrote = 1;
        rc = vec_write(s, c, p, v);
        if (rc == SQLITE_OK) { follow_delete(s, old); follow_insert(s, id, v); } else if (s->ix) s->dirty = 1;
        return rc;
    }
    if (rc != SQLITE_NOTFOUND) return rc;
    rc = load_tail(s);
    tc = s->tail_c; tn = s->tail_n; td = s->tail_dirty; nf = s->nfree;
    if (rc == SQLITE_OK) rc = prep(s, &s->ins, "INSERT INTO %s VALUES (?, ?, ?)", s->rows);
    if (rc != SQLITE_OK) return rc;
    s->wrote = 1;
    rc = alloc_slot(s, &c, &p);
    if (rc == SQLITE_OK) { sqlite3_bind_int64(s->ins, 1, id); sqlite3_bind_int64(s->ins, 2, c); sqlite3_bind_int(s->ins, 3, p); rc = run1(s->ins); }
    if (rc == SQLITE_OK) rc = vec_write(s, c, p, v);
    if (rc == SQLITE_OK) follow_insert(s, id, v);
    else { if (s->buf_new && s->buf_c > tc) s->buf_c = 0; s->tail_c = tc; s->tail_n = tn; s->tail_dirty = td; s->nfree = nf; if (s->ix) s->dirty = 1; }
    return rc;
}
static int x_update(sqlite3_vtab *vt, int argc, sqlite3_value **argv, sqlite3_int64 *rowid) {
    Tab *t = (Tab *)vt;
    sqlite3_value *av[2 + 1 + 1 + MAXMETA + 3 + 2], *sv[MAXSUB];
    float *vf[MAXSUB];
    const int base = 2 + (t->pk ? 1 : 0);
    int i, j, n = 0, rc = SQLITE_OK, insert;
    if (!t->nsub || argc == 1) return x_update1(vt, argc, argv, rowid);   /* a DELETE: del_row takes the other vectors with it */
    for (i = 0; i < base; i++) av[n++] = argv[i];
    for (i = base; i < argc; i++) { int sj; ucol(t, i - base, &sj); if (sj >= 0) sv[sj] = argv[i]; else av[n++] = argv[i]; }
    insert = sqlite3_value_type(argv[0]) == SQLITE_NULL;
    if (insert && sqlite3_value_type(av[n - 1]) != SQLITE_NULL) {   /* a command: for every vector column */
        const char *cmd = (const char *)sqlite3_value_text(av[n - 1]);
        rc = x_update1(vt, n, av, rowid);
        for (j = 0; j < t->nsub && rc == SQLITE_OK; j++) { rc = command((Tab *)t->sub[j], cmd ? cmd : ""); sub_msg(t, (Tab *)t->sub[j]); }
        return rc;
    }
    for (j = 0; j < t->nsub; j++) vf[j] = NULL;
    for (j = 0; j < t->nsub && rc == SQLITE_OK; j++) {
        Tab *s = (Tab *)t->sub[j];
        vf[j] = sqlite3_malloc64((sqlite3_uint64)s->dim * 4);
        rc = vf[j] ? read_vec(s, sv[j], vf[j]) : SQLITE_NOMEM;
        sub_msg(t, s);
    }
    if (rc == SQLITE_OK) rc = x_update1(vt, n, av, rowid);
    if (rc == SQLITE_OK) {
        sqlite3_int64 old = insert ? 0 : sqlite3_value_int64(argv[0]), id = insert ? *rowid : sqlite3_value_int64(argv[1]);
        if (!insert && t->pk == 1 && sqlite3_value_type(argv[2]) != SQLITE_NULL && sqlite3_value_int64(argv[2]) != old) id = sqlite3_value_int64(argv[2]);
        for (j = 0; j < t->nsub && rc == SQLITE_OK; j++) { rc = sub_put((Tab *)t->sub[j], !insert, old, id, vf[j]); sub_msg(t, (Tab *)t->sub[j]); }
    }
    for (j = 0; j < t->nsub; j++) sqlite3_free(vf[j]);
    return rc;
}

/* A write transaction begins: another connection may have moved the next free place since this one looked. */
static int x_begin(sqlite3_vtab *vt) { Tab *t = (Tab *)vt; t->purge = 0; t->dels = 0; t->tail_known = 0; t->tail_dirty = 0; t->buf_c = 0; t->log_known = 0; t->log_fail = 0; return SQLITE_OK; }
static int give_back(Tab *t, int ndel) {
    sqlite3_int64 n = 0;
    char *sql;
    int rc = load_tail(t);
    if (rc != SQLITE_OK || t->tail_c == 0) return rc;
    rc = one_int(t, "SELECT EXISTS(SELECT 1 FROM %s)", t->rows, &n);
    if (rc != SQLITE_OK) return rc;
    if (!n) {
        close_blob(t);
        rc = one_int(t, "DELETE FROM %s", t->chunks, &n);
        if (rc == SQLITE_OK) rc = one_int(t, "DELETE FROM %s", t->freet, &n);
        if (rc != SQLITE_OK) return rc;
        t->buf_c = 0; t->tail_c = 0; t->tail_n = 0; t->nfree = 0; t->tail_dirty = 1; t->del_acc = 0;
        return flush_tail1(t);
    }
    t->del_acc += ndel;
    if (t->del_acc < t->chunk || t->del_acc < t->nfree / 8 || t->nfree < t->chunk) return SQLITE_OK;
    t->del_acc = 0;
    close_blob(t);
    if (t->buf_c != t->tail_c) t->buf_c = 0;                 /* written out already (flush_tail); it may be one that goes */
    sql = sqlite3_mprintf("DELETE FROM %s WHERE id <> %lld AND id IN (SELECT c FROM %s GROUP BY c HAVING count(*) >= %d)", t->chunks, t->tail_c, t->freet, t->chunk);
    rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    if (rc != SQLITE_OK || sqlite3_changes(t->db) == 0) return rc;
    sql = sqlite3_mprintf("DELETE FROM %s WHERE c <> %lld AND c NOT IN (SELECT id FROM %s)", t->freet, t->tail_c, t->chunks);
    rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
    sqlite3_free(sql);
    if (rc == SQLITE_OK) t->nfree -= sqlite3_changes(t->db);
    return rc;
}
static int x_sync(sqlite3_vtab *vt) {
    Tab *t = (Tab *)vt;
    sqlite3_int64 ver;
    int rc;
    close_blob(t);
    if (t->gone || (t->wrote && !still_mine(t))) { t->gone = 1; t->buf_c = 0; t->tail_dirty = 0; t->wrote = 0; return SQLITE_OK; }
    rc = flush_tail(t);
    if (rc != SQLITE_OK || !t->wrote) return rc;
    if (t->dels) { int nd = t->dels; t->dels = 0; rc = give_back(t, nd); if (rc != SQLITE_OK) return rc; }
    if (t->purge) {
        t->purge = 0;
        if (info_text_has(t, "saved_file")) { rc = forget_saved(t); if (rc != SQLITE_OK) return rc; }
        else forget_left(t);
    }
    rc = info_exec(t, "INSERT INTO %s VALUES ('version', 1) ON CONFLICT(key) DO UPDATE SET value = value + 1", NULL, 0);
    if (rc == SQLITE_OK && t->log_fail) rc = info_exec(t, "DELETE FROM %s WHERE key IN ('saved_version', 'saved_log')", NULL, 0);   /* a change is not in the log */
    t->log_fail = 0;
    if (rc != SQLITE_OK) return rc;
    rc = read_version(t, &ver);
    if (rc != SQLITE_OK) return rc;
    if (t->delta) t->dl_stale = 1;
    else if (t->ix && !t->dirty) { if (ver == t->ver + 1) t->ver = ver; else t->dirty = 1; }
    t->wrote = 0;
    return SQLITE_OK;
}
/* What was undone may be in the index: make it again at the next search. */
static int x_rollback(sqlite3_vtab *vt) { Tab *t = (Tab *)vt; t->purge = 0; t->dels = 0; t->gen++; close_blob(t); t->log_known = 0; if (t->delta) t->dl_stale = 1; else if (t->ix) t->dirty = 1; t->wrote = 0; t->tail_known = 0; t->tail_dirty = 0; t->buf_c = 0; return SQLITE_OK; }
static int x_savepoint(sqlite3_vtab *vt, int n) { Tab *t = (Tab *)vt; (void)n; close_blob(t); return flush_tail(t); }
static int x_release(sqlite3_vtab *vt, int n) { (void)n; close_blob((Tab *)vt); return SQLITE_OK; }
static int x_rollback_to(sqlite3_vtab *vt, int n) { Tab *t = (Tab *)vt; (void)n; t->gen++; close_blob(t); t->log_known = 0; if (t->delta) t->dl_stale = 1; else if (t->ix) t->dirty = 1; t->tail_known = 0; t->tail_dirty = 0; t->buf_c = 0; return SQLITE_OK; }
static int x_nop(sqlite3_vtab *vt) { (void)vt; return SQLITE_OK; }
static int x_rename(sqlite3_vtab *vt, const char *name) {
    static const char *sfx[] = { "rows", "chunks", "free", "info", "meta", "changes" };
    Tab *t = (Tab *)vt;
    char *sql;
    int i, rc = flush_tail(t);
    fin_all(t);
    sqlite3_finalize(t->logi); t->logi = NULL;
    for (i = 0; i < 6 && rc == SQLITE_OK; i++) {
        if (i == 4 && !t->nmeta) continue;
        if (i == 5) {                                        /* the log is there only after an index was saved */
            char *nm = sqlite3_mprintf("%s_changes", t->name);
            int has = nm && sqlite3_table_column_metadata(t->db, t->schema, nm, NULL, NULL, NULL, NULL, NULL, NULL) == SQLITE_OK;
            sqlite3_free(nm);
            if (!has) continue;
        }
        sql = sqlite3_mprintf("ALTER TABLE \"%w\".\"%w_%s\" RENAME TO \"%w_%s\"", t->schema, t->name, sfx[i], name, sfx[i]);
        rc = sql ? sqlite3_exec(t->db, sql, NULL, NULL, NULL) : SQLITE_NOMEM;
        sqlite3_free(sql);
    }
    return rc;
}
#define SUBS(call) do { Tab *t_ = (Tab *)vt; int j_; for (j_ = 0; j_ < t_->nsub && rc == SQLITE_OK; j_++) { sqlite3_vtab *sv = (sqlite3_vtab *)t_->sub[j_]; rc = call; sub_msg(t_, (Tab *)sv); } } while (0)
static int y_begin(sqlite3_vtab *vt) { int rc = x_begin(vt); SUBS(x_begin(sv)); return rc; }
static int y_sync(sqlite3_vtab *vt) { int rc = x_sync(vt); SUBS(x_sync(sv)); return rc; }
static int y_rollback(sqlite3_vtab *vt) { int rc = x_rollback(vt); SUBS(x_rollback(sv)); return rc; }
static int y_savepoint(sqlite3_vtab *vt, int n) { int rc = x_savepoint(vt, n); SUBS(x_savepoint(sv, n)); return rc; }
static int y_release(sqlite3_vtab *vt, int n) { int rc = x_release(vt, n); SUBS(x_release(sv, n)); return rc; }
static int y_rollback_to(sqlite3_vtab *vt, int n) { int rc = x_rollback_to(vt, n); SUBS(x_rollback_to(sv, n)); return rc; }
static int y_rename(sqlite3_vtab *vt, const char *name) {
    Tab *t = (Tab *)vt;
    int rc = x_rename(vt, name), j;
    for (j = 0; j < t->nsub && rc == SQLITE_OK; j++) {
        char *nm = sqlite3_mprintf("%s_v%d", name, j + 1);
        rc = nm ? x_rename((sqlite3_vtab *)t->sub[j], nm) : SQLITE_NOMEM;
        sqlite3_free(nm);
    }
    return rc;
}
static int x_shadow_name(const char *suffix) {
    static const char *names[] = { "rows", "chunks", "free", "meta", "info", "changes" };
    size_t i;
    for (i = 0; i < sizeof(names) / sizeof(names[0]); i++) if (sqlite3_stricmp(suffix, names[i]) == 0) return 1;
    return 0;
}

static void fn_key(sqlite3_context *ctx, int argc, sqlite3_value **argv) {   /* kcivec_key(text or blob); NULL or '' takes the key away */
    Conn *c = sqlite3_user_data(ctx);
    const int n = sqlite3_value_type(argv[0]) == SQLITE_NULL ? 0 : sqlite3_value_bytes(argv[0]);
    const void *k = n ? sqlite3_value_blob(argv[0]) : NULL;
    unsigned char *nk = NULL;
    (void)argc;
    if (n > 4096) { sqlite3_result_error(ctx, "kcivec_key: at most 4096 bytes", -1); return; }
    if (n && (!k || !(nk = sqlite3_malloc(n)))) { sqlite3_result_error_nomem(ctx); return; }
    if (n) memcpy(nk, k, (size_t)n);
    pthread_mutex_lock(&g_conn_mu);
    if (c->key) { memset(c->key, 0, (size_t)c->n); sqlite3_free(c->key); }
    c->key = nk; c->n = n; c->gen++;
    pthread_mutex_unlock(&g_conn_mu);
}
static void fn_index_stats(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    (void)argc; (void)argv;
    sqlite3_result_text(ctx, sqlite3_mprintf("{\"mapped\":%lld,\"read_with_key\":%lld,\"refused_with_key\":%lld}", __atomic_load_n(&g_ix[0], __ATOMIC_RELAXED),
                        __atomic_load_n(&g_ix[1], __ATOMIC_RELAXED), __atomic_load_n(&g_ix[2], __ATOMIC_RELAXED)), -1, sqlite3_free);
}
static void fn_small_stats(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    (void)argc; (void)argv;
    sqlite3_result_text(ctx, sqlite3_mprintf("{\"made\":%lld,\"searches\":%lld,\"rows_read\":%lld,\"table_read\":%lld}", __atomic_load_n(&g_sk[0], __ATOMIC_RELAXED), __atomic_load_n(&g_sk[1], __ATOMIC_RELAXED),
                        __atomic_load_n(&g_sk[2], __ATOMIC_RELAXED), __atomic_load_n(&g_sk[3], __ATOMIC_RELAXED)), -1, sqlite3_free);
}
static void fn_version(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    (void)argc; (void)argv;
    sqlite3_result_text(ctx, "0.1.0a5 (2026-12-25)", -1, SQLITE_STATIC);
}

#ifndef SQLITE_RESULT_SUBTYPE
#define SQLITE_RESULT_SUBTYPE 0x001000000
#endif
#define SUB_BIT 224          /* ... and a bit vector: what vec_bit() and vec_quantize_binary() return */
#define SUB_I8 225
/* is8 (may be NULL: an int8 or bit vector is refused): 1 for an int8 vector (the numbers are whole, -128..127), 2 for a
 * bit vector (0 or 1, 8 to a byte), else 0 */
static float *any_vec2(sqlite3_context *ctx, sqlite3_value *val, int *n, int *is8) {   /* sqlite3_free the answer; NULL: the error is set */
    int ty = sqlite3_value_type(val), cap = 0;
    float *v = NULL;
    *n = 0;
    if (is8) *is8 = 0;
    if (ty == SQLITE_BLOB && sqlite3_value_subtype(val) == SUB_BIT) {
        int b = sqlite3_value_bytes(val), i;
        const unsigned char *x = sqlite3_value_blob(val);
        if (!is8) { sqlite3_result_error(ctx, "kcivec: this function takes float32 vectors, not bit", -1); return NULL; }
        if (b <= 0) { sqlite3_result_error(ctx, "kcivec: an empty vector", -1); return NULL; }
        v = sqlite3_malloc64((sqlite3_uint64)b * 32);
        if (!v) { sqlite3_result_error_nomem(ctx); return NULL; }
        for (i = 0; i < b * 8; i++) v[i] = (float)(x[i >> 3] >> (i & 7) & 1);
        *n = b * 8; *is8 = 2;
        return v;
    }
    if (ty == SQLITE_BLOB && sqlite3_value_subtype(val) == SUB_I8) {
        int b = sqlite3_value_bytes(val), i;
        const signed char *x = sqlite3_value_blob(val);
        if (!is8) { sqlite3_result_error(ctx, "kcivec: this function takes float32 vectors, not int8", -1); return NULL; }
        if (b <= 0) { sqlite3_result_error(ctx, "kcivec: an empty vector", -1); return NULL; }
        v = sqlite3_malloc64((sqlite3_uint64)b * 4);
        if (!v) { sqlite3_result_error_nomem(ctx); return NULL; }
        for (i = 0; i < b; i++) v[i] = (float)x[i];
        *n = b; *is8 = 1;
        return v;
    }
    if (ty == SQLITE_BLOB) {
        int b = sqlite3_value_bytes(val);
        if (b <= 0 || b % 4) { sqlite3_result_error(ctx, "kcivec: a vector blob is float32 values, 4 bytes each", -1); return NULL; }
        v = sqlite3_malloc64((sqlite3_uint64)b);
        if (!v) { sqlite3_result_error_nomem(ctx); return NULL; }
        memcpy(v, sqlite3_value_blob(val), (size_t)b);
        *n = b / 4;
        return v;
    }
    if (ty == SQLITE_TEXT) {
        const char *p = (const char *)sqlite3_value_text(val);
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p == '[') {
            p++;
            for (;;) {
                double d;
                const char *e = read_num(p, &d);
                if (!e) break;
                if (*n == cap) {
                    float *w = sqlite3_realloc64(v, (sqlite3_uint64)(cap ? cap * 2 : 64) * 4);
                    if (!w) { sqlite3_free(v); sqlite3_result_error_nomem(ctx); return NULL; }
                    v = w; cap = cap ? cap * 2 : 64;
                }
                v[(*n)++] = (float)d;
                p = e;
                while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
                if (*p != ',') break;
                p++;
            }
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (*p == ']' && *n > 0) return v;
        }
    }
    sqlite3_free(v);
    sqlite3_result_error(ctx, "kcivec: a vector is a blob of float32 or text like [1.0, 2.0, ...]", -1);
    return NULL;
}
static float *any_vec(sqlite3_context *ctx, sqlite3_value *val, int *n) { return any_vec2(ctx, val, n, NULL); }
static void result_i8(sqlite3_context *ctx, float *v, int n) {   /* v (whole numbers -128..127) is taken over */
    int i;
    for (i = 0; i < n; i++) ((unsigned char *)v)[i] = (unsigned char)(signed char)(int)v[i];
    sqlite3_result_blob(ctx, v, n, sqlite3_free);
    sqlite3_result_subtype(ctx, SUB_I8);
}
static void result_bit(sqlite3_context *ctx, float *v, int n) {   /* bit i: v[i] > 0; n a multiple of 8; v is taken over */
    unsigned char *o = (unsigned char *)v;
    int i;
    for (i = 0; i < n; i++) { int on = v[i] > 0; if (!(i & 7)) o[i >> 3] = 0; o[i >> 3] |= (unsigned char)(on << (i & 7)); }
    sqlite3_result_blob(ctx, v, n / 8, sqlite3_free);
    sqlite3_result_subtype(ctx, SUB_BIT);
}
/* vec_bit(blob): the blob as a bit vector */
static void fn_bit(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    (void)argc;
    if (sqlite3_value_type(argv[0]) != SQLITE_BLOB || sqlite3_value_bytes(argv[0]) <= 0) { sqlite3_result_error(ctx, "kcivec: vec_bit takes a blob, 8 values to a byte", -1); return; }
    sqlite3_result_blob(ctx, sqlite3_value_blob(argv[0]), sqlite3_value_bytes(argv[0]), SQLITE_TRANSIENT);
    sqlite3_result_subtype(ctx, SUB_BIT);
}
/* vec_quantize_binary(v): a float32 or int8 vector to bits, 1 where the value is above 0 */
static void fn_quantize_bin(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, kind;
    float *v = any_vec2(ctx, argv[0], &n, &kind);
    (void)argc;
    if (!v) return;
    if (kind == 2 || n % 8) { sqlite3_free(v); sqlite3_result_error(ctx, kind == 2 ? "kcivec: the vector is bits already" : "kcivec: vec_quantize_binary needs a length that is a multiple of 8", -1); return; }
    result_bit(ctx, v, n);
}
static void fn_hamming(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, m, i, a8, b8, s = 0;
    float *a = any_vec2(ctx, argv[0], &n, &a8), *b;
    (void)argc;
    if (!a) return;
    b = any_vec2(ctx, argv[1], &m, &b8);
    if (!b) { sqlite3_free(a); return; }
    if (a8 != 2 || b8 != 2) sqlite3_result_error(ctx, "kcivec: vec_distance_hamming takes two bit vectors", -1);
    else if (n != m) sqlite3_result_error(ctx, "kcivec: the two vectors have different lengths", -1);
    else { for (i = 0; i < n; i++) s += a[i] != b[i]; sqlite3_result_int(ctx, s); }
    sqlite3_free(a); sqlite3_free(b);
}
/* vec_int8(x): x is a blob of 1 byte a value, or text '[1, -2, ...]' of whole numbers -128..127 */
static void fn_int8(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n = 0, i, is8 = 0;
    float *v;
    (void)argc;
    if (sqlite3_value_type(argv[0]) == SQLITE_BLOB) {
        n = sqlite3_value_bytes(argv[0]);
        if (n <= 0) { sqlite3_result_error(ctx, "kcivec: an empty vector", -1); return; }
        sqlite3_result_blob(ctx, sqlite3_value_blob(argv[0]), n, SQLITE_TRANSIENT);
        sqlite3_result_subtype(ctx, SUB_I8);
        return;
    }
    v = any_vec2(ctx, argv[0], &n, &is8);
    if (!v) return;
    for (i = 0; i < n; i++) if (!(v[i] >= -128 && v[i] <= 127) || v[i] != (float)(int)v[i]) { sqlite3_free(v); sqlite3_result_error(ctx, "kcivec: an int8 vector holds whole numbers from -128 to 127", -1); return; }
    result_i8(ctx, v, n);
}
/* vec_quantize_int8(v, 'unit'): float32 values in -1..1 to -128..127, by the rule sqlite-vec uses; values outside are held at the ends */
static void fn_quantize_i8(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    const char *how = (const char *)sqlite3_value_text(argv[1]);
    int n, i;
    float *v;
    (void)argc;
    if (!how || sqlite3_stricmp(how, "unit")) { sqlite3_result_error(ctx, "kcivec: vec_quantize_int8(vector, 'unit')", -1); return; }
    v = any_vec(ctx, argv[0], &n);
    if (!v) return;
    for (i = 0; i < n; i++) {
        double x = ((double)v[i] + 1.0) / (2.0 / 255.0) - 128.0;
        if (!(x == x)) { sqlite3_free(v); sqlite3_result_error(ctx, "kcivec: a vector may not hold NaN", -1); return; }
        v[i] = (float)(int)(x < -128 ? -128 : x > 127 ? 127 : x);
    }
    result_i8(ctx, v, n);
}
static void fn_f32(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n;
    float *v = any_vec(ctx, argv[0], &n);
    (void)argc;
    if (v) sqlite3_result_blob(ctx, v, n * 4, sqlite3_free);
}
static void fn_length(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, is8;
    float *v = any_vec2(ctx, argv[0], &n, &is8);
    (void)argc;
    if (v) { sqlite3_free(v); sqlite3_result_int(ctx, n); }
}
static void fn_type(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, is8;
    float *v = any_vec2(ctx, argv[0], &n, &is8);
    (void)argc;
    if (v) { sqlite3_free(v); sqlite3_result_text(ctx, is8 == 1 ? "int8" : is8 == 2 ? "bit" : "float32", -1, SQLITE_STATIC); }
}
static void fn_to_json(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, i, is8;
    float *v = any_vec2(ctx, argv[0], &n, &is8);
    sqlite3_str *s;
    (void)argc;
    if (!v) return;
    s = sqlite3_str_new(sqlite3_context_db_handle(ctx));
    sqlite3_str_appendall(s, "[");
    if (is8) for (i = 0; i < n; i++) sqlite3_str_appendf(s, i ? ",%d" : "%d", (int)v[i]);
    else for (i = 0; i < n; i++) sqlite3_str_appendf(s, i ? ",%f" : "%f", (double)v[i]);
    sqlite3_str_appendall(s, "]");
    sqlite3_free(v);
    sqlite3_result_text(ctx, sqlite3_str_finish(s), -1, sqlite3_free);
}
static void fn_normalize(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    int n, i;
    float *v = any_vec(ctx, argv[0], &n);
    double s = 0;
    (void)argc;
    if (!v) return;
    for (i = 0; i < n; i++) s += (double)v[i] * v[i];
    s = sqrt(s);
    if (s > 0) for (i = 0; i < n; i++) v[i] = (float)(v[i] / s);
    sqlite3_result_blob(ctx, v, n * 4, sqlite3_free);
}
/* vec_add / vec_sub: two float32 vectors or two int8 vectors; a result that cannot be stored is refused */
static void fn_add(sqlite3_context *ctx, int argc, sqlite3_value **argv) {        /* user data: non-NULL = subtract */
    int n, m, i, ia, ib;
    float *a = any_vec2(ctx, argv[0], &n, &ia), *b;
    (void)argc;
    if (!a) return;
    b = any_vec2(ctx, argv[1], &m, &ib);
    if (!b) { sqlite3_free(a); return; }
    if (ia == 2 || ib == 2) { sqlite3_result_error(ctx, "kcivec: vec_add and vec_sub do not take bit vectors", -1); sqlite3_free(a); sqlite3_free(b); return; }
    if (ia != ib) { sqlite3_result_error(ctx, "kcivec: the two vectors are of different types (float32 and int8)", -1); sqlite3_free(a); sqlite3_free(b); return; }
    if (n != m) { sqlite3_result_error(ctx, "kcivec: the two vectors have different lengths", -1); sqlite3_free(a); sqlite3_free(b); return; }
    for (i = 0; i < n; i++) {
        a[i] = sqlite3_user_data(ctx) ? a[i] - b[i] : a[i] + b[i];
        if (ia ? (a[i] < -128.0f || a[i] > 127.0f) : (a[i] != a[i] || a[i] - a[i] != 0.0f)) {
            sqlite3_result_error(ctx, ia ? "kcivec: the result does not fit in int8 (-128 .. 127)" : "kcivec: the result is not a finite float32 vector", -1);
            sqlite3_free(a); sqlite3_free(b); return;
        }
    }
    sqlite3_free(b);
    if (ia) { result_i8(ctx, a, n); return; }
    sqlite3_result_blob(ctx, a, n * 4, sqlite3_free);
}
static void fn_slice(sqlite3_context *ctx, int argc, sqlite3_value **argv) {      /* vec_slice(v, start, end): start .. end-1 */
    int n, lo = sqlite3_value_int(argv[1]), hi = sqlite3_value_int(argv[2]), is8;
    float *a = any_vec2(ctx, argv[0], &n, &is8);
    (void)argc;
    if (!a) return;
    if (lo < 0 || hi > n || lo >= hi) { sqlite3_result_error(ctx, "kcivec: vec_slice needs 0 <= start < end <= the length", -1); sqlite3_free(a); return; }
    memmove(a, a + lo, (size_t)(hi - lo) * 4);
    if (is8 == 2) { sqlite3_free(a); sqlite3_result_error(ctx, "kcivec: vec_slice does not take a bit vector", -1); return; }
    if (is8) { result_i8(ctx, a, hi - lo); return; }
    sqlite3_result_blob(ctx, a, (hi - lo) * 4, sqlite3_free);
}
static void fn_distance(sqlite3_context *ctx, int argc, sqlite3_value **argv) {   /* user data: NULL = L2, &g_ef = cosine, &g_bg = L1 */
    int n, m, i, a8, b8;
    float *a = any_vec2(ctx, argv[0], &n, &a8), *b;
    double s = 0, aa = 0, bb = 0;
    (void)argc;
    if (!a) return;
    b = any_vec2(ctx, argv[1], &m, &b8);
    if (!b) { sqlite3_free(a); return; }
    if (a8 == 2 || b8 == 2) sqlite3_result_error(ctx, "kcivec: for bit vectors the distance is vec_distance_hamming", -1);
    else if (a8 != b8) sqlite3_result_error(ctx, "kcivec: one vector is int8 and the other float32", -1);
    else if (n != m) sqlite3_result_error(ctx, "kcivec: the two vectors have different lengths", -1);
    else if (sqlite3_user_data(ctx) == (void *)&g_bg) {
        for (i = 0; i < n; i++) s += fabs((double)a[i] - b[i]);
        sqlite3_result_double(ctx, s);
    } else if (sqlite3_user_data(ctx)) {
        for (i = 0; i < n; i++) { s += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
        sqlite3_result_double(ctx, aa > 0 && bb > 0 ? 1.0 - s / sqrt(aa * bb) : 1.0);
    } else {
        for (i = 0; i < n; i++) { double d = (double)a[i] - b[i]; s += d * d; }
        sqlite3_result_double(ctx, sqrt(s));
    }
    sqlite3_free(a); sqlite3_free(b);
}

static sqlite3_module kcivec_module = {
    3, x_create, x_connect, x_best_index, x_disconnect, x_destroy, x_open, x_close, x_filter, x_next, x_eof, x_column, x_rowid,
    x_update, y_begin, y_sync, x_nop /* commit */, y_rollback, NULL /* find function */, y_rename,
    y_savepoint, y_release, y_rollback_to, x_shadow_name, NULL /* integrity */
};

static void fn_as_vec0(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    sqlite3 *db = sqlite3_context_db_handle(ctx);
    sqlite3_stmt *st = NULL;
    int there = 0, rc;
    (void)argc; (void)argv;
    if (sqlite3_prepare_v2(db, "SELECT 1 FROM pragma_module_list WHERE name = 'vec0'", -1, &st, NULL) == SQLITE_OK) there = sqlite3_step(st) == SQLITE_ROW;
    sqlite3_finalize(st);
    if (there) { sqlite3_result_error(ctx, "kcivec: a module vec0 is already loaded in this connection (sqlite-vec, or kcivec_as_vec0 called before)", -1); return; }
    rc = sqlite3_create_module_v2(db, "vec0", &kcivec_module, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_version", 0, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_version, NULL, NULL);
    if (rc != SQLITE_OK) sqlite3_result_error_code(ctx, rc); else sqlite3_result_int(ctx, 1);
}

#define OSRC 8
typedef struct {
    char *tbl, *col; int l2, dim, churn; KciVec *ix; sqlite3_uint64 st_ix, st_seen, st_no; sqlite3_int64 rows; unsigned age;
    sqlite3_int64 *hid; sqlite3_uint64 *hh; sqlite3_int64 hn;   /* what the index holds: rowids rising, a hash of each vector */
    pthread_t th; int bg, bg_done, bg_rc; KciVec *bg_v; sqlite3_uint64 bg_stamp;   /* an index being made ready by a thread */
    int fol; char *fdb; sqlite3_int64 fseq; sqlite3_uint64 fsch;   /* kcivec_follow: the index holds every change up to fseq of the log in schema fdb, seen with the schemas fsch */
} OSrc;
typedef struct { sqlite3 *db; OSrc s[OSRC]; unsigned clock; double maxmb; sqlite3_int64 n_read, n_index, n_build, n_sync, n_look, n_follow; } Ord;   /* maxmb < 0: no limit; 0: never an index */
typedef struct { sqlite3_vtab base; Ord *o; } OTab;
typedef struct { sqlite3_vtab_cursor base; DlHit *h; int n, i; } OCur;

static void *o_bg_run(void *a) { OSrc *s = a; s->bg_rc = kci_vec_build_exact(s->bg_v, 0, NULL); __atomic_store_n(&s->bg_done, 1, __ATOMIC_RELEASE); return NULL; }
static void o_bg_take(OSrc *s, int wait) {                   /* the index of the thread, when it is done (or wait) */
    if (!s->bg || (!wait && !__atomic_load_n(&s->bg_done, __ATOMIC_ACQUIRE))) return;
    pthread_join(s->th, NULL);
    s->bg = 0;
    if (s->bg_rc == 0) { s->ix = s->bg_v; s->st_ix = s->bg_stamp; s->churn = 0; }
    else { kci_vec_free(s->bg_v); s->st_no = s->bg_stamp; sqlite3_free(s->hid); sqlite3_free(s->hh); s->hid = NULL; s->hh = NULL; s->hn = 0; }
    s->bg_v = NULL;
}
static void o_drop_ix(OSrc *s) { o_bg_take(s, 1); if (s->ix) kci_vec_free(s->ix); sqlite3_free(s->hid); sqlite3_free(s->hh); s->ix = NULL; s->hid = NULL; s->hh = NULL; s->hn = 0; s->churn = 0; s->fol = 0; }
static void o_src_clear(OSrc *s) { o_drop_ix(s); sqlite3_free(s->tbl); sqlite3_free(s->col); sqlite3_free(s->fdb); memset(s, 0, sizeof *s); }
static void o_free(void *p) { Ord *o = p; int i; for (i = 0; i < OSRC; i++) o_src_clear(&o->s[i]); sqlite3_free(o); }
static int o_err(OTab *t, char *msg) { sqlite3_free(t->base.zErrMsg); t->base.zErrMsg = msg; return msg ? SQLITE_ERROR : SQLITE_NOMEM; }
static int o_ws(int ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r'; }
static int text_vec(const char *p, float *out, int dim) {   /* 1: exactly dim numbers */
    int n = 0;
    while (o_ws(*p)) p++;
    if (*p != '[') return 0;
    p++;
    for (;;) {
        double d;
        const char *e = read_num(p, &d);
        if (!e || n == dim) return 0;
        out[n++] = (float)d; p = e;
        while (o_ws(*p)) p++;
        if (*p != ',') break;
        p++;
    }
    while (o_ws(*p)) p++;
    return *p == ']' && n == dim;
}
static float *o_query(sqlite3_value *val, int *n) {         /* sqlite3_free the answer; NULL: not a vector (*n = -1: no memory) */
    int ty = sqlite3_value_type(val);
    float *v;
    *n = 0;
    if (ty == SQLITE_BLOB) {
        int b = sqlite3_value_bytes(val);
        if (b <= 0 || b % 4) return NULL;
        if (!(v = sqlite3_malloc64((sqlite3_uint64)b))) { *n = -1; return NULL; }
        memcpy(v, sqlite3_value_blob(val), (size_t)b); *n = b / 4;
        return v;
    }
    if (ty == SQLITE_TEXT) {
        const char *p = (const char *)sqlite3_value_text(val), *c;
        int m = 1;
        if (!p) return NULL;
        for (c = p; *c; c++) m += *c == ',';
        if (!(v = sqlite3_malloc64((sqlite3_uint64)m * 4))) { *n = -1; return NULL; }
        if (text_vec(p, v, m)) { *n = m; return v; }
        sqlite3_free(v);
    }
    return NULL;
}
/* '[1, 2, 3]' (what json_group_array gives): the rowids, rising, each once. SQLITE_MISMATCH: not such a list. */
static int o_idlist(sqlite3_value *val, Ids *out) {
    const char *p = (const char *)sqlite3_value_text(val);
    if (sqlite3_value_type(val) != SQLITE_TEXT || !p) return SQLITE_MISMATCH;
    while (o_ws(*p)) p++;
    if (*p++ != '[') return SQLITE_MISMATCH;
    while (o_ws(*p)) p++;
    if (*p != ']') for (;;) {
        sqlite3_uint64 x = 0;
        int neg = 0, dg = 0;
        while (o_ws(*p)) p++;
        if (*p == '-') { neg = 1; p++; }
        for (; *p >= '0' && *p <= '9'; p++, dg++) x = x * 10 + (sqlite3_uint64)(*p - '0');
        if (!dg || dg > 19) return SQLITE_MISMATCH;
        if (ids_push(out, neg ? (sqlite3_uint64)0 - x : x)) return SQLITE_NOMEM;
        while (o_ws(*p)) p++;
        if (*p != ',') break;
        p++;
    }
    if (*p++ != ']') return SQLITE_MISMATCH;
    while (o_ws(*p)) p++;
    if (*p) return SQLITE_MISMATCH;
    ids_sort(out);
    return SQLITE_OK;
}
/* One number that changes whenever a table of this connection may have changed; *sch: whenever a schema has. */
static int o_stamp(sqlite3 *db, sqlite3_uint64 *out, sqlite3_uint64 *sch) {
    sqlite3_stmt *st = NULL, *s2;
    sqlite3_uint64 h = (1469598103934665603ULL ^ (sqlite3_uint64)(unsigned)sqlite3_total_changes(db)) * 1099511628211ULL, g = 1469598103934665603ULL;
    int rc = sqlite3_prepare_v2(db, "PRAGMA database_list", -1, &st, NULL), i;
    while (rc == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW)
        for (i = 0; i < 2 && rc == SQLITE_OK; i++) {
            char *sql = sqlite3_mprintf(i ? "PRAGMA \"%w\".schema_version" : "PRAGMA \"%w\".data_version", sqlite3_column_text(st, 1));
            if (!sql) { rc = SQLITE_NOMEM; break; }
            rc = sqlite3_prepare_v2(db, sql, -1, &s2, NULL);
            sqlite3_free(sql);
            if (rc != SQLITE_OK) break;
            if (sqlite3_step(s2) == SQLITE_ROW) {
                h = (h ^ (sqlite3_uint64)sqlite3_column_int64(s2, 0)) * 1099511628211ULL;
                if (i) g = (g ^ (sqlite3_uint64)sqlite3_column_int64(s2, 0)) * 1099511628211ULL;
            }
            rc = sqlite3_finalize(s2);
        }
    i = sqlite3_finalize(st);
    *out = h ? h : 1; *sch = g;
    return rc != SQLITE_OK ? rc : i;
}
static int o_writing(sqlite3 *db) {
#ifdef SQLITE_TXN_WRITE
    if (sqlite3_libversion_number() >= 3034000) return sqlite3_txn_state(db, NULL) == SQLITE_TXN_WRITE;
#endif
    return !sqlite3_get_autocommit(db);
}
static const float *o_rowvec(sqlite3_stmt *st, int c, int dim, float *tmp, int *bad) {   /* NULL: no vector in this row */
    int ty = sqlite3_column_type(st, c);
    if (ty == SQLITE_NULL) return NULL;
    if (ty == SQLITE_BLOB && sqlite3_column_bytes(st, c) == dim * 4) return (const float *)sqlite3_column_blob(st, c);
    if (ty == SQLITE_BLOB && sqlite3_column_bytes(st, c) == dim) {
        const signed char *x = sqlite3_column_blob(st, c);
        int i;
        for (i = 0; i < dim; i++) tmp[i] = (float)x[i];
        return tmp;
    }
    if (ty == SQLITE_TEXT) { const char *p = (const char *)sqlite3_column_text(st, c); if (p && text_vec(p, tmp, dim)) return tmp; }
    *bad = 1;
    return NULL;
}
KCIVEC_HOT static sqlite3_uint64 o_hash(const float *v, int dim) {
    const unsigned char *p = (const unsigned char *)v;
    size_t n = (size_t)dim * 4, i = 0;
    sqlite3_uint64 a = 0x9E3779B97F4A7C15ULL, b = 0xC2B2AE3D27D4EB4FULL, c = 0x165667B19E3779F9ULL, d = 0x27D4EB2F165667C5ULL, w[4];
    for (; i + 32 <= n; i += 32) {
        memcpy(w, p + i, 32);
        a = (a ^ w[0]) * 0xFF51AFD7ED558CCDULL; a ^= a >> 29; b = (b ^ w[1]) * 0xC4CEB9FE1A85EC53ULL; b ^= b >> 31;
        c = (c ^ w[2]) * 0x9FB21C651E98DF25ULL; c ^= c >> 27; d = (d ^ w[3]) * 0xD6E8FEB86659FD93ULL; d ^= d >> 33;
    }
    for (; i + 4 <= n; i += 4) { unsigned x; memcpy(&x, p + i, 4); a = (a ^ x) * 0xFF51AFD7ED558CCDULL; a ^= a >> 29; }
    a ^= (b << 17 | b >> 47) ^ (c << 31 | c >> 33) ^ (d << 47 | d >> 17);
    a *= 0x9E3779B97F4A7C15ULL; a ^= a >> 32; a *= 0xC2B2AE3D27D4EB4FULL; a ^= a >> 29;
    return a;
}
static void o_heap_put(DlHit *h, int *n, int k, DlHit x) {  /* the k smallest; the largest of them at h[0] */
    int i, j;
    if (*n < k) {
        for (i = (*n)++; i > 0 && cmp_dlhit(&h[(i - 1) / 2], &x) < 0; i = (i - 1) / 2) h[i] = h[(i - 1) / 2];
        h[i] = x;
        return;
    }
    if (cmp_dlhit(&x, &h[0]) >= 0) return;
    for (i = 0; (j = 2 * i + 1) < k; i = j) {
        if (j + 1 < k && cmp_dlhit(&h[j], &h[j + 1]) < 0) j++;
        if (cmp_dlhit(&h[j], &x) <= 0) break;
        h[i] = h[j];
    }
    h[i] = x;
}
#define OBATCH 512
#define OTIES 16
static int o_scan(OTab *t, OSrc *s, const float *q, int k, const Ids *al, int mode, KciVec *v, int *ok, DlHit *h, int *pn, sqlite3_int64 *rows) {
    sqlite3_stmt *st = NULL;
    float *tmp = sqlite3_malloc64((sqlite3_uint64)s->dim * 4), qq = 0, *bv = NULL;
    uint64_t *bi = NULL;
    sqlite3_int64 *nid = NULL, j = 0, cap = 0, nn = 0, changed = 0, lim = s->hn / 5 + 1000;
    sqlite3_uint64 *nh = NULL;
    char *sql = sqlite3_mprintf(mode ? "SELECT rowid, \"%w\" FROM \"%w\" ORDER BY rowid" : "SELECT rowid, \"%w\" FROM \"%w\"", s->col, s->tbl);
    int rc, bad = 0, i, nb = 0;
    *rows = 0;
    for (i = 0; i < s->dim; i++) qq += q[i] * q[i];
    if (mode == 1) { bv = sqlite3_malloc64((sqlite3_uint64)OBATCH * s->dim * 4); bi = sqlite3_malloc64(OBATCH * 8); }
    if (!tmp || !sql || (mode == 1 && (!bv || !bi))) { sqlite3_free(tmp); sqlite3_free(sql); sqlite3_free(bv); sqlite3_free(bi); return SQLITE_NOMEM; }
    rc = sqlite3_prepare_v2(t->o->db, sql, -1, &st, NULL);
    sqlite3_free(sql);
    if (rc != SQLITE_OK) { sqlite3_free(tmp); sqlite3_free(bv); sqlite3_free(bi); return o_err(t, sqlite3_mprintf("kcivec_search: %s", sqlite3_errmsg(t->o->db))); }
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
        const float *x = o_rowvec(st, 1, s->dim, tmp, &bad);
        sqlite3_int64 id = sqlite3_column_int64(st, 0);
        DlHit hit;
        if (bad) {
            rc = o_err(t, sqlite3_mprintf("kcivec_search: row %lld of %s.%s is not a vector of %d values (a blob of float32, or text [a, b, ...])", id, s->tbl, s->col, s->dim));
            break;
        }
        if (!x) continue;
        (*rows)++;
        if (mode && *ok) {
            sqlite3_uint64 hx = o_hash(x, s->dim);
            if (nn == cap) {
                sqlite3_int64 c2 = cap ? cap * 2 : 4096, *a = sqlite3_realloc64(nid, (sqlite3_uint64)c2 * 8);
                sqlite3_uint64 *b = a ? sqlite3_realloc64(nh, (sqlite3_uint64)c2 * 8) : NULL;
                if (a) nid = a;
                if (b) nh = b;
                if (!a || !b) { rc = SQLITE_NOMEM; break; }
                cap = c2;
            }
            nid[nn] = id; nh[nn++] = hx;
            if (mode == 1) {
                bi[nb] = (uint64_t)id; memcpy(bv + (size_t)nb * s->dim, x, (size_t)s->dim * 4);
                if (++nb == OBATCH) { if (kci_vec_add_many(v, bi, bv, (size_t)nb, g_threads, NULL) != nb) *ok = 0; nb = 0; }
            } else {
                for (; j < s->hn && s->hid[j] < id; j++, changed++) if (kci_vec_forget(s->ix, (uint64_t)s->hid[j]) != 1) *ok = 0;
                if (j < s->hn && s->hid[j] == id) { if (s->hh[j] != hx) { changed++; if (kci_vec_insert(s->ix, (uint64_t)id, x) < 0) *ok = 0; } j++; }
                else { changed++; if (kci_vec_insert(s->ix, (uint64_t)id, x) < 0) *ok = 0; }
                if (changed > lim) *ok = 0;
            }
        }
        if (al && !kci_vec_filter_id_list((uint64_t)id, (void *)al)) continue;
        hit.id = (uint64_t)id;
        hit.d = s->l2 ? dist_l2(q, x, s->dim) : dist_cos(q, x, s->dim, qq);
        if (hit.d == hit.d) o_heap_put(h, pn, k, hit);
    }
    if (rc == SQLITE_DONE) rc = sqlite3_finalize(st); else sqlite3_finalize(st);
    if (rc == SQLITE_OK && mode == 1 && *ok && nb && kci_vec_add_many(v, bi, bv, (size_t)nb, g_threads, NULL) != nb) *ok = 0;
    if (rc == SQLITE_OK && mode == 2 && *ok) for (; j < s->hn; j++) if (kci_vec_forget(s->ix, (uint64_t)s->hid[j]) != 1) *ok = 0;
    if (rc == SQLITE_OK && mode && *ok) { sqlite3_free(s->hid); sqlite3_free(s->hh); s->hid = nid; s->hh = nh; s->hn = nn; nid = NULL; nh = NULL; }
    else if (mode) *ok = 0;
    sqlite3_free(tmp); sqlite3_free(bv); sqlite3_free(bi); sqlite3_free(nid); sqlite3_free(nh);
    return rc;
}
/* The distances of the rows `ids`, read one by one (those the index named, or a short list of allowed rowids). */
static int o_lookup(OTab *t, OSrc *s, const float *q, int k, const uint64_t *ids, sqlite3_int64 n, DlHit *h, int *pn) {
    float *tmp = sqlite3_malloc64((sqlite3_uint64)s->dim * 4), qq = 0;
    char *sql = sqlite3_mprintf("SELECT \"%w\" FROM \"%w\" WHERE rowid = ?", s->col, s->tbl);
    sqlite3_stmt *st = NULL;
    sqlite3_int64 i;
    int rc = tmp && sql ? SQLITE_OK : SQLITE_NOMEM, bad = 0;
    for (i = 0; rc == SQLITE_OK && i < s->dim; i++) qq += q[i] * q[i];
    if (rc == SQLITE_OK && (rc = sqlite3_prepare_v2(t->o->db, sql, -1, &st, NULL)) != SQLITE_OK) rc = o_err(t, sqlite3_mprintf("kcivec_search: %s", sqlite3_errmsg(t->o->db)));
    for (i = 0; rc == SQLITE_OK && i < n; i++) {
        sqlite3_bind_int64(st, 1, (sqlite3_int64)ids[i]);
        if (sqlite3_step(st) == SQLITE_ROW) {
            const float *x = o_rowvec(st, 0, s->dim, tmp, &bad);
            DlHit hit;
            if (bad) { sqlite3_reset(st); rc = o_err(t, sqlite3_mprintf("kcivec_search: row %lld of %s.%s is not a vector of %d values (a blob of float32, or text [a, b, ...])", (sqlite3_int64)ids[i], s->tbl, s->col, s->dim)); break; }
            if (x) { hit.id = ids[i]; hit.d = s->l2 ? dist_l2(q, x, s->dim) : dist_cos(q, x, s->dim, qq); if (hit.d == hit.d) o_heap_put(h, pn, k, hit); }
        }
        rc = sqlite3_reset(st);
    }
    sqlite3_finalize(st);
    sqlite3_free(tmp); sqlite3_free(sql);
    return rc;
}
static int o_from_index(OTab *t, OSrc *s, const float *q, int k, const Ids *al, const Ids *pend, DlHit *h, int *pn) {
    sqlite3_int64 extra = OTIES + (pend ? (sqlite3_int64)pend->n : 0), np = pend ? (sqlite3_int64)pend->n : 0;
    KciVecIdList l, pl;
    int rc = SQLITE_OK;
    *pn = 0;
    if (pend) al_list(&pl, pend);
    if (al) al_list(&l, al);
    for (;;) {
        sqlite3_int64 kk = k + extra, i, m = 0;
        uint64_t *ids = sqlite3_malloc64((sqlite3_uint64)kk * 8);
        float *sc = sqlite3_malloc64((sqlite3_uint64)kk * 4), wd = -1e30f;
        DlHit *tmp = sqlite3_malloc64((sqlite3_uint64)(kk + np) * sizeof(DlHit));
        int n = 0, tn = 0, more = 0, cap = (int)(kk + np);
        if (!ids || !sc || !tmp) rc = SQLITE_NOMEM;
        else {
            n = al ? kci_vec_search_exact_filtered(s->ix, q, (int)kk, g_threads, kci_vec_filter_id_list, &l, ids, sc) : kci_vec_search_exact(s->ix, q, (int)kk, g_threads, ids, sc);
            if (n < 0) rc = SQLITE_NOTFOUND;
        }
        if (rc == SQLITE_OK) {
            for (i = 0; i < n; i++) if (!np || !kci_vec_filter_id_list(ids[i], &pl)) ids[m++] = ids[i];
            rc = o_lookup(t, s, q, cap, ids, m, tmp, &tn);
            for (i = 0; i < tn; i++) if (tmp[i].d > wd) wd = tmp[i].d;
        }
        if (rc == SQLITE_OK && np) {
            for (i = 0, m = 0; i < np; i++) if (!al || kci_vec_filter_id_list(pend->p[i], &l)) ids[m++] = pend->p[i];   /* np <= extra <= kk */
            rc = o_lookup(t, s, q, cap, ids, m, tmp, &tn);
        }
        if (rc == SQLITE_OK) {
            qsort(tmp, (size_t)tn, sizeof(DlHit), cmp_dlhit);
            more = n == kk && extra < 262144 && (tn < k || tmp[k - 1].d >= wd);
            if (!more) { *pn = tn < k ? tn : k; memcpy(h, tmp, (size_t)*pn * sizeof(DlHit)); }
        }
        sqlite3_free(ids); sqlite3_free(sc); sqlite3_free(tmp);
        if (rc != SQLITE_OK || !more) return rc;
        extra *= 4;
    }
}
static char *o_log_name(const char *tbl, const char *col) { return sqlite3_mprintf("%s_%s_kcivec_log", tbl, col); }
/* The schema the bare name `tbl` means: temp first, then main, then the attached ones. sqlite3_free; NULL: no such table. */
static char *o_schema_of(sqlite3 *db, const char *tbl) {
    char *found = NULL;
    int pass;
    for (pass = 0; pass < 2 && !found; pass++) {
        sqlite3_stmt *st = NULL, *s2 = NULL;
        if (sqlite3_prepare_v2(db, "PRAGMA database_list", -1, &st, NULL) != SQLITE_OK) return NULL;
        while (!found && sqlite3_step(st) == SQLITE_ROW) {
            const char *nm = (const char *)sqlite3_column_text(st, 1);
            char *sql;
            if (!nm || (pass == 0) != !sqlite3_stricmp(nm, "temp")) continue;
            sql = sqlite3_mprintf("SELECT 1 FROM \"%w\".sqlite_master WHERE type = 'table' AND name = ?1 COLLATE NOCASE", nm);
            if (sql && sqlite3_prepare_v2(db, sql, -1, &s2, NULL) == SQLITE_OK) {
                sqlite3_bind_text(s2, 1, tbl, -1, SQLITE_STATIC);
                if (sqlite3_step(s2) == SQLITE_ROW) found = sqlite3_mprintf("%s", nm);
                sqlite3_finalize(s2);
            }
            sqlite3_free(sql);
        }
        sqlite3_finalize(st);
    }
    return found;
}
static int o_followed(sqlite3 *db, const char *sch, const char *tbl, const char *lg, sqlite3_int64 *seq) {
    char *sql = sqlite3_mprintf("SELECT (SELECT count(*) FROM \"%w\".sqlite_master WHERE type = 'table' AND name = ?1 COLLATE NOCASE)"
        " + (SELECT count(*) FROM \"%w\".sqlite_master WHERE type = 'trigger' AND tbl_name = ?2 COLLATE NOCASE"
        " AND lower(name) IN (lower(?1 || '_ai'), lower(?1 || '_ad'), lower(?1 || '_au')))", sch, sch);
    sqlite3_stmt *st = NULL;
    int n = 0;
    if (!sql) return 0;
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, lg, -1, SQLITE_STATIC); sqlite3_bind_text(st, 2, tbl, -1, SQLITE_STATIC);
        if (sqlite3_step(st) == SQLITE_ROW) n = sqlite3_column_int(st, 0);
    }
    sqlite3_finalize(st); sqlite3_free(sql);
    if (n != 4) return 0;
    if (!(sql = sqlite3_mprintf("SELECT coalesce(max(seq), 0) FROM \"%w\".\"%w\"", sch, lg))) return 0;
    n = 0; st = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL) == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW) { *seq = sqlite3_column_int64(st, 0); n = 1; }
    sqlite3_finalize(st); sqlite3_free(sql);
    return n;
}
/* The rowids written after s->fseq (rising as uint64, each once), *mx = the last number. *many = 1: more than lim, or
 * the list could not be read: the caller does not use it. */
static int o_pending(OTab *t, OSrc *s, sqlite3_int64 lim, Ids *out, sqlite3_int64 *mx, int *many) {
    char *lg = o_log_name(s->tbl, s->col), *sql = lg ? sqlite3_mprintf("SELECT id, seq FROM \"%w\".\"%w\" WHERE seq > ?1", s->fdb, lg) : NULL;
    sqlite3_stmt *st = NULL;
    int rc = sql ? SQLITE_OK : SQLITE_NOMEM;
    *mx = s->fseq; *many = 0;
    if (rc == SQLITE_OK && sqlite3_prepare_v2(t->o->db, sql, -1, &st, NULL) != SQLITE_OK) *many = 1;
    if (rc == SQLITE_OK && !*many) {
        sqlite3_bind_int64(st, 1, s->fseq);
        while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
            if ((sqlite3_int64)out->n >= lim) { *many = 1; break; }
            if (ids_push(out, (uint64_t)sqlite3_column_int64(st, 0))) { rc = SQLITE_NOMEM; break; }
            if (sqlite3_column_int64(st, 1) > *mx) *mx = sqlite3_column_int64(st, 1);
        }
        if (rc == SQLITE_DONE || rc == SQLITE_ROW) rc = SQLITE_OK;
        else if (rc != SQLITE_NOMEM) { *many = 1; rc = SQLITE_OK; }
    }
    sqlite3_finalize(st); sqlite3_free(sql); sqlite3_free(lg);
    if (rc == SQLITE_OK) ids_sort(out);
    return rc;
}
typedef struct { sqlite3_int64 id; sqlite3_uint64 h; int has; } OChg;
static int cmp_ochg(const void *a, const void *b) { const OChg *x = a, *y = b; return x->id < y->id ? -1 : x->id > y->id; }
/* Brings s->ix and the lists of s up to date for the rows `pend`: each is read from the table and put into the index,
 * or taken out of it when it is gone or has no vector. *ok = 0: the index refused, the caller drops it. */
static int o_apply(OTab *t, OSrc *s, const Ids *pend, int *ok) {
    float *tmp = sqlite3_malloc64((sqlite3_uint64)s->dim * 4);
    OChg *c = sqlite3_malloc64((sqlite3_uint64)pend->n * sizeof(OChg));
    sqlite3_int64 *nid = sqlite3_malloc64((sqlite3_uint64)(s->hn + (sqlite3_int64)pend->n) * 8), i = 0, m = 0;
    sqlite3_uint64 *nh = sqlite3_malloc64((sqlite3_uint64)(s->hn + (sqlite3_int64)pend->n) * 8);
    char *sql = sqlite3_mprintf("SELECT \"%w\" FROM \"%w\" WHERE rowid = ?", s->col, s->tbl);
    sqlite3_stmt *st = NULL;
    size_t j;
    int rc = tmp && c && nid && nh && sql ? SQLITE_OK : SQLITE_NOMEM, bad = 0;
    if (rc == SQLITE_OK && (rc = sqlite3_prepare_v2(t->o->db, sql, -1, &st, NULL)) != SQLITE_OK) rc = o_err(t, sqlite3_mprintf("kcivec_search: %s", sqlite3_errmsg(t->o->db)));
    for (j = 0; rc == SQLITE_OK && j < pend->n; j++) {
        c[j].id = (sqlite3_int64)pend->p[j]; c[j].has = 0; c[j].h = 0;
        sqlite3_bind_int64(st, 1, c[j].id);
        if (sqlite3_step(st) == SQLITE_ROW) {
            const float *x = o_rowvec(st, 0, s->dim, tmp, &bad);
            if (bad) { sqlite3_reset(st); rc = o_err(t, sqlite3_mprintf("kcivec_search: row %lld of %s.%s is not a vector of %d values (a blob of float32, or text [a, b, ...])", c[j].id, s->tbl, s->col, s->dim)); break; }
            if (x) { c[j].has = 1; c[j].h = o_hash(x, s->dim); if (kci_vec_insert(s->ix, (uint64_t)c[j].id, x) < 0) *ok = 0; }
        }
        if (!c[j].has && kci_vec_forget(s->ix, (uint64_t)c[j].id) < 0) *ok = 0;
        rc = sqlite3_reset(st);
    }
    sqlite3_finalize(st);
    if (rc == SQLITE_OK && *ok) {
        qsort(c, pend->n, sizeof(OChg), cmp_ochg);           /* the lists rise as signed rowids */
        for (j = 0; i < s->hn || j < pend->n; ) {
            if (j == pend->n || (i < s->hn && s->hid[i] < c[j].id)) { nid[m] = s->hid[i]; nh[m++] = s->hh[i++]; continue; }
            if (i < s->hn && s->hid[i] == c[j].id) i++;
            if (c[j].has) { nid[m] = c[j].id; nh[m++] = c[j].h; }
            j++;
        }
        sqlite3_free(s->hid); sqlite3_free(s->hh); s->hid = nid; s->hh = nh; s->hn = m; nid = NULL; nh = NULL;
    } else *ok = 0;
    sqlite3_free(tmp); sqlite3_free(c); sqlite3_free(nid); sqlite3_free(nh); sqlite3_free(sql);
    return rc;
}
#define OLOG_BODY "UPDATE \"%w\" SET seq = (SELECT max(seq) + 1 FROM \"%w\") WHERE id = %s.rowid;" \
    " INSERT INTO \"%w\"(id, seq) SELECT %s.rowid, (SELECT coalesce(max(seq), 0) + 1 FROM \"%w\") WHERE NOT EXISTS (SELECT 1 FROM \"%w\" WHERE id = %s.rowid);"
static void fn_follow(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    sqlite3 *db = sqlite3_context_db_handle(ctx);
    const char *tbl = (const char *)sqlite3_value_text(argv[0]), *col = (const char *)sqlite3_value_text(argv[1]);
    char *lg = NULL, *sch = NULL, *sql = NULL, *err = NULL, *bo = NULL, *bn = NULL, *m = NULL;
    sqlite3_stmt *st = NULL;
    int rc, has = 0;
    (void)argc;
    if (!tbl || !col || !*tbl || !*col) { sqlite3_result_error(ctx, "kcivec_follow takes the names of a table and of its vector column", -1); return; }
    if (!(sch = o_schema_of(db, tbl))) { sqlite3_result_error(ctx, "kcivec_follow: there is no such table", -1); return; }
    /* the column by its name: "nope" in double quotes would pass as a string, and the triggers would fail at every write */
    if (sqlite3_prepare_v2(db, "SELECT 1 FROM pragma_table_info(?1, ?2) WHERE name = ?3 COLLATE NOCASE", -1, &st, NULL) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, tbl, -1, SQLITE_STATIC); sqlite3_bind_text(st, 2, sch, -1, SQLITE_STATIC); sqlite3_bind_text(st, 3, col, -1, SQLITE_STATIC);
        has = sqlite3_step(st) == SQLITE_ROW;
    }
    sqlite3_finalize(st); st = NULL;
    if (has) {
        sql = sqlite3_mprintf("SELECT rowid FROM \"%w\".\"%w\" LIMIT 0", sch, tbl);
        has = sql && sqlite3_prepare_v2(db, sql, -1, &st, NULL) == SQLITE_OK ? 2 : 1;
        sqlite3_finalize(st); sqlite3_free(sql);
    }
    if (has != 2) { sqlite3_free(sch); sqlite3_result_error(ctx, has ? "kcivec_follow: the table needs a rowid" : "kcivec_follow: the table has no such column", -1); return; }
    lg = o_log_name(tbl, col);
    bo = lg ? sqlite3_mprintf(OLOG_BODY, lg, lg, "old", lg, "old", lg, lg, "old") : NULL;
    bn = lg ? sqlite3_mprintf(OLOG_BODY, lg, lg, "new", lg, "new", lg, lg, "new") : NULL;
    sql = bo && bn ? sqlite3_mprintf(
        "SAVEPOINT kcivec_follow;"
        "CREATE TABLE IF NOT EXISTS \"%w\".\"%w\"(id INTEGER PRIMARY KEY, seq INTEGER NOT NULL);"
        "CREATE INDEX IF NOT EXISTS \"%w\".\"%w_seq\" ON \"%w\"(seq);"
        "CREATE TRIGGER IF NOT EXISTS \"%w\".\"%w_ai\" AFTER INSERT ON \"%w\" BEGIN %s END;"
        "CREATE TRIGGER IF NOT EXISTS \"%w\".\"%w_ad\" AFTER DELETE ON \"%w\" BEGIN %s END;"
        "CREATE TRIGGER IF NOT EXISTS \"%w\".\"%w_au\" AFTER UPDATE ON \"%w\" WHEN old.rowid IS NOT new.rowid OR old.\"%w\" IS NOT new.\"%w\" BEGIN %s %s END;"
        "RELEASE kcivec_follow;",
        sch, lg, sch, lg, lg, sch, lg, tbl, bn, sch, lg, tbl, bo, sch, lg, tbl, col, col, bo, bn) : NULL;
    rc = sql ? sqlite3_exec(db, sql, NULL, NULL, &err) : SQLITE_NOMEM;
    sqlite3_free(sql); sqlite3_free(bo); sqlite3_free(bn); sqlite3_free(sch);
    if (rc != SQLITE_OK) {
        m = sqlite3_mprintf("kcivec_follow: %s", err ? err : "it could not be made");
        if (rc != SQLITE_NOMEM) sqlite3_exec(db, "ROLLBACK TO kcivec_follow; RELEASE kcivec_follow;", NULL, NULL, NULL);
        sqlite3_result_error(ctx, m ? m : "kcivec_follow", -1);
        sqlite3_free(m); sqlite3_free(err); sqlite3_free(lg);
        return;
    }
    sqlite3_result_text(ctx, lg, -1, sqlite3_free);
}
static void fn_unfollow(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    sqlite3 *db = sqlite3_context_db_handle(ctx);
    const char *tbl = (const char *)sqlite3_value_text(argv[0]), *col = (const char *)sqlite3_value_text(argv[1]);
    char *lg = tbl && col ? o_log_name(tbl, col) : NULL, *sch, *sql, *err = NULL;
    int rc;
    (void)argc;
    if (!lg) { sqlite3_result_error(ctx, "kcivec_unfollow takes the names of a table and of its vector column", -1); return; }
    if (!(sch = o_schema_of(db, lg))) { sqlite3_free(lg); sqlite3_result_int(ctx, 0); return; }
    sql = sqlite3_mprintf("DROP TRIGGER IF EXISTS \"%w\".\"%w_ai\"; DROP TRIGGER IF EXISTS \"%w\".\"%w_ad\"; DROP TRIGGER IF EXISTS \"%w\".\"%w_au\"; DROP TABLE \"%w\".\"%w\";", sch, lg, sch, lg, sch, lg, sch, lg);
    rc = sql ? sqlite3_exec(db, sql, NULL, NULL, &err) : SQLITE_NOMEM;
    sqlite3_free(sql); sqlite3_free(lg); sqlite3_free(sch);
    if (rc != SQLITE_OK) { sqlite3_result_error(ctx, err ? err : "kcivec_unfollow", -1); sqlite3_free(err); return; }
    sqlite3_result_int(ctx, 1);
}
static OSrc *o_src(Ord *o, const char *tbl, const char *col, int l2, int dim) {
    OSrc *s = &o->s[0];
    int i;
    for (i = 0; i < OSRC; i++) {
        OSrc *c = &o->s[i];
        if (c->tbl && c->l2 == l2 && !sqlite3_stricmp(c->tbl, tbl) && !sqlite3_stricmp(c->col, col)) {
            if (c->dim != dim) { o_drop_ix(c); c->dim = dim; c->st_seen = c->st_no = 0; }
            c->age = ++o->clock;
            return c;
        }
        if (c->age < s->age) s = c;                          /* the one used longest ago (an empty one first) */
    }
    o_src_clear(s);
    s->tbl = sqlite3_mprintf("%s", tbl); s->col = sqlite3_mprintf("%s", col);
    if (!s->tbl || !s->col) { o_src_clear(s); return NULL; }
    s->l2 = l2; s->dim = dim; s->age = ++o->clock;
    return s;
}
static int o_connect(sqlite3 *db, void *aux, int argc, const char *const *argv, sqlite3_vtab **out, char **err) {
    OTab *t;
    int rc = sqlite3_declare_vtab(db, "CREATE TABLE x(distance REAL, source_table HIDDEN, source_column HIDDEN, query HIDDEN, k HIDDEN, metric HIDDEN, ids HIDDEN)");
    (void)argc; (void)argv; (void)err;
    if (rc != SQLITE_OK) return rc;
    if (!(t = sqlite3_malloc(sizeof *t))) return SQLITE_NOMEM;
    memset(t, 0, sizeof *t);
    t->o = aux;
    *out = &t->base;
    return SQLITE_OK;
}
static int o_disconnect(sqlite3_vtab *vt) { sqlite3_free(vt); return SQLITE_OK; }
static int o_best(sqlite3_vtab *vt, sqlite3_index_info *info) {
    int at[6] = {-1, -1, -1, -1, -1, -1}, i, n = 0;
    for (i = 0; i < info->nConstraint; i++) {
        int c = info->aConstraint[i].iColumn;
        if (c < 1 || c > 6 || info->aConstraint[i].op != SQLITE_INDEX_CONSTRAINT_EQ) continue;
        if (!info->aConstraint[i].usable) return SQLITE_CONSTRAINT;
        at[c - 1] = i;
    }
    if (at[0] < 0 || at[1] < 0 || at[2] < 0 || at[3] < 0) return o_err((OTab *)vt, sqlite3_mprintf("kcivec_search takes (table, column, query, k) and, when wanted, a metric ('l2' or 'cosine') and a list of rowids"));
    for (i = 0; i < 6; i++) if (at[i] >= 0) { info->aConstraintUsage[at[i]].argvIndex = ++n; info->aConstraintUsage[at[i]].omit = 1; }
    info->idxNum = (at[4] >= 0) | (at[5] >= 0) << 1;
    if (info->nOrderBy == 1 && info->aOrderBy[0].iColumn == 0 && !info->aOrderBy[0].desc) info->orderByConsumed = 1;
    info->estimatedCost = 10; info->estimatedRows = 10;
    return SQLITE_OK;
}
static int o_open(sqlite3_vtab *vt, sqlite3_vtab_cursor **out) {
    OCur *c = sqlite3_malloc(sizeof *c);
    (void)vt;
    if (!c) return SQLITE_NOMEM;
    memset(c, 0, sizeof *c);
    *out = &c->base;
    return SQLITE_OK;
}
static int o_close(sqlite3_vtab_cursor *vc) { sqlite3_free(((OCur *)vc)->h); sqlite3_free(vc); return SQLITE_OK; }
static int o_filter(sqlite3_vtab_cursor *vc, int num, const char *str, int argc, sqlite3_value **argv) {
    OCur *c = (OCur *)vc;
    OTab *t = (OTab *)vc->pVtab;
    Ord *o = t->o;
    const char *tbl, *col, *me;
    OSrc *s;
    Ids al = {NULL, 0, 0};
    sqlite3_uint64 stamp = 0, sch = 0;
    sqlite3_int64 k, rows = 0;
    float *q = NULL;
    int dim, l2 = 1, rc, writing, done = 0, ai = 4, has_al = 0;
    (void)str;
    sqlite3_free(c->h); c->h = NULL; c->n = c->i = 0;
    if (argc < 4) return o_err(t, sqlite3_mprintf("kcivec_search takes (table, column, query, k)"));
    tbl = (const char *)sqlite3_value_text(argv[0]); col = (const char *)sqlite3_value_text(argv[1]);
    if (!tbl || !col || !*tbl || !*col) return o_err(t, sqlite3_mprintf("kcivec_search: the first two arguments are the names of a table and of its vector column"));
    if (num & 1) {
        me = (const char *)sqlite3_value_text(argv[ai]);
        if (me && !sqlite3_stricmp(me, "cosine")) l2 = 0;
        else if (sqlite3_value_type(argv[ai]) != SQLITE_NULL && (!me || sqlite3_stricmp(me, "l2"))) return o_err(t, sqlite3_mprintf("kcivec_search: the metric is 'l2' or 'cosine'"));
        ai++;
    }
    if (sqlite3_value_type(argv[3]) != SQLITE_INTEGER && !whole(argv[3])) return o_err(t, sqlite3_mprintf("kcivec_search: k is a whole number"));
    k = sqlite3_value_int64(argv[3]);
    if (k < 1 || k > 1048576) return o_err(t, sqlite3_mprintf("kcivec_search: k is from 1 to 1048576"));
    if ((num & 2) && sqlite3_value_type(argv[ai]) != SQLITE_NULL) {
        rc = o_idlist(argv[ai], &al);
        if (rc != SQLITE_OK) { sqlite3_free(al.p); return rc == SQLITE_MISMATCH ? o_err(t, sqlite3_mprintf("kcivec_search: the list of rowids is text like [1, 2, 3] (json_group_array gives it)")) : rc; }
        has_al = 1;
    }
    q = o_query(argv[2], &dim);
    if (!q) { sqlite3_free(al.p); return dim < 0 ? SQLITE_NOMEM : o_err(t, sqlite3_mprintf("kcivec_search: the query is a blob of float32 or text like [1.0, 2.0, ...]")); }
    s = o_src(o, tbl, col, l2, dim);
    c->h = sqlite3_malloc64((sqlite3_uint64)k * sizeof(DlHit));
    if (!s || !c->h) { sqlite3_free(q); sqlite3_free(al.p); return SQLITE_NOMEM; }
    writing = o_writing(o->db);
    rc = o_stamp(o->db, &stamp, &sch);
    o_bg_take(s, 0);
    if (rc == SQLITE_OK && has_al && al.n == 0) done = 1;    /* no row is allowed */
    if (rc == SQLITE_OK && !done && s->ix && !writing && s->st_ix == stamp) {
        rc = o_from_index(t, s, q, (int)k, has_al ? &al : NULL, NULL, c->h, &c->n);
        if (rc == SQLITE_OK) { done = 1; s->churn = 0; o->n_index++; }
        else if (rc == SQLITE_NOTFOUND) { o_drop_ix(s); s->st_no = stamp; c->n = 0; rc = SQLITE_OK; }
    }
    /* a followed table that was written: only the rows the list names are brought up to date (see kcivec_follow) */
    if (rc == SQLITE_OK && !done && s->ix && s->fol && s->fsch == sch) {
        Ids pend = {NULL, 0, 0};
        sqlite3_int64 mx = 0;
        int many = 0, ok = 1;
        rc = o_pending(t, s, s->hn / 5 + 1000, &pend, &mx, &many);
        if (rc == SQLITE_OK && !many && !writing) {
            if (pend.n) rc = o_apply(t, s, &pend, &ok);
            if (rc == SQLITE_OK && ok) { s->fseq = mx; s->st_ix = stamp; rc = o_from_index(t, s, q, (int)k, has_al ? &al : NULL, NULL, c->h, &c->n); if (rc == SQLITE_OK) done = 1; }
            else o_drop_ix(s);
        } else if (rc == SQLITE_OK && !many) {
            rc = o_from_index(t, s, q, (int)k, has_al ? &al : NULL, &pend, c->h, &c->n);
            if (rc == SQLITE_OK) done = 1;
        } else if (rc == SQLITE_OK && !writing) o_drop_ix(s);   /* a large part was written: made again below */
        if (done) { s->churn = 0; o->n_follow++; }
        else if (rc == SQLITE_NOTFOUND) { o_drop_ix(s); s->st_no = stamp; c->n = 0; rc = SQLITE_OK; }
        sqlite3_free(pend.p);
    }
    if (rc == SQLITE_OK && !done && has_al && al.n <= 2000) { rc = o_lookup(t, s, q, (int)k, al.p, (sqlite3_int64)al.n, c->h, &c->n); done = 1; o->n_look++; }
    if (rc == SQLITE_OK && !done) {
        int can = !writing && !s->bg && s->st_no != stamp && o->maxmb != 0, mode = 0, ok = 1, fol = 0;
        sqlite3_int64 fseq = 0;
        char *fdb = NULL;
        KciVec *v = NULL;
        if (can) {
            char *lg = o_log_name(tbl, col);
            fdb = o_schema_of(o->db, tbl);
            fol = lg && fdb && o_followed(o->db, fdb, tbl, lg, &fseq);
            sqlite3_free(lg);
        }
        if (can && s->ix) mode = fol || s->churn < 3 || s->st_seen == stamp ? 2 : 0;
        else if (can && (fol || s->st_seen == stamp) && (o->maxmb < 0 || (double)s->rows * dim * 5.0 / 1048576.0 <= o->maxmb)) {
            v = l2 ? kci_vec_new_l2(dim, 0, 0, 0) : kci_vec_new(dim, 0, 0);
            if (v) { kci_vec_keep_float(v, 1); mode = 1; }
        }
        rc = o_scan(t, s, q, (int)k, has_al ? &al : NULL, mode, mode == 1 ? v : NULL, &ok, c->h, &c->n, &rows);
        o->n_read++;
        if (mode == 1) {
            if (rc == SQLITE_OK && ok && rows > 0 && g_bg && (double)rows * dim >= 4e6) {
                s->bg_v = v; s->bg_stamp = stamp; s->bg_done = 0;
                if (pthread_create(&s->th, NULL, o_bg_run, s) == 0) { s->bg = 1; v = NULL; o->n_build++; } else s->bg_v = NULL;
            }
            if (!v) ;
            else if (rc == SQLITE_OK && ok && rows > 0 && kci_vec_build_exact(v, 0, NULL) == 0) { s->ix = v; v = NULL; s->st_ix = stamp; s->churn = 0; o->n_build++; }
            else { if (rc == SQLITE_OK) s->st_no = stamp; sqlite3_free(s->hid); sqlite3_free(s->hh); s->hid = NULL; s->hh = NULL; s->hn = 0; }   /* a vector the index does not take: read every time, until the table changes */
            if (v) kci_vec_free(v);
        } else if (mode == 2) {
            if (rc == SQLITE_OK && ok) { s->st_ix = stamp; s->churn++; o->n_sync++; }
            else o_drop_ix(s);                               /* too much changed, or half done: made again when the table is quiet */
        }
        if (mode && rc == SQLITE_OK && (s->ix || s->bg)) { s->fol = fol; s->fseq = fseq; s->fsch = sch; sqlite3_free(s->fdb); s->fdb = fdb; fdb = NULL; }
        sqlite3_free(fdb);
        if ((s->ix || s->bg) && o->maxmb > 0 && (double)rows * dim * 5.0 / 1048576.0 > o->maxmb) o_drop_ix(s);
        s->rows = rows;
        s->st_seen = writing ? 0 : stamp;
    }
    sqlite3_free(q); sqlite3_free(al.p);
    if (rc != SQLITE_OK) { c->n = 0; return rc; }
    qsort(c->h, (size_t)c->n, sizeof(DlHit), cmp_dlhit);
    return SQLITE_OK;
}
static int o_next(sqlite3_vtab_cursor *vc) { ((OCur *)vc)->i++; return SQLITE_OK; }
static int o_eof(sqlite3_vtab_cursor *vc) { OCur *c = (OCur *)vc; return c->i >= c->n; }
static int o_rowid(sqlite3_vtab_cursor *vc, sqlite3_int64 *out) { OCur *c = (OCur *)vc; *out = (sqlite3_int64)c->h[c->i].id; return SQLITE_OK; }
static int o_column(sqlite3_vtab_cursor *vc, sqlite3_context *ctx, int col) {
    OCur *c = (OCur *)vc;
    if (col == 0) sqlite3_result_double(ctx, c->h[c->i].d);
    return SQLITE_OK;
}
typedef struct { sqlite3_vtab base; sqlite3 *db; } EachTab;
typedef struct { sqlite3_vtab_cursor base; int kind, n, i; unsigned char *buf; } EachCur;   /* kind 0 float32, 1 int8, 2 bit */
static int each_connect(sqlite3 *db, void *aux, int argc, const char *const *argv, sqlite3_vtab **out, char **err) {
    EachTab *t;
    int rc = sqlite3_declare_vtab(db, "CREATE TABLE x(value, vector HIDDEN)");
    (void)aux; (void)argc; (void)argv; (void)err;
    if (rc != SQLITE_OK) return rc;
    t = sqlite3_malloc(sizeof(*t));
    if (!t) return SQLITE_NOMEM;
    memset(t, 0, sizeof(*t));
    t->db = db; *out = &t->base;
    return SQLITE_OK;
}
static int each_disconnect(sqlite3_vtab *vt) { sqlite3_free(vt); return SQLITE_OK; }
static int each_best_index(sqlite3_vtab *vt, sqlite3_index_info *info) {
    int i, seen = 0;
    (void)vt;
    for (i = 0; i < info->nConstraint; i++) {
        if (info->aConstraint[i].iColumn != 1 || info->aConstraint[i].op != SQLITE_INDEX_CONSTRAINT_EQ) continue;
        seen = 1;
        if (!info->aConstraint[i].usable) continue;
        info->aConstraintUsage[i].argvIndex = 1; info->aConstraintUsage[i].omit = 1;
        info->idxNum = 1; info->estimatedCost = 10.0; info->estimatedRows = 100;
        return SQLITE_OK;
    }
    if (seen) return SQLITE_CONSTRAINT;                      /* the vector is not known in this plan */
    info->idxNum = 0; info->estimatedCost = 1.0; info->estimatedRows = 0;
    return SQLITE_OK;
}
static int each_open(sqlite3_vtab *vt, sqlite3_vtab_cursor **out) {
    EachCur *c = sqlite3_malloc(sizeof(*c));
    (void)vt;
    if (!c) return SQLITE_NOMEM;
    memset(c, 0, sizeof(*c));
    *out = &c->base;
    return SQLITE_OK;
}
static int each_close(sqlite3_vtab_cursor *vc) { EachCur *c = (EachCur *)vc; sqlite3_free(c->buf); sqlite3_free(c); return SQLITE_OK; }
static int each_fail(sqlite3_vtab_cursor *vc, const char *msg) {
    sqlite3_free(vc->pVtab->zErrMsg); vc->pVtab->zErrMsg = sqlite3_mprintf("%s", msg);
    return SQLITE_ERROR;
}
static int each_filter(sqlite3_vtab_cursor *vc, int num, const char *str, int argc, sqlite3_value **argv) {
    EachCur *c = (EachCur *)vc;
    EachTab *t = (EachTab *)vc->pVtab;
    int ty, b, sub;
    (void)str;
    sqlite3_free(c->buf); c->buf = NULL; c->n = c->i = c->kind = 0;
    if (num != 1 || argc < 1) return SQLITE_OK;
    ty = sqlite3_value_type(argv[0]);
    if (ty == SQLITE_NULL) return SQLITE_OK;                 /* no vector: no rows */
    if (ty == SQLITE_TEXT) {                                 /* text like [1.0, 2.0]: read by vec_f32() */
        sqlite3_stmt *st = NULL;
        int rc = sqlite3_prepare_v2(t->db, "SELECT vec_f32(?1)", -1, &st, NULL);
        if (rc == SQLITE_OK) { sqlite3_bind_value(st, 1, argv[0]); rc = sqlite3_step(st); }
        if (rc == SQLITE_ROW) {
            b = sqlite3_column_bytes(st, 0);
            c->buf = b > 0 ? sqlite3_malloc(b) : NULL;
            if (c->buf) { memcpy(c->buf, sqlite3_column_blob(st, 0), (size_t)b); c->n = b / 4; }
            sqlite3_finalize(st);
            return b > 0 && !c->buf ? SQLITE_NOMEM : SQLITE_OK;
        }
        each_fail(vc, sqlite3_errmsg(t->db));
        sqlite3_finalize(st);
        return SQLITE_ERROR;
    }
    if (ty != SQLITE_BLOB) return each_fail(vc, "kcivec: a vector must be a blob or text like [1.0, 2.0, ...]");
    b = sqlite3_value_bytes(argv[0]); sub = (int)sqlite3_value_subtype(argv[0]);
    if (b <= 0) return each_fail(vc, "kcivec: an empty vector");
    if (sub != SUB_BIT && sub != SUB_I8 && b % 4) return each_fail(vc, "kcivec: a float32 vector blob has a length that is a multiple of 4");
    c->buf = sqlite3_malloc(b);
    if (!c->buf) return SQLITE_NOMEM;
    memcpy(c->buf, sqlite3_value_blob(argv[0]), (size_t)b);
    c->kind = sub == SUB_I8 ? 1 : sub == SUB_BIT ? 2 : 0;
    c->n = c->kind == 1 ? b : c->kind == 2 ? b * 8 : b / 4;
    return SQLITE_OK;
}
static int each_next(sqlite3_vtab_cursor *vc) { ((EachCur *)vc)->i++; return SQLITE_OK; }
static int each_eof(sqlite3_vtab_cursor *vc) { EachCur *c = (EachCur *)vc; return c->i >= c->n; }
static int each_column(sqlite3_vtab_cursor *vc, sqlite3_context *ctx, int col) {
    EachCur *c = (EachCur *)vc;
    if (col != 0) { sqlite3_result_null(ctx); return SQLITE_OK; }
    if (c->kind == 1) sqlite3_result_int(ctx, (signed char)c->buf[c->i]);
    else if (c->kind == 2) sqlite3_result_int(ctx, c->buf[c->i >> 3] >> (c->i & 7) & 1);
    else { float f; memcpy(&f, c->buf + (size_t)c->i * 4, 4); sqlite3_result_double(ctx, (double)f); }
    return SQLITE_OK;
}
static int each_rowid(sqlite3_vtab_cursor *vc, sqlite3_int64 *out) { *out = ((EachCur *)vc)->i; return SQLITE_OK; }
static sqlite3_module vec_each_module = {
    0, NULL, each_connect, each_best_index, each_disconnect, NULL, each_open, each_close, each_filter, each_next, each_eof, each_column, each_rowid,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

static sqlite3_module kcivec_search_module = {
    0, NULL, o_connect, o_best, o_disconnect, o_disconnect, o_open, o_close, o_filter, o_next, o_eof, o_column, o_rowid,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static void fn_search_memory(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    Ord *o = sqlite3_user_data(ctx);
    if (argc == 1) {
        int i;
        o->maxmb = sqlite3_value_double(argv[0]) < 0 ? -1 : sqlite3_value_double(argv[0]);
        for (i = 0; i < OSRC; i++) { o_drop_ix(&o->s[i]); o->s[i].st_seen = 0; }
    }
    sqlite3_result_double(ctx, o->maxmb);
}
/* select kcivec_search_indexes(): how many tables kcivec_search holds an index of, in this connection, now (one being
 * made counts). kcivec_search_indexes(1) first waits for the ones being made. */
static void fn_search_indexes(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    Ord *o = sqlite3_user_data(ctx);
    int i, n = 0;
    (void)argv;
    for (i = 0; i < OSRC; i++) { if (sqlite3_user_data(ctx) && argc == 1) o_bg_take(&o->s[i], 1); n += o->s[i].ix != NULL || o->s[i].bg; }
    sqlite3_result_int(ctx, n);
}
/* select kcivec_search_stats(): what the searches of this connection did, as JSON: answered by an index, by reading
 * the table, by reading only the allowed rows; indexes made, and indexes brought up to date after a write. */
static void fn_search_stats(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    Ord *o = sqlite3_user_data(ctx);
    (void)argc; (void)argv;
    sqlite3_result_text(ctx, sqlite3_mprintf("{\"index\":%lld,\"table\":%lld,\"rows\":%lld,\"built\":%lld,\"updated\":%lld,\"followed\":%lld}", o->n_index, o->n_read, o->n_look, o->n_build, o->n_sync, o->n_follow), -1, sqlite3_free);
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int sqlite3_kcivec_init(sqlite3 *db, char **err, const sqlite3_api_routines *api) {
    Ord *o;
    int rc;
    SQLITE_EXTENSION_INIT2(api);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && defined(__AVX2__)
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        if (err) *err = sqlite3_mprintf("kcivec: this build needs a processor with AVX2 and FMA");
        return SQLITE_ERROR;
    }
#else
    (void)err;
#endif
    if (getenv("KCIVEC_THREADS")) g_threads = atoi(getenv("KCIVEC_THREADS"));
    if (getenv("KCIVEC_BG")) g_bg = atoi(getenv("KCIVEC_BG"));
    g_maxmb = getenv("KCIVEC_MEMORY") && atof(getenv("KCIVEC_MEMORY")) >= 0 ? atof(getenv("KCIVEC_MEMORY")) : KCIVEC_DEFAULT_MB;
    g_graph = getenv("KCIVEC_GRAPH") ? atoi(getenv("KCIVEC_GRAPH")) : 1;
    if (getenv("KCIVEC_EF") && atoi(getenv("KCIVEC_EF")) > 0) g_ef = atoi(getenv("KCIVEC_EF"));
    rc = sqlite3_create_module_v2(db, "kcivec", &kcivec_module, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_version", 0, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_version, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_small_copy_stats", 0, SQLITE_UTF8, NULL, fn_small_stats, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_index_stats", 0, SQLITE_UTF8, NULL, fn_index_stats, NULL, NULL);
    if (rc == SQLITE_OK) {
        Conn *c = sqlite3_malloc(sizeof *c);
        if (!c) return SQLITE_NOMEM;
        memset(c, 0, sizeof *c); c->db = db;
        pthread_mutex_lock(&g_conn_mu); c->next = g_conn; g_conn = c; pthread_mutex_unlock(&g_conn_mu);
        rc = sqlite3_create_function_v2(db, "kcivec_key", 1, SQLITE_UTF8 | SQLITE_DIRECTONLY, c, fn_key, NULL, NULL, conn_free);   /* conn_free runs when this fails, too */
    }
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_as_vec0", 0, SQLITE_UTF8, NULL, fn_as_vec0, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_f32", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_f32, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_int8", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_RESULT_SUBTYPE, NULL, fn_int8, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_quantize_int8", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_RESULT_SUBTYPE, NULL, fn_quantize_i8, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_bit", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_RESULT_SUBTYPE, NULL, fn_bit, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_quantize_binary", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_RESULT_SUBTYPE, NULL, fn_quantize_bin, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_distance_hamming", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_hamming, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_length", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_length, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_type", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_type, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_module_v2(db, "vec_each", &vec_each_module, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_to_json", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_to_json, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_normalize", 1, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_normalize, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_distance_l2", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_distance, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_distance_l1", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, (void *)&g_bg, fn_distance, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_add", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, NULL, fn_add, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_sub", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, (void *)&g_ef, fn_add, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_slice", 3, SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_RESULT_SUBTYPE, NULL, fn_slice, NULL, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "vec_distance_cosine", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC, (void *)&g_ef, fn_distance, NULL, NULL);
    if (rc == SQLITE_OK) {
        if (!(o = sqlite3_malloc(sizeof *o))) return SQLITE_NOMEM;
        memset(o, 0, sizeof *o); o->db = db; o->maxmb = g_maxmb > 0 ? g_maxmb : -1;
        rc = sqlite3_create_module_v2(db, "kcivec_search", &kcivec_search_module, o, o_free);   /* o_free runs when this fails, too */
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_search_memory", 0, SQLITE_UTF8, o, fn_search_memory, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_search_memory", 1, SQLITE_UTF8, o, fn_search_memory, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_search_indexes", 0, SQLITE_UTF8, o, fn_search_indexes, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_search_indexes", 1, SQLITE_UTF8, o, fn_search_indexes, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_follow", 2, SQLITE_UTF8, o, fn_follow, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_unfollow", 2, SQLITE_UTF8, o, fn_unfollow, NULL, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_create_function(db, "kcivec_search_stats", 0, SQLITE_UTF8, o, fn_search_stats, NULL, NULL);
    }
    return rc;
}
