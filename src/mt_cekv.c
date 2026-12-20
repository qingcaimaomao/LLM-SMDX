#include "mt_cekv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>

/* 我的精神状态像陈年狗屎 */
/* 操他妈的傻逼老天给我这么痛苦的一生 */
#define CEKV_MAGIC "MTCKV001"
#define CEKV_HDR  4096
#define CEKV_SLOT 64
#define CEKV_VER  1

/* NULL！ */
/* 棍木 */
typedef struct {
    uint64_t hash;
    uint64_t off;
    uint32_t n_tok;
    uint32_t state;
    uint64_t stamp;
    uint64_t rsv;
} cslot;

struct mt_cekv {
    int fd;
    void *map;
    size_t map_size;
    cslot *slots;
    int capacity;
    uint64_t *tail;
    uint64_t *n_entries;
    uint64_t *stamp;
    int n_layers, kv_dim, kv_type, max_ctx, n_slots;
    size_t rb;
    pthread_mutex_t mtx;
};

static size_t rb_of(int kv_dim, int kv_type){
    switch(kv_type){
    case MT_KV_F16:  return (size_t)kv_dim * 2;
    case MT_KV_Q8_0: return (size_t)(kv_dim/32) * 34;
    case MT_KV_Q4_0: return (size_t)(kv_dim/32) * 18;
    case MT_KV_Q4_1: return (size_t)(kv_dim/32) * 20;
    case MT_KV_Q5_1: return (size_t)(kv_dim/32) * 24;
    default:         return (size_t)kv_dim * 4;
    }
}

static uint64_t hash_ids(const int *ids, int n){
    uint64_t h = 1469598103934665603ULL;
    for(int i = 0; i < n; i++){
        uint64_t v = (uint64_t)(uint32_t)ids[i];
        h ^= v; h *= 1099511628211ULL;
        h ^= v >> 32; h *= 1099511628211ULL;
    }
    return h ? h : 1;
}

static uint64_t hdr_u64(const unsigned char *p, int off){
    uint64_t v = 0;
    for(int i = 0; i < 8; i++) v |= (uint64_t)p[off+i] << (8*i);
    return v;
}
static void put_u64(unsigned char *p, int off, uint64_t v){
    for(int i = 0; i < 8; i++) p[off+i] = (unsigned char)(v >> (8*i));
}
static uint32_t hdr_u32(const unsigned char *p, int off){
    uint32_t v = 0;
    for(int i = 0; i < 4; i++) v |= (uint32_t)p[off+i] << (8*i);
    return v;
}
static void put_u32(unsigned char *p, int off, uint32_t v){
    for(int i = 0; i < 4; i++) p[off+i] = (unsigned char)(v >> (8*i));
}

mt_cekv *mt_cekv_open(const char *path, const mt_kv_cache *tmpl, int max_entries){
    if(!path || !tmpl || max_entries <= 0) return NULL;
    int cap = 1;
    while(cap < max_entries * 2) cap <<= 1;
    size_t rb = rb_of(tmpl->kv_dim, tmpl->kv_type);
    if(rb == 0 || tmpl->n_slots <= 0) return NULL;

    size_t data_off = CEKV_HDR + (size_t)cap * CEKV_SLOT;
    size_t avg_rec = (size_t)tmpl->n_slots * 512 * 2 * rb + 4096;
    size_t budget = 512u * 1024u * 1024u;
    size_t want = data_off + (size_t)max_entries * avg_rec;
    size_t map_size = want < budget ? want : budget;
    if(map_size < data_off + (1u<<20)) map_size = data_off + (1u<<20);

    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if(fd < 0) return NULL;
    struct stat st;
    if(fstat(fd, &st) == 0 && (size_t)st.st_size < map_size){
        if(ftruncate(fd, (off_t)map_size) != 0){ close(fd); return NULL; }
    }
    void *map = mmap(NULL, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if(map == MAP_FAILED){ close(fd); return NULL; }

    mt_cekv *c = (mt_cekv*)calloc(1, sizeof(*c));
    if(!c){ munmap(map, map_size); close(fd); return NULL; }
    c->fd = fd; c->map = map; c->map_size = map_size;
    c->slots = (cslot*)((unsigned char*)map + CEKV_HDR);
    c->capacity = cap;
    c->n_layers = tmpl->n_layers; c->kv_dim = tmpl->kv_dim;
    c->kv_type = tmpl->kv_type; c->max_ctx = tmpl->max_ctx;
    c->n_slots = tmpl->n_slots; c->rb = rb;
    pthread_mutex_init(&c->mtx, NULL);

    unsigned char *h = (unsigned char*)map;
    if(memcmp(h, CEKV_MAGIC, 8) != 0){
        memset(h, 0, CEKV_HDR);
        memcpy(h, CEKV_MAGIC, 8);
        put_u32(h, 8, CEKV_VER);
        put_u32(h, 12, (uint32_t)tmpl->n_layers);
        put_u32(h, 16, (uint32_t)tmpl->kv_dim);
        put_u32(h, 20, (uint32_t)tmpl->kv_type);
        put_u32(h, 24, (uint32_t)tmpl->max_ctx);
        put_u32(h, 28, (uint32_t)tmpl->n_slots);
        put_u32(h, 32, (uint32_t)rb);
        put_u32(h, 36, (uint32_t)cap);
        put_u64(h, 40, data_off);
        put_u64(h, 48, data_off);
        put_u64(h, 56, 0);
        put_u64(h, 64, 1);
        memset(c->slots, 0, (size_t)cap * CEKV_SLOT);
        msync(map, CEKV_HDR + (size_t)cap*CEKV_SLOT, MS_SYNC);
    }
    c->tail = (uint64_t*)(h + 48);
    c->n_entries = (uint64_t*)(h + 56);
    c->stamp = (uint64_t*)(h + 64);
    return c;
}

void mt_cekv_close(mt_cekv *c){
    if(!c) return;
    msync(c->map, c->map_size, MS_SYNC);
    munmap(c->map, c->map_size);
    close(c->fd);
    pthread_mutex_destroy(&c->mtx);
    free(c);
}

static int slot_eq(const cslot *s, uint64_t hash, const int *ids, int n){
    if(s->state != 1 || s->hash != hash || (int)s->n_tok != n) return 0;
    return 1;
}

int mt_cekv_match(mt_cekv *c, const int *ids, int n, mt_kv_cache *dst){
    if(!c || !ids || !dst || n <= 0) return 0;
    uint64_t h = hash_ids(ids, n);
    pthread_mutex_lock(&c->mtx);
    uint64_t idx = h & (uint64_t)(c->capacity - 1);
    cslot *found = NULL;
    for(int probe = 0; probe < c->capacity; probe++){
        cslot *s = &c->slots[(idx + probe) & (uint64_t)(c->capacity - 1)];
        if(s->state == 0) break;
        if(slot_eq(s, h, ids, n)){ found = s; break; }
    }
    if(!found){ pthread_mutex_unlock(&c->mtx); return 0; }

    const unsigned char *base = (const unsigned char*)c->map + found->off;
    uint64_t rh = hdr_u64(base, 0);
    uint32_t rn = hdr_u32(base, 8);
    if(rh != h || (int)rn != n){
        found->state = 2; pthread_mutex_unlock(&c->mtx); return 0;
    }
    const int *rtok = (const int*)(base + 16);
    if(memcmp(rtok, ids, (size_t)n * sizeof(int)) != 0){
        pthread_mutex_unlock(&c->mtx); return 0;
    }
    const unsigned char *kv = base + 16 + (size_t)n * sizeof(int);
    for(int s = 0; s < c->n_slots; s++){
        memcpy((unsigned char*)dst->k + ((size_t)s*c->max_ctx)*c->rb,
               kv + (size_t)s * (size_t)n * c->rb, (size_t)n * c->rb);
        memcpy((unsigned char*)dst->v + ((size_t)s*c->max_ctx)*c->rb,
               kv + (size_t)c->n_slots * (size_t)n * c->rb + (size_t)s*(size_t)n*c->rb,
               (size_t)n * c->rb);
    }
    dst->n_used = n;
    found->stamp = ++(*c->stamp);
    pthread_mutex_unlock(&c->mtx);
    return n;
}

static cslot *slot_for_insert(mt_cekv *c, uint64_t h){
    uint64_t idx = h & (uint64_t)(c->capacity - 1);
    cslot *tomb = NULL;
    for(int probe = 0; probe < c->capacity; probe++){
        cslot *s = &c->slots[(idx + probe) & (uint64_t)(c->capacity - 1)];
        if(s->state == 0) return tomb ? tomb : s;
        if(s->state == 2 && !tomb) tomb = s;
    }
    return tomb;
}

static void evict_lru(mt_cekv *c){
    cslot *old = NULL;
    for(int i = 0; i < c->capacity; i++){
        cslot *s = &c->slots[i];
        if(s->state != 1) continue;
        if(!old || s->stamp < old->stamp) old = s;
    }
    if(old) old->state = 2;
}

void mt_cekv_insert(mt_cekv *c, const int *ids, int n, const mt_kv_cache *src){
    if(!c || !ids || !src || n <= 0) return;
    if(n > c->max_ctx) return;
    uint64_t h = hash_ids(ids, n);
    size_t need = 16 + (size_t)n * sizeof(int) + (size_t)c->n_slots * (size_t)n * c->rb * 2;
    pthread_mutex_lock(&c->mtx);
    if(*c->tail + need + 4096 > c->map_size){
        pthread_mutex_unlock(&c->mtx); return;
    }
    cslot *s = slot_for_insert(c, h);
    if(!s){ evict_lru(c); s = slot_for_insert(c, h); }
    if(!s){ pthread_mutex_unlock(&c->mtx); return; }
    if(s->state == 1){ s->stamp = ++(*c->stamp); pthread_mutex_unlock(&c->mtx); return; }

    uint64_t off = *c->tail;
    unsigned char *rec = (unsigned char*)c->map + off;
    put_u64(rec, 0, h);
    put_u32(rec, 8, (uint32_t)n);
    memcpy(rec + 16, ids, (size_t)n * sizeof(int));
    unsigned char *kv = rec + 16 + (size_t)n * sizeof(int);
    for(int i = 0; i < c->n_slots; i++){
        memcpy(kv + (size_t)i*(size_t)n*c->rb,
               (const unsigned char*)src->k + ((size_t)i*c->max_ctx)*c->rb,
               (size_t)n * c->rb);
        memcpy(kv + (size_t)c->n_slots*(size_t)n*c->rb + (size_t)i*(size_t)n*c->rb,
               (const unsigned char*)src->v + ((size_t)i*c->max_ctx)*c->rb,
               (size_t)n * c->rb);
    }

    *c->tail = off + need;
    s->hash = h; s->off = off; s->n_tok = (uint32_t)n;
    s->state = 1; s->stamp = ++(*c->stamp);
    (*c->n_entries)++;
    if(*c->n_entries > (uint64_t)c->capacity / 2) evict_lru(c);
    msync(c->map + off, need, MS_ASYNC);
    pthread_mutex_unlock(&c->mtx);
}
