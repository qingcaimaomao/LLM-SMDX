#include "mt_prefix.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef struct pnode {
    int tok;
    struct pnode **ch;
    int nch, cch;
    unsigned char *kv;
    struct pnode *parent;
    struct pnode *prev, *next;
} pnode;

struct mt_prefix {
    pnode *root;
    int max_nodes;
    int nodes;
    pnode *lru_head, *lru_tail;
    pthread_mutex_t mtx;
    int nslots;
    size_t rb;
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

static void lru_unlink(mt_prefix *p, pnode *n){
    if(n->prev) n->prev->next = n->next; else p->lru_head = n->next;
    if(n->next) n->next->prev = n->prev; else p->lru_tail = n->prev;
    n->prev = n->next = NULL;
}

static void lru_touch(mt_prefix *p, pnode *n){
    if(n == p->lru_head) return;
    lru_unlink(p, n);
    n->next = p->lru_head;
    if(p->lru_head) p->lru_head->prev = n;
    p->lru_head = n;
    if(!p->lru_tail) p->lru_tail = n;
}

static void node_save(pnode *nd, const mt_kv_cache *src, int pos, int nslots, size_t rb){
    unsigned char *d = nd->kv;
    for(int s = 0; s < nslots; s++){
        memcpy(d, (const unsigned char*)src->k + ((size_t)s*src->max_ctx + pos)*rb, rb);
        d += rb;
        memcpy(d, (const unsigned char*)src->v + ((size_t)s*src->max_ctx + pos)*rb, rb);
        d += rb;
    }
}

static void node_load(const pnode *nd, mt_kv_cache *dst, int pos, int nslots, size_t rb){
    const unsigned char *s = nd->kv;
    for(int i = 0; i < nslots; i++){
        memcpy((unsigned char*)dst->k + ((size_t)i*dst->max_ctx + pos)*rb, s, rb); s += rb;
        memcpy((unsigned char*)dst->v + ((size_t)i*dst->max_ctx + pos)*rb, s, rb); s += rb;
    }
}

static pnode *node_find(pnode *nd, int tok){
    for(int i = 0; i < nd->nch; i++) if(nd->ch[i]->tok == tok) return nd->ch[i];
    return NULL;
}

static void node_destroy(pnode *nd){
    free(nd->kv);
    free(nd->ch);
    free(nd);
}

mt_prefix *mt_prefix_new(int max_ctx, int max_nodes){
    (void)max_ctx;
    mt_prefix *p = (mt_prefix*)calloc(1, sizeof(*p));
    if(!p) return NULL;
    p->root = (pnode*)calloc(1, sizeof(pnode));
    if(!p->root){ free(p); return NULL; }
    p->max_nodes = max_nodes > 0 ? max_nodes : 4096;
    pthread_mutex_init(&p->mtx, NULL);
    return p;
}

static void node_free_tree(pnode *n){
    for(int i = 0; i < n->nch; i++) node_free_tree(n->ch[i]);
    node_destroy(n);
}

void mt_prefix_free(mt_prefix *p){
    if(!p) return;
    node_free_tree(p->root);
    pthread_mutex_destroy(&p->mtx);
    free(p);
}

int mt_prefix_match(mt_prefix *p, const int *ids, int n, mt_kv_cache *dst){
    if(!p || !ids || !dst || n <= 0) return 0;
    int nslots = dst->n_slots;
    size_t rb = rb_of(dst->kv_dim, dst->kv_type);
    if(nslots <= 0 || rb == 0) return 0;
    pthread_mutex_lock(&p->mtx);
    if(p->nslots == 0){ p->nslots = nslots; p->rb = rb; }
    if(p->nslots != nslots || p->rb != rb){ pthread_mutex_unlock(&p->mtx); return 0; }
    pnode *nd = p->root;
    int common = 0;
    for(int i = 0; i < n; i++){
        pnode *ch = node_find(nd, ids[i]);
        if(!ch) break;
        node_load(ch, dst, i, nslots, rb);
        nd = ch;
        lru_touch(p, nd);
        common++;
    }
    pthread_mutex_unlock(&p->mtx);
    if(common > 0) dst->n_used = common;
    return common;
}

void mt_prefix_insert(mt_prefix *p, const int *ids, int n, const mt_kv_cache *src){
    if(!p || !ids || !src || n <= 0) return;
    int nslots = src->n_slots;
    size_t rb = rb_of(src->kv_dim, src->kv_type);
    if(nslots <= 0 || rb == 0) return;
    pthread_mutex_lock(&p->mtx);
    if(p->nslots == 0){ p->nslots = nslots; p->rb = rb; }
    if(p->nslots != nslots || p->rb != rb){ pthread_mutex_unlock(&p->mtx); return; }
    pnode *nd = p->root;
    for(int i = 0; i < n; i++){
        pnode *ch = node_find(nd, ids[i]);
        if(!ch){
            ch = (pnode*)calloc(1, sizeof(pnode));
            if(!ch) break;
            ch->tok = ids[i];
            ch->parent = nd;
            ch->kv = (unsigned char*)malloc((size_t)nslots * 2 * rb);
            if(!ch->kv){ node_destroy(ch); break; }
            if(nd->nch == nd->cch){
                int nc = nd->cch ? nd->cch * 2 : 4;
                pnode **t = (pnode**)realloc(nd->ch, (size_t)nc * sizeof(pnode*));
                if(!t){ node_destroy(ch); break; }
                nd->ch = t; nd->cch = nc;
            }
            nd->ch[nd->nch++] = ch;
            p->nodes++;
        }
        node_save(ch, src, i, nslots, rb);
        lru_touch(p, ch);
        nd = ch;
    }
    while(p->nodes > p->max_nodes){
        pnode *v = p->lru_tail;
        while(v && v->nch > 0) v = v->prev;
        if(!v) break;
        lru_unlink(p, v);
        pnode *pa = v->parent;
        if(pa){
            for(int i = 0; i < pa->nch; i++){
                if(pa->ch[i] == v){
                    memmove(&pa->ch[i], &pa->ch[i+1], (size_t)(pa->nch - i - 1) * sizeof(pnode*));
                    pa->nch--;
                    break;
                }
            }
        }
        node_destroy(v);
        p->nodes--;
    }
    pthread_mutex_unlock(&p->mtx);
}
