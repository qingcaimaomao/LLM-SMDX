/* BPE */

#include "mt_bpe.h"
#include "mt_log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct { int left, right, rank; } bpe_merge;
typedef struct { char *key; int klen; int id; } bpe_hent;

#define BPE_HASH_MAX  (1 << 24)
#define BPE_TOKEN_MAX 1024

struct mt_bpe {
    int   n_vocab;
    char **vocab;
    int   *vlen;
    int    byte_map[324];
    bpe_merge *merges;
    int    n_merges;
     
    int   *merge_ht;
    int    merge_ht_cap;
     
    bpe_hent *htab;
    int    htab_cap;
};

static unsigned fnv1a(const void *p, int n){
    const unsigned char *s = p;
    unsigned h = 2166136261u;
    for(int i = 0; i < n; i++){ h ^= s[i]; h *= 16777619u; }
    return h;
}

static int byte_to_cp(int b){
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
        return b;
    if (b <= 32) return 256 + b;
    if (b <= 160) return 289 + (b - 127);
    return 323;
}
static int cp_to_byte(int cp){
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255))
        return cp;
    if (cp >= 256 && cp <= 288) return cp - 256;
    if (cp >= 289 && cp <= 322) return 127 + (cp - 289);
    if (cp == 323) return 173;
    return -1;
}

static int utf8_decode(const unsigned char *s, int *cp_out){
    int b = s[0];
    if (b < 0x80){ *cp_out=b; return 1; }
    if ((b>>5)==0x6){ if(!s[1])return -1; *cp_out=((b&0x1F)<<6)|(s[1]&0x3F); return 2; }
    if ((b>>4)==0xE){ if(!s[1]||!s[2])return -1;
                      *cp_out=((b&0xF)<<12)|((s[1]&0x3F)<<6)|(s[2]&0x3F); return 3; }
    if ((b>>3)==0x1E){ if(!s[1]||!s[2]||!s[3])return -1;
                       *cp_out=((b&0x7)<<18)|((s[1]&0x3F)<<12)|((s[2]&0x3F)<<6)|(s[3]&0x3F); return 4; }
    return -1;
}

static int token_to_bytes(const char *token, char *out, int cap){
    int n = 0, i = 0, len = (int)strlen(token);
    while(i < len){
        int cp;
        int used = utf8_decode((const unsigned char*)token + i, &cp);
        if(used < 0) return -1;
        int bv = cp_to_byte(cp);
        if(bv < 0) return -1;
        if(n >= cap-1) return -1;
        out[n++] = (char)bv;
        i += used;
    }
    out[n] = 0;
    return n;
}

static void ht_insert(mt_bpe *b, const char *key, int klen, int id){
    if(!b || !b->htab || b->htab_cap <= 0 || klen <= 0 || klen >= BPE_TOKEN_MAX) return;
    unsigned h = fnv1a(key, klen) % (unsigned)b->htab_cap;
    for(int probe = 0; probe < b->htab_cap; probe++){
        bpe_hent *e = &b->htab[(h + (unsigned)probe) % (unsigned)b->htab_cap];
        if(e->klen == 0){
            e->key  = malloc(klen);
            if(!e->key) return;
            memcpy(e->key, key, klen);
            e->klen = klen;
            e->id   = id;
            return;
        }
        if(e->klen == klen && memcmp(e->key, key, klen) == 0){
            if(e->id > id) e->id = id;   
            return;
        }
    }
}

static int ht_find(mt_bpe *b, const char *key, int klen){
    if(!b || !b->htab || b->htab_cap <= 0 || klen <= 0 || klen >= BPE_TOKEN_MAX) return -1;
    unsigned h = fnv1a(key, klen) % (unsigned)b->htab_cap;
    for(int probe = 0; probe < b->htab_cap; probe++){
        bpe_hent *e = &b->htab[(h + (unsigned)probe) % (unsigned)b->htab_cap];
        if(e->klen == 0) return -1;
        if(e->klen == klen && memcmp(e->key, key, klen) == 0) return e->id;
    }
    return -1;
}

static void build_merge_index(mt_bpe *b);

/* 梁文峰简直太牛逼了 */
/* deepseek的娘化形象是对的，I love Deepseek */

mt_bpe *mt_bpe_load(mt_gguf_file *f){
    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te) return NULL;
    int n_vocab = (int)te->dims[1];

    mt_gguf_kv *kv = mt_gguf_find_kv(f, "tokenizer.ggml.tokens");
    if(!kv || kv->type != MT_GGUF_TYPE_ARRAY) return NULL;
    mt_gguf_array *tarr = (mt_gguf_array*)kv->value;
    if(!tarr || tarr->count < (uint64_t)n_vocab) return NULL;
    void **items = (void**)tarr->items;

    if(n_vocab <= 0 || n_vocab > (1 << 24)) return NULL;
    if(!items) return NULL;
    mt_bpe *b = calloc(1, sizeof(*b));
    if(!b) return NULL;
    b->n_vocab = n_vocab;
    b->vocab = calloc((size_t)n_vocab, sizeof(char*));
    b->vlen  = calloc((size_t)n_vocab, sizeof(int));
    int hcap = 1;
    while(hcap < n_vocab * 2 && hcap < BPE_HASH_MAX) hcap <<= 1;
    if(hcap < n_vocab || hcap <= 0){
        free(b->vocab); free(b->vlen); free(b);
        return NULL;
    }
    b->htab  = calloc((size_t)hcap, sizeof(bpe_hent));
    b->htab_cap = hcap;
    if(!b->vocab || !b->vlen || !b->htab){
        MT_LOG("[BPE] alloc failed: vocab=%d\n", n_vocab);
        free(b->vocab); free(b->vlen); free(b->htab); free(b);
        return NULL;
    }

    for(int i = 0; i < n_vocab; i++){
        char *s = (char*)items[i];
        if(!s) s = "";
        b->vocab[i] = s;
        size_t vl = strlen(s);
        b->vlen[i]  = (vl > (size_t)INT_MAX) ? INT_MAX : (int)vl;
    }
    for(int i = 0; i < 324; i++) b->byte_map[i] = -1;

     
    for(int i = 0; i < n_vocab; i++){
        char buf[BPE_TOKEN_MAX];
        int n = token_to_bytes(b->vocab[i], buf, sizeof(buf));
        if(n > 0) ht_insert(b, buf, n, i);
    }
     
    for(int i = 0; i < n_vocab; i++){
        char buf[BPE_TOKEN_MAX];
        int n = token_to_bytes(b->vocab[i], buf, sizeof(buf));
        if(n != 1) continue;
        int cp = byte_to_cp((unsigned char)buf[0]);
        if(cp >= 0 && cp < 324 && b->byte_map[cp] < 0)
            b->byte_map[cp] = i;
    }

    mt_gguf_kv *mkv = mt_gguf_find_kv(f, "tokenizer.ggml.merges");
    if(mkv && mkv->type == MT_GGUF_TYPE_ARRAY){
        mt_gguf_array *marr = (mt_gguf_array*)mkv->value;
        if(marr){
            if(marr->count > (1u<<24)){
                MT_LOG("[BPE] too many merges: %llu\n", (unsigned long long)marr->count);
                mt_bpe_free(b);
                return NULL;
            }
            b->n_merges = (int)marr->count;
            if(b->n_merges > 0){
                b->merges = calloc((size_t)b->n_merges, sizeof(bpe_merge));
                if(!b->merges){
                    MT_LOG("[BPE] merge alloc failed: %d\n", b->n_merges);
                    mt_bpe_free(b);
                    return NULL;
                }
            }
            void **mitems = (void**)marr->items;
            if(!mitems && b->n_merges > 0){
                b->n_merges = 0;
                free(b->merges); b->merges = NULL;
                mt_bpe_free(b);
                return NULL;
            }
            int valid = 0;
            for(int i = 0; i < b->n_merges && mitems; i++){
                const char *mstr = (const char*)mitems[i];
                if(!mstr) continue;
                const char *sp = strchr(mstr, ' ');
                if(!sp) continue;
                int n1 = (int)(sp - mstr);
                int n2 = (int)strlen(sp+1);
                if(n1 <= 0 || n2 <= 0 || n1 >= 512 || n2 >= 512) continue;

                char a_bytes[BPE_TOKEN_MAX], b_bytes[BPE_TOKEN_MAX];
                char a_tok[512], b_tok[512];
                memcpy(a_tok, mstr, n1); a_tok[n1] = 0;
                memcpy(b_tok, sp+1, n2); b_tok[n2] = 0;

                int an = token_to_bytes(a_tok, a_bytes, sizeof(a_bytes));
                int bn = token_to_bytes(b_tok, b_bytes, sizeof(b_bytes));
                if(an <= 0 || bn <= 0) continue;

                int lid = ht_find(b, a_bytes, an);
                int rid = ht_find(b, b_bytes, bn);
                if(lid < 0 || rid < 0) continue;

                b->merges[valid].left  = lid;
                b->merges[valid].right = rid;
                b->merges[valid].rank  = i;   
                valid++;
            }
            b->n_merges = valid;
        }
    }

    build_merge_index(b);

     
     

    int _hused = 0;
    for(int _i = 0; _i < b->htab_cap; _i++) if(b->htab[_i].klen > 0) _hused++;
    MT_LOG("[BPE] vocab=%d merges=%d hash=%d/%d (%.1f%%)\n",
            b->n_vocab, b->n_merges, _hused, b->htab_cap,
            100.0 * _hused / (double)b->htab_cap);
    return b;
}

void mt_bpe_free(mt_bpe *b){
    if(!b) return;
    if(b->htab){
        for(int i = 0; i < b->htab_cap; i++)
            if(b->htab[i].klen > 0) free(b->htab[i].key);
        free(b->htab);
    }
    free(b->vocab); free(b->vlen);
    free(b->merges);
    free(b->merge_ht);
    free(b);
}
int mt_bpe_token_to_bytes(mt_bpe *b, int id, char *out, int cap){
    if(!b || id < 0 || id >= b->n_vocab) return -1;
    return token_to_bytes(b->vocab[id], out, cap);
}

int mt_bpe_vocab_size(mt_bpe *b){ return b ? b->n_vocab : 0; }

int mt_bpe_find_special(mt_bpe *b, const char *name){
    if(!b || !name) return -1;
    char bytes[BPE_TOKEN_MAX];
    int n = token_to_bytes(name, bytes, sizeof(bytes));
    if(n <= 0) return -1;
    int id = ht_find(b, bytes, n);
    if(id < 0 || id >= b->n_vocab) return -1;
    char check[BPE_TOKEN_MAX];
    int cn = token_to_bytes(b->vocab[id], check, sizeof(check));
    if(cn != n || memcmp(check, bytes, n) != 0){
        return -1;
    }
    return id;
}

static unsigned merge_hash(int l, int r){
     
    uint64_t k = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (unsigned)k;
}

static void build_merge_index(mt_bpe *b){
    b->merge_ht = NULL;
    b->merge_ht_cap = 0;
    if(b->n_merges <= 0) return;
    int cap = 1024;
    int target = (b->n_merges > (1 << 23)) ? (1 << 24) : b->n_merges * 2;
    while(cap < target && cap < (1 << 24)) cap <<= 1;
    int *ht = malloc((size_t)cap * sizeof(int));
    if(!ht) return;                     
    for(int i = 0; i < cap; i++) ht[i] = -1;
    for(int i = 0; i < b->n_merges; i++){
        unsigned h = merge_hash(b->merges[i].left, b->merges[i].right) & (unsigned)(cap - 1);
        for(int probe = 0; probe < cap; probe++){
            int slot = (int)((h + (unsigned)probe) & (unsigned)(cap - 1));
            int old = ht[slot];
            if(old < 0){ ht[slot] = i; break; }
            if(b->merges[old].left == b->merges[i].left &&
               b->merges[old].right == b->merges[i].right){
                 
                if(b->merges[i].rank < b->merges[old].rank) ht[slot] = i;
                break;
            }
        }
    }
    b->merge_ht = ht;
    b->merge_ht_cap = cap;
}

static int find_merge_rank(mt_bpe *b, int lid, int rid){
    if(b->merge_ht && b->merge_ht_cap > 0){
        unsigned h = merge_hash(lid, rid) & (unsigned)(b->merge_ht_cap - 1);
        for(int probe = 0; probe < b->merge_ht_cap; probe++){
            int slot = (int)((h + (unsigned)probe) & (unsigned)(b->merge_ht_cap - 1));
            int idx = b->merge_ht[slot];
            if(idx < 0) return -1;
            if(b->merges[idx].left == lid && b->merges[idx].right == rid)
                return b->merges[idx].rank;
        }
        return -1;
    }
     
    int best = -1;
    for(int i = 0; i < b->n_merges; i++){
        if(b->merges[i].left == lid && b->merges[i].right == rid){
            int r = b->merges[i].rank;
            if(best < 0 || r < best) best = r;
        }
    }
    return best;
}

static int find_merged_id(mt_bpe *b, int lid, int rid){
    char lb[BPE_TOKEN_MAX], rb[BPE_TOKEN_MAX];
    int ln = token_to_bytes(b->vocab[lid], lb, sizeof(lb));
    int rn = token_to_bytes(b->vocab[rid], rb, sizeof(rb));
    if(ln < 0 || rn < 0) return -1;
    if(ln + rn >= BPE_TOKEN_MAX) return -1;
    char whole[BPE_TOKEN_MAX * 2];
    memcpy(whole, lb, ln);
    memcpy(whole + ln, rb, rn);
    return ht_find(b, whole, ln + rn);
}

/* 青菜青菜青菜 */

int mt_bpe_encode(mt_bpe *b, const char *text, int *out, int cap){
    if(!b || !text) return 0;
    int nout = 0;
    /* 多吃方便面，方便多见面 */
    size_t nb = strlen(text);
    if(nb > (size_t)INT_MAX) return 0;
    int nbytes = (int)nb;
    int *ids = malloc((size_t)nbytes * sizeof(int));
    if(!ids) return 0;
    int n = 0;
    for(int i = 0; i < nbytes; i++){
        int cp = byte_to_cp(((const unsigned char*)text)[i]);
        int id = (cp >= 0 && cp < 324) ? b->byte_map[cp] : -1;
        if(id >= 0) ids[n++] = id;
    }
    if(b->n_merges > 0 && n > 1){
        int changed = 1;
        while(changed){
            changed = 0;
            int best_rank = -1, best_pos = -1;
            for(int i = 0; i + 1 < n; i++){
                int rk = find_merge_rank(b, ids[i], ids[i+1]);
                if(rk >= 0 && (best_rank < 0 || rk < best_rank)){
                    best_rank = rk; best_pos = i;
                }
            }
            if(best_pos >= 0){
                int merged = find_merged_id(b, ids[best_pos], ids[best_pos+1]);
                if(merged >= 0){
                    ids[best_pos] = merged;
                    memmove(&ids[best_pos+1], &ids[best_pos+2],
                            (size_t)(n - best_pos - 2) * sizeof(int));
                    n--;
                    changed = 1;
                }
            }
        }
    }
    for(int i = 0; i < n && nout < cap; i++) out[nout++] = ids[i];
    free(ids);
    return nout;
}

char *mt_bpe_decode(mt_bpe *b, const int *ids, int n){
    if(!b || n <= 0) return NULL;
    size_t cap = 256;
    char *out = malloc(cap);
    if(!out) return NULL;
    size_t len = 0;
    for(int i = 0; i < n; i++){
        int id = ids[i];
        if(id < 0 || id >= b->n_vocab) continue;
        char buf[BPE_TOKEN_MAX];
        int m = token_to_bytes(b->vocab[id], buf, sizeof(buf));
        if(m <= 0) continue;
        size_t need = len + (size_t)m + 1;
        if(need > (size_t)-1 / 2) { free(out); return NULL; }
        if(need > cap){
            size_t newcap = need * 2;
            char *tmp = realloc(out, newcap);
            if(!tmp){ free(out); return NULL; }
            out = tmp; cap = newcap;
        }
        memcpy(out + len, buf, m);
        len += m;
    }
    out[len] = 0;
    return out;
}
