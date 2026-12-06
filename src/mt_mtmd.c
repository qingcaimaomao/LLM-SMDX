#include "mt_mtmd.h"
#include "mt_dx.h"
#include "mt_zip.h"
#include "mt_quant.h"
#include "mt_log.h"

#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* 图灵在诅咒你！ */
static int mt_src_bits(uint32_t t){
    switch(t){
        case MT_GGML_TYPE_Q4_0: case MT_GGML_TYPE_Q4_1: return 4;
        case MT_GGML_TYPE_Q5_0: case MT_GGML_TYPE_Q5_1: return 5;
        case MT_GGML_TYPE_Q8_0: case MT_GGML_TYPE_Q8_1: return 8;
        case MT_GGML_TYPE_Q2_K: return 2;
        case MT_GGML_TYPE_Q3_K: return 3;
        case MT_GGML_TYPE_Q4_K: return 4;
        case MT_GGML_TYPE_Q5_K: return 5;
        case MT_GGML_TYPE_Q6_K: return 6;
        case MT_GGML_TYPE_Q8_K: return 8;
        case MT_GGML_TYPE_F16: case MT_GGML_TYPE_BF16: return 16;
        case MT_GGML_TYPE_F32: return 32;
        default: return 0;
    }
}
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>

 
static void w32(uint8_t *p, uint32_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }
static uint32_t r32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static void w64(uint8_t *p, uint64_t v){ w32(p,(uint32_t)v); w32(p+4,(uint32_t)(v>>32)); }
static uint64_t r64(const uint8_t *p){ return (uint64_t)r32(p)|((uint64_t)r32(p+4)<<32); }

long mt_mtml_nbytes(uint32_t type, uint32_t ndim, const uint32_t ne[4]){
    int blk = mt_type_blck(type);
    int tsz = mt_type_size(type);
    if(blk <= 0 || tsz <= 0 || ndim == 0 || ndim > 4) return -1;
    if(ne[0] == 0 || (uint32_t)blk > ne[0] || (ne[0] % (uint32_t)blk) != 0) return -1;
    uint64_t total = (uint64_t)ne[0] / (uint64_t)blk;
    for(uint32_t d = 1; d < ndim; d++){
        if(ne[d] == 0) return -1;
        if(total > UINT64_MAX / (uint64_t)ne[d]) return -1;
        total *= ne[d];
    }
    if(total > UINT64_MAX / (uint64_t)tsz) return -1;
    uint64_t bytes = total * (uint64_t)tsz;
    if(bytes > (uint64_t)LONG_MAX) return -1;
    return (long)bytes;
}

 

 
static int kv_str_array(mt_gguf_file *f, const char *key, const char ***out, uint64_t *n){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv || kv->type != MT_GGUF_TYPE_ARRAY || !kv->value){ *out = NULL; *n = 0; return -1; }
    mt_gguf_array *a = (mt_gguf_array*)kv->value;
    if(a->type != MT_GGUF_TYPE_STRING){ *out = NULL; *n = 0; return -1; }
    *out = (const char**)a->items; *n = a->count;
    return 0;
}

static int kv_u32(mt_gguf_file *f, const char *key, uint32_t *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv) return -1;
    if(kv->type == MT_GGUF_TYPE_UINT32){ *out = (uint32_t)*(uint32_t*)kv->value; return 0; }
    if(kv->type == MT_GGUF_TYPE_INT32) { *out = (uint32_t)*(int32_t*)kv->value;  return 0; }
    return -1;
}
static int kv_f32(mt_gguf_file *f, const char *key, float *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv || kv->type != MT_GGUF_TYPE_FLOAT32) return -1;
    *out = *(float*)kv->value; return 0;
}

 
static uint8_t *build_mtmk(mt_gguf_file *f, size_t *out_len){
    const char **toks = NULL, **merges = NULL;
    uint64_t nt = 0, nm = 0;
    kv_str_array(f, "tokenizer.ggml.tokens", &toks, &nt);
    kv_str_array(f, "tokenizer.ggml.merges", &merges, &nm);

     
    if(nt > UINT32_MAX || nm > UINT32_MAX) return NULL;
    size_t cap = 64;
    for(uint64_t i = 0; i < nt; i++){
        size_t L = toks[i] ? strlen(toks[i]) : 0;
        if(L > SIZE_MAX - cap - 4) return NULL;
        cap += 4 + L;
    }
    for(uint64_t i = 0; i < nm; i++){
        size_t L = merges[i] ? strlen(merges[i]) : 0;
        if(L > SIZE_MAX - cap - 4) return NULL;
        cap += 4 + L;
    }
    if(cap > SIZE_MAX - 64) return NULL;
    cap += 64;

    uint8_t *b = (uint8_t*)malloc(cap);
    if(!b) return NULL;
    memset(b, 0, 40);
    memcpy(b, "MTMK", 4);
    w32(b + 4, MTMD_VERSION);
    w32(b + 8, (uint32_t)nt);
    w32(b + 12, (uint32_t)nm);
     
    const char *sp[6] = {"tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id",
                         "tokenizer.ggml.unknown_token_id","tokenizer.ggml.padding_token_id",
                         "tokenizer.ggml.add_bos_token","tokenizer.ggml.eos_token_id"};
    for(int i = 0; i < 4; i++){
        uint32_t v = 0xFFFFFFFFu;
        kv_u32(f, sp[i], &v);
        w32(b + 16 + i*4, v);
    }
    w32(b + 32, 0); w32(b + 36, 0);

    size_t p = 40;
    for(uint64_t i = 0; i < nt; i++){
        const char *s = toks[i] ? toks[i] : "";
        size_t L = strlen(s);
        if(p + 4 + L > cap) break;
        w32(b + p, (uint32_t)L); p += 4;
        memcpy(b + p, s, L); p += L;
    }
    for(uint64_t i = 0; i < nm; i++){
        const char *s = merges[i] ? merges[i] : "";
        size_t L = strlen(s);
        if(p + 4 + L > cap) break;
        w32(b + p, (uint32_t)L); p += 4;
        memcpy(b + p, s, L); p += L;
    }
    *out_len = p;
    return b;
}

 

static int is_visual_name(const char *nm){
    return (strncmp(nm, "mmproj.", 7) == 0) ||
           (strncmp(nm, "vision.", 7) == 0) ||
           (strncmp(nm, "visual.", 7) == 0);
}

static uint8_t *build_mtmv(mt_gguf_file *f, size_t *out_len){
     

    int nv = 0;
    for(int i = 0; i < (int)f->tensor_count; i++)
        if(is_visual_name(f->tensors[i].name)) nv++;

    size_t len = 16 + (nv ? (32 + 4 + (size_t)nv * 4) : 0);
    uint8_t *b = (uint8_t*)calloc(1, len ? len : 16);
    if(!b) return NULL;
    memcpy(b, "MTMV", 4);
    w32(b + 4, MTMD_VERSION);
    w32(b + 8, nv ? 1u : 0u);             
    w32(b + 12, 0);                       
    if(nv){
        uint8_t *p = b + 16;
        snprintf((char*)p, 32, "%s", "vision");
        w32(p + 32, (uint32_t)nv);
        uint32_t *idx = (uint32_t*)(p + 36);
        int k = 0;
        for(int i = 0; i < (int)f->tensor_count; i++)
            if(is_visual_name(f->tensors[i].name)) idx[k++] = (uint32_t)i;
    }
    *out_len = len;
    return b;
}

 
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    int    err;
} mt_json_buf;

static int mjb_reserve(mt_json_buf *b, size_t extra){
    if(b->err) return -1;
    if(extra > SIZE_MAX - b->len - 1){ b->err = 1; return -1; }
    size_t need = b->len + extra + 1;
    if(need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while(cap < need){
        if(cap > SIZE_MAX / 2){ cap = need; break; }
        cap *= 2;
    }
    char *p = (char*)realloc(b->data, cap);
    if(!p){ b->err = 1; return -1; }
    b->data = p;
    b->cap = cap;
    return 0;
}

static int mjb_putc(mt_json_buf *b, char c){
    if(mjb_reserve(b, 1) != 0) return -1;
    b->data[b->len++] = c;
    b->data[b->len] = 0;
    return 0;
}

static int mjb_puts(mt_json_buf *b, const char *s){
    size_t n = strlen(s);
    if(mjb_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = 0;
    return 0;
}

static int mjb_printf(mt_json_buf *b, const char *fmt, ...){
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if(n < 0){ va_end(ap2); b->err = 1; return -1; }
    if(mjb_reserve(b, (size_t)n) != 0){ va_end(ap2); return -1; }
    int wrote = vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    if(wrote != n){ b->err = 1; return -1; }
    b->len += (size_t)n;
    return 0;
}

static int mjb_json_string(mt_json_buf *b, const char *s){
    if(!s) s = "";
    if(mjb_putc(b, '"') != 0) return -1;
    for(const unsigned char *p = (const unsigned char*)s; *p; p++){
        switch(*p){
            case '"':  if(mjb_puts(b, "\\\"") != 0) return -1; break;
            case '\\': if(mjb_puts(b, "\\\\") != 0) return -1; break;
            case '\b': if(mjb_puts(b, "\\b") != 0) return -1; break;
            case '\f': if(mjb_puts(b, "\\f") != 0) return -1; break;
            case '\n': if(mjb_puts(b, "\\n") != 0) return -1; break;
            case '\r': if(mjb_puts(b, "\\r") != 0) return -1; break;
            case '\t': if(mjb_puts(b, "\\t") != 0) return -1; break;
            default:
                if(*p < 0x20){
                    char tmp[8];
                    snprintf(tmp, sizeof tmp, "\\u%04x", (unsigned)*p);
                    if(mjb_puts(b, tmp) != 0) return -1;
                } else {
                    if(mjb_putc(b, (char)*p) != 0) return -1;
                }
                break;
        }
    }
    return mjb_putc(b, '"');
}

static char *build_config_json(mt_gguf_file *f, size_t *out_len){
    const char *arch = "unknown";
    mt_gguf_kv *ka = mt_gguf_find_kv(f, "general.architecture");
    if(ka && ka->type == MT_GGUF_TYPE_STRING) arch = (const char*)ka->value;
    const char *name_c = "";
    mt_gguf_kv *kn = mt_gguf_find_kv(f, "general.name");
    if(kn && kn->type == MT_GGUF_TYPE_STRING) name_c = (const char*)kn->value;

    mt_json_buf b = {0};
    char key[128]; uint32_t v = 0;
    float fv = 0;
    const char **toks = NULL; uint64_t nt = 0;

    if(mjb_puts(&b, "{\n  \"format\": \"mtmd\",\n  \"format_version\": ") != 0 ||
       mjb_printf(&b, "%d", MTMD_VERSION) != 0 ||
       mjb_puts(&b, ",\n  \"arch\": ") != 0 || mjb_json_string(&b, arch) != 0 ||
       mjb_puts(&b, ",\n  \"name\": ") != 0 || mjb_json_string(&b, name_c) != 0 ||
       mjb_puts(&b, ",\n") != 0) goto fail;

    #define PUT_U(suffix, disp) \
        do{ \
            snprintf(key,sizeof key,"%s.%s",arch,suffix); \
            if(mjb_printf(&b, "  \"%s\": ", disp) != 0) goto fail; \
            if(kv_u32(f,key,&v)==0){ if(mjb_printf(&b, "%u", v) != 0) goto fail; } \
            else { if(mjb_puts(&b, "null") != 0) goto fail; } \
            if(mjb_puts(&b, ",\n") != 0) goto fail; \
        }while(0);
    PUT_U("block_count", "n_layers")
    PUT_U("embedding_length", "n_embd")
    PUT_U("attention.head_count", "n_heads")
    PUT_U("attention.head_count_kv", "n_kv_heads")
    PUT_U("feed_forward_length", "n_ff")
    #undef PUT_U

    snprintf(key,sizeof key,"%s.attention.layer_norm_rms_epsilon",arch);
    if(kv_f32(f,key,&fv)==0){
        if(mjb_printf(&b, "  \"rms_eps\": %.8g,\n", fv) != 0) goto fail;
    }
    snprintf(key,sizeof key,"%s.rope.freq_base",arch);
    if(kv_f32(f,key,&fv)==0){
        if(mjb_printf(&b, "  \"rope_theta\": %.8g,\n", fv) != 0) goto fail;
    }
    kv_str_array(f, "tokenizer.ggml.tokens", &toks, &nt);
    if(mjb_printf(&b, "  \"vocab_size\": %llu\n}\n", (unsigned long long)nt) != 0) goto fail;
    if(b.err) goto fail;
    *out_len = b.len;
    return b.data;

fail:
    free(b.data);
    return NULL;
}

static char *build_mtmd_json(mt_gguf_file *f, const char *src, size_t *out_len,
                             long wbytes, int ntensors){
    mt_json_buf b = {0};
    if(mjb_puts(&b, "{\n  \"format\": \"mtmd\",\n  \"version\": ") != 0 ||
       mjb_printf(&b, "%d", MTMD_VERSION) != 0 ||
       mjb_puts(&b, ",\n  \"container\": \"zip (stored)\",\n  \"source\": ") != 0 ||
       mjb_json_string(&b, src) != 0 ||
       mjb_puts(&b, ",\n  \"quant\": \"k-quant / gguf\",\n  \"tensors\": ") != 0 ||
       mjb_printf(&b, "%d", ntensors) != 0 ||
       mjb_puts(&b, ",\n  \"weight_bytes\": ") != 0 ||
       mjb_printf(&b, "%ld", wbytes) != 0 ||
       mjb_puts(&b, ",\n  \"members\": [\n    \"config.json\",\n    \"model.mtml\",\n"
                    "    \"visuals.mtmv\",\n    \"vocab.mtmk\",\n    \"meta.mtb\"\n  ],\n"
                    "  \"notes\": \"block layout follows GGUF quant types; see meta.mtb\",\n"
                    "  \"created\": \"llm-smdx-mtmd\"\n}\n") != 0) goto fail;
    if(b.err) goto fail;
    *out_len = b.len;
    (void)f;
    return b.data;

fail:
    free(b.data);
    return NULL;
}

/* 我觉得.mtmd格式是最烂的东西 */
/* 这下好了，又多了个什么dx量化格式 */

int mt_mtmd_pack(const char *gguf_path, const char *out_path, int dxa, int dxb, int verbose){
    mt_gguf_file *f = mt_gguf_open(gguf_path, 1);
    if(!f){ mt_log_emit("[mtmd] cannot open %s\n", gguf_path); return -1; }

    mt_log_emit("[mtmd] source: %s (%llu MB, %llu tensors)\n",
            gguf_path, (unsigned long long)(f->file_size / 1048576),
            (unsigned long long)f->tensor_count);

     
    if(f->tensor_count == 0 || f->tensor_count > (uint64_t)INT_MAX){
        mt_log_emit("[mtmd] invalid tensor count\n");
        mt_gguf_close(f); return -1;
    }
    int n = (int)f->tensor_count;
    mtml_entry *ent = (mtml_entry*)calloc((size_t)n, sizeof(mtml_entry));
    uint8_t **qbuf = (uint8_t**)calloc((size_t)n, sizeof(uint8_t*));
    if(!ent || !qbuf){ free(ent); free(qbuf); mt_gguf_close(f); return -1; }
    long total = 0;
    static int no_downgrade = -1;
    if(no_downgrade < 0){
        const char *e = getenv("MT_DX_NO_DOWNGRADE");
        no_downgrade = (e && atoi(e) > 0) ? 1 : 0;
    }
    /* 咯咯咯，咯咯哒，咯咯哒！
       滚开你这只死鸡 */
    for(int i = 0; i < n; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        const char *tn = ti->name ? ti->name : "";
        if(strlen(tn) >= sizeof(ent[i].name)){
            mt_log_emit("[mtmd] tensor name too long: %.32s...\n", tn);
            free(ent); mt_gguf_close(f); return -1;
        }
        snprintf(ent[i].name, sizeof(ent[i].name), "%s", tn);
        if(ti->n_dims == 0 || ti->n_dims > 4){
            mt_log_emit("[mtmd] bad tensor dims: %s\n", tn);
            free(ent); mt_gguf_close(f); return -1;
        }
        for(int d = 0; d < 4; d++){
            uint64_t dim = (d < (int)ti->n_dims) ? ti->dims[d] : 1;
            if(dim == 0 || dim > UINT32_MAX){
                mt_log_emit("[mtmd] tensor dim out of range: %s\n", tn);
                free(ent); mt_gguf_close(f); return -1;
            }
            ent[i].ne[d] = (uint32_t)dim;
        }
        ent[i].type = ti->type;
        ent[i].ndim = ti->n_dims;
        long nb = mt_mtml_nbytes(ti->type, ti->n_dims, ent[i].ne);
        if(nb <= 0){
            mt_log_emit("[mtmd] unsupported tensor type %u for %s\n", ti->type, ti->name);
            free(ent); mt_gguf_close(f); return -1;
        }
        if(nb > LONG_MAX - total){
            mt_log_emit("[mtmd] tensor total too large\n");
            free(ent); mt_gguf_close(f); return -1;
        }
        ent[i].nbytes = (uint64_t)nb;
        ent[i].offset = (uint64_t)total;
        total += nb;
        if(dxa >= 1 && dxa <= 16 && dxb >= 1 && dxb <= 16 &&
           ti->n_dims == 2 && ent[i].ne[0] % MT_DX_BLK == 0){
            int wa = dxa, wb = dxb;
            if(dxa == 4 && dxb == 2 &&
               (strstr(tn, "token_embd") || strstr(tn, "output.weight") ||
                strstr(tn, "attn_v") || strstr(tn, "ffn_down"))){ wa = 4; wb = 4; }
            if(no_downgrade){
                int sbits = mt_src_bits(ti->type);
                int dbits = wa > wb ? wa : wb;
                if(sbits > dbits) continue;
            }
            uint32_t dxt = mt_dx_make(wa, wb);
            long dnb = mt_mtml_nbytes(dxt, 2, ent[i].ne);
            if(dnb > 0){
                uint64_t dbase = f->data_section_offset;
                if(ti->offset <= f->file_size - dbase &&
                   (uint64_t)dnb <= f->file_size - dbase - ti->offset){
                    uint8_t *qb = mt_dx_quantize_tensor(f->data_base + ti->offset, ti->type,
                                                        (int)ent[i].ne[1], (int)ent[i].ne[0],
                                                        wa, wb);
                    if(qb){
                        qbuf[i] = qb;
                        ent[i].type = dxt;
                        ent[i].nbytes = (uint64_t)dnb;
                        total = total - nb + dnb;
                        nb = dnb;
                    }
                }
            }
        }
    }

     
    size_t mk_len = 0, mv_len = 0, cfg_len = 0, meta_len = 0, mj_len = 0;
    uint8_t *mk  = build_mtmk(f, &mk_len);
    uint8_t *mv  = build_mtmv(f, &mv_len);
    char    *cfg = build_config_json(f, &cfg_len);
    char    *mj  = build_mtmd_json(f, gguf_path, &mj_len, total, n);
    if(f->data_section_offset == 0 || f->data_section_offset > (uint64_t)SIZE_MAX ||
       !f->map_base || f->data_section_offset > f->file_size){
        free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    uint8_t *meta = (uint8_t*)malloc((size_t)f->data_section_offset);
    if(!mv || !cfg || !mj || !meta){
        free(mk); free(mv); free(cfg); free(mj); free(meta); free(ent); mt_gguf_close(f); return -1;
    }
    memcpy(meta, f->map_base, (size_t)f->data_section_offset);
    meta_len = (size_t)f->data_section_offset;

     
    size_t hdr_len = MTML_DATA_ALIGN;
    if((size_t)n > (SIZE_MAX - 4096 - 64) / MTML_DIR_ENTRY){
        mt_log_emit("[mtmd] directory too large\n");
        free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    size_t dir_bytes = (size_t)n * MTML_DIR_ENTRY;
    if(hdr_len < 64 + dir_bytes) hdr_len = 64 + dir_bytes + 4096;
    uint8_t *mtml = (uint8_t*)calloc(1, hdr_len);
    if(!mtml){ fprintf(stderr,"[mtmd] oom\n"); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1; }
    memcpy(mtml, "MTML", 4);
    w32(mtml + 4, MTMD_VERSION);
    w32(mtml + 8, (uint32_t)n);
    w32(mtml + 12, 1);                    
    w64(mtml + 16, 64);                   
    w64(mtml + 24, (uint64_t)hdr_len);    
    for(int i = 0; i < n; i++){
        uint8_t *e = mtml + 64 + (size_t)i * MTML_DIR_ENTRY;
        memset(e, 0, MTML_DIR_ENTRY);
        memcpy(e, ent[i].name, 63);           
        w32(e + 64, ent[i].type);
        w32(e + 68, ent[i].ndim);
        for(int d = 0; d < 4; d++) w32(e + 72 + d*4, ent[i].ne[d]);
        w64(e + 88, ent[i].offset);
        w64(e + 96, ent[i].nbytes);
    }

     
    mt_zip_writer *z = mt_zip_begin(out_path);
    if(!z){ fprintf(stderr,"[mtmd] cannot create %s\n", out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1; }

     
    if(mt_zip_add(z, "mtmd.json", mj, mj_len) != 0 ||
       mt_zip_add(z, "config.json", cfg, cfg_len) != 0 ||
       mt_zip_add(z, "vocab.mtmk", mk, mk_len) != 0 ||
       mt_zip_add(z, "visuals.mtmv", mv, mv_len) != 0 ||
       mt_zip_add(z, "meta.mtb", meta, meta_len) != 0){
        mt_log_emit("[mtmd] zip member write fail\n");
        mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }

     

    /* stream local header: 30 + name + 20-byte ZIP64 extra field */
    uint64_t mtml_start = mt_zip_tell(z) + 30 + strlen("model.mtml") + 20;
    uint64_t my_data_off = (uint64_t)hdr_len;
    while(((mtml_start + my_data_off) % 32) != 0) my_data_off++;
    w64(mtml + 24, my_data_off);
    if(my_data_off != (uint64_t)hdr_len){
         
        size_t nh = (size_t)my_data_off;
        uint8_t *nm2 = (uint8_t*)calloc(1, nh);
        if(!nm2){ mt_log_emit("[mtmd] header realloc fail\n"); mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1; }
        memcpy(nm2, mtml, (size_t)hdr_len);
        free(mtml); mtml = nm2; hdr_len = nh;
        w64(mtml + 24, my_data_off);
    }

     

    if(mt_zip_stream_begin(z, "model.mtml", (uint64_t)hdr_len + (uint64_t)total) != 0){
        mt_log_emit("[mtmd] stream begin fail\n");
        mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    if(mt_zip_stream_write(z, mtml, hdr_len) != 0){
        mt_log_emit("[mtmd] stream header write fail\n");
        mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    for(int i = 0; i < n; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        uint64_t dbase = f->data_section_offset;
        if(dbase > f->file_size ||
           ti->offset > f->file_size - dbase ||
           ent[i].nbytes > f->file_size - dbase - ti->offset){
            mt_log_emit("[mtmd] tensor out of range: %s\n", ti->name);
            mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
        }
        const uint8_t *src = qbuf[i] ? qbuf[i] : (f->data_base + ti->offset);
        if(mt_zip_stream_write(z, src, (size_t)ent[i].nbytes) != 0){
            mt_log_emit("[mtmd] tensor copy fail: %s\n", ti->name);
            mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
        }
    }
    if(mt_zip_stream_end(z) != 0){
        mt_log_emit("[mtmd] stream end fail\n");
        mt_zip_discard(z); remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    if(mt_zip_end(z) != 0){
        mt_log_emit("[mtmd] zip end fail\n");
        remove(out_path); free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }

    struct stat st; stat(out_path, &st);
    mt_log_emit("[mtmd] wrote %s (%.1f MB)\n",
            out_path, (double)st.st_size / 1048576.0);
    if(verbose){
        mt_log_emit("[mtmd] %d tensors, data %.1f MB, header %zu B, members 6\n",
                n, (double)total / 1048576.0, hdr_len);
    }

    if(qbuf){
        for(int i = 0; i < n; i++) free(qbuf[i]);
        free(qbuf);
    }
    free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent);
    mt_gguf_close(f);
    return 0;
}

 

static int try_layout(const uint8_t *ml, uint32_t n, int ent, int nl){
    int top = (int)(n < 6 ? n : 6);
    for(int i = 0; i < top; i++){
        const uint8_t *e = ml + 64 + (size_t)i * ent;
        int seen_nul = 0;
        for(int k = 0; k < nl; k++){
            uint8_t c = e[k];
            if(c == 0){ seen_nul = 1; break; }
            if(c < 32 || c > 126) return 0;
        }
        if(!seen_nul) return 0;
        uint32_t ty = r32(e + nl);
        uint32_t nd = r32(e + nl + 4);
        if(ty > 41 && !mt_dx_is(ty)) return 0;
        if(nd < 1 || nd > 4) return 0;
    }
    return 1;
}

 

int mt_mtml_layout(const uint8_t *ml, uint32_t n, int *nmlen, int *f_type, int *f_ndim, int *f_ne, int *f_off){
    if(try_layout(ml, n, 104, 64)){
        if(nmlen) *nmlen=64;
        if(f_type) *f_type=64;
        if(f_ndim) *f_ndim=68;
        if(f_ne) *f_ne=72;
        if(f_off) *f_off=88;
        return 104;
    }
    if(try_layout(ml, n, 72, 32)){
        if(nmlen) *nmlen=32;
        if(f_type) *f_type=32;
        if(f_ndim) *f_ndim=36;
        if(f_ne) *f_ne=40;
        if(f_off) *f_off=56;
        return 72;
    }
    if(nmlen) *nmlen=64;
    if(f_type) *f_type=64;
    if(f_ndim) *f_ndim=68;
    if(f_ne) *f_ne=72;
    if(f_off) *f_off=88;
    return 104;
}

mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap){
    mt_zip *z = mt_zip_open(path);
    if(!z){ mt_log_emit("[mtmd] not a zip: %s\n", path); return NULL; }

    const mt_zip_entry *e_meta = mt_zip_find(z, "meta.mtb");
    const mt_zip_entry *e_ml   = mt_zip_find(z, "model.mtml");
    if(!e_meta || !e_ml){
        mt_log_emit("[mtmd] missing meta.mtb or model.mtml\n");
        mt_zip_close(z); return NULL;
    }

     
    size_t meta_len = 0;
    uint8_t *meta = mt_zip_read(z, e_meta, &meta_len);
    if(!meta){ mt_zip_close(z); return NULL; }

    mt_gguf_file *f = (mt_gguf_file*)calloc(1, sizeof(*f));
    if(!f){ free(meta); mt_zip_close(z); return NULL; }
    f->fd = -1;
    if(mt_gguf_parse_header(meta, (uint64_t)meta_len, f) != 0){
        mt_log_emit("[mtmd] meta.mtb parse failed\n");
        free(meta); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
     

    f->meta_buf = meta;

     
    int fd = open(path, O_RDONLY);
    if(fd < 0){ mt_gguf_close(f); mt_zip_close(z); return NULL; }
    struct stat st;
    if(fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX){
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    uint64_t fsz = (uint64_t)st.st_size;
    uint8_t *base = NULL; int mm_ok = 0;
    if(prefer_mmap){
        void *m = mmap(NULL, fsz, PROT_READ, MAP_SHARED, fd, 0);
        if(m != MAP_FAILED){ base = (uint8_t*)m; mm_ok = 1;
            madvise(m, fsz, MADV_SEQUENTIAL); }
    }
    if(!base){
        base = (uint8_t*)malloc(fsz);
        if(!base){ close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL; }
        if(pread(fd, base, fsz, 0) != (ssize_t)fsz){ free(base); close(fd); mt_gguf_close(f); return NULL; }
    }

     
    uint64_t ml_abs = e_ml->data_off;          
    uint64_t ml_len = e_ml->csize;
    if(ml_abs > fsz || ml_len < 64 || ml_len > fsz - ml_abs){
        mt_log_emit("[mtmd] model.mtml out of range\n");
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    const uint8_t *ml = base + ml_abs;
    if(memcmp(ml, "MTML", 4) != 0){
        mt_log_emit("[mtmd] model.mtml magic mismatch\n");
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    uint32_t n    = r32(ml + 8);
    uint64_t doff = r64(ml + 24);
    if(n > (uint32_t)((ml_len - 64) / 72) || doff > ml_len){
        mt_log_emit("[mtmd] model.mtml directory out of range (n=%u, doff=%llu)\n",
                    n, (unsigned long long)doff);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }

     

    int ent, nmlen, f_type, f_ndim, f_ne, f_off;
    int probe_n = (int)(n < 6u ? n : 6u);
    int can104 = ((uint64_t)(64 + probe_n * 104) <= ml_len);
    int can72  = ((uint64_t)(64 + probe_n * 72) <= ml_len);
    if(can72 && try_layout(ml, n, 72, 32)){
        ent = 72; nmlen = 32; f_type = 32; f_ndim = 36; f_ne = 40; f_off = 56;
    } else if(can104 && try_layout(ml, n, MTML_DIR_ENTRY, 64)){
        ent = MTML_DIR_ENTRY; nmlen = 64; f_type = 64; f_ndim = 68; f_ne = 72; f_off = 88;
    } else {
        ent = MTML_DIR_ENTRY; nmlen = 64; f_type = 64; f_ndim = 68; f_ne = 72; f_off = 88;
        mt_log_emit("[mtmd] WARN: could not verify tensor dir layout, assuming %d bytes\n", ent);
    }
    if(g_mt_verbose)
        mt_log_emit("[mtmd] dir entry = %d bytes (n=%u, doff=%llu)\n", ent, n, (unsigned long long)doff);
    if(doff < 64 + (uint64_t)n * (uint64_t)ent ||
       ml_abs > fsz || doff > fsz - ml_abs){
        mt_log_emit("[mtmd] model.mtml data offset out of range (doff=%llu, n=%u, ent=%d)\n",
                    (unsigned long long)doff, n, ent);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    if((uint64_t)n * (uint64_t)ent + 64 > ml_len){
        mt_log_emit("[mtmd] tensor dir overruns model.mtml (n=%u, ent=%d)\n", n, ent);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }

     
    mt_gguf_tensor_info *ti = (mt_gguf_tensor_info*)calloc(n ? n : 1, sizeof(*ti));
    if(!ti){
        mt_log_emit("[mtmd] tensor info alloc failed (n=%u)\n", n);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    for(uint32_t i = 0; i < n; i++){
        const uint8_t *e = ml + 64 + (size_t)i * ent;
        char nm[65]; memcpy(nm, e, nmlen); nm[nmlen] = 0;
        ti[i].name = strdup(nm);
        if(!ti[i].name){
            for(uint32_t j = 0; j < i; j++) free(ti[j].name);
            free(ti);
            if(mm_ok) munmap(base, fsz); else free(base);
            close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
        }
        ti[i].type = r32(e + f_type);
        ti[i].n_dims = r32(e + f_ndim);
        for(int d = 0; d < 4; d++) ti[i].dims[d] = r32(e + f_ne + d*4);
        ti[i].offset = r64(e + f_off);
    }

     
    for(uint64_t i = 0; i < f->tensor_count; i++) free(f->tensors[i].name);
    free(f->tensors);
    f->tensors = ti;
    f->tensor_count = n;

    f->fd = fd;
    f->file_size = fsz;
    f->map_base = base;
    f->map_len = fsz;
    f->use_mmap = mm_ok;
    if(doff > UINT64_MAX - ml_abs){ mt_gguf_close(f); mt_zip_close(z); return NULL; }
    f->data_section_offset = ml_abs + doff;
    if(f->data_section_offset > fsz){ mt_gguf_close(f); mt_zip_close(z); return NULL; }
    f->data_base = base + f->data_section_offset;
    if(mt_gguf_validate_tensor_layout(f) != 0){
        mt_log_emit("[mtmd] tensor layout invalid\n");
        mt_gguf_close(f); mt_zip_close(z); return NULL;
    }

    mt_zip_close(z);
    if(g_mt_verbose)
        mt_log_emit(MTC_DIM "[mtmd] loaded %s (%u tensors, data@%llu)" MTC_RST "\n",
                path, n, (unsigned long long)f->data_section_offset);
    return f;
}
