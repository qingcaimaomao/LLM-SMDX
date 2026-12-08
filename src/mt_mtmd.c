#include "mt_mtmd.h"
#include "mt_dx.h"
#include "mt_quant.h"
#include "mt_log.h"

#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

typedef struct { uint8_t *p; size_t n, cap; } mt_buf2;
static int b2_reserve(mt_buf2 *b, size_t need){
    if(b->n + need <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 4096;
    while(nc < b->n + need) nc *= 2;
    uint8_t *np = (uint8_t*)realloc(b->p, nc);
    if(!np) return -1;
    b->p = np; b->cap = nc; return 0;
}
static int b2_put(mt_buf2 *b, const void *s, size_t n){
    if(b2_reserve(b, n)) return -1;
    if(n) memcpy(b->p + b->n, s, n);
    b->n += n; return 0;
}
static int b32(mt_buf2 *b, uint32_t v){ uint8_t t[4]; w32(t,v); return b2_put(b,t,4); }
static int b64(mt_buf2 *b, uint64_t v){ uint8_t t[8]; w64(t,v); return b2_put(b,t,8); }

static int enc_val(mt_buf2 *b, uint32_t gtype, void *val){
    switch(gtype){
    case MT_GGUF_TYPE_STRING: {
        const char *s = val ? (const char*)val : "";
        uint32_t n = (uint32_t)strlen(s);
        if(b32(b,n)) return -1;
        return b2_put(b,s,n);
    }
    case MT_GGUF_TYPE_UINT32: case MT_GGUF_TYPE_INT32: case MT_GGUF_TYPE_FLOAT32:
        return b32(b, *(uint32_t*)val);
    case MT_GGUF_TYPE_UINT64: case MT_GGUF_TYPE_INT64:
        return b64(b, *(uint64_t*)val);
    case MT_GGUF_TYPE_FLOAT64: { float v = (float)*(double*)val; return b32(b, *(uint32_t*)&v); }
    case MT_GGUF_TYPE_UINT8:  { uint32_t v=*(uint8_t*)val;  return b32(b,v); }
    case MT_GGUF_TYPE_INT8:   { uint32_t v=(int32_t)*(int8_t*)val; return b32(b,v); }
    case MT_GGUF_TYPE_UINT16: { uint32_t v=*(uint16_t*)val; return b32(b,v); }
    case MT_GGUF_TYPE_INT16:  { uint32_t v=(int32_t)*(int16_t*)val; return b32(b,v); }
    case MT_GGUF_TYPE_BOOL:   { uint32_t v=*(uint8_t*)val?1:0; return b32(b,v); }
    case MT_GGUF_TYPE_ARRAY: {
        mt_gguf_array *a = (mt_gguf_array*)val;
        if(!a) return b32(b,0);
        if(a->type != MT_GGUF_TYPE_STRING) return -1;
        if(b32(b,(uint32_t)a->count)) return -1;
        char **items = (char**)a->items;
        for(uint64_t i=0;i<a->count;i++){
            const char *s = items[i] ? items[i] : "";
            uint32_t n = (uint32_t)strlen(s);
            if(b32(b,n) || b2_put(b,s,n)) return -1;
        }
        return 0;
    }
    default: return -1;
    }
}

static uint32_t v2_type(uint32_t g){
    switch(g){
    case MT_GGUF_TYPE_STRING: return MTMD_KV_STRING;
    case MT_GGUF_TYPE_UINT8: case MT_GGUF_TYPE_UINT16: case MT_GGUF_TYPE_UINT32:
    case MT_GGUF_TYPE_BOOL:   return MTMD_KV_U32;
    case MT_GGUF_TYPE_INT8: case MT_GGUF_TYPE_INT16: case MT_GGUF_TYPE_INT32: return MTMD_KV_I32;
    case MT_GGUF_TYPE_UINT64: return MTMD_KV_U64;
    case MT_GGUF_TYPE_FLOAT32: case MT_GGUF_TYPE_FLOAT64: return MTMD_KV_F32;
    case MT_GGUF_TYPE_ARRAY: return MTMD_KV_STRARRAY;
    default: return 0;
    }
}

/* 我觉得.mtmd格式是最烂的东西 */
/* 这下好了，又多了个什么dx量化格式 */
static int mt_dx_attn_on(void){
    static int v = -1;
    if(v < 0){ const char *e = getenv("MT_DX_ATTN"); v = (e && e[0] == '1'); }
    return v;
}

int mt_mtmd_pack(const char *gguf_path, const char *out_path, int dxa, int dxb, int verbose){
    mt_gguf_file *f = mt_gguf_open(gguf_path, 1);
    if(!f){ mt_log_emit("[mtmd] cannot open %s\n", gguf_path); return -1; }
    int n = (int)f->tensor_count;
    if(n <= 0 || n > (int)INT_MAX){ mt_gguf_close(f); return -1; }

    static int no_downgrade = -1;
    if(no_downgrade < 0){
        const char *e = getenv("MT_DX_NO_DOWNGRADE");
        no_downgrade = (e && atoi(e) > 0) ? 1 : 0;
    }

    mt_buf2 kv = {0};
    uint64_t kv_count = 0;
    for(uint64_t i = 0; i < f->kv_count; i++){
        mt_gguf_kv *k = &f->kvs[i];
        uint32_t tc = v2_type(k->type);
        if(!tc) continue;
        mt_buf2 one = {0};
        if(enc_val(&one, k->type, k->value) != 0){ free(one.p); continue; }
        const char *key = k->key ? k->key : "";
        uint32_t kn = (uint32_t)strlen(key);
        b32(&kv, kn); b32(&kv, tc); b32(&kv, (uint32_t)one.n);
        b2_put(&kv, key, kn); b2_put(&kv, one.p, one.n);
        free(one.p);
        kv_count++;
    }

    mt_buf2 dir = {0}, data = {0}, q4c = {0};
    uint8_t **qbuf = (uint8_t**)calloc((size_t)n, sizeof(uint8_t*));
    if(!qbuf){ free(kv.p); mt_gguf_close(f); return -1; }
    int ndx = 0;
    int nq4c = 0;
    int want_q4c = 0;
    { const char *e = getenv("MT_MTMD_Q4C");
      if(e && e[0] && strcmp(e, "0") != 0) want_q4c = 1; }

    mt_buf2 rr4idx = {0}, rr4data = {0};
    int nrr4 = 0;
    int want_rr4 = 0;
    { const char *e = getenv("MT_MTMD_RR4"); want_rr4 = (e && e[0] == '1'); }
    float *rr4tb = want_rr4 ? (float*)malloc((size_t)4 * 8192 * sizeof(float)) : NULL;
    /* 咯咯咯，咯咯哒，咯咯哒！
       滚开你这只死鸡 */
    for(int i = 0; i < n; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        uint32_t type = ti->type;
        const uint8_t *src = NULL;
        size_t nb = 0;
        uint32_t ne[4] = {0,0,0,0};
        for(int d=0; d<4; d++) ne[d] = (uint32_t)(d < (int)ti->n_dims ? ti->dims[d] : 1);
        long base_nb = mt_mtml_nbytes(type, ti->n_dims, ne);
        if(base_nb <= 0 || ti->offset > f->file_size ||
           (uint64_t)base_nb > f->file_size - ti->offset){ mt_log_emit("[mtmd] bad tensor %s (type=%u nd=%u ne=%u,%u)\n", ti->name, type, ti->n_dims, ne[0], ne[1]); goto fail; }
        src = f->data_base + ti->offset;
        nb = (size_t)base_nb;

        if(dxa >= 1 && dxa <= 16 && dxb >= 1 && dxb <= 16 &&
           ti->n_dims == 2 && ti->dims[0] % MT_DX_BLK == 0){
            if(!mt_dx_attn_on() && strstr(ti->name, "attn")) goto keep;
            int wa = dxa, wb = dxb;
            if(dxa == 4 && dxb == 2 &&
               (strstr(ti->name,"token_embd") || strstr(ti->name,"output.weight") ||
                strstr(ti->name,"attn_v") || strstr(ti->name,"ffn_down"))){ wa = 4; wb = 4; }
            if(no_downgrade){
                int sbits = mt_src_bits(ti->type), dbits = wa > wb ? wa : wb;
                if(sbits > dbits) goto keep;
            }
            uint32_t dxt = mt_dx_make(wa, wb);
            uint8_t *qb = mt_dx_quantize_tensor(src, ti->type, (int)ti->dims[1], (int)ti->dims[0], wa, wb);
            if(qb){
                long dnb = mt_mtml_nbytes(dxt, 2, ne);
                if(dnb > 0){
                    qbuf[i] = qb; type = dxt; src = qb; nb = (size_t)dnb; ndx++;
                    int cp = 0;
                    const void *qc = want_q4c ? mt_dx_q4k_cache(qb, dxt, (int)ne[1], (int)ne[0], &cp) : NULL;
                    if(qc){
                        int lite = mt_dx_q4k_lite(qb);
                        size_t stride = mt_dx_q4k_stride(qb);
                        size_t qs = (size_t)ne[1] * stride;
                        if(qs > 0){
                            b32(&q4c, (uint32_t)i); b32(&q4c, (uint32_t)lite);
                            b64(&q4c, (uint64_t)stride); b64(&q4c, (uint64_t)qs);
                            b2_put(&q4c, qc, qs); nq4c++;
                        }
                    }
                    if(want_rr4 && rr4tb && ne[0] % 32 == 0 && ne[1] % 4 == 0 &&
                       (strstr(ti->name, "ffn") || strstr(ti->name, "output.weight"))){
                        int rc2 = (int)ne[1], cc2 = (int)ne[0];
                        size_t grp = (size_t)(cc2 / 32) * MT_Q4R4_BLK;
                        size_t tot = (size_t)(rc2 / 4) * grp;
                        size_t rb2 = mt_dx_row_bytes(wa, wb, cc2);
                        uint8_t *blob = (uint8_t*)malloc(tot);
                        if(blob){
                            for(int g2 = 0; g2 < rc2 / 4; g2++){
                                for(int r2 = 0; r2 < 4; r2++)
                                    mt_dx_dequant_row(dxt, qb + (size_t)(g2 * 4 + r2) * rb2,
                                                      rr4tb + (size_t)r2 * cc2, cc2);
                                mt_repack_f32_4rows_4bit(rr4tb, rr4tb + cc2, rr4tb + 2 * (size_t)cc2,
                                                         rr4tb + 3 * (size_t)cc2,
                                                         blob + (size_t)g2 * grp, cc2, NULL, NULL);
                            }
                            b32(&rr4idx, (uint32_t)i); b32(&rr4idx, 0);
                            b64(&rr4idx, rr4data.n); b64(&rr4idx, tot);
                            b2_put(&rr4data, blob, tot);
                            free(blob);
                            nrr4++;
                        }
                    }
                }
                else free(qb);
            }
        }
    keep:
        {
            char name[64]; memset(name,0,sizeof name);
            snprintf(name, sizeof name, "%s", ti->name ? ti->name : "");
            uint32_t ne[4] = {0,0,0,0};
            for(int d=0; d<4; d++) ne[d] = (uint32_t)(d < (int)ti->n_dims ? ti->dims[d] : 1);
            b2_put(&dir, name, 64);
            b32(&dir, type); b32(&dir, ti->n_dims);
            for(int d=0; d<4; d++) b32(&dir, ne[d]);
            b64(&dir, (uint64_t)data.n);
            b64(&dir, (uint64_t)nb);
        }
        if(b2_put(&data, src, nb)) goto fail;
    }

    size_t mk_len = 0;
    uint8_t *mk = NULL;
    size_t mv_len = 0;
    uint8_t *mv = build_mtmv(f, &mv_len);

    uint64_t hdr = MTMD_HDR;
    uint64_t kv_off = hdr;
    uint64_t kv_end = kv_off + kv.n;
    uint64_t dir_off = kv_end, dir_end = dir_off + dir.n;
    uint64_t data_off = dir_end, data_end = data_off + data.n;
    uint64_t vocab_off = data_end, vocab_end = vocab_off + mk_len;
    uint64_t vis_off = vocab_end, vis_end = vis_off + mv_len;
    uint64_t q4c_off = vis_end, q4c_end = q4c_off + q4c.n;
    uint64_t rr4i_off = q4c_end, rr4i_end = rr4i_off + rr4idx.n;
    uint64_t rr4d_off = rr4i_end, rr4d_end = rr4d_off + rr4data.n;
    uint64_t total = rr4d_end;

    FILE *fp = fopen(out_path, "wb");
    if(!fp){ mt_log_emit("[mtmd] cannot create %s\n", out_path); goto fail2; }
    uint8_t h[MTMD_HDR]; memset(h,0,sizeof h);
    memcpy(h, MTMD_MAGIC, 8);
    w32(h+8, MTMD_VERSION); w32(h+12, 0);
    w64(h+16, total);
    w64(h+24, kv_off);   w64(h+32, kv.n);
    w64(h+40, dir_off);  w64(h+48, dir.n);
    w64(h+56, data_off); w64(h+64, data.n);
    w64(h+72, vocab_off);w64(h+80, mk_len);
    w64(h+88, vis_off);  w64(h+96, mv_len);
    w64(h+104, kv_count);w64(h+112, (uint64_t)n);
    w64(h+120, q4c_off); w64(h+128, q4c.n);
    w64(h+136, (uint64_t)nq4c);
    w64(h+144, rr4i_off); w64(h+152, rr4idx.n);
    w64(h+160, rr4d_off); w64(h+168, rr4data.n);
    w64(h+176, (uint64_t)nrr4);
    if(fwrite(h,1,sizeof h,fp)!=sizeof h ||
       fwrite(kv.p,1,kv.n,fp)!=kv.n ||
       fwrite(dir.p,1,dir.n,fp)!=dir.n ||
       fwrite(data.p,1,data.n,fp)!=data.n ||
       (mk_len && fwrite(mk,1,mk_len,fp)!=mk_len) ||
       (mv_len && fwrite(mv,1,mv_len,fp)!=mv_len) ||
       (q4c.n && fwrite(q4c.p,1,q4c.n,fp)!=q4c.n) ||
       (rr4idx.n && fwrite(rr4idx.p,1,rr4idx.n,fp)!=rr4idx.n) ||
       (rr4data.n && fwrite(rr4data.p,1,rr4data.n,fp)!=rr4data.n)){
        fclose(fp); remove(out_path); mt_log_emit("[mtmd] write failed\n"); goto fail2;
    }
    fclose(fp);
    mt_log_emit("[mtmd] wrote %s (%.1f MB, %d tensors, %llu kv, dx%d_%d, %d dx'd, %d q4c, %d rr4)\n",
            out_path, (double)total/1048576.0, n, (unsigned long long)kv_count, dxa, dxb, ndx, nq4c, nrr4);
    (void)verbose;
    for(int i=0;i<n;i++) free(qbuf[i]);
    free(qbuf); free(kv.p); free(dir.p); free(data.p); free(q4c.p); free(mk); free(mv);
    free(rr4idx.p); free(rr4data.p); free(rr4tb);
    mt_gguf_close(f);
    return 0;

fail2:
    free(mk); free(mv);
fail:
    free(rr4idx.p); free(rr4data.p); free(rr4tb);
    for(int i=0;i<n;i++) free(qbuf[i]);
    free(qbuf); free(kv.p); free(dir.p); free(data.p); free(q4c.p);
    mt_gguf_close(f); return -1;
}

int mt_mtmd_is_file(const char *path){
    int fd = open(path, O_RDONLY);
    if(fd < 0) return 0;
    uint8_t h[12];
    int ok = (pread(fd,h,12,0)==12 && memcmp(h, MTMD_MAGIC, 8)==0 && r32(h+8)==MTMD_VERSION);
    close(fd);
    return ok;
}

static int dec_kvs(const uint8_t *p, uint64_t len, uint64_t count, mt_gguf_file *f){
    uint64_t pos = 0;
    f->kvs = calloc((size_t)(count?count:1), sizeof(mt_gguf_kv));
    if(!f->kvs) return -1;
    for(uint64_t i=0;i<count;i++){
        if(pos+12>len) return -1;
        uint32_t kn=r32(p+pos), tc=r32(p+pos+4), vn=r32(p+pos+8); pos+=12;
        if(kn==0 || kn>4096 || pos+kn+vn>len) return -1;
        char *key=malloc((size_t)kn+1);
        if(!key) return -1;
        memcpy(key,p+pos,kn); key[kn]=0; pos+=kn;
        const uint8_t *v=p+pos; pos+=vn;
        void *val=NULL; uint32_t gt=0;
        switch(tc){
        case MTMD_KV_STRING: {
            if(vn < 4){free(key);return -1;}
            uint32_t sl = r32(v);
            if(sl > vn-4){free(key);return -1;}
            val=malloc((size_t)sl+1); if(!val){free(key);return -1;}
            memcpy(val,v+4,sl); ((char*)val)[sl]=0; gt=MT_GGUF_TYPE_STRING; break;
        }
        case MTMD_KV_U32: case MTMD_KV_I32: case MTMD_KV_F32: {
            if(vn<4){free(key);return -1;}
            val=malloc(4); if(!val){free(key);return -1;}
            memcpy(val,v,4);
            gt = (tc==MTMD_KV_U32)?MT_GGUF_TYPE_UINT32:(tc==MTMD_KV_I32)?MT_GGUF_TYPE_INT32:MT_GGUF_TYPE_FLOAT32;
            break;
        }
        case MTMD_KV_U64: {
            if(vn<8){free(key);return -1;}
            val=malloc(8); if(!val){free(key);return -1;}
            memcpy(val,v,8); gt=MT_GGUF_TYPE_UINT64; break;
        }
        case MTMD_KV_STRARRAY: {
            if(vn<4){free(key);return -1;}
            uint32_t cnt=r32(v); uint64_t q=4;
            if(cnt>(1u<<20)){free(key);return -1;}
            mt_gguf_array *arr=calloc(1,sizeof(mt_gguf_array));
            if(!arr){free(key);return -1;}
            arr->type=MT_GGUF_TYPE_STRING; arr->count=cnt;
            char **items=(char**)calloc(cnt?cnt:1,sizeof(char*));
            if(!items){free(arr);free(key);return -1;}
            arr->items=items;
            for(uint32_t j=0;j<cnt;j++){
                if(q+4>vn){free(items);free(arr);free(key);return -1;}
                uint32_t sl=r32(v+q);q+=4;
                if(sl>vn-q){free(items);free(arr);free(key);return -1;}
                char *s=malloc((size_t)sl+1);
                if(!s){free(items);free(arr);free(key);return -1;}
                memcpy(s,v+q,sl); s[sl]=0; q+=sl; items[j]=s;
            }
            val=arr; gt=MT_GGUF_TYPE_ARRAY; break;
        }
        default: free(key); return -1;
        }
        f->kvs[i].key=key; f->kvs[i].type=gt; f->kvs[i].value=val;
        f->kv_count++;
    }
    return 0;
}

mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap){
    int fd = open(path, O_RDONLY);
    if(fd < 0) return NULL;
    struct stat st;
    if(fstat(fd,&st)!=0 || st.st_size < MTMD_HDR || (uint64_t)st.st_size > (uint64_t)SIZE_MAX){
        close(fd); return NULL;
    }
    uint64_t fsz=(uint64_t)st.st_size;
    uint8_t h[MTMD_HDR];
    if(pread(fd,h,MTMD_HDR,0)!=MTMD_HDR ||
       memcmp(h,MTMD_MAGIC,8)!=0 || r32(h+8)!=MTMD_VERSION){
        close(fd); return NULL;
    }
    uint64_t total=r64(h+16);
    uint64_t kv_off=r64(h+24), kv_len=r64(h+32);
    uint64_t dir_off=r64(h+40), dir_len=r64(h+48);
    uint64_t data_off=r64(h+56), data_len=r64(h+64);
    uint64_t kv_count=r64(h+104), ntensor=r64(h+112);
    uint64_t q4c_off=r64(h+120), q4c_len=r64(h+128), q4c_count=r64(h+136);
    uint64_t rr4i_off=r64(h+144), rr4i_len=r64(h+152);
    uint64_t rr4d_off=r64(h+160), rr4d_len=r64(h+168);
    uint64_t rr4_count=r64(h+176);
    if(total>fsz || kv_off>fsz || kv_len>fsz-kv_off ||
       dir_off>fsz || dir_len>fsz-dir_off ||
       data_off>fsz || data_len>fsz-data_off ||
       (q4c_len && (q4c_off>fsz || q4c_len>fsz-q4c_off)) ||
       (rr4i_len && (rr4i_off>fsz || rr4i_len>fsz-rr4i_off)) ||
       (rr4d_len && (rr4d_off>fsz || rr4d_len>fsz-rr4d_off)) ||
       ntensor>(1u<<20) || kv_count>(1u<<20) || rr4_count>(1u<<20)){ close(fd); return NULL; }

    uint8_t *base=NULL; int mm=0;
    if(prefer_mmap){
        void *m=mmap(NULL,fsz,PROT_READ,MAP_SHARED,fd,0);
        if(m!=MAP_FAILED){ base=(uint8_t*)m; mm=1; madvise(m,fsz,MADV_SEQUENTIAL); }
    }
    if(!base){
        base=(uint8_t*)malloc((size_t)fsz);
        if(!base){ close(fd); return NULL; }
        size_t got=0;
        while(got<(size_t)fsz){
            ssize_t r=pread(fd,base+got,(size_t)fsz-got,(off_t)got);
            if(r<=0){ free(base); close(fd); return NULL; }
            got+=(size_t)r;
        }
    }

    mt_gguf_file *f=(mt_gguf_file*)calloc(1,sizeof(*f));
    if(!f){ if(mm)munmap(base,fsz); else free(base); close(fd); return NULL; }
    f->fd=fd; f->file_size=fsz; f->use_mmap=mm;
    f->map_base=base; f->map_len=fsz;
    f->version=MTMD_VERSION;

    if(dec_kvs(base+kv_off, kv_len, kv_count, f)!=0){
        mt_log_emit("[mtmd] metadata decode failed\n");
        mt_gguf_close(f); return NULL;
    }
    if(dir_len < ntensor*MTMD_DIR_ENTRY){ mt_log_emit("[mtmd] directory truncated\n"); mt_gguf_close(f); return NULL; }
    f->tensors=calloc((size_t)(ntensor?ntensor:1),sizeof(mt_gguf_tensor_info));
    if(!f->tensors){ mt_gguf_close(f); return NULL; }
    f->tensor_count=ntensor;
    for(uint64_t i=0;i<ntensor;i++){
        const uint8_t *e=base+dir_off+(size_t)i*MTMD_DIR_ENTRY;
        f->tensors[i].name=strdup((const char*)e);
        if(!f->tensors[i].name){ mt_gguf_close(f); return NULL; }
        f->tensors[i].type=r32(e+64);
        f->tensors[i].n_dims=r32(e+68);
        for(int d=0;d<4;d++) f->tensors[i].dims[d]=r32(e+72+d*4);
        f->tensors[i].offset=r64(e+88);
    }
    f->data_section_offset=data_off;
    f->data_base=base+data_off;

    if(rr4_count > 0 && rr4i_len >= rr4_count * 24){
        for(uint64_t k = 0; k < rr4_count; k++){
            const uint8_t *e = base + rr4i_off + k * 24;
            uint32_t idx = r32(e), grp = r32(e + 4);
            uint64_t off = r64(e + 8), len = r64(e + 16);
            if(idx >= ntensor || off > rr4d_len || len > rr4d_len - off) continue;
            if(grp == 0 || len == 0) continue;
            f->tensors[idx].q5r_cache = base + rr4d_off + off;
            f->tensors[idx].q5r_bytes = (size_t)len;
            f->tensors[idx].q5r_borrowed = 1;
        }
    }
    if(mt_gguf_validate_tensor_layout(f)!=0){
        mt_log_emit("[mtmd] tensor layout invalid\n"); mt_gguf_close(f); return NULL;
    }
    if(q4c_len && q4c_count){
        const uint8_t *cp = base + q4c_off;
        uint64_t qpos = 0;
        for(uint64_t k = 0; k < q4c_count && qpos + 24 <= q4c_len; k++){
            uint32_t tidx = r32(cp+qpos), lite = r32(cp+qpos+4);
            uint64_t stride = r64(cp+qpos+8), nb = r64(cp+qpos+16);
            qpos += 24;
            if(nb > q4c_len - qpos || stride == 0 || tidx >= ntensor) break;
            mt_gguf_tensor_info *ti = &f->tensors[tidx];
            const void *W = f->data_base + ti->offset;
            mt_dx_q4c_register(W, (int)ti->dims[1], (int)ti->dims[0],
                               (void*)(cp+qpos), (size_t)stride, (int)lite);
            qpos += nb;
        }
    }


    if(g_mt_verbose)
        mt_log_emit(MTC_DIM "[mtmd] loaded %s (%llu tensors, %llu kv, data@%llu)" MTC_RST "\n",
                path,(unsigned long long)ntensor,(unsigned long long)kv_count,(unsigned long long)data_off);
    return f;
}
