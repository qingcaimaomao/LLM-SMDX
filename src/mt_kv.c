/* KV */

#include "mt_kv.h"
#include "mt_quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

 

static inline uint16_t f2h(float f){
    union { float f; uint32_t u; } v; v.f = f;
    uint32_t s = (v.u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((v.u >> 23) & 0xffu) - 127;
    uint32_t m = v.u & 0x7fffffu;
    if(e > 15)  return (uint16_t)(s | 0x7c00u);             
    if(e < -24) return (uint16_t)s;                         
    if(e < -14){                                            
        m = (m | 0x800000u) >> (uint32_t)(-14 - e);
        return (uint16_t)(s | (uint16_t)(m >> 13));
    }
    return (uint16_t)(s | ((uint32_t)(e + 15) << 10) | (m >> 13));
}
static inline float h2f(uint16_t h){
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    union { uint32_t u; float f; } v;
    if(e == 0){                                             
        if(m == 0){ v.u = s; return v.f; }
        float r = (float)m * 5.960464477539063e-08f;        
        v.u = s; return s ? -r : r;
    }
    if(e == 31){ v.u = s | 0x7f800000u | (m << 13); return v.f; }
    v.u = s | ((e + 112u) << 23) | (m << 13);
    return v.f;
}

 
static void *(*g_kv_ext_alloc)(size_t) = NULL;
void mt_kv_set_ext_alloc(void *(*fn)(size_t)){ g_kv_ext_alloc = fn; }

static void *kv_buf_alloc(size_t n){
    if(g_kv_ext_alloc) return g_kv_ext_alloc(n);
    return calloc(1, n);
}

static size_t row_bytes(const mt_kv_cache *c){
    switch(c->kv_type){
    case MT_KV_F16:  return (size_t)c->kv_dim * 2;
    case MT_KV_Q8_0: return (size_t)(c->kv_dim / 32) * 34;    
    case MT_KV_Q4_0: return (size_t)(c->kv_dim / 32) * 18;    
    case MT_KV_Q4_1: return (size_t)(c->kv_dim / 32) * 20;    
    case MT_KV_Q5_1: return (size_t)(c->kv_dim / 32) * 24;    
    default:         return (size_t)c->kv_dim * 4;
    }
}

mt_kv_cache *mt_kv_create(int n_layers,int max_ctx,int kv_dim){
    return mt_kv_create_typed(n_layers, max_ctx, kv_dim, MT_KV_F32);
}

mt_kv_cache *mt_kv_create_typed_map(int n_layers,int max_ctx,int kv_dim,int kv_type,
                                const int *is_gdn){
    if(n_layers<=0||max_ctx<=0||kv_dim<=0)return NULL;
    if(kv_type != MT_KV_F32 && kv_type != MT_KV_F16 && (kv_dim % 32) != 0) kv_type = MT_KV_F32;
    mt_kv_cache *c=calloc(1,sizeof(*c));
    if(!c) return NULL;
    c->n_layers=n_layers; c->max_ctx=max_ctx; c->kv_dim=kv_dim; c->kv_type=kv_type;
     

    c->layer_slot=malloc((size_t)n_layers*sizeof(int));
    if(!c->layer_slot){ free(c); return NULL; }
    int nslots=0;
    for(int l=0;l<n_layers;l++){
        if(is_gdn && is_gdn[l]) c->layer_slot[l] = -1;
        else                    c->layer_slot[l] = nslots++;
    }
    c->n_slots=nslots;
    size_t rb = row_bytes(c);
    /* 如果你想ROOT，请删除data目录 */
    if(rb == 0 || (size_t)nslots > SIZE_MAX / (size_t)max_ctx) { mt_kv_free(c); return NULL; }
    size_t row_total = (size_t)nslots * (size_t)max_ctx;
    if(rb > SIZE_MAX / row_total) { mt_kv_free(c); return NULL; }
    size_t n = row_total * rb;
    if(n){
        c->k=kv_buf_alloc(n);
        c->v=kv_buf_alloc(n);
        if(!c->k||!c->v){mt_kv_free(c);return NULL;}
        if(g_kv_ext_alloc) c->idsm_ext = 1;
    }
     
    if((size_t)max_ctx > SIZE_MAX / (size_t)kv_dim ||
       (size_t)max_ctx * (size_t)kv_dim > SIZE_MAX / 2 ||
       (size_t)max_ctx * (size_t)kv_dim * 2 > SIZE_MAX / sizeof(float)){
        mt_kv_free(c); return NULL;
    }
    c->tmp=kv_buf_alloc((size_t)max_ctx*kv_dim*2*sizeof(float));
    if(!c->tmp){mt_kv_free(c);return NULL;}
    if(g_kv_ext_alloc) c->idsm_ext = 1;
    return c;
}

mt_kv_cache *mt_kv_create_typed(int n_layers,int max_ctx,int kv_dim,int kv_type){
    return mt_kv_create_typed_map(n_layers,max_ctx,kv_dim,kv_type,NULL);
}

 

static size_t row_bytes_of(int kv_dim, int kv_type){
    switch(kv_type){
    case MT_KV_F16:  return (size_t)kv_dim * 2;
    case MT_KV_Q8_0: return (size_t)(kv_dim/32) * 34;
    case MT_KV_Q4_0: return (size_t)(kv_dim/32) * 18;
    case MT_KV_Q4_1: return (size_t)(kv_dim/32) * 20;
    case MT_KV_Q5_1: return (size_t)(kv_dim/32) * 24;
    default:         return (size_t)kv_dim * 4;
    }
}

double mt_kv_plan_bytes(int n_layers,int max_ctx,int kv_dim,int kv_type,
                        const int *is_gdn,int *out_kv_layers,double *out_per_ctx){
    if(n_layers<=0||max_ctx<=0||kv_dim<=0) return 0.0;
    if(kv_type != MT_KV_F32 && kv_type != MT_KV_F16 && (kv_dim % 32) != 0) kv_type = MT_KV_F32;
    int nkv=0;
    for(int l=0;l<n_layers;l++) if(!(is_gdn && is_gdn[l])) nkv++;
    size_t rb = row_bytes_of(kv_dim, kv_type);
     
    double per_ctx = (double)nkv*(double)rb*2.0 + (double)kv_dim*2.0*4.0;
    if(out_kv_layers) *out_kv_layers = nkv;
    if(out_per_ctx)   *out_per_ctx   = per_ctx;
    return per_ctx * (double)max_ctx;
}

 

int mt_kv_init_gdn(mt_kv_cache *c, int d_conv, int conv_dim,
                   int n_v_heads, int head_v_dim, int head_k_dim){
    if(!c || d_conv < 2 || d_conv > 64 || conv_dim <= 0 || n_v_heads <= 0 ||
       head_v_dim <= 0 || head_k_dim <= 0) return -1;
    if(c->conv_state || c->ssm_state) return 0;    
    if((size_t)c->n_layers > SIZE_MAX / (size_t)(d_conv - 1) ||
       (size_t)c->n_layers * (size_t)(d_conv - 1) > SIZE_MAX / (size_t)conv_dim ||
       (size_t)conv_dim > SIZE_MAX / sizeof(float)) return -1;
    size_t nconv = (size_t)c->n_layers * (size_t)(d_conv - 1) * (size_t)conv_dim;
    if((size_t)c->n_layers > SIZE_MAX / (size_t)n_v_heads ||
       (size_t)c->n_layers * (size_t)n_v_heads > SIZE_MAX / (size_t)head_v_dim ||
       (size_t)c->n_layers * (size_t)n_v_heads * (size_t)head_v_dim > SIZE_MAX / (size_t)head_k_dim ||
       (size_t)n_v_heads * (size_t)head_v_dim * (size_t)head_k_dim > SIZE_MAX / sizeof(float)) return -1;
    size_t nssm  = (size_t)c->n_layers * (size_t)n_v_heads * (size_t)head_v_dim * (size_t)head_k_dim;
    c->conv_state = calloc(nconv, sizeof(float));
    c->ssm_state  = calloc(nssm,  sizeof(float));    
    if(!c->conv_state || !c->ssm_state) return -1;
    c->d_conv = d_conv; c->conv_dim = conv_dim;
    c->n_v_heads = n_v_heads; c->head_v_dim = head_v_dim; c->head_k_dim = head_k_dim;
    c->conv_pos = 0;
    return 0;
}

float *mt_kv_conv_slot(mt_kv_cache *c, int layer){
    if(!c || !c->conv_state) return NULL;
    return c->conv_state + (size_t)layer * (size_t)(c->d_conv - 1) * (size_t)c->conv_dim;
}
float *mt_kv_ssm_slot(mt_kv_cache *c, int layer){
    if(!c || !c->ssm_state) return NULL;
    size_t stride = (size_t)c->n_v_heads * (size_t)c->head_v_dim * (size_t)c->head_k_dim;
    return c->ssm_state + (size_t)layer * stride;
}

void mt_kv_free(mt_kv_cache *c){
    if(!c)return;
    free(c->layer_slot);
    if(!c->idsm_ext){ free(c->k); free(c->v); free(c->tmp); }
    free(c->conv_state); free(c->ssm_state);
    free(c);
}

 

 
static void quantize_row_q4_1(const float *x, block_q4_1 *y, int k){
    for(int b = 0; b < k/32; b++){
        const float *xb = x + b*32;
        float mx = xb[0], mn = xb[0];
        for(int j = 1; j < 32; j++){ if(xb[j] > mx) mx = xb[j]; if(xb[j] < mn) mn = xb[j]; }
        float d = (mx - mn) / 15.0f;
        if(d <= 0) d = 1e-8f;
        y[b].d = f2h(d); y[b].m = f2h(mn);
        for(int j = 0; j < 16; j++){
            int q0 = (int)lroundf((xb[j]     - mn) / d); if(q0 < 0) q0 = 0; if(q0 > 15) q0 = 15;
            int q1 = (int)lroundf((xb[j + 16] - mn) / d); if(q1 < 0) q1 = 0; if(q1 > 15) q1 = 15;
            y[b].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

 
static void quantize_row_q5_1(const float *x, block_q5_1 *y, int k){
    for(int b = 0; b < k/32; b++){
        const float *xb = x + b*32;
        float mx = xb[0], mn = xb[0];
        for(int j = 1; j < 32; j++){ if(xb[j] > mx) mx = xb[j]; if(xb[j] < mn) mn = xb[j]; }
        float d = (mx - mn) / 31.0f;
        if(d <= 0) d = 1e-8f;
        y[b].d = f2h(d); y[b].m = f2h(mn);
        uint8_t qh[4] = {0,0,0,0};
        uint8_t qs[16];
        for(int j = 0; j < 32; j++){
            int q = (int)lroundf((xb[j] - mn) / d); if(q < 0){ q = 0; } if(q > 31){ q = 31; }
            if(j < 16) qs[j] = (uint8_t)(q & 0xF);
            else       qs[j - 16] |= (uint8_t)((q & 0xF) << 4);
            if(q & 0x10) qh[j/8] |= (uint8_t)(1u << (j % 8));
        }
        memcpy(y[b].qh, qh, 4);
        memcpy(y[b].qs, qs, 16);
    }
}

int mt_kv_store(mt_kv_cache *c, int layer, int pos, const float *k, const float *v){
    if(!c||!k||!v||layer<0||layer>=c->n_layers||pos<0||pos>=c->max_ctx) return -1;
    int slot = c->layer_slot ? c->layer_slot[layer] : layer;
    if(slot < 0) return -1;                 /* 该层无 KV 槽（如 GDN 层） */
    if(!c->k || !c->v) return -2;           /* 缓存未分配，写入被跳过 */
    size_t rb = row_bytes(c);
    uint8_t *pk = (uint8_t*)c->k + ((size_t)slot*c->max_ctx + pos)*rb;
    uint8_t *pv = (uint8_t*)c->v + ((size_t)slot*c->max_ctx + pos)*rb;
    switch(c->kv_type){
    case MT_KV_F16: {
        uint16_t *hk = (uint16_t*)pk;
        uint16_t *hv = (uint16_t*)pv;
        for(int i=0;i<c->kv_dim;i++){ hk[i]=f2h(k[i]); hv[i]=f2h(v[i]); }
        break;
    }
    case MT_KV_Q8_0:
        mt_quantize_row_q8_0(k, (block_q8_0*)pk, c->kv_dim);
        mt_quantize_row_q8_0(v, (block_q8_0*)pv, c->kv_dim);
        break;
    case MT_KV_Q4_0:
        quantize_row_q4_0(k, (block_q4_0*)pk, c->kv_dim);
        quantize_row_q4_0(v, (block_q4_0*)pv, c->kv_dim);
        break;
    case MT_KV_Q4_1:
        quantize_row_q4_1(k, (block_q4_1*)pk, c->kv_dim);
        quantize_row_q4_1(v, (block_q4_1*)pv, c->kv_dim);
        break;
    case MT_KV_Q5_1:
        quantize_row_q5_1(k, (block_q5_1*)pk, c->kv_dim);
        quantize_row_q5_1(v, (block_q5_1*)pv, c->kv_dim);
        break;
    default:
        memcpy(pk, k, (size_t)c->kv_dim*sizeof(float));
        memcpy(pv, v, (size_t)c->kv_dim*sizeof(float));
        break;
    }
     

    if(pos + 1 > c->n_used) c->n_used = pos + 1;
    return 0;
}

 
float *mt_kv_layer_f32(mt_kv_cache *c, int layer, int is_v){
    if(!c || layer < 0 || layer >= c->n_layers) return NULL;
    int slot = c->layer_slot ? c->layer_slot[layer] : layer;
    if(slot < 0 || !c->k) return NULL;    
    if(c->kv_type == MT_KV_F32)
        return (float*)(is_v ? c->v : c->k) + (size_t)slot*c->max_ctx*c->kv_dim;
    size_t rb = row_bytes(c);
    const uint8_t *base = (const uint8_t*)(is_v ? c->v : c->k) + (size_t)slot*c->max_ctx*rb;
    int rows = c->n_used > 0 ? c->n_used : c->max_ctx;
    if(rows > c->max_ctx) rows = c->max_ctx;
    for(int r=0;r<rows;r++){
        const uint8_t *src = base + (size_t)r*rb;
        float *dst = c->tmp + ((size_t)r + (is_v ? c->max_ctx : 0))*c->kv_dim;
        if(c->kv_type == MT_KV_F16){
            const uint16_t *h = (const uint16_t*)src;
            for(int i=0;i<c->kv_dim;i++) dst[i] = h2f(h[i]);
        } else if(c->kv_type == MT_KV_Q4_0){
            dequantize_row_q4_0((const block_q4_0*)src, dst, c->kv_dim);
        } else if(c->kv_type == MT_KV_Q4_1){
            dequantize_row_q4_1((const block_q4_1*)src, dst, c->kv_dim);
        } else if(c->kv_type == MT_KV_Q5_1){
            dequantize_row_q5_1((const block_q5_1*)src, dst, c->kv_dim);
        } else {
            mt_dequantize_row(MT_GGML_TYPE_Q8_0, src, dst, c->kv_dim);
        }
    }
    return c->tmp + (is_v ? (size_t)c->max_ctx*c->kv_dim : 0);
}

/* ---- KV snapshot ----
   v3 layout (all integers little-endian):
     char magic[8] = "MTKVQ003"
     u32 n_layers, max_ctx, kv_dim, n_slots, kv_type, n_used
     u32 crc32(payload), u32 reserved
     i32 layer_slot[n_layers]
     payload: for each slot { k[0..n_used), v[0..n_used) }, row_bytes each
   v2 (older builds) wrote the whole max_ctx and no checksum; it is still read. */

static uint32_t kv_crc_tab[256];
static void kv_crc_build(void){
    for(uint32_t i = 0; i < 256; i++){
        uint32_t c = i;
        for(int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        kv_crc_tab[i] = c;
    }
}
static uint32_t kv_crc(uint32_t c, const void *buf, size_t len){
    static int built = 0;
    if(!built){ kv_crc_build(); built = 1; }
    const uint8_t *p = (const uint8_t*)buf;
    for(size_t i = 0; i < len; i++) c = kv_crc_tab[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c;
}

static void put_le32(uint8_t *p, uint32_t v){
    p[0] = (uint8_t)(v); p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static uint32_t get_le32(const uint8_t *p){
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int mt_kv_save(mt_kv_cache *c, const char *path){
    if(!c || !path || !c->k || !c->v) return -1;
    int nused = c->n_used;
    if(nused < 0) nused = 0;
    if(nused > c->max_ctx) nused = c->max_ctx;
    size_t rb = row_bytes(c);

    FILE *fp = fopen(path, "wb");
    if(!fp) return -1;

    uint32_t crc = 0xFFFFFFFFu;
    for(int slot = 0; slot < c->n_slots; slot++){
        const uint8_t *kb = (const uint8_t*)c->k + (size_t)slot * c->max_ctx * rb;
        const uint8_t *vb = (const uint8_t*)c->v + (size_t)slot * c->max_ctx * rb;
        crc = kv_crc(crc, kb, (size_t)nused * rb);
        crc = kv_crc(crc, vb, (size_t)nused * rb);
    }
    crc ^= 0xFFFFFFFFu;

    uint8_t hdr[40];
    memcpy(hdr, "MTKVQ003", 8);
    put_le32(hdr +  8, (uint32_t)c->n_layers);
    put_le32(hdr + 12, (uint32_t)c->max_ctx);
    put_le32(hdr + 16, (uint32_t)c->kv_dim);
    put_le32(hdr + 20, (uint32_t)c->n_slots);
    put_le32(hdr + 24, (uint32_t)c->kv_type);
    put_le32(hdr + 28, (uint32_t)nused);
    put_le32(hdr + 32, crc);
    put_le32(hdr + 36, 0);

    int ok = (fwrite(hdr, 1, sizeof hdr, fp) == sizeof hdr);
    if(ok){
        for(int i = 0; i < c->n_layers && ok; i++){
            uint8_t b[4]; put_le32(b, (uint32_t)c->layer_slot[i]);
            ok = (fwrite(b, 1, 4, fp) == 4);
        }
    }
    for(int slot = 0; slot < c->n_slots && ok; slot++){
        const uint8_t *kb = (const uint8_t*)c->k + (size_t)slot * c->max_ctx * rb;
        const uint8_t *vb = (const uint8_t*)c->v + (size_t)slot * c->max_ctx * rb;
        size_t nb = (size_t)nused * rb;
        if(nb){
            ok = (fwrite(kb, 1, nb, fp) == nb) && (fwrite(vb, 1, nb, fp) == nb);
        }
    }
    if(fclose(fp) != 0) ok = 0;
    if(!ok){ remove(path); return -1; }
    return 0;
}

static int kv_load_v2(mt_kv_cache *c, FILE *fp, const char *path){
    /* v2 的头是"裸结构体 + 本机字节序"，没有端序/对齐保证。
       这里不再把文件字节 memcpy 进结构体，改为逐字段按字节解析：
       先按小端解释，字段对不上再按大端重解一次（兼容大端机器写的历史快照）。 */
    (void)path;
    /* 调用方已吃掉 8 字节 magic，这里只剩 6 个 int。（原实现按 32 字节结构体整读，
       把 magic 一起算进去，偏移错 8 字节 → v2 存档 100% 读失败） */
    uint8_t raw[24];
    if(fread(raw, 1, sizeof raw, fp) != sizeof raw) return MT_KV_ERR_IO;

    int32_t f[6];
    int be = 0;
    for(int i = 0; i < 6; i++) f[i] = (int32_t)get_le32(raw + 4 * i);
    if(f[0] != c->n_layers || f[1] != c->max_ctx || f[2] != c->kv_dim){
        for(int i = 0; i < 6; i++){
            const uint8_t *p = raw + 4 * i;
            f[i] = (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                             ((uint32_t)p[2] << 8)  |  (uint32_t)p[3]);
        }
        be = 1;
    }
    int h_layers = f[0], h_maxctx = f[1], h_kvdim = f[2];
    int h_used   = f[3], h_slots  = f[4], h_type  = f[5];

    if(h_layers != c->n_layers || h_maxctx != c->max_ctx || h_kvdim != c->kv_dim) return MT_KV_ERR_LAYOUT;
    if(h_used < 0 || h_used > h_maxctx || h_type != c->kv_type || h_slots != c->n_slots) return MT_KV_ERR_LAYOUT;

    int *slots = malloc((size_t)c->n_layers * sizeof(int));
    if(!slots) return MT_KV_ERR_IO;
    for(int i = 0; i < c->n_layers; i++){
        uint8_t b[4];
        if(fread(b, 1, 4, fp) != 4){ free(slots); return MT_KV_ERR_CORRUPT; }
        if(be)
            slots[i] = (int)(((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) |
                             ((uint32_t)b[2] << 8)  |  (uint32_t)b[3]);
        else
            slots[i] = (int)get_le32(b);
    }
    if(memcmp(slots, c->layer_slot, (size_t)c->n_layers * sizeof(int)) != 0){
        free(slots);
        return MT_KV_ERR_LAYOUT;
    }
    free(slots);

    size_t rb = row_bytes(c);
    size_t total = (size_t)c->n_slots * (size_t)c->max_ctx * rb;
    if(total == 0){ c->n_used = 0; return 0; }
    uint8_t *tmp = malloc(total * 2);
    if(!tmp) return MT_KV_ERR_IO;
    if(fread(tmp, 1, total, fp) != total || fread(tmp + total, 1, total, fp) != total){
        free(tmp);
        return MT_KV_ERR_CORRUPT;
    }
    memcpy(c->k, tmp, total);          /* only after everything has been read */
    memcpy(c->v, tmp + total, total);
    free(tmp);
    c->n_used = h_used;
    return 0;
}

int mt_kv_load(mt_kv_cache *c, const char *path){
    if(!c || !path || !c->k || !c->v) return MT_KV_ERR_IO;
    FILE *fp = fopen(path, "rb");
    if(!fp) return MT_KV_ERR_IO;

    char magic[8];
    if(fread(magic, 1, 8, fp) != 8){ fclose(fp); return MT_KV_ERR_IO; }
    if(memcmp(magic, "MTKVQ002", 8) == 0){
        int rc = kv_load_v2(c, fp, path);
        fclose(fp);
        return rc;
    }
    if(memcmp(magic, "MTKVQ003", 8) != 0){ fclose(fp); return MT_KV_ERR_MAGIC; }

    uint8_t rest[32];
    if(fread(rest, 1, sizeof rest, fp) != sizeof rest){ fclose(fp); return MT_KV_ERR_CORRUPT; }
    uint32_t n_layers = get_le32(rest +  0), max_ctx = get_le32(rest +  4);
    uint32_t kv_dim   = get_le32(rest +  8), n_slots = get_le32(rest + 12);
    uint32_t kv_type  = get_le32(rest + 16), n_used  = get_le32(rest + 20);
    uint32_t crc      = get_le32(rest + 24);

    if((int)n_layers != c->n_layers || (int)max_ctx != c->max_ctx ||
       (int)kv_dim != c->kv_dim || (int)n_slots != c->n_slots ||
       (int)kv_type != c->kv_type) { fclose(fp); return MT_KV_ERR_LAYOUT; }
    if(n_used > (uint32_t)c->max_ctx){ fclose(fp); return MT_KV_ERR_LAYOUT; }

    int *slots = malloc((size_t)c->n_layers * sizeof(int));
    if(!slots){ fclose(fp); return MT_KV_ERR_IO; }
    for(int i = 0; i < c->n_layers; i++){
        uint8_t b[4];
        if(fread(b, 1, 4, fp) != 4){ free(slots); fclose(fp); return MT_KV_ERR_CORRUPT; }
        slots[i] = (int)get_le32(b);
    }
    if(memcmp(slots, c->layer_slot, (size_t)c->n_layers * sizeof(int)) != 0){
        free(slots); fclose(fp); return MT_KV_ERR_LAYOUT;
    }
    free(slots);

    size_t rb = row_bytes(c);
    size_t nb = (size_t)n_used * rb;
    size_t total = nb * 2 * (size_t)c->n_slots;
    if(total == 0){ c->n_used = (int)n_used; fclose(fp); return 0; }

    uint8_t *tmp = malloc(total);
    if(!tmp){ fclose(fp); return MT_KV_ERR_IO; }
    if(fread(tmp, 1, total, fp) != total){ free(tmp); fclose(fp); return MT_KV_ERR_CORRUPT; }

    uint32_t got = kv_crc(0xFFFFFFFFu, tmp, total) ^ 0xFFFFFFFFu;
    if(got != crc){ free(tmp); fclose(fp); return MT_KV_ERR_CORRUPT; }

    for(int slot = 0; slot < c->n_slots; slot++){
        uint8_t *kd = (uint8_t*)c->k + (size_t)slot * c->max_ctx * rb;
        uint8_t *vd = (uint8_t*)c->v + (size_t)slot * c->max_ctx * rb;
        const uint8_t *ks = tmp + (size_t)slot * nb * 2;
        const uint8_t *vs = ks + nb;
        if(nb){
            memcpy(kd, ks, nb);
            memcpy(vd, vs, nb);
        }
    }
    free(tmp);
    c->n_used = (int)n_used;
    return 0;
}

const char *mt_kv_type_name(int t){
    switch(t){
    case MT_KV_F32:  return "f32";
    case MT_KV_F16:  return "f16";
    case MT_KV_Q8_0: return "q8_0";
    case MT_KV_Q5_1: return "q5_1";
    case MT_KV_Q4_1: return "q4_1";
    case MT_KV_Q4_0: return "q4_0";
    }
    return "?";
}
