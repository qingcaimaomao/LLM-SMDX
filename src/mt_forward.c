#include <pthread.h>
static double _now_ms(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec*1000.0 + (double)t.tv_nsec/1e6;
}
#include "mt_forward.h"
#include "mt_log.h"
#include "mt_quant.h"
#include "mt_dx.h"
#include <limits.h>
#include "mt_ref.h"
#include "mt_neon.h"
#include "mt_npu.h"
#include "mt_gpu.h"
#include "mt_vk11.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/types.h>
#include <time.h>

static int kv_int(mt_gguf_file *f, const char *k, int *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, k);
    if(!kv || kv->type != MT_GGUF_TYPE_UINT32) return -1;
    *out = (int)*(uint32_t*)kv->value;
    return 0;
}
static int kv_flt(mt_gguf_file *f, const char *k, float *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, k);
    if(!kv || kv->type != MT_GGUF_TYPE_FLOAT32) return -1;
    *out = *(float*)kv->value;
    return 0;
}

int mt_cfg_read(mt_gguf_file *f, mt_cfg *cfg){
    memset(cfg, 0, sizeof(*cfg));

    const char *arch = "llama";
    mt_gguf_kv *kv_arch = mt_gguf_find_kv(f, "general.architecture");
    if(kv_arch && kv_arch->type == MT_GGUF_TYPE_STRING && kv_arch->value)
        arch = (const char*)kv_arch->value;

    char key[128];

    #define KV_INT(suffix, dst) \
        do{ snprintf(key,sizeof(key),"%s.%s",arch,suffix); \
            if(kv_int(f,key,&(dst))!=0){ \
                mt_log_emit("[cfg] missing metadata key: %s\n", key); \
                mt_log_emit("[cfg] architecture is \"%s\"; this build knows " \
                            "llama/mistral/qwen/gemma/phi.\n", arch); \
                return -1; } }while(0)
    #define KV_FLT(suffix, dst, defv) \
        do{ snprintf(key,sizeof(key),"%s.%s",arch,suffix); \
            if(kv_flt(f,key,&(dst))!=0){ (dst)=(defv); } }while(0)

    KV_INT("block_count",             cfg->n_layers);
    KV_INT("embedding_length",        cfg->n_embd);
    KV_INT("attention.head_count",    cfg->n_heads);

    if(kv_int(f, (snprintf(key,sizeof(key),"%s.attention.head_count_kv",arch), key), &cfg->n_kv_heads)!=0)
        cfg->n_kv_heads = cfg->n_heads;
    KV_INT("feed_forward_length",     cfg->n_ff);

    {
        char _k[160]; float _tmp = 0;
        snprintf(_k,sizeof(_k),"%s.attention.layer_norm_rms_epsilon",arch);
        if(kv_flt(f,_k,&_tmp)==0) cfg->rms_eps = _tmp;
        else {
            snprintf(_k,sizeof(_k),"%s.attention.layer_norm_epsilon",arch);
            if(kv_flt(f,_k,&_tmp)==0) cfg->rms_eps = _tmp;
            else cfg->rms_eps = 1e-6f;
        }
    }
    KV_FLT("rope.freq_base",          cfg->rope_theta, 10000.0f);

    if(cfg->n_layers <= 0 || cfg->n_embd <= 0 || cfg->n_heads <= 0 || cfg->n_ff <= 0 ||
       cfg->n_kv_heads <= 0 || cfg->n_heads % cfg->n_kv_heads != 0 ||
       cfg->n_embd % cfg->n_heads != 0 ||
       cfg->n_layers > 512 || cfg->n_embd > 65536 || cfg->n_heads > 4096 ||
       cfg->n_ff > (1 << 20) || cfg->n_kv_heads > 4096 ||
       strlen(arch) >= 64){
        mt_log_emit("[cfg] bad shape: layers=%d embd=%d heads=%d kv_heads=%d ff=%d\n",
                    cfg->n_layers, cfg->n_embd, cfg->n_heads, cfg->n_kv_heads, cfg->n_ff);
        return -1;
    }

    cfg->is_gpt2 = (strstr(arch, "gpt2") != NULL) ? 1 : 0;
    if(cfg->is_gpt2){
        char _pk[160]; int _np = 0;
        snprintf(_pk,sizeof(_pk),"%s.context_length",arch);
        if(kv_int(f,_pk,&_np)==0 && _np > 0) cfg->n_pos = _np;
        else cfg->n_pos = 1024;
    }
    cfg->head_dim = cfg->n_embd / cfg->n_heads;

    {
        mt_gguf_tensor_info *qn0 = NULL; char kq[96];
        for(int l2 = 0; l2 < cfg->n_layers; l2++){
            snprintf(kq,sizeof(kq),"blk.%d.attn_q_norm.weight",l2);
            if((qn0 = mt_gguf_find_tensor(f, kq)) != NULL) break;
        }
        if(qn0 && qn0->n_dims >= 1 && qn0->dims[0] > 0 && qn0->dims[0] <= 8192)
            cfg->head_dim = (int)qn0->dims[0];
    }
    if(cfg->head_dim <= 0 || cfg->head_dim > 8192 ||
       (int64_t)cfg->n_heads * cfg->head_dim > 65536 ||
       (int64_t)cfg->n_kv_heads * cfg->head_dim > 65536){
        mt_log_emit("[cfg] bad head_dim=%d\n", cfg->head_dim);
        return -1;
    }
    cfg->kv_dim   = cfg->n_kv_heads * cfg->head_dim;

    if(strstr(arch, "qwen") != NULL || strstr(arch, "llama") != NULL ||
       strstr(arch, "mistral") != NULL || strstr(arch, "gemma") != NULL ||
       strstr(arch, "phi") != NULL)
        cfg->rope_type = 1;
    else
        cfg->rope_type = 0;

    cfg->partial_rotary_factor = 1.0f;
    if(strstr(arch, "qwen2") != NULL || strstr(arch, "qwen3") != NULL){
        cfg->partial_rotary_factor = 1.0f;
        char _pk[128];
        snprintf(_pk, sizeof(_pk), "%s.rope.partial_rotary_factor", arch);
        float _tmp = 0;
        if(kv_flt(f, _pk, &_tmp)==0 && _tmp > 0 && _tmp <= 1)
            cfg->partial_rotary_factor = _tmp;
    }

    {
        char _sk[128];
        snprintf(_sk, sizeof(_sk), "%s.rope.dimension_sections", arch);
        mt_gguf_kv *_kv = mt_gguf_find_kv(f, _sk);
        if(_kv && _kv->type == MT_GGUF_TYPE_ARRAY && _kv->value){
            mt_gguf_array *_a = (mt_gguf_array*)_kv->value;
            int _sum = 0;

            if(_a->count == 4 && _a->items){
                void **_it = (void**)_a->items;
                for(int _i=0;_i<4;_i++){
                    if(!_it[_i]) continue;
                    if(_a->type == MT_GGUF_TYPE_UINT32)      _sum += (int)*(uint32_t*)_it[_i];
                    else if(_a->type == MT_GGUF_TYPE_INT32)  _sum += (int)*(int32_t*)_it[_i];
                    else if(_a->type == MT_GGUF_TYPE_INT64)  _sum += (int)*(int64_t*)_it[_i];
                }
            }
            if(_sum > 0 && _sum <= cfg->head_dim){
                cfg->partial_rotary_factor = (float)_sum / (float)cfg->head_dim;
            }
        } else {

            snprintf(_sk, sizeof(_sk), "%s.rope.dimension_count", arch);
            mt_gguf_kv *_kv2 = mt_gguf_find_kv(f, _sk);
            uint32_t _nrot = 0;
            if(_kv2 && _kv2->value){
                if(_kv2->type == MT_GGUF_TYPE_UINT32) _nrot = *(uint32_t*)_kv2->value;
                else if(_kv2->type == MT_GGUF_TYPE_INT32) _nrot = (uint32_t)*(int32_t*)_kv2->value;
            }
            if(_nrot > 0 && (int)_nrot <= cfg->head_dim){
                cfg->partial_rotary_factor = (float)_nrot / (float)cfg->head_dim;
            }
        }
    }
    MT_LOG("[rope] type=%d partial=%.3f theta=%.0f\n",
            cfg->rope_type, cfg->partial_rotary_factor, cfg->rope_theta);

    cfg->tok_im_start = -1;
    cfg->tok_im_end   = -1;
    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f,"token_embd.weight");
    if(!te){ MT_LOG("[cfg] no token_embd.weight\n"); return -1; }
    if(te->n_dims != 2 || te->dims[0] != (uint64_t)cfg->n_embd ||
       te->dims[1] == 0 || te->dims[1] > (uint64_t)(1 << 20)){
        MT_LOG("[cfg] bad token_embd dims: ndim=%u [%llu,%llu]\n",
               te->n_dims, (unsigned long long)te->dims[0], (unsigned long long)te->dims[1]);
        return -1;
    }
    cfg->vocab_size = (int)te->dims[1];
    MT_LOG("[cfg] arch=%s layers=%d embd=%d heads=%d kv=%d ff=%d vocab=%d\n",
            arch,cfg->n_layers,cfg->n_embd,cfg->n_heads,cfg->n_kv_heads,cfg->n_ff,cfg->vocab_size);
        MT_LOG("[theta] %.1f\n", cfg->rope_theta);

    cfg->is_hybrid = 0;
    if(mt_gguf_find_tensor(f, "blk.0.ssm_a")){
        cfg->is_hybrid = 1;
        char _k[160]; int _v = 0;
        cfg->ssm_d_conv = 4;
        snprintf(_k,sizeof(_k),"%s.ssm.conv_kernel",arch);
        if(kv_int(f,_k,&_v)==0 && _v>1) cfg->ssm_d_conv = _v;
        cfg->ssm_d_inner = 0; cfg->ssm_d_state = 0; cfg->ssm_dt_rank = 0; cfg->ssm_n_group = 0;
        snprintf(_k,sizeof(_k),"%s.ssm.inner_size",arch);
        kv_int(f,_k,&cfg->ssm_d_inner);
        snprintf(_k,sizeof(_k),"%s.ssm.state_size",arch);
        kv_int(f,_k,&cfg->ssm_d_state);
        snprintf(_k,sizeof(_k),"%s.ssm.time_step_rank",arch);
        kv_int(f,_k,&cfg->ssm_dt_rank);
        snprintf(_k,sizeof(_k),"%s.ssm.group_count",arch);
        kv_int(f,_k,&cfg->ssm_n_group);

        {
            mt_gguf_tensor_info *t;
            if((t = mt_gguf_find_tensor(f, "blk.0.ssm_dt.bias")) && t->n_dims >= 1 && t->dims[0] > 0)
                cfg->ssm_dt_rank = (int)t->dims[0];
            if((t = mt_gguf_find_tensor(f, "blk.0.ssm_a")) && t->n_dims >= 1 && t->dims[0] > 0)
                cfg->ssm_dt_rank = (int)t->dims[0];
            if((t = mt_gguf_find_tensor(f, "blk.0.attn_gate.weight")) && t->n_dims >= 2 && t->dims[1] > 0)
                cfg->ssm_d_inner = (int)t->dims[1];
            if((t = mt_gguf_find_tensor(f, "blk.0.ssm_norm.weight")) && t->n_dims >= 1 && t->dims[0] > 0)
                cfg->ssm_d_state = (int)t->dims[0];
            if((t = mt_gguf_find_tensor(f, "blk.0.ssm_conv1d.weight"))){
                if(t->n_dims >= 1 && t->dims[0] > 0) cfg->ssm_d_conv = (int)t->dims[0];
                if(t->n_dims >= 2 && t->dims[1] > 0){
                    int conv_dim = (int)t->dims[1];
                    int value_dim = cfg->ssm_d_inner;
                    int key_dim = (conv_dim - value_dim) / 2;
                    if(key_dim > 0){

                        int hk = cfg->ssm_d_state;
                        if(hk > 0){ cfg->ssm_n_group = key_dim / hk; }
                    }
                }
            }

            if(cfg->ssm_dt_rank <= 0) cfg->ssm_dt_rank = cfg->n_kv_heads;
            if(cfg->ssm_n_group  <= 0) cfg->ssm_n_group  = cfg->n_kv_heads;
            if(cfg->ssm_d_state  <= 0) cfg->ssm_d_state  = cfg->head_dim;
            if(cfg->ssm_d_inner  <= 0) cfg->ssm_d_inner  = cfg->ssm_dt_rank * cfg->ssm_d_state;
            if(cfg->ssm_d_conv < 1 || cfg->ssm_d_conv > 64 ||
               cfg->ssm_d_inner < 1 || cfg->ssm_d_inner > (1 << 20) ||
               cfg->ssm_d_state < 1 || cfg->ssm_d_state > 4096 ||
               cfg->ssm_dt_rank < 1 || cfg->ssm_dt_rank > 4096 ||
               cfg->ssm_n_group < 1 || cfg->ssm_n_group > 4096){
                MT_LOG("[gdn] bad dims conv=%d inner=%d state=%d dt=%d group=%d\n",
                       cfg->ssm_d_conv, cfg->ssm_d_inner, cfg->ssm_d_state,
                       cfg->ssm_dt_rank, cfg->ssm_n_group);
                return -1;
            }
        }

        cfg->full_attn_interval = 4;
        snprintf(_k,sizeof(_k),"%s.full_attention_interval",arch);
        if(kv_int(f,_k,&_v)==0 && _v>0) cfg->full_attn_interval = _v;
        cfg->n_recr = 0;
        memset(cfg->is_recr, 0, sizeof(cfg->is_recr));
        for(int l = 0; l < cfg->n_layers; l++){

            int recr = ((l + 1) % cfg->full_attn_interval != 0) ? 1 : 0;
            cfg->is_recr[l] = recr;
            cfg->n_recr += recr;
        }
        MT_LOG("[gdn] conv=%d inner=%d state=%d dt_rank=%d group=%d interval=%d recr=%d/%d\n",
               cfg->ssm_d_conv, cfg->ssm_d_inner, cfg->ssm_d_state,
               cfg->ssm_dt_rank, cfg->ssm_n_group, cfg->full_attn_interval,
               cfg->n_recr, cfg->n_layers);
    }
return 0;
}

static int mt_gdn_layer(mt_gguf_file *f, const mt_cfg *cfg, mt_kv_cache *kvc,
                            float *x, int l, int pos);
static int mt_qwen35_attn_layer(mt_gguf_file *f, const mt_cfg *cfg, mt_kv_cache *kvc,
                                float *x, int l, int pos);

#define MT_DQC_MAX   128          /* 旧的固定容量，仅作兼容保留 */
#define MT_DQC_MAX_HARD 4096      /* 扩容硬上限，防止异常模型把内存吃光 */
#define MT_DQC_NMAX  65536
typedef struct { const void *key; float *v; size_t n; } mt_dqc_entry;
static int tensor_file_bounds(mt_gguf_file *f, mt_gguf_tensor_info *ti, size_t need);
static int tensor_nbytes(mt_gguf_tensor_info *ti, size_t *out);
/* 条目表按需扩容：128 条对 24 层模型够，但层数多、张量种类多的模型会顶满，
   顶满后新张量就永远进不了缓存。这里改成扩容而不是淘汰——
   淘汰会 free 掉 deq_tensor_borrow 正在使用的指针（use-after-free）。 */
static mt_dqc_entry *g_dqc = NULL;
static int g_dqc_cnt = 0;
static int g_dqc_cap = 0;
static uint32_t *g_dqc_idx = NULL;
static int g_dqc_idx_cap = 0;
static pthread_rwlock_t g_dqc_mu = PTHREAD_RWLOCK_INITIALIZER;

static uint32_t dqc_hash(const void *key){
    uint64_t h = (uint64_t)(uintptr_t)key;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (uint32_t)h;
}

static int dqc_idx_insert_locked(const void *key, int idx){
    uint32_t cap = (uint32_t)g_dqc_idx_cap;
    uint32_t h = dqc_hash(key) & (cap - 1);
    while(g_dqc_idx[h]) h = (h + 1) & (cap - 1);
    g_dqc_idx[h] = (uint32_t)(idx + 1);
    return 0;
}

static int dqc_find_locked(const void *key){
    if(!g_dqc_idx_cap) return -1;
    uint32_t cap = (uint32_t)g_dqc_idx_cap;
    uint32_t h = dqc_hash(key) & (cap - 1);
    for(uint32_t p = 0; p < cap; p++){
        uint32_t v = g_dqc_idx[h];
        if(!v) return -1;
        if(g_dqc[v - 1].key == key) return (int)(v - 1);
        h = (h + 1) & (cap - 1);
    }
    return -1;
}

/* 需在持锁状态下调用；返回 0 成功，-1 扩容失败 */
static int dqc_reserve_locked(int need){
    if(need <= g_dqc_cap) return 0;
    if(need > MT_DQC_MAX_HARD) return -1;
    int ncap = g_dqc_cap ? g_dqc_cap : 64;
    while(ncap < need) ncap *= 2;
    if(ncap > MT_DQC_MAX_HARD) ncap = MT_DQC_MAX_HARD;
    int ni = g_dqc_idx_cap ? g_dqc_idx_cap : 128;
    while(ni < ncap * 2) ni *= 2;
    uint32_t *ip = (uint32_t*)calloc((size_t)ni, sizeof *ip);
    if(!ip) return -1;
    mt_dqc_entry *np = (mt_dqc_entry*)realloc(g_dqc, (size_t)ncap * sizeof *np);
    if(!np){ free(ip); return -1; }
    g_dqc = np;
    g_dqc_cap = ncap;
    free(g_dqc_idx);
    g_dqc_idx = ip;
    g_dqc_idx_cap = ni;
    for(int i = 0; i < g_dqc_cnt; i++) dqc_idx_insert_locked(g_dqc[i].key, i);
    return 0;
}

void mt_forward_deq_cache_clear(void){
    pthread_rwlock_wrlock(&g_dqc_mu);
    for(int i = 0; i < g_dqc_cnt; i++) free(g_dqc[i].v);
    g_dqc_cnt = 0;
    free(g_dqc);
    g_dqc = NULL;
    g_dqc_cap = 0;
    free(g_dqc_idx);
    g_dqc_idx = NULL;
    g_dqc_idx_cap = 0;
    pthread_rwlock_unlock(&g_dqc_mu);
}

static float *deq_tensor(mt_gguf_file *f, mt_gguf_tensor_info *t){
    if(!t) return NULL;
    if(t->n_dims < 1 || t->n_dims > 4) return NULL;
    int blck = mt_type_blck(t->type);
    int tsz  = mt_type_size(t->type);
    if(blck<=0||tsz<=0) return NULL;
    size_t n = 1;
    for(uint32_t i=0;i<t->n_dims;i++){
        if(t->dims[i] == 0 || n > (size_t)-1 / (size_t)t->dims[i]) return NULL;
        n *= (size_t)t->dims[i];
    }
    if(n % (size_t)blck != 0 || n > (size_t)0x7fffffffffffffff) return NULL;
    if((size_t)tsz > (size_t)-1 / (n / (size_t)blck)) return NULL;
    size_t bytes = (n / (size_t)blck) * (size_t)tsz;
    if(n > (size_t)-1 / sizeof(float)) return NULL;
    if(tensor_file_bounds(f, t, bytes) != 0) return NULL;
#ifndef MT_NO_DQC
    if(n <= MT_DQC_NMAX){
        pthread_rwlock_rdlock(&g_dqc_mu);
        int hit = dqc_find_locked((const void*)t);
        if(hit >= 0){
            float *cp = malloc(n*sizeof(float));
            if(cp) memcpy(cp, g_dqc[hit].v, n*sizeof(float));
            pthread_rwlock_unlock(&g_dqc_mu);
            return cp;
        }
        pthread_rwlock_unlock(&g_dqc_mu);
    }
#endif
    uint8_t *raw = malloc(bytes);
    float   *out = malloc(n*sizeof(float));
    if(!raw||!out){free(raw);free(out);return NULL;}
    const uint8_t *mm = mt_gguf_tensor_data(f,t);
    if(mm) memcpy(raw, mm, bytes);
    else if(mt_gguf_tensor_pread(f,t,raw,bytes)!=0){free(raw);free(out);return NULL;}
    if(mt_dequantize_row(t->type,raw,out,(int64_t)n)!=0){free(raw);free(out);return NULL;}
    free(raw);
#ifndef MT_NO_DQC
    if(n <= MT_DQC_NMAX){
        pthread_rwlock_wrlock(&g_dqc_mu);
        if(dqc_reserve_locked(g_dqc_cnt + 1) == 0){
            dqc_idx_insert_locked((const void*)t, g_dqc_cnt);
            g_dqc[g_dqc_cnt].key = (const void*)t;
            g_dqc[g_dqc_cnt].v   = out;
            g_dqc[g_dqc_cnt].n   = n;
            g_dqc_cnt++;
            pthread_rwlock_unlock(&g_dqc_mu);

            float *cp = malloc(n*sizeof(float));
            if(cp) memcpy(cp, out, n*sizeof(float));
            return cp;
        }
        pthread_rwlock_unlock(&g_dqc_mu);
    }
#endif
    return out;
}

/* 只读借用：直接返回反量化缓存内部指针，调用方**不得 free、不得写入**。
   返回 NULL 表示不可借用（张量过大/格式不支持），调用方应退回 deq_tensor。
   用途：每 token 都要用一次的 norm 权重，省掉一次 malloc+memcpy。 */
static const float *deq_tensor_borrow(mt_gguf_file *f, mt_gguf_tensor_info *t){
#ifndef MT_NO_DQC
    if(!f || !t) return NULL;
    if(t->n_dims < 1 || t->n_dims > 4) return NULL;
    size_t n = 1;
    for(uint32_t i = 0; i < t->n_dims; i++){
        if(t->dims[i] == 0 || n > (size_t)-1 / (size_t)t->dims[i]) return NULL;
        n *= (size_t)t->dims[i];
    }
    if(n == 0 || n > MT_DQC_NMAX) return NULL;
    pthread_rwlock_rdlock(&g_dqc_mu);
    int hit = dqc_find_locked((const void*)t);
    if(hit >= 0){
        const float *p = g_dqc[hit].v;
        pthread_rwlock_unlock(&g_dqc_mu);
        return p;
    }
    pthread_rwlock_unlock(&g_dqc_mu);

    int blck = mt_type_blck(t->type), tsz = mt_type_size(t->type);
    if(blck <= 0 || tsz <= 0 || (n % (size_t)blck) != 0) return NULL;
    size_t bytes = (n / (size_t)blck) * (size_t)tsz;
    if(tensor_file_bounds(f, t, bytes) != 0) return NULL;
    uint8_t *raw = malloc(bytes);
    float   *out = malloc(n * sizeof(float));
    if(!raw || !out){ free(raw); free(out); return NULL; }
    const uint8_t *mm = mt_gguf_tensor_data(f, t);
    if(mm) memcpy(raw, mm, bytes);
    else if(mt_gguf_tensor_pread(f, t, raw, bytes) != 0){ free(raw); free(out); return NULL; }
    if(mt_dequantize_row(t->type, raw, out, (int64_t)n) != 0){ free(raw); free(out); return NULL; }
    free(raw);
    pthread_rwlock_wrlock(&g_dqc_mu);
    if(dqc_reserve_locked(g_dqc_cnt + 1) == 0){
        dqc_idx_insert_locked((const void*)t, g_dqc_cnt);
        g_dqc[g_dqc_cnt].key = (const void*)t;
        g_dqc[g_dqc_cnt].v   = out;
        g_dqc[g_dqc_cnt].n   = n;
        g_dqc_cnt++;
        pthread_rwlock_unlock(&g_dqc_mu);
        return out;
    }
    pthread_rwlock_unlock(&g_dqc_mu);
    free(out);
    return NULL;
#else
    (void)f; (void)t;
    return NULL;
#endif
}

static const float *deq_ro(mt_gguf_file *f, mt_gguf_tensor_info *t, float **heap){
    *heap = NULL;
    const float *p = deq_tensor_borrow(f, t);
    if(p) return p;
    *heap = deq_tensor(f, t);
    return *heap;
}

static mt_gguf_tensor_info *find_norm2(mt_gguf_file *f, const char *a, const char *b){
    mt_gguf_tensor_info *t = mt_gguf_find_tensor(f, a);
    if(!t) t = mt_gguf_find_tensor(f, b);
    return t;
}

static int embed_row(mt_gguf_file *f, mt_gguf_tensor_info *te, int id, int n_embd, float *out){
    if(!te || te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd) return -1;
    if(id < 0 || id >= (int)te->dims[1]){ MT_LOG("[embed] id=%d out of range [0,%d)\n", id, (int)te->dims[1]); return -1; }
    int blck = mt_type_blck(te->type);
    int tsz  = mt_type_size(te->type);
    if(blck <= 0 || tsz <= 0 || n_embd % blck != 0) return -1;
    int blocks_per_row = n_embd / blck;
    size_t row_bytes = (size_t)blocks_per_row * (size_t)tsz;
    size_t total_bytes = 0;
    if(tensor_nbytes(te, &total_bytes) != 0) return -1;
    uint64_t row_off = (uint64_t)id * row_bytes;
    if(row_off > total_bytes || row_bytes > total_bytes - row_off) return -1;
    uint8_t *raw = malloc(row_bytes);
    if(!raw) return -1;
    const uint8_t *mm = mt_gguf_tensor_data(f,te);
    if(mm) memcpy(raw, mm + (size_t)id*row_bytes, row_bytes);
    else {
        if(mt_gguf_tensor_pread_at(f, te, raw, row_bytes, (uint64_t)id*row_bytes) != 0){ free(raw); return -1; }
    }
    int rc = mt_dequantize_row(te->type, raw, out, n_embd);
    free(raw);
    return rc;
}

/* 我的世界和泰拉瑞亚很好玩！有时间你可以试试 */

float *mt_forward_one(mt_gguf_file *f, const mt_cfg *cfg,
                      int token_id, int pos,
                      const float *kv_k, const float *kv_v, int n_kv){
    int n_embd   = cfg->n_embd;
    int n_heads  = cfg->n_heads;
    int n_kv_h   = cfg->n_kv_heads;
    int n_ff     = cfg->n_ff;
    int head_dim = cfg->head_dim;
    int kv_dim   = cfg->kv_dim;
    int vocab    = cfg->vocab_size;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te) return NULL;

    float *x   = malloc(n_embd*sizeof(float));
    float *h   = malloc(n_embd*sizeof(float));
    float *q   = malloc((size_t)n_heads*head_dim*sizeof(float));
    float *k   = malloc(kv_dim*sizeof(float));
    float *v   = malloc(kv_dim*sizeof(float));
    float *ao  = malloc((size_t)n_heads*head_dim*sizeof(float));
    float *gt  = malloc(n_ff*sizeof(float));
    float *up  = malloc(n_ff*sizeof(float));
    float *ffo = malloc(n_embd*sizeof(float));
    float *Kall = NULL, *Vall = NULL, *logits = NULL;
    float *te_batch = NULL;
    uint8_t *raw_buf = NULL;
    if(!x||!h||!q||!k||!v||!ao||!gt||!up||!ffo) goto fail;

    if(embed_row(f,te,token_id,n_embd,x)!=0) goto fail;
    { int bad=-1; for(int i=0;i<n_embd;i++) if(!isfinite(x[i])){ bad=i; break; }
      if(bad>=0){ MT_DIAG("[NaN] embedding x[%d]=%f\n", bad, x[bad]); goto fail; } }

    Kall = malloc((size_t)(n_kv+1)*kv_dim*sizeof(float));
    Vall = malloc((size_t)(n_kv+1)*kv_dim*sizeof(float));
    if(!Kall||!Vall) goto fail;
    if(n_kv>0 && kv_k) memcpy(Kall, kv_k, (size_t)n_kv*kv_dim*sizeof(float));
    if(n_kv>0 && kv_v) memcpy(Vall, kv_v, (size_t)n_kv*kv_dim*sizeof(float));

    char nm[64];
    for(int l=0;l<cfg->n_layers;l++){ mt_npu_set_cur_layer(l);

        snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
        float *w_an = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w_an) goto fail;
        mt_ref_rms_norm(h, x, w_an, n_embd, cfg->rms_eps);
        free(w_an);

        snprintf(nm,sizeof(nm),"blk.%d.attn_q.weight",l);
        float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, h, q, n_heads*head_dim, n_embd);
        free(w);

        snprintf(nm,sizeof(nm),"blk.%d.attn_k.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, h, k, kv_dim, n_embd);
        free(w);

        snprintf(nm,sizeof(nm),"blk.%d.attn_v.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, h, v, kv_dim, n_embd);
        free(w);

        double _sr0 = _now_ms();
        snprintf(nm,sizeof(nm),"blk.%d.attn_q.bias",l);
        { const float *b = deq_tensor_borrow(f, mt_gguf_find_tensor(f,nm));
          float *b_own = NULL;
          if(!b){ b_own = deq_tensor(f, mt_gguf_find_tensor(f,nm)); b = b_own; }
          if(b){ for(int i=0;i<n_heads*head_dim;i++) q[i]+=b[i]; }
          free(b_own); }
        snprintf(nm,sizeof(nm),"blk.%d.attn_k.bias",l);
        { const float *b = deq_tensor_borrow(f, mt_gguf_find_tensor(f,nm));
          float *b_own = NULL;
          if(!b){ b_own = deq_tensor(f, mt_gguf_find_tensor(f,nm)); b = b_own; }
          if(b){ for(int i=0;i<kv_dim;i++) k[i]+=b[i]; }
          free(b_own); }
        snprintf(nm,sizeof(nm),"blk.%d.attn_v.bias",l);
        { const float *b = deq_tensor_borrow(f, mt_gguf_find_tensor(f,nm));
          float *b_own = NULL;
          if(!b){ b_own = deq_tensor(f, mt_gguf_find_tensor(f,nm)); b = b_own; }
          if(b){ for(int i=0;i<kv_dim;i++) v[i]+=b[i]; }
          free(b_own); }

        mt_ref_rope_impl(q, k, n_heads, n_kv_h, head_dim, pos, cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);
        g_t_rope += _now_ms() - _sr0;

        memcpy(Kall + (size_t)n_kv*kv_dim, k, kv_dim*sizeof(float));
        memcpy(Vall + (size_t)n_kv*kv_dim, v, kv_dim*sizeof(float));

        if(mt_ref_attention(q, Kall, Vall, ao,
                            n_heads, n_kv_h, head_dim, n_kv+1)!=0) goto fail;

        snprintf(nm,sizeof(nm),"blk.%d.attn_output.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, ao, ffo, n_embd, n_heads*head_dim);
        free(w);
        for(int i=0;i<n_embd;i++) x[i] += ffo[i];
        { int bad=0; for(int i=0;i<n_embd;i++) if(!isfinite(x[i])){ bad=1; break; }
          if(bad){ MT_DIAG("[NaN] layer %d attn_out non-finite\n", l); goto fail; } }

        snprintf(nm,sizeof(nm),"blk.%d.ffn_norm.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_rms_norm(h, x, w, n_embd, cfg->rms_eps);
        free(w);
        { int bad=-1; for(int i=0;i<n_embd;i++) if(!isfinite(h[i])){ bad=i; break; }
          if(bad>=0){ MT_DIAG("[NaN] layer %d norm h[%d]=%f\n", l, bad, h[bad]); goto fail; } }

        snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, h, gt, n_ff, n_embd);
        free(w);

        snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, h, up, n_ff, n_embd);
        free(w);

        { double _se0 = _now_ms();
          mt_ref_silu(gt, n_ff);
          { float *restrict _g = gt;
          const float *restrict _u = up;
          for(int i=0;i<n_ff;i++) _g[i] *= _u[i]; }
          g_t_ele += _now_ms() - _se0; }

        snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        mt_ref_matvec(w, gt, ffo, n_embd, n_ff);
        free(w);
        for(int i=0;i<n_embd;i++) x[i] += ffo[i];
    }

    float *w_on = deq_tensor(f, mt_gguf_find_tensor(f,"output_norm.weight"));
    if(!w_on) goto fail;
    mt_ref_rms_norm(h, x, w_on, n_embd, cfg->rms_eps);
    free(w_on);

    if(g_mt_verbose){
      { double hnorm=0; for(int i=0;i<n_embd;i++) hnorm += (double)h[i]*h[i];
        double xnorm=0; for(int i=0;i<n_embd;i++) xnorm += (double)x[i]*x[i];
        MT_LOG("[norm] x=%.4f h=%.4f\n", sqrt(xnorm), sqrt(hnorm)); }

      { float _mn=h[0], _mx=h[0]; int _ami=0, _ani=0;
        for(int _i=1;_i<n_embd;_i++){ if(h[_i]>_mx){_mx=h[_i];_ami=_i;} if(h[_i]<_mn){_mn=h[_i];_ani=_i;} }
        MT_LOG("[h stats] min=%f@%d max=%f@%d\n", _mn, _ani, _mx, _ami); }
    }
    logits = malloc((size_t)vocab*sizeof(float));
    if(!logits) goto fail;
    int blck = mt_type_blck(te->type);
    int tsz  = mt_type_size(te->type);
    size_t row_bytes = (size_t)(n_embd/blck)*tsz;
    const uint8_t *te_mm = mt_gguf_tensor_data(f,te);
    int batch = 256;
    te_batch = malloc((size_t)batch*n_embd*sizeof(float));
    raw_buf = malloc((size_t)batch*row_bytes);
    if(!te_batch||!raw_buf) goto fail;
    for(int start=0; start<vocab; start+=batch){
        int end = start+batch; if(end>vocab) end=vocab;
        int bn = end-start;
        if(te_mm) memcpy(raw_buf, te_mm + (size_t)start*row_bytes, (size_t)bn*row_bytes);
        else {
            if(mt_gguf_tensor_pread_at(f, te, raw_buf, (size_t)bn*row_bytes, (uint64_t)start*row_bytes) != 0) goto fail;
        }

        if(mt_ref_matvec_quant(raw_buf, te->type, h, logits+start, bn, n_embd)!=0){

            if(mt_dequantize_row(te->type, raw_buf, te_batch, (int64_t)bn*n_embd)!=0) goto fail;
            mt_ref_matvec(te_batch, h, logits+start, bn, n_embd);
        }
    }
    free(te_batch); free(raw_buf);

    free(x);free(h);free(q);free(k);free(v);free(ao);free(gt);free(up);free(ffo);
    free(Kall); free(Vall);
    return logits;

fail:
    free(x);free(h);free(q);free(k);free(v);free(ao);free(gt);free(up);free(ffo);
    free(Kall); free(Vall); free(logits); free(te_batch); free(raw_buf);
    return NULL;
}

/* 运行时状态集中存放。当前仍是进程单实例，但读写都走 g_rt，
   今后要支持多实例只需替换 g_rt 的取用方式，不用再逐个改引用点。 */
typedef struct {
    int ngl;             /* 卸载到 GPU 的层数 */
    int current_layer;   /* 当前正在计算的层，供后端回调取用 */
    int force_f32;       /* 强制走 f32 参考实现 */
} mt_rt_state;
static mt_rt_state g_rt;

#define g_ngl           (g_rt.ngl)
#define g_current_layer (g_rt.current_layer)
#define g_force_f32     (g_rt.force_f32)
void mt_forward_set_ngl(int n){ g_ngl = n;
    if(n > 0 && !mt_gpu_ready())
        mt_log_emit("[gpu] requested ngl=%d but no usable GPU backend; falling back to CPU\n", n);
    MT_LOG("[forward] set_ngl(%d)->g_ngl=%d\n", n, g_ngl); }
void mt_forward_set_force_f32(int v){
    g_force_f32 = v;      /* ref 侧不再镜像保存，读取一律走 g_force_f32 */
}
int mt_forward_get_force_f32(void){ return g_force_f32; }

static int mt_q5r_mode(void);
static int mt_q5r_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                      const int8_t **out_qs, const uint16_t **out_d, size_t *out_row);
static int mt_q5r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group);
static int mt_q5n4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group);
static int mt_q4r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group);
static int mt_ffn4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group);
static int mt_dx4r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                        const uint8_t **out_blob, size_t *out_group);
static int mt_w4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                     const uint8_t **out_blob, size_t *out_group);
static int mt_w4_wants(const mt_gguf_tensor_info *ti);
static int mt_w4_mode(void);
static int mt_rr_ffn_on(void);
static int mt_dx4r_on(void) __attribute__((unused));
static double g_ffn4_rms = 0.0;
static double g_dx4_rms = 0.0;
static double g_dx4_e2 __attribute__((unused)) = 0.0, g_dx4_s2 __attribute__((unused)) = 0.0, g_dx4_min = 1e9, g_dx4_max = 0.0;
static double g_w4_rms = 0.0;
static double g_w4_e2 = 0.0, g_w4_s2 = 0.0, g_w4_min = 1e9, g_w4_max = 0.0;
static pthread_mutex_t g_ffn4_acc_mu = PTHREAD_MUTEX_INITIALIZER;

static mt_gguf_file *g_rr_file = NULL;

static double g_rr_min = 1e9, g_rr_max = 0.0, g_rr_sum = 0.0;
static int    g_rr_n = 0;

#if defined(__x86_64__) || defined(__i386__)
typedef struct { mt_gguf_file *f; const uint32_t *idx; int n; } mt_prerepack_job;
static void *mt_prerepack_worker(void *ud){
    mt_prerepack_job *j = (mt_prerepack_job*)ud;
    for(int k = 0; k < j->n; k++){
        mt_gguf_tensor_info *ti = &j->f->tensors[j->idx[k]];
        int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
        const void *W = mt_gguf_tensor_data(j->f, ti);
        int cp = 0;
        mt_dx_q4k_cache(W, ti->type, rows, cols, &cp);
    }
    return NULL;
}
#endif

void mt_forward_prerepack(mt_gguf_file *f){
    if(!f) return;
    g_rr_file = f;
#if defined(__x86_64__) || defined(__i386__)
    {
        int nth = 8;
        { int nc = (int)sysconf(_SC_NPROCESSORS_ONLN); if(nc > 0 && nc < 16) nth = nc; if(nth < 1) nth = 1; }
        uint64_t nt = f->tensor_count;
        uint32_t *order = (uint32_t*)malloc((size_t)nt * sizeof(uint32_t) + 4);
        uint64_t *wbytes = (uint64_t*)malloc((size_t)nt * sizeof(uint64_t) + 8);
        int ni = 0;
        if(order && wbytes){
            for(uint64_t i = 0; i < nt; i++){
                mt_gguf_tensor_info *ti = &f->tensors[i];
                if(!ti->name || ti->n_dims != 2 || !mt_dx_is(ti->type)) continue;
                int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
                if(cols <= 0 || rows <= 0) continue;
                order[ni] = (uint32_t)i;
                wbytes[ni] = (uint64_t)rows * (uint64_t)cols;
                ni++;
            }
            for(int a = 0; a < ni; a++){
                int mx = a;
                for(int b = a + 1; b < ni; b++) if(wbytes[b] > wbytes[mx]) mx = b;
                if(mx != a){
                    uint32_t ti2 = order[a]; order[a] = order[mx]; order[mx] = ti2;
                    uint64_t tb = wbytes[a]; wbytes[a] = wbytes[mx]; wbytes[mx] = tb;
                }
            }
        }
        mt_prerepack_job jobs[16];
        uint32_t *bucket[16] = {0};
        int bcnt[16] = {0};
        int nj = 0;
        if(ni > 0){
            if(nth > ni) nth = ni;
            for(int t = 0; t < nth; t++){
                bucket[t] = (uint32_t*)malloc((size_t)((ni + nth - 1) / nth) * sizeof(uint32_t));
                bcnt[t] = 0;
            }
            for(int a = 0; a < ni && bucket[0]; a++){
                int t = a % nth;
                if(!bucket[t]) continue;
                bucket[t][bcnt[t]++] = order[a];
            }
            for(int t = 0; t < nth; t++){
                if(!bucket[t] || bcnt[t] == 0) continue;
                jobs[nj].f = f; jobs[nj].idx = bucket[t]; jobs[nj].n = bcnt[t]; nj++;
            }
        }
        pthread_t th[16];
        int started[16];
        for(int t = 0; t < nj; t++){
            started[t] = (pthread_create(&th[t], NULL, mt_prerepack_worker, &jobs[t]) == 0);
            if(!started[t]) mt_prerepack_worker(&jobs[t]);
        }
        for(int t = 0; t < nj; t++) if(started[t]) pthread_join(th[t], NULL);
        for(int t = 0; t < nth; t++) if(bucket[t]) free(bucket[t]);
        free(order); free(wbytes);
    }
#endif
    int mode = mt_q5r_mode();
    if(mode == 0 && !mt_rr_ffn_on() && !mt_w4_mode() && !mt_dx4r_on()) return;
    if(mode == 3 || mt_dx4r_on()){
        struct timespec d0, d1; clock_gettime(CLOCK_MONOTONIC, &d0);
        size_t db = 0; int dn = 0;
        int have_out = (mt_gguf_find_tensor(f, "output.weight") != NULL);
        for(uint64_t i = 0; i < f->tensor_count; i++){
            mt_gguf_tensor_info *ti = &f->tensors[i];
            if(!ti->name || ti->n_dims != 2 || !mt_dx_is(ti->type)) continue;
            if(have_out && strncmp(ti->name, "token_embd", 10) == 0) continue;
            int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
            if(rows <= 0 || cols <= 0 || (cols % 32) || (rows % 4)) continue;
            const uint8_t *b4; size_t g4;
            if(mt_dx4r4_get(f, ti, rows, cols, &b4, &g4) == 0){ db += ti->q5r_bytes; dn++; }
        }
        clock_gettime(CLOCK_MONOTONIC, &d1);
        if(dn > 0)
            mt_log_emit("[dx4r] int4 4-row: %d tensors, +%.1f MB, rms %.2f/%.2f/%.2f%%, %.0f ms\n", dn,
                        (double)db / 1048576.0, g_dx4_min * 100.0, g_dx4_rms, g_dx4_max * 100.0,
                        (d1.tv_sec - d0.tv_sec) * 1e3 + (d1.tv_nsec - d0.tv_nsec) / 1e6);
    }
    if(mt_w4_mode()){
        struct timespec w0, w1; clock_gettime(CLOCK_MONOTONIC, &w0);
        size_t wb = 0; int wn = 0;
        for(uint64_t i = 0; i < f->tensor_count; i++){
            mt_gguf_tensor_info *ti = &f->tensors[i];
            if(!mt_w4_wants(ti)) continue;
            int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
            const uint8_t *b4; size_t g4;
            if(mt_w4_get(f, ti, rows, cols, &b4, &g4) == 0){ wb += ti->q5r_bytes; wn++; }
        }
        clock_gettime(CLOCK_MONOTONIC, &w1);
        if(wn > 0)
            mt_log_emit("[w4] int4 4-row: %d tensors, +%.1f MB, rms %.2f/%.2f/%.2f%%, %.0f ms\n", wn,
                        (double)wb / 1048576.0, g_w4_min, g_w4_rms, g_w4_max,
                        (w1.tv_sec - w0.tv_sec) * 1e3 + (w1.tv_nsec - w0.tv_nsec) / 1e6);
    }
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t total = 0; int n = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        if(mode == 0) continue;
        if(!ti->name || ti->type != MT_GGML_TYPE_Q5_0 || ti->n_dims != 2) continue;
        int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
        if(rows <= 0 || cols <= 0 || (cols % 32)) continue;
        const uint8_t *b4; const int8_t *qs; const uint16_t *ds; size_t g = 0, rb = 0;
        int ok = (mode == 3) ? (mt_q4r4_get(f, ti, rows, cols, &b4, &g) == 0)
               : (mode == 4) ? (mt_q5n4_get(f, ti, rows, cols, &b4, &g) == 0)
               : (mode == 2) ? (mt_q5r4_get(f, ti, rows, cols, &b4, &g) == 0)
                             : (mt_q5r_get(f, ti, rows, cols, &qs, &ds, &rb) == 0);
        if(ok){ total += ti->q5r_bytes; n++; }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    {
        long rss = 0, maj = 0;
        FILE *fp = fopen("/proc/self/statm", "r");
        if(fp){ long tot = 0; if(fscanf(fp, "%ld %ld", &tot, &rss) != 2) rss = 0; fclose(fp); }
        fp = fopen("/proc/self/stat", "r");
        if(fp){
            char buf[1024];
            if(fgets(buf, sizeof buf, fp)){
                char *p2 = strrchr(buf, ')');
                if(p2){
                    long minflt = 0, cminflt = 0, majflt = 0;
                    if(sscanf(p2 + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %ld %ld %ld",
                              &minflt, &cminflt, &majflt) == 3) maj = majflt;
                }
            }
            fclose(fp);
        }
        mt_log_emit("[q5r] rss=%.0f MB majflt=%ld\n",
                    (double)rss * 4096.0 / (1024.0 * 1024.0), maj);
    }
    if(n > 0)
    mt_log_emit("[q5r] prerepack %d tensors, +%.1f MB, %.0f ms\n", n,
           (double)total / (1024.0 * 1024.0),
           (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
    if(mt_rr_ffn_on()){
        struct timespec s0, s1; clock_gettime(CLOCK_MONOTONIC, &s0);
        size_t fb = 0; int fn = 0;
        for(uint64_t i = 0; i < f->tensor_count; i++){
            mt_gguf_tensor_info *ti = &f->tensors[i];
            if(!ti->name || ti->type != MT_GGML_TYPE_Q6_K || ti->n_dims != 2) continue;
            int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
            const uint8_t *b4; size_t g4;
            if(mt_ffn4_get(f, ti, rows, cols, &b4, &g4) == 0){ fb += ti->q5r_bytes; fn++; }
        }
        clock_gettime(CLOCK_MONOTONIC, &s1);
        mt_log_emit("[ffn4] ffn_down int4: %d tensors, +%.1f MB, rms %.2f%%, %.0f ms\n", fn,
                    (double)fb / 1048576.0, g_ffn4_rms,
                    (s1.tv_sec - s0.tv_sec) * 1e3 + (s1.tv_nsec - s0.tv_nsec) / 1e6);
    }
    if(mode == 3 && g_rr_n > 0)
        mt_log_emit("[q4r] requant rms min/avg/max = %.2f%% / %.2f%% / %.2f%% (%d tensors, -dev 看逐个)\n",
                    g_rr_min, g_rr_sum / g_rr_n, g_rr_max, g_rr_n);
    (void)total;
}

static int mt_q5r_emb(void){
    static int v = -1;
    if(v < 0){ const char *e = getenv("MT_Q5R_EMB"); v = !(e && e[0] == '0'); }
    return v;
}
static int mt_q5r_skip(const mt_gguf_tensor_info *ti){
    if(!ti || !ti->name) return 1;
    if(strstr(ti->name, "token_embd") && !mt_q5r_emb()) return 1;
    return 0;
}

static int mt_w4_mode(void){
    static int v = -1;
    if(v < 0){
        const char *e = getenv("MT_W4");
        int m = e ? atoi(e) : 0;
        if(m < 0 || m > 2) m = 0;
        v = m;
        if(v > 0) mt_log_emit("[w4] mode=%d (%s) int4 4-row\n", v, v == 1 ? "ffn" : "all");
    }
    return v;
}

static int mt_w4_type_ok(unsigned t){
    switch(t){
    case MT_GGML_TYPE_F32: case MT_GGML_TYPE_F16: case MT_GGML_TYPE_BF16:
    case MT_GGML_TYPE_Q4_0: case MT_GGML_TYPE_Q4_1:
    case MT_GGML_TYPE_Q5_0: case MT_GGML_TYPE_Q5_1: case MT_GGML_TYPE_Q8_0:
    case MT_GGML_TYPE_Q2_K: case MT_GGML_TYPE_Q3_K: case MT_GGML_TYPE_Q4_K:
    case MT_GGML_TYPE_Q5_K: case MT_GGML_TYPE_Q6_K:
        return 1;
    default:
        return 0;
    }
}

static int mt_w4_wants(const mt_gguf_tensor_info *ti){
    int m = mt_w4_mode();
    if(m <= 0 || !ti || !ti->name || ti->n_dims != 2) return 0;
    if(!strstr(ti->name, ".weight")) return 0;
    if(strstr(ti->name, "norm") || strstr(ti->name, "conv")) return 0;
    if(!strcmp(ti->name, "output.weight")) return 0;
    if(m == 1 && !strstr(ti->name, "ffn_")) return 0;
    if(!mt_w4_type_ok(ti->type)) return 0;
    int cols = (int)ti->dims[0], rows = (int)ti->dims[1];
    if(rows <= 0 || cols <= 0 || (cols % 32) || (rows % 4)) return 0;
    return 1;
}

typedef struct { void *ctx; void (*fn)(void*, int); int g0, g1; } mt_par_arg;
static void *mt_par_one(void *p){
    mt_par_arg *a = (mt_par_arg*)p;
    for(int g = a->g0; g < a->g1; g++) a->fn(a->ctx, g);
    return NULL;
}
static void mt_par_groups(int n, void (*fn)(void*, int), void *ctx){
    int nt = 4;
    { const char *e = getenv("MT_RR_THREADS"); if(e && e[0]) nt = atoi(e); }
    if(nt < 1) nt = 1;
    if(nt > 8) nt = 8;
    if(n < 16 || nt == 1){ for(int g = 0; g < n; g++) fn(ctx, g); return; }
    if(nt > n) nt = n;
    pthread_t th[8]; mt_par_arg ar[8]; int live[8];
    int per = (n + nt - 1) / nt, i;
    for(i = 0; i < nt; i++){
        ar[i].ctx = ctx; ar[i].fn = fn;
        ar[i].g0 = i * per; ar[i].g1 = (i + 1) * per; if(ar[i].g1 > n) ar[i].g1 = n;
        live[i] = 0;
        if(ar[i].g0 < ar[i].g1 && pthread_create(&th[i], NULL, mt_par_one, &ar[i]) == 0) live[i] = 1;
    }
    for(i = 0; i < nt; i++){
        if(live[i]) pthread_join(th[i], NULL);
        else for(int g = ar[i].g0; g < ar[i].g1; g++) fn(ctx, g);
    }
}

static int g_q5r_force = -1;

static int mt_q5r_mode(void){
    static int m = -1;
    if(g_q5r_force >= 0) return g_q5r_force;
    if(m < 0){
        const char *e = getenv("MT_Q5R");
        m = e ? atoi(e) : 4;
        if(m < 0 || m > 4) m = 4;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
        mt_log_emit("[q5r] mode=%d (%s) kernel=%s hw_dotprod=%d\n", m,
                    m == 3 ? "int4 4-row" : (m == 4 ? "q5_0 4-row" : (m == 2 ? "int8 4-row" : (m == 1 ? "int8 row" : "original q5_0"))),
#if defined(__ARM_FEATURE_DOTPROD)
                    "sdot"
#else
                    "vmull"
#endif
                    , mt_arm_hw_dotprod());
#else
        if(!e) m = 0;
        if(m > 0)
            mt_log_emit("[q5r] mode=%d (%s) kernel=x86\n", m,
                        m == 3 ? "int4 4-row" : (m == 4 ? "q5_0 4-row" : (m == 2 ? "int8 4-row" : (m == 1 ? "int8 row" : "original q5_0"))));
#endif
    }
    return m;
}

static int mt_q5r_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                      const int8_t **out_qs, const uint16_t **out_d, size_t *out_row){
    if(out_qs) *out_qs = NULL;
    if(out_d)  *out_d  = NULL;
    if(out_row) *out_row = 0;
    int mode = mt_q5r_mode();
    if(mode != 1 || !ti || ti->type != MT_GGML_TYPE_Q5_0 || mt_q5r_skip(ti)) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32)) return -1;
    int nblk = cols / 32;
    size_t row_bytes = (size_t)nblk * 32;
    size_t qs_bytes  = (size_t)rows * row_bytes;
    size_t d_bytes   = (size_t)rows * (size_t)nblk * sizeof(uint16_t);
    size_t total     = qs_bytes + d_bytes;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_qs = (const int8_t*)ti->q5r_cache;
        *out_d  = (const uint16_t*)((uint8_t*)ti->q5r_cache + qs_bytes);
        *out_row = row_bytes;
        return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    if(!src) return -1;
    uint8_t *blob = (uint8_t*)malloc(total);
    if(!blob) return -1;
    int8_t   *qs = (int8_t*)blob;
    uint16_t *ds = (uint16_t*)(blob + qs_bytes);
    size_t src_row = (size_t)nblk * 22;
    for(int r = 0; r < rows; r++)
        mt_repack_q5_0_row(src + (size_t)r * src_row, qs + (size_t)r * row_bytes,
                           ds + (size_t)r * nblk, nblk);

    {
        block_q8_0 *a = (block_q8_0*)malloc((size_t)nblk * sizeof(block_q8_0));
        float *ad = (float*)malloc((size_t)nblk * sizeof(float));
        int ok = (a && ad);
        if(ok){
            unsigned s_ = 123456789u;
            for(int i = 0; i < nblk; i++){
                a[i].d = fp32_to_fp16(0.01f);
                for(int j = 0; j < 32; j++){
                    s_ = s_ * 1103515245u + 12345u;
                    a[i].qs[j] = (int8_t)((int)((s_ >> 16) % 200u) - 100);
                }
                ad[i] = fp16_to_fp32(a[i].d);
            }
            for(int k = 0; k < 2 && ok; k++){
                int r = (rows > 1) ? (k * (rows - 1)) : 0;
                float ref = mt_vec_dot_q5_0_q8_0((const block_q5_0*)(src + (size_t)r * src_row), a, nblk);
                float got = mt_dot_q5r_q8_0(qs + (size_t)r * row_bytes,
                                            ds + (size_t)r * nblk, a, ad, nblk);
                float tol = 1e-3f * (ref < 0 ? -ref : ref) + 1e-3f;
                if(!(fabsf(got - ref) <= tol)){
                    ok = 0;
                    mt_log_emit("[q5r] self-check failed (row %d: ref %.6f got %.6f), falling back\n",
                                r, (double)ref, (double)got);
                }
            }
        }
        free(a); free(ad);
        if(!ok){ free(blob); return -1; }
    }
    ti->q5r_cache = blob; ti->q5r_bytes = total;
    MT_LOG("[q5r] repacked %s rows=%d cols=%d (+%.1f MB)\n", ti->name, rows, cols,
           (double)total / (1024.0 * 1024.0));
    *out_qs = qs; *out_d = ds; *out_row = row_bytes;
    return 0;

}

static int mt_q5r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
    int mode = mt_q5r_mode();
    if(mode != 2 || !ti || ti->type != MT_GGML_TYPE_Q5_0 || mt_q5r_skip(ti)) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32)) return -1;
    int nblk = cols / 32;
    int rows4 = (rows + 3) & ~3;
    size_t group = (size_t)nblk * MT_Q5R4_BLK;
    size_t total = (size_t)(rows4 / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    if(!src) return -1;
    uint8_t *blob = (uint8_t*)malloc(total);
    if(!blob) return -1;
    size_t src_row = (size_t)nblk * 22;
    for(int g = 0; g < rows4 / 4; g++){
        int r0 = g * 4, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        if(r1 >= rows) r1 = rows - 1;
        if(r2 >= rows) r2 = rows - 1;
        if(r3 >= rows) r3 = rows - 1;
        mt_repack_q5_0_4rows(src + (size_t)r0 * src_row, src + (size_t)r1 * src_row,
                             src + (size_t)r2 * src_row, src + (size_t)r3 * src_row,
                             blob + (size_t)g * group, nblk);
    }
    {
        block_q8_0 *a = (block_q8_0*)malloc((size_t)nblk * sizeof(block_q8_0));
        float *ad = (float*)malloc((size_t)nblk * sizeof(float));
        int ok = (a && ad);
        if(ok){
            unsigned s_ = 987654321u;
            for(int i = 0; i < nblk; i++){
                a[i].d = fp32_to_fp16(0.01f);
                for(int j = 0; j < 32; j++){
                    s_ = s_ * 1103515245u + 12345u;
                    a[i].qs[j] = (int8_t)((int)((s_ >> 16) % 200u) - 100);
                }
                ad[i] = fp16_to_fp32(a[i].d);
            }
            float o[4];
            mt_dot_q5r4_q8_0(blob, a, ad, nblk, o);
            for(int k = 0; k < 4 && ok; k++){
                float ref = mt_vec_dot_q5_0_q8_0((const block_q5_0*)(src + (size_t)k * src_row), a, nblk);
                float tol = 1e-3f * (ref < 0 ? -ref : ref) + 1e-3f;
                if(!(fabsf(o[k] - ref) <= tol)){
                    ok = 0;
                    mt_log_emit("[q5r4] self-check failed (row %d: ref %.6f got %.6f), falling back\n",
                                k, (double)ref, (double)o[k]);
                }
            }
        }
        free(a); free(ad);
        if(!ok){ free(blob); return -1; }
    }
    ti->q5r_cache = blob; ti->q5r_bytes = total;
    MT_LOG("[q5r4] repacked %s rows=%d cols=%d (+%.1f MB)\n", ti->name, rows, cols,
           (double)total / (1024.0 * 1024.0));
    *out_blob = blob; *out_group = group;
    return 0;

}

static int mt_q5n4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
    int mode = mt_q5r_mode();
    if(mode != 4 || !ti || ti->type != MT_GGML_TYPE_Q5_0 || mt_q5r_skip(ti)) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32)) return -1;
    int nblk = cols / 32;
    int rows4 = (rows + 3) & ~3;
    size_t group = (size_t)nblk * MT_Q5N4_BLK;
    size_t total = (size_t)(rows4 / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    if(!src) return -1;
    uint8_t *blob = (uint8_t*)malloc(total);
    if(!blob) return -1;
    size_t src_row = (size_t)nblk * 22;
    for(int g = 0; g < rows4 / 4; g++){
        int r0 = g * 4, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        if(r1 >= rows) r1 = rows - 1;
        if(r2 >= rows) r2 = rows - 1;
        if(r3 >= rows) r3 = rows - 1;
        mt_repack_q5_0_4rows_nat(src + (size_t)r0 * src_row, src + (size_t)r1 * src_row,
                             src + (size_t)r2 * src_row, src + (size_t)r3 * src_row,
                             blob + (size_t)g * group, nblk);
    }
    {
        block_q8_0 *a = (block_q8_0*)malloc((size_t)nblk * sizeof(block_q8_0));
        float *ad = (float*)malloc((size_t)nblk * sizeof(float));
        int ok = (a && ad);
        if(ok){
            unsigned s_ = 987654321u;
            for(int i = 0; i < nblk; i++){
                a[i].d = fp32_to_fp16(0.01f);
                for(int j = 0; j < 32; j++){
                    s_ = s_ * 1103515245u + 12345u;
                    a[i].qs[j] = (int8_t)((int)((s_ >> 16) % 200u) - 100);
                }
                ad[i] = fp16_to_fp32(a[i].d);
            }
            float o[4];
            mt_dot_q5n4_q8_0(blob, a, ad, nblk, o);
            for(int k = 0; k < 4 && ok; k++){
                float ref = mt_vec_dot_q5_0_q8_0((const block_q5_0*)(src + (size_t)k * src_row), a, nblk);
                float tol = 1e-3f * (ref < 0 ? -ref : ref) + 1e-3f;
                if(!(fabsf(o[k] - ref) <= tol)){
                    ok = 0;
                    mt_log_emit("[q5r4] self-check failed (row %d: ref %.6f got %.6f), falling back\n",
                                k, (double)ref, (double)o[k]);
                }
            }
        }
        free(a); free(ad);
        if(!ok){ free(blob); return -1; }
    }
    ti->q5r_cache = blob; ti->q5r_bytes = total;
    MT_LOG("[q5r4] repacked %s rows=%d cols=%d (+%.1f MB)\n", ti->name, rows, cols,
           (double)total / (1024.0 * 1024.0));
    *out_blob = blob; *out_group = group;
    return 0;

}

typedef struct { const uint8_t *src; size_t src_row; uint8_t *blob; size_t group;
                 int rows, nblk; } mt_rr_job;
static void mt_q4r4_repack_slice(void *ctxp, int g){
    mt_rr_job *j = (mt_rr_job*)ctxp;
    int r0 = g * 4, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
    if(r1 >= j->rows) r1 = j->rows - 1;
    if(r2 >= j->rows) r2 = j->rows - 1;
    if(r3 >= j->rows) r3 = j->rows - 1;
    mt_repack_q5_0_4rows_4bit(j->src + (size_t)r0 * j->src_row, j->src + (size_t)r1 * j->src_row,
                              j->src + (size_t)r2 * j->src_row, j->src + (size_t)r3 * j->src_row,
                              j->blob + (size_t)g * j->group, j->nblk);
}

static int g_ffn4_force = -1;
static int mt_rr_ffn_on(void){
    int f = __atomic_load_n(&g_ffn4_force, __ATOMIC_RELAXED);
    if(f >= 0) return f;
    static int v = -1;
    if(v < 0){ const char *e = getenv("MT_RR_FFN"); v = e ? atoi(e) : 0; }
    return v;
}

typedef struct { mt_gguf_file *f; mt_gguf_tensor_info *ti;
                 int cols; size_t group; uint8_t *dst;
                 double acc[32]; int fail;    } mt_ffn4_job;

static void mt_ffn4_rows(void *ctx, int tid, int g0, int g1){
    (void)tid;
    mt_ffn4_job *j = (mt_ffn4_job*)ctx;
    const uint8_t *base = mt_gguf_tensor_data(j->f, j->ti);
    int blck = mt_type_blck(j->ti->type), tsz = mt_type_size(j->ti->type);
    if(!base || blck <= 0 || tsz <= 0){ j->fail = 1; return; }
    size_t need = (size_t)4 * (size_t)j->cols;
    float *tb = (float*)malloc(need * sizeof(float));
    if(!tb){ j->fail = 1; return; }
    size_t rstride = (size_t)(j->cols / blck) * (size_t)tsz;
    for(int g = g0; g < g1; g++){
        for(int r = 0; r < 4; r++)
            mt_dequantize_row_neon(j->ti->type, base + (size_t)(g * 4 + r) * rstride,
                                   tb + (size_t)r * j->cols, j->cols);
        double e2 = 0.0, s2 = 0.0;
        mt_repack_f32_4rows_4bit(tb, tb + j->cols, tb + 2 * (size_t)j->cols,
                                 tb + 3 * (size_t)j->cols,
                                 j->dst + (size_t)g * j->group, j->cols, &e2, &s2);
        pthread_mutex_lock(&g_ffn4_acc_mu);
        j->acc[0] += e2; j->acc[1] += s2;
        pthread_mutex_unlock(&g_ffn4_acc_mu);
    }
    free(tb);
}

static int mt_ffn4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
    if(!mt_rr_ffn_on() || !ti || ti->type != MT_GGML_TYPE_Q6_K) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32) || (rows % 4)) return -1;
    size_t group = (size_t)(cols / 32) * MT_Q4R4_BLK;
    size_t total = (size_t)(rows / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    uint8_t *dst = (uint8_t*)malloc(total);
    if(!dst) return -1;
    mt_ffn4_job jb;
    memset(&jb, 0, sizeof(jb));
    jb.f = f; jb.ti = ti; jb.cols = cols; jb.group = group; jb.dst = dst;
    mt_ref_parallel(mt_ffn4_rows, &jb, rows / 4);
    if(jb.fail){ free(dst); return -1; }
    double e2 = jb.acc[0], s2 = jb.acc[1];
    if(s2 > 0.0) g_ffn4_rms = sqrt(e2 / s2) * 100.0;
    ti->q5r_cache = dst; ti->q5r_bytes = total;
    *out_blob = dst; *out_group = group;
    return 0;

}

static int mt_w4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                     const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
    if(!mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32) || (rows % 4)) return -1;
    size_t group = (size_t)(cols / 32) * MT_Q4R4_BLK;
    size_t total = (size_t)(rows / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    uint8_t *dst = (uint8_t*)malloc(total);
    if(!dst) return -1;
    mt_ffn4_job jb;
    memset(&jb, 0, sizeof(jb));
    jb.f = f; jb.ti = ti; jb.cols = cols; jb.group = group; jb.dst = dst;
    mt_ref_parallel(mt_ffn4_rows, &jb, rows / 4);
    if(jb.fail){ free(dst); return -1; }
    double e2 = jb.acc[0], s2 = jb.acc[1];
    if(s2 > 0.0){
        double r = sqrt(e2 / s2) * 100.0;
        g_w4_e2 += e2; g_w4_s2 += s2;
        if(r < g_w4_min) g_w4_min = r;
        if(r > g_w4_max) g_w4_max = r;
        if(g_w4_s2 > 0.0) g_w4_rms = sqrt(g_w4_e2 / g_w4_s2) * 100.0;
    }
    ti->q5r_cache = dst; ti->q5r_bytes = total;
    *out_blob = dst; *out_group = group;
    MT_LOG("[w4] repacked %s rows=%d cols=%d (+%.1f MB)\n", ti->name, rows, cols,
           (double)total / (1024.0 * 1024.0));
    return 0;
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
static int mt_dx4r_on(void){
    static int v = -1;
    if(v < 0){
        const char *e = getenv("MT_NO_DX4R");
        v = !(e && e[0] == '1');
    }
    return v;
}

static int mt_dx4r_attn_on(void){
    static int v = -1;
    if(v < 0){ const char *e = getenv("MT_DX4R_ATTN"); v = (e && e[0] == '1'); }
    return v;
}

static double mt_dx4r_maxrms(void){
    static double v = -1.0;
    if(v < 0.0){
        const char *e = getenv("MT_DX4R_MAXRMS");
        v = e ? atof(e) / 100.0 : 0.0;
    }
    return v;
}

static int mt_dx4r_skip(const mt_gguf_tensor_info *ti){
    if(!ti || !ti->name) return 1;
    if(mt_dx4r_attn_on()) return 0;
    if(strstr(ti->name, "attn")) return 1;
    return 0;
}
#else
static int mt_dx4r_on(void){ return 0; }
static __attribute__((unused)) int mt_dx4r_attn_on(void){ return 0; }
static __attribute__((unused)) double mt_dx4r_maxrms(void){ return 0.0; }
static __attribute__((unused)) int mt_dx4r_skip(const mt_gguf_tensor_info *ti){ (void)ti; return 1; }
#endif

static int mt_dx4r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                        const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
    (void)f;(void)ti;(void)rows;(void)cols; return -1;
#else
    if(!ti || !mt_dx_is(ti->type)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32) || (rows % 4)) return -1;
    size_t group = (size_t)(cols / 32) * MT_Q4R4_BLK;
    size_t total = (size_t)(rows / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(!mt_dx4r_on()) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(mt_dx4r_skip(ti)) return -1;
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    uint8_t *dst = (uint8_t*)malloc(total);
    if(!dst) return -1;
    mt_ffn4_job jb;
    memset(&jb, 0, sizeof(jb));
    jb.f = f; jb.ti = ti; jb.cols = cols; jb.group = group; jb.dst = dst;
    mt_ref_parallel(mt_ffn4_rows, &jb, rows / 4);
    if(jb.fail){ free(dst); return -1; }
    double e2 = jb.acc[0], s2 = jb.acc[1];
    if(s2 > 0.0){
        double r = sqrt(e2 / s2);
        double lim = mt_dx4r_maxrms();
        if(lim > 0.0 && r > lim && strstr(ti->name, "attn")){ free(dst); return -1; }
        g_dx4_e2 += e2; g_dx4_s2 += s2;
        if(r < g_dx4_min) g_dx4_min = r;
        if(r > g_dx4_max) g_dx4_max = r;
        if(g_dx4_s2 > 0.0) g_dx4_rms = sqrt(g_dx4_e2 / g_dx4_s2) * 100.0;
    }
    ti->q5r_cache = dst; ti->q5r_bytes = total;
    *out_blob = dst; *out_group = group;
    return 0;
#endif
}

static int mt_q4r4_get(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols,
                       const uint8_t **out_blob, size_t *out_group){
    if(out_blob) *out_blob = NULL;
    if(out_group) *out_group = 0;
    if(mt_q5r_mode() != 3 || !ti || ti->type != MT_GGML_TYPE_Q5_0 || mt_q5r_skip(ti)) return -1;
    if(mt_w4_wants(ti)) return -1;
    if(rows <= 0 || cols <= 0 || (cols % 32)) return -1;
    int nblk = cols / 32;
    int rows4 = (rows + 3) & ~3;
    size_t group = (size_t)nblk * MT_Q4R4_BLK;
    size_t total = (size_t)(rows4 / 4) * group;
    if(total == 0) return -1;
    if(ti->q5r_cache && ti->q5r_bytes == total){
        *out_blob = (const uint8_t*)ti->q5r_cache; *out_group = group; return 0;
    }
    if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    if(!src) return -1;
    uint8_t *blob = (uint8_t*)malloc(total);
    if(!blob) return -1;
    size_t src_row = (size_t)nblk * 22;
    {
        mt_rr_job jb = { src, src_row, blob, group, rows, nblk };
        mt_par_groups(rows4 / 4, mt_q4r4_repack_slice, &jb);
    }
    {
        block_q8_0 *a = (block_q8_0*)malloc((size_t)nblk * sizeof(block_q8_0));
        float *ad = (float*)malloc((size_t)nblk * sizeof(float));
        float *af = (float*)malloc((size_t)cols * sizeof(float));
        float *qh = (float*)malloc((size_t)cols * sizeof(float));
        float *q4 = (float*)malloc((size_t)cols * sizeof(float));
        int ok = (a && ad && af && qh && q4);
        if(ok){
            unsigned s_ = 24681357u;
            for(int i = 0; i < nblk; i++){
                a[i].d = fp32_to_fp16(0.01f);
                for(int j = 0; j < 32; j++){
                    s_ = s_ * 1103515245u + 12345u;
                    a[i].qs[j] = (int8_t)((int)((s_ >> 16) % 200u) - 100);
                }
                ad[i] = fp16_to_fp32(a[i].d);
                for(int j = 0; j < 32; j++) af[i*32 + j] = (float)a[i].qs[j] * ad[i];
            }
            float o[4];
            mt_dot_q4r4_q8_0(blob, a, ad, nblk, o);
            for(int k = 0; k < 4 && ok; k++){
                mt_dequant_q4r4_row(blob, group, k, q4, cols);
                float ref = 0.f;
                for(int j = 0; j < cols; j++) ref += q4[j] * af[j];
                float tol = 1e-3f * (ref < 0 ? -ref : ref) + 1e-3f;
                if(!(fabsf(o[k] - ref) <= tol)){
                    ok = 0;
                    mt_log_emit("[q4r] self-check failed (row %d: ref %.6f got %.6f), falling back\n",
                                k, (double)ref, (double)o[k]);
                }
            }
            if(ok){

                mt_dequant_q4r4_row(blob, group, 0, q4, cols);
                mt_dequantize_row(MT_GGML_TYPE_Q5_0, src, qh, cols);
                float e2 = 0.f, r2 = 0.f;
                for(int j = 0; j < cols; j++){
                    float df = q4[j] - qh[j];
                    e2 += df * df; r2 += qh[j] * qh[j];
                }
                float rel = (r2 > 0.f) ? sqrtf(e2 / r2) : 0.f;
                double pc = (double)rel * 100.0;
                if(pc < g_rr_min) g_rr_min = pc;
                if(pc > g_rr_max) g_rr_max = pc;
                g_rr_sum += pc; g_rr_n++;
                { extern int g_mt_dev, g_mt_verbose;
                  if(g_mt_dev || g_mt_verbose)
                      mt_log_emit("[q4r] requant rms=%.2f%% (%s, %d cols)\n",
                                  pc, ti->name, cols); }
            }
        }
        free(a); free(ad); free(af); free(qh); free(q4);
        if(!ok){ free(blob); return -1; }
    }
    ti->q5r_cache = blob; ti->q5r_bytes = total;
    MT_LOG("[q4r] repacked %s rows=%d cols=%d (+%.1f MB, int4)\n", ti->name, rows, cols,
           (double)total / (1024.0 * 1024.0));
    *out_blob = blob; *out_group = group;
    return 0;

}

int mt_forward_set_q5r_mode(int m){
    if(m < 0 || m > 3) return -1;
    if(m == mt_q5r_mode()) return 0;
    g_q5r_force = m;
    if(g_rr_file){
        for(uint64_t i = 0; i < g_rr_file->tensor_count; i++){
            mt_gguf_tensor_info *ti = &g_rr_file->tensors[i];
            if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
        }
    }
    mt_log_emit("[q5r] switched to -Rr %dbit, caches dropped (next token rebuilds)\n",
                m == 3 ? 4 : 5);
    return 0;
}

int mt_forward_set_rrffn(int on){
    on = on ? 1 : 0;
    if(on == mt_rr_ffn_on()) return 0;
    __atomic_store_n(&g_ffn4_force, on, __ATOMIC_RELAXED);
    if(g_rr_file){
        for(uint64_t i = 0; i < g_rr_file->tensor_count; i++){
            mt_gguf_tensor_info *ti = &g_rr_file->tensors[i];
            if(ti->q5r_cache && !ti->q5r_borrowed){ free(ti->q5r_cache); }
    ti->q5r_cache = NULL; ti->q5r_bytes = 0; ti->q5r_borrowed = 0;
        }
    }
    mt_log_emit("[ffn4] switched to -Rrffn %s\n", on ? "4bit" : "5bit");
    return 0;
}

static int mt_q4_cache_get(mt_gguf_file *f, mt_gguf_tensor_info *ti,
                           int rows, int cols, const void **out_w, unsigned *out_type);
static int tensor_file_bounds(mt_gguf_file *f, mt_gguf_tensor_info *ti, size_t need){
    return mt_gguf_tensor_bounds(f, ti, need);
}

static int tensor_nbytes(mt_gguf_tensor_info *ti, size_t *out){
    if(!ti || !out || ti->n_dims < 1 || ti->n_dims > 4) return -1;
    int blck = mt_type_blck(ti->type);
    int tsz  = mt_type_size(ti->type);
    if(blck <= 0 || tsz <= 0) return -1;
    size_t n = 1;
    for(uint32_t i = 0; i < ti->n_dims; i++){
        if(ti->dims[i] == 0 || n > (size_t)-1 / (size_t)ti->dims[i]) return -1;
        n *= (size_t)ti->dims[i];
    }
    if(n % (size_t)blck != 0) return -1;
    size_t blocks = n / (size_t)blck;
    if((size_t)tsz > (size_t)-1 / blocks) return -1;
    *out = blocks * (size_t)tsz;
    return 0;
}

static int tensor_shape2(mt_gguf_file *f, mt_gguf_tensor_info *ti, int rows, int cols){
    if(rows <= 0 || cols <= 0) return -1;
    if(ti->n_dims != 2) return -1;
    if(ti->dims[0] != (uint64_t)cols || ti->dims[1] != (uint64_t)rows) return -1;
    size_t nbytes = 0;
    if(tensor_nbytes(ti, &nbytes) != 0) return -1;
    return tensor_file_bounds(f, ti, nbytes);
}

void mt_forward_k16_prebuild(mt_gguf_file *f, int n_layer, int n_embd, int n_ff){
    if(!mt_k16_ok()) return;
    for(int l = 0; l < n_layer; l++){
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
        mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f, nm);
        if(!ti || (ti->type != MT_GGML_TYPE_Q4_K && ti->type != MT_GGML_TYPE_Q6_K)) continue;
        if(tensor_shape2(f, ti, n_embd, n_ff) != 0) continue;
        const uint8_t *W = mt_gguf_tensor_data(f, ti);
        if(W) mt_ref_k16_warm(W, ti->type, n_embd, n_ff / 256);
    }
}

void mt_forward_i8_prebuild(mt_gguf_file *f, int n_layer, int n_embd, int n_ff){
    const char *en = getenv("MT_I8_PREBUILD");
    if(en && atoi(en) == 0) return;
    for(int l = 0; l < n_layer; l++){
        char nm[64];
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);
        mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f, nm);
        if(ti && tensor_shape2(f, ti, n_ff, n_embd) == 0){
            const uint8_t *W = mt_gguf_tensor_data(f, ti);
            if(W) mt_ref_i8_warm(W, ti->type, n_ff, n_embd);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
        ti = mt_gguf_find_tensor(f, nm);
        if(ti && tensor_shape2(f, ti, n_ff, n_embd) == 0){
            const uint8_t *W = mt_gguf_tensor_data(f, ti);
            if(W) mt_ref_i8_warm(W, ti->type, n_ff, n_embd);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
        ti = mt_gguf_find_tensor(f, nm);
        if(ti && tensor_shape2(f, ti, n_embd, n_ff) == 0){
            const uint8_t *W = mt_gguf_tensor_data(f, ti);
            if(W) mt_ref_i8_warm(W, ti->type, n_embd, n_ff);
        }
    }
}

typedef struct {
    mt_gguf_tensor_info *attn_norm, *attn_q, *attn_k, *attn_v;
    mt_gguf_tensor_info *attn_q_b, *attn_k_b, *attn_v_b;
    mt_gguf_tensor_info *attn_out, *attn_out_b;
    mt_gguf_tensor_info *ffn_norm, *ffn_gate, *ffn_up, *ffn_down;
} mt_lt_entry;
static const mt_gguf_file *g_lt_file = NULL;
static mt_lt_entry *g_lt = NULL;
static int g_lt_n = 0;
static mt_gguf_tensor_info *g_glob_te = NULL, *g_glob_ton = NULL, *g_glob_to = NULL;
static pthread_mutex_t g_lt_mu = PTHREAD_MUTEX_INITIALIZER;
static int lt_ensure(mt_gguf_file *f, int n_layers){
    pthread_mutex_lock(&g_lt_mu);
    if(g_lt_file == f && g_lt_n >= n_layers){ pthread_mutex_unlock(&g_lt_mu); return 0; }
    mt_lt_entry *e = (mt_lt_entry*)calloc((size_t)n_layers, sizeof *e);
    if(!e){ pthread_mutex_unlock(&g_lt_mu); return -1; }
    g_glob_te = mt_gguf_find_tensor(f, "token_embd.weight");
    g_glob_ton = find_norm2(f, "output.norm.weight", "output_norm.weight");
    g_glob_to = mt_gguf_find_tensor(f, "output.weight");
    char nm[64];
    for(int l = 0; l < n_layers; l++){
        mt_lt_entry *p = &e[l];
        snprintf(nm,sizeof nm,"blk.%d.attn_norm.weight",l); p->attn_norm = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_q.weight",l);     p->attn_q = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_k.weight",l);     p->attn_k = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_v.weight",l);     p->attn_v = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_q.bias",l);       p->attn_q_b = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_k.bias",l);       p->attn_k_b = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_v.bias",l);       p->attn_v_b = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_output.weight",l);p->attn_out = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.attn_output.bias",l);  p->attn_out_b = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.ffn_norm.weight",l);   p->ffn_norm = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.ffn_gate.weight",l);   p->ffn_gate = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.ffn_up.weight",l);     p->ffn_up = mt_gguf_find_tensor(f,nm);
        snprintf(nm,sizeof nm,"blk.%d.ffn_down.weight",l);   p->ffn_down = mt_gguf_find_tensor(f,nm);
    }
    free(g_lt);
    g_lt = e; g_lt_n = n_layers; g_lt_file = f;
    pthread_mutex_unlock(&g_lt_mu);
    return 0;
}


static int mt_matvec_ti(mt_gguf_file *f, mt_gguf_tensor_info *ti, const char *name,
                        const float *x, float *y, int rows, int cols){
    if(!ti) return -1;
    if(tensor_shape2(f, ti, rows, cols) != 0){
        MT_LOG("[matvec] bad tensor shape/bounds: %s rows=%d cols=%d\n", name, rows, cols);
        return -1;
    }
    const uint8_t *W = mt_gguf_tensor_data(f, ti);
    if(W){
        const void *q4w = NULL; unsigned q4t = 0;
        { const uint8_t *b4; size_t g4;
          if(mt_w4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
             mt_ref_matvec_q4r4(b4, g4, x, y, rows, cols) == 0)
              return 0; }
        { const uint8_t *b4; size_t g4;
          if(mt_dx4r4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
             mt_ref_matvec_q4r4(b4, g4, x, y, rows, cols) == 0)
              return 0; }
        { const uint8_t *b4; size_t g4;
          if(mt_q4r4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
             mt_ref_matvec_q4r4(b4, g4, x, y, rows, cols) == 0)
              return 0; }
        { const uint8_t *b4; size_t g4;
          if(mt_q5n4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
             mt_ref_matvec_q5n4(b4, g4, x, y, rows, cols) == 0)
              return 0; }
        { const uint8_t *b4; size_t g4;
          if(mt_q5r4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
             mt_ref_matvec_q5r4(b4, g4, x, y, rows, cols) == 0)
              return 0; }
        { const int8_t *q5s; const uint16_t *q5d; size_t q5r;
          if(mt_q5r_get(f, ti, rows, cols, &q5s, &q5d, &q5r) == 0 &&
             mt_ref_matvec_q5r(q5s, q5d, q5r, x, y, rows, cols) == 0)
              return 0; }
        if(mt_q4_cache_get(f, ti, rows, cols, &q4w, &q4t) && q4w)
            return mt_ref_matvec_quant(q4w, q4t, x, y, rows, cols);
        return mt_ref_matvec_quant(W, ti->type, x, y, rows, cols);
    }
    float *w = deq_tensor(f, ti);
    if(!w) return -1;
    mt_ref_matvec(w, x, y, rows, cols);
    free(w);
    return 0;
}

static int mt_matvec_tensor(mt_gguf_file *f, const char *name,
                            const float *x, float *y, int rows, int cols){
    return mt_matvec_ti(f, mt_gguf_find_tensor(f, name), name, x, y, rows, cols);
}

static int mt_matvec_tensor_fused_ti(mt_gguf_file *f,
                                     mt_gguf_tensor_info *const *tis,
                                     float *const *ys, const int *rows_arr,
                                     int nj, const float *x, int cols){
    if(!f || !tis || !ys || !rows_arr || nj < 2 || nj > 3 || !x || cols <= 0) return -1;
    mt_mm_job j[3];
    for(int i = 0; i < nj; i++){
        mt_gguf_tensor_info *ti = tis[i];
        if(!ti) return -1;
        if(tensor_shape2(f, ti, rows_arr[i], cols) != 0) return -1;
        const uint8_t *W = mt_gguf_tensor_data(f, ti);
        if(!W) return -1;
        unsigned ty = ti->type;
        if(ty != MT_GGML_TYPE_Q2_K && ty != MT_GGML_TYPE_Q3_K &&
           ty != MT_GGML_TYPE_Q4_K && ty != MT_GGML_TYPE_Q5_K &&
           ty != MT_GGML_TYPE_Q6_K && ty != MT_GGML_TYPE_Q4_0 &&
           ty != MT_GGML_TYPE_Q8_0 && ty != MT_GGML_TYPE_Q5_0) return -1;
        if(ti->q5r_cache) return -1;
        if((cols % mt_type_blck(ty)) != 0) return -1;
        j[i].W = W; j[i].type = ty; j[i].Y = ys[i];
        j[i].rows = rows_arr[i]; j[i].cols = cols;
    }
    return mt_ref_matmul_multi(j, nj, x, 1);
}

static float *gpt2_step_impl(mt_gguf_file *f, const mt_cfg *cfg,
                             struct mt_kv_cache *kvc, int token_id,
                             const float *emb_in, int pos){
    int token_id_dbg = token_id; (void)token_id_dbg;
    struct timespec _t0,_t1; clock_gettime(CLOCK_MONOTONIC,&_t0);
    /* 月色真美！ */
    int n_embd = cfg->n_embd, n_heads = cfg->n_heads, head_dim = cfg->head_dim;
    int n_ff = cfg->n_ff, vocab = cfg->vocab_size;
    int qdim = n_embd;

    if(pos < 0) pos = 0;
    if(cfg->n_pos > 0 && pos > cfg->n_pos - 1) pos = cfg->n_pos - 1;
    float *x=NULL,*h=NULL,*qkv=NULL,*q=NULL,*k=NULL,*v=NULL;
    float *ao=NULL,*up=NULL,*ffo=NULL,*bias=NULL,*w_on=NULL,*b_on=NULL,*logits=NULL;
    if(pos < 0 || pos >= kvc->max_ctx) goto fail;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te) goto fail;
    mt_gguf_tensor_info *tp = mt_gguf_find_tensor(f, "position_embd.weight");
    if(!tp){ MT_DIAG("[gpt2] position_embd.weight not found\n"); goto fail; }

    x    = malloc((size_t)n_embd*sizeof(float));
    h    = malloc((size_t)n_embd*sizeof(float));
    qkv  = malloc((size_t)(3*n_embd)*sizeof(float));
    q    = malloc((size_t)qdim*sizeof(float));
    k    = malloc((size_t)qdim*sizeof(float));
    v    = malloc((size_t)qdim*sizeof(float));
    ao   = malloc((size_t)n_embd*sizeof(float));
    up   = malloc((size_t)n_ff*sizeof(float));
    ffo  = malloc((size_t)n_embd*sizeof(float));
    bias = malloc((size_t)n_ff*sizeof(float));
    if(!x||!h||!qkv||!q||!k||!v||!ao||!up||!ffo||!bias) goto fail;

    if(emb_in) memcpy(x, emb_in, (size_t)n_embd*sizeof(float));
    else if(embed_row(f, te, token_id, n_embd, x)!=0) goto fail;

    if(embed_row(f, tp, pos, n_embd, h)!=0) goto fail;
    for(int i=0;i<n_embd;i++) x[i] += h[i];

    char nm[80];
    for(int l=0;l<cfg->n_layers;l++){
        g_current_layer = l;

        snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
        float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.attn_norm.bias",l);
        float *bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        mt_ref_layernorm(h, x, w, bb, n_embd, cfg->rms_eps);
        free(w); if(bb) free(bb);

        snprintf(nm,sizeof(nm),"blk.%d.attn_qkv.weight",l);
        if(mt_matvec_tensor(f, nm, h, qkv, 3*n_embd, n_embd)!=0) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.attn_qkv.bias",l);
        bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(bb){ for(int i=0;i<3*n_embd;i++) qkv[i]+=bb[i]; free(bb); }
        for(int i=0;i<n_embd;i++){ q[i]=qkv[i]; k[i]=qkv[n_embd+i]; v[i]=qkv[2*n_embd+i]; }

        { double _sk0 = _now_ms();
          int _kr = mt_kv_store(kvc, l, pos, k, v);
          g_t_kv += _now_ms() - _sk0;
          if(_kr != 0){ MT_DIAG("[kv] store failed layer=%d pos=%d rc=%d\n", l, pos, _kr); goto fail; } }

        if(mt_ref_attention(q, mt_kv_layer_f32(kvc,l,0), mt_kv_layer_f32(kvc,l,1), ao,
                            n_heads, n_heads, head_dim, pos+1)!=0) goto fail;

        snprintf(nm,sizeof(nm),"blk.%d.attn_output.weight",l);
        if(mt_matvec_tensor(f, nm, ao, ffo, n_embd, n_embd)!=0) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.attn_output.bias",l);
        bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(bb){ for(int i=0;i<n_embd;i++) ffo[i]+=bb[i]; free(bb); }
        for(int i=0;i<n_embd;i++) x[i] += ffo[i];

        snprintf(nm,sizeof(nm),"blk.%d.ffn_norm.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.ffn_norm.bias",l);
        bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        mt_ref_layernorm(h, x, w, bb, n_embd, cfg->rms_eps);
        free(w); if(bb) free(bb);

        snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
        if(mt_matvec_tensor(f, nm, h, up, n_ff, n_embd)!=0) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.ffn_up.bias",l);
        bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(bb){ for(int i=0;i<n_ff;i++) up[i]+=bb[i]; free(bb); }
        mt_ref_gelu(up, n_ff);

        snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
        if(mt_matvec_tensor(f, nm, up, ffo, n_embd, n_ff)!=0) goto fail;
        snprintf(nm,sizeof(nm),"blk.%d.ffn_down.bias",l);
        bb = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(bb){ for(int i=0;i<n_embd;i++) ffo[i]+=bb[i]; free(bb); }
        for(int i=0;i<n_embd;i++) x[i] += ffo[i];
    }

    mt_gguf_tensor_info *t_on = mt_gguf_find_tensor(f, "output_norm.weight");
    if(!t_on) t_on = mt_gguf_find_tensor(f, "output.norm.weight");
    if(!t_on){ MT_DIAG("[gpt2] output_norm.weight not found\n"); goto fail; }
    w_on = deq_tensor(f, t_on);
    if(!w_on) goto fail;
    b_on = deq_tensor(f, mt_gguf_find_tensor(f, "output_norm.bias"));
    mt_ref_layernorm(h, x, w_on, b_on, n_embd, cfg->rms_eps);
    free(w_on); w_on = NULL;
    free(b_on); b_on = NULL;

    mt_gguf_tensor_info *t_out = mt_gguf_find_tensor(f, "output.weight");
    if(!t_out) t_out = te;

    logits = malloc((size_t)vocab*sizeof(float));
    if(!logits) goto fail;
    if(t_out == te){

        if(mt_matvec_tensor(f, "token_embd.weight", h, logits, vocab, n_embd)!=0){
            free(logits); goto fail;
        }
    } else {
        if(mt_matvec_tensor(f, "output.weight", h, logits, vocab, n_embd)!=0){
            free(logits); goto fail;
        }
    }
    if(g_mt_dev || g_mt_verbose){
        int top[5]={0,1,2,3,4};
        for(int j=5;j<vocab;j++) if(logits[j]>logits[top[4]]){
            if(logits[j]<=logits[top[0]]) continue;
            top[4]=j;
            for(int k=3;k>=0;k--) if(logits[top[k+1]]>logits[top[k]]){
                int t=top[k]; top[k]=top[k+1]; top[k+1]=t;
            } else break;
        }
        float mx = logits[top[0]];
        fprintf(stderr, "[gpt2] pos=%d logits[0..7]=", pos);
        for(int z=0;z<8;z++) fprintf(stderr," %.4f", logits[z]);
        fprintf(stderr, "\n[gpt2] pos=%d top5:", pos);
        for(int i=0;i<5;i++) fprintf(stderr, " %d(%.2f)", top[i], logits[top[i]]);

        if(cfg->n_embd >= 8)
            fprintf(stderr, "  | eos=%d val=%.2f  h[0]=%.3f h[1]=%.3f\n", cfg->info.eos_id,
                    cfg->info.eos_id>=0 ? logits[cfg->info.eos_id] : 0.0f, h[0], h[1]);
        (void)mx;
    }
    (void)_t0; (void)_t1;
    free(x); free(h); free(qkv); free(q); free(k); free(v);
    free(ao); free(up); free(ffo); free(bias);
    return logits;

fail:
    free(x); free(h); free(qkv); free(q); free(k); free(v);
    free(ao); free(up); free(ffo); free(bias); free(w_on); free(b_on); free(logits);
    return NULL;
}

float *mt_forward_step_gpt2(mt_gguf_file *f, const mt_cfg *cfg,
                            struct mt_kv_cache *kvc, int token_id, int pos){
    return gpt2_step_impl(f, cfg, kvc, token_id, NULL, pos);
}

float *mt_forward_step_emb(mt_gguf_file *f, const mt_cfg *cfg,
                           struct mt_kv_cache *kvc, const float *emb, int pos){
    return gpt2_step_impl(f, cfg, kvc, -1, emb, pos);
}

double g_t_norm = 0.0, g_t_rope = 0.0, g_t_kv = 0.0, g_t_ele = 0.0, g_t_head = 0.0;

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    size_t         src_row;
    size_t         dst_row;
    int            n_embd;
    unsigned       src_type;
    int            err;
    int            packed;
    int            row_stride;
} mt_q4_build_ctx;

static void mt_q4_build_rows(void *p, int tid, int begin, int end){
    (void)tid;
    mt_q4_build_ctx *c = (mt_q4_build_ctx*)p;
    float *row = (float*)malloc((size_t)c->n_embd * sizeof(float));
    int nblk = c->n_embd / 32;
    block_q4_0 *tmp = c->packed ? (block_q4_0*)malloc((size_t)nblk * sizeof(block_q4_0)) : NULL;
    if(!row || (c->packed && !tmp)){ free(row); free(tmp); c->err = 1; return; }
    for(int r = begin; r < end; r++){
        const uint8_t *sr = c->src + (size_t)r * c->src_row;
        if(mt_dequantize_row(c->src_type, sr, row, c->n_embd) != 0){
            c->err = 1; break;
        }
        if(c->packed){
            quantize_row_q4_0(row, tmp, c->n_embd);
            uint8_t *qp = c->dst + (size_t)r * c->row_stride;
            uint16_t *dp = (uint16_t*)(qp + (size_t)nblk * 16);
            for(int b = 0; b < nblk; b++){
                memcpy(qp + (size_t)b * 16, tmp[b].qs, 16);
                dp[b] = tmp[b].d;
            }
        } else {
            quantize_row_q4_0(row, (block_q4_0*)(c->dst + (size_t)r * c->dst_row), c->n_embd);
        }
    }
    free(row); free(tmp);
}

static int mt_q4_cache_get(mt_gguf_file *f, mt_gguf_tensor_info *ti,
                           int rows, int cols, const void **out_w, unsigned *out_type){
    static int enabled = -1;
    if(enabled < 0){
        const char *e = getenv("MT_Q4_RUNTIME");
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        enabled = e ? (atoi(e) != 0) : 1;
#else
        enabled = e ? (atoi(e) != 0) : 0;
#endif
    }
    if(!enabled || !f || !ti || !out_w || !out_type) return 0;
    if(g_force_f32) return 0;
    if(ti->type == MT_GGML_TYPE_Q4_0 || ti->type == MT_GGML_TYPE_F32 ||
       ti->type == MT_GGML_TYPE_F16) return 0;
    if(ti->type != MT_GGML_TYPE_Q5_0 && ti->type != MT_GGML_TYPE_Q8_0 &&
       ti->type != MT_GGML_TYPE_Q6_K && ti->type != MT_GGML_TYPE_Q4_K) return 0;
    int blck = mt_type_blck(ti->type), tsz = mt_type_size(ti->type);
    if(blck <= 0 || tsz <= 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    int nblk = cols / 32;
    size_t qs_row = (size_t)nblk * 16;
    size_t d_row  = (size_t)nblk * 2;
    size_t dst_row = (qs_row + d_row + 15) & ~(size_t)15;
    size_t total = (size_t)rows * dst_row;
    if(total == 0) return 0;
    if(ti->q4_cache && ti->q4_bytes == total){
        *out_w = ti->q4_cache; *out_type = MT_GGML_TYPE_Q4_0_PACKED; return 1;
    }
    if(ti->q4_cache){ free(ti->q4_cache); ti->q4_cache = NULL; ti->q4_bytes = 0; }
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    if(!src) return 0;
    size_t src_row = (size_t)(cols / blck) * (size_t)tsz;
    uint8_t *cache = (uint8_t*)malloc(total);
    if(!cache) return 0;
    double t0 = _now_ms();
    mt_q4_build_ctx bctx = { src, cache, src_row, dst_row, cols, ti->type, 0, 1, (int)dst_row };
    mt_ref_parallel(mt_q4_build_rows, &bctx, rows);
    if(bctx.err){ free(cache); return 0; }
    ti->q4_cache = cache; ti->q4_bytes = total;
    MT_LOG("[q4rt] %s %d x %d %.1f MB built in %.1f ms (%s -> Q4_0)\n",
           ti->name, rows, cols, (double)total/(1024.0*1024.0), _now_ms()-t0,
           mt_type_name(ti->type));
    *out_w = cache; *out_type = MT_GGML_TYPE_Q4_0_PACKED;
    return 1;
}

static void mt_out_q4_exact_top(mt_gguf_file *f, mt_gguf_tensor_info *te,
                                const float *h, float *logits, int vocab,
                                int n_embd){
    /* 同上：输出层每 token 都会走这里，开关只读一次 */
    static int k_cfg = -1, exact_off = 0;
    if(k_cfg < 0){
        const char *e = getenv("MT_OUT_Q4_EXACT");
        exact_off = (e && e[0] == '0') ? 1 : 0;
        int kv_ = 64;
        const char *ke = getenv("MT_OUT_Q4_TOPK");
        if(ke && ke[0]){
            int v = atoi(ke);
            if(v >= 1 && v <= 4096) kv_ = v;
        }
        __atomic_store_n(&k_cfg, kv_, __ATOMIC_RELAXED);
    }
    if(exact_off) return;
    int K = k_cfg;
    if(K > vocab) K = vocab;

    const uint8_t *src = mt_gguf_tensor_data(f, te);
    int blck = mt_type_blck(te->type), tsz = mt_type_size(te->type);
    if(!src || blck <= 0 || tsz <= 0) return;
    size_t src_row = (size_t)(n_embd / blck) * (size_t)tsz;

    int *idx = (int*)malloc((size_t)K * sizeof(int));
    if(!idx) return;

    int n = 0;
    for(int v = 0; v < vocab; v++){
        float x = logits[v];
        if(n < K){
            int i = n++;
            idx[i] = v;
            while(i > 0){
                int p = (i - 1) / 2;
                if(logits[idx[p]] <= logits[idx[i]]) break;
                int t = idx[p]; idx[p] = idx[i]; idx[i] = t; i = p;
            }
        } else if(x > logits[idx[0]]){
            idx[0] = v;
            int i = 0;
            while(1){
                int l = i*2 + 1, r = l + 1, m = i;
                if(l < K && logits[idx[l]] < logits[idx[m]]) m = l;
                if(r < K && logits[idx[r]] < logits[idx[m]]) m = r;
                if(m == i) break;
                int t = idx[m]; idx[m] = idx[i]; idx[i] = t; i = m;
            }
        }
    }

    uint8_t *gather = (uint8_t*)malloc((size_t)K * src_row);
    float *tmp = (float*)malloc((size_t)K * sizeof(float));
    if(gather && tmp){
        for(int k = 0; k < K; k++)
            memcpy(gather + (size_t)k * src_row, src + (size_t)idx[k] * src_row, src_row);
        if(mt_ref_matvec_quant(gather, te->type, h, tmp, K, n_embd) == 0){
            for(int k = 0; k < K; k++) logits[idx[k]] = tmp[k];
        }
    }
    free(gather); free(tmp); free(idx);
}

static int mt_fast_output_q4(mt_gguf_file *f, mt_gguf_tensor_info *te,
                             int vocab, int n_embd, const void **out_w,
                             unsigned *out_type){
    *out_w = NULL; *out_type = te ? te->type : 0;
#if 0 /* x86 同样可用：输出层单次读取 138MB，转 Q4_0 后 77MB，top-K 再由原格式精确回算 */
    (void)f; (void)te; (void)vocab; (void)n_embd;
    return 0;
#endif
    if(!f || !te || vocab <= 0 || n_embd <= 0 || (n_embd % 32) != 0) return 0;
    { const void *q4w = NULL; unsigned q4t = 0;
      if(mt_q4_cache_get(f, te, vocab, n_embd, &q4w, &q4t) && q4w){
          *out_w = q4w; *out_type = q4t; return 1;
      } }
    static int out_q4_on = -1;
    int _q4 = __atomic_load_n(&out_q4_on, __ATOMIC_RELAXED);
    if(_q4 < 0){
        const char *e = getenv("MT_OUT_Q4");
        _q4 = (e && e[0] == '1') ? 1 : 0;   /* 默认关：本机实测 Q8_0 内核对 89MB 更划算 */
        __atomic_store_n(&out_q4_on, _q4, __ATOMIC_RELAXED);
    }
    if(!_q4) return 0;
    if(te->type != MT_GGML_TYPE_Q5_0 && te->type != MT_GGML_TYPE_Q8_0) return 0;
    const uint8_t *src = mt_gguf_tensor_data(f, te);
    if(!src) return 0;

    int blck = mt_type_blck(te->type);
    int tsz  = mt_type_size(te->type);
    if(blck <= 0 || tsz <= 0 || (n_embd % blck) != 0) return 0;
    size_t src_row = (size_t)(n_embd / blck) * (size_t)tsz;
    size_t dst_row = (size_t)(n_embd / 32) * sizeof(block_q4_0);
    size_t total   = (size_t)vocab * dst_row;
    if(total == 0) return 0;

    if(!f->q4_out_cache || f->q4_out_bytes != total){
        if(f->q4_out_cache){ free(f->q4_out_cache); f->q4_out_cache = NULL; f->q4_out_bytes = 0; }
        uint8_t *cache = (uint8_t*)malloc(total);
        if(!cache){
            MT_LOG("[fast] output Q4_0 cache malloc failed (%zu MB), fallback %s\n",
                   total >> 20, mt_type_name(te->type));
            return 0;
        }
        double t0 = _now_ms();
        mt_q4_build_ctx bctx = { src, cache, src_row, dst_row, n_embd, te->type, 0, 0, 0 };
        mt_ref_parallel(mt_q4_build_rows, &bctx, vocab);
        if(bctx.err){
            free(cache); f->q4_out_cache = NULL; f->q4_out_bytes = 0;
            MT_LOG("[fast] output Q4_0 build failed, fallback %s\n", mt_type_name(te->type));
            return 0;
        }
        f->q4_out_cache = cache;
        f->q4_out_bytes = total;
        MT_LOG("[fast] output Q4_0 cache %.1f MB built in %.1f ms (%s -> Q4_0)\n",
               (double)total / (1024.0*1024.0), _now_ms() - t0, mt_type_name(te->type));
    }
    *out_w = f->q4_out_cache;
    *out_type = MT_GGML_TYPE_Q4_0;
    return 1;
}

static float *mt_forward_step_core(mt_gguf_file *f, const mt_cfg *cfg,
                                  mt_kv_cache *kvc, int token_id, int pos,
                                  float *logits_out, const float *emb_in){
    static int _logged = 0;
    if(!_logged){ MT_LOG("[stepcfg] rope_type=%d partial=%.3f theta=%.0f force_f32=%d\n",
                         cfg->rope_type, cfg->partial_rotary_factor, cfg->rope_theta,
                         g_force_f32); _logged = 1; }

    if(cfg->is_gpt2) return gpt2_step_impl(f, cfg, kvc, token_id, emb_in, pos);
    struct timespec _t0,_t1; clock_gettime(CLOCK_MONOTONIC,&_t0);
    int n_embd   = cfg->n_embd;
    int n_heads  = cfg->n_heads;
    int n_kv_h   = cfg->n_kv_heads;
    int n_ff     = cfg->n_ff;
    int head_dim = cfg->head_dim;
    int kv_dim   = cfg->kv_dim;
    int vocab    = cfg->vocab_size;

    float *x = NULL, *h = NULL, *q = NULL, *k = NULL, *v = NULL;
    float *ao = NULL, *gt = NULL, *up = NULL, *ffo = NULL;
    float *logits = NULL, *w_on = NULL;
    int logits_is_out = (logits_out != NULL);

    if(pos < 0 || pos >= kvc->max_ctx) goto fail;
    if(lt_ensure(f, cfg->n_layers) != 0) goto fail;
    mt_gguf_tensor_info *te = g_glob_te;
    if(!te) goto fail;
    if(te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd || te->dims[1] != (uint64_t)vocab) goto fail;

    x   = malloc((size_t)n_embd * sizeof(float));
    h   = malloc((size_t)n_embd * sizeof(float));
    q   = malloc((size_t)n_heads * (size_t)head_dim * sizeof(float));
    k   = malloc((size_t)kv_dim * sizeof(float));
    v   = malloc((size_t)kv_dim * sizeof(float));
    ao  = malloc((size_t)n_heads * (size_t)head_dim * sizeof(float));
    gt  = malloc((size_t)n_ff * sizeof(float));
    up  = malloc((size_t)n_ff * sizeof(float));
    ffo = malloc((size_t)n_embd * sizeof(float));
    if(!x || !h || !q || !k || !v || !ao || !gt || !up || !ffo) goto fail;

    if(emb_in) memcpy(x, emb_in, (size_t)n_embd * sizeof(float));
    else if(embed_row(f,te,token_id,n_embd,x)!=0) goto fail;

    char nm[64];
    for(int l=0;l<cfg->n_layers;l++){ mt_npu_set_cur_layer(l);
        g_current_layer = l;

        if(cfg->is_hybrid){
            if(cfg->is_recr[l]){
                if(mt_gdn_layer(f, cfg, kvc, x, l, pos) != 0){
                    MT_LOG("[gdn] layer %d failed\n", l);
                    goto fail;
                }
            } else if(mt_qwen35_attn_layer(f, cfg, kvc, x, l, pos) != 0){
                MT_LOG("[qwen35] attn layer %d failed\n", l);
                goto fail;
            }
            continue;
        }
        int use_gpu = (l < g_ngl) && mt_gpu_ready() && !g_force_f32;
        { static int _l=0; if(!_l){ MT_LOG("[use_gpu] l=%d g_ngl=%d ready=%d force_f32=%d use=%d\n", l, g_ngl, mt_gpu_ready(), g_force_f32, use_gpu); _l=1; } }
        double _sn0 = _now_ms();
        { float *own=NULL; const float *wn = deq_ro(f, g_lt[l].attn_norm, &own);
          if(!wn) goto fail;
          mt_ref_rms_norm(h, x, wn, n_embd, cfg->rms_eps);
          free(own); }
        g_t_norm += _now_ms() - _sn0;
        { int bad=-1; for(int i=0;i<n_embd;i++) if(!isfinite(h[i])){ bad=i; break; }
          if(bad>=0){ MT_DIAG("[NaN] layer %d norm h[%d]=%f\n", l, bad, h[bad]); goto fail; } }

        char _nq[64], _nk[64], _nv[64];
        snprintf(_nq,sizeof(_nq),"blk.%d.attn_q.weight",l);
        snprintf(_nk,sizeof(_nk),"blk.%d.attn_k.weight",l);
        snprintf(_nv,sizeof(_nv),"blk.%d.attn_v.weight",l);
        { int _qd = n_heads*head_dim;
          if(!use_gpu){
            static int _nofuse = -1;
            if(_nofuse < 0){ const char *e = getenv("MT_NO_FUSED"); _nofuse = e ? atoi(e) : 0; }
            mt_gguf_tensor_info *const _tis[3] = {g_lt[l].attn_q, g_lt[l].attn_k, g_lt[l].attn_v};
            float *const _ys[3] = {q, k, v};
            const int _rs[3] = {_qd, kv_dim, kv_dim};
            if(!_nofuse && mt_matvec_tensor_fused_ti(f, _tis, _ys, _rs, 3, h, n_embd) == 0){}
            else {
                if(mt_matvec_ti(f, g_lt[l].attn_q, _nq, h, q, _qd, n_embd)!=0) goto fail;
                if(mt_matvec_ti(f, g_lt[l].attn_k, _nk, h, k, kv_dim, n_embd)!=0) goto fail;
                if(mt_matvec_ti(f, g_lt[l].attn_v, _nv, h, v, kv_dim, n_embd)!=0) goto fail;
            }
          } else {
            if(mt_gpu_tensor_supported(_nq) && mt_gpu_matvec(_nq, h, q, _qd, n_embd)==0){}
            else if(mt_matvec_ti(f, g_lt[l].attn_q, _nq, h, q, _qd, n_embd)!=0) goto fail;
            if(mt_gpu_tensor_supported(_nk) && mt_gpu_matvec(_nk, h, k, kv_dim, n_embd)==0){}
            else if(mt_matvec_ti(f, g_lt[l].attn_k, _nk, h, k, kv_dim, n_embd)!=0) goto fail;
            if(mt_gpu_tensor_supported(_nv) && mt_gpu_matvec(_nv, h, v, kv_dim, n_embd)==0){}
            else if(mt_matvec_ti(f, g_lt[l].attn_v, _nv, h, v, kv_dim, n_embd)!=0) goto fail;
          } }

        { float *own=NULL; const float *b = deq_ro(f, g_lt[l].attn_q_b, &own);
          if(b){ for(int i=0;i<n_heads*head_dim;i++) q[i]+=b[i]; }
          free(own); }
        { float *own=NULL; const float *b = deq_ro(f, g_lt[l].attn_k_b, &own);
          if(b){ for(int i=0;i<kv_dim;i++) k[i]+=b[i]; }
          free(own); }
        { float *own=NULL; const float *b = deq_ro(f, g_lt[l].attn_v_b, &own);
          if(b){ for(int i=0;i<kv_dim;i++) v[i]+=b[i]; }
          free(own); }

        mt_ref_rope_impl(q, k, n_heads, n_kv_h, head_dim, pos, cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);

        if(mt_kv_store(kvc, l, pos, k, v) != 0){
            MT_DIAG("[kv] store failed layer=%d pos=%d\n", l, pos); goto fail;
        }

        if(mt_ref_attention(q, mt_kv_layer_f32(kvc,l,0), mt_kv_layer_f32(kvc,l,1), ao,
                            n_heads, n_kv_h, head_dim, pos+1)!=0) goto fail;

        if(use_gpu && mt_gpu_tensor_supported(nm) &&
           mt_gpu_matvec(nm, ao, ffo, n_embd, n_heads*head_dim)==0){}
        else if(mt_matvec_ti(f, g_lt[l].attn_out, nm, ao, ffo, n_embd, n_heads*head_dim)!=0) goto fail;
        { double _se1 = _now_ms();
          { float *restrict _x = x;
            const float *restrict _f = ffo;
            for(int i=0;i<n_embd;i++) _x[i] += _f[i]; }
          g_t_ele += _now_ms() - _se1; }

        double _sn1 = _now_ms();
        { float *own=NULL; const float *wn = deq_ro(f, g_lt[l].ffn_norm, &own);
          if(!wn) goto fail;
          mt_ref_rms_norm(h, x, wn, n_embd, cfg->rms_eps);
          free(own); }
        g_t_norm += _now_ms() - _sn1;

        char _ng[64], _nu[64];
        snprintf(_ng,sizeof(_ng),"blk.%d.ffn_gate.weight",l);
        snprintf(_nu,sizeof(_nu),"blk.%d.ffn_up.weight",l);
        if(!use_gpu){
            static int _nofuse2 = -1;
            if(_nofuse2 < 0){ const char *e = getenv("MT_NO_FUSED2"); _nofuse2 = e ? atoi(e) : 0; }
            mt_gguf_tensor_info *const _tis[2] = {g_lt[l].ffn_gate, g_lt[l].ffn_up};
            float *const _ys[2] = {gt, up};
            const int _rs[2] = {n_ff, n_ff};
            if(!_nofuse2 && mt_matvec_tensor_fused_ti(f, _tis, _ys, _rs, 2, h, n_embd) == 0){}
            else {
                if(mt_matvec_ti(f, g_lt[l].ffn_gate, _ng, h, gt, n_ff, n_embd)!=0) goto fail;
                if(mt_matvec_ti(f, g_lt[l].ffn_up, _nu, h, up, n_ff, n_embd)!=0) goto fail;
            }
        } else {
            if(mt_gpu_tensor_supported(_ng) && mt_gpu_matvec(_ng, h, gt, n_ff, n_embd)==0){}
            else if(mt_matvec_ti(f, g_lt[l].ffn_gate, _ng, h, gt, n_ff, n_embd)!=0) goto fail;
            if(mt_gpu_tensor_supported(_nu) && mt_gpu_matvec(_nu, h, up, n_ff, n_embd)==0){}
            else if(mt_matvec_ti(f, g_lt[l].ffn_up, _nu, h, up, n_ff, n_embd)!=0) goto fail;
        }

        mt_ref_silu(gt, n_ff);
        { float *restrict _g = gt;
          const float *restrict _u = up;
          for(int i=0;i<n_ff;i++) _g[i] *= _u[i]; }

        if(use_gpu && mt_gpu_tensor_supported(nm) &&
           mt_gpu_matvec(nm, gt, ffo, n_embd, n_ff)==0){}
        else if(mt_matvec_ti(f, g_lt[l].ffn_down, nm, gt, ffo, n_embd, n_ff)!=0) goto fail;
        { double _se1 = _now_ms();
          { float *restrict _x = x;
            const float *restrict _f = ffo;
            for(int i=0;i<n_embd;i++) _x[i] += _f[i]; }
          g_t_ele += _now_ms() - _se1; }
    }

    mt_gguf_tensor_info *t_on = g_glob_ton;
    if(!t_on){ MT_DIAG("[step] output (norm) weight not found\n"); goto fail; }
    w_on = NULL;
    const float *won = deq_ro(f, t_on, &w_on);
    if(!won) goto fail;
    MT_LOG("[on w] first8: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
           won[0],won[1],won[2],won[3],won[4],won[5],won[6],won[7]);
    { double _sh0 = _now_ms();
      mt_ref_rms_norm(h, x, won, n_embd, cfg->rms_eps); free(w_on); w_on = NULL;
      g_t_head += _now_ms() - _sh0; }

    if(g_mt_verbose){
      double hnorm=0; for(int i=0;i<n_embd;i++) hnorm += (double)h[i]*h[i];
      double xnorm=0; for(int i=0;i<n_embd;i++) xnorm += (double)x[i]*x[i];
      MT_LOG("[norm] x=%.4f h=%.4f\n", sqrt(xnorm), sqrt(hnorm));
    }

    logits = logits_out ? logits_out : malloc((size_t)vocab*sizeof(float));
    if(!logits) goto fail;
    {

        /* 输出层默认用 token_embd（tied 模型里与 output.weight 同一份权重，
           但 GGUF 里两者量化类型不同，字节数差很多）。MT_LMHEAD=output 可切回
           output.weight，用于和别的实现做同口径对比。 */
        mt_gguf_tensor_info *te_lm = te;
        { static int lm_out = -1;
          if(lm_out < 0){
              const char *e = getenv("MT_LMHEAD");
              lm_out = (e && (e[0]=='o' || e[0]=='O')) ? 1 : 0;
          }
          if(lm_out){
              if(g_glob_to) te_lm = g_glob_to;
          } }
        const uint8_t *te_mm = mt_gguf_tensor_data(f,te_lm);
        const void *out_w = te_mm;
        unsigned out_type = te_lm->type;
        int _cand = mt_ref_cand_count() > 0;
        int _q4 = 0;
        if(_cand){
            out_w = te_mm;
            out_type = te_lm->type;
        } else if(!g_force_f32 && te_mm){
            _q4 = mt_fast_output_q4(f, te_lm, vocab, n_embd, &out_w, &out_type);
            if(!_q4){ out_w = te_mm; out_type = te_lm->type; }
        }
        int _ok = 0;
        if(_cand){
            for(int i = 0; i < vocab; i++) logits[i] = -1e30f;
            mt_ref_cand_active(1);
            _ok = (mt_ref_matvec_quant(out_w, out_type, h, logits, vocab, n_embd) == 0);
            mt_ref_cand_active(0);
        } else {
        if(!g_force_f32){
            const uint8_t *b4; size_t g4;
            if(mt_w4_get(f, te_lm, vocab, n_embd, &b4, &g4) == 0)
                _ok = (mt_ref_matvec_q4r4(b4, g4, h, logits, vocab, n_embd) == 0);
            else if(mt_dx4r4_get(f, te_lm, vocab, n_embd, &b4, &g4) == 0)
                _ok = (mt_ref_matvec_q4r4(b4, g4, h, logits, vocab, n_embd) == 0);
            else if(mt_q4r4_get(f, te_lm, vocab, n_embd, &b4, &g4) == 0)
                _ok = (mt_ref_matvec_q4r4(b4, g4, h, logits, vocab, n_embd) == 0);
            else if(mt_q5n4_get(f, te_lm, vocab, n_embd, &b4, &g4) == 0)
                _ok = (mt_ref_matvec_q5n4(b4, g4, h, logits, vocab, n_embd) == 0);
            else if(mt_q5r4_get(f, te_lm, vocab, n_embd, &b4, &g4) == 0)
                _ok = (mt_ref_matvec_q5r4(b4, g4, h, logits, vocab, n_embd) == 0);
        }
        if(!_ok && !g_force_f32){
            const int8_t *q5s; const uint16_t *q5d; size_t q5r;
            if(mt_q5r_get(f, te_lm, vocab, n_embd, &q5s, &q5d, &q5r) == 0)
                _ok = (mt_ref_matvec_q5r(q5s, q5d, q5r, h, logits, vocab, n_embd) == 0);
        }
        if(!_ok && !g_force_f32 && out_w && (!_q4 || out_type == MT_GGML_TYPE_Q4_0 || out_type == MT_GGML_TYPE_Q4_0_PACKED))
            _ok = (mt_ref_matvec_quant(out_w, out_type, h, logits, vocab, n_embd) == 0);
        if(_q4 && _ok) mt_out_q4_exact_top(f, te_lm, h, logits, vocab, n_embd);
        }
        if(!_ok){
            int blck_ = mt_type_blck(te_lm->type), tsz_ = mt_type_size(te_lm->type);
            /* 行字节数必须是整块：n_embd 不能整除 blck 时行会错位，宁可失败也不静默算错 */
            if(blck_ <= 0 || tsz_ <= 0 || (n_embd % blck_) != 0){
                MT_DIAG("[out] bad tensor width: n_embd=%d blck=%d tsz=%d type=%d\n",
                       n_embd, blck_, tsz_, (int)te->type);
                goto fail;
            }
            int rb_ = (n_embd/blck_)*tsz_;
            int batch = 256;
            float *te_batch = malloc((size_t)batch*n_embd*sizeof(float));
            uint8_t *raw_buf = malloc((size_t)batch*rb_);
            if(!te_batch || !raw_buf){ free(te_batch); free(raw_buf); goto fail; }
            for(int st_=0; st_<vocab; st_+=batch){
                int en_ = st_+batch; if(en_>vocab) en_=vocab;
                int bn = en_-st_;
                if(te_mm) memcpy(raw_buf, te_mm + (size_t)st_*rb_, (size_t)bn*rb_);
                else {
                    if(mt_gguf_tensor_pread_at(f, te, raw_buf, (size_t)bn*rb_, (uint64_t)st_*rb_) != 0){ free(te_batch); free(raw_buf); goto fail; }
                }
                if(mt_dequantize_row(te->type, raw_buf, te_batch, (int64_t)bn*n_embd)!=0){
                    free(te_batch); free(raw_buf); goto fail;
                }
                mt_ref_matvec(te_batch, h, logits+st_, bn, n_embd);
            }
            free(te_batch); free(raw_buf);
        }
    }
    free(x); free(h); free(q); free(k); free(v); free(ao);
    free(gt); free(up); free(ffo);
    clock_gettime(CLOCK_MONOTONIC,&_t1);
    double _ms = (_t1.tv_sec-_t0.tv_sec)*1000.0 + (_t1.tv_nsec-_t0.tv_nsec)/1e6;
    MT_LOG("[step] pos=%d token=%d %.1f ms\n", pos, token_id, _ms);
    return logits;

fail:
    if(!logits_is_out) free(logits);
    free(w_on);
    free(x); free(h); free(q); free(k); free(v); free(ao);
    free(gt); free(up); free(ffo);
    return NULL;
}

static int g_batch_dumped = 0;

/* 如果你看见了这个注释，那恭喜看见了这个注释 */

float *mt_forward_step(mt_gguf_file *f, const mt_cfg *cfg,
                       mt_kv_cache *kvc, int token_id, int pos){
    return mt_forward_step_core(f, cfg, kvc, token_id, pos, NULL, NULL);
}

float *mt_forward_step_into(mt_gguf_file *f, const mt_cfg *cfg,
                            mt_kv_cache *kvc, int token_id, int pos,
                            float *logits_out){
    return mt_forward_step_core(f, cfg, kvc, token_id, pos, logits_out, NULL);
}

float *mt_forward_step_embed(mt_gguf_file *f, const mt_cfg *cfg,
                             mt_kv_cache *kvc, const float *emb, int pos){
    return mt_forward_step_core(f, cfg, kvc, -1, pos, NULL, emb);
}

static void mt_dump_similar_tensors(mt_gguf_file *f, const char *want){
    int shown = 0;
    fprintf(stderr, MTC_DIM "  want: %s" MTC_RST "\n", want);

    for(uint64_t i = 0; i < f->tensor_count && shown < 8; i++){
        const char *nm2 = f->tensors[i].name;
        if(!nm2) continue;
        if(strstr(nm2, "attn") || strstr(nm2, "blk.0.")){
            fprintf(stderr, MTC_DIM "  have: %s  type=%u" MTC_RST "\n", nm2, f->tensors[i].type);
            shown++;
        }
    }
    if(!shown){
        fprintf(stderr, MTC_DIM "  (no tensor matching attn/blk.0; first 6:)");
        for(uint64_t i = 0; i < f->tensor_count && i < 6; i++)
            fprintf(stderr, " %s", f->tensors[i].name ? f->tensors[i].name : "?");
        fprintf(stderr, MTC_RST "\n");
    }
}

typedef struct {
    float       *S;
    const float *kk, *qq, *vv, *beta, *ga;
    float       *oo;
    int nk, hk, hv;
} gdn_rec_ctx;

static void gdn_rec_worker(void *vc, int tid, int begin, int end){
    (void)tid;
    gdn_rec_ctx *c = (gdn_rec_ctx*)vc;
    const int nk = c->nk, hk = c->hk, hv = c->hv;
    const float qscale = 1.0f / sqrtf((float)hk);
    float u[512], d[512];
    for(int hh=begin; hh<end; hh++){
        float *S_h = c->S + (size_t)hh*hv*hk;

        int src_h = (nk > 0) ? (hh % nk) : 0;
        const float *kh = c->kk + (size_t)src_h*hk;
        const float *qh = c->qq + (size_t)src_h*hk;

        const float *vh = c->vv + (size_t)hh*hv;
        float decay = expf(c->ga[hh]);

        for(int j=0;j<hv;j++) u[j] = 0.0f;
        for(int i=0;i<hk;i++){
            float ki = kh[i];
            float *row = S_h + (size_t)i*hv;
            for(int j=0;j<hv;j++){
                float s2 = row[j] * decay;
                row[j] = s2;
                u[j] += s2 * ki;
            }
        }

        for(int j=0;j<hv;j++) d[j] = c->beta[hh]*(vh[j] - u[j]);
        for(int i=0;i<hk;i++){
            float ki = kh[i], qi = qh[i]*qscale;
            float *row = S_h + (size_t)i*hv;
            float *op  = c->oo + (size_t)hh*hv;
            for(int j=0;j<hv;j++){
                row[j] += ki*d[j];
                op[j]  += row[j]*qi;
            }
        }
    }
}

static int mt_gdn_layer(mt_gguf_file *f, const mt_cfg *cfg, mt_kv_cache *kvc,
                        float *x, int l, int pos){
    const int n_embd = cfg->n_embd;
    const int hk = cfg->ssm_d_state;
    const int nk = cfg->ssm_n_group;
    const int nv = cfg->ssm_dt_rank;
    const int hv = cfg->ssm_d_inner / (nv > 0 ? nv : 1);
    const int key_dim = hk * nk;
    const int val_dim = hv * nv;
    const int conv_dim = key_dim * 2 + val_dim;
    const int dc = cfg->ssm_d_conv > 1 ? cfg->ssm_d_conv : 4;
    const int nslots = dc - 1;
    char nm[96];
    int rc = -1;
    #define GDN_FAIL(step) do{ fprintf(stderr, "[gdn] layer %d FAILED at %s\n", l, step); goto done; }while(0)

    float *h    = malloc((size_t)n_embd * sizeof(float));
    float *qkv  = malloc((size_t)conv_dim * sizeof(float));
    float *z    = malloc((size_t)val_dim  * sizeof(float));
    float *beta = malloc((size_t)nv * sizeof(float));
    float *ga   = malloc((size_t)nv * sizeof(float));
    float *cv   = malloc((size_t)conv_dim * sizeof(float));
    float *qq   = malloc((size_t)key_dim * sizeof(float));
    float *kk   = malloc((size_t)key_dim * sizeof(float));
    float *vv   = malloc((size_t)val_dim * sizeof(float));
    float *oo   = malloc((size_t)val_dim * sizeof(float));
    float *ff   = malloc((size_t)cfg->n_ff * sizeof(float));
    float *fu   = malloc((size_t)cfg->n_ff * sizeof(float));
    float *fo   = malloc((size_t)n_embd * sizeof(float));
    if(!h||!qkv||!z||!beta||!ga||!cv||!qq||!kk||!vv||!oo||!ff||!fu||!fo) GDN_FAIL("alloc");

    snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
    { float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) GDN_FAIL("attn_norm");
      mt_ref_rms_norm(h, x, w, n_embd, cfg->rms_eps); free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.attn_qkv.weight",l);
    if(mt_matvec_tensor(f, nm, h, qkv, conv_dim, n_embd) != 0) GDN_FAIL("attn_qkv");
    snprintf(nm,sizeof(nm),"blk.%d.attn_gate.weight",l);
    if(mt_matvec_tensor(f, nm, h, z, val_dim, n_embd) != 0) GDN_FAIL("attn_gate");
    snprintf(nm,sizeof(nm),"blk.%d.ssm_beta.weight",l);
    if(mt_matvec_tensor(f, nm, h, beta, nv, n_embd) != 0) GDN_FAIL("ssm_beta");
    snprintf(nm,sizeof(nm),"blk.%d.ssm_alpha.weight",l);
    if(mt_matvec_tensor(f, nm, h, ga, nv, n_embd) != 0) GDN_FAIL("ssm_alpha");

    for(int i=0;i<nv;i++) beta[i] = 1.0f/(1.0f + expf(-beta[i]));
    {
        char nm2[96];
        snprintf(nm,sizeof(nm),"blk.%d.ssm_dt.bias",l);
        snprintf(nm2,sizeof(nm2),"blk.%d.ssm_dt.weight",l);
        float *dt = deq_tensor(f, find_norm2(f, nm, nm2)); if(!dt) GDN_FAIL("ssm_dt.bias");
        snprintf(nm,sizeof(nm),"blk.%d.ssm_a",l);
        snprintf(nm2,sizeof(nm2),"blk.%d.ssm_a.weight",l);
        float *sa = deq_tensor(f, find_norm2(f, nm, nm2));
        if(!sa){ free(dt); GDN_FAIL("ssm_a"); }

        {
            int allpos = 1;
            for(int i=0;i<nv;i++) if(sa[i] <= 0.0f){ allpos = 0; break; }

            if(allpos && nv > 0)
                for(int i=0;i<nv;i++) sa[i] = -expf(sa[i]);
        }
        for(int i=0;i<nv;i++){
            float v2 = ga[i] + dt[i];

            ga[i] = v2 > 20.0f ? v2 : logf(1.0f + expf(v2));
            ga[i] *= sa[i];
        }
        free(dt); free(sa);
    }

    {
        float *cs = mt_kv_conv_slot(kvc, l);
        snprintf(nm,sizeof(nm),"blk.%d.ssm_conv1d.weight",l);
        float *cw = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!cw) GDN_FAIL("ssm_conv1d");
        int slot = (pos % nslots + nslots) % nslots;

        for(int c=0;c<conv_dim;c++){
            float acc = cw[(size_t)c*dc + (dc-1)] * qkv[c];
            for(int k=0;k<=dc-2;k++){
                int s2 = slot - (dc-1) + k;
                while(s2 < 0) s2 += nslots;
                s2 %= nslots;
                acc += cw[(size_t)c*dc + k] * cs[(size_t)s2*conv_dim + c];
            }
            cv[c] = acc;
        }
        memcpy(cs + (size_t)slot * conv_dim, qkv, (size_t)conv_dim * sizeof(float));
        mt_ref_silu(cv, conv_dim);
        free(cw);
    }

    memcpy(qq, cv,                   (size_t)key_dim * sizeof(float));
    memcpy(kk, cv + key_dim,         (size_t)key_dim * sizeof(float));
    memcpy(vv, cv + 2*key_dim,       (size_t)val_dim * sizeof(float));

    for(int hh=0; hh<nk; hh++){
        float *qp = qq + (size_t)hh*hk, *kp = kk + (size_t)hh*hk;
        float n1=0,n2=0;
        for(int i=0;i<hk;i++){ n1 += qp[i]*qp[i]; n2 += kp[i]*kp[i]; }
        n1 = 1.0f/sqrtf(n1 > 1e-12f ? n1 : 1e-12f);
        n2 = 1.0f/sqrtf(n2 > 1e-12f ? n2 : 1e-12f);
        for(int i=0;i<hk;i++){ qp[i]*=n1; kp[i]*=n2; }
    }

    {
        if(hv > 512) GDN_FAIL("head_v_dim>512");
        memset(oo, 0, (size_t)val_dim * sizeof(float));
        gdn_rec_ctx rc2 = { mt_kv_ssm_slot(kvc, l), kk, qq, vv, beta, ga, oo, nk, hk, hv };
        mt_ref_parallel(gdn_rec_worker, &rc2, nv);
    }

    {
        snprintf(nm,sizeof(nm),"blk.%d.ssm_norm.weight",l);
        float *nw = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!nw) GDN_FAIL("ssm_norm");
        for(int hh=0; hh<nv; hh++){
            float *op = oo + (size_t)hh*hv;
            float *zp = z  + (size_t)hh*hv;
            float ss = 0;
            for(int j=0;j<hv;j++) ss += op[j]*op[j];
            ss = 1.0f/sqrtf(ss/(float)hv + cfg->rms_eps);
            for(int j=0;j<hv;j++){
                float zj = zp[j];
                float sg = 1.0f/(1.0f + expf(-zj));
                op[j] = op[j]*ss*nw[j]*zj*sg;
            }
        }
        free(nw);
    }

    snprintf(nm,sizeof(nm),"blk.%d.ssm_out.weight",l);
    if(mt_matvec_tensor(f, nm, oo, fo, n_embd, val_dim) != 0) GDN_FAIL("ssm_out");
    for(int i=0;i<n_embd;i++) x[i] += fo[i];

    snprintf(nm,sizeof(nm),"blk.%d.attn_post_norm.weight",l);
    { char nm2[96]; snprintf(nm2,sizeof(nm2),"blk.%d.post_attention_norm.weight",l);
      float *w = deq_tensor(f, find_norm2(f, nm, nm2)); if(!w) GDN_FAIL("attn_post_norm");
      mt_ref_rms_norm(h, x, w, n_embd, cfg->rms_eps); free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
    if(mt_matvec_tensor(f, nm, h, ff, cfg->n_ff, n_embd) != 0) GDN_FAIL("ffn_gate");
    snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
    if(mt_matvec_tensor(f, nm, h, fu, cfg->n_ff, n_embd) != 0) GDN_FAIL("ffn_up");
    mt_ref_silu(ff, cfg->n_ff);
    for(int i=0;i<cfg->n_ff;i++) ff[i] *= fu[i];
    snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
    if(mt_matvec_tensor(f, nm, ff, fo, n_embd, cfg->n_ff) != 0) GDN_FAIL("ffn_down");
    for(int i=0;i<n_embd;i++) x[i] += fo[i];

    rc = 0;
    #undef GDN_FAIL
done:
    free(h); free(qkv); free(z); free(beta); free(ga); free(cv);
    free(qq); free(kk); free(vv); free(oo); free(ff); free(fu); free(fo);
    return rc;
}

static int mt_qwen35_attn_layer(mt_gguf_file *f, const mt_cfg *cfg, mt_kv_cache *kvc,
                                float *x, int l, int pos){
    const int n_embd = cfg->n_embd, n_heads = cfg->n_heads;
    const int n_kv_h = cfg->n_kv_heads, hd = cfg->head_dim;
    const int q_dim = n_heads * hd, kv_dim = n_kv_h * hd;
    char nm[96];
    int rc = -1;
    float *h    = malloc((size_t)n_embd*sizeof(float));
    float *qfull= malloc((size_t)2*q_dim*sizeof(float));
    float *q    = malloc((size_t)q_dim*sizeof(float));
    float *gt   = malloc((size_t)q_dim*sizeof(float));
    float *k    = malloc((size_t)kv_dim*sizeof(float));
    float *v    = malloc((size_t)kv_dim*sizeof(float));
    float *ao   = malloc((size_t)q_dim*sizeof(float));
    float *ff   = malloc((size_t)cfg->n_ff*sizeof(float));
    float *fu   = malloc((size_t)cfg->n_ff*sizeof(float));
    float *fo   = malloc((size_t)n_embd*sizeof(float));
    if(!h||!qfull||!q||!gt||!k||!v||!ao||!ff||!fu||!fo) goto done;

    snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
    { float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) goto done;
      mt_ref_rms_norm(h, x, w, n_embd, cfg->rms_eps); free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.attn_q.weight",l);
    if(mt_matvec_tensor(f, nm, h, qfull, 2*q_dim, n_embd) != 0) goto done;
    for(int hh=0; hh<n_heads; hh++){
        memcpy(q  + (size_t)hh*hd, qfull + (size_t)hh*2*hd,       (size_t)hd*sizeof(float));
        memcpy(gt + (size_t)hh*hd, qfull + (size_t)hh*2*hd + hd,  (size_t)hd*sizeof(float));
    }

    snprintf(nm,sizeof(nm),"blk.%d.attn_q_norm.weight",l);
    { float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) goto done;
      for(int hh=0; hh<n_heads; hh++)
          mt_ref_rms_norm(q + (size_t)hh*hd, q + (size_t)hh*hd, w, hd, cfg->rms_eps);
      free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.attn_k.weight",l);
    if(mt_matvec_tensor(f, nm, h, k, kv_dim, n_embd) != 0) goto done;
    snprintf(nm,sizeof(nm),"blk.%d.attn_k_norm.weight",l);
    { float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) goto done;
      for(int hh=0; hh<n_kv_h; hh++)
          mt_ref_rms_norm(k + (size_t)hh*hd, k + (size_t)hh*hd, w, hd, cfg->rms_eps);
      free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.attn_v.weight",l);
    if(mt_matvec_tensor(f, nm, h, v, kv_dim, n_embd) != 0) goto done;

    mt_ref_rope_impl(q, k, n_heads, n_kv_h, hd, pos, cfg->rope_theta,
                     cfg->rope_type, cfg->partial_rotary_factor);
    if(mt_kv_store(kvc, l, pos, k, v) != 0){
        MT_DIAG("[kv] store failed layer=%d pos=%d\n", l, pos); goto done;
    }
    if(mt_ref_attention(q, mt_kv_layer_f32(kvc,l,0), mt_kv_layer_f32(kvc,l,1), ao,
                        n_heads, n_kv_h, hd, pos+1) != 0) goto done;

    for(int i=0;i<q_dim;i++) ao[i] *= 1.0f/(1.0f + expf(-gt[i]));

    snprintf(nm,sizeof(nm),"blk.%d.attn_output.weight",l);
    if(mt_matvec_tensor(f, nm, ao, fo, n_embd, q_dim) != 0) goto done;
    for(int i=0;i<n_embd;i++) x[i] += fo[i];

    snprintf(nm,sizeof(nm),"blk.%d.attn_post_norm.weight",l);
    { char nm2[96]; snprintf(nm2,sizeof(nm2),"blk.%d.post_attention_norm.weight",l);
      float *w = deq_tensor(f, find_norm2(f, nm, nm2));
      if(!w){ fprintf(stderr,"[qwen35] attn layer %d: post norm missing\n",l); goto done; }
      mt_ref_rms_norm(h, x, w, n_embd, cfg->rms_eps); free(w); }

    snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
    if(mt_matvec_tensor(f, nm, h, ff, cfg->n_ff, n_embd) != 0) goto done;
    snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
    if(mt_matvec_tensor(f, nm, h, fu, cfg->n_ff, n_embd) != 0) goto done;
    mt_ref_silu(ff, cfg->n_ff);
    for(int i=0;i<cfg->n_ff;i++) ff[i] *= fu[i];
    snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
    if(mt_matvec_tensor(f, nm, ff, fo, n_embd, cfg->n_ff) != 0) goto done;
    for(int i=0;i<n_embd;i++) x[i] += fo[i];

    rc = 0;
    #undef GDN_FAIL
done:
    free(h); free(qfull); free(q); free(gt); free(k); free(v);
    free(ao); free(ff); free(fu); free(fo);
    return rc;
}

static double g_dp[6];
static double g_fs[4];
static double _dp_ms(void){ struct timespec _t; clock_gettime(CLOCK_MONOTONIC,&_t); return _t.tv_sec*1e3+_t.tv_nsec/1e6; }

static int mt_bmm(mt_gguf_file *f, mt_gguf_tensor_info *ti,
                  const float *X, float *Y, int batch, int rows, int cols){
    static int _unify_i8 = -1;
    if(_unify_i8 < 0){ const char *e = getenv("MT_UNIFY_I8"); _unify_i8 = e ? atoi(e) : 0; }
    if(_unify_i8 && ti) return mt_ref_matmul(mt_gguf_tensor_data(f, ti), ti->type, X, Y, batch, rows, cols);
    if(batch >= 4 && ti && mt_w4_wants(ti) && ti->n_dims == 2 &&
       ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        const uint8_t *b4; size_t g4;
        if(mt_w4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
           mt_ref_matmul_int4(b4, g4, X, Y, batch, rows, cols) == 0){
            return 0;
        }
    }

    if(batch >= 4 && ti && mt_dx_is(ti->type) && ti->n_dims == 2 &&
       ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        const uint8_t *b4; size_t g4;
        if(mt_dx4r4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
           mt_ref_matmul_int4(b4, g4, X, Y, batch, rows, cols) == 0){
            return 0;
        }
    }

    if(batch >= 2 && ti && ti->type == MT_GGML_TYPE_Q5_0 && ti->n_dims == 2 &&
       ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        if(mt_ref_matmul_q5_0_t8(mt_gguf_tensor_data(f, ti), X, Y, batch, rows, cols) == 0)
            return 0;
    }

    if(batch >= 4 && ti && ti->type == MT_GGML_TYPE_Q5_0 && ti->n_dims == 2 &&
       ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        const uint8_t *b4; size_t g4;
        if(mt_q5n4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
           mt_ref_matmul_q5n4(b4, g4, X, Y, batch, rows, cols) == 0)
            return 0;
    }

    if(batch >= 4 && ti && ti->type == MT_GGML_TYPE_Q5_0 && ti->n_dims == 2 &&
       ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        const uint8_t *b4; size_t g4;
        if(mt_q4r4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
           mt_ref_matmul_int4(b4, g4, X, Y, batch, rows, cols) == 0){
            return 0;
        }
    }

    if(ti && ti->type == MT_GGML_TYPE_Q6_K && batch >= 4 && mt_rr_ffn_on() &&
       ti->n_dims == 2 && ti->dims[0] == (uint64_t)cols && ti->dims[1] == (uint64_t)rows){
        const uint8_t *b4; size_t g4;
        if(mt_ffn4_get(f, ti, rows, cols, &b4, &g4) == 0 &&
           mt_ref_matmul_int4(b4, g4, X, Y, batch, rows, cols) == 0){
            return 0;
        }
    }

    { static int blk_env = -1;

#if defined(__x86_64__) || defined(__i386__)

      if(blk_env < 0){ const char *e = getenv("MT_MM_BLK"); blk_env = e ? atoi(e) : 0; }
#else
      if(blk_env < 0){ const char *e = getenv("MT_MM_BLK"); blk_env = e ? atoi(e) : 1; }
#endif
      if(blk_env && batch >= 2 &&
         mt_ref_matmul_blk(mt_gguf_tensor_data(f, ti), ti->type, X, Y, batch, rows, cols) == 0)
          return 0; }
    return mt_ref_matmul(mt_gguf_tensor_data(f, ti), ti->type, X, Y, batch, rows, cols);
}

static int mt_bmm_pair(mt_gguf_file *f, mt_gguf_tensor_info *t1, mt_gguf_tensor_info *t2,
                       const float *X, float *Y1, float *Y2, int batch, int rows, int cols){
    if(!t1 || !t2) return -1;
    if(mt_w4_wants(t1) || mt_w4_wants(t2)) return -1;
    if(t1->type != t2->type) return -1;
    unsigned ty = t1->type;
    if(ty != MT_GGML_TYPE_Q5_0 && ty != MT_GGML_TYPE_Q8_0 &&
       ty != MT_GGML_TYPE_Q4_K && ty != MT_GGML_TYPE_Q6_K) return -1;
    if(batch < 2) return -1;
    if(t1->n_dims != 2 || t2->n_dims != 2) return -1;
    if(t1->dims[0] != (uint64_t)cols || t1->dims[1] != (uint64_t)rows) return -1;
    if(t2->dims[0] != (uint64_t)cols || t2->dims[1] != (uint64_t)rows) return -1;
    if(mt_ref_matmul_i8_pair(mt_gguf_tensor_data(f,t1), mt_gguf_tensor_data(f,t2),
                             ty, X, Y1, Y2, batch, rows, cols) == 0) return 0;
    return mt_ref_matmul_pair(mt_gguf_tensor_data(f,t1), mt_gguf_tensor_data(f,t2),
                              ty, X, Y1, Y2, batch, rows, cols);
}

static float *mt_forward_batch_hybrid(mt_gguf_file *f, const mt_cfg *cfg,
                                      mt_kv_cache *kvc, const int *tokens,
                                      int n, int start_pos){
    const int n_embd = cfg->n_embd, n_heads = cfg->n_heads;
    const int n_kv_h = cfg->n_kv_heads, hd = cfg->head_dim;
    const int q_dim = n_heads*hd, kv_dim = n_kv_h*hd;
    const int n_ff = cfg->n_ff, vocab = cfg->vocab_size;
    const int hk = cfg->ssm_d_state;
    const int nk = cfg->ssm_n_group;
    const int nv = cfg->ssm_dt_rank;
    const int hv = cfg->ssm_d_inner / (nv>0 ? nv : 1);
    const int key_dim = hk*nk, val_dim = hv*nv;
    const int conv_dim = key_dim*2 + val_dim;
    const int dc = cfg->ssm_d_conv > 1 ? cfg->ssm_d_conv : 4;
    const int nslots = dc - 1;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te || n <= 0) return NULL;
    if(hk <= 0 || nk <= 0 || nv <= 0 || hv <= 0 || conv_dim <= 0 || q_dim <= 0) return NULL;
    if(te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd || te->dims[1] != (uint64_t)vocab) return NULL;

    float *hn = NULL, *w_on = NULL, *logits = NULL;
    float *X = calloc((size_t)n*n_embd, sizeof(float));
    float *H = malloc((size_t)n*n_embd*sizeof(float));
    float *QKV  = malloc((size_t)n*conv_dim*sizeof(float));
    float *Z    = malloc((size_t)n*val_dim*sizeof(float));
    float *BETA = malloc((size_t)n*nv*sizeof(float));
    float *GA   = malloc((size_t)n*nv*sizeof(float));
    float *OO   = malloc((size_t)n*val_dim*sizeof(float));
    float *QFULL= malloc((size_t)n*2*q_dim*sizeof(float));
    float *K    = malloc((size_t)n*kv_dim*sizeof(float));
    float *V    = malloc((size_t)n*kv_dim*sizeof(float));
    float *AO   = malloc((size_t)n*q_dim*sizeof(float));
    float *FF   = malloc((size_t)n*n_ff*sizeof(float));
    float *FU   = malloc((size_t)n*n_ff*sizeof(float));
    float *FO   = malloc((size_t)n*n_embd*sizeof(float));

    float *cv = malloc((size_t)conv_dim*sizeof(float));
    float *qq = malloc((size_t)key_dim*sizeof(float));
    float *kk = malloc((size_t)key_dim*sizeof(float));
    float *vv = malloc((size_t)val_dim*sizeof(float));
    float *oo = malloc((size_t)val_dim*sizeof(float));
    float *q  = malloc((size_t)q_dim*sizeof(float));
    float *gt = malloc((size_t)q_dim*sizeof(float));
    if(!X||!H||!QKV||!Z||!BETA||!GA||!OO||!QFULL||!K||!V||!AO||!FF||!FU||!FO
       ||!cv||!qq||!kk||!vv||!oo||!q||!gt) goto fail;

    for(int b=0;b<n;b++)
        if(embed_row(f, te, tokens[b], n_embd, X+(size_t)b*n_embd)!=0) goto fail;

    char nm[96], nm2[96];
    for(int l=0;l<cfg->n_layers;l++){ mt_npu_set_cur_layer(l); g_current_layer = l;

        if(cfg->is_recr[l]){

            snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
            float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) goto fail;
            for(int b=0;b<n;b++) mt_ref_rms_norm(H+(size_t)b*n_embd, X+(size_t)b*n_embd, w, n_embd, cfg->rms_eps);
            free(w);

            { snprintf(nm,sizeof(nm),"blk.%d.attn_qkv.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, QKV, n, conv_dim, n_embd) != 0) goto fail; }
            { snprintf(nm,sizeof(nm),"blk.%d.attn_gate.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, Z, n, val_dim, n_embd) != 0) goto fail; }
            { snprintf(nm,sizeof(nm),"blk.%d.ssm_beta.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, BETA, n, nv, n_embd) != 0) goto fail; }
            { snprintf(nm,sizeof(nm),"blk.%d.ssm_alpha.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, GA, n, nv, n_embd) != 0) goto fail; }
            snprintf(nm,sizeof(nm),"blk.%d.ssm_dt.bias",l);
            snprintf(nm2,sizeof(nm2),"blk.%d.ssm_dt.weight",l);
            float *dt = deq_tensor(f, find_norm2(f, nm, nm2)); if(!dt) goto fail;
            snprintf(nm,sizeof(nm),"blk.%d.ssm_a",l);
            snprintf(nm2,sizeof(nm2),"blk.%d.ssm_a.weight",l);
            float *sa = deq_tensor(f, find_norm2(f, nm, nm2));
            if(!sa){ free(dt); goto fail; }
            {
                int allpos = 1;
                for(int i=0;i<nv;i++) if(sa[i] <= 0.0f){ allpos = 0; break; }
                if(allpos && nv > 0)
                    for(int i=0;i<nv;i++) sa[i] = -expf(sa[i]);
            }
            for(int b=0;b<n;b++){
                for(int i=0;i<nv;i++){
                    float be = BETA[(size_t)b*nv+i];
                    BETA[(size_t)b*nv+i] = 1.0f/(1.0f+expf(-be));
                    float v2 = GA[(size_t)b*nv+i] + dt[i];
                    GA[(size_t)b*nv+i] = (v2>20.0f?v2:logf(1.0f+expf(v2))) * sa[i];
                }
            }
            free(dt); free(sa);

            { snprintf(nm,sizeof(nm),"blk.%d.ssm_conv1d.weight",l);
              float *cw = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!cw) goto fail;
              snprintf(nm,sizeof(nm),"blk.%d.ssm_norm.weight",l);
              float *nw = deq_tensor(f, mt_gguf_find_tensor(f,nm));
              if(!nw){ free(cw); goto fail; }
              if(hv > 512){ free(cw); free(nw); goto fail; }
              for(int b=0;b<n;b++){
                  int pos = start_pos + b;
                  float *cs = mt_kv_conv_slot(kvc, l);
                  int slot = (pos % nslots + nslots) % nslots;
                  const float *qkv_b = QKV + (size_t)b*conv_dim;
                  for(int c=0;c<conv_dim;c++){
                      float acc = cw[(size_t)c*dc + (dc-1)] * qkv_b[c];
                      for(int k=0;k<=dc-2;k++){
                          int s2 = slot - (dc-1) + k;
                          while(s2 < 0) s2 += nslots;
                          s2 %= nslots;
                          acc += cw[(size_t)c*dc+k] * cs[(size_t)s2*conv_dim + c];
                      }
                      cv[c] = acc;
                  }
                  memcpy(cs + (size_t)slot*conv_dim, qkv_b, (size_t)conv_dim*sizeof(float));
                  mt_ref_silu(cv, conv_dim);
                  memcpy(qq, cv,               (size_t)key_dim*sizeof(float));
                  memcpy(kk, cv + key_dim,     (size_t)key_dim*sizeof(float));
                  memcpy(vv, cv + 2*key_dim,   (size_t)val_dim*sizeof(float));
                  for(int hh=0; hh<nk; hh++){
                      float *qp = qq + (size_t)hh*hk, *kp = kk + (size_t)hh*hk;
                      float n1=0,n2=0;
                      for(int i=0;i<hk;i++){ n1 += qp[i]*qp[i]; n2 += kp[i]*kp[i]; }
                      n1 = 1.0f/sqrtf(n1 > 1e-12f ? n1 : 1e-12f);
                      n2 = 1.0f/sqrtf(n2 > 1e-12f ? n2 : 1e-12f);
                      for(int i=0;i<hk;i++){ qp[i]*=n1; kp[i]*=n2; }
                  }
                  memset(oo, 0, (size_t)val_dim*sizeof(float));
                  gdn_rec_ctx rc2 = { mt_kv_ssm_slot(kvc,l), kk, qq, vv,
                                      BETA+(size_t)b*nv, GA+(size_t)b*nv,
                                      oo, nk, hk, hv };
                  mt_ref_parallel(gdn_rec_worker, &rc2, nv);
                  for(int hh=0; hh<nv; hh++){
                      float *op = oo + (size_t)hh*hv;
                      const float *zp = Z + (size_t)b*val_dim + (size_t)hh*hv;
                      float ss = 0;
                      for(int j=0;j<hv;j++) ss += op[j]*op[j];
                      ss = 1.0f/sqrtf(ss/(float)hv + cfg->rms_eps);
                      for(int j=0;j<hv;j++){
                          float zj = zp[j];
                          float sg = 1.0f/(1.0f + expf(-zj));
                          op[j] = op[j]*ss*nw[j]*zj*sg;
                      }
                  }
                  memcpy(OO + (size_t)b*val_dim, oo, (size_t)val_dim*sizeof(float));
              }
              free(cw); free(nw);
            }

            { snprintf(nm,sizeof(nm),"blk.%d.ssm_out.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, OO, FO, n, n_embd, val_dim) != 0) goto fail; }
            for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += FO[i2];
            snprintf(nm,sizeof(nm),"blk.%d.attn_post_norm.weight",l);
            { snprintf(nm2,sizeof(nm2),"blk.%d.post_attention_norm.weight",l);
              float *w = deq_tensor(f, find_norm2(f, nm, nm2)); if(!w) goto fail;
              for(int b=0;b<n;b++) mt_ref_rms_norm(H+(size_t)b*n_embd, X+(size_t)b*n_embd, w, n_embd, cfg->rms_eps);
              free(w); }
            { snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, FF, n, n_ff, n_embd) != 0) goto fail; }
            { snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, H, FU, n, n_ff, n_embd) != 0) goto fail; }
            if((size_t)n*n_ff > (size_t)INT_MAX) goto fail;
            if((size_t)n*n_ff > (size_t)INT_MAX) goto fail;
            mt_ref_silu_mul(FF, FU, (int)((size_t)n*n_ff));
            { snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
              mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
              if(mt_bmm(f, ti, FF, FO, n, n_embd, n_ff) != 0) goto fail; }
            for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += FO[i2];
            continue;
        }

        snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
        { float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!w) goto fail;
          for(int b=0;b<n;b++) mt_ref_rms_norm(H+(size_t)b*n_embd, X+(size_t)b*n_embd, w, n_embd, cfg->rms_eps);
          free(w); }
        { snprintf(nm,sizeof(nm),"blk.%d.attn_q.weight",l);
          mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
          if(mt_bmm(f, ti, H, QFULL, n, 2*q_dim, n_embd) != 0) goto fail; }
        { snprintf(nm,sizeof(nm),"blk.%d.attn_k.weight",l);
          mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
          if(mt_bmm(f, ti, H, K, n, kv_dim, n_embd) != 0) goto fail; }
        { snprintf(nm,sizeof(nm),"blk.%d.attn_v.weight",l);
          mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
          if(mt_bmm(f, ti, H, V, n, kv_dim, n_embd) != 0) goto fail; }

        { snprintf(nm,sizeof(nm),"blk.%d.attn_q_norm.weight",l);
          float *qn = deq_tensor(f, mt_gguf_find_tensor(f,nm)); if(!qn) goto fail;
          snprintf(nm,sizeof(nm),"blk.%d.attn_k_norm.weight",l);
          float *kn = deq_tensor(f, mt_gguf_find_tensor(f,nm));
          if(!kn){ free(qn); goto fail; }

          for(int b=0;b<n;b++){
              int pos = start_pos + b;
              for(int hh=0; hh<n_heads; hh++){
                  memcpy(q  + (size_t)hh*hd, QFULL + (size_t)b*2*q_dim + (size_t)hh*2*hd,       (size_t)hd*sizeof(float));
                  memcpy(gt + (size_t)hh*hd, QFULL + (size_t)b*2*q_dim + (size_t)hh*2*hd + hd,  (size_t)hd*sizeof(float));
                  mt_ref_rms_norm(q + (size_t)hh*hd, q + (size_t)hh*hd, qn, hd, cfg->rms_eps);
              }
              for(int hh=0; hh<n_kv_h; hh++)
                  mt_ref_rms_norm(K + (size_t)b*kv_dim + (size_t)hh*hd,
                                  K + (size_t)b*kv_dim + (size_t)hh*hd, kn, hd, cfg->rms_eps);
              mt_ref_rope_impl(q, K + (size_t)b*kv_dim, n_heads, n_kv_h, hd, pos,
                               cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);
              if(mt_kv_store(kvc, l, pos, K + (size_t)b*kv_dim, V + (size_t)b*kv_dim) != 0){
                  MT_DIAG("[kv] store failed layer=%d pos=%d (batch)\n", l, pos);
                  free(qn); free(kn); goto fail;
              }
              if(mt_ref_attention(q, mt_kv_layer_f32(kvc,l,0), mt_kv_layer_f32(kvc,l,1),
                                  AO + (size_t)b*q_dim, n_heads, n_kv_h, hd, pos+1) != 0){
                  free(qn); free(kn); goto fail;
              }
              for(int i2=0;i2<q_dim;i2++)
                  AO[(size_t)b*q_dim+i2] *= 1.0f/(1.0f + expf(-gt[i2]));
          }
          free(qn); free(kn);
        }

        { snprintf(nm,sizeof(nm),"blk.%d.attn_output.weight",l);
          mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
          if(mt_bmm(f, ti, AO, FO, n, n_embd, q_dim) != 0) goto fail; }
        for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += FO[i2];

        snprintf(nm,sizeof(nm),"blk.%d.attn_post_norm.weight",l);
        { snprintf(nm2,sizeof(nm2),"blk.%d.post_attention_norm.weight",l);
          float *w = deq_tensor(f, find_norm2(f, nm, nm2)); if(!w) goto fail;
          for(int b=0;b<n;b++) mt_ref_rms_norm(H+(size_t)b*n_embd, X+(size_t)b*n_embd, w, n_embd, cfg->rms_eps);
          free(w); }
        { snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
          mt_gguf_tensor_info *tg2 = mt_gguf_find_tensor(f,nm); if(!tg2) goto fail;
          snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
          mt_gguf_tensor_info *tu2 = mt_gguf_find_tensor(f,nm); if(!tu2) goto fail;
          if(tensor_shape2(f, tg2, n_ff, n_embd) != 0 ||
             tensor_shape2(f, tu2, n_ff, n_embd) != 0) goto fail;
          if(getenv("MT_NO_PAIR") == NULL && mt_bmm_pair(f, tg2, tu2, H, FF, FU, n, n_ff, n_embd) != 0){
              if(mt_bmm(f, tg2, H, FF, n, n_ff, n_embd) != 0) goto fail;
              if(mt_bmm(f, tu2, H, FU, n, n_ff, n_embd) != 0) goto fail;
          } }
        if((size_t)n*n_ff > (size_t)INT_MAX) goto fail;
        mt_ref_silu_mul(FF, FU, (int)((size_t)n*n_ff));
        { snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
          mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f,nm); if(!ti) goto fail;
          if(mt_bmm(f, ti, FF, FO, n, n_embd, n_ff) != 0) goto fail; }
        for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += FO[i2];
    }

    { float *last = X + (size_t)(n-1)*n_embd;
      hn = malloc((size_t)n_embd*sizeof(float));
      if(!hn) goto fail;
      mt_gguf_tensor_info *t_on = mt_gguf_find_tensor(f, "output.norm.weight");
      if(!t_on) t_on = mt_gguf_find_tensor(f, "output_norm.weight");
      if(!t_on) goto fail;
      w_on = deq_tensor(f, t_on);
      if(!w_on) goto fail;
      mt_ref_rms_norm(hn, last, w_on, n_embd, cfg->rms_eps);
      free(w_on); w_on = NULL;
      logits = malloc((size_t)vocab*sizeof(float));
      if(!logits) goto fail;
      free(hn);
      free(X); free(H); free(QKV); free(Z); free(BETA); free(GA); free(OO);
      free(QFULL); free(K); free(V); free(AO); free(FF); free(FU); free(FO);
      free(cv); free(qq); free(kk); free(vv); free(oo); free(q); free(gt);
      return logits;
    }
fail:
    free(hn); free(w_on); free(logits);
    free(X); free(H); free(QKV); free(Z); free(BETA); free(GA); free(OO);
    free(QFULL); free(K); free(V); free(AO); free(FF); free(FU); free(FO);
    free(cv); free(qq); free(kk); free(vv); free(oo); free(q); free(gt);
    return NULL;
}

float *mt_forward_batch(mt_gguf_file *f, const mt_cfg *cfg,
                        mt_kv_cache *kvc, const int *tokens, int n,
                        int start_pos){

    if(!kvc || n <= 0 || start_pos < 0) return NULL;
    if(start_pos > kvc->max_ctx - n) return NULL;

    if(cfg->is_hybrid)
        return mt_forward_batch_hybrid(f, cfg, kvc, tokens, n, start_pos);

    if(cfg->is_gpt2){
        float *last = NULL;
        for(int i=0;i<n;i++){
            float *lg = mt_forward_step_gpt2(f, cfg, kvc, tokens[i], start_pos+i);
            if(!lg){ free(last); return NULL; }
            if(last) free(last);
            last = lg;
        }
        return last;
    }
    if(n <= 0) return NULL;
    int n_embd = cfg->n_embd, n_heads = cfg->n_heads, n_kv_h = cfg->n_kv_heads;
    int n_ff = cfg->n_ff, head_dim = cfg->head_dim, kv_dim = cfg->kv_dim;
    int vocab = cfg->vocab_size;
    int q_dim = n_heads * head_dim;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te) return NULL;

    float *X = NULL, *H = NULL, *Q = NULL, *K = NULL, *V = NULL;
    float *AO = NULL, *G = NULL, *U = NULL, *O = NULL;
    float *hn = NULL, *w_on = NULL, *logits = NULL;
    char nm[64] = {0};
    if(te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd || te->dims[1] != (uint64_t)vocab) goto fail;
    X = calloc((size_t)n * n_embd, sizeof(float));
    H = calloc((size_t)n * n_embd, sizeof(float));
    Q = calloc((size_t)n * q_dim, sizeof(float));
    K = calloc((size_t)n * kv_dim, sizeof(float));
    V = calloc((size_t)n * kv_dim, sizeof(float));
    AO = calloc((size_t)n * q_dim, sizeof(float));
    G = calloc((size_t)n * n_ff, sizeof(float));
    U = calloc((size_t)n * n_ff, sizeof(float));
    O = calloc((size_t)n * n_embd, sizeof(float));
    if(!X || !H || !Q || !K || !V || !AO || !G || !U || !O) goto fail;

    if(getenv("MT_PF_LOG")) fprintf(stderr, "[bp] dense batch path n=%d\n", n);
    struct timespec _bp0, _bp1, _bp2;
    clock_gettime(CLOCK_MONOTONIC, &_bp0);
    for(int b=0;b<n;b++){
        if(embed_row(f, te, tokens[b], n_embd, X + (size_t)b*n_embd) != 0){
            fprintf(stderr, "[batch] embed fail token=%d\n", tokens[b]);
            goto fail;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &_bp1);
    for(int l=0;l<cfg->n_layers;l++){ mt_npu_set_cur_layer(l);
        double _p0 = _dp_ms();

        snprintf(nm,sizeof(nm),"blk.%d.attn_norm.weight",l);
        float *w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w){ fprintf(stderr,"[batch] deq %s fail\n", nm); goto fail; }
        for(int b=0;b<n;b++) mt_ref_rms_norm(H+(size_t)b*n_embd, X+(size_t)b*n_embd, w, n_embd, cfg->rms_eps);
        free(w);

        snprintf(nm,sizeof(nm),"blk.%d.attn_q.weight",l);
        mt_gguf_tensor_info *tq = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wq = tq ? mt_gguf_tensor_data(f,tq) : NULL;
        if(!Wq){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        if(tensor_shape2(f, tq, q_dim, n_embd) != 0) goto fail;

        snprintf(nm,sizeof(nm),"blk.%d.attn_k.weight",l);
        mt_gguf_tensor_info *tk = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wk = tk ? mt_gguf_tensor_data(f,tk) : NULL;
        if(!Wk){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        if(tensor_shape2(f, tk, kv_dim, n_embd) != 0) goto fail;

        snprintf(nm,sizeof(nm),"blk.%d.attn_v.weight",l);
        mt_gguf_tensor_info *tv = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wv = tv ? mt_gguf_tensor_data(f,tv) : NULL;
        if(!Wv){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        if(tensor_shape2(f, tv, kv_dim, n_embd) != 0) goto fail;
        { mt_mm_job _j[3];
          _j[0].W = Wq; _j[0].type = tq->type; _j[0].Y = Q; _j[0].rows = q_dim;  _j[0].cols = n_embd;
          _j[1].W = Wk; _j[1].type = tk->type; _j[1].Y = K; _j[1].rows = kv_dim; _j[1].cols = n_embd;
          _j[2].W = Wv; _j[2].type = tv->type; _j[2].Y = V; _j[2].rows = kv_dim; _j[2].cols = n_embd;
          if(n < 2 || mt_ref_matmul_multi(_j, 3, H, n) != 0){
              if(mt_bmm(f, tq, H, Q, n, q_dim, n_embd) != 0) goto fail;
              if(mt_bmm(f, tk, H, K, n, kv_dim, n_embd) != 0) goto fail;
              if(mt_bmm(f, tv, H, V, n, kv_dim, n_embd) != 0) goto fail;
          } }
        { double _p1 = _dp_ms(); g_dp[0] += _p1 - _p0; _p0 = _p1; }

        snprintf(nm,sizeof(nm),"blk.%d.attn_q.bias",l);
        float *b = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(b){ for(int k=0;k<n;k++) for(int j=0;j<q_dim;j++) Q[(size_t)k*q_dim+j]+=b[j]; free(b); }
        snprintf(nm,sizeof(nm),"blk.%d.attn_k.bias",l);
        b = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(b){ for(int k=0;k<n;k++) for(int j=0;j<kv_dim;j++) K[(size_t)k*kv_dim+j]+=b[j]; free(b); }
        snprintf(nm,sizeof(nm),"blk.%d.attn_v.bias",l);
        b = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(b){ for(int k=0;k<n;k++) for(int j=0;j<kv_dim;j++) V[(size_t)k*kv_dim+j]+=b[j]; free(b); }

        for(int b2=0;b2<n;b2++){
            mt_ref_rope_impl(Q+(size_t)b2*q_dim, K+(size_t)b2*kv_dim,
                             n_heads, n_kv_h, head_dim, start_pos+b2,
                             cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);
        }

        for(int b2=0;b2<n;b2++){
            if(mt_kv_store(kvc, l, start_pos+b2, K+(size_t)b2*kv_dim, V+(size_t)b2*kv_dim) != 0){
                MT_DIAG("[kv] store failed layer=%d pos=%d (batch)\n", l, start_pos+b2);
                goto fail;
            }
        }

        { double _p2 = _dp_ms(); g_dp[1] += _p2 - _p0; _p0 = _p2; }
        float *lk = mt_kv_layer_f32(kvc, l, 0);
        float *lv = mt_kv_layer_f32(kvc, l, 1);
        if(!lk || !lv){ fprintf(stderr,"[batch] kv layer view %d fail\n", l); goto fail; }
        mt_ref_attention_batch(Q, lk, lv, AO, n, q_dim, start_pos,
                               n_heads, n_kv_h, head_dim);

        { double _p3 = _dp_ms(); g_dp[2] += _p3 - _p0; _p0 = _p3; }
        snprintf(nm,sizeof(nm),"blk.%d.attn_output.weight",l);
        mt_gguf_tensor_info *to = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wo = to ? mt_gguf_tensor_data(f,to) : NULL;
        if(!Wo){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        if(tensor_shape2(f, to, n_embd, q_dim) != 0 ||
           mt_bmm(f, to, AO, O, n, n_embd, q_dim) != 0) goto fail;
        for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += O[i2];

        snprintf(nm,sizeof(nm),"blk.%d.ffn_norm.weight",l);
        w = deq_tensor(f, mt_gguf_find_tensor(f,nm));
        if(!w){ fprintf(stderr,"[batch] deq %s fail\n", nm); goto fail; }
        for(int b2=0;b2<n;b2++) mt_ref_rms_norm(H+(size_t)b2*n_embd, X+(size_t)b2*n_embd, w, n_embd, cfg->rms_eps);
        free(w);

        { double _p4 = _dp_ms(); g_dp[3] += _p4 - _p0; _p0 = _p4; }
        snprintf(nm,sizeof(nm),"blk.%d.ffn_gate.weight",l);
        mt_gguf_tensor_info *tg = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wg = tg ? mt_gguf_tensor_data(f,tg) : NULL;
        if(!Wg){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        double _q0 = _dp_ms();
        if(tensor_shape2(f, tg, n_ff, n_embd) != 0 ||
           mt_bmm(f, tg, H, G, n, n_ff, n_embd) != 0) goto fail;
        { double _q1 = _dp_ms(); g_fs[0] += _q1 - _q0; _q0 = _q1; }

        snprintf(nm,sizeof(nm),"blk.%d.ffn_up.weight",l);
        mt_gguf_tensor_info *tu = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wu = tu ? mt_gguf_tensor_data(f,tu) : NULL;
        if(!Wu){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        _q0 = _dp_ms();
        if(tensor_shape2(f, tu, n_ff, n_embd) != 0 ||
           mt_bmm(f, tu, H, U, n, n_ff, n_embd) != 0) goto fail;
        { double _q1 = _dp_ms(); g_fs[1] += _q1 - _q0; _q0 = _q1; }

        mt_ref_silu_mul(G, U, (int)((size_t)n*n_ff));
        { double _q1 = _dp_ms(); g_fs[2] += _q1 - _q0; _q0 = _q1; }

        snprintf(nm,sizeof(nm),"blk.%d.ffn_down.weight",l);
        mt_gguf_tensor_info *td = mt_gguf_find_tensor(f,nm);
        const uint8_t *Wd = td ? mt_gguf_tensor_data(f,td) : NULL;
        if(!Wd){ fprintf(stderr,"[batch] tensor_data %s fail\n", nm); goto fail; }
        if(tensor_shape2(f, td, n_embd, n_ff) != 0 ||
           mt_bmm(f, td, G, O, n, n_embd, n_ff) != 0) goto fail;
        { double _q1 = _dp_ms(); g_fs[3] += _q1 - _q0; }
        for(size_t i2=0;i2<(size_t)n*n_embd;i2++) X[i2] += O[i2];
        { double _p5 = _dp_ms(); g_dp[4] += _p5 - _p0; }
    }

    float *last = X + (size_t)(n-1)*n_embd;
    hn = malloc((size_t)n_embd*sizeof(float));
    if(!hn) goto fail;
    mt_gguf_tensor_info *t_on = mt_gguf_find_tensor(f, "output.norm.weight");
    if(!t_on) t_on = mt_gguf_find_tensor(f, "output_norm.weight");
    if(!t_on){ fprintf(stderr,"[batch] output (norm) weight not found\n"); goto fail; }
    w_on = deq_tensor(f, t_on);
    if(!w_on) goto fail;
    mt_ref_rms_norm(hn, last, w_on, n_embd, cfg->rms_eps);
    free(w_on); w_on = NULL;

    clock_gettime(CLOCK_MONOTONIC, &_bp2);
    { double _lay = (_bp2.tv_sec-_bp1.tv_sec)*1e3 + (_bp2.tv_nsec-_bp1.tv_nsec)/1e6;
      double _tot __attribute__((unused)) = (_bp2.tv_sec-_bp0.tv_sec)*1e3 + (_bp2.tv_nsec-_bp0.tv_nsec)/1e6;
      if(getenv("MT_PF_LOG"))
          fprintf(stderr, "[bp] layers %.0f ms | norm+qkv %.0f | qknorm+rope+kv %.0f | attn %.0f | oproj+postnorm %.0f | ffn %.0f\n",
                  _lay, g_dp[0], g_dp[1], g_dp[2], g_dp[3], g_dp[4]);
      if(getenv("MT_PF_LOG"))
          fprintf(stderr, "[bp] ffn split: gate %.0f | up %.0f | silu %.0f | down %.0f ms\n",
                  g_fs[0], g_fs[1], g_fs[2], g_fs[3]); }
    logits = malloc((size_t)vocab*sizeof(float));
    if(!logits) goto fail;
    const uint8_t *te_mm = mt_gguf_tensor_data(f,te);
    if(te_mm){
        int gpu_ok = 0;
        if(g_ngl > 0 && mt_gpu_ready() && !g_force_f32
           && mt_gpu_tensor_supported("token_embd.weight")){
            if(mt_gpu_matvec("token_embd.weight", hn, logits, vocab, n_embd) == 0)
                gpu_ok = 1;
        }
        if(!gpu_ok && mt_ref_matmul(te_mm, te->type, hn, logits, 1, vocab, n_embd) != 0) goto fail;
    } else {

        int blck = mt_type_blck(te->type), tsz = mt_type_size(te->type);
        if(blck <= 0 || tsz <= 0 || blck > 256 || n_embd % blck != 0){
            fprintf(stderr,"[batch] bad embedding type/block\n");
            goto fail;
        }
        int nblk = n_embd / blck;
        size_t rb = (size_t)nblk * (size_t)tsz;
        uint8_t *row_buf = rb ? malloc(rb) : NULL;
        float wbuf[256];
        if(!row_buf){
            fprintf(stderr,"[batch] row_buf alloc failed\n");
            goto fail;
        }
        for(int r=0;r<vocab;r++){
            if(mt_gguf_tensor_pread_at(f, te, row_buf, rb, (uint64_t)r*rb) != 0){
                fprintf(stderr,"[batch] embedding row %d pread failed\n", r);
                free(row_buf); free(hn); free(logits);
                goto fail;
            }
            float acc=0;
            for(int blk=0;blk<nblk;blk++){
                mt_dequantize_row(te->type, row_buf+(size_t)blk*tsz, wbuf, blck);
                for(int j=0;j<blck;j++) acc += wbuf[j] * hn[(size_t)blk*blck+j];
            }
            logits[r] = acc;
        }
        free(row_buf);
    }
    free(hn);
    free(X);free(H);free(Q);free(K);free(V);free(AO);free(G);free(U);free(O);
    return logits;

fail:
    if(!g_batch_dumped){ g_batch_dumped = 1; mt_dump_similar_tensors(f, nm); }
    free(hn); free(w_on); free(logits);
    free(X);free(H);free(Q);free(K);free(V);free(AO);free(G);free(U);free(O);
    return NULL;
}

static float *g_dc_buf[10] = {0};
static size_t g_dc_cap[10] = {0};
static int dc_scratch_ensure(int i, size_t n){
    if(n <= g_dc_cap[i]) return 0;
    float *p = (float*)realloc(g_dc_buf[i], n * sizeof(float));
    if(!p) return -1;
    g_dc_buf[i] = p; g_dc_cap[i] = n;
    return 0;
}


int mt_forward_decode_batch(mt_gguf_file *f, const mt_cfg *cfg,
                            mt_kv_cache **kvcs, const int *tokens,
                            const int *positions, int n, float *logits_out){
    if(!f || !cfg || !kvcs || !tokens || !positions || !logits_out || n <= 0) return -1;
    if(cfg->is_hybrid || cfg->is_gpt2) return -2;
    if(lt_ensure(f, cfg->n_layers) != 0) return -1;

    const int n_embd = cfg->n_embd, n_heads = cfg->n_heads, n_kv_h = cfg->n_kv_heads;
    const int n_ff = cfg->n_ff, head_dim = cfg->head_dim, kv_dim = cfg->kv_dim;
    const int vocab = cfg->vocab_size, q_dim = n_heads * head_dim;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te || te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd ||
       te->dims[1] != (uint64_t)vocab) return -2;

    for(int b = 0; b < n; b++){
        if(!kvcs[b] || positions[b] < 0 || positions[b] >= kvcs[b]->max_ctx) return -3;
    }

    int rc = -1;
    float *X = NULL, *H = NULL, *Q = NULL, *K = NULL, *V = NULL;
    float *AO = NULL, *G = NULL, *U = NULL, *O = NULL, *HN = NULL;
    if(dc_scratch_ensure(0,(size_t)n*n_embd) || dc_scratch_ensure(1,(size_t)n*n_embd) ||
       dc_scratch_ensure(2,(size_t)n*q_dim)  || dc_scratch_ensure(3,(size_t)n*kv_dim) ||
       dc_scratch_ensure(4,(size_t)n*kv_dim) || dc_scratch_ensure(5,(size_t)n*q_dim) ||
       dc_scratch_ensure(6,(size_t)n*n_ff)   || dc_scratch_ensure(7,(size_t)n*n_ff) ||
       dc_scratch_ensure(8,(size_t)n*n_embd) || dc_scratch_ensure(9,(size_t)n*n_embd)) goto done;
    X=g_dc_buf[0]; H=g_dc_buf[1]; Q=g_dc_buf[2]; K=g_dc_buf[3]; V=g_dc_buf[4];
    AO=g_dc_buf[5]; G=g_dc_buf[6]; U=g_dc_buf[7]; O=g_dc_buf[8]; HN=g_dc_buf[9];
    memset(X, 0, (size_t)n*n_embd*sizeof(float));

    for(int b = 0; b < n; b++){
        if(embed_row(f, te, tokens[b], n_embd, X + (size_t)b * n_embd) != 0) goto done;
    }

    for(int l = 0; l < cfg->n_layers; l++){
        mt_npu_set_cur_layer(l);

        { float *own=NULL; const float *w = deq_ro(f, g_lt[l].attn_norm, &own);
          if(!w){ free(own); goto done; }
          for(int b = 0; b < n; b++)
              mt_ref_rms_norm(H + (size_t)b*n_embd, X + (size_t)b*n_embd, w, n_embd, cfg->rms_eps);
          free(own); }

        mt_gguf_tensor_info *tq = g_lt[l].attn_q;
        mt_gguf_tensor_info *tk = g_lt[l].attn_k;
        mt_gguf_tensor_info *tv = g_lt[l].attn_v;
        if(!tq || !tk || !tv) goto done;
        if(mt_bmm(f, tq, H, Q, n, q_dim, n_embd) != 0) goto done;
        if(mt_bmm(f, tk, H, K, n, kv_dim, n_embd) != 0) goto done;
        if(mt_bmm(f, tv, H, V, n, kv_dim, n_embd) != 0) goto done;

        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_q_b, &own);
          if(bb){ for(int b = 0; b < n; b++) for(int j = 0; j < q_dim; j++) Q[(size_t)b*q_dim+j] += bb[j]; free(own); } }
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_k_b, &own);
          if(bb){ for(int b = 0; b < n; b++) for(int j = 0; j < kv_dim; j++) K[(size_t)b*kv_dim+j] += bb[j]; free(own); } }
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_v_b, &own);
          if(bb){ for(int b = 0; b < n; b++) for(int j = 0; j < kv_dim; j++) V[(size_t)b*kv_dim+j] += bb[j]; free(own); } }

        for(int b = 0; b < n; b++)
            mt_ref_rope_impl(Q + (size_t)b*q_dim, K + (size_t)b*kv_dim,
                             n_heads, n_kv_h, head_dim, positions[b],
                             cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);

        for(int b = 0; b < n; b++){
            if(mt_kv_store(kvcs[b], l, positions[b],
                           K + (size_t)b*kv_dim, V + (size_t)b*kv_dim) != 0) goto done;
        }

        for(int b = 0; b < n; b++){
            if(mt_ref_attention(Q + (size_t)b*q_dim,
                                mt_kv_layer_f32(kvcs[b], l, 0),
                                mt_kv_layer_f32(kvcs[b], l, 1),
                                AO + (size_t)b*q_dim,
                                n_heads, n_kv_h, head_dim, positions[b] + 1) != 0) goto done;
        }

        mt_gguf_tensor_info *to = g_lt[l].attn_out;
        if(!to) goto done;
        if(mt_bmm(f, to, AO, O, n, n_embd, q_dim) != 0) goto done;
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_out_b, &own);
          if(bb){ for(int b = 0; b < n; b++) for(int j = 0; j < n_embd; j++) O[(size_t)b*n_embd+j] += bb[j]; free(own); } }
        for(size_t i = 0; i < (size_t)n * n_embd; i++) X[i] += O[i];

        { float *own=NULL; const float *w = deq_ro(f, g_lt[l].ffn_norm, &own);
          if(!w){ free(own); goto done; }
          for(int b = 0; b < n; b++)
              mt_ref_rms_norm(H + (size_t)b*n_embd, X + (size_t)b*n_embd, w, n_embd, cfg->rms_eps);
          free(own); }

        mt_gguf_tensor_info *tg = g_lt[l].ffn_gate;
        mt_gguf_tensor_info *tu = g_lt[l].ffn_up;
        mt_gguf_tensor_info *td = g_lt[l].ffn_down;
        if(!tg || !tu || !td) goto done;
        if(mt_bmm(f, tg, H, G, n, n_ff, n_embd) != 0) goto done;
        if(mt_bmm(f, tu, H, U, n, n_ff, n_embd) != 0) goto done;
        mt_ref_silu_mul(G, U, (int)((size_t)n * n_ff));
        if(mt_bmm(f, td, G, O, n, n_embd, n_ff) != 0) goto done;
        for(size_t i = 0; i < (size_t)n * n_embd; i++) X[i] += O[i];
    }

    mt_gguf_tensor_info *t_on = mt_gguf_find_tensor(f, "output.norm.weight");
    if(!t_on) t_on = mt_gguf_find_tensor(f, "output_norm.weight");
    if(!t_on) goto done;
    { float *own=NULL; const float *w = deq_ro(f, t_on, &own);
      if(!w){ free(own); goto done; }
      for(int b = 0; b < n; b++)
          mt_ref_rms_norm(HN + (size_t)b*n_embd, X + (size_t)b*n_embd, w, n_embd, cfg->rms_eps);
      free(own); }

    if(mt_bmm(f, te, HN, logits_out, n, vocab, n_embd) != 0) goto done;
    rc = 0;

done:
    return rc;
}

int mt_forward_prefill_multi(mt_gguf_file *f, const mt_cfg *cfg,
                             mt_kv_cache **kvcs, int *const *ids, const int *lens,
                             int n_seq, float *logits_out){
    if(!f || !cfg || !kvcs || !ids || !lens || !logits_out || n_seq <= 0) return -1;
    if(cfg->is_hybrid || cfg->is_gpt2) return -2;
    if(n_seq > 64) return -4;
    if(lt_ensure(f, cfg->n_layers) != 0) return -1;

    const int n_embd = cfg->n_embd, n_heads = cfg->n_heads, n_kv_h = cfg->n_kv_heads;
    const int n_ff = cfg->n_ff, head_dim = cfg->head_dim, kv_dim = cfg->kv_dim;
    const int vocab = cfg->vocab_size, q_dim = n_heads * head_dim;

    mt_gguf_tensor_info *te = mt_gguf_find_tensor(f, "token_embd.weight");
    if(!te || te->n_dims != 2 || te->dims[0] != (uint64_t)n_embd ||
       te->dims[1] != (uint64_t)vocab) return -2;

    int off[64];
    int T = 0;
    for(int s = 0; s < n_seq; s++){
        if(!kvcs[s] || !ids[s] || lens[s] <= 0) return -3;
        off[s] = T;
        T += lens[s];
    }
    if(T <= 0) return -3;

    int rc = -1;
    float *X = NULL, *H = NULL, *Q = NULL, *K = NULL, *V = NULL;
    float *AO = NULL, *G = NULL, *U = NULL, *O = NULL, *HN = NULL;
    if(dc_scratch_ensure(0,(size_t)T*n_embd) || dc_scratch_ensure(1,(size_t)T*n_embd) ||
       dc_scratch_ensure(2,(size_t)T*q_dim)  || dc_scratch_ensure(3,(size_t)T*kv_dim) ||
       dc_scratch_ensure(4,(size_t)T*kv_dim) || dc_scratch_ensure(5,(size_t)T*q_dim) ||
       dc_scratch_ensure(6,(size_t)T*n_ff)   || dc_scratch_ensure(7,(size_t)T*n_ff) ||
       dc_scratch_ensure(8,(size_t)T*n_embd) || dc_scratch_ensure(9,(size_t)n_seq*n_embd)) goto done;
    X=g_dc_buf[0]; H=g_dc_buf[1]; Q=g_dc_buf[2]; K=g_dc_buf[3]; V=g_dc_buf[4];
    AO=g_dc_buf[5]; G=g_dc_buf[6]; U=g_dc_buf[7]; O=g_dc_buf[8]; HN=g_dc_buf[9];
    memset(X, 0, (size_t)T*n_embd*sizeof(float));

    for(int s = 0; s < n_seq; s++)
        for(int j = 0; j < lens[s]; j++)
            if(embed_row(f, te, ids[s][j], n_embd, X + (size_t)(off[s]+j)*n_embd) != 0) goto done;

    for(int l = 0; l < cfg->n_layers; l++){
        mt_npu_set_cur_layer(l);

        { float *own=NULL; const float *w = deq_ro(f, g_lt[l].attn_norm, &own);
          if(!w){ free(own); goto done; }
          for(int t = 0; t < T; t++)
              mt_ref_rms_norm(H + (size_t)t*n_embd, X + (size_t)t*n_embd, w, n_embd, cfg->rms_eps);
          free(own); }

        mt_gguf_tensor_info *tq = g_lt[l].attn_q;
        mt_gguf_tensor_info *tk = g_lt[l].attn_k;
        mt_gguf_tensor_info *tv = g_lt[l].attn_v;
        if(!tq || !tk || !tv) goto done;
        for(int t0 = 0; t0 < T; t0 += 32){
            int tb = T - t0 < 32 ? T - t0 : 32;
            mt_mm_job _j[3];
            _j[0].W = mt_gguf_tensor_data(f, tq); _j[0].type = tq->type;
            _j[0].Y = Q + (size_t)t0*q_dim; _j[0].rows = q_dim;  _j[0].cols = n_embd;
            _j[1].W = mt_gguf_tensor_data(f, tk); _j[1].type = tk->type;
            _j[1].Y = K + (size_t)t0*kv_dim; _j[1].rows = kv_dim; _j[1].cols = n_embd;
            _j[2].W = mt_gguf_tensor_data(f, tv); _j[2].type = tv->type;
            _j[2].Y = V + (size_t)t0*kv_dim; _j[2].rows = kv_dim; _j[2].cols = n_embd;
            if(tb >= 2 && mt_ref_matmul_multi(_j, 3, H + (size_t)t0*n_embd, tb) == 0) continue;
            if(mt_bmm(f, tq, H + (size_t)t0*n_embd, Q + (size_t)t0*q_dim, tb, q_dim, n_embd) != 0) goto done;
            if(mt_bmm(f, tk, H + (size_t)t0*n_embd, K + (size_t)t0*kv_dim, tb, kv_dim, n_embd) != 0) goto done;
            if(mt_bmm(f, tv, H + (size_t)t0*n_embd, V + (size_t)t0*kv_dim, tb, kv_dim, n_embd) != 0) goto done;
        }

        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_q_b, &own);
          if(bb){ for(int t = 0; t < T; t++) for(int j = 0; j < q_dim; j++) Q[(size_t)t*q_dim+j] += bb[j]; } free(own); }
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_k_b, &own);
          if(bb){ for(int t = 0; t < T; t++) for(int j = 0; j < kv_dim; j++) K[(size_t)t*kv_dim+j] += bb[j]; } free(own); }
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_v_b, &own);
          if(bb){ for(int t = 0; t < T; t++) for(int j = 0; j < kv_dim; j++) V[(size_t)t*kv_dim+j] += bb[j]; } free(own); }

        for(int s = 0; s < n_seq; s++)
            for(int j = 0; j < lens[s]; j++)
                mt_ref_rope_impl(Q + (size_t)(off[s]+j)*q_dim, K + (size_t)(off[s]+j)*kv_dim,
                                 n_heads, n_kv_h, head_dim, j,
                                 cfg->rope_theta, cfg->rope_type, cfg->partial_rotary_factor);

        for(int s = 0; s < n_seq; s++)
            for(int j = 0; j < lens[s]; j++)
                if(mt_kv_store(kvcs[s], l, j, K + (size_t)(off[s]+j)*kv_dim,
                               V + (size_t)(off[s]+j)*kv_dim) != 0) goto done;

          for(int s = 0; s < n_seq; s++){
              mt_ref_attention_batch(Q + (size_t)off[s]*q_dim,
                                     mt_kv_layer_f32(kvcs[s], l, 0),
                                     mt_kv_layer_f32(kvcs[s], l, 1),
                                     AO + (size_t)off[s]*q_dim,
                                     lens[s], q_dim, 0, n_heads, n_kv_h, head_dim);
          }

        mt_gguf_tensor_info *to = g_lt[l].attn_out;
        if(!to) goto done;
        for(int t0 = 0; t0 < T; t0 += 32){
            int tb = T - t0 < 32 ? T - t0 : 32;
            if(mt_bmm(f, to, AO + (size_t)t0*q_dim, O + (size_t)t0*n_embd, tb, n_embd, q_dim) != 0) goto done;
        }
        { float *own=NULL; const float *bb = deq_ro(f, g_lt[l].attn_out_b, &own);
          if(bb){ for(int t = 0; t < T; t++) for(int j = 0; j < n_embd; j++) O[(size_t)t*n_embd+j] += bb[j]; } free(own); }
        for(size_t i = 0; i < (size_t)T * n_embd; i++) X[i] += O[i];

        { float *own=NULL; const float *w = deq_ro(f, g_lt[l].ffn_norm, &own);
          if(!w){ free(own); goto done; }
          for(int t = 0; t < T; t++)
              mt_ref_rms_norm(H + (size_t)t*n_embd, X + (size_t)t*n_embd, w, n_embd, cfg->rms_eps);
          free(own); }

        mt_gguf_tensor_info *tg = g_lt[l].ffn_gate;
        mt_gguf_tensor_info *tu = g_lt[l].ffn_up;
        mt_gguf_tensor_info *td = g_lt[l].ffn_down;
        if(!tg || !tu || !td) goto done;
        for(int t0 = 0; t0 < T; t0 += 32){
            int tb = T - t0 < 32 ? T - t0 : 32;
            if(mt_bmm_pair(f, tg, tu, H + (size_t)t0*n_embd,
                           G + (size_t)t0*n_ff, U + (size_t)t0*n_ff, tb, n_ff, n_embd) != 0){
                if(mt_bmm(f, tg, H + (size_t)t0*n_embd, G + (size_t)t0*n_ff, tb, n_ff, n_embd) != 0) goto done;
                if(mt_bmm(f, tu, H + (size_t)t0*n_embd, U + (size_t)t0*n_ff, tb, n_ff, n_embd) != 0) goto done;
            }
        }
        mt_ref_silu_mul(G, U, (int)((size_t)T * n_ff));
        for(int t0 = 0; t0 < T; t0 += 32){
            int tb = T - t0 < 32 ? T - t0 : 32;
            if(mt_bmm(f, td, G + (size_t)t0*n_ff, O + (size_t)t0*n_embd, tb, n_embd, n_ff) != 0) goto done;
        }
        for(size_t i = 0; i < (size_t)T * n_embd; i++) X[i] += O[i];
    }

    for(int s = 0; s < n_seq; s++)
        memcpy(HN + (size_t)s*n_embd, X + (size_t)(off[s] + lens[s] - 1)*n_embd,
               (size_t)n_embd * sizeof(float));

    mt_gguf_tensor_info *t_on = mt_gguf_find_tensor(f, "output.norm.weight");
    if(!t_on) t_on = mt_gguf_find_tensor(f, "output_norm.weight");
    if(!t_on) goto done;
    { float *own=NULL; const float *w = deq_ro(f, t_on, &own);
      if(!w){ free(own); goto done; }
      for(int s = 0; s < n_seq; s++)
          mt_ref_rms_norm(HN + (size_t)s*n_embd, HN + (size_t)s*n_embd, w, n_embd, cfg->rms_eps);
      free(own); }

    if(mt_bmm(f, te, HN, logits_out, n_seq, vocab, n_embd) != 0) goto done;
    rc = 0;

done:
    for(int i = 0; i < 10; i++)
        if(g_dc_cap[i] > (64u << 20)){ free(g_dc_buf[i]); g_dc_buf[i] = NULL; g_dc_cap[i] = 0; }
    return rc;
}

