#ifndef MT_KV_H
#define MT_KV_H
#include <stddef.h>
#include <stdint.h>

 

 

enum { MT_KV_F32 = 0, MT_KV_F16 = 1, MT_KV_Q8_0 = 2, MT_KV_Q4_0 = 3,
       MT_KV_Q4_1 = 4, MT_KV_Q5_1 = 5 };

typedef struct mt_kv_cache {
    int n_layers, max_ctx, kv_dim;
    int kv_type;        
     

    int  n_slots;       
    int *layer_slot;    
    void *k;            
    void *v;
    float *tmp;         
    int n_used;

     

    int   d_conv;           
    int   conv_dim;         
    int   n_v_heads, head_v_dim, head_k_dim;
    float *conv_state;      
    float *ssm_state;       
    int   conv_pos;         
    int   idsm_ext;         
} mt_kv_cache;

const char *mt_kv_type_name(int t);
void mt_kv_set_ext_alloc(void *(*fn)(size_t));

mt_kv_cache *mt_kv_create(int n_layers, int max_ctx, int kv_dim);
mt_kv_cache *mt_kv_create_typed(int n_layers, int max_ctx, int kv_dim, int kv_type);
 

mt_kv_cache *mt_kv_create_typed_map(int n_layers, int max_ctx, int kv_dim, int kv_type,
                                    const int *is_gdn);
 

/* mt_kv_load / mt_kv_save 返回码（数值保持不变，仅命名） */
enum {
    MT_KV_OK          =  0,
    MT_KV_ERR_IO      = -1,   /* 打不开、读失败、内存不足 */
    MT_KV_ERR_LAYOUT  = -2,   /* 层数/ctx/kv_dim/kv_type/槽位 与当前缓存不匹配 */
    MT_KV_ERR_CORRUPT = -3,   /* 文件截断、CRC 不符 */
    MT_KV_ERR_MAGIC   = -4    /* 不是 KV 快照 */
};

double mt_kv_plan_bytes(int n_layers, int max_ctx, int kv_dim, int kv_type,
                        const int *is_gdn, int *out_kv_layers, double *out_per_ctx);
void         mt_kv_free(mt_kv_cache *c);

 
int   mt_kv_init_gdn(mt_kv_cache *c, int d_conv, int conv_dim,
                     int n_v_heads, int head_v_dim, int head_k_dim);
float *mt_kv_conv_slot(mt_kv_cache *c, int layer);
float *mt_kv_ssm_slot(mt_kv_cache *c, int layer);

 
/* 0 = 写入成功；-1 = 参数/范围非法；-2 = 缓存未分配（写入被跳过） */
int  mt_kv_store(mt_kv_cache *c, int layer, int pos, const float *k, const float *v);

 

float *mt_kv_layer_f32(mt_kv_cache *c, int layer, int is_v);

 
static inline float *mt_kv_K(mt_kv_cache *c,int layer,int pos){
    if(c->kv_type != MT_KV_F32) return NULL;
    int s = c->layer_slot ? c->layer_slot[layer] : layer;
    if(s < 0) return NULL;
    return (float*)c->k + ((size_t)s*c->max_ctx + pos)*c->kv_dim;
}
static inline float *mt_kv_V(mt_kv_cache *c,int layer,int pos){
    if(c->kv_type != MT_KV_F32) return NULL;
    int s = c->layer_slot ? c->layer_slot[layer] : layer;
    if(s < 0) return NULL;
    return (float*)c->v + ((size_t)s*c->max_ctx + pos)*c->kv_dim;
}
int mt_kv_save(mt_kv_cache *c, const char *path);
int mt_kv_load(mt_kv_cache *c, const char *path);
#endif
