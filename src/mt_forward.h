#ifndef MT_FORWARD_H
#define MT_FORWARD_H
#include "mt_gguf.h"
#include "mt_family.h"
#include "mt_kv.h"

typedef struct {
    int n_layers, n_embd, n_heads, n_kv_heads, n_ff, head_dim, kv_dim, vocab_size;
    float rope_theta, rms_eps;
    int   rope_type;
    float partial_rotary_factor;
    int   tok_im_start, tok_im_end;
    int   n_pos;
    int   is_gpt2;
    mt_model_info info;

    int   is_hybrid;
    int   ssm_d_conv;
    int   ssm_d_inner;
    int   ssm_d_state;
    int   ssm_dt_rank;
    int   ssm_n_group;
    int   full_attn_interval;
    int   n_recr;
    int   is_recr[512];
} mt_cfg;

int mt_cfg_read(mt_gguf_file *f, mt_cfg *cfg);
void mt_forward_k16_prebuild(mt_gguf_file *f, int n_layer, int n_embd, int n_ff);
void mt_forward_i8_prebuild(mt_gguf_file *f, int n_layer, int n_embd, int n_ff);

float *mt_forward_one(mt_gguf_file *f, const mt_cfg *cfg,
                      int token_id, int pos,
                      const float *kv_k, const float *kv_v, int n_kv);

float *mt_forward_step_emb(mt_gguf_file *f, const mt_cfg *cfg,
                           struct mt_kv_cache *kvc, const float *emb, int pos);
float *mt_forward_step_embed(mt_gguf_file *f, const mt_cfg *cfg,
                             struct mt_kv_cache *kvc, const float *emb, int pos);
float *mt_forward_step(mt_gguf_file *f, const mt_cfg *cfg,
                       struct mt_kv_cache *kvc, int token_id, int pos);
float *mt_forward_step_into(mt_gguf_file *f, const mt_cfg *cfg,
                            struct mt_kv_cache *kvc, int token_id, int pos,
                            float *logits_out);
float *mt_forward_step_gpt2(mt_gguf_file *f, const mt_cfg *cfg,
                            struct mt_kv_cache *kvc, int token_id, int pos);
float *mt_forward_batch(mt_gguf_file *f, const mt_cfg *cfg,
                        mt_kv_cache *kvc, const int *tokens, int n,
                        int start_pos);
int mt_forward_decode_batch(mt_gguf_file *f, const mt_cfg *cfg,
                            mt_kv_cache **kvcs, const int *tokens,
                            const int *positions, int n, float *logits_out);
int mt_forward_prefill_multi(mt_gguf_file *f, const mt_cfg *cfg,
                             mt_kv_cache **kvcs, int *const *ids, const int *lens,
                             int n_seq, float *logits_out);
void mt_forward_deq_cache_clear(void);
void mt_forward_prerepack(mt_gguf_file *f);
int  mt_forward_set_q5r_mode(int m);
int  mt_forward_set_rrffn(int on);
#endif

