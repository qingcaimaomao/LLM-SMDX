#ifndef MT_REF_H
#define MT_REF_H
#include <stdint.h>
#include <stddef.h>

void mt_ref_rms_norm(float *out, const float *x, const float *w, int n, float eps);
void mt_ref_rope_impl(float *q, float *k, int n_heads, int n_kv_heads,
                      int head_dim, int pos, float rope_theta, int rope_type,
                      float partial_rotary_factor);
void mt_ref_rope(float *q, float *k, int n_heads, int n_kv_heads,
                 int head_dim, int pos, float rope_theta, int rope_type);
void mt_ref_rope_neox(float *q, float *k,
                      int n_heads, int n_kv_heads, int head_dim,
                      int pos, float rope_theta);
void mt_ref_silu(float *x, int n);
int  mt_ref_silu_mul(float *a, const float *b, int n);

void mt_ref_layernorm(float *out, const float *x, const float *w, const float *b,
                      int n, float eps);

void mt_ref_gelu(float *x, int n);
void mt_ref_softmax(float *x, int n);
void mt_ref_matvec(const float *W, const float *x, float *y, int rows, int cols);
int  mt_ref_attention(const float *Q, const float *K, const float *V, float *out,
                     int n_heads, int n_kv_heads, int head_dim, int n_kv);
void mt_ref_attention_batch(const float *Q, const float *K, const float *V, float *out,
                            int n_tokens, int q_dim, int start_pos,
                            int n_heads, int n_kv_heads, int head_dim);
void mt_ref_set_threads(int n);

void mt_ref_parallel(void (*fn)(void *ctx, int tid, int begin, int end),
                     void *ctx, int n_items);
const char *mt_ref_bind_info(void);
int  mt_ref_get_threads(void);
void mt_ref_warmup(int threads, int ms);
extern double g_t_mv, g_t_at;
extern double g_t_norm, g_t_rope, g_t_kv, g_t_ele, g_t_head;
int  mt_ref_matvec_q5n4(const void *blob, size_t group_bytes,
                        const float *x, float *y, int rows, int cols);
int  mt_ref_matvec_q5r4(const void *blob, size_t group_bytes,
                        const float *x, float *y, int rows, int cols);
int  mt_ref_matvec_q4r4(const void *blob, size_t group_bytes,
                        const float *x, float *y, int rows, int cols);
int  mt_ref_matmul_q5_0_t8(const void *W, const float *X, float *Y,
                           int batch, int rows, int cols);
int  mt_ref_matmul_q5n4(const void *blob, size_t group_bytes, const float *X, float *Y,
                        int batch, int rows, int cols);
int  mt_ref_matmul_int4(const void *blob, size_t group_bytes, const float *X, float *Y,
                        int batch, int rows, int cols);
int  mt_ref_matmul_blk(const void *W, unsigned type, const float *X, float *Y,
                       int batch, int rows, int cols);
int  mt_ref_matvec_q5r(const int8_t *qs, const uint16_t *dw, size_t row_bytes,
                       const float *x, float *y, int rows, int cols);
int  mt_ref_matvec_quant(const void *W, unsigned type,
                         const float *x, float *y, int rows, int cols);
void mt_x8_free_all(void);
void mt_ref_k16_warm(const void *W, unsigned type, int rows, int nblk);
int  mt_ref_i8_warm(const void *W, unsigned type, int rows, int cols);
int  mt_ref_matmul_i8_pair(const void *W1, const void *W2, unsigned type,
                           const float *X, float *Y1, float *Y2,
                           int batch, int rows, int cols);
int  mt_ref_matmul(const void *W, unsigned type,
                   const float *X, float *Y,
                   int batch, int rows, int cols);
void mt_ref_set_log_cb(void (*cb)(const char *));
void mt_ref_cand_set(const int *idx, int n);
void mt_ref_cand_clear(void);
int  mt_ref_cand_count(void);
void mt_ref_cand_active(int on);
#endif
