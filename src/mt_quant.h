#ifndef MT_QUANT_H
#define MT_QUANT_H

#include <stdint.h>
#include <stddef.h>

enum mt_ggml_type {
    MT_GGML_TYPE_F32  = 0,
    MT_GGML_TYPE_F16  = 1,
    MT_GGML_TYPE_Q4_0 = 2,
    MT_GGML_TYPE_Q4_1 = 3,
    MT_GGML_TYPE_Q5_0 = 6,
    MT_GGML_TYPE_Q5_1 = 7,
    MT_GGML_TYPE_Q8_0 = 8,
    MT_GGML_TYPE_Q8_1 = 9,
    MT_GGML_TYPE_Q2_K = 10,
    MT_GGML_TYPE_Q3_K = 11,
    MT_GGML_TYPE_Q4_K = 12,
    MT_GGML_TYPE_Q5_K = 13,
    MT_GGML_TYPE_Q6_K = 14,
    MT_GGML_TYPE_Q8_K = 15,
    MT_GGML_TYPE_BF16 = 30,

    MT_GGML_TYPE_IQ2_XXS = 16,
    MT_GGML_TYPE_IQ2_XS  = 17,
    MT_GGML_TYPE_IQ3_XXS = 18,
    MT_GGML_TYPE_IQ1_S   = 19,
    MT_GGML_TYPE_IQ4_NL  = 20,
    MT_GGML_TYPE_IQ3_S   = 21,
    MT_GGML_TYPE_IQ2_S   = 22,
    MT_GGML_TYPE_IQ4_XS  = 23,
    MT_GGML_TYPE_IQ1_M   = 29,
    MT_GGML_TYPE_TQ1_0   = 34,
    MT_GGML_TYPE_TQ2_0   = 35,
    MT_GGML_TYPE_MXFP4   = 39,
};

#define QK4_0 32
#define QK_MXFP4 32
#define QK4_1 32
#define QK5_0 32
#define QK5_1 32
#define QK8_0 32
#define QK8_1 32
#define QK_K  256

#define MT_GGML_TYPE_Q4_0_PACKED 1024

typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;

typedef struct { uint16_t d; uint8_t qs[16]; } block_iq4_nl;

typedef struct {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
} block_iq4_xs;

typedef struct { uint16_t d; uint16_t qs[QK_K/8]; } block_iq2_xxs;

typedef struct { uint16_t d; uint8_t qs[3*QK_K/8]; } block_iq3_xxs;

typedef struct { uint16_t d; uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; } block_iq2_xs;

typedef struct {
    uint16_t d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  signs[QK_K/8];
    uint8_t  scales[QK_K/64];
} block_iq3_s;

typedef struct {
    uint16_t d;
    uint8_t  qs[QK_K/4];
    uint8_t  qh[QK_K/32];
    uint8_t  scales[QK_K/32];
} block_iq2_s;

typedef struct {
    uint16_t d;
    uint8_t  qs[QK_K/8];
    uint16_t qh[QK_K/32];
} block_iq1_s;

typedef struct {
    uint8_t qs[QK_K/8];
    uint8_t qh[QK_K/16];
    uint8_t scales[QK_K/32];
} block_iq1_m;

typedef struct {
    uint8_t  qs[(QK_K - 4*QK_K/64)/5];
    uint8_t  qh[QK_K/64];
    uint16_t d;
} block_tq1_0;

typedef struct {
    uint8_t  qs[QK_K/4];
    uint16_t d;
} block_tq2_0;

typedef struct {
    uint8_t e;
    uint8_t qs[16];
} block_mxfp4;
typedef struct { uint16_t d; uint16_t m; uint8_t qs[16]; } block_q4_1;
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; } block_q5_0;
typedef struct { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; } block_q5_1;
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
typedef struct { uint16_t d; uint16_t s; int8_t qs[32]; } block_q8_1;
typedef struct { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; } block_q2_K;
typedef struct { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; } block_q3_K;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct __attribute__((packed)) { uint16_t d; uint8_t sc[5]; uint8_t qs[120]; } block_q4kl;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } block_q6_K;
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8_K;

float    fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

void dequantize_row_q4_0(const block_q4_0 *x, float *y, int64_t k);
void dequantize_row_q4_1(const block_q4_1 *x, float *y, int64_t k);
void dequantize_row_q5_0(const block_q5_0 *x, float *y, int64_t k);
void dequantize_row_q5_1(const block_q5_1 *x, float *y, int64_t k);
void dequantize_row_q8_0(const block_q8_0 *x, float *y, int64_t k);
void dequantize_row_q8_1(const block_q8_1 *x, float *y, int64_t k);
void dequantize_row_q2_K(const block_q2_K *x, float *y, int64_t k);
void dequantize_row_q3_K(const block_q3_K *x, float *y, int64_t k);
void dequantize_row_q4_K(const block_q4_K *x, float *y, int64_t k);
void dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k);
void dequantize_row_q6_K(const block_q6_K *x, float *y, int64_t k);
void dequantize_row_q8_K(const block_q8_K *x, float *y, int64_t k);
void dequantize_row_iq4_nl(const block_iq4_nl *x, float *y, int64_t k);
void dequantize_row_iq4_xs(const block_iq4_xs *x, float *y, int64_t k);
void dequantize_row_iq2_xxs(const block_iq2_xxs *x, float *y, int64_t k);
void dequantize_row_iq3_xxs(const block_iq3_xxs *x, float *y, int64_t k);
void dequantize_row_iq2_xs(const block_iq2_xs *x, float *y, int64_t k);
void dequantize_row_iq3_s(const block_iq3_s *x, float *y, int64_t k);
void dequantize_row_iq2_s(const block_iq2_s *x, float *y, int64_t k);
void dequantize_row_iq1_s(const block_iq1_s *x, float *y, int64_t k);
void dequantize_row_iq1_m(const block_iq1_m *x, float *y, int64_t k);
void dequantize_row_tq1_0(const block_tq1_0 *x, float *y, int64_t k);
void dequantize_row_tq2_0(const block_tq2_0 *x, float *y, int64_t k);
void dequantize_row_mxfp4(const block_mxfp4 *x, float *y, int64_t k);

int  mt_type_has_vec_dot(uint32_t type);

void quantize_row_q4_0(const float *src, block_q4_0 *dst, int64_t k);

typedef struct { uint32_t d; uint32_t qs[4]; } mt_gpu_q4_block;
void pack_q4_0_to_gpu(const block_q4_0 *src, mt_gpu_q4_block *dst, int64_t n_blocks);

int         mt_type_size(uint32_t type);
int         mt_type_blck(uint32_t type);
const char *mt_type_name(uint32_t type);
int         mt_dequantize_row(uint32_t type, const void *src, float *dst, int64_t n);

void mt_quantize_row_q8_0_pub(const float *x, block_q8_0 *y, int64_t k);
void mt_quantize_row_q4_K_pub(const float *x, block_q4_K *y, int64_t k);
void mt_quantize_row_q5_K_pub(const float *x, block_q5_K *y, int64_t k);
void mt_quantize_row_q6_K_pub(const float *x, block_q6_K *y, int64_t k);
void mt_quantize_row_q4_0_pub(const float *x, block_q4_0 *y, int64_t k);
void mt_quantize_row_q4_1_pub(const float *x, block_q4_1 *y, int64_t k);
void mt_quantize_row_q5_0_pub(const float *x, block_q5_0 *y, int64_t k);
void mt_quantize_row_q5_1_pub(const float *x, block_q5_1 *y, int64_t k);
void mt_quantize_row_tq2_0_pub(const float *x, block_tq2_0 *y, int64_t k);
void mt_quantize_row_mxfp4_pub(const float *x, block_mxfp4 *y, int64_t k);
void mt_quantize_row_iq4_nl_pub(const float *x, block_iq4_nl *y, int64_t k);
void mt_quantize_row_q2_K_pub(const float *x, block_q2_K *y, int64_t k);
void mt_quantize_row_iq2_xxs_pub(const float *x, block_iq2_xxs *y, int64_t k);
void mt_quantize_row_iq4_xs_pub(const float *x, block_iq4_xs *y, int64_t k);
void mt_quantize_row_tq1_0_pub(const float *x, block_tq1_0 *y, int64_t k);
void mt_quantize_row_q3_K_pub(const float *x, block_q3_K *y, int64_t k);
void mt_quantize_row_iq3_xxs_pub(const float *x, block_iq3_xxs *y, int64_t k);
void mt_quantize_row_iq2_xs_pub (const float *x, block_iq2_xs  *y, int64_t k);
void mt_quantize_row_iq3_s_pub  (const float *x, block_iq3_s   *y, int64_t k);
void mt_quantize_row_iq2_s_pub  (const float *x, block_iq2_s   *y, int64_t k);
void mt_quantize_row_iq1_s_pub  (const float *x, block_iq1_s   *y, int64_t k);
void mt_quantize_row_iq1_m_pub  (const float *x, block_iq1_m   *y, int64_t k);
int  mt_quantize_row(int type, const float *x, void *out, int64_t k);

void  mt_quantize_row_q8_K(const float *x, block_q8_K *y, int k);
void  mt_quantize_row_q8_0(const float *x, block_q8_0 *y, int k);

void  mt_quantize_row_q8_0_pub(const float *x, block_q8_0 *y, int64_t k);
void  mt_quantize_row_q4_K_pub(const float *x, block_q4_K *y, int64_t k);
void  mt_quantize_row_q5_K_pub(const float *x, block_q5_K *y, int64_t k);
void  mt_quantize_row_q6_K_pub(const float *x, block_q6_K *y, int64_t k);
int   mt_quantize_row(int type, const float *x, void *out, int64_t k);

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
void  mt_vec_dot_q3_K_q8_K_multi_ilp(const block_q3_K *w,
        const block_q8_K *const *av, int nq, int nb, float *sumf);
#endif
void  mt_vec_dot_q4_K_q8_K_multi(const block_q4_K *w,
                                const block_q8_K *const *av, int nq, int nb, float *sumf);
void  mt_vec_dot_q6_K_q8_K_multi(const block_q6_K *w,
                                const block_q8_K *const *av, int nq, int nb, float *sumf);
void  mt_vec_dot_q3_K_q8_K_multi(const block_q3_K *w,
                                 const block_q8_K *const *av,
                                 int nq, int nb, float *sumf);

float mt_vec_dot_q2_K_q8_K(const block_q2_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q3_K_q8_K(const block_q3_K *w, const block_q8_K *a, int nb);

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
float mt_vec_dot_q3_K_q8_K_neon(const block_q3_K *w, const block_q8_K *a, int nb);
#endif
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

void  mt_vec_dot_q3_K_q8_K_2row_neon(const block_q3_K *w0, const block_q3_K *w1,
                                    const block_q8_K *a, int nb, float *o0, float *o1);

void  mt_vec_dot_q3_K_q8_K_4row_neon(const block_q3_K *w0, const block_q3_K *w1,
                                    const block_q3_K *w2, const block_q3_K *w3,
                                    const block_q8_K *a, int nb,
                                    float *o0, float *o1, float *o2, float *o3);
#endif
float mt_vec_dot_q4_K_q8_K(const block_q4_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q4kl_q8_K(const block_q4kl *w, const block_q8_K *a, int nb);
float mt_vec_dot_q5_K_q8_K(const block_q5_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q6_K_q8_K(const block_q6_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q8_K_q8_K(const block_q8_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q4_0_q8_0(const block_q4_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q5_0_q8_0(const block_q5_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q4_0_q8_0_packed(const uint8_t *qs, const uint16_t *d,
                                     const block_q8_0 *a, int nb);
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
float mt_vec_dot_q4_0_q8_0_neon(const block_q4_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q5_0_q8_0_neon(const block_q5_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q8_0_q8_0_neon(const block_q8_0 *w, const block_q8_0 *a, int nb);
#endif
void  mt_repack_q5_0_row(const void *src, int8_t *dst_qs, uint16_t *dst_d, int nblk);
float mt_dot_q5r_q8_0(const int8_t *w, const uint16_t *dw,
                      const block_q8_0 *a, const float *ad, int nb);
#define MT_Q5R4_BLK (128 + 8)
void  mt_repack_q5_0_4rows(const void *s0, const void *s1, const void *s2, const void *s3,
                           uint8_t *dst, int nblk);
#define MT_Q5N4_BLK (64 + 16 + 8)
void  mt_dot_q5_0_q8_0_t8(const void *wrow, const block_q8_0 *a, const float *ad,
                          int nb, int astride, float out[8]);
void  mt_repack_q5_0_4rows_nat(const void *s0, const void *s1, const void *s2, const void *s3,
                               uint8_t *dst, int nblk);
void  mt_dot_q5n4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                       int nb, float *out4);
void  mt_dot_q5n4_q8_0_b4(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                          int nb, int astride, float out[4][4]);
void  mt_dequant_q4r4_row(const uint8_t *group, size_t group_bytes, int row,
                          float *out, int cols);
void  mt_dot_q4r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                       int nb, float *out4);
void  mt_dot_q4r4_q8_0_b4(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                          int nb, int astride, float out[4][4]);
void  mt_dot_q5r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                       int nb, float *out4);
/* 4-row repack kernels: implementations in mt_quant.c are built on all
   platforms; declarations must stay outside the ARM-only block above so
   x86 builds can see them (fixes clang implicit-declaration errors). */
#define MT_Q4R4_BLK (64 + 8)
void  mt_repack_f32_4rows_4bit(const float *w0, const float *w1, const float *w2, const float *w3,
                               uint8_t *dst, int cols, double *err2, double *sig2);
void  mt_repack_q5_0_4rows_4bit(const void *s0, const void *s1, const void *s2, const void *s3,
                                uint8_t *dst, int nblk);
float mt_vec_dot_q8_0_q8_0(const block_q8_0 *w, const block_q8_0 *a, int nb);

/* x86-64 AVX2 kernels (mt_simd_x86.c). Selected at runtime when the CPU has
   AVX2; the implementations live in a separate TU so the rest of the build
   stays portable. Non-x86 builds provide stubs that are never called. */
int   mt_x86_avx2(void);

int   mt_dequant_row_x86(unsigned type, const void *src, float *dst, int64_t n);
int   mt_silu_x86(float *x, int n);
int   mt_softmax_x86(float *x, int n);
int   mt_mul_x86(float *a, const float *b, int n);
int   mt_silu_mul_x86(float *a, const float *b, int n);
int   mt_rms_norm_x86(float *out, const float *x, const float *w, int n, float eps);
extern int (*mt_dequant_row_x86_hook)(unsigned type, const void *src, float *dst, int64_t n);

int   mt_k16_ok(void);
void  mt_k16_build_q4(const void *w, int rowstride, int nblk, uint8_t *q, float *sc);
void  mt_k16_build_q6(const void *w, int rowstride, int nblk, uint8_t *q, float *sc);
void  mt_k16_build_q8(const void *w, int rowstride, int nblk, uint8_t *q, float *sc);
int   mt_k16_row4(unsigned type, const uint8_t *q, const float *sc,
                  const block_q8_K *const *av, int nq, int nblk, float *out);
int   mt_x8_ok(void);
void  mt_x8_build(unsigned type, const void *w, int nb, uint8_t *q);
void  mt_x8_scales(unsigned type, const void *w, int nb, float *sc);
int   mt_x8_row_k(unsigned type, const uint8_t *qx, const void *w, const float *scb, const void *const *av, int nq, int nb, float *out);
int   mt_mm_multi_row_k(unsigned type, const void *wrow,
                        const block_q8_K *const *av, int nq, int nblk, float *out);
typedef struct {
    const void *W;
    unsigned type;
    float *Y;
    int rows, cols;
} mt_mm_job;

int   mt_ref_matmul_multi(const mt_mm_job *jobs, int nj, const float *X, int batch);
int   mt_ref_matmul_pair(const void *W1, const void *W2, unsigned type,
                        const float *X, float *Y1, float *Y2,
                        int batch, int rows, int cols);
int   mt_mm_multi_row(unsigned type, const void *wrow, 
                      const block_q8_0 *const *av, const float *asc,
                      int nq, int nblk, float *out);
int   mt_q4v_row(const void *wrow, const block_q8_K *const *av, int nq, int nb, float *out);
void *mt_q5v_prepare(const block_q8_0 *const *av, const float *asc, int nq, int nblk);
int   mt_q5v_rows(void *h, const void *wrow, float *out);
void  mt_q5v_free(void *h);
float mt_vec_dot_q4_K_q8_K_avx2(const block_q4_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q6_K_q8_K_avx2(const block_q6_K *w, const block_q8_K *a, int nb);
float mt_vec_dot_q8_0_q8_0_avx2(const block_q8_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q4_0_q8_0_avx2(const block_q4_0 *w, const block_q8_0 *a, int nb);
float mt_vec_dot_q5_0_q8_0_avx2(const block_q5_0 *w, const block_q8_0 *a, int nb);
float mt_dot_q5r_q8_0_avx2(const int8_t *w, const uint16_t *dw,
                           const block_q8_0 *a, const float *ad, int nb);
void  mt_dot_q5r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                            int nb, float *out4);
void  mt_dot_q4r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                            int nb, float *out4);
void  mt_dot_q4r4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                               int nb, int astride, float out[4][4]);
void  mt_dot_q5n4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                            int nb, float *out4);
void  mt_dot_q5n4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                               int nb, int astride, float out[4][4]);
float mt_dot_f32_avx2(const float *a, const float *b, int n);
float mt_dot_f32_neon(const float *a, const float *b, int n);
int   mt_arm_hw_dotprod(void);

#endif
float mt_dotf_avx2(const float *a, const float *b, int n);
