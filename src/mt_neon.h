#ifndef MT_NEON_H
#define MT_NEON_H
#include <stdint.h>
#include <stddef.h>

int mt_matvec_quant_neon(const void *W, unsigned type,
                         const float *x, float *y, int rows, int cols);
void mt_dequantize_row_neon(unsigned type, const void *src, float *dst, int64_t n);
float mt_dot_quant_neon(const void *row, unsigned type, const float *x, int cols);
int mt_neon_silu(float *x, int n);
int mt_neon_silu_mul(float *a, const float *b, int n);
int mt_neon_softmax(float *x, int n);
int mt_neon_rms_norm(float *out, const float *x, const float *w, int n, float eps);
#endif
