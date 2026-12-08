#ifndef MT_DX_H
#define MT_DX_H

#include <stdint.h>
#include <stddef.h>
#include "mt_quant.h"

#define MT_DX_BASE   2048u
#define MT_DX_LAST   2303u
#define MT_DX_BLK    128
#define MT_DX4K_TYPE 0x7F000001u
#define MT_DX4L_TYPE 0x7F000002u

int      mt_dx_is(uint32_t type);
uint32_t mt_dx_make(int a, int b);
int      mt_dx_bits(uint32_t type, int *a, int *b);
int      mt_dx_size(uint32_t type);
size_t   mt_dx_row_bytes(int a, int b, int cols);
size_t   mt_dx_tensor_bytes(int a, int b, int rows, int cols);

uint8_t *mt_dx_quantize_tensor(const void *W, uint32_t stype, int rows, int cols,
                               int a, int b);
int      mt_dx_quantize_row(const float *x, int cols, int a, int b, uint8_t *out);
void     mt_dx_dequant_row(uint32_t type, const void *src, float *dst, int64_t n);
float    mt_dx_dot(uint32_t type, const uint8_t *row, const block_q8_K *a, int nb);
const void *mt_dx_q4k_cache(const void *W, uint32_t type, int rows, int cols, int *padded_cols);
int  mt_dx_q4c_register(const void *W, int rows, int cols, void *q4, size_t stride, int lite);
void mt_dx_inner_parallel(int on);
int      mt_dx_q4k_lite(const void *W);
size_t   mt_dx_q4k_stride(const void *W);
int      mt_dx_dot2(uint32_t type, const uint8_t *r0, const uint8_t *r1,
                   const block_q8_K *a, int nb, float *o0, float *o1);
int      mt_dx_dot4(uint32_t type, const uint8_t *r0, const uint8_t *r1,
                   const uint8_t *r2, const uint8_t *r3,
                   const block_q8_K *a, int nb, float *o);

#endif
