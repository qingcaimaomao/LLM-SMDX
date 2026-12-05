#ifndef MT_DX_H
#define MT_DX_H

#include <stdint.h>
#include <stddef.h>
#include "mt_quant.h"

#define MT_DX_BASE   2048u
#define MT_DX_LAST   2303u
#define MT_DX_BLK    128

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

#endif
