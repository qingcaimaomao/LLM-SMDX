#ifndef MT_GPU_H
#define MT_GPU_H
#include "mt_gguf.h"

int  mt_gpu_init(mt_gguf_file *f, int ngl);
void mt_gpu_shutdown(void);
int  mt_gpu_ready(void);
const char *mt_gpu_backend_name(void);
int  mt_gpu_tensor_supported(const char *name);
int  mt_gpu_matvec(const char *name, const float *x, float *y, int rows, int cols);
void mt_gpu_stats(void);
int  mt_gpu_backend_check(void);
#endif
