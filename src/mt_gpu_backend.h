/* GPU */

#ifndef MT_GPU_BACKEND_H
#define MT_GPU_BACKEND_H
#include <stddef.h>
#include <stdint.h>

 

#define MT_GPU_BACKEND_ABI 1

typedef struct mt_gpu_backend_ops {
    const char *name;
    int abi_version;

    int  (*probe)(void);
    int  (*init)(void);
    void (*shutdown)(void);

    int  (*alloc_bytes)(size_t bytes, int device_local, uint32_t *out_idx);
    int  (*write_bytes)(uint32_t idx, size_t offset, const void *src, size_t len);
    int  (*read_host)(uint32_t idx, size_t offset, void *dst, size_t len);
    int  (*q4k_matvec)(uint32_t W, size_t w_off, uint32_t x, uint32_t y,
                       uint32_t rows, uint32_t cols, double *out_ms);
    void (*stats)(void);
} mt_gpu_backend_ops_t;

#endif
