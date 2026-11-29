/* Vulkan */

#ifndef MT_VK11_H
#define MT_VK11_H
#include <stdint.h>
#include <stddef.h>

int  mt_vk11_probe(void);
int  mt_vk11_init(void);
void mt_vk11_shutdown(void);

int  mt_vk11_upload_f32(const float *data, size_t count, uint32_t *out_idx);
int  mt_vk11_readback_f32(uint32_t idx, float *dst, size_t count);
int  mt_vk11_alloc_bytes(size_t bytes, int device_local, uint32_t *out_idx);
int  mt_vk11_write_bytes(uint32_t idx, size_t offset, const void *src, size_t len);

int  mt_vk11_matvec(uint32_t W, uint32_t x, uint32_t y,
                    uint32_t rows, uint32_t cols);

int  mt_vk11_kv_alloc(uint32_t n_kv, uint32_t head_dim,
                      uint32_t *K, uint32_t *V);
int  mt_vk11_kv_append(uint32_t K, uint32_t V, uint32_t block_off,
                       const float *k_row, const float *v_row,
                       uint32_t head_dim);

int  mt_vk11_attention(uint32_t Q, uint32_t K, uint32_t V, uint32_t out,
                       uint32_t n_heads, uint32_t head_dim, uint32_t n_kv);

int  mt_vk11_q4k_init(const uint32_t *spv, size_t spv_len);
int  mt_vk11_q4k_matvec(uint32_t W_buf, size_t W_uint_off,
                        uint32_t x_buf, uint32_t y_buf,
                        uint32_t rows, uint32_t cols,
                        double *out_gpu_ms);
int  mt_vk11_read_host(uint32_t idx, size_t byte_off, void *dst, size_t len);
int mt_vk11_q3k_init(const uint32_t *spv, size_t len);
int mt_vk11_q5k_init(const uint32_t *spv, size_t len);
int mt_vk11_q6k_init(const uint32_t *spv, size_t len);
int mt_vk11_quant_matvec(int which, uint32_t W, size_t W_off, uint32_t x, uint32_t y,
                         uint32_t rows, uint32_t cols, double *ms);
void mt_vk11_begin_layer(void);
int  mt_vk11_end_layer(void);
#endif
