#ifndef MT_GGUF_H
#define MT_GGUF_H

#include <stdint.h>
#include <stddef.h>

#define MT_GGUF_MAGIC       0x46554747u
#define MT_GGUF_VERSION     3
#define MT_TENSOR_ALIGNMENT 32

enum mt_gguf_type {
    MT_GGUF_TYPE_UINT8=0,  MT_GGUF_TYPE_INT8=1,
    MT_GGUF_TYPE_UINT16=2, MT_GGUF_TYPE_INT16=3,
    MT_GGUF_TYPE_UINT32=4, MT_GGUF_TYPE_INT32=5,
    MT_GGUF_TYPE_FLOAT32=6,MT_GGUF_TYPE_BOOL=7,
    MT_GGUF_TYPE_STRING=8, MT_GGUF_TYPE_ARRAY=9,
    MT_GGUF_TYPE_UINT64=10,MT_GGUF_TYPE_INT64=11,
    MT_GGUF_TYPE_FLOAT64=12,
};

typedef struct {
    uint32_t  type;
    uint64_t  count;
    void     *items;
} mt_gguf_array;

typedef struct {
    char     *key;
    uint32_t  type;
    void     *value;
} mt_gguf_kv;

typedef struct {
    char     *name;
    uint32_t  n_dims;
    uint64_t  dims[4];
    uint32_t  type;
    uint64_t  offset;

    void     *q4_cache;
    size_t    q4_bytes;
    void     *q5r_cache;
    size_t    q5r_bytes;
    int       q5r_borrowed;

    int       shard;
} mt_gguf_tensor_info;

typedef struct {
    int                fd;
    uint8_t           *map_base;
    size_t             map_len;
    int                use_mmap;
    uint64_t           file_size;
    uint64_t           data_section_offset;
    const uint8_t     *data_base;
} mt_gguf_shard;

typedef struct {
    uint32_t           version;
    uint64_t           tensor_count;
    uint64_t           kv_count;
    mt_gguf_kv        *kvs;
    mt_gguf_tensor_info *tensors;

    uint64_t           data_section_offset;
    uint64_t           file_size;
    int                use_mmap;
    int                fd;
    uint8_t           *map_base;
    size_t             map_len;

    void              *meta_buf;
    const uint8_t     *data_base;

    void              *q4_out_cache;
    size_t             q4_out_bytes;

    uint32_t          *name_idx;
    uint32_t           name_idx_cap;

    mt_gguf_shard     *shards;
    int                nshards;
} mt_gguf_file;

mt_gguf_file *mt_gguf_open(const char *path, int prefer_mmap);
int mt_gguf_parse_header(const uint8_t *base, uint64_t file_size, mt_gguf_file *f);
void          mt_gguf_close(mt_gguf_file *f);
mt_gguf_kv   *mt_gguf_find_kv(mt_gguf_file *f, const char *key);
mt_gguf_tensor_info *mt_gguf_find_tensor(mt_gguf_file *f, const char *name);

const uint8_t *mt_gguf_tensor_data(mt_gguf_file *f,
                                   const mt_gguf_tensor_info *ti);
int  mt_gguf_tensor_pread(mt_gguf_file *f, const mt_gguf_tensor_info *ti,
                          void *dst, size_t len);
int  mt_gguf_tensor_pread_at(mt_gguf_file *f, const mt_gguf_tensor_info *ti,
                             void *dst, size_t len, uint64_t tioff);
int  mt_gguf_nshards(mt_gguf_file *f);
int  mt_gguf_tensor_bounds(mt_gguf_file *f, const mt_gguf_tensor_info *ti, size_t need);
void mt_gguf_dump(mt_gguf_file *f);
int  mt_gguf_validate_tensor_layout(mt_gguf_file *f);

/* Human readable reason for the last mt_gguf_open()/parse failure. */
const char *mt_gguf_error(void);

void mt_gguf_preload(mt_gguf_file *f);
int  mt_gguf_preload_pct(void);
#endif
