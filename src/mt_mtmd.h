#ifndef MT_MTMD_H
#define MT_MTMD_H
#include <stdint.h>
#include <stddef.h>
#include "mt_gguf.h"

#define MTMD_MAGIC      "MTMD\0\0\0\0"
#define MTMD_VERSION    1
#define MTMD_HDR        192
#define MTMD_DIR_ENTRY  104

enum {
    MTMD_KV_STRING   = 1,
    MTMD_KV_U32      = 2,
    MTMD_KV_I32      = 3,
    MTMD_KV_F32      = 4,
    MTMD_KV_U64      = 5,
    MTMD_KV_STRARRAY = 6
};

#define MTMK_MAGIC 0x4B544D4Du

long mt_mtml_nbytes(uint32_t type, uint32_t ndim, const uint32_t ne[4]);

int mt_mtmd_pack(const char *gguf_path, const char *out_path, int dxa, int dxb, int verbose);

mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap);
int mt_mtmd_is_file(const char *path);

#endif
