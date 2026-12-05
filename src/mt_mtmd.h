#ifndef MT_MTMD_H
#define MT_MTMD_H
#include <stdint.h>
#include <stddef.h>
#include "mt_gguf.h"

#define MTML_MAGIC 0x4C544D4Du    
#define MTMK_MAGIC 0x4B544D4Du    
#define MTMV_MAGIC 0x564D544Du    
#define MTMD_VERSION 1

#define MTML_DIR_ENTRY 104
 
int mt_mtml_layout(const uint8_t *ml, uint32_t n, int *nmlen, int *f_type, int *f_ndim, int *f_ne, int *f_off);    
#define MTML_DATA_ALIGN 4096

typedef struct {
    char     name[64];
    uint32_t type;
    uint32_t ndim;
    uint32_t ne[4];
    uint64_t offset;      
    uint64_t nbytes;
} mtml_entry;

 
 
long mt_mtml_nbytes(uint32_t type, uint32_t ndim, const uint32_t ne[4]);

 
 
int mt_mtmd_pack(const char *gguf_path, const char *out_path, int dxa, int dxb, int verbose);

 
 
mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap);

#endif
