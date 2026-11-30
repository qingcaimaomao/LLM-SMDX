#ifndef MT_ZIP_H
#define MT_ZIP_H
#include <stdint.h>
#include <stddef.h>

typedef struct mt_zip_writer mt_zip_writer;

mt_zip_writer *mt_zip_begin(const char *path);
 
int  mt_zip_add(mt_zip_writer *z, const char *name, const void *data, size_t len);
 

int  mt_zip_stream_begin(mt_zip_writer *z, const char *name, uint64_t total_len);
int  mt_zip_stream_write(mt_zip_writer *z, const void *buf, size_t len);
int  mt_zip_stream_end(mt_zip_writer *z);

uint64_t mt_zip_tell(mt_zip_writer *z);
int  mt_zip_end(mt_zip_writer *z);
void mt_zip_discard(mt_zip_writer *z);

 
typedef struct {
    char    name[64];
    uint64_t local_off;     
    uint64_t data_off;      
    uint64_t csize;
    uint64_t usize;
    uint32_t method;
    uint32_t crc;
    int      valid;         
} mt_zip_entry;

typedef struct {
    int          fd;
    uint64_t     file_size;
    mt_zip_entry *entries;
    int          n;
} mt_zip;

mt_zip        *mt_zip_open(const char *path);
const mt_zip_entry *mt_zip_find(mt_zip *z, const char *name);
 
uint8_t       *mt_zip_read(mt_zip *z, const mt_zip_entry *e, size_t *out_len);
void           mt_zip_close(mt_zip *z);

#endif
