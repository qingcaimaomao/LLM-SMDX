/* ZIP */

#include "mt_zip.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

 
static uint32_t g_crc_tab[256];
static int g_crc_init = 0;

static void crc_build(void){
    for(uint32_t i = 0; i < 256; i++){
        uint32_t c = i;
        for(int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        g_crc_tab[i] = c;
    }
    g_crc_init = 1;
}
static uint32_t crc_of(const void *buf, size_t len){
    if(!g_crc_init) crc_build();
    uint32_t c = 0xFFFFFFFFu;
    const uint8_t *p = (const uint8_t*)buf;
    for(size_t i = 0; i < len; i++) c = g_crc_tab[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

 
struct mt_zip_writer {
    FILE     *fp;
    uint64_t  off;
    struct {
        char     name[64];
        uint64_t local_off;
        uint64_t csize;
        uint64_t usize;
        uint32_t crc;
    } *ent;
    int       n, cap;
};

static void le16(FILE *f, uint16_t v){ fwrite(&v, 2, 1, f); }
static void le32(FILE *f, uint32_t v){ fwrite(&v, 4, 1, f); }

mt_zip_writer *mt_zip_begin(const char *path){
    mt_zip_writer *z = (mt_zip_writer*)calloc(1, sizeof(*z));
    if(!z) return NULL;
    z->fp = fopen(path, "wb");
    if(!z->fp){ free(z); return NULL; }
    z->cap = 16;
    z->ent = (typeof(z->ent))calloc((size_t)z->cap, sizeof(*z->ent));
    if(!z->ent){ fclose(z->fp); free(z); return NULL; }
    return z;
}

int mt_zip_add(mt_zip_writer *z, const char *name, const void *data, size_t len){
    if(!z || !z->fp || !z->ent || !name) return -1;
    if(strlen(name) >= 64) return -1;    
    if(z->n >= z->cap){
        int newcap = z->cap * 2;
        if(newcap <= z->cap) return -1;
        void *p = realloc(z->ent, (size_t)newcap * sizeof(*z->ent));
        if(!p) return -1;                 
        z->ent = (typeof(z->ent))p;
        z->cap = newcap;
    }
    uint32_t crc = crc_of(data, len);
    uint64_t here = z->off;

     
    fwrite("PK\x03\x04", 1, 4, z->fp);
    le16(z->fp, 10);             
    le16(z->fp, 0);              
    le16(z->fp, 0);              
    le16(z->fp, 0);              
    le16(z->fp, 0x21);           
    le32(z->fp, crc);
    le32(z->fp, (uint32_t)len);  
    le32(z->fp, (uint32_t)len);  
    uint16_t nl = (uint16_t)strlen(name);
    le16(z->fp, nl);
    le16(z->fp, 0);
    fwrite(name, 1, nl, z->fp);
    if(len) fwrite(data, 1, len, z->fp);
    if(ferror(z->fp)) return -1;

    snprintf(z->ent[z->n].name, 64, "%s", name);
    z->ent[z->n].local_off = here;
    z->ent[z->n].csize = len;
    z->ent[z->n].usize = len;
    z->ent[z->n].crc = crc;
    z->n++;
    z->off = here + 30 + nl + len;
    return 0;
}

uint64_t mt_zip_tell(mt_zip_writer *z){ return z ? z->off : 0; }

 
static int g_stream_i = -1;
static uint32_t g_stream_crc = 0xFFFFFFFFu;
static uint64_t g_stream_written = 0;
static long g_stream_crc_pos = 0, g_stream_size_pos = 0;

int mt_zip_stream_begin(mt_zip_writer *z, const char *name, uint64_t total_len){
    if(!z || !z->fp || !z->ent || !name) return -1;
    if(strlen(name) >= 64) return -1;
    if(z->n >= z->cap){
        int newcap = z->cap * 2;
        if(newcap <= z->cap) return -1;
        void *p = realloc(z->ent, (size_t)newcap * sizeof(*z->ent));
        if(!p) return -1;
        z->ent = (typeof(z->ent))p;
        z->cap = newcap;
    }
    if(!g_crc_init) crc_build();
    uint64_t here = z->off;
    fwrite("PK\x03\x04", 1, 4, z->fp);
    le16(z->fp, 10); le16(z->fp, 0); le16(z->fp, 0); le16(z->fp, 0); le16(z->fp, 0x21);
    g_stream_crc_pos = (long)ftell(z->fp);
    le32(z->fp, 0);                       
    g_stream_size_pos = (long)ftell(z->fp);
    le32(z->fp, 0); le32(z->fp, 0);       
    uint16_t nl = (uint16_t)strlen(name);
    le16(z->fp, nl); le16(z->fp, 0);
    fwrite(name, 1, nl, z->fp);

    snprintf(z->ent[z->n].name, 64, "%s", name);
    z->ent[z->n].local_off = here;
    z->ent[z->n].csize = 0; z->ent[z->n].usize = total_len; z->ent[z->n].crc = 0;
    g_stream_i = z->n;
    g_stream_crc = 0xFFFFFFFFu;
    g_stream_written = 0;
    z->off = here + 30 + nl;
    return 0;
}

int mt_zip_stream_write(mt_zip_writer *z, const void *buf, size_t len){
    if(!z || !z->fp || g_stream_i < 0) return -1;
    const uint8_t *p = (const uint8_t*)buf;
    for(size_t i = 0; i < len; i++) g_stream_crc = g_crc_tab[(g_stream_crc ^ p[i]) & 0xFF] ^ (g_stream_crc >> 8);
    if(fwrite(buf, 1, len, z->fp) != len) return -1;
    g_stream_written += len;
    z->off += len;
    return 0;
}

int mt_zip_stream_end(mt_zip_writer *z){
    if(!z || !z->fp || g_stream_i < 0) return -1;
    uint32_t crc = g_stream_crc ^ 0xFFFFFFFFu;
    if(fseek(z->fp, g_stream_crc_pos, SEEK_SET) != 0) return -1;
    le32(z->fp, crc);
    if(fseek(z->fp, g_stream_size_pos, SEEK_SET) != 0) return -1;
    le32(z->fp, (uint32_t)g_stream_written);
    le32(z->fp, (uint32_t)g_stream_written);
    if(fseek(z->fp, (long)z->off, SEEK_SET) != 0 || ferror(z->fp)) return -1;
    z->ent[g_stream_i].csize = g_stream_written;
    z->ent[g_stream_i].usize = g_stream_written;
    z->ent[g_stream_i].crc = crc;
    z->n++;
    g_stream_i = -1;
    return 0;
}

int mt_zip_end(mt_zip_writer *z){
    if(!z || !z->fp) return -1;
    long cd_start = ftell(z->fp);
    for(int i = 0; i < z->n; i++){
        fwrite("PK\x01\x02", 1, 4, z->fp);
        le16(z->fp, 10); le16(z->fp, 10);
        le16(z->fp, 0); le16(z->fp, 0);
        le16(z->fp, 0); le16(z->fp, 0x21);
        le32(z->fp, z->ent[i].crc);
        le32(z->fp, (uint32_t)z->ent[i].csize);
        le32(z->fp, (uint32_t)z->ent[i].usize);
        uint16_t nl = (uint16_t)strlen(z->ent[i].name);
        le16(z->fp, nl); le16(z->fp, 0); le16(z->fp, 0);
        le16(z->fp, 0); le16(z->fp, 0);
        le32(z->fp, 0);             
        le32(z->fp, (uint32_t)z->ent[i].local_off);
        fwrite(z->ent[i].name, 1, nl, z->fp);
    }
    long cd_end = ftell(z->fp);
    if(cd_end < cd_start || ferror(z->fp)){ fclose(z->fp); free(z->ent); free(z); return -1; }
    uint32_t cd_size = (uint32_t)(cd_end - cd_start);
     
    fwrite("PK\x05\x06", 1, 4, z->fp);
    le16(z->fp, 0); le16(z->fp, 0);
    le16(z->fp, (uint16_t)z->n);
    le16(z->fp, (uint16_t)z->n);
    le32(z->fp, cd_size);
    le32(z->fp, (uint32_t)cd_start);
    le16(z->fp, 0);
    if(ferror(z->fp)){ fclose(z->fp); free(z->ent); free(z); return -1; }
    fclose(z->fp);
    free(z->ent);
    free(z);
    return 0;
}

 
static uint32_t rd32(const uint8_t *p){ return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24); }
static uint16_t rd16(const uint8_t *p){ return (uint16_t)(p[0] | (p[1]<<8)); }

mt_zip *mt_zip_open(const char *path){
    int fd = open(path, O_RDONLY);
    if(fd < 0) return NULL;
    struct stat st;
    if(fstat(fd, &st) != 0 || st.st_size < 22){ if(fd >= 0) close(fd); return NULL; }
    uint64_t fsz = (uint64_t)st.st_size;

     
    uint64_t tail = fsz > 66000 ? fsz - 66000 : 0;
    uint8_t *buf = (uint8_t*)malloc((size_t)(fsz - tail));
    if(!buf){ close(fd); return NULL; }
    if(pread(fd, buf, (size_t)(fsz - tail), (off_t)tail) != (ssize_t)(fsz - tail)){
        free(buf); close(fd); return NULL;
    }

    int64_t eocd = -1;
    for(int64_t i = (int64_t)(fsz - tail) - 22; i >= 0; i--){
        if(memcmp(buf + i, "PK\x05\x06", 4) == 0){ eocd = i; break; }
    }
    free(buf);
    if(eocd < 0){ close(fd); return NULL; }

    uint64_t eocd_abs = tail + (uint64_t)eocd;
    uint8_t ec[22];
    if(pread(fd, ec, 22, (off_t)eocd_abs) < 22){ close(fd); return NULL; }

    uint16_t n        = rd16(ec + 10);
    uint32_t cd_size  = rd32(ec + 12);
    uint32_t cd_off   = rd32(ec + 16);
    (void)cd_size;
    if((uint64_t)cd_off > fsz || (uint64_t)cd_size > fsz - (uint64_t)cd_off){
        close(fd); return NULL;
    }

    uint8_t *cd = (uint8_t*)malloc(cd_size ? cd_size : 1);
    if(!cd){ close(fd); return NULL; }
    if(pread(fd, cd, cd_size, (off_t)cd_off) < (ssize_t)cd_size){ free(cd); close(fd); return NULL; }

    mt_zip *z = (mt_zip*)calloc(1, sizeof(*z));
    if(!z){ free(cd); close(fd); return NULL; }
    z->fd = fd; z->file_size = fsz;
    z->entries = (mt_zip_entry*)calloc(n ? n : 1, sizeof(mt_zip_entry));
    if(!z->entries){ free(cd); mt_zip_close(z); return NULL; }

    size_t p = 0;
    for(int i = 0; i < (int)n && p + 46 <= cd_size; i++){
        if(memcmp(cd + p, "PK\x01\x02", 4) != 0) break;
        uint16_t nl  = rd16(cd + p + 28);
        uint16_t el  = rd16(cd + p + 30);
        uint16_t cl  = rd16(cd + p + 32);
        if(p + 46 + (size_t)nl + (size_t)el + (size_t)cl > cd_size) break;
        uint64_t lo  = rd32(cd + p + 42);
        z->entries[i].method = rd16(cd + p + 10);
        z->entries[i].csize  = rd32(cd + p + 20);
        z->entries[i].usize  = rd32(cd + p + 24);
        z->entries[i].local_off = lo;
        size_t nlen = nl < 63 ? nl : 63;
        memcpy(z->entries[i].name, cd + p + 46, nlen);
        z->entries[i].name[nlen] = 0;

         

        z->entries[i].valid = 0;
        uint8_t lh[30];
        if(fsz >= 30 && lo <= fsz - 30 && pread(fd, lh, 30, (off_t)lo) == 30 &&
           memcmp(lh, "PK\x03\x04", 4) == 0){
            uint16_t lnl = rd16(lh + 26);
            uint16_t lel = rd16(lh + 28);
            uint64_t d = lo + 30;
            if((uint64_t)lnl <= fsz - d){
                d += lnl;
                if((uint64_t)lel <= fsz - d){
                    d += lel;
                    if(z->entries[i].csize <= fsz - d){
                        z->entries[i].data_off = d;
                        z->entries[i].valid = 1;
                    }
                }
            }
        }
        z->n++;
        p += 46 + nl + el + cl;
    }
    free(cd);
    return z;
}

const mt_zip_entry *mt_zip_find(mt_zip *z, const char *name){
    if(!z) return NULL;
    for(int i = 0; i < z->n; i++)
        if(strcmp(z->entries[i].name, name) == 0) return &z->entries[i];
    return NULL;
}

uint8_t *mt_zip_read(mt_zip *z, const mt_zip_entry *e, size_t *out_len){
    if(!z || !e || !e->valid || e->method != 0) return NULL;
    if(e->data_off > z->file_size || e->csize > z->file_size - e->data_off) return NULL;
    uint8_t *b = (uint8_t*)malloc((size_t)e->csize ? (size_t)e->csize : 1);
    if(!b) return NULL;
    if(pread(z->fd, b, (size_t)e->csize, (off_t)e->data_off) != (ssize_t)e->csize){
        free(b); return NULL;
    }
    if(out_len) *out_len = (size_t)e->csize;
    return b;
}

void mt_zip_close(mt_zip *z){
    if(!z) return;
    if(z->fd >= 0) close(z->fd);
    free(z->entries);
    free(z);
}
