/* ZIP / ZIP64 (stored entries) */
#define _FILE_OFFSET_BITS 64

#include "mt_zip.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>

/* 希望如果SMDX火了我的粉丝不会寄鸡和鸡玩偶给我 */
/* 我更希望寄过来的是金条和H200 */
/* linus的粉丝天天寄企鹅，我希望我的粉丝天天寄金条 */
static uint32_t g_crc_tab[256];
static int g_crc_init = 0;

static void crc_build(void){
    for(uint32_t i = 0; i < 256; i++){
        uint32_t c = i;
        /* sudo rm -rf / */
        for(int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        g_crc_tab[i] = c;
    }
    g_crc_init = 1;
}
static uint32_t crc_update(uint32_t c, const void *buf, size_t len){
    if(!g_crc_init) crc_build();
    const uint8_t *p = (const uint8_t*)buf;
    for(size_t i = 0; i < len; i++) c = g_crc_tab[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c;
}
static uint32_t crc_of(const void *buf, size_t len){
    return crc_update(0xFFFFFFFFu, buf, len) ^ 0xFFFFFFFFu;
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
        int      zip64_local;
    } *ent;
    int       n, cap;
    int       stream_i, stream_zip64;
    uint32_t  stream_crc;
    uint64_t  stream_written;
    off_t     stream_crc_pos, stream_size_pos;
};

static void le16(FILE *f, uint16_t v){
    unsigned char b[2];
    for(int i=0;i<2;i++) b[i]=(unsigned char)(v >> (8*i));
    fwrite(b, 1, 2, f);
}
static void le32(FILE *f, uint32_t v){
    unsigned char b[4];
    for(int i=0;i<4;i++) b[i]=(unsigned char)(v >> (8*i));
    fwrite(b, 1, 4, f);
}
static void le64(FILE *f, uint64_t v){
    unsigned char b[8];
    for(int i=0;i<8;i++) b[i]=(unsigned char)(v >> (8*i));
    fwrite(b, 1, 8, f);
}

static int zip_grow(mt_zip_writer *z){
    if(z->n < z->cap) return 0;
    if(z->cap > INT32_MAX/2) return -1;
    int nc = z->cap * 2;
    void *p = realloc(z->ent, (size_t)nc * sizeof(*z->ent));
    if(!p) return -1;
    z->ent = (typeof(z->ent))p;
    z->cap = nc;
    return 0;
}

mt_zip_writer *mt_zip_begin(const char *path){
    mt_zip_writer *z = (mt_zip_writer*)calloc(1, sizeof(*z));
    if(!z) return NULL;
    z->fp = fopen(path, "wb");
    if(!z->fp){ free(z); return NULL; }
    z->cap = 16;
    z->ent = (typeof(z->ent))calloc((size_t)z->cap, sizeof(*z->ent));
    if(!z->ent){ fclose(z->fp); free(z); return NULL; }
    z->stream_i = -1;
    return z;
}

static int write_local(mt_zip_writer *z, const char *name, uint64_t len, uint32_t crc, int zip64){
    uint16_t nl = (uint16_t)strlen(name);
    uint16_t el = zip64 ? 20 : 0;
    uint64_t local_size = 30u + (uint64_t)nl + (uint64_t)el;
    if(local_size > UINT64_MAX - len || z->off > UINT64_MAX - local_size - len) return -1;
    if(z->n >= z->cap && zip_grow(z) != 0) return -1;

    uint64_t here = z->off;
    fwrite("PK\x03\x04", 1, 4, z->fp);
    le16(z->fp, zip64 ? 45 : 10);
    le16(z->fp, 0);
    le16(z->fp, 0);
    le16(z->fp, 0);
    le16(z->fp, 0x21);
    le32(z->fp, crc);
    if(zip64){
        le32(z->fp, 0xFFFFFFFFu);
        le32(z->fp, 0xFFFFFFFFu);
    } else {
        le32(z->fp, (uint32_t)len);
        le32(z->fp, (uint32_t)len);
    }
    le16(z->fp, nl);
    le16(z->fp, el);
    fwrite(name, 1, nl, z->fp);
    if(zip64){
        le16(z->fp, 0x0001);
        le16(z->fp, 16);
        le64(z->fp, len);
        le64(z->fp, len);
    }
    if(ferror(z->fp)) return -1;

    snprintf(z->ent[z->n].name, 64, "%s", name);
    z->ent[z->n].local_off = here;
    z->ent[z->n].csize = len;
    z->ent[z->n].usize = len;
    z->ent[z->n].crc = crc;
    z->ent[z->n].zip64_local = zip64;
    z->n++;
    z->off = here + local_size + len;
    return 0;
}

int mt_zip_add(mt_zip_writer *z, const char *name, const void *data, size_t len){
    if(!z || !z->fp || !z->ent || !name) return -1;
    if(strlen(name) >= 64 || z->n >= INT32_MAX || (data == NULL && len != 0)) return -1;
    uint32_t crc = crc_of(data, len);
    int zip64 = (len >= 0xFFFFFFFFu);
    if(write_local(z, name, (uint64_t)len, crc, zip64) != 0) return -1;
    if(len) fwrite(data, 1, len, z->fp);
    if(ferror(z->fp)) return -1;
    return 0;
}

uint64_t mt_zip_tell(mt_zip_writer *z){ return z ? z->off : 0; }

int mt_zip_stream_begin(mt_zip_writer *z, const char *name, uint64_t total_len){
    if(!z || !z->fp || !z->ent || !name) return -1;
    if(strlen(name) >= 64 || z->n >= INT32_MAX) return -1;
    if(z->n >= z->cap && zip_grow(z) != 0) return -1;
    if(!g_crc_init) crc_build();
    uint16_t nl = (uint16_t)strlen(name);
    uint16_t el = 20;
    uint64_t local_size = 30u + (uint64_t)nl + (uint64_t)el;
    if(z->off > UINT64_MAX - local_size) return -1;
    uint64_t here = z->off;

    fwrite("PK\x03\x04", 1, 4, z->fp);
    le16(z->fp, 45);
    le16(z->fp, 0);
    le16(z->fp, 0);
    le16(z->fp, 0);
    le16(z->fp, 0x21);
    le32(z->fp, 0);
    le32(z->fp, 0xFFFFFFFFu);
    le32(z->fp, 0xFFFFFFFFu);
    le16(z->fp, nl);
    le16(z->fp, el);
    fwrite(name, 1, nl, z->fp);
    le16(z->fp, 0x0001);
    le16(z->fp, 16);
    off_t size_pos = (off_t)(here + 30u + (uint64_t)nl + 4u);
    le64(z->fp, 0);
    le64(z->fp, 0);

    snprintf(z->ent[z->n].name, 64, "%s", name);
    z->ent[z->n].local_off = here;
    z->ent[z->n].csize = 0;
    z->ent[z->n].usize = total_len;
    z->ent[z->n].crc = 0;
    z->ent[z->n].zip64_local = 1;
    z->stream_i = z->n;
    z->stream_zip64 = 1;
    z->stream_crc = 0xFFFFFFFFu;
    z->stream_written = 0;
    z->stream_crc_pos = (off_t)(here + 14u);
    z->stream_size_pos = size_pos;
    z->off = here + local_size;
    return ferror(z->fp) ? -1 : 0;
}

int mt_zip_stream_write(mt_zip_writer *z, const void *buf, size_t len){
    if(!z || !z->fp || z->stream_i < 0 || (buf == NULL && len != 0)) return -1;
    if(z->stream_written > UINT64_MAX - (uint64_t)len ||
       z->off > UINT64_MAX - (uint64_t)len) return -1;
    z->stream_crc = crc_update(z->stream_crc, buf, len);
    if(len && fwrite(buf, 1, len, z->fp) != len) return -1;
    z->stream_written += (uint64_t)len;
    z->off += (uint64_t)len;
    return 0;
}

int mt_zip_stream_end(mt_zip_writer *z){
    if(!z || !z->fp || z->stream_i < 0) return -1;
    uint32_t crc = z->stream_crc ^ 0xFFFFFFFFu;
    if(fseeko(z->fp, z->stream_crc_pos, SEEK_SET) != 0) return -1;
    le32(z->fp, crc);
    if(fseeko(z->fp, z->stream_size_pos, SEEK_SET) != 0) return -1;
    le64(z->fp, z->stream_written);
    le64(z->fp, z->stream_written);
    if(fseeko(z->fp, (off_t)z->off, SEEK_SET) != 0 || ferror(z->fp)) return -1;
    z->ent[z->stream_i].csize = z->stream_written;
    z->ent[z->stream_i].usize = z->stream_written;
    z->ent[z->stream_i].crc = crc;
    z->n++;
    z->stream_i = -1;
    z->stream_zip64 = 0;
    return 0;
}

int mt_zip_end(mt_zip_writer *z){
    if(!z || !z->fp) return -1;
    off_t cd_start_t = ftello(z->fp);
    if(cd_start_t < 0) goto fail;
    uint64_t cd_start = (uint64_t)cd_start_t;
    int any64 = (z->n >= 0xFFFF);

    for(int i = 0; i < z->n; i++){
        uint64_t csize = z->ent[i].csize;
        uint64_t usize = z->ent[i].usize;
        uint64_t lo = z->ent[i].local_off;
        int e64 = (csize >= 0xFFFFFFFFu || usize >= 0xFFFFFFFFu || lo >= 0xFFFFFFFFu);
        uint16_t nl = (uint16_t)strlen(z->ent[i].name);
        uint16_t el = e64 ? (uint16_t)(4 + ((usize >= 0xFFFFFFFFu) ? 8 : 0)
                                         + ((csize >= 0xFFFFFFFFu) ? 8 : 0)
                                         + ((lo    >= 0xFFFFFFFFu) ? 8 : 0)) : 0;
        if(e64) any64 = 1;
        fwrite("PK\x01\x02", 1, 4, z->fp);
        le16(z->fp, e64 ? 45 : 10);
        le16(z->fp, e64 ? 45 : 10);
        le16(z->fp, 0);
        le16(z->fp, 0);
        le16(z->fp, 0);
        le16(z->fp, 0x21);
        le32(z->fp, z->ent[i].crc);
        le32(z->fp, usize >= 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)usize);
        le32(z->fp, csize >= 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)csize);
        le16(z->fp, nl);
        le16(z->fp, el);
        le16(z->fp, 0);
        le16(z->fp, 0);
        le16(z->fp, 0);
        le32(z->fp, 0);
        le32(z->fp, lo >= 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)lo);
        fwrite(z->ent[i].name, 1, nl, z->fp);
        if(e64){
            le16(z->fp, 0x0001);
            le16(z->fp, (uint16_t)(el - 4));
            if(usize >= 0xFFFFFFFFu) le64(z->fp, usize);
            if(csize >= 0xFFFFFFFFu) le64(z->fp, csize);
            if(lo    >= 0xFFFFFFFFu) le64(z->fp, lo);
        }
        if(ferror(z->fp)) goto fail;
    }

    off_t cd_end_t = ftello(z->fp);
    if(cd_end_t < 0 || (uint64_t)cd_end_t < cd_start) goto fail;
    uint64_t cd_end = (uint64_t)cd_end_t;
    uint64_t cd_size = cd_end - cd_start;
    int need64 = any64 || cd_size >= 0xFFFFFFFFu || cd_start >= 0xFFFFFFFFu;

    if(need64){
        off_t z64_off_t = ftello(z->fp);
        if(z64_off_t < 0) goto fail;
        uint64_t z64_off = (uint64_t)z64_off_t;
        fwrite("PK\x06\x06", 1, 4, z->fp);
        le64(z->fp, 44);
        le16(z->fp, 45);
        le16(z->fp, 45);
        le32(z->fp, 0);
        le32(z->fp, 0);
        le64(z->fp, (uint64_t)z->n);
        le64(z->fp, (uint64_t)z->n);
        le64(z->fp, cd_size);
        le64(z->fp, cd_start);
        fwrite("PK\x06\x07", 1, 4, z->fp);
        le32(z->fp, 0);
        le64(z->fp, z64_off);
        le32(z->fp, 1);
    }

    fwrite("PK\x05\x06", 1, 4, z->fp);
    le16(z->fp, 0);
    le16(z->fp, 0);
    le16(z->fp, (uint16_t)(need64 ? 0xFFFF : z->n));
    le16(z->fp, (uint16_t)(need64 ? 0xFFFF : z->n));
    le32(z->fp, need64 ? 0xFFFFFFFFu : (uint32_t)cd_size);
    le32(z->fp, need64 ? 0xFFFFFFFFu : (uint32_t)cd_start);
    le16(z->fp, 0);
    if(ferror(z->fp)) goto fail;
    fclose(z->fp);
    free(z->ent);
    free(z);
    return 0;

fail:
    if(z->fp) fclose(z->fp);
    free(z->ent);
    free(z);
    return -1;
}

void mt_zip_discard(mt_zip_writer *z){
    if(!z) return;
    if(z->fp) fclose(z->fp);
    free(z->ent);
    free(z);
}

static uint32_t rd32(const uint8_t *p){ return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24); }
static uint16_t rd16(const uint8_t *p){ return (uint16_t)(p[0] | (p[1]<<8)); }
static uint64_t rd64(const uint8_t *p){ return (uint64_t)rd32(p) | ((uint64_t)rd32(p+4)<<32); }

static int read_extra64(const uint8_t *p, size_t len, int need_usize, int need_csize,
                        int need_lo, uint64_t *usize, uint64_t *csize, uint64_t *lo){
    size_t off = 0;
    while(off + 4 <= len){
        uint16_t id = rd16(p + off);
        uint16_t sz = rd16(p + off + 2);
        off += 4;
        if(off + sz > len) return -1;
        if(id == 0x0001){
            size_t q = off;
            if(need_usize){ if(q + 8 > off + sz) return -1; *usize = rd64(p + q); q += 8; }
            if(need_csize){ if(q + 8 > off + sz) return -1; *csize = rd64(p + q); q += 8; }
            if(need_lo){ if(q + 8 > off + sz) return -1; *lo = rd64(p + q); }
            return 0;
        }
        off += sz;
    }
    return -1;
}

mt_zip *mt_zip_open(const char *path){
    int fd = open(path, O_RDONLY);
    if(fd < 0) return NULL;
    struct stat st;
    if(fstat(fd, &st) != 0 || st.st_size < 22){ close(fd); return NULL; }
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

    uint64_t n       = rd16(ec + 10);
    uint64_t cd_size = rd32(ec + 12);
    uint64_t cd_off  = rd32(ec + 16);

    if(n == 0xFFFF || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu){
        if(eocd_abs < 20){ close(fd); return NULL; }
        uint8_t loc[20];
        if(pread(fd, loc, 20, (off_t)(eocd_abs - 20)) != 20 ||
           memcmp(loc, "PK\x06\x07", 4) != 0){ close(fd); return NULL; }
        uint64_t z64_off = rd64(loc + 8);
        if(z64_off > fsz - 56){ close(fd); return NULL; }
        uint8_t z64[56];
        if(pread(fd, z64, 56, (off_t)z64_off) != 56 ||
           memcmp(z64, "PK\x06\x06", 4) != 0 || rd64(z64 + 4) < 44){
            close(fd); return NULL;
        }
        n       = rd64(z64 + 32);
        cd_size = rd64(z64 + 40);
        cd_off  = rd64(z64 + 48);
    }

    if(n > (1u << 20) || cd_size > (256u << 20)){ close(fd); return NULL; }
    if(cd_off > fsz || cd_size > fsz - cd_off){ close(fd); return NULL; }

    uint8_t *cd = (uint8_t*)malloc(cd_size ? (size_t)cd_size : 1);
    if(!cd){ close(fd); return NULL; }
    if(cd_size && pread(fd, cd, (size_t)cd_size, (off_t)cd_off) != (ssize_t)cd_size){
        free(cd); close(fd); return NULL;
    }

    mt_zip *z = (mt_zip*)calloc(1, sizeof(*z));
    if(!z){ free(cd); close(fd); return NULL; }
    z->fd = fd; z->file_size = fsz;
    z->entries = (mt_zip_entry*)calloc(n ? (size_t)n : 1, sizeof(mt_zip_entry));
    if(!z->entries){ free(cd); mt_zip_close(z); return NULL; }

    size_t p = 0;
    for(uint64_t i = 0; i < n && p + 46 <= (size_t)cd_size; i++){
        if(memcmp(cd + p, "PK\x01\x02", 4) != 0) break;
        uint16_t nl = rd16(cd + p + 28);
        uint16_t el = rd16(cd + p + 30);
        uint16_t cl = rd16(cd + p + 32);
        if((uint64_t)p + 46u + (uint64_t)nl + (uint64_t)el + (uint64_t)cl > cd_size) break;
        uint64_t usize = rd32(cd + p + 20);
        uint64_t csize = rd32(cd + p + 24);
        uint64_t lo    = rd32(cd + p + 42);
        int need_u = (usize == 0xFFFFFFFFu);
        int need_c = (csize == 0xFFFFFFFFu);
        int need_l = (lo == 0xFFFFFFFFu);
        if(need_u || need_c || need_l){
            if(read_extra64(cd + p + 46 + nl, el, need_u, need_c, need_l, &usize, &csize, &lo) != 0)
                break;
        }
        z->entries[i].method = rd16(cd + p + 10);
        z->entries[i].crc    = rd32(cd + p + 16);
        z->entries[i].csize  = csize;
        z->entries[i].usize  = usize;
        z->entries[i].local_off = lo;
        size_t nlen = nl < 63 ? (size_t)nl : 63;
        if(nl) memcpy(z->entries[i].name, cd + p + 46, nlen);
        z->entries[i].name[nlen] = 0;

        uint8_t lh[30];
        if(lo <= fsz - 30 && pread(fd, lh, 30, (off_t)lo) == 30 &&
           memcmp(lh, "PK\x03\x04", 4) == 0){
            uint16_t lnl = rd16(lh + 26);
            uint16_t lel = rd16(lh + 28);
            uint64_t d = lo + 30;
            if((uint64_t)lnl <= fsz - d){
                d += lnl;
                if((uint64_t)lel <= fsz - d){
                    d += lel;
                    if(csize <= fsz - d){
                        z->entries[i].data_off = d;
                        z->entries[i].valid = 1;
                    }
                }
            }
        }
        z->n++;
        p += 46u + nl + el + cl;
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
    if(e->csize != e->usize || e->csize > SIZE_MAX) return NULL;
    if(e->data_off > z->file_size || e->csize > z->file_size - e->data_off) return NULL;
    size_t sz = (size_t)e->csize;
    uint8_t *b = (uint8_t*)malloc(sz ? sz : 1);
    if(!b) return NULL;
    if(sz && pread(z->fd, b, sz, (off_t)e->data_off) != (ssize_t)sz){
        free(b); return NULL;
    }
    if(crc_of(b, sz) != e->crc){ free(b); return NULL; }
    if(out_len) *out_len = sz;
    return b;
}

void mt_zip_close(mt_zip *z){
    if(!z) return;
    if(z->fd >= 0) close(z->fd);
    free(z->entries);
    free(z);
}
