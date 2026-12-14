#include "mt_idsm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>

/* idsm:QwQ */
/* swap:？ */
/* ZRAM:？ */
struct mt_idsm {
    int fd;
    void *base;
    size_t cap;
    size_t used;
    char path[512];
};

static void seterr(char *err, size_t n, const char *msg){
    if(err && n) snprintf(err, n, "%s", msg);
}

mt_idsm *mt_idsm_create(const char *path, size_t bytes, char *err, size_t errcap){
    if(bytes == 0){ seterr(err, errcap, "idsm: zero size"); return NULL; }
    const char *p = path && path[0] ? path : "smdx.idsm";

    int fd = open(p, O_RDWR | O_CREAT, 0600);
    if(fd < 0){ seterr(err, errcap, "idsm: open failed (bad path?)"); return NULL; }

    struct statvfs vfs;
    if(fstatvfs(fd, &vfs) != 0){
        seterr(err, errcap, "idsm: fstatvfs failed");
        close(fd); return NULL;
    }
    uint64_t avail = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    if((uint64_t)bytes >= avail){
        seterr(err, errcap, "idsm: not enough disk space");
        close(fd); return NULL;
    }

/* 实践是检验真理的唯一标准 */
    if(ftruncate(fd, (off_t)bytes) != 0){
        seterr(err, errcap, "idsm: ftruncate failed");
        close(fd); return NULL;
    }
    if(posix_fallocate(fd, 0, (off_t)bytes) != 0){
        seterr(err, errcap, "idsm: fallocate failed (not enough disk space?)");
        close(fd); unlink(p); return NULL;
    }

    void *base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if(base == MAP_FAILED){
        seterr(err, errcap, "idsm: mmap failed");
        close(fd); unlink(p); return NULL;
    }

    mt_idsm *d = (mt_idsm*)calloc(1, sizeof(*d));
    if(!d){
        seterr(err, errcap, "idsm: out of memory");
        munmap(base, bytes); close(fd); unlink(p); return NULL;
    }
    d->fd = fd; d->base = base; d->cap = bytes; d->used = 0;
    snprintf(d->path, sizeof d->path, "%s", p);
    return d;
}

void *mt_idsm_alloc(mt_idsm *d, size_t bytes){
    if(!d || bytes == 0) return NULL;
    size_t a = (bytes + 15) & ~(size_t)15;
    if(a > d->cap - d->used) return NULL;
    void *p = (char*)d->base + d->used;
    d->used += a;
    return p;
}

size_t mt_idsm_used(const mt_idsm *d){ return d ? d->used : 0; }
size_t mt_idsm_capacity(const mt_idsm *d){ return d ? d->cap : 0; }
const char *mt_idsm_path(const mt_idsm *d){ return d ? d->path : ""; }

void mt_idsm_close(mt_idsm *d){
    if(!d) return;
    if(d->base) munmap(d->base, d->cap);
    if(d->fd >= 0) close(d->fd);
    free(d);
}
