#ifndef MT_IDSM_H
#define MT_IDSM_H

#include <stddef.h>

typedef struct mt_idsm mt_idsm;

mt_idsm *mt_idsm_create(const char *path, size_t bytes, char *err, size_t errcap);
void    *mt_idsm_alloc(mt_idsm *d, size_t bytes);
size_t   mt_idsm_used(const mt_idsm *d);
size_t   mt_idsm_capacity(const mt_idsm *d);
const char *mt_idsm_path(const mt_idsm *d);
void     mt_idsm_close(mt_idsm *d);

#endif
