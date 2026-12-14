#ifndef MT_CEKV_H
#define MT_CEKV_H

#include "mt_kv.h"

typedef struct mt_cekv mt_cekv;

mt_cekv *mt_cekv_open(const char *path, const mt_kv_cache *tmpl, int max_entries);
void mt_cekv_close(mt_cekv *c);

int  mt_cekv_match(mt_cekv *c, const int *ids, int n, mt_kv_cache *dst);
void mt_cekv_insert(mt_cekv *c, const int *ids, int n, const mt_kv_cache *src);

#endif
