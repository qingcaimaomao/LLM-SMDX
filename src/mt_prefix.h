#ifndef MT_PREFIX_H
#define MT_PREFIX_H

#include "mt_kv.h"

typedef struct mt_prefix mt_prefix;

mt_prefix *mt_prefix_new(int max_ctx, int max_nodes);
void mt_prefix_free(mt_prefix *p);

int  mt_prefix_match(mt_prefix *p, const int *ids, int n, mt_kv_cache *dst);
void mt_prefix_insert(mt_prefix *p, const int *ids, int n, const mt_kv_cache *src);

#endif
