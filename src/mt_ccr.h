#ifndef MT_CCR_H
#define MT_CCR_H

#include <stddef.h>

typedef struct {
    const char *name;
    const char *desc;
    const char *env;
    const char *on_val;
} mt_ccr_item;

extern const mt_ccr_item mt_ccr_items[];
extern const int mt_ccr_count;

const char *mt_ccr_path(const char *argv0, char *buf, size_t cap);
int  mt_ccr_read(const char *path, int *on);
int  mt_ccr_write(const char *path, const int *on);
void mt_ccr_apply(const char *argv0);

#endif
