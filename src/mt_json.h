#ifndef MT_JSON_H
#define MT_JSON_H

#include <stddef.h>

typedef struct mt_json_value mt_json_value;

/* Parse one complete JSON document. Returns NULL on error and fills err. */
mt_json_value *mt_json_parse(const char *text, char *err, size_t errlen);
void mt_json_free(mt_json_value *v);

/* Top-level object lookups. Returned strings stay owned by the document. */
const char *mt_json_get_string(const mt_json_value *v, const char *key);
const char *mt_json_get_last_string(const mt_json_value *v, const char *key);
int mt_json_get_int(const mt_json_value *v, const char *key, int *out);
int mt_json_get_number(const mt_json_value *v, const char *key, double *out);
int mt_json_get_bool(const mt_json_value *v, const char *key, int *out);

/* Scalar accessors for array elements (mt_json_array_at). */
const char *mt_json_as_string(const mt_json_value *v);
int mt_json_as_int(const mt_json_value *v, int *out);

/* Array helpers: return -1/NULL when the key is missing or not an array. */
int mt_json_array_size(const mt_json_value *v, const char *key);
const mt_json_value *mt_json_array_at(const mt_json_value *v, const char *key, int idx);

#endif
