#include <stddef.h>
#ifndef MT_NNAPI_H
#define MT_NNAPI_H
 

int  mt_nnapi_available(void);       
const char *mt_nnapi_info(void);     

 

int  mt_nnapi_gemv(const float *W, const float *x, float *y, int rows, int cols);

 
int  mt_nnapi_selftest(void);
int  mt_nnapi_gemv_cached(const void *key, const float *wf, const float *x, float *y, int rows, int cols);
void *mt_nnapi_alloc128(size_t bytes);
void  mt_nnapi_free128(void *p);
int   mt_nnapi_cache_count(void);
#endif
