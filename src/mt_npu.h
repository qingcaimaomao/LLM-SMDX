/* NPU */

#ifndef MT_NPU_H
#define MT_NPU_H
#include <stdint.h>

 

 
int  mt_npu_probe(void);
int  mt_npu_ready(void);
const char *mt_npu_name(void);        

void mt_npu_init(int ngl);
 
int  mt_npu_usable(void);
int  mt_npu_tensor_supported(const char *name);
int  mt_npu_matvec(const char *name, const float *x, float *y, int rows, int cols);
int  mt_npu_gemv_with_weight(const float *W, const float *x, float *y, int rows, int cols);

int  mt_npu_layers(void);       
int  mt_npu_cur_layer(void);    
void mt_npu_set_cur_layer(int l);
#endif
