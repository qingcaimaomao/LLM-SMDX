/* GPU */

 

#include "mt_gpu.h"
#include "mt_log.h"

int mt_gpu_init(mt_gguf_file *f, int ngl){ (void)f; (void)ngl; return -1; }
void mt_gpu_shutdown(void){}
int  mt_gpu_ready(void){ return 0; }
const char *mt_gpu_backend_name(void){ return ""; }
int  mt_gpu_tensor_supported(const char *name){ (void)name; return 0; }
int  mt_gpu_matvec(const char *name, const float *x, float *y, int rows, int cols){
    (void)name; (void)x; (void)y; (void)rows; (void)cols; return -1; }
void mt_gpu_stats(void){ MT_LOG("[gpu] CPU-only build (no GPU backend)\n"); }
int  mt_gpu_backend_check(void){
    MT_LOG("[gpu] CPU-only build (no GPU backend)\n");
    return 0;
}
