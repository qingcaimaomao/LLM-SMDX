/* GPU */

 
#include "mt_gpu.h"
#include <stdio.h>
#ifndef MT_GPU_LIBNAME
#define MT_GPU_LIBNAME "libllm-smdx_gpu_gl.so"
#endif

int main(void){
    printf("=== llm-smdx-gpu: dynamic GPU backend check ===\n");
    printf("compiled: %s\n\n", MT_GPU_LIBNAME);
    int ok = mt_gpu_backend_check();
    printf("\nRESULT: %s\n", ok ? "GPU backend probe + init OK" : "GPU backend unavailable");
    return ok ? 0 : 1;
}
