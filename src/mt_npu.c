/* NPU */

#include "mt_npu.h"
#include "mt_nnapi.h"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int  g_npu_state = -1;          
static char g_npu_name[96] = "none";
static int  g_npu_ngl  = 0;

 

static int g_npu_layers = 0;
static int g_npu_cur_layer = 0;
int  mt_npu_layers(void){ return g_npu_layers; }
int  mt_npu_cur_layer(void){ return g_npu_cur_layer; }
void mt_npu_set_cur_layer(int l){ g_npu_cur_layer = l; }

int mt_npu_probe(void){
    if(g_npu_state >= 0) return g_npu_state;
    g_npu_state = 0;
    strcpy(g_npu_name, "none");

    void *h;
    if((h = dlopen("libQnnHtp.so", RTLD_LAZY))){
        snprintf(g_npu_name, sizeof g_npu_name, "Qualcomm QNN HTP");
        g_npu_state = 1; dlclose(h); return 1;
    }
    if((h = dlopen("libneuralnetworks.so", RTLD_LAZY))){
        snprintf(g_npu_name, sizeof g_npu_name, "Android NNAPI");
        g_npu_state = 1; dlclose(h); return 1;
    }
    if((h = dlopen("libNeuroPilot.so", RTLD_LAZY))){
        snprintf(g_npu_name, sizeof g_npu_name, "MediaTek NeuroPilot");
        g_npu_state = 1; dlclose(h); return 1;
    }
     
    const char *nodes[] = {"/dev/tepu", "/dev/npu", "/dev/apu", "/dev/mtk_npu", NULL};
    for(int i = 0; nodes[i]; i++){
        if(access(nodes[i], F_OK) == 0){
            snprintf(g_npu_name, sizeof g_npu_name,
                     "%s (device node only, no SDK)", nodes[i]);
            g_npu_state = 1; return 1;
        }
    }
    return 0;
}

int mt_npu_ready(void){ if(g_npu_state < 0) mt_npu_probe(); return g_npu_state == 1; }
const char *mt_npu_name(void){ if(g_npu_state < 0) mt_npu_probe(); return g_npu_name; }

int mt_npu_usable(void){
     
    static int cached = -1;
    if(cached >= 0) return cached;
    if(!mt_nnapi_available()){ cached = 0; return 0; }
    cached = (mt_nnapi_selftest() == 0) ? 1 : 0;
    return cached;
}

/* 日本女孩在天台准备向韩国男孩表白，韩国男孩以为要霸凌，便往天台后面退，楼下的中国学生看到了，大喊：“放假了，放假了！” */

void mt_npu_init(int ngl){
    g_npu_layers = ngl > 0 ? ngl : 0;
    g_npu_ngl = ngl;
    if(ngl > 0 && !mt_npu_ready()){
        fprintf(stderr, "[npu] requested ngl=%d but no NPU backend available (%s)\n",
                ngl, mt_npu_name());
        g_npu_ngl = 0;
        return;
    }
    if(ngl > 0 && !mt_npu_usable()){
        fprintf(stderr,
            "[npu] %s detected, but this build has no GEMV hook for it; ngl=%d ignored "
            "(results would come from CPU anyway)\n", mt_npu_name(), ngl);
        g_npu_ngl = 0;
    }
}

int mt_npu_tensor_supported(const char *name){ (void)name; return 0; }

 

int mt_npu_matvec(const char *name, const float *x, float *y, int rows, int cols){
    (void)name;
     

    (void)x; (void)y; (void)rows; (void)cols;
    return -1;
}

 
int mt_npu_gemv_with_weight(const float *W, const float *x, float *y, int rows, int cols){
    return mt_nnapi_gemv(W, x, y, rows, cols);
}
