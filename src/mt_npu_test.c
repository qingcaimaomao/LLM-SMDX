#define _GNU_SOURCE
 
#include "mt_npu.h"
#include "mt_nnapi.h"
#include <stdio.h>
#include <dirent.h>
#include <string.h>

 

static void scan_libs(void){
    const char *dirs[] = {"  /vendor/lib64", "/vendor/lib64/hw", "/system/lib64",
                          "/vendor/lib", "/system/lib", "/dev", NULL};
    const char *keys[] = {"neural", "NeuroPilot", "Qnn", "nn_hal", "npu", "apu", "tepu", NULL};
    printf("\n  scan (name contains: neural / NeuroPilot / Qnn / nn_hal / npu / apu / tepu)\n");
    for(int d = 0; dirs[d]; d++){
        DIR *dp = opendir(dirs[d]);
        if(!dp) continue;
        struct dirent *e;
        int found = 0;
        while((e = readdir(dp))){
            if(e->d_name[0] == '.') continue;
            for(int k = 0; keys[k]; k++){
                if(strcasestr(e->d_name, keys[k])){
                    if(!found){ printf("    [%s]\n", dirs[d]); found = 1; }
                    printf("      %s\n", e->d_name);
                    break;
                }
            }
        }
        closedir(dp);
    }
}

int main(void){
    printf("=== llm-smdx-npu: is there a usable NPU backend? ===\n\n");
    int ok = mt_npu_probe();
    printf("  backend : %s\n", mt_npu_name());
    printf("  nnapi   : %s\n", mt_nnapi_info());    
    (void)mt_nnapi_available();                      
    printf("  nnapi   : %s\n", mt_nnapi_info());    
    printf("  ready   : %s\n", ok ? "YES" : "NO");
    if(!ok){
        printf("\n  checked: libQnnHtp.so, libneuralnetworks.so, libNeuroPilot.so,\n"
               "           /dev/tepu, /dev/npu, /dev/apu, /dev/mtk_npu\n");
        scan_libs();
        printf("\nRESULT: no NPU -> keep CPU/NPU off (-npu 0)\n");
        return 1;
    }
     
    printf("  selftest : running NNAPI GEMV 64x64...\n");
    int st = mt_nnapi_selftest();
    if(st != 0){
        printf("\n  selftest rc=%d\n", st);
        printf("    -2/-10..-26 : NNAPI 建图各阶段失败（数字代表卡在哪一步）\n");
        printf("    -3         : 算出来了但和 CPU 对不上\n");
        printf("    -34..-36   : padding/stride_w/stride_h 常量失败\n");
        printf("    -27        : 权重/bias 常量失败\n");
        printf("    -39        : setInputsAndOutputs 失败\n");
        printf("    -4         : 后端不可用（dlsym 缺符号）\n");
        { extern int g_nnapi_last_native_rc;
          if(g_nnapi_last_native_rc) printf("    native rc = %d (NNAPI 原始返回码，1=OUT_OF_MEMORY 2=INCOMPLETE 3=UNEXPECTED_NULL 4=BAD_DATA 5=OP_FAILED 6=BAD_STATE 7=INVALID_ARGS)\n", g_nnapi_last_native_rc); }
        scan_libs();
        printf("\nRESULT: NPU detected but no GEMV hook -> keep -npu 0\n");
        return 2;
    }
    printf("\n  selftest : OK (NNAPI GEMV matches CPU)\n");
    printf("\nRESULT: NPU usable -> try -npu N\n");
    return 0;
}
