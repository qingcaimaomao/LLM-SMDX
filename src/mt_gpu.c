/* GPU */

#include "mt_gpu.h"
#include "mt_gpu_backend.h"
#include "mt_gguf.h"
#include "mt_ref.h"
#include "mt_quant.h"
#include "mt_log.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef MT_GPU_LIBNAME
#define MT_GPU_LIBNAME "libllm-smdx_gpu_gl.so"
#endif

typedef struct {
    char name[64];
    size_t byte_off;
    size_t bytes;
    size_t uint_off;
    int rows, cols;
    int type;
    int which;
} mt_gpu_t;

static mt_gpu_t *g_t = NULL;
static int g_nt = 0;
static int g_ready = 0;
static int g_inited = 0;
static uint32_t g_W = 0, g_x = 0, g_y = 0;
static size_t g_W_bytes = 0;
static double g_acc_ms = 0;
static long g_calls = 0;
static const mt_gpu_backend_ops_t *g_ops = NULL;
static void *g_lib = NULL;
static char g_lib_path[PATH_MAX];

static int try_dlopen(const char *path){
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if(!h) return 0;
    g_lib = h;
    snprintf(g_lib_path, sizeof(g_lib_path), "%s", path);
    return 1;
}

 

static void close_lib(void){
    if(g_lib){ dlclose(g_lib); g_lib = NULL; }
    g_ops = NULL;
    g_inited = 0;
    g_lib_path[0] = 0;
}

 
static int load_backend_named(const char *want){
    if(g_ops) return 1;
    if(!want || !want[0]) return 0;

    if(try_dlopen(want)) goto loaded;

    char exe[PATH_MAX];
    exe[0] = 0;
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe)-1);
    if(n > 0){
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if(slash){
            *slash = 0;
            char p[PATH_MAX];
            snprintf(p, sizeof(p), "%s/lib/%s", exe, want);
            if(try_dlopen(p)) goto loaded;
            snprintf(p, sizeof(p), "%s/../lib/%s", exe, want);
            if(try_dlopen(p)) goto loaded;
            snprintf(p, sizeof(p), "%s/%s", exe, want);
            if(try_dlopen(p)) goto loaded;
        }
    }

    char p[PATH_MAX];
    snprintf(p, sizeof(p), "build/lib/%s", want);
    if(try_dlopen(p)) goto loaded;

    MT_LOG("[GPU] backend library not loaded: %s (%s)\n", want, dlerror());
    return 0;

loaded:
    g_ops = (const mt_gpu_backend_ops_t *)dlsym(g_lib, "mt_gpu_backend_ops");
    if(!g_ops){
        MT_LOG("[GPU] %s: missing mt_gpu_backend_ops\n", g_lib_path);
        close_lib();
        return 0;
    }
    if(g_ops->abi_version != MT_GPU_BACKEND_ABI){
        MT_LOG("[GPU] %s: ABI %d, expected %d\n", g_lib_path,
               g_ops->abi_version, MT_GPU_BACKEND_ABI);
        close_lib();
        return 0;
    }
    MT_LOG("[GPU] library %s backend=%s\n", g_lib_path, g_ops->name ? g_ops->name : "?");
    return 1;
}

 

static int load_backend(void){
    if(g_ops) return 1;

    const char *explicit_lib = getenv("MT_LLM_GPU_LIB");
    const char *env_backend = getenv("LLM_SMDX_GPU_BACKEND");
    char want[PATH_MAX];
    want[0] = 0;

    if(explicit_lib && explicit_lib[0]){
        snprintf(want, sizeof(want), "%s", explicit_lib);
    } else if(env_backend && env_backend[0]){
        if(!strcmp(env_backend, "gl") || !strcmp(env_backend, "opengl"))
            snprintf(want, sizeof(want), "libllm-smdx_gpu_gl.so");
        else if(!strcmp(env_backend, "gles") || !strcmp(env_backend, "gles3"))
            snprintf(want, sizeof(want), "libllm-smdx_gpu_gles.so");
        else if(!strcmp(env_backend, "vulkan") || !strcmp(env_backend, "vk"))
            snprintf(want, sizeof(want), "libllm-smdx_gpu_vulkan.so");
        else if(!strcmp(env_backend, "cuda") || !strcmp(env_backend, "nvidia"))
            snprintf(want, sizeof(want), "libllm-smdx_gpu_cuda.so");
        else if(!strcmp(env_backend, "cpu"))
            return 0;
        else
            snprintf(want, sizeof(want), "%s", env_backend);
    } else {
        snprintf(want, sizeof(want), "%s", MT_GPU_LIBNAME);
    }

    if(!strcmp(want, "auto")){
        const char *auto_names[4] = {
            "libllm-smdx_gpu_cuda.so", "libllm-smdx_gpu_vulkan.so", "libllm-smdx_gpu_gl.so", "libllm-smdx_gpu_gles.so"
        };
        for(int i=0;i<4;i++){
            if(load_backend_named(auto_names[i])) return 1;
        }
        MT_LOG("[GPU] auto: no backend library found\n");
        return 0;
    }
    return load_backend_named(want);
}

 
/* 马斯克我想去火星住 */

static int backend_open(void){
    if(g_inited) return 1;

    int loaded = load_backend();
    if(loaded && g_ops->probe() && g_ops->init()){
        g_inited = 1;
        return 1;
    }
    if(loaded){
        fprintf(stderr, "[GPU] backend %s probe/init failed, trying fallback\n",
                g_ops && g_ops->name ? g_ops->name : "?");
    } else {
        fprintf(stderr, "[GPU] selected backend library not loaded, trying fallback\n");
    }
    close_lib();

    const char *fallback[] = {
        "libllm-smdx_gpu_cuda.so", "libllm-smdx_gpu_vulkan.so", "libllm-smdx_gpu_gl.so", "libllm-smdx_gpu_gles.so"
    };
    for(int i=0;i<4;i++){
        if(!load_backend_named(fallback[i])) continue;
        if(g_ops->probe() && g_ops->init()){
            g_inited = 1;
            fprintf(stderr, "[GPU] fallback selected: %s\n", g_ops->name);
            return 1;
        }
        fprintf(stderr, "[GPU] fallback %s failed\n", g_ops->name ? g_ops->name : "?");
        close_lib();
    }
    return 0;
}

 

static int mt_gpu_selftest(mt_gguf_file *f){
    mt_gpu_t *best = NULL;
    for(int i=0;i<g_nt;i++)
        if((!best || g_t[i].bytes < best->bytes)) best = &g_t[i];
    if(!best) return 0;

    int rows = best->rows, cols = best->cols;
    float *x  = malloc((size_t)cols*sizeof(float));
    float *yg = malloc((size_t)rows*sizeof(float));
    float *yc = malloc((size_t)rows*sizeof(float));
    uint8_t *wh = malloc(best->bytes);
    if(!x || !yg || !yc || !wh){ free(x); free(yg); free(yc); free(wh); return 1; }

    for(int i=0;i<cols;i++) x[i] = sinf((float)i*0.017f) + 1.0f;

    mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f, best->name);
    if(!ti){ free(x); free(yg); free(yc); free(wh); return 1; }
    const uint8_t *src = mt_gguf_tensor_data(f, ti);
    int got = 0;
    if(src){ memcpy(wh, src, best->bytes); got = 1; }
    else got = (mt_gguf_tensor_pread(f, ti, wh, best->bytes) == 0);
    if(!got){ free(x); free(yg); free(yc); free(wh); return 1; }

    if(mt_ref_matvec_quant(wh, (unsigned)best->type, x, yc, rows, cols) != 0 ||
       mt_gpu_matvec(best->name, x, yg, rows, cols) != 0){
        free(x); free(yg); free(yc); free(wh); return 1;
    }

    double md = 0, mr = 0;
    for(int i=0;i<rows;i++){
        double d = fabs((double)yg[i] - (double)yc[i]);
        double a = fabs((double)yc[i]);
        if(d > md) md = d;
        if(a > mr) mr = a;
    }
    double lim = 0.02*mr + 1e-2;
    MT_LOG("[GPU] self-test %s: rows=%d cols=%d max_abs=%.5f max_ref=%.5f lim=%.5f -> %s\n",
           best->name, rows, cols, md, mr, lim, md <= lim ? "OK" : "FAIL");
    free(x); free(yg); free(yc); free(wh);
    return md <= lim ? 0 : -1;
}

/* Linus 无疑是个伟大的人 */
/* 比某个天天说着AI会毁灭人类的公司好多了 */

int mt_gpu_init(mt_gguf_file *f, int ngl){
    if(ngl <= 0) return 0;
    if(!backend_open()) return 0;
    MT_LOG("[GPU] backend ready: %s\n", g_ops->name ? g_ops->name : "?");

    g_t = calloc(f->tensor_count, sizeof(*g_t));
    if(!g_t) return 0;
    g_nt = 0;
    size_t total = 0;
    for(uint64_t i=0;i<f->tensor_count;i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        if(ti->type != MT_GGML_TYPE_Q4_K) continue;
        int cols = (int)ti->dims[0];
        int rows = (int)ti->dims[1];
        if(cols <= 0 || rows <= 0 || cols % 256) continue;
        int nblk = cols / 256;
        size_t bytes = (size_t)rows * nblk * sizeof(block_q4_K);
        strncpy(g_t[g_nt].name, ti->name, 63);
        g_t[g_nt].byte_off = total;
        g_t[g_nt].bytes = bytes;
        g_t[g_nt].rows = rows;
        g_t[g_nt].cols = cols;
        g_t[g_nt].type = (int)ti->type;
        g_t[g_nt].which = 4;
        g_nt++;
        total += bytes;
        total = (total + 3) & ~(size_t)3;
    }
    if(g_nt == 0){
        MT_LOG("[GPU] no Q4_K tensors in this model, nothing to offload\n");
        return 0;
    }
    g_W_bytes = total;

    if(g_ops->alloc_bytes(g_W_bytes, 1, &g_W) != 0){
        MT_LOG("[GPU] W device-local %.1f MB failed, retry host-visible\n", g_W_bytes/1048576.0);
        if(g_ops->alloc_bytes(g_W_bytes, 0, &g_W) != 0){
            MT_LOG("[GPU] W host-visible also failed\n");
            return 0;
        }
    }
    for(int i=0;i<g_nt;i++){
        mt_gpu_t *t = &g_t[i];
        mt_gguf_tensor_info *ti = mt_gguf_find_tensor(f, t->name);
        if(!ti) return 0;
        const uint8_t *src = mt_gguf_tensor_data(f, ti);
        if(src){
            if(g_ops->write_bytes(g_W, t->byte_off, src, t->bytes) != 0){
                MT_LOG("[GPU] write %s failed\n", t->name);
                return 0;
            }
        } else {
            uint8_t *tmp = malloc(t->bytes);
            if(!tmp) return 0;
            if(mt_gguf_tensor_pread(f, ti, tmp, t->bytes) != 0){ free(tmp); return 0; }
            if(g_ops->write_bytes(g_W, t->byte_off, tmp, t->bytes) != 0){ free(tmp); return 0; }
            free(tmp);
        }
        t->uint_off = t->byte_off / 4;
    }

    if(g_ops->alloc_bytes((size_t)200000*sizeof(float), 0, &g_x) != 0) return 0;
    if(g_ops->alloc_bytes((size_t)200000*sizeof(float), 0, &g_y) != 0) return 0;

    g_ready = 1;
    if(mt_gpu_selftest(f) != 0){
        g_ready = 0;
        MT_LOG("[GPU] self-test FAILED, backend disabled\n");
        return 0;
    }

    MT_LOG("[GPU] ready: %d tensors (Q4_K only), %.1f MB\n",
            g_nt, g_W_bytes/1048576.0);
    g_ready = 1;
    return 1;
}

void mt_gpu_shutdown(void){
    g_ready = 0;
    if(g_inited && g_ops && g_ops->shutdown) g_ops->shutdown();
    g_inited = 0;
    free(g_t); g_t = NULL; g_nt = 0;
    g_W = g_x = g_y = 0;
    g_W_bytes = 0;
    close_lib();
}

const char *mt_gpu_backend_name(void){ return g_ops && g_ops->name ? g_ops->name : ""; }

int mt_gpu_ready(void){ return g_ready; }

int mt_gpu_tensor_supported(const char *name){
    for(int i=0;i<g_nt;i++) if(strcmp(g_t[i].name, name)==0) return 1;
    return 0;
}

/* Linus应该是最早用上Vibe Coding的人
   “我现在基本不写代码，有时我会写代码片段，通过邮件发出去 说类似这样的代码，希望有人能写出 最终的 能通过测试的代码，再发回给我”而且他用的是人类大模型
*/

int mt_gpu_matvec(const char *name, const float *x, float *y, int rows, int cols){
    if(!g_ready || !g_ops) return -1;
    mt_gpu_t *t = NULL;
    for(int i=0;i<g_nt;i++) if(strcmp(g_t[i].name, name)==0){ t=&g_t[i]; break; }
    if(!t) return -1;
    if(t->rows != rows || t->cols != cols) return -1;
    if(g_ops->write_bytes(g_x, 0, x, (size_t)cols*sizeof(float)) != 0) return -1;
    double ms = 0;
    if(g_ops->q4k_matvec(g_W, t->uint_off, g_x, g_y,
                         (uint32_t)rows, (uint32_t)cols, &ms) != 0) return -1;
    if(g_ops->read_host(g_y, 0, y, (size_t)rows*sizeof(float)) != 0) return -1;
    g_acc_ms += ms;
    g_calls++;
    return 0;
}

void mt_gpu_stats(void){
    if(!g_ready){
        MT_LOG("[GPU] not active\n");
        return;
    }
    MT_LOG("[GPU] backend=%s calls=%ld acc_dispatch=%.1f ms avg=%.2f ms\n",
           g_ops && g_ops->name ? g_ops->name : "?",
           g_calls, g_acc_ms, g_calls>0?g_acc_ms/g_calls:0.0);
}

 

/* 希望linus看见我的项目后不会评价为狗屎，当然，他应该不会看见，对吧？ */

int mt_gpu_backend_check(void){
    if(!backend_open()) return 0;
    printf("backend : %s\n", g_ops->name ? g_ops->name : "?");
    printf("library : %s\n", g_lib_path);
    printf("probe   : OK\n");
    printf("init    : OK\n");
    if(g_ops->stats) g_ops->stats();
    if(g_ops->shutdown) g_ops->shutdown();
    close_lib();
    return 1;
}
