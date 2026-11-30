#include "mt_nnapi.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

 
typedef struct ANeuralNetworksModel        ANeuralNetworksModel;
typedef struct ANeuralNetworksCompilation  ANeuralNetworksCompilation;
typedef struct ANeuralNetworksExecution    ANeuralNetworksExecution;
typedef struct ANeuralNetworksEvent        ANeuralNetworksEvent;

typedef struct {
    int32_t  type;
    uint32_t dimensionCount;
    const uint32_t *dimensions;
    float    scale;
    int32_t  zeroPoint;
} ANNOperandType;

typedef enum {
    ANEURALNETWORKS_FLOAT32        = 0,
    ANEURALNETWORKS_INT32          = 1,
    ANEURALNETWORKS_UINT32         = 2,
    ANEURALNETWORKS_TENSOR_FLOAT32 = 3,
    ANEURALNETWORKS_TENSOR_INT32   = 4,
    ANEURALNETWORKS_CONV_2D   = 3,
    ANEURALNETWORKS_FULLY_CONNECTED = 9,
    ANEURALNETWORKS_FUSED_NONE      = 0,
} ANNOp;

#define ANN_OK 0

static void *g_lib;
static const char *g_info = "none (build v8.5: setIO optional)";

static int (*pModelCreate)(ANeuralNetworksModel **);
int g_nnapi_last_native_rc = 0;
static int (*pModelAddOperand)(ANeuralNetworksModel *, const ANNOperandType *);
static int (*pModelSetIO)(ANeuralNetworksModel *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
static int (*pModelSetOperandValue)(ANeuralNetworksModel *, int32_t, const void *, size_t);
static int (*pModelAddOperation)(ANeuralNetworksModel *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
static int (*pModelFinish)(ANeuralNetworksModel *);
static int (*pModelFree)(ANeuralNetworksModel *);
static int (*pCompCreate)(ANeuralNetworksModel *, ANeuralNetworksCompilation **);
static int (*pCompSetPref)(ANeuralNetworksCompilation *, int32_t);
static int (*pCompFinish)(ANeuralNetworksCompilation *);
static int (*pCompFree)(ANeuralNetworksCompilation *);
static int (*pExecCreate)(ANeuralNetworksCompilation *, ANeuralNetworksExecution **);
static int (*pExecSetInput)(ANeuralNetworksExecution *, int32_t, const ANNOperandType *, const void *, size_t);
static int (*pExecSetOutput)(ANeuralNetworksExecution *, int32_t, const ANNOperandType *, void *, size_t);
static int (*pExecStart)(ANeuralNetworksExecution *, ANeuralNetworksEvent **);
static int (*pEventWait)(ANeuralNetworksEvent *);
static int (*pEventFree)(ANeuralNetworksEvent *);
static int (*pExecFree)(ANeuralNetworksExecution *);

static int load_all(void){
    if(g_lib) goto have_lib;    
     

have_lib:
    g_lib = dlopen("libneuralnetworks.so", RTLD_LAZY|RTLD_LOCAL);
    if(!g_lib) g_lib = dlopen("/system/lib64/libneuralnetworks.so", RTLD_LAZY|RTLD_LOCAL);
    if(!g_lib) g_lib = dlopen("/system/lib/libneuralnetworks.so", RTLD_LAZY|RTLD_LOCAL);
    if(!g_lib){ g_info = "dlopen failed (SELinux or missing lib)"; return 0; }
#define S(p, n) p = (void*)dlsym(g_lib, #n); if(!p){ g_info="missing: " #n; return 0; }
    S(pModelCreate,           ANeuralNetworksModel_create)
    S(pModelAddOperand,       ANeuralNetworksModel_addOperand)
     

    S(pModelSetOperandValue,  ANeuralNetworksModel_setOperandValue)
    S(pModelAddOperation,     ANeuralNetworksModel_addOperation)
    S(pModelFinish,           ANeuralNetworksModel_finish)
    S(pModelFree,             ANeuralNetworksModel_free)
    S(pCompCreate,            ANeuralNetworksCompilation_create)
    S(pCompFinish,            ANeuralNetworksCompilation_finish)
    S(pCompFree,              ANeuralNetworksCompilation_free)
    S(pExecCreate,            ANeuralNetworksExecution_create)
    S(pExecSetInput,          ANeuralNetworksExecution_setInput)
    S(pExecSetOutput,         ANeuralNetworksExecution_setOutput)
    S(pExecStart,             ANeuralNetworksExecution_startCompute)
    S(pEventWait,             ANeuralNetworksEvent_wait)
    S(pEventFree,             ANeuralNetworksEvent_free)
    S(pExecFree,              ANeuralNetworksExecution_free)
#undef S
     
    pCompSetPref = (void*)dlsym(g_lib, "ANeuralNetworksCompilation_setPreference");
     
    pModelSetIO = (void*)dlsym(g_lib, "ANeuralNetworksModel_setInputsAndOutputs");
    if(!pModelSetIO) pModelSetIO = (void*)dlsym(g_lib, "ANeuralNetworksModel_identifyInputsAndOutputs");
    if(!pModelSetIO) {
         
        pModelSetIO = (void*)dlsym(g_lib, "ANeuralNetworksModel_setInputsAndOutputs_1_2");
    }
    g_info = "Android NNAPI (dlopen)";
    return 1;
}

 

static void *align128(size_t bytes){
    if(bytes == 0) bytes = 128;
    if(bytes > SIZE_MAX - 128 - sizeof(void*)) return NULL;
    size_t need = bytes + 128 + sizeof(void*);
    unsigned char *raw = (unsigned char*)malloc(need);
    if(!raw) return NULL;
    unsigned char *al = (unsigned char*)(((uintptr_t)(raw + sizeof(void*)) + 127) & ~(uintptr_t)127);
    ((void**)al)[-1] = raw;
    return al;
}
static void align128_free(void *p){
    if(!p) return;
    unsigned char *q = (unsigned char*)p;
    void *raw = ((void**)q)[-1];
    free(raw);
}

static int check_rows_cols(int rows, int cols){
    if(rows <= 0 || cols <= 0) return -1;
    if((size_t)rows > SIZE_MAX / (size_t)cols) return -1;
    if((size_t)rows * (size_t)cols > SIZE_MAX / sizeof(float)) return -1;
    return 0;
}

int mt_nnapi_available(void){ return load_all(); }
const char *mt_nnapi_info(void){ return g_info; }

int mt_nnapi_gemv(const float *W, const float *x, float *y, int rows, int cols){
    if(!load_all()) return -1;
    if(!W || !x || !y || check_rows_cols(rows, cols) != 0) return -1;

    ANeuralNetworksModel *m = NULL;
    ANeuralNetworksCompilation *c = NULL;
    ANeuralNetworksExecution *e = NULL;
    ANeuralNetworksEvent *ev = NULL;
    float *xa = NULL, *ya = NULL;
    float *bias = NULL;
    void  *scratch = NULL;
    void  *scrub_b = NULL, *scrub_a = NULL;
    int rc = -1;
    /* 蛋糕是个谎言 */

    if(pModelCreate(&m) != ANN_OK){ rc = -10; goto done; }

     

    uint32_t dims_x[2] = {1u, (uint32_t)cols};
    uint32_t dims_w[2] = {(uint32_t)rows, (uint32_t)cols};
    uint32_t dims_b[1] = {(uint32_t)rows};
    uint32_t dims_y[2] = {1u, (uint32_t)rows};

    ANNOperandType ty_x = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_x, 0.f, 0 };
    ANNOperandType ty_w = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_w, 0.f, 0 };
    ANNOperandType ty_b = { ANEURALNETWORKS_TENSOR_FLOAT32, 1, dims_b, 0.f, 0 };
    ANNOperandType ty_a = { ANEURALNETWORKS_INT32,          0, NULL,   0.f, 0 };
    ANNOperandType ty_y = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_y, 0.f, 0 };

    if(pModelAddOperand(m, &ty_x) != ANN_OK){ rc = -11; goto done; }    
    if(pModelAddOperand(m, &ty_w) != ANN_OK){ rc = -12; goto done; }    
    if(pModelAddOperand(m, &ty_b) != ANN_OK){ rc = -13; goto done; }    
    if(pModelAddOperand(m, &ty_a) != ANN_OK){ rc = -14; goto done; }    
    if(pModelAddOperand(m, &ty_y) != ANN_OK){ rc = -15; goto done; }    

     
    void *pW __attribute__((unused)) = NULL, *pB = NULL, *pA = NULL;
    pB = align128((size_t)rows*sizeof(float));
    pA = align128(64);
    if(!pB || !pA){ align128_free(pB); align128_free(pA); rc = -16; goto done; }
    bias = (float*)pB;  scrub_b = pB;  scrub_a = pA;
    for(int i = 0; i < rows; i++) bias[i] = 0.01f;
    *(int32_t*)pA = ANEURALNETWORKS_FUSED_NONE;

    int bad2 = pModelSetOperandValue(m, 1, W, (size_t)rows*cols*sizeof(float));
    if(bad2 == ANN_OK) bad2 = pModelSetOperandValue(m, 2, bias, (size_t)rows*sizeof(float));
    if(bad2 == ANN_OK) bad2 = pModelSetOperandValue(m, 3, pA, 4);
    if(bad2 != ANN_OK){ g_nnapi_last_native_rc = bad2; rc = -27; goto done; }

    uint32_t ins[4] = {0u, 1u, 2u, 3u};
    uint32_t outs[1] = {4u};
    if(pModelAddOperation(m, ANEURALNETWORKS_FULLY_CONNECTED, 4, ins, 1, outs) != ANN_OK){ rc = -18; goto done; }
     
    {
        uint32_t mi[1] = {0u};    
        uint32_t mo[1] = {4u};    
        if(pModelSetIO){
            if(pModelSetIO(m, 1, mi, 1, mo) != ANN_OK){ rc = -39; goto done; }
        }else{
             
            g_info = "setInputsAndOutputs unavailable, trying finish anyway";
        }
    }
    if(pModelFinish(m) != ANN_OK){ rc = -19; goto done; }

    if(pCompCreate(m, &c) != ANN_OK){ rc = -20; goto done; }
    if(pCompSetPref) pCompSetPref(c, 2  );
    if(pCompFinish(c) != ANN_OK){ rc = -21; goto done; }

    if(pExecCreate(c, &e) != ANN_OK){ rc = -22; goto done; }
    xa = (float*)align128((size_t)cols*sizeof(float));
    ya = (float*)align128((size_t)rows*sizeof(float));
    if(!xa || !ya){ align128_free(xa); align128_free(ya); rc = -23; goto done; }
    memcpy(xa, x, (size_t)cols*sizeof(float));
    if(pExecSetInput(e, 0, NULL, xa, (size_t)cols*sizeof(float)) != ANN_OK){ rc = -23; goto done; }
    if(pExecSetOutput(e, 0, NULL, ya, (size_t)rows*sizeof(float)) != ANN_OK){ rc = -24; goto done; }
    if(pExecStart(e, &ev) != ANN_OK){ rc = -25; goto done; }
    if(pEventWait(ev) != ANN_OK){ rc = -26; goto done; }
    memcpy(y, ya, (size_t)rows*sizeof(float));
    rc = 0;

done:
     

    align128_free(xa); align128_free(ya);
    if(ev && pEventFree) pEventFree(ev);
    if(e && pExecFree) pExecFree(e);
    if(c && pCompFree) pCompFree(c);
    if(m && pModelFree) pModelFree(m);
    align128_free(scrub_b);
    align128_free(scrub_a);
    free(scratch);
    return rc;
}

 

#define MT_NNA_MAX 32
typedef struct {
    const void *key;
    int rows, cols;
    void *m, *c;
    float *bf, *af;
} mt_nna_blk;
static mt_nna_blk g_blk[MT_NNA_MAX];
static int g_nblk = 0;

void *mt_nnapi_alloc128(size_t bytes){ return align128(bytes); }
void  mt_nnapi_free128(void *p){ align128_free(p); }

static int nna_build(mt_nna_blk *b, const void *key, const float *wf, int rows, int cols){
    ANeuralNetworksModel *m = NULL;
    ANeuralNetworksCompilation *cp = NULL;
    uint32_t dims_x[2] = {1u, (uint32_t)cols};
    uint32_t dims_w[2] = {(uint32_t)rows, (uint32_t)cols};
    uint32_t dims_b[1] = {(uint32_t)rows};
    uint32_t dims_y[2] = {1u, (uint32_t)rows};
    ANNOperandType ty_x = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_x, 0.f, 0 };
    ANNOperandType ty_w = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_w, 0.f, 0 };
    ANNOperandType ty_b = { ANEURALNETWORKS_TENSOR_FLOAT32, 1, dims_b, 0.f, 0 };
    ANNOperandType ty_a = { ANEURALNETWORKS_INT32,          0, NULL,   0.f, 0 };
    ANNOperandType ty_y = { ANEURALNETWORKS_TENSOR_FLOAT32, 2, dims_y, 0.f, 0 };
    int k, rc = -3;

    b->bf = NULL; b->af = NULL;
    if(!mt_nnapi_available()) return -1;
    if(pModelCreate(&m) != ANN_OK) return -2;
    for(k=0;k<5;k++){
        ANNOperandType *t = (k==0)?&ty_x:(k==1)?&ty_w:(k==2)?&ty_b:(k==3)?&ty_a:&ty_y;
        if(pModelAddOperand(m, t) != ANN_OK) goto fail;
    }
    b->bf = (float*)align128((size_t)rows*sizeof(float));
    b->af = (float*)align128(64);
    if(!b->bf || !b->af){ rc = -4; goto fail; }
    for(k=0;k<rows;k++) b->bf[k] = 0.f;
    *(int32_t*)b->af = ANEURALNETWORKS_FUSED_NONE;

    if(pModelSetOperandValue(m, 1, wf, (size_t)rows*cols*sizeof(float)) != ANN_OK){ rc = -5; goto fail; }
    if(pModelSetOperandValue(m, 2, b->bf, (size_t)rows*sizeof(float)) != ANN_OK){ rc = -5; goto fail; }
    if(pModelSetOperandValue(m, 3, b->af, 4) != ANN_OK){ rc = -5; goto fail; }

    uint32_t ins[4] = {0u,1u,2u,3u};
    uint32_t outs[1] = {4u};
    if(pModelAddOperation(m, ANEURALNETWORKS_FULLY_CONNECTED, 4, ins, 1, outs) != ANN_OK){ rc = -6; goto fail; }
    if(pModelSetIO){
        uint32_t mi[1] = {0u}, mo[1] = {4u};
        if(pModelSetIO(m, 1, mi, 1, mo) != ANN_OK){ rc = -7; goto fail; }
    }
    if(pModelFinish(m) != ANN_OK){ rc = -8; goto fail; }
    if(pCompCreate(m, &cp) != ANN_OK){ rc = -9; goto fail; }
    if(pCompSetPref) pCompSetPref(cp, 2);
    if(pCompFinish(cp) != ANN_OK){ rc = -10; goto fail; }

    b->key = key; b->rows = rows; b->cols = cols; b->m = m; b->c = cp;
    return 0;

fail:
    if(cp) pCompFree(cp);
    if(m) pModelFree(m);
    align128_free(b->bf); b->bf = NULL;
    align128_free(b->af); b->af = NULL;
    return rc;
}

static int nna_run(mt_nna_blk *b, const float *x, float *y){
    ANeuralNetworksExecution *e = NULL;
    ANeuralNetworksEvent *ev = NULL;
    float *xa = (float*)align128((size_t)b->cols*sizeof(float));
    float *ya = (float*)align128((size_t)b->rows*sizeof(float));
    int rc = 0;
    if(!xa || !ya){ align128_free(xa); align128_free(ya); return -1; }
    memcpy(xa, x, (size_t)b->cols*sizeof(float));
    if(pExecCreate(b->c, &e) != ANN_OK){ rc = -2; goto out; }
    if(pExecSetInput(e, 0, NULL, xa, (size_t)b->cols*sizeof(float)) != ANN_OK){ rc = -3; goto out; }
    if(pExecSetOutput(e, 0, NULL, ya, (size_t)b->rows*sizeof(float)) != ANN_OK){ rc = -4; goto out; }
    if(pExecStart(e, &ev) != ANN_OK){ rc = -5; goto out; }
    if(pEventWait(ev) != ANN_OK){ rc = -6; goto out; }
    memcpy(y, ya, (size_t)b->rows*sizeof(float));
out:
    if(ev && pEventFree) pEventFree(ev);
    if(e && pExecFree) pExecFree(e);
    align128_free(xa); align128_free(ya);
    return rc;
}

 
int mt_nnapi_gemv_cached(const void *key, const float *wf,
                         const float *x, float *y, int rows, int cols){
    int i;
    mt_nna_blk *b = NULL;
    for(i=0;i<g_nblk;i++){
        if(g_blk[i].key == key && g_blk[i].rows == rows && g_blk[i].cols == cols){ b = &g_blk[i]; break; }
    }
    if(!b){
        if(g_nblk >= MT_NNA_MAX) return -20;
        b = &g_blk[g_nblk];
        int rc = nna_build(b, key, wf, rows, cols);
        if(rc != 0) return rc;
        g_nblk++;
    }
    return nna_run(b, x, y);
}

int mt_nnapi_cache_count(void){ return g_nblk; }

int mt_nnapi_selftest(void){
    const int rows = 64, cols = 64;
     
    if(!mt_nnapi_available()) return -4;    
    float *W = NULL, *x = NULL, *yg = NULL, *yc = NULL;
     
    W  = (float*)align128((size_t)rows*cols*sizeof(float));
    x  = (float*)align128((size_t)cols*sizeof(float));
    yg = (float*)align128((size_t)rows*sizeof(float));
    yc = (float*)align128((size_t)rows*sizeof(float));
    if(!W||!x||!yg||!yc){ align128_free(W); align128_free(x); align128_free(yg); align128_free(yc); return -1; }
    srand(99);
    for(size_t i=0;i<(size_t)rows*(size_t)cols;i++) W[i] = (float)(rand()%1000)/1000.f - 0.5f;
    for(int i=0;i<cols;i++)      x[i] = (float)(rand()%1000)/1000.f - 0.5f;
    int rc = mt_nnapi_gemv(W, x, yg, rows, cols);
    if(rc != 0){ align128_free(W); align128_free(x); align128_free(yg); align128_free(yc); return rc; }
    for(int r=0;r<rows;r++){
        double acc=0; for(int c2=0;c2<cols;c2++) acc += (double)W[(size_t)r*cols+c2]*(double)x[c2];
        yc[r]=(float)(acc + 0.01);    
    }
     

    double maxabs = 0.0, maxy = 0.0;
    for(int r=0;r<rows;r++){
        double d = fabs((double)yg[r]-(double)yc[r]);
        if(d > maxabs) maxabs = d;
        double ay = fabs((double)yc[r]);
        if(ay > maxy) maxy = ay;
    }
    double relg = maxabs / (maxy > 1e-9 ? maxy : 1.0);
    printf("    gpu/cpu: max_abs=%.6f  max|cpu|=%.6f  rel=%.3e\n", maxabs, maxy, relg);
    printf("    first 5 rows (npu vs cpu):\n");
    for(int r=0;r<5;r++) printf("      [%d] %+.6f  vs  %+.6f\n", r, yg[r], yc[r]);
    align128_free(W); align128_free(x); align128_free(yg); align128_free(yc);
    return (relg > 2e-3) ? -3 : 0;
}
