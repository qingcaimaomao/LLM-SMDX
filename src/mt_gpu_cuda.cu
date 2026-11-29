/* CUDA */

#include "mt_gpu_backend.h"
#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MT_CUDA_MAX_BUFS 1024
#define MT_CUDA_THREADS 256

typedef struct {
    void *ptr;
    size_t bytes;
} mt_cuda_buf;

static mt_cuda_buf g_bufs[MT_CUDA_MAX_BUFS];
static int g_nbufs = 0;
static int g_dev = -1;
static int g_inited = 0;
static cudaStream_t g_stream = NULL;
static cudaEvent_t g_start = NULL, g_stop = NULL;
static long g_calls = 0;
static double g_acc_ms = 0.0;

static void cuda_msg(const char *fmt, ...){
    va_list ap;
    va_start(ap, fmt);
    fputs("[CUDA] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(ap);
}

static __device__ __forceinline__ float mt_half_to_float(uint16_t h){
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if(e == 0u){
        if(m == 0u) u = s << 31;
        else {
            e = 127u - 15u + 1u;
            while((m & 0x400u) == 0u){ m <<= 1u; e--; }
            m &= 0x3FFu;
            u = (s << 31) | (e << 23) | (m << 13);
        }
    } else if(e == 31u){
        u = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        u = (s << 31) | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

 
static __device__ __forceinline__ void mt_get_sc(const uint8_t *q, int j, int &sc, int &m){
    if(j < 4){
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

 

/* 论黄仁勋为什么辞职了几天，答:去玩GTA6了 */

__global__ void mt_cuda_q4k_matvec_kernel(const uint8_t *__restrict__ W,
                                          const float *__restrict__ x,
                                          float *__restrict__ y,
                                          uint32_t rows, uint32_t cols,
                                          uint32_t w_word_off){
    uint32_t row = blockIdx.x;
    if(row >= rows) return;

    __shared__ float sm[MT_CUDA_THREADS];
    uint32_t nblk = cols >> 8;                  
    const uint8_t *roww = W + ((size_t)w_word_off + (size_t)row * nblk * 36u) * 4u;

    int tid = threadIdx.x;                      
    int group = tid >> 6;                       
    int pos = tid & 63;                         
    int l = pos & 31;                           
    int hi = pos >> 5;                          

    float acc = 0.0f;
    for(uint32_t b = 0; b < nblk; b++){
        const uint8_t *blk = roww + (size_t)b * 144u;
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        float d  = mt_half_to_float(*(const uint16_t*)blk);
        float mn = mt_half_to_float(*(const uint16_t*)(blk + 2));

        int sc0, m0, sc1, m1;
        mt_get_sc(scales, group * 2,     sc0, m0);
        mt_get_sc(scales, group * 2 + 1, sc1, m1);

        uint8_t q = qs[group * 32 + l];
        float wv;
        if(hi)
            wv = d * (float)sc1 * (float)(q >> 4) - mn * (float)m1;
        else
            wv = d * (float)sc0 * (float)(q & 0x0F) - mn * (float)m0;

        acc += wv * x[b * 256u + (uint32_t)tid];
    }

    sm[tid] = acc;
    __syncthreads();
    for(int stride = MT_CUDA_THREADS / 2; stride > 0; stride >>= 1){
        if(tid < stride) sm[tid] += sm[tid + stride];
        __syncthreads();
    }
    if(tid == 0) y[row] = sm[0];
}

static int mt_cuda_probe(void){
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if(e != cudaSuccess){
        cuda_msg("cudaGetDeviceCount failed: %s", cudaGetErrorString(e));
        return 0;
    }
    if(count <= 0){
        cuda_msg("no CUDA device");
        return 0;
    }

    int dev = 0;
    const char *env = getenv("MT_LLM_CUDA_DEVICE");
    if(env && env[0]){
        dev = atoi(env);
        if(dev < 0 || dev >= count) dev = 0;
    }
    if(cudaSetDevice(dev) != cudaSuccess){
        cuda_msg("cudaSetDevice(%d) failed: %s", dev, cudaGetErrorString(cudaGetLastError()));
        return 0;
    }

    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop, dev) != cudaSuccess){
        cuda_msg("cudaGetDeviceProperties(%d) failed: %s", dev, cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    g_dev = dev;
    printf("[CUDA] device %d: %s, cc=%d.%d, mem=%.0f MB\n",
           dev, prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / 1048576.0);
    return 1;
}

static int mt_cuda_init(void){
    if(g_inited) return 1;
    if(g_dev < 0 && !mt_cuda_probe()) return 0;
    if(cudaSetDevice(g_dev) != cudaSuccess){
        cuda_msg("cudaSetDevice failed: %s", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    if(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess){
        cuda_msg("cudaStreamCreate failed: %s", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    if(cudaEventCreate(&g_start) != cudaSuccess || cudaEventCreate(&g_stop) != cudaSuccess){
        cuda_msg("cudaEventCreate failed: %s", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    g_inited = 1;
    g_calls = 0;
    g_acc_ms = 0.0;
    return 1;
}

static void mt_cuda_shutdown(void){
    if(g_inited) cudaDeviceSynchronize();
    for(int i = 0; i < g_nbufs; i++){
        if(g_bufs[i].ptr) cudaFree(g_bufs[i].ptr);
        g_bufs[i].ptr = NULL;
        g_bufs[i].bytes = 0;
    }
    g_nbufs = 0;
    if(g_start){ cudaEventDestroy(g_start); g_start = NULL; }
    if(g_stop){ cudaEventDestroy(g_stop); g_stop = NULL; }
    if(g_stream){ cudaStreamDestroy(g_stream); g_stream = NULL; }
    g_inited = 0;
    g_dev = -1;
    g_calls = 0;
    g_acc_ms = 0.0;
}

static int mt_cuda_alloc(size_t bytes, int device_local, uint32_t *out_idx){
    (void)device_local;
    if(!out_idx || g_nbufs >= MT_CUDA_MAX_BUFS) return -1;
    void *p = NULL;
    cudaError_t e = cudaMalloc(&p, bytes ? bytes : 1);
    if(e != cudaSuccess){
        cuda_msg("cudaMalloc(%zu) failed: %s", bytes, cudaGetErrorString(e));
        return -1;
    }
    int idx = g_nbufs++;
    g_bufs[idx].ptr = p;
    g_bufs[idx].bytes = bytes;
    *out_idx = (uint32_t)idx;
    return 0;
}

static int mt_cuda_write(uint32_t idx, size_t offset, const void *src, size_t len){
    if(idx >= (uint32_t)g_nbufs || !g_bufs[idx].ptr || !src) return -1;
    if(offset + len > g_bufs[idx].bytes) return -1;
    cudaError_t e = cudaMemcpy((char*)g_bufs[idx].ptr + offset, src, len, cudaMemcpyHostToDevice);
    if(e != cudaSuccess){
        cuda_msg("cudaMemcpy H2D failed: %s", cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

static int mt_cuda_read(uint32_t idx, size_t offset, void *dst, size_t len){
    if(idx >= (uint32_t)g_nbufs || !g_bufs[idx].ptr || !dst) return -1;
    if(offset + len > g_bufs[idx].bytes) return -1;
    cudaError_t e = cudaMemcpy(dst, (char*)g_bufs[idx].ptr + offset, len, cudaMemcpyDeviceToHost);
    if(e != cudaSuccess){
        cuda_msg("cudaMemcpy D2H failed: %s", cudaGetErrorString(e));
        return -1;
    }
    return 0;
}

static int mt_cuda_q4k_matvec(uint32_t W, size_t w_off, uint32_t x, uint32_t y,
                              uint32_t rows, uint32_t cols, double *out_ms){
    if(!g_inited || !g_stream) return -1;
    if(W >= (uint32_t)g_nbufs || x >= (uint32_t)g_nbufs || y >= (uint32_t)g_nbufs) return -1;
    if(!g_bufs[W].ptr || !g_bufs[x].ptr || !g_bufs[y].ptr) return -1;
    if(cols == 0 || (cols & 255u) != 0 || (cols >> 8) == 0) return -1;

    cudaEventRecord(g_start, g_stream);
    mt_cuda_q4k_matvec_kernel<<<rows, MT_CUDA_THREADS, 0, g_stream>>>(
        (const uint8_t*)g_bufs[W].ptr, (const float*)g_bufs[x].ptr,
        (float*)g_bufs[y].ptr, rows, cols, (uint32_t)w_off);
    cudaError_t e = cudaGetLastError();
    if(e != cudaSuccess){
        cuda_msg("q4k kernel launch failed: %s", cudaGetErrorString(e));
        return -1;
    }
    cudaEventRecord(g_stop, g_stream);
    if(cudaEventSynchronize(g_stop) != cudaSuccess){
        cuda_msg("cudaEventSynchronize failed: %s", cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, g_start, g_stop);
    if(out_ms) *out_ms = (double)ms;
    g_calls++;
    g_acc_ms += (double)ms;
    return 0;
}

static void mt_cuda_stats(void){
    if(!g_inited){
        cuda_msg("not initialized");
        return;
    }
    cuda_msg("device=%d calls=%ld acc_dispatch=%.2f ms avg=%.3f ms",
             g_dev, g_calls, g_acc_ms, g_calls ? g_acc_ms / (double)g_calls : 0.0);
}

extern "C" const mt_gpu_backend_ops_t mt_gpu_backend_ops = {
    .name = "CUDA",
    .abi_version = MT_GPU_BACKEND_ABI,
    .probe = mt_cuda_probe,
    .init = mt_cuda_init,
    .shutdown = mt_cuda_shutdown,
    .alloc_bytes = mt_cuda_alloc,
    .write_bytes = mt_cuda_write,
    .read_host = mt_cuda_read,
    .q4k_matvec = mt_cuda_q4k_matvec,
    .stats = mt_cuda_stats,
};
