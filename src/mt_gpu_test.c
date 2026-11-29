#include "mt_vk11.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <signal.h>
#include <unistd.h>

static double now_ms(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec*1e3 + (double)t.tv_nsec/1e6;
}

static void on_alarm(int sig){
    (void)sig;
    const char *m = "\n[TIMEOUT] 单个 GPU 调用超过 60s，基本可以判定这台机器的 Vulkan 不可用\n"
                    "RESULT: GPU TOO SLOW OR HUNG -> keep CPU (-gpu 0)\n";
    { ssize_t _w = write(2, m, strlen(m)); (void)_w; }
    _exit(3);
}

int main(void){
     
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    signal(SIGALRM, on_alarm);
    printf("=== llm-smdx-gpu: does the Vulkan path actually help? ===\n\n");
    printf("[1/6] init Vulkan...\n");
    alarm(60);
    if(mt_vk11_probe() == 0){
        printf("\nRESULT: no Vulkan device (probe failed) -> keep CPU (-gpu 0)\n");
        return 1;
    }
    printf("        probe ok\n");
    if(mt_vk11_init() == 0){
        printf("\nRESULT: GPU NOT USABLE (Vulkan device init failed) -> keep CPU (-gpu 0)\n");
        return 1;
    }

    const int rows = 256, cols = 512;
    const int iters = 10;
    float *W  = malloc((size_t)rows*cols*sizeof(float));
    float *x  = malloc((size_t)cols*sizeof(float));
    float *yg = malloc((size_t)rows*sizeof(float));
    float *yc = malloc((size_t)rows*sizeof(float));
    if(!W||!x||!yg||!yc){ printf("alloc failed\n"); return 1; }

    srand(12345);
    for(size_t i=0;i<(size_t)rows*cols;i++) W[i] = (float)(rand()%1000)/1000.0f - 0.5f;
    for(int i=0;i<cols;i++) x[i] = (float)(rand()%1000)/1000.0f - 0.5f;

    printf("[2/6] upload %dx%d weight (%.1f MB)...\n", rows, cols, (double)rows*cols*4/1048576.0);
    alarm(120);
    uint32_t wid=0, xid=0, yid=0;
    { int r1 = mt_vk11_upload_f32(W, (size_t)rows*cols, &wid);
      printf("        W upload rc=%d idx=%u\n", r1, wid);
      int r2 = mt_vk11_upload_f32(x, (size_t)cols, &xid);
      printf("        x upload rc=%d idx=%u\n", r2, xid);
      int r3 = mt_vk11_alloc_bytes((size_t)rows*sizeof(float), 1, &yid);
      printf("        y alloc  rc=%d idx=%u\n", r3, yid);
      if(r1 != 0 || r2 != 0 || r3 != 0){
        printf("RESULT: GPU BUFFER ALLOC FAILED (rc=%d/%d/%d) -> keep CPU (-gpu 0)\n", r1, r2, r3);
        return 1;
      } }

     
    printf("[3/6] warmup matvec (pipeline compile)...\n");
    alarm(120);
    if(mt_vk11_matvec(wid, xid, yid, rows, cols) != 0){
        printf("\nRESULT: GPU matvec failed -> keep CPU (-gpu 0)\n");
        return 1;
    }
    printf("[4/6] GPU timed loop...\n");
    alarm(120);
    double t0 = now_ms();
    for(int i=0;i<iters;i++) mt_vk11_matvec(wid, xid, yid, rows, cols);
    double gpu_ms = (now_ms() - t0) / iters;
    mt_vk11_readback_f32(yid, yg, (size_t)rows);

    printf("[5/6] CPU reference...\n");
    alarm(60);
     
    t0 = now_ms();
    for(int it=0; it<iters; it++){
        for(int r=0;r<rows;r++){
            const float *row = W + (size_t)r*cols;
            float acc = 0.f;
            for(int c=0;c<cols;c++) acc += row[c]*x[c];
            yc[r] = acc;
        }
    }
    double cpu_ms = (now_ms() - t0) / iters;

     
    double maxdiff = 0; int bad = 0;
    for(int r=0;r<rows;r++){
        double d = fabs((double)yg[r] - (double)yc[r]);
        if(d > maxdiff) maxdiff = d;
        if(d > 1e-2 * (1.0 + fabs((double)yc[r]))) bad++;
    }

    printf("[6/6] done\n");
    alarm(0);
    printf("\nmatrix %dx%d, %d iters\n", rows, cols, iters);
    printf("  GPU : %8.2f ms\n", gpu_ms);
    printf("  CPU : %8.2f ms\n", cpu_ms);
    printf("  ratio: %.2fx (GPU/CPU)\n", cpu_ms > 0 ? gpu_ms/cpu_ms : 0.0);
    printf("  max abs diff: %.6f   mismatched rows: %d / %d\n", maxdiff, bad, rows);

    printf("\nRESULT: ");
    if(bad > rows/100){
        printf("GPU OUTPUT WRONG -> do NOT use (-gpu 0)\n");
    } else if(gpu_ms >= cpu_ms){
        printf("GPU SLOWER than CPU (%.2fx) -> do NOT use (-gpu 0)\n", gpu_ms/cpu_ms);
    } else {
        printf("GPU USABLE, %.2fx faster -> try -gpu N\n", cpu_ms/gpu_ms);
    }
    mt_vk11_shutdown();
    free(W); free(x); free(yg); free(yc);
    return 0;
}
