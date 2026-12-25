#define _GNU_SOURCE
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include "mt_log.h"
#include "mt_ref.h"
#include "mt_neon.h"
#include "mt_npu.h"
#include "mt_nnapi.h"

#include <time.h>
#include <string.h>

double g_t_mv = 0.0, g_t_at = 0.0;
static int *g_cand_idx = NULL;
static int  g_cand_n = 0;
static int  g_cand_active = 0;
void mt_ref_cand_set(const int *idx, int n){
    free(g_cand_idx); g_cand_idx = NULL; g_cand_n = 0;
    if(!idx || n <= 0) return;
    g_cand_idx = (int *)malloc((size_t)n * sizeof(int));
    if(!g_cand_idx) return;
    memcpy(g_cand_idx, idx, (size_t)n * sizeof(int));
    g_cand_n = n;
}
void mt_ref_cand_clear(void){ free(g_cand_idx); g_cand_idx = NULL; g_cand_n = 0; g_cand_active = 0; }
int  mt_ref_cand_count(void){ return g_cand_n; }
void mt_ref_cand_active(int on){ g_cand_active = on && g_cand_n > 0; }
static double _ms_now(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec*1e3 + (double)t.tv_nsec/1e6;
}

#include "mt_quant.h"
#include "mt_dx.h"
#include "mt_neon.h"
#include <time.h>
#include <string.h>
static struct { double ms[64]; long n[64]; } g_prof;
void mt_prof_dump(void){
    const char *nm[]={"F32","F16","Q4_0","Q4_1","?","?","Q5_0","Q5_1","Q8_0","Q8_1",
        "Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","Q8_K"};
    MT_LOG("\n[prof] type        count     ms     ms/elem\n");
    for(int i=0;i<64;i++){
        if(g_prof.n[i]==0) continue;
        const char *name=(i<16)?nm[i]:"?";
        MT_LOG("[prof] %-10s %8ld %7.0f\n",
            name,g_prof.n[i],g_prof.ms[i]);
    }
}
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sched.h>
#include <unistd.h>

void mt_ref_rms_norm(float *out, const float *x, const float *w, int n, float eps){
    if(mt_rms_norm_x86(out, x, w, n, eps) == 0) return;
    if(mt_neon_rms_norm(out, x, w, n, eps) == 0) return;

    float s0=0.f, s1=0.f, s2=0.f, s3=0.f;
    int i = 0;
    for(; i + 4 <= n; i += 4){
        s0 += x[i]*x[i];   s1 += x[i+1]*x[i+1];
        s2 += x[i+2]*x[i+2]; s3 += x[i+3]*x[i+3];
    }
    for(; i < n; i++) s0 += x[i]*x[i];
    float ss = (s0+s1) + (s2+s3);
    float rms = sqrtf(ss/(float)n + eps);
    float inv = 1.0f/rms;
    for(i=0;i<n;i++) out[i] = x[i]*inv*w[i];
}

#define MT_ROPE_MAX_HALF 256
static float g_rope_cs[MT_ROPE_MAX_HALF], g_rope_sn[MT_ROPE_MAX_HALF];
static int   g_rope_half_cache = -1;
static float g_rope_theta_cache = -1.0f;

static void mt_rope_prep(int half, int rotary_dim, float rope_theta){
    if(half > MT_ROPE_MAX_HALF) half = MT_ROPE_MAX_HALF;
    if(half == g_rope_half_cache && rope_theta == g_rope_theta_cache) return;
    double theta = (double)rope_theta;
    for(int i = 0; i < half; i++){
        double freq = 1.0 / pow(theta, (double)(2*i) / (double)rotary_dim);
        g_rope_cs[i] = (float)freq;
        g_rope_sn[i] = 0.f;
    }
    g_rope_half_cache = half;
    g_rope_theta_cache = rope_theta;
}

void mt_ref_rope_impl(float *q, float *k, int n_heads, int n_kv_heads,
                      int head_dim, int pos, float rope_theta, int rope_type,
                      float partial_rotary_factor){
    if(partial_rotary_factor <= 0.0f) partial_rotary_factor = 1.0f;
    if(partial_rotary_factor > 1.0f) partial_rotary_factor = 1.0f;
    int rotary_dim = (int)(head_dim * partial_rotary_factor);
    if(rotary_dim % 2) rotary_dim -= 1;
    int half = rotary_dim / 2;
    if(half <= 0) return;

    mt_rope_prep(half, rotary_dim, rope_theta);
    int hh = half > MT_ROPE_MAX_HALF ? MT_ROPE_MAX_HALF : half;

    float cs[MT_ROPE_MAX_HALF], sn[MT_ROPE_MAX_HALF];
    for(int i = 0; i < hh; i++){
        float ang = (float)pos * g_rope_cs[i];
        sincosf(ang, &sn[i], &cs[i]);
    }

    for(int h = 0; h < n_heads; h++){
        float *p = q + (size_t)h * head_dim;
        if(rope_type == 1){
            for(int i = 0; i < hh; i++){
                float x0 = p[i], x1 = p[i+half];
                p[i]      = x0*cs[i] - x1*sn[i];
                p[i+half] = x0*sn[i] + x1*cs[i];
            }
        } else {
            for(int i = 0; i < hh; i++){
                float x0 = p[2*i], x1 = p[2*i+1];
                p[2*i]   = x0*cs[i] - x1*sn[i];
                p[2*i+1] = x0*sn[i] + x1*cs[i];
            }
        }
    }
    for(int h = 0; h < n_kv_heads; h++){
        float *p = k + (size_t)h * head_dim;
        if(rope_type == 1){
            for(int i = 0; i < hh; i++){
                float x0 = p[i], x1 = p[i+half];
                p[i]      = x0*cs[i] - x1*sn[i];
                p[i+half] = x0*sn[i] + x1*cs[i];
            }
        } else {
            for(int i = 0; i < hh; i++){
                float x0 = p[2*i], x1 = p[2*i+1];
                p[2*i]   = x0*cs[i] - x1*sn[i];
                p[2*i+1] = x0*sn[i] + x1*cs[i];
            }
        }
    }

}

void mt_ref_rope(float *q, float *k, int n_heads, int n_kv_heads,
                 int head_dim, int pos, float rope_theta, int rope_type){
    if(rope_type == 1){
        mt_ref_rope_neox(q, k, n_heads, n_kv_heads, head_dim, pos, rope_theta);
        return;
    }

    int half = head_dim / 2;
    float *cs = malloc(half * sizeof(float));
    float *sn = malloc(half * sizeof(float));
    if(!cs || !sn){ free(cs); free(sn); return; }
    for(int i = 0; i < half; i++){
        double freq  = 1.0 / pow((double)rope_theta, (double)(2*i) / head_dim);
        double angle = (double)pos * freq;
        cs[i] = (float)cos(angle);
        sn[i] = (float)sin(angle);
    }
    for(int h = 0; h < n_heads; h++){
        float *p = q + (size_t)h * head_dim;
        for(int i = 0; i < half; i++){
            float x0 = p[2*i], x1 = p[2*i+1];
            p[2*i]   = x0*cs[i] - x1*sn[i];
            p[2*i+1] = x0*sn[i] + x1*cs[i];
        }
    }
    for(int h = 0; h < n_kv_heads; h++){
        float *p = k + (size_t)h * head_dim;
        for(int i = 0; i < half; i++){
            float x0 = p[2*i], x1 = p[2*i+1];
            p[2*i]   = x0*cs[i] - x1*sn[i];
            p[2*i+1] = x0*sn[i] + x1*cs[i];
        }
    }
    free(cs); free(sn);
}

void mt_ref_rope_neox(float *q, float *k,
                      int n_heads, int n_kv_heads, int head_dim,
                      int pos, float rope_theta){
    int half = head_dim/2;
    float *cs = malloc((size_t)half*sizeof(float));
    float *sn = malloc((size_t)half*sizeof(float));
    for(int i=0;i<half;i++){
        double freq = 1.0 / pow((double)rope_theta, (double)(2*i)/head_dim);
        double angle = (double)pos * freq;
        cs[i] = (float)cos(angle);
        sn[i] = (float)sin(angle);
    }
    for(int h=0;h<n_heads;h++){
        float *p = q + (size_t)h*head_dim;
        for(int i=0;i<half;i++){
            float x0 = p[i], x1 = p[i+half];
            p[i]      = x0*cs[i] - x1*sn[i];
            p[i+half] = x0*sn[i] + x1*cs[i];
        }
    }
    for(int h=0;h<n_kv_heads;h++){
        float *p = k + (size_t)h*head_dim;
        for(int i=0;i<half;i++){
            float x0 = p[i], x1 = p[i+half];
            p[i]      = x0*cs[i] - x1*sn[i];
            p[i+half] = x0*sn[i] + x1*cs[i];
        }
    }
    free(cs); free(sn);
}

void mt_ref_layernorm(float *out, const float *x, const float *w, const float *b,
                      int n, float eps){
    float s0=0,s1=0,s2=0,s3=0;
    int i=0;
    for(; i+3<n; i+=4){ s0+=x[i]; s1+=x[i+1]; s2+=x[i+2]; s3+=x[i+3]; }
    float mean = (s0+s1)+(s2+s3);
    for(; i<n; i++) mean += x[i];
    mean /= (float)n;
    s0=s1=s2=s3=0; i=0;
    for(; i+3<n; i+=4){
        float d0=x[i]-mean, d1=x[i+1]-mean, d2=x[i+2]-mean, d3=x[i+3]-mean;
        s0+=d0*d0; s1+=d1*d1; s2+=d2*d2; s3+=d3*d3;
    }
    float var = (s0+s1)+(s2+s3);
    for(; i<n; i++){ float d=x[i]-mean; var += d*d; }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + eps);
    if(w && b){ for(int j=0;j<n;j++) out[j] = (x[j]-mean)*inv*w[j] + b[j]; }
    else if(w){ for(int j=0;j<n;j++) out[j] = (x[j]-mean)*inv*w[j]; }
    else { for(int j=0;j<n;j++) out[j] = (x[j]-mean)*inv; }
}

void mt_ref_gelu(float *x, int n){
    const float k0 = 0.7978845608028654f;
    for(int i=0;i<n;i++){
        float v = x[i];
        float t = k0 * (v + 0.044715f * v*v*v);

        float s = 1.0f / (1.0f + expf(-2.0f*t));
        x[i] = 0.5f * v * (1.0f + (2.0f*s - 1.0f));
    }
}

void mt_ref_silu(float *x, int n){
    if(mt_silu_x86(x, n) == 0) return;
    if(mt_neon_silu(x, n) == 0) return;
    for(int i=0;i<n;i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

int mt_ref_silu_mul(float *a, const float *b, int n){
    if(mt_silu_mul_x86(a, b, n) == 0) return 0;
    if(mt_neon_silu_mul(a, b, n) == 0) return 0;
    for(int i=0;i<n;i++) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
    return 0;
}

static inline float mt_fast_exp(float x){
    if(x < -85.0f) return 0.0f;
    if(x >  85.0f) x = 85.0f;
    const float inv_ln2 = 1.4426950408889634f;
    float t = x * inv_ln2;
    int   n = (int)(t + (t >= 0 ? 0.5f : -0.5f));
    float r = x - (float)n * 0.6931471805599453f;
    float p = 1.0f + r*(1.0f + r*(0.5f + r*(0.16666667f + r*(0.041666667f + r*0.0083333333f))));
    union { float f; uint32_t u; } v;
    v.u = (uint32_t)(n + 127) << 23;
    return p * v.f;
}

void mt_ref_softmax(float *x, int n){
    if(n<=0) return;
    if(mt_softmax_x86(x, n) == 0) return;
    if(mt_neon_softmax(x, n) == 0) return;

    float m0=x[0],m1=x[0],m2=x[0],m3=x[0];
    int i=0;
    for(; i+3<n; i+=4){
        if(x[i]  >m0) m0=x[i];
        if(x[i+1]>m1) m1=x[i+1];
        if(x[i+2]>m2) m2=x[i+2];
        if(x[i+3]>m3) m3=x[i+3];
    }
    for(; i<n; i++) if(x[i]>m0) m0=x[i];
    float mx = m0;
    if(m1>mx){ mx=m1; } if(m2>mx){ mx=m2; } if(m3>mx){ mx=m3; }

    float s0=0,s1=0,s2=0,s3=0;
    i=0;
    for(; i+3<n; i+=4){
        x[i]   = mt_fast_exp(x[i]  -mx); s0 += x[i];
        x[i+1] = mt_fast_exp(x[i+1]-mx); s1 += x[i+1];
        x[i+2] = mt_fast_exp(x[i+2]-mx); s2 += x[i+2];
        x[i+3] = mt_fast_exp(x[i+3]-mx); s3 += x[i+3];
    }
    for(; i<n; i++){ x[i] = mt_fast_exp(x[i]-mx); s0 += x[i]; }
    float sum = (s0+s1)+(s2+s3);
    if(sum <= 0.0f) return;
    float inv = 1.0f / sum;
    for(int k=0;k<n;k++) x[k] *= inv;
}

typedef struct {
    const void       *W;
    unsigned          type;
    const float      *x;
    float            *y;
    int               row_start, row_end;
    int               cols;
    int               blck, tsz;
    int               quantized;
    const block_q8_K *a_k;
    const block_q8_0 *a_0;

    void            (*gfn)(void *ctx, int tid, int begin, int end);
    void             *gctx;
    int               gbegin, gend;
    int               row_step;
    int               row_stride;

    const int8_t     *q5r_qs;
    const uint16_t   *q5r_d;
    const float      *q5r_ad;
    const uint8_t    *q5r4;
    int               q4r4;
    size_t            q5r4_group;
    int               total_rows;
} mt_mv_task;
float vec_dot_dispatch(const uint8_t *row, unsigned type,
                       const block_q8_K *a_k, const block_q8_0 *a_0,
                       int nblk);

static void *mt_mv_worker(void *p){
    mt_mv_task *t = p;
    if(t->gfn){ t->gfn(t->gctx, 0, t->gbegin, t->gend); return NULL; }
    if(t->q5r4){
        const int qnblk = t->cols / 32;
        for(int g = t->row_start; g < t->row_end; g++){
            float o[4];
            if(t->q4r4 == 1)
                mt_dot_q4r4_q8_0(t->q5r4 + (size_t)g * t->q5r4_group, t->a_0, t->q5r_ad, qnblk, o);
            else if(t->q4r4 == 2)
                mt_dot_q5n4_q8_0(t->q5r4 + (size_t)g * t->q5r4_group, t->a_0, t->q5r_ad, qnblk, o);
            else
                mt_dot_q5r4_q8_0(t->q5r4 + (size_t)g * t->q5r4_group, t->a_0, t->q5r_ad, qnblk, o);
            for(int k = 0; k < 4; k++){
                int r = g * 4 + k;
                if(r < t->total_rows) t->y[r] = o[k];
            }
        }
        return NULL;
    }
    if(t->q5r_qs){
        const int qnblk = t->cols / 32;
        for(int r = t->row_start; r < t->row_end; r++){
            t->y[r] = mt_dot_q5r_q8_0(t->q5r_qs + (size_t)r * (size_t)qnblk * 32,
                                      t->q5r_d  + (size_t)r * (size_t)qnblk,
                                      t->a_0, t->q5r_ad, qnblk);
        }
        return NULL;
    }
    if(t->a_k || t->a_0){

        int nblk = t->cols / t->blck;
        int st = t->row_step > 0 ? t->row_step : 1;
        int rstride = t->row_stride > 0 ? t->row_stride : nblk * t->tsz;
        const uint8_t *Wb = t->W;
        if(st == 1 && t->a_k && t->type == MT_DX4K_TYPE){
            for(int r = t->row_start; r < t->row_end; r++){
                const uint8_t *row = Wb + (size_t)r * rstride;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
                t->y[r] = mt_vec_dot_q4_K_q8_K((const block_q4_K *)row, t->a_k, nblk);
#else
                t->y[r] = mt_vec_dot_q4_K_q8_K_avx2((const block_q4_K *)row, t->a_k, nblk);
#endif
            }
            return NULL;
        }
#if defined(__x86_64__) || defined(__i386__)
        if(st == 1 && t->a_k && t->type == MT_DX4L_TYPE){
            for(int r = t->row_start; r < t->row_end; r++){
                const uint8_t *row = Wb + (size_t)r * rstride;
                t->y[r] = mt_vec_dot_q4kl_q8_K((const block_q4kl *)row, t->a_k, nblk);
            }
            return NULL;
        }
#endif
        if(st == 1 && t->a_k && mt_dx_is(t->type)){
            int r = t->row_start;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
            for(; r + 3 < t->row_end; r += 4){
                const uint8_t *row0 = Wb + (size_t)r * rstride;
                float o4[4];
                if(mt_dx_dot4(t->type, row0, row0 + rstride, row0 + 2 * rstride,
                              row0 + 3 * rstride, t->a_k, nblk, o4) == 0){
                    t->y[r] = o4[0]; t->y[r+1] = o4[1];
                    t->y[r+2] = o4[2]; t->y[r+3] = o4[3];
                } else {
                    for(int k = 0; k < 4; k++)
                        t->y[r+k] = vec_dot_dispatch(Wb + (size_t)(r+k) * rstride,
                                                     t->type, t->a_k, t->a_0, nblk);
                }
            }
#endif
            for(; r + 1 < t->row_end; r += 2){
                const uint8_t *row0 = Wb + (size_t)r * rstride;
                const uint8_t *row1 = row0 + rstride;
                float o0, o1;
                if(mt_dx_dot2(t->type, row0, row1, t->a_k, nblk, &o0, &o1) == 0){
                    t->y[r] = o0; t->y[r+1] = o1;
                } else {
                    t->y[r] = vec_dot_dispatch(row0, t->type, t->a_k, t->a_0, nblk);
                    t->y[r+1] = vec_dot_dispatch(row1, t->type, t->a_k, t->a_0, nblk);
                }
            }
            for(; r < t->row_end; r++)
                t->y[r] = vec_dot_dispatch(Wb + (size_t)r * rstride,
                                           t->type, t->a_k, t->a_0, nblk);
            return NULL;
        }
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

        static int row_mode = -1;
        if(row_mode < 0){
            row_mode = 0;
            if(getenv("MT_ROW2")) row_mode = 2;
            else if(getenv("MT_ROW4")) row_mode = 4;
        }
        if(st == 1 && row_mode && t->a_k && t->type == MT_GGML_TYPE_Q3_K){
            int r = t->row_start;
            if(row_mode == 4){
                for(; r + 3 < t->row_end; r += 4){
                    const uint8_t *row0 = Wb + (size_t)r * rstride;
                    const uint8_t *row1 = row0 + (size_t)rstride;
                    const uint8_t *row2 = row1 + (size_t)rstride;
                    const uint8_t *row3 = row2 + (size_t)rstride;
                    float a0, a1, a2, a3;
                    mt_vec_dot_q3_K_q8_K_4row_neon((const block_q3_K*)row0,
                                                   (const block_q3_K*)row1,
                                                   (const block_q3_K*)row2,
                                                   (const block_q3_K*)row3,
                                                   t->a_k, nblk, &a0, &a1, &a2, &a3);
                    t->y[r] = a0; t->y[r+1] = a1; t->y[r+2] = a2; t->y[r+3] = a3;
                }
            }
            for(; r + 1 < t->row_end; r += 2){
                const uint8_t *row0 = Wb + (size_t)r * rstride;
                const uint8_t *row1 = row0 + (size_t)rstride;
                float o0, o1;
                mt_vec_dot_q3_K_q8_K_2row_neon((const block_q3_K*)row0,
                                              (const block_q3_K*)row1,
                                              t->a_k, nblk, &o0, &o1);
                t->y[r] = o0; t->y[r+1] = o1;
            }
            for(; r < t->row_end; r++)
                t->y[r] = vec_dot_dispatch(Wb + (size_t)r * rstride,
                                           t->type, t->a_k, t->a_0, nblk);
            return NULL;
        }
#endif
        for(int r=t->row_start; r<t->row_end; r+=st){
            const uint8_t *row = Wb + (size_t)r * rstride;
            if (r + 2 < t->row_end) __builtin_prefetch(row + 2*rstride, 0, 3);
            t->y[r] = vec_dot_dispatch(row, t->type, t->a_k, t->a_0, nblk);
        }
    } else if(t->quantized){
        int nblk = t->cols / t->blck;
        int st = t->row_step > 0 ? t->row_step : 1;
        const uint8_t *Wb = t->W;
        float buf[256];
        for(int r=t->row_start; r<t->row_end; r+=st){

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const uint8_t *row = Wb + (size_t)r * nblk * t->tsz;
            for(int b=0; b<nblk; b++){
                mt_dequantize_row(t->type, row + (size_t)b*t->tsz, buf, t->blck);
                const float *xp = t->x + (size_t)b*t->blck;
                int j = 0;
                for(; j + 3 < t->blck; j += 4){
                    a0 += buf[j+0]*xp[j+0];
                    a1 += buf[j+1]*xp[j+1];
                    a2 += buf[j+2]*xp[j+2];
                    a3 += buf[j+3]*xp[j+3];
                }
                for(; j < t->blck; j++) a0 += buf[j]*xp[j];
            }
            t->y[r] = (a0 + a1) + (a2 + a3);
        }
    } else {
        const float *W = t->W;
        int st = t->row_step > 0 ? t->row_step : 1;
        for(int r=t->row_start; r<t->row_end; r+=st){
            const float *row = W + (size_t)r*t->cols;
            double s = 0;
            for(int c=0; c<t->cols; c++) s += (double)row[c]*(double)t->x[c];
            t->y[r] = (float)s;
        }
    }
    return NULL;
}

#define MT_MAX_WORKERS 8
typedef struct { int tid; } mt_worker_arg;

static pthread_t       g_workers[MT_MAX_WORKERS];
static mt_worker_arg   g_wargs[MT_MAX_WORKERS];

static int g_nbig_workers = 0;
static int             g_nworkers = 0;

static int             g_spin_max = 200000;
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_pool_done __attribute__((unused)) = PTHREAD_COND_INITIALIZER;
static int             g_pool_epoch = 0;
static int             g_pool_done_count __attribute__((unused)) = 0;
static int             g_pool_shutdown = 0;
static mt_mv_task      g_slots[2][MT_MAX_WORKERS];
static int             g_slot_buf = 0;
static volatile int    g_pool_ack __attribute__((unused)) = 0;
static volatile int    g_wepoch[MT_MAX_WORKERS];
static int             g_last_epoch = 0;
static int             g_nslots = 0;
static int             g_pool_ready = 0;
static int             g_pool_parked = 0;   /* 已停在 g_pool_go 上的 worker 数 */
static pthread_cond_t  g_pool_ready_cv = PTHREAD_COND_INITIALIZER;

static char g_bind_info[80] = "";

const char *mt_ref_bind_info(void){ return g_bind_info[0] ? g_bind_info : "unbound"; }

static int       g_big_n = 0;
static cpu_set_t g_big_set;

static void mt_detect_big(void){
    if(g_big_n > 0) return;
    if(getenv("MT_NO_BIGBIND")) return;
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if(ncpu < 3 || ncpu > CPU_SETSIZE) return;
    long *cap = (long*)calloc((size_t)ncpu, sizeof(long));
    if(!cap) return;
    int have = 0;
    for(int i = 0; i < ncpu; i++){
        char p[128];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        FILE *fp = fopen(p, "r");
        long v = 0;
        if(fp){
            if(fscanf(fp, "%ld", &v) != 1) v = 0;
            fclose(fp);
        }
        cap[i] = v;
        if(v > 0) have++;
    }
    if(have == ncpu){
        long mx = 0;
        for(int i = 0; i < ncpu; i++) if(cap[i] > mx) mx = cap[i];
        int n = 0;
        CPU_ZERO(&g_big_set);
        for(int i = 0; i < ncpu; i++){
            if(cap[i] * 100 >= mx * 85){ CPU_SET(i, &g_big_set); n++; }
        }
        if(n >= 2 && n < ncpu) g_big_n = n;
    }
    if(g_big_n == 0){
        int *part = (int*)calloc((size_t)ncpu, sizeof(int));
        FILE *fp = fopen("/proc/cpuinfo", "r");
        if(part && fp){
            char line[256];
            int cur = -1;
            while(fgets(line, sizeof line, fp)){
                if(strncmp(line, "processor", 9) == 0){
                    char *c = strchr(line, ':');
                    cur = c ? atoi(c + 1) : -1;
                    if(cur >= 0 && cur < ncpu) part[cur] = 0;
                } else if(strncmp(line, "CPU part", 8) == 0 && cur >= 0 && cur < ncpu){
                    char *c = strchr(line, ':');
                    part[cur] = c ? (int)strtol(c + 1, NULL, 16) : 0;
                }
            }
            fclose(fp);
            int n = 0;
            CPU_ZERO(&g_big_set);
            for(int i = 0; i < ncpu; i++){
                switch(part[i]){
                    case 0xd07: case 0xd08: case 0xd09: case 0xd0a: case 0xd0b:
                    case 0xd0c: case 0xd0d: case 0xd41: case 0xd44: case 0xd48:
                    case 0xd4d: case 0xd4e: case 0xd82: case 0xd85:
                        CPU_SET(i, &g_big_set); n++; break;
                    default: break;
                }
            }
            if(n >= 2 && n < ncpu) g_big_n = n;
        } else if(fp) fclose(fp);
        free(part);
    }
    free(cap);
#endif
}

static void mt_bind_big(void){
    mt_detect_big();
    if(g_big_n <= 0) return;
#if defined(__linux__)
    sched_setaffinity(0, sizeof(cpu_set_t), &g_big_set);
#endif
}

static void mt_record_allowed_cpus(void){
#if defined(__linux__)
    FILE *fp = fopen("/proc/self/status", "r");
    if(!fp) return;
    char line[256];
    while(fgets(line, sizeof(line), fp)){
        if(strncmp(line, "Cpus_allowed_list:", 18) == 0){
            const char *v = line + 18;
            while(*v == ' ' || *v == '\t') v++;
            snprintf(g_bind_info, sizeof(g_bind_info), "%.40s", v);
            char *nl = strchr(g_bind_info, '\n');
            if(nl) *nl = 0;
            break;
        }
    }
    fclose(fp);
#endif
}

static void mt_bind_core(int is_big, int idx){
#if defined(__linux__)
    /* Opt-in only (MT_BIND / MT_BIND_MAIN): pin worker `idx` to one CPU.
       Big cores are assumed to be the upper half of the CPU list. */
    if(getenv("MT_NO_BIND")) return;
    int bind_workers = getenv("MT_BIND") != NULL;
    int bind_main    = getenv("MT_BIND_MAIN") != NULL;
    if(idx >= 0){ if(!bind_workers) return; }
    else         { if(!bind_main) return; }

    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if(ncpu < 2) return;
    /* main -> cpu 0, worker i -> cpu 1+(i mod (ncpu-1)); keeps the two hot
       threads on distinct cores even on a 2-core cgroup quota. */
    (void)is_big;
    int cpu = (idx < 0) ? 0 : (1 + (idx % (ncpu - 1)));
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    syscall(SYS_sched_setaffinity, 0, sizeof(cpu_set_t), &s);
#endif
}
static __attribute__((unused)) void mt_bind_self_big_core(void){ mt_bind_core(1, -1); }

static void *mt_worker_loop(void *p){
    mt_worker_arg *wa = (mt_worker_arg*)p;
    int tid = wa->tid;
    mt_bind_core(tid < g_nbig_workers, tid);

    pthread_mutex_lock(&g_pool_mu);
    int local_epoch = g_pool_epoch;
    g_pool_ready++;
    pthread_cond_signal(&g_pool_ready_cv);
    pthread_mutex_unlock(&g_pool_mu);
    while(1){
        int spins = 0, e;
        for(;;){
            e = __atomic_load_n(&g_pool_epoch, __ATOMIC_ACQUIRE);
            if(e != local_epoch) break;
            if(__atomic_load_n(&g_pool_shutdown, __ATOMIC_RELAXED)){ return NULL; }
            if(++spins < 40000000){
#if defined(__x86_64__) || defined(__i386__)
                __asm__ __volatile__("pause" ::: "memory");
#endif
                continue;
            }
            pthread_mutex_lock(&g_pool_mu);
            g_pool_parked++;
            while(local_epoch == g_pool_epoch && !g_pool_shutdown)
                pthread_cond_wait(&g_pool_go, &g_pool_mu);
            g_pool_parked--;
            int sd = g_pool_shutdown;
            spins = 0;
            pthread_mutex_unlock(&g_pool_mu);
            if(sd) return NULL;
        }
        local_epoch = e;
        int buf = (e - 1) & 1;
        int ns = g_nslots;
        if(tid < ns){
            mt_mv_task task = g_slots[buf][tid];
            mt_mv_worker(&task);
        }

        __atomic_store_n(&g_wepoch[tid], local_epoch, __ATOMIC_RELEASE);
    }
}

static int mt_cpu_online(int cpu){
    char p[64];
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/online", cpu);
    FILE *f = fopen(p, "r");
    if(!f) return 1;
    int v = 1;
    if(fscanf(f, "%d", &v) != 1) v = 1;
    fclose(f);
    return v;
}

void mt_ref_set_log_cb(void (*cb)(const char *)){ mt_log_set_hook(cb); }
static void mt_logline(const char *s){ mt_log_emit("%s", s); }

static int mt_cpu_cap(void);

static void mt_pool_init(int n){
    static int s_setup_n = -1;
    if(n > MT_MAX_WORKERS) n = MT_MAX_WORKERS;
    if(n < 1) n = 1;
    if(n == s_setup_n) return;
    s_setup_n = n;

    mt_bind_big();
    mt_record_allowed_cpus();
    if(getenv("MT_NO_CPUCAP") == NULL){
        int c = mt_cpu_cap();
        if(c > 0 && n > c) n = c;
    }
    if(g_big_n > 0 && n > g_big_n) n = g_big_n;

    int want_workers = n - 1;
    if(want_workers <= g_nworkers) return;

    int online = 0, ninfo = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if(ninfo > 16) ninfo = 16;
    for(int c = 0; c < ninfo; c++) online += mt_cpu_online(c);
    if(g_mt_verbose){ char _b[128];
      snprintf(_b, sizeof _b, MTC_DIM "[pool] want=%d online_cores=%d subscribe=%.1fx" MTC_RST "\n",
               n, online, online > 0 ? (double)n / online : 0.0);
      mt_logline(_b); }

    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    (void)ncpu;

    g_spin_max = (n > ncpu) ? 0 : 200000;
    g_nbig_workers = want_workers;
    if(g_nbig_workers > want_workers) g_nbig_workers = want_workers;

    if(getenv("MT_POOL_LOG")) fprintf(stderr, "[pool] n=%d want=%d cur=%d online=%d\n", n, want_workers, g_nworkers, online);
    int created = g_nworkers;
    for(int i = created; i < want_workers; i++){
        g_wargs[i].tid = i;
        if(pthread_create(&g_workers[i], NULL, mt_worker_loop, &g_wargs[i]) != 0){
            g_nworkers = i; break;
        }
        __atomic_store_n(&g_wepoch[i], g_last_epoch, __ATOMIC_RELEASE);
        g_nworkers = i + 1;
    }

    if(g_nworkers > 0){
        pthread_mutex_lock(&g_pool_mu);
        while(g_pool_ready < g_nworkers)
            pthread_cond_wait(&g_pool_ready_cv, &g_pool_mu);
        pthread_mutex_unlock(&g_pool_mu);
    }

    mt_record_allowed_cpus();
    if(g_mt_verbose){ char _b[160];
      snprintf(_b, sizeof _b, MTC_DIM "[pool] workers=%d + main=%d, bind=%s" MTC_RST "\n",
               g_nworkers, g_nworkers + 1, g_bind_info[0] ? g_bind_info : "?");
      mt_logline(_b); }

}

static void mt_split_rows(int rows, int nt, int *cnt){
    if(nt <= 0) return;
    const double WB = 1.0, WL = 1.0;
    int nb = 0;
    for(int i = 0; i < nt; i++) if(i == nt-1 || i < g_nbig_workers) nb++;
    if(nb == 0 || nb == nt){
        int per = rows/nt, rem = rows%nt;
        for(int i = 0; i < nt; i++) cnt[i] = per + (i < rem ? 1 : 0);
        return;
    }
    double tot = (double)nb*WB + (double)(nt-nb)*WL;
    int done = 0;
    for(int i = 0; i < nt; i++){
        int big = (i == nt-1 || i < g_nbig_workers);
        int c = (int)((double)rows * (big ? WB : WL) / tot);
        if(c < 1) c = 1;
        cnt[i] = c; done += c;
    }
    int diff = rows - done;
    if(diff > 0){ for(int i = 0; i < nt && diff > 0; i++){ cnt[i]++; diff--; } }
    else if(diff < 0){
        for(int i = nt-1; i >= 0 && diff < 0; i--){ if(cnt[i] > 1){ cnt[i]--; diff++; } }
    }
}

static int mt_round_done(int nw, int ep){
    for(int i = 0; i < nw; i++)
        if(__atomic_load_n(&g_wepoch[i], __ATOMIC_ACQUIRE) < ep) return 0;
    return 1;
}

static void mt_wait_round(int nw, int ep){
    for(int spins = 0; !mt_round_done(nw, ep); spins++){
        if(__atomic_load_n(&g_pool_shutdown, __ATOMIC_RELAXED)) return;
        if(spins < g_spin_max){
#if defined(__x86_64__) || defined(__i386__)
            __asm__ __volatile__("pause" ::: "memory");
#endif
            continue;
        }
        struct timespec ts;
        ts.tv_sec = 0; ts.tv_nsec = 50000;
        nanosleep(&ts, NULL);
    }
}

static void mt_pool_run(mt_mv_task *tasks, int n){
    if(n < 1) return;
    if(n == 1){ mt_mv_worker(&tasks[0]); return; }
    int total = g_nworkers + 1;
    if(n > total) n = total;
    int nworkers_used = n - 1;

    mt_wait_round(g_nworkers, g_last_epoch);

    int buf = g_slot_buf;
    memcpy(g_slots[buf], tasks + 1, (size_t)nworkers_used * sizeof(mt_mv_task));
    g_nslots = nworkers_used;
    g_slot_buf = buf ^ 1;
    int ep = g_last_epoch + 1;
    g_last_epoch = ep;
    __atomic_store_n(&g_pool_epoch, ep, __ATOMIC_RELEASE);
    /* 空闲超时的 worker 停在条件变量上，epoch 变化不会把它们叫醒：有 park 才广播 */
    if(__atomic_load_n(&g_pool_parked, __ATOMIC_RELAXED) > 0){
        pthread_mutex_lock(&g_pool_mu);
        pthread_cond_broadcast(&g_pool_go);
        pthread_mutex_unlock(&g_pool_mu);
    }

    mt_mv_worker(&tasks[0]);
    mt_wait_round(nworkers_used, ep);
}

static int g_want_threads = 4;

void mt_ref_parallel(void (*fn)(void *ctx, int tid, int begin, int end),
                     void *ctx, int n_items){
    if(!fn || n_items <= 0) return;
    mt_pool_init(g_want_threads);
    int total = g_nworkers + 1;
    if(total > n_items) total = n_items;
    if(total <= 1){ fn(ctx, 0, 0, n_items); return; }

    int per = n_items / total, rem = n_items % total;
    int cnts[MT_MAX_WORKERS + 1];
    for(int i = 0; i < total; i++) cnts[i] = per + (i < rem ? 1 : 0);

    mt_mv_task tasks[MT_MAX_WORKERS + 1];
    int b = 0;
    for(int i = 0; i < total; i++){
        memset(&tasks[i], 0, sizeof(tasks[i]));
        tasks[i].gfn = fn; tasks[i].gctx = ctx;
        tasks[i].gbegin = b; tasks[i].gend = b + cnts[i];
        b += cnts[i];
    }
    mt_pool_run(tasks, total);
}

static int mt_cpu_cap(void){
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if(v >= 0) return v;
    int cap = 0;
#if defined(__linux__)
    {
        cpu_set_t s;
        if(sched_getaffinity(0, sizeof(s), &s) == 0){
            int c = CPU_COUNT(&s);
            if(c > 0) cap = c;
        }
    }
    {
        long quota = -1, period = -1;
        FILE *fp = fopen("/sys/fs/cgroup/cpu.max", "r");
        if(fp){
            char q[32] = {0};
            long p = 0;
            if(fscanf(fp, "%31s %ld", q, &p) == 2){
                if(strcmp(q, "max") != 0){ quota = atol(q); period = p; }
            }
            fclose(fp);
        } else {
            fp = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
            if(fp){
                if(fscanf(fp, "%ld", &quota) != 1) quota = -1;
                fclose(fp);
                fp = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
                if(fp){
                    if(fscanf(fp, "%ld", &period) != 1) period = -1;
                    fclose(fp);
                }
            }
        }
        if(quota > 0 && period > 0){
            int q = (int)(quota / period);
            if(q < 1) q = 1;
            if(cap == 0 || q < cap) cap = q;
        }
    }
#endif
    __atomic_store_n(&cached, cap, __ATOMIC_RELAXED);
    return cap;
}

void mt_ref_set_threads(int n){
    if(n < 1) n = 1;
    if(n > MT_MAX_WORKERS) n = MT_MAX_WORKERS;
    if(getenv("MT_NO_CPUCAP") == NULL){
        int cap = mt_cpu_cap();
        if(cap > 0 && n > cap){
            fprintf(stderr, "[threads] %d -> %d (cgroup cpuset/quota)\n", n, cap);
            n = cap;
        }
    }
    mt_detect_big();
    if(g_big_n > 0 && n > g_big_n){
        static int once = 0;
        if(!once){ once = 1; fprintf(stderr, "[threads] %d -> %d (big.LITTLE: %d fast cores)\n", n, g_big_n, g_big_n); }
        n = g_big_n;
    }
    g_want_threads = n;
    { long nc = sysconf(_SC_NPROCESSORS_ONLN); g_spin_max = (n > nc) ? 0 : 200000; }
}
int mt_ref_get_threads(void){ return g_want_threads; }

static __attribute__((unused)) int mt_matvec_par_quant(const void *W, unsigned type,
                               const float *x, float *y, int rows, int cols){
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck<=0 || tsz<=0 || cols%blck!=0) return -1;
    struct timespec _q0; clock_gettime(CLOCK_MONOTONIC, &_q0);
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;
    if(nt == 1){
        mt_mv_task tk1 = {W,type,x,y,0,rows,cols,blck,tsz,1,NULL,NULL,NULL,NULL,0,0,0,0,0,0,0,0,0,0,0};
        mt_mv_worker(&tk1);
        return 0;
    }
    mt_mv_task tk[MT_MAX_WORKERS];
    int cnts_[MT_MAX_WORKERS];
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
    for(int i=0;i<nt;i++){
        int cnt = cnts_[i];
        tk[i].W=W; tk[i].type=type; tk[i].x=x; tk[i].y=y;
        tk[i].row_start=start; tk[i].row_end=start+cnt;
        tk[i].cols=cols; tk[i].blck=blck; tk[i].tsz=tsz; tk[i].quantized=1;
        tk[i].a_k = NULL; tk[i].a_0 = NULL;
        start += cnt;
    }
    mt_pool_run(tk, nt);
    return 0;
}

static int mt_matvec_par_f32(const float *W, const float *x, float *y, int rows, int cols){
    struct timespec _q0; clock_gettime(CLOCK_MONOTONIC, &_q0);
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;
    if(nt == 1){
        mt_mv_task tk1 = {W,0,x,y,0,rows,cols,1,4,0,NULL,NULL,NULL,NULL,0,0,0,0,0,0,0,0,0,0,0};
        mt_mv_worker(&tk1);
        return 0;
    }
    mt_mv_task tk[MT_MAX_WORKERS];
    int cnts_[MT_MAX_WORKERS];
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
    for(int i=0;i<nt;i++){
        int cnt = cnts_[i];
        tk[i].W=W; tk[i].type=0; tk[i].x=x; tk[i].y=y;
        tk[i].row_start=start; tk[i].row_end=start+cnt;
        tk[i].cols=cols; tk[i].blck=1; tk[i].tsz=4; tk[i].quantized=0;
        tk[i].a_k = NULL; tk[i].a_0 = NULL;
        start += cnt;
    }
    mt_pool_run(tk, nt);
    return 0;
}

void mt_ref_matvec(const float *W, const float *x, float *y, int rows, int cols){
    mt_matvec_par_f32(W, x, y, rows, cols);
}

typedef struct {
    const float *Q, *K, *V;
    float *out;
    int h0, h1;
    int n_kv_heads, head_dim, n_kv, group;
    float scale;
    int *err;
} mt_attn_slice;


#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static void mt_attn_avx2_acc(const float *V, int n_kv_heads, int kvh, int hd,
                             int n_kv, const float *scores, float *o){
    int d0 = 0;
    for(; d0 + 63 < hd; d0 += 64){
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        __m256 c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps();
        __m256 c6 = _mm256_setzero_ps(), c7 = _mm256_setzero_ps();
        for(int i = 0; i < n_kv; i++){
            const float *vv = V + ((size_t)i * n_kv_heads + kvh) * hd + d0;
            __m256 a = _mm256_set1_ps(scores[i]);
            c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv +  0), c0);
            c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv +  8), c1);
            c2 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 16), c2);
            c3 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 24), c3);
            c4 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 32), c4);
            c5 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 40), c5);
            c6 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 48), c6);
            c7 = _mm256_fmadd_ps(a, _mm256_loadu_ps(vv + 56), c7);
        }
        _mm256_storeu_ps(o + d0 +  0, c0);
        _mm256_storeu_ps(o + d0 +  8, c1);
        _mm256_storeu_ps(o + d0 + 16, c2);
        _mm256_storeu_ps(o + d0 + 24, c3);
        _mm256_storeu_ps(o + d0 + 32, c4);
        _mm256_storeu_ps(o + d0 + 40, c5);
        _mm256_storeu_ps(o + d0 + 48, c6);
        _mm256_storeu_ps(o + d0 + 56, c7);
    }
    for(; d0 + 7 < hd; d0 += 8){
        __m256 c0 = _mm256_setzero_ps();
        for(int i = 0; i < n_kv; i++){
            const float *vv = V + ((size_t)i * n_kv_heads + kvh) * hd + d0;
            c0 = _mm256_fmadd_ps(_mm256_set1_ps(scores[i]), _mm256_loadu_ps(vv), c0);
        }
        _mm256_storeu_ps(o + d0, c0);
    }
    for(; d0 < hd; d0++){
        float s = 0.f;
        for(int i = 0; i < n_kv; i++)
            s += scores[i] * V[((size_t)i * n_kv_heads + kvh) * hd + d0];
        o[d0] = s;
    }
}
#endif

static void mt_attn_run_slice(const mt_attn_slice *j){
    const int hd = j->head_dim;
    static __thread float *scores = NULL;
    static __thread int scores_cap = 0;
    if(j->n_kv > scores_cap){
        float *p2 = (float*)realloc(scores, (size_t)j->n_kv * sizeof(float));
        if(!p2){ if(j->err) *j->err = 1; return; }
        scores = p2; scores_cap = j->n_kv;
    }
    for(int h = j->h0; h < j->h1; h++){
        int kvh = h / j->group;
        const float *q = j->Q + (size_t)h*hd;
        for(int i = 0; i < j->n_kv; i++){
            const float *kk = j->K + ((size_t)i*j->n_kv_heads + kvh)*hd;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(MT_ATTN_SCALAR)

            float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
            float32x4_t a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
            int d = 0;
            for(; d+15 < hd; d+=16){
                a0 = vmlaq_f32(a0, vld1q_f32(q+d),      vld1q_f32(kk+d));
                a1 = vmlaq_f32(a1, vld1q_f32(q+d+4),    vld1q_f32(kk+d+4));
                a2 = vmlaq_f32(a2, vld1q_f32(q+d+8),    vld1q_f32(kk+d+8));
                a3 = vmlaq_f32(a3, vld1q_f32(q+d+12),   vld1q_f32(kk+d+12));
            }
            float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1), vaddq_f32(a2,a3)));
            for(; d+3 < hd; d+=4)
                s += vaddvq_f32(vmulq_f32(vld1q_f32(q+d), vld1q_f32(kk+d)));
            for(; d < hd; d++) s += q[d]*kk[d];
#else
            float s;
            if(mt_x86_avx2()) s = mt_dotf_avx2(q, kk, hd);
            else {
            float s0=0,s1=0,s2=0,s3=0;
            int d=0;
            for(; d+3 < hd; d+=4){
                s0 += q[d]*kk[d];   s1 += q[d+1]*kk[d+1];
                s2 += q[d+2]*kk[d+2]; s3 += q[d+3]*kk[d+3];
            }
            s = (s0+s1)+(s2+s3);
            for(; d < hd; d++) s += q[d]*kk[d];
            }
#endif
            scores[i] = s * j->scale;
        }
        mt_ref_softmax(scores, j->n_kv);
        float *o = j->out + (size_t)h*hd;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(MT_ATTN_SCALAR)

        /* the <32-wide tail accumulates in place, so o must start at zero */
        for(int d = 0; d < hd; d++) o[d] = 0;

        for(int d0 = 0; d0 < hd; d0 += 32){
            int dn = hd - d0; if(dn > 32) dn = 32;
            float32x4_t c0=vdupq_n_f32(0.f), c1=vdupq_n_f32(0.f), c2=vdupq_n_f32(0.f), c3=vdupq_n_f32(0.f);
            float32x4_t c4=vdupq_n_f32(0.f), c5=vdupq_n_f32(0.f), c6=vdupq_n_f32(0.f), c7=vdupq_n_f32(0.f);
            for(int i=0; i < j->n_kv; i++){
                const float *vv = j->V + ((size_t)i*j->n_kv_heads + kvh)*hd + d0;
                const float a = scores[i];
                if(dn >= 32){
                    c0 = vaddq_f32(c0, vmulq_n_f32(vld1q_f32(vv+0),  a));
                    c1 = vaddq_f32(c1, vmulq_n_f32(vld1q_f32(vv+4),  a));
                    c2 = vaddq_f32(c2, vmulq_n_f32(vld1q_f32(vv+8),  a));
                    c3 = vaddq_f32(c3, vmulq_n_f32(vld1q_f32(vv+12), a));
                    c4 = vaddq_f32(c4, vmulq_n_f32(vld1q_f32(vv+16), a));
                    c5 = vaddq_f32(c5, vmulq_n_f32(vld1q_f32(vv+20), a));
                    c6 = vaddq_f32(c6, vmulq_n_f32(vld1q_f32(vv+24), a));
                    c7 = vaddq_f32(c7, vmulq_n_f32(vld1q_f32(vv+28), a));
                } else {
                    float *od = o + d0;
                    for(int t=0; t<dn; t++) od[t] += a*vv[t];
                }
            }
            if(dn >= 32){
                vst1q_f32(o+d0+0,  c0); vst1q_f32(o+d0+4,  c1);
                vst1q_f32(o+d0+8,  c2); vst1q_f32(o+d0+12, c3);
                vst1q_f32(o+d0+16, c4); vst1q_f32(o+d0+20, c5);
                vst1q_f32(o+d0+24, c6); vst1q_f32(o+d0+28, c7);
            }
        }
#else
        if(mt_x86_avx2()){
            mt_attn_avx2_acc(j->V, j->n_kv_heads, kvh, hd, j->n_kv, scores, o);
        } else {
        for(int d=0; d<hd; d++) o[d] = 0;
        for(int i=0; i < j->n_kv; i++){
            const float *vv = j->V + ((size_t)i*j->n_kv_heads + kvh)*hd;
            const float a = scores[i];
            int d=0;
            for(; d+3 < hd; d+=4){
                o[d]   += a*vv[d];   o[d+1] += a*vv[d+1];
                o[d+2] += a*vv[d+2]; o[d+3] += a*vv[d+3];
            }
            for(; d < hd; d++) o[d] += a*vv[d];
        }
        }
#endif
    }
}

typedef struct {
    const float *Q, *K, *V;
    float *out;
    int q_dim, n_heads, n_kv_heads, head_dim, group;
    int start_pos, n_tokens, nsplit;
    float scale;
    int *err;
    volatile int next;
} mt_attn_batch;

static void mt_attn_batch_worker(void *vc, int tid, int begin, int end){
    mt_attn_batch *b = (mt_attn_batch*)vc;
    (void)tid; (void)begin; (void)end;
    int ntask = b->n_tokens * b->nsplit;
    for(;;){
        int id = __atomic_fetch_add(&b->next, 1, __ATOMIC_RELAXED);
        if(id >= ntask) break;
        int t = id / b->nsplit;
        int sp = id - t * b->nsplit;
        int h0 = (int)((long long)b->n_heads * sp / b->nsplit);
        int h1 = (int)((long long)b->n_heads * (sp + 1) / b->nsplit);
        if(h0 >= h1) continue;
        mt_attn_slice j;
        j.Q = b->Q + (size_t)t * b->q_dim;
        j.K = b->K;
        j.V = b->V;
        j.out = b->out + (size_t)t * b->q_dim;
        j.h0 = h0;
        j.h1 = h1;
        j.n_kv_heads = b->n_kv_heads;
        j.head_dim = b->head_dim;
        j.n_kv = b->start_pos + t + 1;
        j.group = b->group;
        j.scale = b->scale;
        j.err = b->err;
        mt_attn_run_slice(&j);
    }
}

void mt_ref_attention_batch(const float *Q, const float *K, const float *V, float *out,
                            int n_tokens, int q_dim, int start_pos,
                            int n_heads, int n_kv_heads, int head_dim){
    double _t0 = _ms_now();
    if(n_tokens <= 0) return;
    if(!Q||!K||!V||!out||n_heads<=0||n_kv_heads<=0||head_dim<=0||n_heads%n_kv_heads!=0) return;
    mt_attn_batch b;
    b.Q = Q; b.K = K; b.V = V; b.out = out;
    b.q_dim = q_dim; b.n_heads = n_heads; b.n_kv_heads = n_kv_heads;
    b.head_dim = head_dim; b.group = n_heads / n_kv_heads;
    b.start_pos = start_pos; b.n_tokens = n_tokens;
    b.scale = 1.0f / sqrtf((float)head_dim);
    b.err = NULL;
    int total = g_nworkers + 1;
    if(total > n_tokens) total = n_tokens;
    int nsplit = 1;
    if(total > 1){
        nsplit = (4 * total + n_tokens - 1) / n_tokens;
        if(nsplit < 1) nsplit = 1;
        if(nsplit > n_heads) nsplit = n_heads;
        if(nsplit > total) nsplit = total;
    }
    b.nsplit = nsplit;
    __atomic_store_n(&b.next, 0, __ATOMIC_RELAXED);
    if(total <= 1){
        mt_attn_batch_worker(&b, 0, 0, n_tokens);
    } else {
        mt_ref_parallel(mt_attn_batch_worker, &b, n_tokens * nsplit);
    }
    g_t_at += _ms_now() - _t0;
}

static void mt_attn_pworker(void *vc, int tid, int begin, int end){
    (void)tid;
    mt_attn_slice s = *(const mt_attn_slice*)vc;
    s.h0 = begin; s.h1 = end;
    mt_attn_run_slice(&s);
}

typedef struct {
    const float *Q, *K, *V;
    float       *out;
    float       *scores;
    float       *part;
    int n_kv_heads, head_dim, n_kv, group, ns;
    float scale;
} mt_attn_gq;

static inline float mt_gq_dot(const float *q, const float *kk, int hd){
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(MT_ATTN_SCALAR)
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
    int d = 0;
    for(; d+15 < hd; d+=16){
        a0 = vmlaq_f32(a0, vld1q_f32(q+d),      vld1q_f32(kk+d));
        a1 = vmlaq_f32(a1, vld1q_f32(q+d+4),    vld1q_f32(kk+d+4));
        a2 = vmlaq_f32(a2, vld1q_f32(q+d+8),    vld1q_f32(kk+d+8));
        a3 = vmlaq_f32(a3, vld1q_f32(q+d+12),   vld1q_f32(kk+d+12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1), vaddq_f32(a2,a3)));
    for(; d+3 < hd; d+=4) s += vaddvq_f32(vmulq_f32(vld1q_f32(q+d), vld1q_f32(kk+d)));
    for(; d < hd; d++) s += q[d]*kk[d];
    return s;
#else
    float s = 0;
    for(int d = 0; d < hd; d++) s += q[d]*kk[d];
    return s;
#endif
}

static void mt_attn_gq_scores(void *vc, int tid, int begin, int end){
    (void)tid;
    mt_attn_gq *g = (mt_attn_gq*)vc;
    const int hd = g->head_dim, G = g->group, nkv = g->n_kv;
    for(int it = begin; it < end; it++){
        int kvh = it / g->ns, sub = it % g->ns;
        int i0 = (int)((long)nkv * sub / g->ns);
        int i1 = (int)((long)nkv * (sub+1) / g->ns);
        for(int i = i0; i < i1; i++){
            const float *kk = g->K + ((size_t)i*g->n_kv_heads + kvh)*hd;
            for(int t = 0; t < G; t++){
                const float *q = g->Q + (size_t)(kvh*G + t)*hd;
                g->scores[((size_t)kvh*G + t)*nkv + i] = mt_gq_dot(q, kk, hd) * g->scale;
            }
        }
    }
}

static void mt_attn_gq_out(void *vc, int tid, int begin, int end){
    (void)tid;
    mt_attn_gq *g = (mt_attn_gq*)vc;
    const int hd = g->head_dim, G = g->group, nkv = g->n_kv;
    for(int it = begin; it < end; it++){
        int kvh = it / g->ns, sub = it % g->ns;
        int i0 = (int)((long)nkv * sub / g->ns);
        int i1 = (int)((long)nkv * (sub+1) / g->ns);
        float *po = g->part + (size_t)it * G * hd;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(MT_ATTN_SCALAR)

        for(int d0 = 0; d0 < hd; d0 += 8){
            float32x4_t acc[8][2];
            for(int t = 0; t < G; t++)
                for(int u = 0; u < 2; u++) acc[t][u] = vdupq_n_f32(0.f);
            for(int i = i0; i < i1; i++){
                const float *vv = g->V + ((size_t)i*g->n_kv_heads + kvh)*hd + d0;
                float32x4_t v0 = vld1q_f32(vv), v1 = vld1q_f32(vv+4);
                for(int t = 0; t < G; t++){
                    const float a = g->scores[((size_t)kvh*G + t)*nkv + i];
                    acc[t][0] = vaddq_f32(acc[t][0], vmulq_n_f32(v0, a));
                    acc[t][1] = vaddq_f32(acc[t][1], vmulq_n_f32(v1, a));
                }
            }
            for(int t = 0; t < G; t++){
                float *o = po + (size_t)t*hd + d0;
                vst1q_f32(o,   acc[t][0]);
                vst1q_f32(o+4, acc[t][1]);
            }
        }
#else
        for(int t = 0; t < G; t++)
            for(int d = 0; d < hd; d++) po[(size_t)t*hd + d] = 0;
        for(int i = i0; i < i1; i++){
            const float *vv = g->V + ((size_t)i*g->n_kv_heads + kvh)*hd;
            for(int t = 0; t < G; t++){
                const float a = g->scores[((size_t)kvh*G + t)*nkv + i];
                float *acc = po + (size_t)t*hd;
                for(int d = 0; d < hd; d++) acc[d] += a * vv[d];
            }
        }
#endif
    }
}

static int mt_attn_gq_run(const float *Q, const float *K, const float *V, float *out,
                          int n_heads, int n_kv_heads, int head_dim, int n_kv, int scale_arg){
    (void)scale_arg;
    mt_attn_gq g;
    g.Q = Q; g.K = K; g.V = V; g.out = out;
    g.n_kv_heads = n_kv_heads; g.head_dim = head_dim; g.n_kv = n_kv;
    g.group = n_heads / n_kv_heads;
    g.scale = 1.0f / sqrtf((float)head_dim);
    if(head_dim % 8 != 0) return -1;
    if(g.group > 8) return -1;
    g.ns = g_nworkers + 1;
    if(g.ns < 2) return -1;
    if(g.ns > 6) g.ns = 6;
    int n_items = n_kv_heads * g.ns;
    size_t sc_n = (size_t)n_kv_heads * g.group * n_kv;
    size_t pa_n = (size_t)n_items * g.group * head_dim;
    g.scores = (float*)calloc(sc_n, sizeof(float));
    g.part   = (float*)calloc(pa_n, sizeof(float));
    if(!g.scores || !g.part){ free(g.scores); free(g.part); return -1; }

    mt_ref_parallel(mt_attn_gq_scores, &g, n_items);

    for(int kvh = 0; kvh < n_kv_heads; kvh++)
        for(int t = 0; t < g.group; t++)
            mt_ref_softmax(g.scores + ((size_t)kvh*g.group + t)*n_kv, n_kv);

    mt_ref_parallel(mt_attn_gq_out, &g, n_items);

    for(int kvh = 0; kvh < n_kv_heads; kvh++){
        for(int t = 0; t < g.group; t++){
            float *o = out + (size_t)(kvh*g.group + t)*head_dim;
            for(int d = 0; d < head_dim; d++) o[d] = 0;
            for(int sub = 0; sub < g.ns; sub++){
                const float *po = g.part + ((size_t)(kvh*g.ns + sub)*g.group + t)*head_dim;
                for(int d = 0; d < head_dim; d++) o[d] += po[d];
            }
        }
    }
    free(g.scores); free(g.part);
    return 0;
}

int mt_ref_attention(const float *Q, const float *K, const float *V, float *out,
                     int n_heads, int n_kv_heads, int head_dim, int n_kv){
    double _t0 = _ms_now();
    if(!Q||!K||!V||!out) { g_t_at += _ms_now()-_t0; return -1; }
    if(n_heads<=0||n_kv_heads<=0||n_kv<=0||n_heads%n_kv_heads!=0){ g_t_at += _ms_now()-_t0; return -1; }
    if(head_dim <= 0) { g_t_at += _ms_now()-_t0; return -1; }
    int group = n_heads / n_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    int err = 0;
    mt_attn_slice j = {Q,K,V,out,0,n_heads,n_kv_heads,head_dim,n_kv,group,scale,&err};

    /* 环境开关只在首次读取，避免每层每 token 进 getenv（内部带锁并线性扫 environ） */
    static int gqa_on = -1;
    int _g = __atomic_load_n(&gqa_on, __ATOMIC_RELAXED);
    if(_g < 0){
        _g = getenv("MT_GQA") ? 1 : 0;
        __atomic_store_n(&gqa_on, _g, __ATOMIC_RELAXED);
    }
    if(group > 1 && n_kv >= 128 && _g &&
       mt_attn_gq_run(Q, K, V, out, n_heads, n_kv_heads, head_dim, n_kv, 0) == 0){
        g_t_at += _ms_now() - _t0;
        return 0;
    }
    if(n_kv * n_heads < 384 || g_nworkers < 1){
        mt_attn_run_slice(&j);
    } else {
        mt_ref_parallel(mt_attn_pworker, &j, n_heads);
    }
    g_t_at += _ms_now() - _t0;
    return err ? -1 : 0;
}

static int mt_act_q8k_pad(const float *X, int batch, int cols, int stride, block_q8_K *ak){
    int nk = (cols + QK_K - 1) / QK_K;
    for(int b = 0; b < batch; b++){
        const float *x = X + (size_t)b * cols;
        block_q8_K *dst = ak + (size_t)b * stride;
        if(cols % QK_K == 0){ mt_quantize_row_q8_K(x, dst, cols); continue; }
        float tmp[QK_K];
        for(int k = 0; k < nk; k++){
            int n = cols - k * QK_K;
            if(n > QK_K) n = QK_K;
            memcpy(tmp, x + (size_t)k * QK_K, (size_t)n * sizeof(float));
            if(n < QK_K) memset(tmp + n, 0, (size_t)(QK_K - n) * sizeof(float));
            mt_quantize_row_q8_K(tmp, dst + k, QK_K);
        }
    }
    return 0;
}

float vec_dot_dispatch(const uint8_t *row, unsigned type,
                              const block_q8_K *a_k, const block_q8_0 *a_0,
                              int nblk){
    switch(type){
    case MT_GGML_TYPE_Q2_K: return mt_vec_dot_q2_K_q8_K((const block_q2_K*)row, a_k, nblk);
    case MT_GGML_TYPE_Q3_K:
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
        return mt_vec_dot_q3_K_q8_K_neon((const block_q3_K*)row, a_k, nblk);
#else
        return mt_vec_dot_q3_K_q8_K((const block_q3_K*)row, a_k, nblk);
#endif
    case MT_GGML_TYPE_Q4_K:
        if(mt_x86_avx2()) return mt_vec_dot_q4_K_q8_K_avx2((const block_q4_K*)row, a_k, nblk);
        return mt_vec_dot_q4_K_q8_K((const block_q4_K*)row, a_k, nblk);
    case MT_GGML_TYPE_Q5_K: return mt_vec_dot_q5_K_q8_K((const block_q5_K*)row, a_k, nblk);
    case MT_GGML_TYPE_Q6_K:
        if(mt_x86_avx2()) return mt_vec_dot_q6_K_q8_K_avx2((const block_q6_K*)row, a_k, nblk);
        return mt_vec_dot_q6_K_q8_K((const block_q6_K*)row, a_k, nblk);
    case MT_GGML_TYPE_Q8_K: return mt_vec_dot_q8_K_q8_K((const block_q8_K*)row, a_k, nblk);
    case MT_GGML_TYPE_Q4_0:
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        { static int use_neon = -1;
          if(use_neon < 0){ const char *e = getenv("MT_Q4_NEON"); use_neon = (e && e[0] == '1'); }
          if(use_neon) return mt_vec_dot_q4_0_q8_0_neon((const block_q4_0*)row, a_0, nblk); }
#endif
        if(mt_x86_avx2()) return mt_vec_dot_q4_0_q8_0_avx2((const block_q4_0*)row, a_0, nblk);
        return mt_vec_dot_q4_0_q8_0((const block_q4_0*)row, a_0, nblk);
    case MT_GGML_TYPE_Q5_0:
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        { static int use_neon = -1;

          if(use_neon < 0){ const char *e = getenv("MT_Q5_NEON"); use_neon = (e && e[0] == '1'); }
          if(use_neon) return mt_vec_dot_q5_0_q8_0_neon((const block_q5_0*)row, a_0, nblk); }
#endif
        if(mt_x86_avx2()) return mt_vec_dot_q5_0_q8_0_avx2((const block_q5_0*)row, a_0, nblk);
        return mt_vec_dot_q5_0_q8_0((const block_q5_0*)row, a_0, nblk);
    case MT_GGML_TYPE_Q8_0:
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
        { static int use_neon8 = -1;
          if(use_neon8 < 0){ const char *e = getenv("MT_Q8_NEON"); use_neon8 = (e && e[0] == '1'); }
          if(use_neon8) return mt_vec_dot_q8_0_q8_0_neon((const block_q8_0*)row, a_0, nblk); }
#endif
        if(mt_x86_avx2()) return mt_vec_dot_q8_0_q8_0_avx2((const block_q8_0*)row, a_0, nblk);
        return mt_vec_dot_q8_0_q8_0((const block_q8_0*)row, a_0, nblk);
    case MT_GGML_TYPE_Q4_0_PACKED:
        return mt_vec_dot_q4_0_q8_0_packed(row,
                   (const uint16_t*)(row + (size_t)nblk * 16), a_0, nblk);
    default:
        if(mt_dx_is(type)) return mt_dx_dot(type, row, a_k, nblk);
        return 0;
    }
}

static int mt_matvec_iq_fallback(const void *W, unsigned type,
                                 const float *x, float *y, int rows, int cols){
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck <= 0 || tsz <= 0 || cols % blck != 0) return -1;

    {
        mt_pool_init(g_want_threads);
        int nt = g_want_threads;
        if(rows < nt * 64) nt = rows / 64;
        if(nt < 1) nt = 1;
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        if(nt <= 1){
            mt_mv_task tk1 = {W, type, x, y, 0, rows, cols, blck, tsz, 1, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            mt_mv_worker(&tk1);
        } else {
            mt_mv_task tk[MT_MAX_WORKERS];
            int cnts_[MT_MAX_WORKERS];
            mt_split_rows(rows, nt, cnts_);
            int start = 0;
            for(int i = 0; i < nt; i++){
                tk[i] = (mt_mv_task){W, type, x, y, start, start+cnts_[i], cols, blck, tsz, 1, NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                start += cnts_[i];
            }
            mt_pool_run(tk, nt);
        }
        return 0;
    }

    float *row = (float*)malloc((size_t)cols * sizeof(float));
    if(!row) return -1;
    for(int r = 0; r < rows; r++){
        const uint8_t *p = (const uint8_t*)W + (size_t)r * (size_t)(cols/blck) * (size_t)tsz;
        mt_dequantize_row(type, p, row, cols);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int c = 0;
        for(; c + 3 < cols; c += 4){
            s0 += row[c+0]*x[c+0];
            s1 += row[c+1]*x[c+1];
            s2 += row[c+2]*x[c+2];
            s3 += row[c+3]*x[c+3];
        }
        for(; c < cols; c++) s0 += row[c]*x[c];
        y[r] = (s0 + s1) + (s2 + s3);
    }
    free(row);
    return 0;
}

static int mt_ref_matvec_4row(const void *blob, size_t group_bytes,
                              const float *x, float *y, int rows, int cols, int int4){
    if(cols % 32 || (rows % 4)) return -1;
    int nblk = cols / 32;
    static __thread block_q8_0 *c_a = NULL; static __thread float *c_ad = NULL; static __thread int c_n = 0;
    if(c_n < nblk){
        block_q8_0 *p2 = realloc(c_a, (size_t)nblk * sizeof(block_q8_0));
        if(!p2) return -1;
        c_a = p2;
        float *p3 = realloc(c_ad, (size_t)nblk * sizeof(float));
        if(!p3) return -1;
        c_ad = p3; c_n = nblk;
    }
    mt_quantize_row_q8_0(x, c_a, cols);
    for(int i = 0; i < nblk; i++) c_ad[i] = fp16_to_fp32(c_a[i].d);

    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    mt_pool_init(g_want_threads);
    int ngroups = rows / 4;
    int nt = g_want_threads;
    if(ngroups < nt * 32) nt = ngroups / 32;
    if(nt < 1) nt = 1;

    if(nt == 1){
        mt_mv_task tk1;
        memset(&tk1, 0, sizeof(tk1));
        tk1.y = y; tk1.cols = cols; tk1.total_rows = rows;
        tk1.row_start = 0; tk1.row_end = ngroups;
        tk1.q5r4 = (const uint8_t*)blob; tk1.q5r4_group = group_bytes;
        tk1.q4r4 = int4; tk1.q5r_ad = c_ad; tk1.a_0 = c_a;
        mt_mv_worker(&tk1);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        mt_split_rows(ngroups, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            int cnt = cnts_[i];
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].y = y; tk[i].cols = cols; tk[i].total_rows = rows;
            tk[i].row_start = start; tk[i].row_end = start + cnt;
            tk[i].q5r4 = (const uint8_t*)blob; tk[i].q5r4_group = group_bytes;
            tk[i].q4r4 = int4; tk[i].q5r_ad = c_ad; tk[i].a_0 = c_a;
            start += cnt;
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    return 0;
}

int mt_ref_matvec_q5r4(const void *blob, size_t group_bytes,
                       const float *x, float *y, int rows, int cols){
    return mt_ref_matvec_4row(blob, group_bytes, x, y, rows, cols, 0);
}

int mt_ref_matvec_q4r4(const void *blob, size_t group_bytes,
                       const float *x, float *y, int rows, int cols){
    return mt_ref_matvec_4row(blob, group_bytes, x, y, rows, cols, 1);
}

int mt_ref_matvec_q5n4(const void *blob, size_t group_bytes,
                       const float *x, float *y, int rows, int cols){
    return mt_ref_matvec_4row(blob, group_bytes, x, y, rows, cols, 2);
}

int mt_ref_matvec_q5r(const int8_t *qs, const uint16_t *dw, size_t row_bytes,
                      const float *x, float *y, int rows, int cols){
    if(cols % 32) return -1;
    int nblk = cols / 32;
    static __thread block_q8_0 *c_a = NULL; static __thread float *c_ad = NULL; static __thread int c_n = 0;
    if(c_n < nblk){
        block_q8_0 *p2 = realloc(c_a, (size_t)nblk * sizeof(block_q8_0));
        if(!p2) return -1;
        c_a = p2;
        float *p3 = realloc(c_ad, (size_t)nblk * sizeof(float));
        if(!p3) return -1;
        c_ad = p3; c_n = nblk;
    }
    mt_quantize_row_q8_0(x, c_a, cols);
    for(int i = 0; i < nblk; i++) c_ad[i] = fp16_to_fp32(c_a[i].d);

    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;

    if(nt == 1){
        mt_mv_task tk1;
        memset(&tk1, 0, sizeof(tk1));
        tk1.y = y; tk1.cols = cols; tk1.row_start = 0; tk1.row_end = rows;
        tk1.q5r_qs = qs; tk1.q5r_d = dw; tk1.q5r_ad = c_ad; tk1.a_0 = c_a;
        mt_mv_worker(&tk1);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            int cnt = cnts_[i];
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].y = y; tk[i].cols = cols;
            tk[i].row_start = start; tk[i].row_end = start + cnt;
            tk[i].q5r_qs = qs; tk[i].q5r_d = dw; tk[i].q5r_ad = c_ad; tk[i].a_0 = c_a;
            start += cnt;
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    return 0;
}

static int mt_q8_mv_k16(const void *W, const void *a0, float *y, int rows, int nblk, int tsz);
static int mt_matvec_quant_q8(const void *W, unsigned type,
                              const float *x, float *y, int rows, int cols){

    if(!mt_type_has_vec_dot(type)) return mt_matvec_iq_fallback(W, type, x, y, rows, cols);

    int cols_in = cols;
    int cols_act = cols;
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck<=0 || tsz<=0 || cols%blck!=0) return -1;
    int row_stride = 0;
#if defined(__x86_64__) || defined(__i386__) || (defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR))
    static int dx_nocache = -1;
    if(dx_nocache < 0){
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(__x86_64__) && !defined(__i386__)
        const char *e = getenv("MT_DX_CACHE");
        dx_nocache = (e && e[0] == '1') ? 0 : 1;
#else
        const char *e = getenv("MT_DX_NOCACHE");
        dx_nocache = (e && e[0] == '1') ? 1 : 0;
#endif
    }
    if(!dx_nocache && mt_dx_is(type)){
        int cp = cols;
        const void *q4 = mt_dx_q4k_cache(W, type, rows, cols, &cp);
        if(q4){
            if(mt_dx_q4k_lite(W)){ W = q4; type = MT_DX4L_TYPE; blck = QK_K; tsz = (int)sizeof(block_q4kl); cols = cp; }
            else { W = q4; type = MT_DX4K_TYPE; blck = QK_K; tsz = (int)sizeof(block_q4_K); cols = cp; }
        }
    }
#endif
    if(type == MT_GGML_TYPE_Q4_0_PACKED){
        int nblk = cols / 32;
        row_stride = (nblk * 16 + nblk * 2 + 15) & ~15;
    }

    block_q8_K *a_k = NULL;
    block_q8_0 *a_0 = NULL;

    if(blck == 256){
        static __thread block_q8_K *c_k = NULL; static __thread int c_k_n = 0;
        int need = (cols + 255) / 256;
        if(c_k_n < need){
            block_q8_K *p2 = realloc(c_k, (size_t)need * sizeof(block_q8_K));
            if(!p2) return -1;
            c_k = p2; c_k_n = need;
        }
        a_k = c_k;
        if(cols_in % 256) mt_act_q8k_pad(x, 1, cols_in, need, a_k);
        else mt_quantize_row_q8_K(x, a_k, cols);
    } else if(mt_dx_is(type)){
        static __thread block_q8_K *d_k = NULL; static __thread int d_k_n = 0;
        int need = cols / blck;
        if(d_k_n < need){
            block_q8_K *p2 = realloc(d_k, (size_t)need * sizeof(block_q8_K));
            if(!p2) return -1;
            d_k = p2; d_k_n = need;
        }
        a_k = d_k;
        mt_act_q8k_pad(x, 1, cols_act, need, a_k);
    } else if(blck == 32){
        static __thread block_q8_0 *c_0 = NULL; static __thread int c_0_n = 0;
        int need = cols / 32;
        if(c_0_n < need){
            block_q8_0 *p2 = realloc(c_0, (size_t)need * sizeof(block_q8_0));
            if(!p2) return -1;
            c_0 = p2; c_0_n = need;
        }
        a_0 = c_0;
        mt_quantize_row_q8_0(x, a_0, cols);
    } else return -1;

    if(g_cand_active && g_cand_idx && g_cand_n > 0){
        int nblk = cols / blck;
        int rs = row_stride > 0 ? row_stride : nblk * tsz;
        for(int k = 0; k < g_cand_n; k++){
            int id = g_cand_idx[k];
            if(id < 0 || id >= rows) continue;
            const uint8_t *row = (const uint8_t *)W + (size_t)id * rs;
#if defined(__x86_64__) || defined(__i386__)
            if(type == MT_DX4L_TYPE){
                y[id] = mt_vec_dot_q4kl_q8_K((const block_q4kl *)row, a_k, nblk);
                continue;
            }
#endif
            if(type == MT_DX4K_TYPE){
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
                y[id] = mt_vec_dot_q4_K_q8_K((const block_q4_K *)row, a_k, nblk);
#else
                y[id] = mt_vec_dot_q4_K_q8_K_avx2((const block_q4_K *)row, a_k, nblk);
#endif
                continue;
            }
            y[id] = vec_dot_dispatch(row, type, a_k, a_0, nblk);
        }
        return 0;
    }
    if(type == MT_GGML_TYPE_Q8_0 && blck == 32){
        int nblk8 = cols / 32;
        if(mt_q8_mv_k16(W, a_0, y, rows, nblk8, tsz) == 0) return 0;
    }

    struct timespec _q0; clock_gettime(CLOCK_MONOTONIC, &_q0);
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;

    if(nt == 1){
        mt_mv_task tk1 = {W, type, x, y, 0, rows, cols, blck, tsz, 1, a_k, a_0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        tk1.row_stride = row_stride;
        mt_mv_worker(&tk1);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        if(nt > g_nworkers + 1) nt = g_nworkers + 1;
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
        for(int i=0;i<nt;i++){
            int cnt = cnts_[i];
            tk[i] = (mt_mv_task){W, type, x, y, start, start+cnt, cols, blck, tsz, 1, a_k, a_0, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            tk[i].row_stride = row_stride;
            start += cnt;
        }
        mt_pool_run(tk, nt);
    }

    return 0;
}

typedef struct { const void *W; float *f; int rows, cols; } mt_npu_wc;
#define MT_NPU_WC_MAX 256
static mt_npu_wc g_wc[MT_NPU_WC_MAX];
static int g_nwc = 0;
static size_t g_wc_bytes = 0;

static size_t mt_npu_f32_cap(void){
    return 512ull * 1024u * 1024u;
}

static float *mt_npu_w_f32(const void *W, unsigned type, int rows, int cols){
    int i;
    for(i=0;i<g_nwc;i++)
        if(g_wc[i].W == W && g_wc[i].rows == rows && g_wc[i].cols == cols) return g_wc[i].f;
    if(g_nwc >= MT_NPU_WC_MAX) return NULL;
    {
        size_t need = (size_t)rows*(size_t)cols*sizeof(float);
        if(g_wc_bytes + need > mt_npu_f32_cap()) return NULL;
        g_wc_bytes += need;
    }
    float *f = (float*)mt_nnapi_alloc128((size_t)rows*(size_t)cols*sizeof(float));
    if(!f) return NULL;

    if(mt_dequantize_row(type, W, f, (int64_t)rows*(int64_t)cols) != 0){
        mt_nnapi_free128(f); return NULL;
    }
    g_wc[g_nwc].W = W; g_wc[g_nwc].f = f;
    g_wc[g_nwc].rows = rows; g_wc[g_nwc].cols = cols;
    g_nwc++;
    return f;
}

int mt_ref_matvec_quant(const void *W, unsigned type,
                        const float *x, float *y, int rows, int cols){
    double _t0 = _ms_now();

    if(mt_npu_layers() > 0 && mt_npu_cur_layer() < mt_npu_layers()
       && (long)rows*(long)cols <= 4194304L){
        float *wf = mt_npu_w_f32(W, type, rows, cols);
        if(wf && mt_nnapi_gemv_cached(W, wf, x, y, rows, cols) == 0){
            g_t_mv += _ms_now() - _t0;
            return 0;
        }
    }

    int _r = mt_matvec_quant_q8(W, type, x, y, rows, cols);
    g_t_mv += _ms_now() - _t0;
    return _r;
}

typedef struct { const void *key; int groups; int nblk; int qpb; int spb; uint8_t *q; float *sc; } mt_k16ent;
static mt_k16ent *g_k16 = NULL;
static int g_k16n = 0, g_k16cap = 0;

static const mt_k16ent *mt_k16_get(const void *W, unsigned type, int rows, int nblk);

static int mt_q8_mv_k16(const void *W, const void *a0, float *y, int rows, int nblk, int tsz){
    const mt_k16ent *ke = mt_k16_get(W, MT_GGML_TYPE_Q8_0, rows, nblk);
    if(getenv("MT_Q8DBG")) fprintf(stderr,"[q8mv] rows=%d nblk=%d ke=%p\n", rows, nblk, (const void*)ke);
    if(!ke) return -1;
    const block_q8_K *av1[1];
    av1[0] = (const block_q8_K *)a0;
    int r = 0;
    for(; r + 15 < rows; r += 16){
        float kr[16];
        int nt = mt_k16_row4(MT_GGML_TYPE_Q8_0,
                             ke->q + (size_t)(r/16)*(size_t)nblk*(size_t)ke->qpb,
                             ke->sc + (size_t)(r/16)*(size_t)nblk*(size_t)ke->spb,
                             av1, 1, nblk, kr);
        if(nt != 1) return -1;
        for(int i = 0; i < 16; i++) y[r+i] = kr[i];
    }
    for(; r < rows; r++)
        y[r] = vec_dot_dispatch((const uint8_t *)W + (size_t)r*(size_t)nblk*(size_t)tsz,
                                MT_GGML_TYPE_Q8_0, NULL, (const block_q8_0 *)a0, nblk);
    return 0;
}

void mt_ref_k16_warm(const void *W, unsigned type, int rows, int nblk){
    (void)mt_k16_get(W, type, rows, nblk);
}

static const mt_k16ent *mt_k16_get(const void *W, unsigned type, int rows, int nblk){
    if(!mt_k16_ok()) return NULL;
    if((rows % 16) || nblk <= 0) return NULL;
    int qpb, spb, tsz;
    if(type == MT_GGML_TYPE_Q4_K){ qpb = 4096; spb = 256; tsz = (int)sizeof(block_q4_K); }
    else if(type == MT_GGML_TYPE_Q6_K){ qpb = 4096; spb = 256; tsz = (int)sizeof(block_q6_K); }
    else if(type == MT_GGML_TYPE_Q8_0){ qpb = 512; spb = 16; tsz = (int)sizeof(block_q8_0); }
    else return NULL;
    for(int i = 0; i < g_k16n; i++) if(g_k16[i].key == W) return &g_k16[i];
    const int groups = rows / 16;
    const size_t qb = (size_t)groups * (size_t)nblk * (size_t)qpb;
    const size_t scn = (size_t)groups * (size_t)nblk * (size_t)spb;
    uint8_t *q = (uint8_t *)malloc(qb);
    float *sc = (float *)malloc(scn * sizeof(float));
    if(!q || !sc){ free(q); free(sc); return NULL; }
    const int rowstride = nblk * tsz;
    for(int g = 0; g < groups; g++){
        const uint8_t *base = (const uint8_t *)W + (size_t)g * 16 * (size_t)rowstride;
        uint8_t *qg = q + (size_t)g * (size_t)nblk * (size_t)qpb;
        float *sg = sc + (size_t)g * (size_t)nblk * (size_t)spb;
        if(type == MT_GGML_TYPE_Q4_K) mt_k16_build_q4(base, rowstride, nblk, qg, sg);
        else if(type == MT_GGML_TYPE_Q6_K) mt_k16_build_q6(base, rowstride, nblk, qg, sg);
        else if(type == MT_GGML_TYPE_Q8_0) mt_k16_build_q8(base, rowstride, nblk, qg, sg);
        else return NULL;
    }
    if(g_k16n == g_k16cap){
        int cap = g_k16cap ? g_k16cap * 2 : 8;
        mt_k16ent *p = (mt_k16ent *)realloc(g_k16, (size_t)cap * sizeof(*p));
        if(!p){ free(q); free(sc); return NULL; }
        g_k16 = p; g_k16cap = cap;
    }
    g_k16[g_k16n].key = W; g_k16[g_k16n].groups = groups;
    g_k16[g_k16n].nblk = nblk; g_k16[g_k16n].q = q; g_k16[g_k16n].sc = sc;
    g_k16[g_k16n].qpb = qpb; g_k16[g_k16n].spb = spb;
    if(getenv("MT_K16_LOG"))
        fprintf(stderr, "[k16] t=%u groups=%d nblk=%d %.1f MB\n", type, groups, nblk, (double)(qb + scn*4)/1048576.0);
    return &g_k16[g_k16n++];
}

typedef struct { const void *key; unsigned type; int nblk; uint8_t *q; float *sc; } mt_x8ent;
static mt_x8ent *g_x8 = NULL;
static int g_x8n = 0, g_x8cap = 0;

static const mt_x8ent *mt_x8_get(const void *W, unsigned type, int rows, int nblk){
    if(!mt_x8_ok()) return NULL;
    if(type != MT_GGML_TYPE_Q4_K && type != MT_GGML_TYPE_Q6_K) return NULL;
    for(int i = 0; i < g_x8n; i++) if(g_x8[i].key == W) return &g_x8[i];
    const size_t nq = (size_t)rows * (size_t)nblk * 256u;
    const size_t ns = (size_t)rows * (size_t)nblk * 64u;
    uint8_t *q = (uint8_t *)malloc(nq);
    float *sc = (float *)malloc(ns * sizeof(float));
    if(!q || !sc){ free(q); free(sc); return NULL; }
    mt_x8_build(type, W, rows * nblk, q);
    mt_x8_scales(type, W, rows * nblk, sc);
    if(g_x8n == g_x8cap){
        int cap = g_x8cap ? g_x8cap * 2 : 8;
        mt_x8ent *p = (mt_x8ent *)realloc(g_x8, (size_t)cap * sizeof(*p));
        if(!p){ free(q); free(sc); return NULL; }
        g_x8 = p; g_x8cap = cap;
    }
    g_x8[g_x8n].key = W; g_x8[g_x8n].type = type;
    g_x8[g_x8n].nblk = nblk; g_x8[g_x8n].q = q; g_x8[g_x8n].sc = sc;
    if(getenv("MT_X8_LOG"))
        fprintf(stderr, "[x8] expand rows=%d nblk=%d %.1f MB\n", rows, nblk, (double)(nq + ns*4)/1048576.0);
    return &g_x8[g_x8n++];
}

static void mt_i8_free_all(void);

void mt_x8_free_all(void){
    for(int i = 0; i < g_x8n; i++){ free(g_x8[i].q); free(g_x8[i].sc); }
    free(g_x8); g_x8 = NULL; g_x8n = g_x8cap = 0;
    mt_i8_free_all();
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define MT_I8_ATTR __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))

typedef struct {
    const void *key;
    unsigned type;
    int rows, cols;
    int8_t *w;
    float *sc;
    int32_t *wsum;
} mt_i8ent;

static mt_i8ent *g_i8 = NULL;
static int g_i8n = 0, g_i8cap = 0;
static uint32_t *g_i8_idx = NULL;
static int g_i8_idx_cap = 0;

static uint32_t i8_hash(const void *key){
    uint64_t h = (uint64_t)(uintptr_t)key;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (uint32_t)h;
}

static void i8_idx_insert_locked(const void *key, int idx){
    uint32_t cap = (uint32_t)g_i8_idx_cap;
    uint32_t h = i8_hash(key) & (cap - 1);
    while(g_i8_idx[h]) h = (h + 1) & (cap - 1);
    g_i8_idx[h] = (uint32_t)(idx + 1);
}

static int i8_idx_find(const void *W, unsigned type, int rows, int cols){
    if(!g_i8_idx_cap) return -1;
    uint32_t cap = (uint32_t)g_i8_idx_cap;
    uint32_t h = i8_hash(W) & (cap - 1);
    for(uint32_t p = 0; p < cap; p++){
        uint32_t v = g_i8_idx[h];
        if(!v) return -1;
        mt_i8ent *e = &g_i8[v - 1];
        if(e->key == W && e->type == type && e->rows == rows && e->cols == cols) return (int)(v - 1);
        h = (h + 1) & (cap - 1);
    }
    return -1;
}

static int mt_i8_ok(void){
    static int c = -1;
    if(!mt_x86_avx2()) return 0;
    if(c < 0){
        const char *e = getenv("MT_I8");
        int want = e ? atoi(e) : 1;
        c = (want && __builtin_cpu_supports("avx512f") &&
             __builtin_cpu_supports("avx512bw") &&
             __builtin_cpu_supports("avx512vl") &&
             __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
    }
    return c;
}

static void mt_i8_free_all(void);

MT_I8_ATTR static void mt_i8_pack_row(const float *x, int8_t *q, int cols,
                                      float *sc, int32_t *wsum){
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    __m512 mx = _mm512_setzero_ps();
    int c = 0;
    for(; c + 16 <= cols; c += 16){
        __m512 v = _mm512_loadu_ps(x + c);
        __m512 a = _mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(v)));
        mx = _mm512_max_ps(mx, a);
    }
    float m = _mm512_reduce_max_ps(mx);
    for(; c < cols; c++){
        float a = fabsf(x[c]);
        if(a > m) m = a;
    }
    float s = m > 0.f ? m / 127.f : 1.f;
    __m512 vs = _mm512_set1_ps(1.f / s);
    int32_t sum = 0;
    c = 0;
    for(; c + 16 <= cols; c += 16){
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + c), vs);
        __m512i i = _mm512_cvtps_epi32(v);
        i = _mm512_max_epi32(i, _mm512_set1_epi32(-127));
        i = _mm512_min_epi32(i, _mm512_set1_epi32(127));
        _mm_storeu_si128((__m128i *)(q + c), _mm512_cvtsepi32_epi8(i));
        sum += _mm512_reduce_add_epi32(i);
    }
    for(; c < cols; c++){
        int v = (int)lrintf(x[c] / s);
        if(v > 127) v = 127;
        if(v < -127) v = -127;
        q[c] = (int8_t)v;
        sum += v;
    }
    *sc = s;
    *wsum = sum;
}

static float *g_i8_as = NULL;
static size_t g_i8_as_cap = 0;
static float *i8_as_ensure(size_t need){
    if(need > g_i8_as_cap){
        float *p = (float*)realloc(g_i8_as, need * sizeof(float));
        if(!p) return NULL;
        g_i8_as = p; g_i8_as_cap = need;
    }
    return g_i8_as;
}
static pthread_mutex_t g_i8_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    const uint8_t *base;
    size_t rb;
    unsigned type;
    int cols;
    int8_t *qw;
    float *sc;
    int32_t *ws;
} mt_i8bld;

static void mt_i8_build_range(void *ctx, int tid, int b0, int b1){
    (void)tid;
    mt_i8bld *b = (mt_i8bld *)ctx;
    float *row = (float *)malloc((size_t)b->cols * sizeof(float));
    if(!row) return;
    for(int r = b0; r < b1; r++){
        mt_dequantize_row(b->type, b->base + (size_t)r * b->rb, row, b->cols);
        mt_i8_pack_row(row, b->qw + (size_t)r * (size_t)b->cols, b->cols, &b->sc[r], &b->ws[r]);
    }
    free(row);
}

static mt_i8ent *mt_i8_get(const void *W, unsigned type, int rows, int cols){
    if(!mt_i8_ok() || !W || rows <= 0 || cols <= 0 || (cols & 63)) return NULL;
    if(type != MT_GGML_TYPE_Q5_0 && type != MT_GGML_TYPE_Q8_0 &&
       type != MT_GGML_TYPE_Q4_K && type != MT_GGML_TYPE_Q6_K &&
       !mt_dx_is(type)) return NULL;
    int blck = mt_type_blck(type), tsz = mt_type_size(type);
    if(blck <= 0 || tsz <= 0 || cols % blck) return NULL;
    if((size_t)rows * (size_t)cols > (size_t)200 * 1024 * 1024) return NULL;
    pthread_mutex_lock(&g_i8_mu);
    int hit = i8_idx_find(W, type, rows, cols);
    pthread_mutex_unlock(&g_i8_mu);
    if(hit >= 0) return &g_i8[hit];
    int8_t  *qw = (int8_t *)malloc((size_t)rows * (size_t)cols);
    float   *sc = (float *)malloc((size_t)rows * sizeof(float));
    int32_t *ws = (int32_t *)malloc((size_t)rows * sizeof(int32_t));
    if(!qw || !sc || !ws){ free(qw); free(sc); free(ws); return NULL; }
    const uint8_t *base = (const uint8_t *)W;
    size_t rb = (size_t)(cols / blck) * (size_t)tsz;
    mt_i8bld bld = { base, rb, type, cols, qw, sc, ws };
    mt_ref_parallel(mt_i8_build_range, &bld, rows);
    pthread_mutex_lock(&g_i8_mu);
    hit = i8_idx_find(W, type, rows, cols);
    if(hit >= 0){
        pthread_mutex_unlock(&g_i8_mu);
        free(qw); free(sc); free(ws);
        return &g_i8[hit];
    }
    if(g_i8n == g_i8cap){
        int cap = g_i8cap ? g_i8cap * 2 : 8;
        mt_i8ent *p = (mt_i8ent *)realloc(g_i8, (size_t)cap * sizeof(*p));
        if(!p){ pthread_mutex_unlock(&g_i8_mu); free(qw); free(sc); free(ws); return NULL; }
        g_i8 = p;
        g_i8cap = cap;
        int ni = g_i8_idx_cap ? g_i8_idx_cap : 32;
        while(ni < cap * 2) ni *= 2;
        uint32_t *ip = (uint32_t *)calloc((size_t)ni, sizeof *ip);
        if(!ip){ pthread_mutex_unlock(&g_i8_mu); free(qw); free(sc); free(ws); return NULL; }
        free(g_i8_idx);
        g_i8_idx = ip;
        g_i8_idx_cap = ni;
        for(int i = 0; i < g_i8n; i++) i8_idx_insert_locked(g_i8[i].key, i);
    }
    i8_idx_insert_locked(W, g_i8n);
    g_i8[g_i8n].key = W;
    g_i8[g_i8n].type = type;
    g_i8[g_i8n].rows = rows;
    g_i8[g_i8n].cols = cols;
    g_i8[g_i8n].w = qw;
    g_i8[g_i8n].sc = sc;
    g_i8[g_i8n].wsum = ws;
    hit = g_i8n++;
    pthread_mutex_unlock(&g_i8_mu);
    return &g_i8[hit];
}

int mt_ref_i8_warm(const void *W, unsigned type, int rows, int cols){
    return mt_i8_get(W, type, rows, cols) ? 1 : 0;
}

static void mt_i8_free_all(void){
    pthread_mutex_lock(&g_i8_mu);
    for(int i = 0; i < g_i8n; i++){ free(g_i8[i].w); free(g_i8[i].sc); free(g_i8[i].wsum); }
    free(g_i8);
    g_i8 = NULL;
    g_i8n = g_i8cap = 0;
    free(g_i8_idx);
    g_i8_idx = NULL;
    g_i8_idx_cap = 0;
    free(g_i8_as);
    g_i8_as = NULL;
    g_i8_as_cap = 0;
    pthread_mutex_unlock(&g_i8_mu);
}

typedef struct { uint8_t *q; float *sc; int batch, cols; } mt_i8act;

MT_I8_ATTR static void mt_i8_quant_row(const float *x, uint8_t *q, float *scale, int cols){
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    __m512 mx = _mm512_setzero_ps();
    int c = 0;
    for(; c + 16 <= cols; c += 16){
        __m512 v = _mm512_loadu_ps(x + c);
        __m512 a = _mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(v)));
        mx = _mm512_max_ps(mx, a);
    }
    float m = _mm512_reduce_max_ps(mx);
    for(; c < cols; c++){
        float a = fabsf(x[c]);
        if(a > m) m = a;
    }
    float s = m > 0.f ? m / 127.f : 1.f;
    __m512 vs = _mm512_set1_ps(1.f / s);
    c = 0;
    for(; c + 16 <= cols; c += 16){
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + c), vs);
        __m512i i = _mm512_add_epi32(_mm512_cvtps_epi32(v), _mm512_set1_epi32(128));
        i = _mm512_max_epi32(i, _mm512_setzero_si512());
        i = _mm512_min_epi32(i, _mm512_set1_epi32(255));
        _mm_storeu_si128((__m128i *)(q + c), _mm512_cvtusepi32_epi8(i));
    }
    for(; c < cols; c++){
        int v = (int)lrintf(x[c] / s) + 128;
        if(v < 0) v = 0;
        if(v > 255) v = 255;
        q[c] = (uint8_t)v;
    }
    *scale = s;
}

MT_I8_ATTR static void mt_i8_rows(const mt_i8ent *e, const mt_i8act *a, float *Y,
                                  int r0, int r1){
    const int cols = e->cols, rows = e->rows, nb = a->batch;
    int r = r0;
    for(; r + 3 < r1; r += 4){
        const int8_t *w0 = e->w + (size_t)r * cols;
        const int8_t *w1 = w0 + cols;
        const int8_t *w2 = w1 + cols;
        const int8_t *w3 = w2 + cols;
        const float s0 = e->sc[r], s1 = e->sc[r+1], s2 = e->sc[r+2], s3 = e->sc[r+3];
        const int32_t m0 = e->wsum[r], m1 = e->wsum[r+1];
        const int32_t m2 = e->wsum[r+2], m3 = e->wsum[r+3];
        for(int t0 = 0; t0 < nb; t0 += 4){
            int nt = nb - t0; if(nt > 4) nt = 4;
            __m512i acc[4][4];
            for(int i = 0; i < 4; i++)
                for(int t = 0; t < 4; t++) acc[i][t] = _mm512_setzero_si512();
            int c = 0;
            for(; c + 128 <= cols; c += 128){
                for(int cc = c; cc < c + 128; cc += 64){
                __m512i y0 = _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 0) * cols + cc));
                __m512i y1 = nt > 1 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 1) * cols + cc)) : y0;
                __m512i y2 = nt > 2 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 2) * cols + cc)) : y0;
                __m512i y3 = nt > 3 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 3) * cols + cc)) : y0;
                __m512i u0 = _mm512_loadu_si512((const void *)(w0 + cc));
                __m512i u1 = _mm512_loadu_si512((const void *)(w1 + cc));
                __m512i u2 = _mm512_loadu_si512((const void *)(w2 + cc));
                __m512i u3 = _mm512_loadu_si512((const void *)(w3 + cc));
                acc[0][0] = _mm512_dpbusd_epi32(acc[0][0], y0, u0);
                acc[1][0] = _mm512_dpbusd_epi32(acc[1][0], y0, u1);
                acc[2][0] = _mm512_dpbusd_epi32(acc[2][0], y0, u2);
                acc[3][0] = _mm512_dpbusd_epi32(acc[3][0], y0, u3);
                acc[0][1] = _mm512_dpbusd_epi32(acc[0][1], y1, u0);
                acc[1][1] = _mm512_dpbusd_epi32(acc[1][1], y1, u1);
                acc[2][1] = _mm512_dpbusd_epi32(acc[2][1], y1, u2);
                acc[3][1] = _mm512_dpbusd_epi32(acc[3][1], y1, u3);
                acc[0][2] = _mm512_dpbusd_epi32(acc[0][2], y2, u0);
                acc[1][2] = _mm512_dpbusd_epi32(acc[1][2], y2, u1);
                acc[2][2] = _mm512_dpbusd_epi32(acc[2][2], y2, u2);
                acc[3][2] = _mm512_dpbusd_epi32(acc[3][2], y2, u3);
                acc[0][3] = _mm512_dpbusd_epi32(acc[0][3], y3, u0);
                acc[1][3] = _mm512_dpbusd_epi32(acc[1][3], y3, u1);
                acc[2][3] = _mm512_dpbusd_epi32(acc[2][3], y3, u2);
                acc[3][3] = _mm512_dpbusd_epi32(acc[3][3], y3, u3);
                }
            }
            for(; c < cols; c += 64){
                __m512i y0 = _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 0) * cols + c));
                __m512i y1 = nt > 1 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 1) * cols + c)) : y0;
                __m512i y2 = nt > 2 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 2) * cols + c)) : y0;
                __m512i y3 = nt > 3 ? _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + 3) * cols + c)) : y0;
                __m512i u0 = _mm512_loadu_si512((const void *)(w0 + c));
                __m512i u1 = _mm512_loadu_si512((const void *)(w1 + c));
                __m512i u2 = _mm512_loadu_si512((const void *)(w2 + c));
                __m512i u3 = _mm512_loadu_si512((const void *)(w3 + c));
                acc[0][0] = _mm512_dpbusd_epi32(acc[0][0], y0, u0);
                acc[1][0] = _mm512_dpbusd_epi32(acc[1][0], y0, u1);
                acc[2][0] = _mm512_dpbusd_epi32(acc[2][0], y0, u2);
                acc[3][0] = _mm512_dpbusd_epi32(acc[3][0], y0, u3);
                acc[0][1] = _mm512_dpbusd_epi32(acc[0][1], y1, u0);
                acc[1][1] = _mm512_dpbusd_epi32(acc[1][1], y1, u1);
                acc[2][1] = _mm512_dpbusd_epi32(acc[2][1], y1, u2);
                acc[3][1] = _mm512_dpbusd_epi32(acc[3][1], y1, u3);
                acc[0][2] = _mm512_dpbusd_epi32(acc[0][2], y2, u0);
                acc[1][2] = _mm512_dpbusd_epi32(acc[1][2], y2, u1);
                acc[2][2] = _mm512_dpbusd_epi32(acc[2][2], y2, u2);
                acc[3][2] = _mm512_dpbusd_epi32(acc[3][2], y2, u3);
                acc[0][3] = _mm512_dpbusd_epi32(acc[0][3], y3, u0);
                acc[1][3] = _mm512_dpbusd_epi32(acc[1][3], y3, u1);
                acc[2][3] = _mm512_dpbusd_epi32(acc[2][3], y3, u2);
                acc[3][3] = _mm512_dpbusd_epi32(acc[3][3], y3, u3);
            }
            for(int t = 0; t < nt; t++){
                float as = a->sc[t0 + t];
                int d0 = _mm512_reduce_add_epi32(acc[0][t]) - 128 * m0;
                int d1 = _mm512_reduce_add_epi32(acc[1][t]) - 128 * m1;
                int d2 = _mm512_reduce_add_epi32(acc[2][t]) - 128 * m2;
                int d3 = _mm512_reduce_add_epi32(acc[3][t]) - 128 * m3;
                float *yp = Y + (size_t)(t0 + t) * rows + r;
                yp[0] = (float)d0 * s0 * as;
                yp[1] = (float)d1 * s1 * as;
                yp[2] = (float)d2 * s2 * as;
                yp[3] = (float)d3 * s3 * as;
            }
        }
    }
    for(; r < r1; r++){
        const int8_t *w = e->w + (size_t)r * cols;
        const float s = e->sc[r];
        const int32_t ms = e->wsum[r];
        for(int t0 = 0; t0 < nb; t0 += 4){
            int nt = nb - t0; if(nt > 4) nt = 4;
            __m512i acc[4];
            for(int t = 0; t < 4; t++) acc[t] = _mm512_setzero_si512();
            for(int c = 0; c < cols; c += 64){
                __m512i u = _mm512_loadu_si512((const void *)(w + c));
                for(int t = 0; t < nt; t++){
                    __m512i y = _mm512_loadu_si512((const void *)(a->q + (size_t)(t0 + t) * cols + c));
                    acc[t] = _mm512_dpbusd_epi32(acc[t], y, u);
                }
            }
            for(int t = 0; t < nt; t++){
                int d = _mm512_reduce_add_epi32(acc[t]) - 128 * ms;
                Y[(size_t)(t0 + t) * rows + r] = (float)d * s * a->sc[t0 + t];
            }
        }
    }
}
#else
static void mt_i8_free_all(void){}
int mt_ref_i8_warm(const void *W, unsigned type, int rows, int cols){
    (void)W; (void)type; (void)rows; (void)cols; return 0;
}
#endif

static uint8_t *g_act_buf[2] = {NULL, NULL};
static size_t g_act_cap[2] = {0, 0};
static uint8_t *act_buf_ensure(int slot, size_t need){
    if(need > g_act_cap[slot]){
        uint8_t *p = (uint8_t*)realloc(g_act_buf[slot], need);
        if(!p) return NULL;
        g_act_buf[slot] = p; g_act_cap[slot] = need;
    }
    return g_act_buf[slot];
}
static void act_buf_trim(void){
    for(int i = 0; i < 2; i++)
        if(g_act_cap[i] > (64u << 20)){ free(g_act_buf[i]); g_act_buf[i] = NULL; g_act_cap[i] = 0; }
}
static int mt_ref_matmul_i8(const void *W, unsigned type, const float *X, float *Y,
                            int batch, int rows, int cols);

typedef struct { const void *e; const void *a; float *Y; int rows; } mt_i8job;

#if defined(__x86_64__) || defined(__i386__)
static void mt_i8_range(void *ctx, int tid, int b0, int b1){
    (void)tid;
    mt_i8job *j = (mt_i8job *)ctx;
    int r0 = b0 * 4, r1 = b1 * 4;
    if(r1 > j->rows) r1 = j->rows;
    if(r0 >= r1) return;
    mt_i8_rows((const mt_i8ent *)j->e, (const mt_i8act *)j->a, j->Y, r0, r1);
}
#endif

static int mt_ref_matmul_i8(const void *W, unsigned type, const float *X, float *Y,
                            int batch, int rows, int cols){
#if !defined(__x86_64__) && !defined(__i386__)
    (void)W; (void)type; (void)X; (void)Y; (void)batch; (void)rows; (void)cols;
    return -1;
#else
    if(batch < 2 || (cols & 63) || rows < 4) return -1;
    mt_i8ent *e = mt_i8_get(W, type, rows, cols);
    if(!e) return -1;
    uint8_t *q = act_buf_ensure(0, (size_t)batch * (size_t)cols);
    float *as = i8_as_ensure((size_t)batch);
    if(!q || !as) return -1;
    for(int b = 0; b < batch; b++)
        mt_i8_quant_row(X + (size_t)b * cols, q + (size_t)b * cols, &as[b], cols);
    mt_i8act act = { q, as, batch, cols };
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    int nblk = (rows + 3) / 4;
    if(nt > nblk) nt = nblk;
    if(nt <= 1){
        mt_i8_rows(e, &act, Y, 0, rows);
    } else {
        mt_i8job job = { e, &act, Y, rows };
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(nblk, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_i8_range;
            tk[i].gctx = &job;
            tk[i].gbegin = start;
            tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    return 0;
#endif
}

typedef struct { const void *e1; const void *e2; const void *a; float *Y1; float *Y2; int rows; } mt_i8pjob;

#if defined(__x86_64__) || defined(__i386__)
static void mt_i8p_range(void *ctx, int tid, int b0, int b1){
    (void)tid;
    mt_i8pjob *j = (mt_i8pjob *)ctx;
    int r0 = b0 * 4, r1 = b1 * 4;
    if(r1 > j->rows) r1 = j->rows;
    if(r0 >= r1) return;
    mt_i8_rows((const mt_i8ent *)j->e1, (const mt_i8act *)j->a, j->Y1, r0, r1);
    mt_i8_rows((const mt_i8ent *)j->e2, (const mt_i8act *)j->a, j->Y2, r0, r1);
}
#endif

int mt_ref_matmul_i8_pair(const void *W1, const void *W2, unsigned type,
                          const float *X, float *Y1, float *Y2,
                          int batch, int rows, int cols){
#if !defined(__x86_64__) && !defined(__i386__)
    (void)W1; (void)W2; (void)type; (void)X; (void)Y1; (void)Y2;
    (void)batch; (void)rows; (void)cols;
    return -1;
#else
    if(batch < 2 || (cols & 63) || rows < 4) return -1;
    mt_i8ent *e1 = mt_i8_get(W1, type, rows, cols);
    if(!e1) return -1;
    mt_i8ent *e2 = mt_i8_get(W2, type, rows, cols);
    if(!e2) return -1;
    uint8_t *q = act_buf_ensure(0, (size_t)batch * (size_t)cols);
    float *as = i8_as_ensure((size_t)batch);
    if(!q || !as) return -1;
    for(int b = 0; b < batch; b++)
        mt_i8_quant_row(X + (size_t)b * cols, q + (size_t)b * cols, &as[b], cols);
    mt_i8act act = { q, as, batch, cols };
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    int nblk = (rows + 3) / 4;
    if(nt > nblk) nt = nblk;
    if(nt <= 1){
        mt_i8_rows(e1, &act, Y1, 0, rows);
        mt_i8_rows(e2, &act, Y2, 0, rows);
    } else {
        mt_i8pjob job = { e1, e2, &act, Y1, Y2, rows };
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(nblk, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_i8p_range;
            tk[i].gctx = &job;
            tk[i].gbegin = start;
            tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    return 0;
#endif
}

typedef struct {
    const void *W;
    unsigned    type;
    const float *X;
    float      *Y;
    int         b_start, b_end;
    int         r_start, r_end;
    int         rows, cols;
    int         blck, tsz, nblk;
    const block_q8_K *ak;
    const block_q8_0 *a0;
    int         use_deq;   /* prefill: dequantize each weight row once, reuse */
    float      *rbuf;      /* scratch row buffer for use_deq (owned by caller) */
    const uint8_t *x8q;
    const float   *x8s;
} mt_mm_task;

/* Prefill: dequantize one weight row into `rbuf` and reuse it for every token
   in the batch.  The per-token q8 path above re-unpacks the same row once per
   token, which makes batched prefill only ~1.3x faster than decoding. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
static double g_mmp[3];
static int g_mmp_on = -1;
static double mt_now(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e3+ts.tv_nsec/1e6; }
static void mt_mmp_dump(void){
    if(g_mmp_on == 1) fprintf(stderr,"[mmp] dq %.0f ms  dot %.0f ms  store %.0f ms\n",g_mmp[0],g_mmp[1],g_mmp[2]);
}

static void mt_mm_worker_dequant(mt_mm_task *t){
    const int cols = t->cols;
    float *rb = (float*)malloc((size_t)cols * sizeof(float));
    if(!rb){
        /* Rare: block-wise fallback with a small stack buffer. */
        if(t->blck <= 0 || t->blck > 256) return;
        float tmp[256];
        for(int r = t->r_start; r < t->r_end; r++){
            const uint8_t *row = (const uint8_t*)t->W + (size_t)r * (size_t)t->nblk * (size_t)t->tsz;
            for(int b = t->b_start; b < t->b_end; b++) t->Y[(size_t)b * t->rows + r] = 0.f;
            for(int blk = 0; blk < t->nblk; blk++){
                mt_dequantize_row(t->type, row + (size_t)blk * t->tsz, tmp, t->blck);
                int off = blk * t->blck;
                for(int b = t->b_start; b < t->b_end; b++){
                    const float *xp = t->X + (size_t)b * cols + off;
                    float acc = 0.f;
                    for(int j = 0; j < t->blck; j++) acc += tmp[j] * xp[j];
                    t->Y[(size_t)b * t->rows + r] += acc;
                }
            }
        }
        return;
    }
    const int avx = mt_x86_avx2();
    if(g_mmp_on < 0){ const char*e=getenv("MT_MMPROF"); g_mmp_on = e?1:0; if(g_mmp_on) atexit(mt_mmp_dump); }
    for(int r = t->r_start; r < t->r_end; r++){
        const uint8_t *row = (const uint8_t*)t->W + (size_t)r * (size_t)t->nblk * (size_t)t->tsz;
        double _t0 = g_mmp_on ? mt_now() : 0;

        mt_dequantize_row_neon(t->type, row, rb, cols);
        double _t1 = g_mmp_on ? mt_now() : 0;
        for(int b = t->b_start; b < t->b_end; b++){
            const float *xp = t->X + (size_t)b * cols;
            float s;
            if(avx){
                s = mt_dot_f32_avx2(rb, xp, cols);
            }
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
            else if(1){ s = mt_dot_f32_neon(rb, xp, cols); }
#endif
            else {
                float s0=0.f,s1=0.f,s2=0.f,s3=0.f; int i=0;
                for(; i + 4 <= cols; i += 4){
                    s0 += rb[i]*xp[i];   s1 += rb[i+1]*xp[i+1];
                    s2 += rb[i+2]*xp[i+2]; s3 += rb[i+3]*xp[i+3];
                }
                for(; i < cols; i++) s0 += rb[i]*xp[i];
                s = (s0+s1) + (s2+s3);
            }
            t->Y[(size_t)b * t->rows + r] = s;
        }
        if(g_mmp_on){ g_mmp[0] += _t1-_t0; g_mmp[1] += mt_now()-_t1; }
    }
    free(rb);
}

static void mt_mm_worker_range(mt_mm_task *t){

    if(t->use_deq){ mt_mm_worker_dequant(t); return; }
    const uint8_t *W = t->W;
    int nblk_ = t->nblk, tsz_ = t->tsz, rows_ = t->rows;

    if(t->ak || t->a0){
        static int _ch4 = -1, _ch5 = -1;
        if(_ch4 < 0){ const char *e = getenv("MT_MMCH4"); _ch4 = e ? atoi(e) : 32; }
        if(_ch5 < 0){ const char *e = getenv("MT_MMCH5"); _ch5 = e ? atoi(e) : 12; }
        int ch = t->ak ? _ch4 : _ch5;
        if(ch < 2) ch = 2;
        if(t->b_end - t->b_start > ch){
            mt_mm_task sub = *t;
            for(int c0 = t->b_start; c0 < t->b_end; c0 += ch){
                sub.b_start = c0;
                sub.b_end = (c0 + ch < t->b_end) ? c0 + ch : t->b_end;
                mt_mm_worker_range(&sub);
            }
            return;
        }
    }
    if(t->ak || t->a0){
        int nq = t->b_end - t->b_start;

        if(t->ak && t->type == MT_GGML_TYPE_Q3_K && nq > 1 && nq <= 32){
            const block_q8_K *av[32];
            float res[32];
            for(int b = 0; b < nq; b++)
                av[b] = t->ak + (size_t)(t->b_start + b) * (size_t)nblk_;
            for(int r = t->r_start; r < t->r_end; r++){
                const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR) && !defined(MT_MM_NO_ILP)

                mt_vec_dot_q3_K_q8_K_multi_ilp((const block_q3_K*)row, av, nq, nblk_, res);
#else
                mt_vec_dot_q3_K_q8_K_multi((const block_q3_K*)row, av, nq, nblk_, res);
#endif
                for(int b = 0; b < nq; b++)
                    t->Y[(size_t)(t->b_start + b) * rows_ + r] = res[b];
            }
            return;
        }
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
        static int _arm_multi = -1;
        if(_arm_multi < 0){ const char *e = getenv("MT_NO_MULTI"); _arm_multi = e ? atoi(e) : 0; }
        if(!_arm_multi && t->ak && nq > 1 && nq <= 32 &&
           (t->type == MT_GGML_TYPE_Q4_K || t->type == MT_GGML_TYPE_Q6_K ||
            t->type == MT_DX4K_TYPE)){
            const block_q8_K *av[32];
            float res[32];
            for(int b = 0; b < nq; b++)
                av[b] = t->ak + (size_t)(t->b_start + b) * (size_t)nblk_;
            for(int r = t->r_start; r < t->r_end; r++){
                const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                if(t->type == MT_GGML_TYPE_Q6_K)
                    mt_vec_dot_q6_K_q8_K_multi((const block_q6_K*)row, av, nq, nblk_, res);
                else
                    mt_vec_dot_q4_K_q8_K_multi((const block_q4_K*)row, av, nq, nblk_, res);
                for(int b = 0; b < nq; b++)
                    t->Y[(size_t)(t->b_start + b) * rows_ + r] = res[b];
            }
            return;
        }

        if(t->ak && t->type == MT_GGML_TYPE_Q3_K && nq == 1 &&
           (t->r_end - t->r_start) >= 2){
            const block_q8_K *av = t->ak + (size_t)t->b_start * (size_t)nblk_;
            float *out = t->Y + (size_t)t->b_start * (size_t)rows_;
            int r = t->r_start;

            for(; r + 3 < t->r_end; r += 4){
                const uint8_t *row0 = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                const uint8_t *row1 = row0 + (size_t)nblk_ * (size_t)tsz_;
                const uint8_t *row2 = row1 + (size_t)nblk_ * (size_t)tsz_;
                const uint8_t *row3 = row2 + (size_t)nblk_ * (size_t)tsz_;
                float a0, a1, a2, a3;
                mt_vec_dot_q3_K_q8_K_4row_neon((const block_q3_K*)row0,
                                               (const block_q3_K*)row1,
                                               (const block_q3_K*)row2,
                                               (const block_q3_K*)row3,
                                               av, nblk_, &a0, &a1, &a2, &a3);
                out[r] = a0; out[r+1] = a1; out[r+2] = a2; out[r+3] = a3;
            }
            for(; r + 1 < t->r_end; r += 2){
                const uint8_t *row0 = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                const uint8_t *row1 = row0 + (size_t)nblk_ * (size_t)tsz_;
                float o0, o1;
                mt_vec_dot_q3_K_q8_K_2row_neon((const block_q3_K*)row0,
                                              (const block_q3_K*)row1,
                                              av, nblk_, &o0, &o1);
                out[r] = o0; out[r+1] = o1;
            }
            if(r < t->r_end)
                out[r] = vec_dot_dispatch(W + (size_t)r * (size_t)nblk_ * (size_t)tsz_,
                                          t->type, av, NULL, nblk_);
            return;
        }
#endif

        static int _multi_env = -1;
        if(_multi_env < 0){ const char *e = getenv("MT_NO_MULTI"); _multi_env = e ? atoi(e) : 0; }
        if(t->x8q && t->ak && nq >= 1 && nq <= 32 &&
           (t->type == MT_GGML_TYPE_Q4_K || t->type == MT_GGML_TYPE_Q6_K)){
            const block_q8_K *ap[32];
            float res[32];
            for(int b = 0; b < nq; b++)
                ap[b] = t->ak + (size_t)(t->b_start + b) * (size_t)nblk_;
            int done = 1;
            for(int r = t->r_start; r < t->r_end; r++){
                const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                if(!mt_x8_row_k(t->type, t->x8q + (size_t)r * (size_t)nblk_ * 256u, row,
                                t->x8s + (size_t)r * (size_t)nblk_ * 64u,
                                (const void *const *)ap, nq, nblk_, res)){ done = 0; break; }
                for(int b = 0; b < nq; b++)
                    t->Y[(size_t)(t->b_start + b) * rows_ + r] = res[b];
            }
            if(done) return;
        }
        if(!_multi_env && t->ak && nq >= 2 && nq <= 32 &&
           (t->type == MT_GGML_TYPE_Q4_K || t->type == MT_GGML_TYPE_Q6_K)){
            const block_q8_K *ap[32];
            float res[32];
            for(int b = 0; b < nq; b++)
                ap[b] = t->ak + (size_t)(t->b_start + b) * (size_t)nblk_;
            {
                const mt_k16ent *ke = mt_k16_get(W, t->type, rows_, nblk_);
                if(ke && nq >= 4){
                    float kr[512];
                    int ra = (t->r_start + 15) & ~15;
                    if(ra > t->r_end) ra = t->r_end;
                    int r = t->r_start;
                    for(; r < ra; r++){
                        const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                        for(int b = 0; b < nq; b++)
                            t->Y[(size_t)(t->b_start + b) * rows_ + r] =
                                vec_dot_dispatch(row, t->type,
                                    t->ak + (size_t)(t->b_start + b) * (size_t)nblk_, NULL, nblk_);
                    }
                    for(; r + 15 < t->r_end; r += 16){
                        const size_t gi = (size_t)(r / 16);
                        int nt = mt_k16_row4(t->type, ke->q + gi * (size_t)nblk_ * (size_t)ke->qpb,
                                             ke->sc + gi * (size_t)nblk_ * (size_t)ke->spb,
                                             ap, nq, nblk_, kr);
                        if(nt < 4) break;
                        for(int b = 0; b < nt; b++)
                            for(int i = 0; i < 16; i++)
                                t->Y[(size_t)(t->b_start + b) * rows_ + r + i] = kr[b*16 + i];
                        for(int b = nt; b < nq; b++)
                            for(int i = 0; i < 16; i++){
                                const uint8_t *row = W + (size_t)(r + i) * (size_t)nblk_ * (size_t)tsz_;
                                t->Y[(size_t)(t->b_start + b) * rows_ + r + i] =
                                    vec_dot_dispatch(row, t->type,
                                        t->ak + (size_t)(t->b_start + b) * (size_t)nblk_, NULL, nblk_);
                            }
                    }
                    for(; r < t->r_end; r++){
                        const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                        for(int b = 0; b < nq; b++)
                            t->Y[(size_t)(t->b_start + b) * rows_ + r] =
                                vec_dot_dispatch(row, t->type,
                                    t->ak + (size_t)(t->b_start + b) * (size_t)nblk_, NULL, nblk_);
                    }
                    return;
                }
            }
            int done = 1;
            for(int r = t->r_start; r < t->r_end; r++){
                const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                static int _noq4v = -1;
                if(_noq4v < 0){ const char *e = getenv("MT_USE_Q4V"); _noq4v = e ? !atoi(e) : 1; }
                if(!_noq4v && t->type == MT_GGML_TYPE_Q4_K && mt_q4v_row(row, ap, nq, nblk_, res)){
                } else if(!mt_mm_multi_row_k(t->type, row, ap, nq, nblk_, res)){ done = 0; break; }
                for(int b = 0; b < nq; b++)
                    t->Y[(size_t)(t->b_start + b) * rows_ + r] = res[b];
            }
            if(done) return;
        }
        if(!_multi_env && t->a0 && !t->ak && nq >= 2 &&
           (t->type == MT_GGML_TYPE_Q5_0 || t->type == MT_GGML_TYPE_Q8_0)){
            const block_q8_0 *ap[64];
            if(nq <= 64){
                float *asc = (float*)malloc((size_t)nq * (size_t)nblk_ * sizeof(float));
                if(asc){
                    float *res = (float*)malloc((size_t)nq * sizeof(float));
                    if(res){
                        for(int b = 0; b < nq; b++)
                            ap[b] = t->a0 + (size_t)(t->b_start + b) * (size_t)nblk_;

                        for(int b = 0; b < nq; b++)
                            for(int i = 0; i < nblk_; i++)
                                asc[(size_t)b * nblk_ + i] = fp16_to_fp32(ap[b][i].d);
                        void *vh = (t->type == MT_GGML_TYPE_Q5_0)
                            ? mt_q5v_prepare(ap, asc, nq, nblk_) : NULL;
                        int done = 1;
                        for(int r = t->r_start; r < t->r_end; r++){
                            const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
                            if(vh && mt_q5v_rows(vh, row, res)){
                            } else if(!mt_mm_multi_row(t->type, row, ap, asc, nq, nblk_, res)){
                                done = 0; break;
                            }
                            for(int b = 0; b < nq; b++)
                                t->Y[(size_t)(t->b_start + b) * rows_ + r] = res[b];
                        }
                        mt_q5v_free(vh);
                        free(res);
                        if(done){ free(asc); return; }
                    }
                    free(asc);
                }
            }
        }
        for(int r = t->r_start; r < t->r_end; r++){
            const uint8_t *row = W + (size_t)r * (size_t)nblk_ * (size_t)tsz_;
            if(t->ak){
                for(int b = t->b_start; b < t->b_end; b++)
                    t->Y[(size_t)b * rows_ + r] =
                        vec_dot_dispatch(row, t->type, t->ak + (size_t)b * nblk_, NULL, nblk_);
            } else {
                for(int b = t->b_start; b < t->b_end; b++)
                    t->Y[(size_t)b * rows_ + r] =
                        vec_dot_dispatch(row, t->type, NULL, t->a0 + (size_t)b * nblk_, nblk_);
            }
        }
        return;
    }
    float buf[256];
    int b0 = t->b_start, b1 = t->b_end;
    int nb = b1 - b0;
    if(nb <= 0) return;
    for(int r = t->r_start; r < t->r_end; r++){
        const uint8_t *row = W + (size_t)r * t->nblk * t->tsz;
        for(int b = b0; b < b1; b++)
            t->Y[(size_t)b * t->rows + r] = 0;
        for(int blk = 0; blk < t->nblk; blk++){
            mt_dequantize_row_neon(t->type, row + (size_t)blk * t->tsz, buf, t->blck);
            int off = blk * t->blck;
            for(int b = b0; b < b1; b++){
                const float *xp = t->X + (size_t)b * t->cols + off;
                float *yp = &t->Y[(size_t)b * t->rows + r];
                float acc = *yp;
                for(int j = 0; j < t->blck; j++) acc += buf[j] * xp[j];
                *yp = acc;
            }
        }
    }
}

typedef struct {
    const uint8_t *W; unsigned type;
    const float *X; float *Y;
    int batch, rows, cols, blck, tsz, nblk;
} mt_blk_job;

static inline float mt_dotf_blk(const float *a, const float *b, int n){
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
    return mt_dot_f32_neon(a, b, n);
#elif defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()) return mt_dot_f32_avx2(a, b, n);

#endif
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
    float s0=0.f,s1=0.f,s2=0.f,s3=0.f; int i=0;
    for(; i+4<=n; i+=4){ s0+=a[i]*b[i]; s1+=a[i+1]*b[i+1]; s2+=a[i+2]*b[i+2]; s3+=a[i+3]*b[i+3]; }
    for(; i<n; i++) s0+=a[i]*b[i];
    return (s0+s1)+(s2+s3);
#endif
}
static void mt_blk_range(void *ctx, int tid, int r0, int r1){
    (void)tid;
    mt_blk_job *j = (mt_blk_job*)ctx;
    float tmp[256];

    enum { BLK_RT = 32 };
    float acc[BLK_RT][64];
    for(int rt = r0; rt < r1; rt += BLK_RT){
        int rn = r1 - rt; if(rn > BLK_RT) rn = BLK_RT;
        const int wide = (j->batch > 64);
        if(!wide){
            for(int i = 0; i < rn; i++)
                for(int b = 0; b < j->batch; b++) acc[i][b] = 0.f;
        } else {
            for(int i = 0; i < rn; i++)
                for(int b = 0; b < j->batch; b++) j->Y[(size_t)b * j->rows + rt + i] = 0.f;
        }
        for(int blk = 0; blk < j->nblk; blk++){
            const int off = blk * j->blck;
            for(int i = 0; i < rn; i++){
                const uint8_t *row = j->W + (size_t)(rt + i) * (size_t)j->nblk * (size_t)j->tsz;
                mt_dequantize_row_neon(j->type, row + (size_t)blk * j->tsz, tmp, j->blck);
                if(!wide){
                    for(int b = 0; b < j->batch; b++)
                        acc[i][b] += mt_dotf_blk(tmp, j->X + (size_t)b * j->cols + off, j->blck);
                } else {
                    for(int b = 0; b < j->batch; b++)
                        j->Y[(size_t)b * j->rows + rt + i] +=
                            mt_dotf_blk(tmp, j->X + (size_t)b * j->cols + off, j->blck);
                }
            }
        }
        if(!wide){
            for(int i = 0; i < rn; i++)
                for(int b = 0; b < j->batch; b++) j->Y[(size_t)b * j->rows + rt + i] = acc[i][b];
        }
    }
}

typedef struct {
    const uint8_t *W; unsigned type; float *Y;
    int rows, nblk, tsz, nq;
    const block_q8_K *av[32];
} mt_qk_job;

static void mt_qk_range(void *ctx, int tid, int r0, int r1){
    (void)tid;
    mt_qk_job *j = (mt_qk_job*)ctx;
    float res[32];
    for(int r = r0; r < r1; r++){
        const uint8_t *row = j->W + (size_t)r * (size_t)j->nblk * (size_t)j->tsz;
        if(!mt_mm_multi_row_k(j->type, row, j->av, j->nq, j->nblk, res)) return;
        for(int b = 0; b < j->nq; b++) j->Y[(size_t)b * j->rows + r] = res[b];
    }
}

int mt_ref_matmul_blk(const void *W, unsigned type, const float *X, float *Y,
                      int batch, int rows, int cols){
    if(!W || !X || !Y || batch <= 0 || rows <= 0 || cols <= 0) return -1;
    int blck = mt_type_blck(type), tsz = mt_type_size(type);
    if(blck <= 0 || blck > 256 || tsz <= 0 || cols % blck) return -1;
    int nblk = cols / blck;
    static int no_qk = -1;
    if(no_qk < 0) no_qk = getenv("MT_NO_QK") ? 1 : 0;
    if(mt_x86_avx2() && !no_qk && batch >= 2 && batch <= 32 && blck == 256 &&
       (type == MT_GGML_TYPE_Q4_K || type == MT_GGML_TYPE_Q6_K)){
        block_q8_K *ak = (block_q8_K*)malloc((size_t)batch * (size_t)nblk * sizeof(block_q8_K));
        if(ak){
            for(int b = 0; b < batch; b++)
                mt_quantize_row_q8_K(X + (size_t)b * cols, ak + (size_t)b * nblk, cols);
            mt_qk_job qj;
            memset(&qj, 0, sizeof(qj));
            qj.W = (const uint8_t*)W; qj.type = type; qj.Y = Y;
            qj.rows = rows; qj.nblk = nblk; qj.tsz = tsz; qj.nq = batch;
            for(int b = 0; b < batch; b++) qj.av[b] = ak + (size_t)b * nblk;
            mt_pool_init(g_want_threads);
            int nq_nt = g_want_threads;
            if(nq_nt < 1) nq_nt = 1;
            if(nq_nt > g_nworkers + 1) nq_nt = g_nworkers + 1;
            if(rows < nq_nt * 8) nq_nt = rows / 8;
            if(nq_nt < 1) nq_nt = 1;
            if(nq_nt == 1){
                mt_qk_range(&qj, 0, 0, rows);
            } else {
                mt_mv_task tk[MT_MAX_WORKERS];
                int cnts_[MT_MAX_WORKERS];
                mt_split_rows(rows, nq_nt, cnts_);
                int st = 0;
                for(int i = 0; i < nq_nt; i++){
                    memset(&tk[i], 0, sizeof(tk[i]));
                    tk[i].gfn = mt_qk_range; tk[i].gctx = &qj;
                    tk[i].gbegin = st; tk[i].gend = st + cnts_[i];
                    st += cnts_[i];
                }
                mt_pool_run(tk, nq_nt);
            }
            free(ak);
            return 0;
        }
    }
    mt_blk_job job = { (const uint8_t*)W, type, X, Y, batch, rows, cols, blck, tsz, nblk };
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    if(rows < nt * 8) nt = rows / 8;
    if(nt < 1) nt = 1;
    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    if(nt == 1){
        mt_blk_range(&job, 0, 0, rows);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_blk_range; tk[i].gctx = &job;
            tk[i].gbegin = start; tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    return 0;
}

typedef struct {
    const uint8_t    *blob; size_t group;
    const block_q8_0 *a; const float *ad; int astride;
    int nblk, batch, rows; float *Y;
} mt_i4mm_job;

static void mt_i4mm_range(void *ctx, int tid, int g0, int g1){
    (void)tid;
    mt_i4mm_job *j = (mt_i4mm_job*)ctx;
    for(int g = g0; g < g1; g++){
        const uint8_t *wp = j->blob + (size_t)g * j->group;
        for(int t0 = 0; t0 < j->batch; t0 += 4){
            int nt = j->batch - t0; if(nt > 4) nt = 4;
            float o[4][4];
            if(nt == 4){
                mt_dot_q4r4_q8_0_b4(wp, j->a + (size_t)t0 * j->astride,
                                    j->ad + (size_t)t0 * j->astride, j->nblk, j->astride, o);
            } else {
                for(int t = 0; t < nt; t++)
                    mt_dot_q4r4_q8_0(wp, j->a + (size_t)(t0 + t) * j->astride,
                                     j->ad + (size_t)(t0 + t) * j->astride, j->nblk, o[t]);
            }
            for(int t = 0; t < nt; t++){
                float *yp = j->Y + (size_t)(t0 + t) * j->rows;
                for(int k = 0; k < 4; k++){
                    int r = g * 4 + k;
                    if(r < j->rows) yp[r] = o[t][k];
                }
            }
        }
    }
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
typedef struct {
    const uint8_t *W; size_t rowb;
    const block_q8_0 *a; const float *ad; int astride;
    int nblk, batch, rows; float *Y;
} mt_t8_job;

static void mt_t8_range(void *ctx, int tid, int r0, int r1){
    (void)tid;
    mt_t8_job *j = (mt_t8_job*)ctx;
    for(int r = r0; r < r1; r++){
        const uint8_t *wr = j->W + (size_t)r * j->rowb;
        for(int t0 = 0; t0 < j->batch; t0 += 8){
            int nt = j->batch - t0; if(nt > 8) nt = 8;
            float o[8];
            if(nt == 8){
                mt_dot_q5_0_q8_0_t8(wr, j->a + (size_t)t0 * j->astride,
                                    j->ad + (size_t)t0 * j->astride, j->nblk, j->astride, o);
            } else {
                for(int t = 0; t < nt; t++){
                    const block_q8_0 *at = j->a + (size_t)(t0 + t) * j->astride;
                    const block_q5_0 *w = (const block_q5_0*)wr;
                    float acc = 0.f;
                    for(int i = 0; i < j->nblk; i++)
                        acc += mt_vec_dot_q5_0_q8_0_neon(w + i, at + i, 1);
                    o[t] = acc;
                }
            }
            for(int t = 0; t < nt; t++)
                j->Y[(size_t)(t0 + t) * j->rows + r] = o[t];
        }
    }
}
#endif

int mt_ref_matmul_q5_0_t8(const void *W, const float *X, float *Y,
                          int batch, int rows, int cols){
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
    (void)W;(void)X;(void)Y;(void)batch;(void)rows;(void)cols; return -1;
#else
    if(!W || batch <= 0 || rows <= 0 || cols <= 0) return -1;
    if(cols % 32) return -1;
    int nblk = cols / 32;
    block_q8_0 *a = (block_q8_0*)malloc((size_t)batch * nblk * sizeof(block_q8_0));
    float *ad = (float*)malloc((size_t)batch * nblk * sizeof(float));
    if(!a || !ad){ free(a); free(ad); return -1; }
    for(int b = 0; b < batch; b++){
        mt_quantize_row_q8_0(X + (size_t)b * cols, a + (size_t)b * nblk, cols);
        for(int i = 0; i < nblk; i++) ad[(size_t)b * nblk + i] = fp16_to_fp32(a[(size_t)b * nblk + i].d);
    }
    {
        static int logged = 0;
        if(!logged){ logged = 1;
            mt_log_emit("[q5t8] prefill batch kernel: q5_0 8 token x 1 row\n"); }
    }
    mt_t8_job job = { (const uint8_t*)W, (size_t)nblk * 22, a, ad, nblk, nblk, batch, rows, Y };
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(rows < nt * 8) nt = rows / 8;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;

    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    if(nt == 1){
        mt_t8_range(&job, 0, 0, rows);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(rows, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_t8_range; tk[i].gctx = &job;
            tk[i].gbegin = start; tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    free(a); free(ad);
    return 0;
#endif
}

typedef struct {
    const uint8_t *blob; size_t group;
    const block_q8_0 *a; const float *ad; int astride;
    int nblk, batch, rows; float *Y;
} mt_q5n4mm_job;

static void mt_q5n4mm_range(void *ctx, int tid, int g0, int g1){
    (void)tid;
    mt_q5n4mm_job *j = (mt_q5n4mm_job*)ctx;
    for(int g = g0; g < g1; g++){
        const uint8_t *wp = j->blob + (size_t)g * j->group;
        for(int t0 = 0; t0 < j->batch; t0 += 4){
            int nt = j->batch - t0; if(nt > 4) nt = 4;
            float o[4][4];
            if(nt == 4){
                mt_dot_q5n4_q8_0_b4(wp, j->a + (size_t)t0 * j->astride,
                                    j->ad + (size_t)t0 * j->astride, j->nblk, j->astride, o);
            } else {
                for(int t = 0; t < nt; t++)
                    mt_dot_q5n4_q8_0(wp, j->a + (size_t)(t0 + t) * j->astride,
                                     j->ad + (size_t)(t0 + t) * j->astride, j->nblk, o[t]);
            }
            for(int t = 0; t < nt; t++){
                float *yp = j->Y + (size_t)(t0 + t) * j->rows;
                for(int k = 0; k < 4; k++){
                    int r = g * 4 + k;
                    if(r < j->rows) yp[r] = o[t][k];
                }
            }
        }
    }
}

int mt_ref_matmul_q5n4(const void *blob, size_t group_bytes, const float *X, float *Y,
                       int batch, int rows, int cols){
    if(!blob || batch <= 0 || rows <= 0 || cols <= 0) return -1;
    if(cols % 32 || rows % 4) return -1;
    int nblk = cols / 32;
    block_q8_0 *a = (block_q8_0*)malloc((size_t)batch * nblk * sizeof(block_q8_0));
    float *ad = (float*)malloc((size_t)batch * nblk * sizeof(float));
    if(!a || !ad){ free(a); free(ad); return -1; }
    for(int b = 0; b < batch; b++){
        mt_quantize_row_q8_0(X + (size_t)b * cols, a + (size_t)b * nblk, cols);
        for(int i = 0; i < nblk; i++) ad[(size_t)b * nblk + i] = fp16_to_fp32(a[(size_t)b * nblk + i].d);
    }
    {
        static int logged = 0;
        if(!logged){ logged = 1;
            mt_log_emit("[q5n4] prefill batch kernel: q5_0 4 token x 4 row\n"); }
    }
    mt_q5n4mm_job job = { (const uint8_t*)blob, group_bytes, a, ad, nblk, nblk, batch, rows, Y };
    int ngroups = rows / 4;
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(ngroups < nt * 8) nt = ngroups / 8;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;

    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    if(nt == 1){
        mt_q5n4mm_range(&job, 0, 0, ngroups);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(ngroups, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_q5n4mm_range; tk[i].gctx = &job;
            tk[i].gbegin = start; tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    free(a); free(ad);
    return 0;
}

int mt_ref_matmul_int4(const void *blob, size_t group_bytes, const float *X, float *Y,
                       int batch, int rows, int cols){
    if(!blob || batch <= 0 || rows <= 0 || cols <= 0) return -1;
    if(cols % 32 || rows % 4) return -1;
    int nblk = cols / 32;
    if((size_t)batch > (size_t)-1 / ((size_t)nblk * sizeof(block_q8_0))) return -1;
    block_q8_0 *a = (block_q8_0*)malloc((size_t)batch * nblk * sizeof(block_q8_0));
    float *ad = (float*)malloc((size_t)batch * nblk * sizeof(float));
    if(!a || !ad){ free(a); free(ad); return -1; }
    for(int b = 0; b < batch; b++){
        mt_quantize_row_q8_0(X + (size_t)b * cols, a + (size_t)b * nblk, cols);
        for(int i = 0; i < nblk; i++) ad[(size_t)b * nblk + i] = fp16_to_fp32(a[(size_t)b * nblk + i].d);
    }
    static int logged = 0;
    if(!logged){ logged = 1;
        mt_log_emit("[q4r] prefill batch kernel: int4 4 token x 4 row\n"); }
    mt_i4mm_job job = { (const uint8_t*)blob, group_bytes, a, ad, nblk, nblk, batch, rows, Y };
    int ngroups = rows / 4;
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(ngroups < nt * 8) nt = ngroups / 8;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;

    struct timespec _q0, _q1; clock_gettime(CLOCK_MONOTONIC, &_q0);
    if(nt == 1){
        mt_i4mm_range(&job, 0, 0, ngroups);
    } else {
        mt_mv_task tk[MT_MAX_WORKERS];
        int cnts_[MT_MAX_WORKERS];
        mt_split_rows(ngroups, nt, cnts_);
        int start = 0;
        for(int i = 0; i < nt; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_i4mm_range; tk[i].gctx = &job;
            tk[i].gbegin = start; tk[i].gend = start + cnts_[i];
            start += cnts_[i];
        }
        mt_pool_run(tk, nt);
    }
    clock_gettime(CLOCK_MONOTONIC, &_q1);
    g_t_mv += (_q1.tv_sec - _q0.tv_sec) * 1e3 + (_q1.tv_nsec - _q0.tv_nsec) / 1e6;
    free(a); free(ad);
    return 0;
}

static void mt_mm_slice_fn(void *ctx, int tid, int begin, int end);

static int mt_ref_matmul_impl(const void *W, unsigned type,
                   const float *X, float *Y,
                   int batch, int rows, int cols){
    if(batch <= 0 || rows <= 0 || cols <= 0) return -1;
    if(!W || !X || !Y) return -1;

    if(batch == 1){
        if(mt_ref_matvec_quant(W, type, X, Y, rows, cols) == 0) return 0;
        int _blck = mt_type_blck(type);
        int _tsz  = mt_type_size(type);
        if(_blck<=0 || _tsz<=0 || cols % _blck != 0) return -1;
        if((size_t)rows > (size_t)-1 / (size_t)cols) return -1;
        size_t _n = (size_t)rows * cols;
        if(_n > (size_t)-1 / sizeof(float)) return -1;
        float *_w = malloc(_n * sizeof(float));
        if(!_w) return -1;
        if(mt_dequantize_row(type, W, _w, (int64_t)_n)!=0){ free(_w); return -1; }
        mt_ref_matvec(_w, X, Y, rows, cols);
        free(_w);
        return 0;
    }
    int blck = mt_type_blck(type);
    int tsz = mt_type_size(type);
    if(blck <= 0 || tsz <= 0){
        for(int b=0;b<batch;b++)
            for(int r=0;r<rows;r++){
                float acc=0;
                for(int c=0;c<cols;c++) acc += X[(size_t)b*cols+c] * ((const float*)W)[(size_t)r*cols+c];
                Y[(size_t)b*rows+r] = acc;
            }
        return 0;
    }
    if(cols % blck != 0) return -1;
    if(batch >= 2 && mt_ref_matmul_i8(W, type, X, Y, batch, rows, cols) == 0) return 0;
    int nblk = cols / blck;
    if(nblk <= 0) return -1;

    block_q8_K *ak = NULL;
    block_q8_0 *a0 = NULL;
    /* Prefill batches are faster when each weight row is dequantized once and
       reused for every token; each worker allocates its own row buffer. */

    static int _deq_env = -1;
#if defined(__x86_64__) || defined(__i386__)
    if(_deq_env < 0){ const char *e = getenv("MT_USE_DEQ"); _deq_env = e ? atoi(e) : 0; }
#else

    if(_deq_env < 0){ const char *e = getenv("MT_USE_DEQ"); _deq_env = e ? atoi(e) : 1; }
#endif
    const int use_deq = (_deq_env && batch >= 4 && blck > 0 && tsz > 0 && cols > 0);
    if(use_deq){
        /* nothing else to prepare */
    } else if(blck == 256 || mt_dx_is(type)){
        if((size_t)batch > (size_t)-1 / ((size_t)nblk * sizeof(block_q8_K))) return -1;
        ak = (block_q8_K*)act_buf_ensure(0, (size_t)batch * nblk * sizeof(block_q8_K));
        if(!ak) return -1;
        mt_act_q8k_pad(X, batch, cols, nblk, (block_q8_K*)ak);
    } else if(blck == 32){
        if((size_t)batch > (size_t)-1 / ((size_t)nblk * sizeof(block_q8_0))) return -1;
        a0 = (block_q8_0*)act_buf_ensure(1, (size_t)batch * nblk * sizeof(block_q8_0));
        if(!a0) return -1;
        for(int b=0;b<batch;b++) mt_quantize_row_q8_0(X + (size_t)b*cols, a0 + (size_t)b*nblk, cols);
    }

    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(rows < nt) nt = rows;
    static int par_min = -1;
    if(par_min < 0){ const char *e = getenv("MT_PAR_MIN"); par_min = e ? atoi(e) : 0; }
    if(par_min > 0 && rows < par_min) nt = 1;

    if(nt == 1){
        mt_mm_task t;
        memset(&t, 0, sizeof(t));
        t.W=W; t.type=type; t.X=X; t.Y=Y;
        t.b_start=0; t.b_end=batch;
        t.r_start=0; t.r_end=rows;
        t.rows=rows; t.cols=cols; t.blck=blck; t.tsz=tsz; t.nblk=nblk;
        t.ak=ak; t.a0=a0;
        t.use_deq = use_deq;
        { const mt_x8ent *xe = mt_x8_get(W, type, rows, nblk);
          if(xe){ t.x8q = xe->q; t.x8s = xe->sc; } }
        mt_mm_worker_range(&t);
        act_buf_trim();
        return 0;
    }

    mt_mm_task tk[MT_MAX_WORKERS];
    mt_mv_task tasks[MT_MAX_WORKERS];
    int cnts_[MT_MAX_WORKERS];
    const mt_x8ent *xent = mt_x8_get(W, type, rows, nblk);
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    mt_split_rows(rows, nt, cnts_);
    int start = 0;
    memset(tk, 0, sizeof(tk));
    memset(tasks, 0, sizeof(tasks));
    for(int i=0;i<nt;i++){
        int cnt = cnts_[i];
        tk[i].W=W; tk[i].type=type; tk[i].X=X; tk[i].Y=Y;
        tk[i].b_start=0; tk[i].b_end=batch;
        tk[i].r_start=start; tk[i].r_end=start+cnt;
        tk[i].rows=rows; tk[i].cols=cols;
        tk[i].blck=blck; tk[i].tsz=tsz; tk[i].nblk=nblk;
        tk[i].ak=ak; tk[i].a0=a0;
        tk[i].use_deq = use_deq;
        tk[i].x8q = xent ? xent->q : NULL;
        tk[i].x8s = xent ? xent->sc : NULL;
        tasks[i].gfn = mt_mm_slice_fn;
        tasks[i].gctx = &tk[i];
        tasks[i].gbegin = i;
        tasks[i].gend = i + 1;
        start += cnt;
    }
    mt_pool_run(tasks, nt);
    act_buf_trim();
    return 0;
}

#ifdef MT_PF_PROF
double g_mm_ms   = 0.0;
int    g_mm_prof = 0;
#endif

int mt_ref_matmul(const void *W, unsigned type, const float *X, float *Y,
                   int batch, int rows, int cols){
#ifdef MT_PF_PROF
    if(!g_mm_prof){
        return mt_ref_matmul_impl(W, type, X, Y, batch, rows, cols);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = mt_ref_matmul_impl(W, type, X, Y, batch, rows, cols);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_mm_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    return rc;
#else
    return mt_ref_matmul_impl(W, type, X, Y, batch, rows, cols);
#endif
}

static void mt_mm_slice_fn(void *ctx, int tid, int begin, int end){
    (void)tid; (void)begin; (void)end;
    mt_mm_worker_range((mt_mm_task *)ctx);
}

typedef struct { mt_mm_task a, b; } mt_pair_ctx;

typedef struct { int nj; mt_mm_task t[4]; } mt_multi_ctx;

static void mt_multi_slice(void *ctx, int tid, int begin, int end){
    (void)tid; (void)begin; (void)end;
    mt_multi_ctx *p = (mt_multi_ctx *)ctx;
    for(int i = 0; i < p->nj; i++) mt_mm_worker_range(&p->t[i]);
}

int mt_ref_matmul_multi(const mt_mm_job *jobs, int nj, const float *X, int batch){
    if(!jobs || nj < 1 || nj > 3 || !X || batch <= 0) return -1;
    int cols = jobs[0].cols;
    if(cols <= 0) return -1;
    for(int i = 0; i < nj; i++){
        if(!jobs[i].W || !jobs[i].Y || jobs[i].cols != cols || jobs[i].rows <= 0) return -1;
        int b = mt_type_blck(jobs[i].type);
        if(b != 32 && b != 256) return -1;
    }
    if(batch >= 2){
        int i = 0;
        for(; i < nj; i++)
            if(mt_ref_matmul_i8(jobs[i].W, jobs[i].type, X, jobs[i].Y,
                                batch, jobs[i].rows, cols) != 0) break;
        if(i == nj) return 0;
    }
    const block_q8_K *ak[3] = {NULL, NULL, NULL};
    const block_q8_0 *a0[3] = {NULL, NULL, NULL};
    int alias_k = -1, alias_0 = -1;
    for(int i = 0; i < nj; i++){
        int blck = mt_type_blck(jobs[i].type);
        int nblk = cols / blck;
        if(blck == 256){
            if(alias_k >= 0){ ak[i] = ak[alias_k]; continue; }
            ak[i] = (const block_q8_K*)act_buf_ensure(0, (size_t)batch * nblk * sizeof(block_q8_K));
            if(!ak[i]) goto fail;
            for(int b=0;b<batch;b++) mt_quantize_row_q8_K(X + (size_t)b*cols, (block_q8_K*)ak[i] + (size_t)b*nblk, cols);
            alias_k = i;
        } else {
            if(alias_0 >= 0){ a0[i] = a0[alias_0]; continue; }
            a0[i] = (const block_q8_0*)act_buf_ensure(1, (size_t)batch * nblk * sizeof(block_q8_0));
            if(!a0[i]) goto fail;
            for(int b=0;b<batch;b++) mt_quantize_row_q8_0(X + (size_t)b*cols, (block_q8_0*)a0[i] + (size_t)b*nblk, cols);
            alias_0 = i;
        }
    }
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    int maxrows = 0;
    for(int i = 0; i < nj; i++) if(jobs[i].rows > maxrows) maxrows = jobs[i].rows;
    if(nt > maxrows) nt = maxrows;
    mt_multi_ctx ctx[MT_MAX_WORKERS];
    mt_mv_task tasks[MT_MAX_WORKERS];
    memset(ctx, 0, sizeof(ctx));
    memset(tasks, 0, sizeof(tasks));
    int real_n = 0;
    for(int i = 0; i < nt; i++){
        ctx[i].nj = nj;
        int ok = 0;
        for(int j = 0; j < nj; j++){
            int blck = mt_type_blck(jobs[j].type);
            int nblk = cols / blck;
            int per = jobs[j].rows / nt, rem = jobs[j].rows % nt;
            int st = 0;
            for(int q2 = 0; q2 < i; q2++) st += per + (q2 < rem ? 1 : 0);
            int cnt = per + (i < rem ? 1 : 0);
            mt_mm_task *t = &ctx[i].t[j];
            t->W = jobs[j].W; t->type = jobs[j].type; t->X = X; t->Y = jobs[j].Y;
            t->b_start = 0; t->b_end = batch;
            t->r_start = st; t->r_end = st + cnt;
            t->rows = jobs[j].rows; t->cols = cols;
            t->blck = blck; t->tsz = mt_type_size(jobs[j].type); t->nblk = nblk;
            t->ak = ak[j]; t->a0 = a0[j];
            if(cnt > 0) ok = 1;
        }
        if(ok){
            tasks[real_n].gfn = mt_multi_slice;
            tasks[real_n].gctx = &ctx[i];
            tasks[real_n].gbegin = i;
            tasks[real_n].gend = i + 1;
            real_n++;
        }
    }
    if(real_n > 0) mt_pool_run(tasks, real_n);
    act_buf_trim();
    return 0;
fail:
    act_buf_trim();
    return -1;
}


static void mt_pair_slice(void *ctx, int tid, int begin, int end){
    (void)tid; (void)begin; (void)end;
    mt_pair_ctx *p = (mt_pair_ctx *)ctx;
    mt_mm_worker_range(&p->a);
    mt_mm_worker_range(&p->b);
}

int mt_ref_matmul_pair(const void *W1, const void *W2, unsigned type,
                       const float *X, float *Y1, float *Y2,
                       int batch, int rows, int cols){
    if(batch <= 0 || rows <= 0 || cols <= 0) return -1;
    if(!W1 || !W2 || !X || !Y1 || !Y2) return -1;
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck <= 0 || tsz <= 0 || cols % blck != 0) return -1;
    int nblk = cols / blck;
    block_q8_K *ak = NULL;
    block_q8_0 *a0 = NULL;
    if(blck == 256 || mt_dx_is(type)){
        ak = (block_q8_K*)act_buf_ensure(0, (size_t)batch * nblk * sizeof(block_q8_K));
        if(!ak) return -1;
        mt_act_q8k_pad(X, batch, cols, nblk, (block_q8_K*)ak);
    } else if(blck == 32){
        a0 = (block_q8_0*)act_buf_ensure(1, (size_t)batch * nblk * sizeof(block_q8_0));
        if(!a0) return -1;
        for(int b=0;b<batch;b++) mt_quantize_row_q8_0(X + (size_t)b*cols, a0 + (size_t)b*nblk, cols);
    }
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(rows < nt) nt = rows;
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    int cnts_[MT_MAX_WORKERS];
    mt_split_rows(rows, nt, cnts_);
    mt_pair_ctx ctx[MT_MAX_WORKERS];
    mt_mv_task tasks[MT_MAX_WORKERS];
    memset(ctx, 0, sizeof(ctx));
    memset(tasks, 0, sizeof(tasks));
    int start = 0;
    for(int i=0;i<nt;i++){
        int cnt = cnts_[i];
        ctx[i].a.W = W1; ctx[i].a.type = type; ctx[i].a.X = X; ctx[i].a.Y = Y1;
        ctx[i].a.b_start = 0; ctx[i].a.b_end = batch;
        ctx[i].a.r_start = start; ctx[i].a.r_end = start + cnt;
        ctx[i].a.rows = rows; ctx[i].a.cols = cols;
        ctx[i].a.blck = blck; ctx[i].a.tsz = tsz; ctx[i].a.nblk = nblk;
        ctx[i].a.ak = ak; ctx[i].a.a0 = a0;
        ctx[i].b.W = W2; ctx[i].b.type = type; ctx[i].b.X = X; ctx[i].b.Y = Y2;
        ctx[i].b.b_start = 0; ctx[i].b.b_end = batch;
        ctx[i].b.r_start = start; ctx[i].b.r_end = start + cnt;
        ctx[i].b.rows = rows; ctx[i].b.cols = cols;
        ctx[i].b.blck = blck; ctx[i].b.tsz = tsz; ctx[i].b.nblk = nblk;
        ctx[i].b.ak = ak; ctx[i].b.a0 = a0;
        tasks[i].gfn = mt_pair_slice;
        tasks[i].gctx = &ctx[i];
        tasks[i].gbegin = i;
        tasks[i].gend = i + 1;
        start += cnt;
    }
    mt_pool_run(tasks, nt);
    act_buf_trim();
    return 0;
}

static void mt_warm_body(void *ctx, int tid, int begin, int end){
    (void)ctx; (void)tid;
    volatile double s = 0.0;
    for(int i = begin; i < end; i++) s += (double)(i & 1023) * 1e-9;
    (void)s;
}

void mt_ref_warmup(int threads, int ms){
    if(threads < 1) threads = 1;
    if(threads > MT_MAX_WORKERS) threads = MT_MAX_WORKERS;
    mt_pool_init(threads);
    int n = threads;
    if(n < 1) n = 1;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double el = 0;
    while(el < (double)ms){
        mt_mv_task tk[MT_MAX_WORKERS];
        int per = 40000;
        for(int i = 0; i < n; i++){
            memset(&tk[i], 0, sizeof(tk[i]));
            tk[i].gfn = mt_warm_body;
            tk[i].gctx = NULL;
            tk[i].gbegin = i * per;
            tk[i].gend = (i + 1) * per;
        }
        mt_pool_run(tk, n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        el = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    }
}
