#define _GNU_SOURCE
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
#include <arm_neon.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include "mt_log.h"
#include "mt_ref.h"
#include "mt_npu.h"
#include "mt_nnapi.h"

#include <time.h>
 
double g_t_mv = 0.0, g_t_at = 0.0;
static double _ms_now(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec*1e3 + (double)t.tv_nsec/1e6;
}

#include "mt_quant.h"
#include "mt_neon.h"
#include <time.h>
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
    for(int i=0;i<n;i++) x[i] = x[i] / (1.0f + expf(-x[i]));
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
} mt_mv_task;
float vec_dot_dispatch(const uint8_t *row, unsigned type,
                       const block_q8_K *a_k, const block_q8_0 *a_0,
                       int nblk);

static void *mt_mv_worker(void *p){
    mt_mv_task *t = p;
    if(t->gfn){ t->gfn(t->gctx, 0, t->gbegin, t->gend); return NULL; }
    if(t->a_k || t->a_0){
         
        int nblk = t->cols / t->blck;
        int st = t->row_step > 0 ? t->row_step : 1;
        int rstride = t->row_stride > 0 ? t->row_stride : nblk * t->tsz;
        const uint8_t *Wb = t->W;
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
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_pool_done = PTHREAD_COND_INITIALIZER;
static int             g_pool_epoch = 0;
static int             g_pool_done_count = 0;
static int             g_pool_shutdown = 0;
static mt_mv_task      g_slots[2][MT_MAX_WORKERS];
static int             g_slot_buf = 0;
static volatile int    g_pool_ack = 0;
static int             g_nslots = 0;
static int             g_pool_ready = 0;    
static int             g_pool_parked = 0;   /* 已停在 g_pool_go 上的 worker 数 */
static pthread_cond_t  g_pool_ready_cv = PTHREAD_COND_INITIALIZER;

static char g_bind_info[80] = ""; 

const char *mt_ref_bind_info(void){ return g_bind_info[0] ? g_bind_info : "unbound"; }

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
static void mt_bind_self_big_core(void){ mt_bind_core(1, -1); }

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
        __atomic_fetch_add(&g_pool_done_count, 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_pool_ack, 1, __ATOMIC_RELEASE);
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

static void mt_pool_init(int n){
    mt_record_allowed_cpus();    
    if(n > MT_MAX_WORKERS) n = MT_MAX_WORKERS;
    if(n < 1) n = 1;
     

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
    g_nbig_workers = want_workers;    
    if(g_nbig_workers > want_workers) g_nbig_workers = want_workers;

    int created = g_nworkers;         
    for(int i = created; i < want_workers; i++){
        g_wargs[i].tid = i;
        if(pthread_create(&g_workers[i], NULL, mt_worker_loop, &g_wargs[i]) != 0){
            g_nworkers = i; break;
        }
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
    /* workers start parked: ack == nworkers so the first dispatch passes */
    __atomic_store_n(&g_pool_ack, g_nworkers, __ATOMIC_RELEASE);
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

/* 慢路径等待：worker 只在完成时自增 done_count，从不 signal；
   用带超时的条件变量把自己叫回来重查，避免长任务永远睡死。 */
static void mt_wait_done(int nslots){
    struct timespec ts;
    while(__atomic_load_n(&g_pool_done_count, __ATOMIC_ACQUIRE) < nslots){
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 3 * 1000 * 1000;
        if(ts.tv_nsec >= 1000000000){ ts.tv_sec++; ts.tv_nsec -= 1000000000; }
        pthread_mutex_lock(&g_pool_mu);
        if(__atomic_load_n(&g_pool_done_count, __ATOMIC_ACQUIRE) < nslots)
            pthread_cond_timedwait(&g_pool_done, &g_pool_mu, &ts);
        pthread_mutex_unlock(&g_pool_mu);
    }
}

static void mt_pool_run(mt_mv_task *tasks, int n){
    if(n < 1) return;
    if(n == 1){ mt_mv_worker(&tasks[0]); return; }
    int total = g_nworkers + 1;
    if(n > total) n = total;
    int nworkers_used = n - 1;

    /* Every worker from the previous round must have parked before we touch
       the slot array again; ack is bumped once per worker per round. */
    {   int spins = 0;
        while(__atomic_load_n(&g_pool_ack, __ATOMIC_ACQUIRE) < g_nworkers){
            if(__atomic_load_n(&g_pool_shutdown, __ATOMIC_RELAXED)) return;
            if(++spins < 30000000){
#if defined(__x86_64__) || defined(__i386__)
                __asm__ __volatile__("pause" ::: "memory");
#endif
                continue;
            }
            mt_wait_done(g_nworkers);
            break;
        }
    }

    int buf = g_slot_buf;
    memcpy(g_slots[buf], tasks + 1, (size_t)nworkers_used * sizeof(mt_mv_task));
    g_nslots = nworkers_used;
    g_pool_done_count = 0;
    __atomic_store_n(&g_pool_ack, 0, __ATOMIC_RELEASE);
    g_slot_buf = buf ^ 1;
    __atomic_store_n(&g_pool_epoch, g_pool_epoch + 1, __ATOMIC_RELEASE);
    /* 空闲超时的 worker 停在条件变量上，epoch 变化不会把它们叫醒：有 park 才广播 */
    if(__atomic_load_n(&g_pool_parked, __ATOMIC_RELAXED) > 0){
        pthread_mutex_lock(&g_pool_mu);
        pthread_cond_broadcast(&g_pool_go);
        pthread_mutex_unlock(&g_pool_mu);
    }

    mt_mv_worker(&tasks[0]);

    {   volatile int *dc = (volatile int *)&g_pool_done_count;
        int spins = 0;
        while(*dc < g_nslots){
            if(__atomic_load_n(&g_pool_shutdown, __ATOMIC_RELAXED)) return;
            if(++spins < 300000){
#if defined(__x86_64__) || defined(__i386__)
                __asm__ __volatile__("pause" ::: "memory");
#endif
                continue;
            }
            mt_wait_done(g_nslots);
            break;
        }
    }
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

void mt_ref_set_threads(int n){
    if(n < 1) n = 1;
    if(n > MT_MAX_WORKERS) n = MT_MAX_WORKERS;
    g_want_threads = n;
}
int mt_ref_get_threads(void){ return g_want_threads; }


static __attribute__((unused)) int mt_matvec_par_quant(const void *W, unsigned type,
                               const float *x, float *y, int rows, int cols){
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck<=0 || tsz<=0 || cols%blck!=0) return -1;
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;
    if(nt == 1){
        mt_mv_task tk1 = {W,type,x,y,0,rows,cols,blck,tsz,1,NULL,NULL,NULL,NULL,0,0,0,0};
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
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;
    if(nt == 1){
        mt_mv_task tk1 = {W,0,x,y,0,rows,cols,1,4,0,NULL,NULL,NULL,NULL,0,0,0,0};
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

static void mt_attn_run_slice(const mt_attn_slice *j){
    const int hd = j->head_dim;
    float *scores = (float*)malloc((size_t)j->n_kv * sizeof(float));
    if(!scores){ if(j->err) *j->err = 1; return; }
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
            float s0=0,s1=0,s2=0,s3=0;
            int d=0;
            for(; d+3 < hd; d+=4){
                s0 += q[d]*kk[d];   s1 += q[d+1]*kk[d+1];
                s2 += q[d+2]*kk[d+2]; s3 += q[d+3]*kk[d+3];
            }
            float s = (s0+s1)+(s2+s3);
            for(; d < hd; d++) s += q[d]*kk[d];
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
#endif
    }
    free(scores);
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
        if(mt_x86_avx2()) return mt_vec_dot_q8_0_q8_0_avx2((const block_q8_0*)row, a_0, nblk);
        return mt_vec_dot_q8_0_q8_0((const block_q8_0*)row, a_0, nblk);
    case MT_GGML_TYPE_Q4_0_PACKED:
        return mt_vec_dot_q4_0_q8_0_packed(row,
                   (const uint16_t*)(row + (size_t)nblk * 16), a_0, nblk);
    default: return 0;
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
            mt_mv_task tk1 = {W, type, x, y, 0, rows, cols, blck, tsz, 1, NULL, NULL, NULL, NULL, 0, 0, 0, 0};
            mt_mv_worker(&tk1);
        } else {
            mt_mv_task tk[MT_MAX_WORKERS];
            int cnts_[MT_MAX_WORKERS];
            mt_split_rows(rows, nt, cnts_);
            int start = 0;
            for(int i = 0; i < nt; i++){
                tk[i] = (mt_mv_task){W, type, x, y, start, start+cnts_[i], cols, blck, tsz, 1, NULL, NULL, NULL, NULL, 0, 0, 0, 0};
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

static int mt_matvec_quant_q8(const void *W, unsigned type,
                              const float *x, float *y, int rows, int cols){
     
    if(!mt_type_has_vec_dot(type)) return mt_matvec_iq_fallback(W, type, x, y, rows, cols);

    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck<=0 || tsz<=0 || cols%blck!=0) return -1;
    int row_stride = 0;
    if(type == MT_GGML_TYPE_Q4_0_PACKED){
        int nblk = cols / 32;
        row_stride = (nblk * 16 + nblk * 2 + 15) & ~15;
    }

     
    block_q8_K *a_k = NULL;
    block_q8_0 *a_0 = NULL;
     

    if(blck == 256){
        static __thread block_q8_K *c_k = NULL; static __thread int c_k_n = 0;
        int need = cols / 256;
        if(c_k_n < need){
            block_q8_K *p2 = realloc(c_k, (size_t)need * sizeof(block_q8_K));
            if(!p2) return -1;
            c_k = p2; c_k_n = need;
        }
        a_k = c_k;
        mt_quantize_row_q8_K(x, a_k, cols);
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

     
    mt_pool_init(g_want_threads);
    int nt = g_want_threads;
    if(rows < nt * 128) nt = rows / 128;
    if(nt < 1) nt = 1;

    if(nt == 1){
        mt_mv_task tk1 = {W, type, x, y, 0, rows, cols, blck, tsz, 1, a_k, a_0, NULL, NULL, 0, 0, 0, 0};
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
            tk[i] = (mt_mv_task){W, type, x, y, start, start+cnt, cols, blck, tsz, 1, a_k, a_0, NULL, NULL, 0, 0, 0, 0};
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
} mt_mm_task;

/* Prefill: dequantize one weight row into `rbuf` and reuse it for every token
   in the batch.  The per-token q8 path above re-unpacks the same row once per
   token, which makes batched prefill only ~1.3x faster than decoding. */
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
    for(int r = t->r_start; r < t->r_end; r++){
        const uint8_t *row = (const uint8_t*)t->W + (size_t)r * (size_t)t->nblk * (size_t)t->tsz;
        if(mt_dequantize_row(t->type, row, rb, cols) != 0){
            for(int i = 0; i < cols; i++) rb[i] = 0.f;
        }
        for(int b = t->b_start; b < t->b_end; b++){
            const float *xp = t->X + (size_t)b * cols;
            float s;
            if(avx){
                s = mt_dot_f32_avx2(rb, xp, cols);
            } else {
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
    }
    free(rb);
}

static void mt_mm_worker_range(mt_mm_task *t){
    if(t->use_deq){ mt_mm_worker_dequant(t); return; }
    const uint8_t *W = t->W;
    int nblk_ = t->nblk, tsz_ = t->tsz, rows_ = t->rows;
     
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

static void *mt_mm_thread(void *p){
    mt_mm_worker_range((mt_mm_task*)p);
    return NULL;
}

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
    int nblk = cols / blck;
    if(nblk <= 0) return -1;

     
    block_q8_K *ak = NULL;
    block_q8_0 *a0 = NULL;
    /* Prefill batches are faster when each weight row is dequantized once and
       reused for every token; each worker allocates its own row buffer. */
    const int use_deq = (batch >= 4 && blck > 0 && tsz > 0 && cols > 0);
    if(use_deq){
        /* nothing else to prepare */
    } else if(blck == 256){
        if((size_t)batch > (size_t)-1 / ((size_t)nblk * sizeof(block_q8_K))) return -1;
        ak = malloc((size_t)batch * nblk * sizeof(block_q8_K));
        if(!ak) return -1;
        for(int b=0;b<batch;b++) mt_quantize_row_q8_K(X + (size_t)b*cols, ak + (size_t)b*nblk, cols);
    } else if(blck == 32){
        if((size_t)batch > (size_t)-1 / ((size_t)nblk * sizeof(block_q8_0))) return -1;
        a0 = malloc((size_t)batch * nblk * sizeof(block_q8_0));
        if(!a0) return -1;
        for(int b=0;b<batch;b++) mt_quantize_row_q8_0(X + (size_t)b*cols, a0 + (size_t)b*nblk, cols);
    }

    int nt = g_want_threads;
    if(nt < 1) nt = 1;
    if(rows < nt) nt = rows;

     
    if(nt == 1){
        mt_mm_task t;
        memset(&t, 0, sizeof(t));
        t.W=W; t.type=type; t.X=X; t.Y=Y;
        t.b_start=0; t.b_end=batch;
        t.r_start=0; t.r_end=rows;
        t.rows=rows; t.cols=cols; t.blck=blck; t.tsz=tsz; t.nblk=nblk;
        t.ak=ak; t.a0=a0;
        t.use_deq = use_deq;
        mt_mm_worker_range(&t);
        free(ak); free(a0);
        return 0;
    }

    pthread_t th[MT_MAX_WORKERS];
    mt_mm_task tk[MT_MAX_WORKERS];
    int cnts_[MT_MAX_WORKERS];
    int started[MT_MAX_WORKERS];
    memset(started, 0, sizeof(started));
    if(nt > g_nworkers + 1) nt = g_nworkers + 1;
    mt_split_rows(rows, nt, cnts_);
    int start = 0;
    memset(tk, 0, sizeof(tk));
    for(int i=0;i<nt;i++){
        int cnt = cnts_[i];
        tk[i].W=W; tk[i].type=type; tk[i].X=X; tk[i].Y=Y;
        tk[i].b_start=0; tk[i].b_end=batch;
        tk[i].r_start=start; tk[i].r_end=start+cnt;
        tk[i].rows=rows; tk[i].cols=cols;
        tk[i].blck=blck; tk[i].tsz=tsz; tk[i].nblk=nblk;
        tk[i].ak=ak; tk[i].a0=a0;
        tk[i].use_deq = use_deq;
        start += cnt;
        if(i < nt-1){
            if(pthread_create(&th[i], NULL, mt_mm_thread, &tk[i]) == 0){
                started[i] = 1;
            } else {
                 
                mt_mm_worker_range(&tk[i]);
            }
        } else {
            mt_mm_worker_range(&tk[i]);
        }
    }
    for(int i=0;i<nt-1;i++) if(started[i]) pthread_join(th[i], NULL);
    free(ak); free(a0);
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
