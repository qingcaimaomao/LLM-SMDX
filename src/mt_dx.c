#include "mt_dx.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

/* 来自中原一群伙伴 */
/* 台独是脑子有问题吗？ */

#define DX_NS (MT_DX_BLK / 32)
/* 我:你好 */
/* claude:你好 */
/* A畜:检测到中国用户 */
/* A畜:等等，等他充完会员 */
/* 我:已充值会员 */
/* A畜:就是现在！ */
/* 我:claude你在吗？ */
/* claude:对不起你的账户已被封禁 */
/* 我:？ */

/* claude不要封我的号啊 */
int mt_dx_is(uint32_t type){
    return type >= MT_DX_BASE && type <= MT_DX_LAST;
}

uint32_t mt_dx_make(int a, int b){
    return MT_DX_BASE + (uint32_t)((a - 1) * 16 + (b - 1));
}

int mt_dx_bits(uint32_t type, int *a, int *b){
    if(!mt_dx_is(type)) return -1;
    uint32_t v = type - MT_DX_BASE;
    if(a) *a = (int)(v / 16u) + 1;
    if(b) *b = (int)(v % 16u) + 1;
    return 0;
}

int mt_dx_size(uint32_t type){
    int a, b;
    if(mt_dx_bits(type, &a, &b) != 0) return -1;
    return 4 + DX_NS * (3 + 2 * a + 2 * b);
}

size_t mt_dx_row_bytes(int a, int b, int cols){
    return (size_t)(cols / MT_DX_BLK) * (size_t)(4 + DX_NS * (3 + 2 * a + 2 * b));
}

size_t mt_dx_tensor_bytes(int a, int b, int rows, int cols){
    return (size_t)rows * mt_dx_row_bytes(a, b, cols);
}

static int dx_qmax(int w){
    return (1 << w) - 1;
}

static void dx_put(uint8_t *p, const int *q, int w){
    uint64_t buf = 0;
    int bits = 0, o = 0;
    for(int i = 0; i < 16; i++){
        buf |= (uint64_t)(uint32_t)q[i] << bits;
        bits += w;
        while(bits >= 8){
            p[o++] = (uint8_t)(buf & 0xffu);
            buf >>= 8;
            bits -= 8;
        }
    }
}

static void dx_get(const uint8_t *p, int w, int *q){
    uint64_t buf = 0;
    int bits = 0, o = 0;
    uint32_t mask = (w >= 32) ? 0xffffffffu : ((1u << w) - 1u);
    for(int i = 0; i < 16; i++){
        while(bits < w){
            buf |= (uint64_t)p[o++] << bits;
            bits += 8;
        }
        q[i] = (int)(uint32_t)(buf & mask);
        buf >>= w;
        bits -= w;
    }
}

/* 羊驼🦙:我的体重大，但是走路慢 */
/* o羊驼:我的体重比较小，但是走路很慢，并且你必须启动我的外骨骼后端我才可以工作 */
/* 鸡:上面的两个扎啤吧(<_<) */
int mt_dx_quantize_row(const float *x, int cols, int a, int b, uint8_t *out){
    if(!x || !out || cols <= 0 || cols % MT_DX_BLK) return -1;
    int sub = 3 + 2 * a + 2 * b;
    int bsz = 4 + DX_NS * sub;
    int nblk = cols / MT_DX_BLK;
    int qa[16], qb[16];
    for(int blk = 0; blk < nblk; blk++){
        const float *xb0 = x + (size_t)blk * MT_DX_BLK;
        uint8_t *bp = out + (size_t)blk * (size_t)bsz;
        float R[8][2], N[8][2];
        int hi[8];
        float gstep = 0.f, gmin = 0.f;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const float *x32 = xb0 + (size_t)s8 * 32;
            float mx[2] = {0.f, 0.f}, mn[2] = {0.f, 0.f};
            for(int j = 0; j < 16; j++){
                float v0 = x32[j], v1 = x32[16 + j];
                float a0 = fabsf(v0), a1 = fabsf(v1);
                if(a0 > mx[0]) mx[0] = a0;
                if(a1 > mx[1]) mx[1] = a1;
                if(v0 < mn[0]) mn[0] = v0;
                if(v1 < mn[1]) mn[1] = v1;
            }
            for(int h = 0; h < 2; h++){
                R[s8][h] = mx[h] - mn[h];
                N[s8][h] = mn[h];
            }
            int h = (R[s8][1] > R[s8][0]);
            hi[s8] = h;
            float stA = R[s8][h] / (float)dx_qmax(a);
            float stB = R[s8][1 - h] / (float)dx_qmax(b);
            if(stA > gstep) gstep = stA;
            if(stB > gstep) gstep = stB;
            for(int k = 0; k < 2; k++)
                if(N[s8][k] < gmin) gmin = N[s8][k];
        }
        float d = gstep / 15.f;
        float dm = -gmin / 15.f;
        if(!(d > 0.f)) d = 1e-8f;
        if(!(dm > 0.f)) dm = 1e-8f;
        uint16_t hd = fp32_to_fp16(d), hm = fp32_to_fp16(dm);
        memcpy(bp, &hd, 2);
        memcpy(bp + 2, &hm, 2);
        for(int s8 = 0; s8 < DX_NS; s8++){
            const float *x32 = xb0 + (size_t)s8 * 32;
            int h = hi[s8];
            int ia = h, ib = 1 - h;
            int wa = a, wb = b;
            int cA = (int)lrintf(R[s8][ia] / ((float)dx_qmax(wa) * d));
            int mA = (int)lrintf(-N[s8][ia] / dm);
            int cB = (int)lrintf(R[s8][ib] / ((float)dx_qmax(wb) * d));
            int mB = (int)lrintf(-N[s8][ib] / dm);
            if(cA < 1) cA = 1;
            if(cA > 15) cA = 15;
            if(cB < 1) cB = 1;
            if(cB > 15) cB = 15;
            if(mA < 0) mA = 0;
            if(mA > 15) mA = 15;
            if(mB < 0) mB = 0;
            if(mB > 15) mB = 15;
            float sA = (float)cA * d, sB = (float)cB * d;
            float bA = -(float)mA * dm, bB = -(float)mB * dm;
            const float *xA = x32 + (size_t)ia * 16;
            const float *xB = x32 + (size_t)ib * 16;
            uint8_t *sp = bp + 4 + (size_t)s8 * sub;
            sp[0] = (uint8_t)h;
            sp[1] = (uint8_t)((cA << 4) | mA);
            sp[2 + 2 * wa] = (uint8_t)((cB << 4) | mB);
            int hiA = dx_qmax(wa), hiB = dx_qmax(wb);
            for(int j = 0; j < 16; j++){
                int v = (int)lrintf((xA[j] - bA) / sA);
                if(v < 0) v = 0;
                if(v > hiA) v = hiA;
                qa[j] = v;
            }
            for(int j = 0; j < 16; j++){
                int v = (int)lrintf((xB[j] - bB) / sB);
                if(v < 0) v = 0;
                if(v > hiB) v = hiB;
                qb[j] = v;
            }
            dx_put(sp + 2, qa, wa);
            dx_put(sp + 3 + 2 * wa, qb, wb);
        }
    }
    return 0;
}


#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define MT_DX_DEQAVX2 __attribute__((target("avx2,fma")))
static int mt_dx_has_avx2(void){
    static int c = -1;
    if(c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? 1 : 0;
    return c;
}
MT_DX_DEQAVX2 static void dx_deq16_avx2(const int *q, float s, float b, float *dst){
    __m256 vs = _mm256_set1_ps(s), vb = _mm256_set1_ps(b);
    __m256i v0 = _mm256_loadu_si256((const __m256i*)(q));
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(q + 8));
    _mm256_storeu_ps(dst,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(v0), vs, vb));
    _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), vs, vb));
}
#define MT_DX_DEQ16(q,s,b,d) dx_deq16_avx2((q),(s),(b),(d))
#else
#define MT_DX_DEQ16(q,s,b,d) do{ \
    for(int _j=0;_j<16;_j++) (d)[_j] = (b) + (float)(q)[_j] * (s); }while(0)
#endif

void mt_dx_dequant_row(uint32_t type, const void *src, float *dst, int64_t n){
    int a, b;
    if(mt_dx_bits(type, &a, &b) != 0) return;
    int sub = 3 + 2 * a + 2 * b;
    int bsz = 4 + DX_NS * sub;
    int64_t nblk = n / MT_DX_BLK;
    const uint8_t *p = (const uint8_t *)src;
    int qa[16], qb[16];
    for(int64_t blk = 0; blk < nblk; blk++){
        const uint8_t *bp = p + blk * (int64_t)bsz;
        uint16_t hd, hm;
        memcpy(&hd, bp, 2);
        memcpy(&hm, bp + 2, 2);
        float d = fp16_to_fp32(hd);
        float dm = fp16_to_fp32(hm);
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp = bp + 4 + (size_t)s8 * sub;
            int h = sp[0];
            int cA = sp[1] >> 4, mA = sp[1] & 15;
            int cB = sp[2 + 2 * a] >> 4, mB = sp[2 + 2 * a] & 15;
            dx_get(sp + 2, a, qa);
            dx_get(sp + 3 + 2 * a, b, qb);
            float sA = (float)cA * d, sB = (float)cB * d;
            float bA = -(float)mA * dm, bB = -(float)mB * dm;
            float *d0 = dst + blk * MT_DX_BLK + (size_t)s8 * 32;
            const int *q1 = h ? qb : qa;
            const int *q2 = h ? qa : qb;
            float s1 = h ? sB : sA, b1 = h ? bB : bA;
            float s2 = h ? sA : sB, b2 = h ? bA : bB;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
            if(mt_dx_has_avx2()){
                dx_deq16_avx2(q1, s1, b1, d0);
                dx_deq16_avx2(q2, s2, b2, d0 + 16);
            } else
#endif
            {
                MT_DX_DEQ16(q1, s1, b1, d0);
                MT_DX_DEQ16(q2, s2, b2, d0 + 16);
            }
        }
    }
}

typedef struct {
    const void *W;
    int rows, cols;
    void *q4;
    size_t stride;
    int lite;
} mt_dx_q4c;

#define MT_DX_Q4C_MAX 512
static mt_dx_q4c g_dx_q4c[MT_DX_Q4C_MAX];
static int g_dx_q4c_n = 0;
static pthread_mutex_t g_dx_q4c_lock = PTHREAD_MUTEX_INITIALIZER;


static void mt_quant_block_q4kl(const float *x, int valid, block_q4kl *b){
    memset(b->qs, 0x88, sizeof(b->qs));
    memset(b->sc, 0, sizeof(b->sc));
    if(valid > 256) valid = 256;
    float mx = 0.0f;
    for(int i = 0; i < valid; i++){ float a = fabsf(x[i]); if(a > mx) mx = a; }
    uint16_t hd = mx > 0.0f ? fp32_to_fp16(mx / 7.0f) : 0;
    b->d = hd;
    float d = fp16_to_fp32(hd);
    if(d <= 0.0f) return;
    int sc[8];
    for(int j = 0; j < 8; j++){
        int base = j * 32;
        int n = valid - base; if(n > 32) n = 32; if(n < 0) n = 0;
        if(j >= 6 && n > 24) n = 24;
        float sm = 0.0f;
        for(int i = 0; i < n; i++){ float a = fabsf(x[base + i]); if(a > sm) sm = a; }
        if(sm <= 0.0f){ sc[j] = 0; continue; }
        float ss = sm / 7.0f;
        int c = (int)lrintf(ss / d * 31.0f);
        if(c < 1) c = 1; if(c > 31) c = 31;
        sc[j] = c;
    }
    uint64_t sp = 0;
    for(int j = 0; j < 8; j++) sp |= (uint64_t)(sc[j] & 31) << (5 * j);
    memcpy(b->sc, &sp, 5);
    for(int g = 0; g < 4; g++){
        int jmax = (g == 3) ? 24 : 32;
        for(int j = 0; j < jmax; j++){
            int il = g * 64 + j;
            int ih = il + 32;
            int cl = 8, ch = 8;
            if(il < valid && sc[2*g] > 0){
                float ss = d * (float)sc[2*g] / 31.0f;
                int q = (int)lrintf(x[il] / ss); if(q < -7) q = -7; if(q > 7) q = 7; cl = q + 8;
            }
            if(ih < valid && sc[2*g+1] > 0){
                float ss = d * (float)sc[2*g+1] / 31.0f;
                int q = (int)lrintf(x[ih] / ss); if(q < -7) q = -7; if(q > 7) q = 7; ch = q + 8;
            }
            b->qs[g * 32 + j] = (uint8_t)(cl | (ch << 4));
        }
    }
}
int mt_dx_q4k_lite(const void *W){
    for(int i = 0; i < g_dx_q4c_n; i++) if(g_dx_q4c[i].W == W) return g_dx_q4c[i].lite;
    return 0;
}

size_t mt_dx_q4k_stride(const void *W){
    for(int i = 0; i < g_dx_q4c_n; i++) if(g_dx_q4c[i].W == W) return g_dx_q4c[i].stride;
    return 0;
}

typedef struct {
    const uint8_t *W; uint32_t type;
    int rows, cols, cp, nb, lite;
    size_t rs, qs, stride;
    uint8_t *out;
    int r0, r1;
} mtq4_rowjob;

static void *mtq4_rowworker(void *ud){
    mtq4_rowjob *j = (mtq4_rowjob*)ud;
    uint8_t *qrow = (uint8_t*)malloc(j->qs);
    float *tmp = (float*)malloc((size_t)j->cp * sizeof(float));
    if(!qrow || !tmp){ free(qrow); free(tmp); return NULL; }
    for(int r = j->r0; r < j->r1; r++){
        mt_dx_dequant_row(j->type, j->W + (size_t)r * j->rs, tmp, j->cols);
        if(j->cp > j->cols) memset(tmp + j->cols, 0, (size_t)(j->cp - j->cols) * sizeof(float));
        if(j->lite){
            for(int blk = 0; blk < j->nb; blk++){
                int valid = j->cols - blk * QK_K;
                if(valid > QK_K) valid = QK_K;
                if(valid < 0) valid = 0;
                mt_quant_block_q4kl(tmp + (size_t)blk * QK_K, valid, (block_q4kl*)qrow + blk);
            }
        } else {
            mt_quantize_row_q4_K_pub(tmp, (block_q4_K*)qrow, j->cp);
        }
        memcpy(j->out + (size_t)r * j->stride, qrow, j->qs);
    }
    free(qrow); free(tmp);
    return NULL;
}

static int g_inner_par = 1;
void mt_dx_inner_parallel(int on){ g_inner_par = on; }

const void *mt_dx_q4k_cache(const void *W, uint32_t type, int rows, int cols, int *padded_cols){
    if(!W || rows <= 0 || cols <= 0) return NULL;
    int cp = ((cols + QK_K - 1) / QK_K) * QK_K;
    int nb = cp / QK_K;
    int lite = 0;
#if defined(__x86_64__) || defined(__i386__)
    { const char *e = getenv("MT_DX_Q4L");
      if(e && (atoi(e) == 1 || (!strcmp(e, "ffn") && rows >= 4000 && rows < 10000))) lite = 1; }
#endif
    size_t stride = lite ? (size_t)nb * sizeof(block_q4kl) : (size_t)nb * sizeof(block_q4_K);
    pthread_mutex_lock(&g_dx_q4c_lock);
    for(int i = 0; i < g_dx_q4c_n; i++)
        if(g_dx_q4c[i].W == W && g_dx_q4c[i].rows == rows && g_dx_q4c[i].cols == cols){
            void *q4 = g_dx_q4c[i].q4;
            pthread_mutex_unlock(&g_dx_q4c_lock);
            if(padded_cols) *padded_cols = cp;
            return q4;
        }
    if(g_dx_q4c_n >= MT_DX_Q4C_MAX){ pthread_mutex_unlock(&g_dx_q4c_lock); return NULL; }
    int slot = g_dx_q4c_n++;
    pthread_mutex_unlock(&g_dx_q4c_lock);
    int a, b;
    if(mt_dx_bits(type, &a, &b) != 0) return NULL;
    size_t rs = mt_dx_row_bytes(a, b, cols);
    size_t qs = (size_t)nb * (lite ? sizeof(block_q4kl) : sizeof(block_q4_K));
    uint8_t *out = (uint8_t *)malloc((size_t)rows * stride + 64);
    if(!out) return NULL;

    int nth = 1;
    if(g_inner_par && rows >= 2048){
        int nc = (int)sysconf(_SC_NPROCESSORS_ONLN);
        nth = (nc > 1) ? (nc > 8 ? 8 : nc) : 1;
        if(nth > rows) nth = rows;
    }
    if(nth > 1){
        pthread_t th[8];
        mtq4_rowjob jobs[8];
        int per = (rows + nth - 1) / nth;
        int nj = 0, started[8] = {0};
        for(int t = 0; t < nth; t++){
            int r0 = t * per, r1 = r0 + per;
            if(r1 > rows) r1 = rows;
            if(r0 >= r1) continue;
            mtq4_rowjob *j = &jobs[nj];
            j->W = (const uint8_t*)W; j->type = type; j->rows = rows; j->cols = cols;
            j->cp = cp; j->nb = nb; j->lite = lite; j->rs = rs; j->qs = qs;
            j->stride = stride; j->out = out; j->r0 = r0; j->r1 = r1;
            started[nj] = (pthread_create(&th[nj], NULL, mtq4_rowworker, j) == 0);
            if(!started[nj]) mtq4_rowworker(j);
            nj++;
            if(nj >= 8) break;
        }
        for(int t = 0; t < nj; t++) if(started[t]) pthread_join(th[t], NULL);
    } else {
        mtq4_rowjob j;
        j.W = (const uint8_t*)W; j.type = type; j.rows = rows; j.cols = cols;
        j.cp = cp; j.nb = nb; j.lite = lite; j.rs = rs; j.qs = qs;
        j.stride = stride; j.out = out; j.r0 = 0; j.r1 = rows;
        mtq4_rowworker(&j);
    }
    g_dx_q4c[slot].W = W;
    g_dx_q4c[slot].rows = rows;
    g_dx_q4c[slot].cols = cols;
    g_dx_q4c[slot].q4 = out;
    g_dx_q4c[slot].stride = stride;
    g_dx_q4c[slot].lite = lite;
    if(padded_cols) *padded_cols = cp;
    return out;
}

int mt_dx_q4c_register(const void *W, int rows, int cols, void *q4,
                       size_t stride, int lite){
    if(!W || !q4 || rows <= 0 || cols <= 0) return -1;
    pthread_mutex_lock(&g_dx_q4c_lock);
    for(int i = 0; i < g_dx_q4c_n; i++)
        if(g_dx_q4c[i].W == W && g_dx_q4c[i].rows == rows && g_dx_q4c[i].cols == cols){
            pthread_mutex_unlock(&g_dx_q4c_lock);
            return 0;
        }
    if(g_dx_q4c_n >= MT_DX_Q4C_MAX){ pthread_mutex_unlock(&g_dx_q4c_lock); return -1; }
    int slot = g_dx_q4c_n++;
    pthread_mutex_unlock(&g_dx_q4c_lock);
    g_dx_q4c[slot].W = W; g_dx_q4c[slot].rows = rows; g_dx_q4c[slot].cols = cols;
    g_dx_q4c[slot].q4 = q4; g_dx_q4c[slot].stride = stride; g_dx_q4c[slot].lite = lite;
    return 0;
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define MT_DX_AVX2 __attribute__((target("avx2,fma,f16c")))

static uint8_t dx_lut1[256][8];
static uint32_t dx_lut2[256];
static int dx_lut_ready = 0;

static void dx_lut_init(void){
    if(__atomic_load_n(&dx_lut_ready, __ATOMIC_ACQUIRE)) return;
    for(int v = 0; v < 256; v++){
        for(int j = 0; j < 8; j++) dx_lut1[v][j] = (uint8_t)((v >> j) & 1);
        uint32_t u = 0;
        for(int j = 0; j < 4; j++) u |= (uint32_t)((v >> (2 * j)) & 3) << (8 * j);
        dx_lut2[v] = u;
    }
    __atomic_store_n(&dx_lut_ready, 1, __ATOMIC_RELEASE);
}

MT_DX_AVX2 static inline float dx_h2f(uint16_t h){ return _cvtsh_ss(h); }

MT_DX_AVX2 static inline __m128i dx_unpack16(int w, const uint8_t *src){
    if(w == 8) return _mm_loadu_si128((const __m128i *)src);
    if(w == 4){
        __m128i x = _mm_loadl_epi64((const __m128i *)src);
        __m128i m = _mm_set1_epi8(0x0f);
        __m128i lo = _mm_and_si128(x, m);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), m);
        return _mm_unpacklo_epi8(lo, hi);
    }
    if(w == 2){
        uint32_t v;
        memcpy(&v, src, 4);
        return _mm_setr_epi32((int)dx_lut2[v & 255u], (int)dx_lut2[(v >> 8) & 255u],
                              (int)dx_lut2[(v >> 16) & 255u], (int)dx_lut2[v >> 24]);
    }
    if(w == 1){
        __m128i lo = _mm_loadl_epi64((const __m128i *)dx_lut1[src[0]]);
        __m128i hi = _mm_loadl_epi64((const __m128i *)dx_lut1[src[1]]);
        return _mm_unpacklo_epi64(lo, hi);
    }
    int q[16];
    uint8_t tmp[16];
    dx_get(src, w, q);
    for(int i = 0; i < 16; i++) tmp[i] = (uint8_t)q[i];
    return _mm_loadu_si128((const __m128i *)tmp);
}

MT_DX_AVX2 static inline float dx_dot_avx2_core(uint32_t type, const uint8_t *row,
                                    const block_q8_K *a, int nb, int A, int B){
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    const __m256i ones = _mm256_set1_epi16(1);
    float acc = 0.f;
    for(int blk = 0; blk < nb; blk++){
        const uint8_t *bp = row + (size_t)blk * (size_t)bsz;
        uint16_t hd, hm;
        memcpy(&hd, bp, 2);
        memcpy(&hm, bp + 2, 2);
        float d = dx_h2f(hd);
        float dm = dx_h2f(hm);
        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;
        __m256i acc32 = _mm256_setzero_si256();
        __m256i acc32b = _mm256_setzero_si256();
        int bias_i = 0;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp = bp + 4 + (size_t)s8 * sub;
            int h = sp[0];
            int cA = sp[1] >> 4, mA = sp[1] & 15;
            int cB = sp[2 + 2 * A] >> 4, mB = sp[2 + 2 * A] & 15;
            int cf = h ? cB : cA, cs = h ? cA : cB;
            int mf = h ? mB : mA, ms = h ? mA : mB;
            __m128i qa = dx_unpack16(A, sp + 2);
            __m128i qb = dx_unpack16(B, sp + 3 + 2 * A);
            __m128i ql = h ? qb : qa;
            __m128i qh = h ? qa : qb;
            __m256i q32 = _mm256_set_m128i(qh, ql);
            __m256i a32 = _mm256_loadu_si256((const __m256i *)(av + s8 * 32));
            __m256i p16 = _mm256_maddubs_epi16(q32, a32);
            __m256i p32 = _mm256_madd_epi16(p16, ones);
            __m256i cv = _mm256_set_m128i(_mm_set1_epi32(cs), _mm_set1_epi32(cf));
            __m256i contrib = _mm256_mullo_epi32(p32, cv);
            if(s8 & 1) acc32b = _mm256_add_epi32(acc32b, contrib);
            else       acc32  = _mm256_add_epi32(acc32, contrib);
            bias_i += mf * bs[s8 * 2] + ms * bs[s8 * 2 + 1];
        }
        acc32 = _mm256_add_epi32(acc32, acc32b);
        __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc32),
                                   _mm256_extracti128_si256(acc32, 1));
        lo = _mm_hadd_epi32(lo, lo);
        lo = _mm_hadd_epi32(lo, lo);
        float bacc = (float)_mm_cvtsi128_si32(lo) * d - (float)bias_i * dm;
        acc += bacc * ab->d;
    }
    return acc;
}

MT_DX_AVX2 static float dx_dot_avx2(uint32_t type, const uint8_t *row,
                                    const block_q8_K *a, int nb){
    int A = 0, B = 0;
    mt_dx_bits(type, &A, &B);
    if(A == 4 && B == 2) return dx_dot_avx2_core(type, row, a, nb, 4, 2);
    if(A == 4 && B == 4) return dx_dot_avx2_core(type, row, a, nb, 4, 4);
    if(A == 4 && B == 3) return dx_dot_avx2_core(type, row, a, nb, 4, 3);
    if(A == 4 && B == 1) return dx_dot_avx2_core(type, row, a, nb, 4, 1);
    if(A == 3 && B == 2) return dx_dot_avx2_core(type, row, a, nb, 3, 2);
    return dx_dot_avx2_core(type, row, a, nb, A, B);
}
#endif

#if defined(__x86_64__) || defined(__i386__)
MT_DX_AVX2 static inline void dx_dot2_avx2_core(uint32_t type,
        const uint8_t *r0, const uint8_t *r1, const block_q8_K *a, int nb,
        int A, int B, float *o0, float *o1){
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    const __m256i ones = _mm256_set1_epi16(1);
    float acc0 = 0.f, acc1 = 0.f;
    for(int blk = 0; blk < nb; blk++){
        const uint8_t *bp0 = r0 + (size_t)blk * bsz;
        const uint8_t *bp1 = r1 + (size_t)blk * bsz;
        uint16_t hd0, hm0, hd1, hm1;
        memcpy(&hd0, bp0, 2); memcpy(&hm0, bp0 + 2, 2);
        memcpy(&hd1, bp1, 2); memcpy(&hm1, bp1 + 2, 2);
        float d0 = dx_h2f(hd0), dm0 = dx_h2f(hm0);
        float d1 = dx_h2f(hd1), dm1 = dx_h2f(hm1);
        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        int b0 = 0, b1 = 0;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp0 = bp0 + 4 + (size_t)s8 * sub;
            const uint8_t *sp1 = bp1 + 4 + (size_t)s8 * sub;
            int h0 = sp0[0], h1 = sp1[0];
            int cA0 = sp0[1] >> 4, mA0 = sp0[1] & 15;
            int cB0 = sp0[2 + 2 * A] >> 4, mB0 = sp0[2 + 2 * A] & 15;
            int cA1 = sp1[1] >> 4, mA1 = sp1[1] & 15;
            int cB1 = sp1[2 + 2 * A] >> 4, mB1 = sp1[2 + 2 * A] & 15;
            int cf0 = h0 ? cB0 : cA0, cs0 = h0 ? cA0 : cB0;
            int mf0 = h0 ? mB0 : mA0, ms0 = h0 ? mA0 : mB0;
            int cf1 = h1 ? cB1 : cA1, cs1 = h1 ? cA1 : cB1;
            int mf1 = h1 ? mB1 : mA1, ms1 = h1 ? mA1 : mB1;
            __m128i qa0 = dx_unpack16(A, sp0 + 2);
            __m128i qb0 = dx_unpack16(B, sp0 + 3 + 2 * A);
            __m128i qa1 = dx_unpack16(A, sp1 + 2);
            __m128i qb1 = dx_unpack16(B, sp1 + 3 + 2 * A);
            __m256i q0 = _mm256_set_m128i(h0 ? qa0 : qb0, h0 ? qb0 : qa0);
            __m256i q1 = _mm256_set_m128i(h1 ? qa1 : qb1, h1 ? qb1 : qa1);
            __m256i a32 = _mm256_loadu_si256((const __m256i *)(av + s8 * 32));
            __m256i p0 = _mm256_maddubs_epi16(q0, a32);
            __m256i p1 = _mm256_maddubs_epi16(q1, a32);
            __m256i cv0 = _mm256_set_m128i(_mm_set1_epi32(cs0), _mm_set1_epi32(cf0));
            __m256i cv1 = _mm256_set_m128i(_mm_set1_epi32(cs1), _mm_set1_epi32(cf1));
            s0 = _mm256_add_epi32(s0, _mm256_mullo_epi32(_mm256_madd_epi16(p0, ones), cv0));
            s1 = _mm256_add_epi32(s1, _mm256_mullo_epi32(_mm256_madd_epi16(p1, ones), cv1));
            b0 += mf0 * bs[s8 * 2] + ms0 * bs[s8 * 2 + 1];
            b1 += mf1 * bs[s8 * 2] + ms1 * bs[s8 * 2 + 1];
        }
        __m128i x0 = _mm_add_epi32(_mm256_castsi256_si128(s0),
                                   _mm256_extracti128_si256(s0, 1));
        __m128i x1 = _mm_add_epi32(_mm256_castsi256_si128(s1),
                                   _mm256_extracti128_si256(s1, 1));
        x0 = _mm_hadd_epi32(x0, x0); x0 = _mm_hadd_epi32(x0, x0);
        x1 = _mm_hadd_epi32(x1, x1); x1 = _mm_hadd_epi32(x1, x1);
        acc0 += ((float)_mm_cvtsi128_si32(x0) * d0 - (float)b0 * dm0) * ab->d;
        acc1 += ((float)_mm_cvtsi128_si32(x1) * d1 - (float)b1 * dm1) * ab->d;
    }
    *o0 = acc0; *o1 = acc1;
}

MT_DX_AVX2 static inline void dx_dot2_avx2(uint32_t type, const uint8_t *r0,
        const uint8_t *r1, const block_q8_K *a, int nb, int A, int B,
        float *o0, float *o1){
    if(A == 4 && B == 2){ dx_dot2_avx2_core(type, r0, r1, a, nb, 4, 2, o0, o1); return; }
    if(A == 4 && B == 4){ dx_dot2_avx2_core(type, r0, r1, a, nb, 4, 4, o0, o1); return; }
    dx_dot2_avx2_core(type, r0, r1, a, nb, A, B, o0, o1);
}
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define MT_DX_NEON 1
static uint8x16_t dx_get_u8(const uint8_t *p, int w){
    if(w == 4){
        uint8x8_t v = vld1_u8(p);
        uint8x8x2_t z = vzip_u8(vand_u8(v, vdup_n_u8(0x0f)), vshr_n_u8(v, 4));
        return vcombine_u8(z.val[0], z.val[1]);
    }
    if(w == 8) return vld1q_u8(p);
    if(w == 2){
        uint8_t b8[8];
        memcpy(b8, p, 4);
        uint8x8_t v = vld1_u8(b8);
        uint8x8_t m = vdup_n_u8(3);
        uint8x8_t xa = vand_u8(v, m);
        uint8x8_t xb = vand_u8(vshr_n_u8(v, 2), m);
        uint8x8_t xc = vand_u8(vshr_n_u8(v, 4), m);
        uint8x8_t xd = vshr_n_u8(v, 6);
        uint8x8x2_t ac = vzip_u8(xa, xc);
        uint8x8x2_t bd = vzip_u8(xb, xd);
        uint8x8x2_t r0 = vzip_u8(ac.val[0], bd.val[0]);
        return vcombine_u8(r0.val[0], r0.val[1]);
    }
    uint64_t buf = 0;
    int bits = 0, o = 0;
    uint32_t mask = (w >= 8) ? 0xffu : ((1u << w) - 1u);
    uint8_t q[16];
    for(int i = 0; i < 16; i++){
        while(bits < w){ buf |= (uint64_t)p[o++] << bits; bits += 8; }
        q[i] = (uint8_t)(buf & mask);
        buf >>= w; bits -= w;
    }
    return vld1q_u8(q);
}

static inline int32x4_t dx_dot16_acc(uint8x16_t q, const int8_t *a){
    int16x8_t p0 = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q))),
                             vmovl_s8(vld1_s8(a)));
    int16x8_t p1 = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q))),
                             vmovl_s8(vld1_s8(a + 8)));
    return vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p0), p1);
}

static inline int32x4_t dx_dot16_q16(uint8x16_t q, int16x8_t a0, int16x8_t a1){
    int16x8_t p0 = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q))), a0);
    int16x8_t p1 = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q))), a1);
    return vpadalq_s16(vpadalq_s16(vdupq_n_s32(0), p0), p1);
}

static float dx_dot_neon(uint32_t type, const uint8_t *row, const block_q8_K *a, int nb){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0) return 0.f;
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    float acc = 0.f;
    for(int blk = 0; blk < nb; blk++){
        const uint8_t *bp = row + (size_t)blk * (size_t)bsz;
        uint16_t hd, hm;
        memcpy(&hd, bp, 2);
        memcpy(&hm, bp + 2, 2);
        float d = fp16_to_fp32(hd);
        float dm = fp16_to_fp32(hm);
        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;
        int32x4_t accl = vdupq_n_s32(0), acch = vdupq_n_s32(0);
        int bias_i = 0;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp = bp + 4 + (size_t)s8 * sub;
            int h = sp[0];
            int cA = sp[1] >> 4, mA = sp[1] & 15;
            int cB = sp[2 + 2 * A] >> 4, mB = sp[2 + 2 * A] & 15;
            int cf = h ? cB : cA, cs = h ? cA : cB;
            int mf = h ? mB : mA, ms = h ? mA : mB;
            uint8x16_t qa = dx_get_u8(sp + 2, A);
            uint8x16_t qb = dx_get_u8(sp + 3 + 2 * A, B);
            uint8x16_t ql = h ? qb : qa;
            uint8x16_t qh = h ? qa : qb;
            const int8_t *a0 = av + s8 * 32;
            int32x4_t pl = dx_dot16_acc(ql, a0);
            int32x4_t ph = dx_dot16_acc(qh, a0 + 16);
            accl = vmlaq_s32(accl, pl, vdupq_n_s32(cf));
            acch = vmlaq_s32(acch, ph, vdupq_n_s32(cs));
            bias_i += mf * bs[s8 * 2] + ms * bs[s8 * 2 + 1];
        }
        float bacc = (float)vaddvq_s32(vaddq_s32(accl, acch)) * d - (float)bias_i * dm;
        acc += bacc * ab->d;
    }
    return acc;
}

static void dx_dot2_neon(uint32_t type, const uint8_t *r0, const uint8_t *r1,
                         const block_q8_K *a, int nb, float *o0, float *o1){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0){ *o0 = *o1 = 0.f; return; }
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    float acc0 = 0.f, acc1 = 0.f;
    for(int blk = 0; blk < nb; blk++){
        const uint8_t *bp0 = r0 + (size_t)blk * (size_t)bsz;
        const uint8_t *bp1 = r1 + (size_t)blk * (size_t)bsz;
        if(blk + 16 < nb){
            __builtin_prefetch(bp0 + (size_t)16 * bsz, 0, 3);
            __builtin_prefetch(bp1 + (size_t)16 * bsz, 0, 3);
        }
        uint16_t hd0, hm0, hd1, hm1;
        memcpy(&hd0, bp0, 2); memcpy(&hm0, bp0 + 2, 2);
        memcpy(&hd1, bp1, 2); memcpy(&hm1, bp1 + 2, 2);
        float d0 = fp16_to_fp32(hd0), dm0 = fp16_to_fp32(hm0);
        float d1 = fp16_to_fp32(hd1), dm1 = fp16_to_fp32(hm1);
        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;
        int32x4_t al0 = vdupq_n_s32(0), ah0 = vdupq_n_s32(0);
        int32x4_t al1 = vdupq_n_s32(0), ah1 = vdupq_n_s32(0);
        int bias0 = 0, bias1 = 0;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp0 = bp0 + 4 + (size_t)s8 * sub;
            const uint8_t *sp1 = bp1 + 4 + (size_t)s8 * sub;
            int h0 = sp0[0], h1 = sp1[0];
            int cA0 = sp0[1] >> 4, mA0 = sp0[1] & 15;
            int cB0 = sp0[2 + 2 * A] >> 4, mB0 = sp0[2 + 2 * A] & 15;
            int cA1 = sp1[1] >> 4, mA1 = sp1[1] & 15;
            int cB1 = sp1[2 + 2 * A] >> 4, mB1 = sp1[2 + 2 * A] & 15;
            int cf0 = h0 ? cB0 : cA0, cs0 = h0 ? cA0 : cB0;
            int mf0 = h0 ? mB0 : mA0, ms0 = h0 ? mA0 : mB0;
            int cf1 = h1 ? cB1 : cA1, cs1 = h1 ? cA1 : cB1;
            int mf1 = h1 ? mB1 : mA1, ms1 = h1 ? mA1 : mB1;
            uint8x16_t qa0 = dx_get_u8(sp0 + 2, A);
            uint8x16_t qb0 = dx_get_u8(sp0 + 3 + 2 * A, B);
            uint8x16_t qa1 = dx_get_u8(sp1 + 2, A);
            uint8x16_t qb1 = dx_get_u8(sp1 + 3 + 2 * A, B);
            uint8x16_t ql0 = h0 ? qb0 : qa0, qh0 = h0 ? qa0 : qb0;
            uint8x16_t ql1 = h1 ? qb1 : qa1, qh1 = h1 ? qa1 : qb1;
            const int8_t *a0 = av + s8 * 32;
            int16x8_t a_lo0 = vmovl_s8(vld1_s8(a0));
            int16x8_t a_lo1 = vmovl_s8(vld1_s8(a0 + 8));
            int16x8_t a_hi0 = vmovl_s8(vld1_s8(a0 + 16));
            int16x8_t a_hi1 = vmovl_s8(vld1_s8(a0 + 24));
            al0 = vmlaq_s32(al0, dx_dot16_q16(ql0, a_lo0, a_lo1), vdupq_n_s32(cf0));
            ah0 = vmlaq_s32(ah0, dx_dot16_q16(qh0, a_hi0, a_hi1), vdupq_n_s32(cs0));
            al1 = vmlaq_s32(al1, dx_dot16_q16(ql1, a_lo0, a_lo1), vdupq_n_s32(cf1));
            ah1 = vmlaq_s32(ah1, dx_dot16_q16(qh1, a_hi0, a_hi1), vdupq_n_s32(cs1));
            bias0 += mf0 * bs[s8 * 2] + ms0 * bs[s8 * 2 + 1];
            bias1 += mf1 * bs[s8 * 2] + ms1 * bs[s8 * 2 + 1];
        }
        acc0 += ((float)vaddvq_s32(vaddq_s32(al0, ah0)) * d0 - (float)bias0 * dm0) * ab->d;
        acc1 += ((float)vaddvq_s32(vaddq_s32(al1, ah1)) * d1 - (float)bias1 * dm1) * ab->d;
    }
    *o0 = acc0; *o1 = acc1;
}

#define DX4_ROW(IDX, PTR) do { \
    const uint8_t *_sp = (PTR) + 4 + (size_t)s8 * sub; \
    int _h = _sp[0]; \
    int _cA = _sp[1] >> 4, _mA = _sp[1] & 15; \
    int _cB = _sp[2 + 2 * A] >> 4, _mB = _sp[2 + 2 * A] & 15; \
    int _cf = _h ? _cB : _cA, _cs = _h ? _cA : _cB; \
    int _mf = _h ? _mB : _mA, _ms = _h ? _mA : _mB; \
    uint8x16_t _qa = dx_get_u8(_sp + 2, A); \
    uint8x16_t _qb = dx_get_u8(_sp + 3 + 2 * A, B); \
    uint8x16_t _ql = _h ? _qb : _qa, _qh = _h ? _qa : _qb; \
    al##IDX = vmlaq_n_s32(al##IDX, dx_dot16_q16(_ql, a_lo0, a_lo1), _cf); \
    ah##IDX = vmlaq_n_s32(ah##IDX, dx_dot16_q16(_qh, a_hi0, a_hi1), _cs); \
    bias##IDX += _mf * bs[s8 * 2] + _ms * bs[s8 * 2 + 1]; \
} while(0)

static void dx_dot4_neon(uint32_t type, const uint8_t *r0, const uint8_t *r1,
                         const uint8_t *r2, const uint8_t *r3,
                         const block_q8_K *a, int nb, float *o){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0){ o[0] = o[1] = o[2] = o[3] = 0.f; return; }
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    for(int blk = 0; blk < nb; blk++){
        const uint8_t *p0 = r0 + (size_t)blk * (size_t)bsz;
        const uint8_t *p1 = r1 + (size_t)blk * (size_t)bsz;
        const uint8_t *p2 = r2 + (size_t)blk * (size_t)bsz;
        const uint8_t *p3 = r3 + (size_t)blk * (size_t)bsz;
        if(blk + 8 < nb){
            __builtin_prefetch(p0 + (size_t)8 * bsz, 0, 3);
            __builtin_prefetch(p1 + (size_t)8 * bsz, 0, 3);
            __builtin_prefetch(p2 + (size_t)8 * bsz, 0, 3);
            __builtin_prefetch(p3 + (size_t)8 * bsz, 0, 3);
        }
        uint16_t hd, hm;
        memcpy(&hd, p0, 2); memcpy(&hm, p0 + 2, 2);
        float d0 = fp16_to_fp32(hd), dm0 = fp16_to_fp32(hm);
        memcpy(&hd, p1, 2); memcpy(&hm, p1 + 2, 2);
        float d1 = fp16_to_fp32(hd), dm1 = fp16_to_fp32(hm);
        memcpy(&hd, p2, 2); memcpy(&hm, p2 + 2, 2);
        float d2 = fp16_to_fp32(hd), dm2 = fp16_to_fp32(hm);
        memcpy(&hd, p3, 2); memcpy(&hm, p3 + 2, 2);
        float d3 = fp16_to_fp32(hd), dm3 = fp16_to_fp32(hm);

        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;

        int32x4_t al0 = vdupq_n_s32(0), ah0 = vdupq_n_s32(0);
        int32x4_t al1 = vdupq_n_s32(0), ah1 = vdupq_n_s32(0);
        int32x4_t al2 = vdupq_n_s32(0), ah2 = vdupq_n_s32(0);
        int32x4_t al3 = vdupq_n_s32(0), ah3 = vdupq_n_s32(0);
        int bias0 = 0, bias1 = 0, bias2 = 0, bias3 = 0;

        for(int s8 = 0; s8 < DX_NS; s8++){
            const int8_t *a0 = av + s8 * 32;
            int16x8_t a_lo0 = vmovl_s8(vld1_s8(a0));
            int16x8_t a_lo1 = vmovl_s8(vld1_s8(a0 + 8));
            int16x8_t a_hi0 = vmovl_s8(vld1_s8(a0 + 16));
            int16x8_t a_hi1 = vmovl_s8(vld1_s8(a0 + 24));
            DX4_ROW(0, p0);
            DX4_ROW(1, p1);
            DX4_ROW(2, p2);
            DX4_ROW(3, p3);
        }
        acc0 += ((float)vaddvq_s32(vaddq_s32(al0, ah0)) * d0 - (float)bias0 * dm0) * ab->d;
        acc1 += ((float)vaddvq_s32(vaddq_s32(al1, ah1)) * d1 - (float)bias1 * dm1) * ab->d;
        acc2 += ((float)vaddvq_s32(vaddq_s32(al2, ah2)) * d2 - (float)bias2 * dm2) * ab->d;
        acc3 += ((float)vaddvq_s32(vaddq_s32(al3, ah3)) * d3 - (float)bias3 * dm3) * ab->d;
    }
    o[0] = acc0; o[1] = acc1; o[2] = acc2; o[3] = acc3;
}
#undef DX4_ROW
#else
#define MT_DX_NEON 0
#endif

int mt_dx_dot2(uint32_t type, const uint8_t *r0, const uint8_t *r1,
               const block_q8_K *a, int nb, float *o0, float *o1){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0) return -1;
#if defined(__x86_64__) || defined(__i386__)
    if(A <= 4 && B <= 4){
        dx_lut_init();
        dx_dot2_avx2(type, r0, r1, a, nb, A, B, o0, o1);
        return 0;
    }
#endif
#if MT_DX_NEON
    if(A <= 8 && B <= 8){
        static int scalar2 = -1;
        if(scalar2 < 0){ const char *e = getenv("MT_DX_SCALAR"); scalar2 = (e && e[0] == '1') ? 1 : 0; }
        if(!scalar2){
            dx_dot2_neon(type, r0, r1, a, nb, o0, o1);
            return 0;
        }
    }
#endif
    *o0 = mt_dx_dot(type, r0, a, nb);
    *o1 = mt_dx_dot(type, r1, a, nb);
    return 0;
}

int mt_dx_dot4(uint32_t type, const uint8_t *r0, const uint8_t *r1,
               const uint8_t *r2, const uint8_t *r3,
               const block_q8_K *a, int nb, float *o){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0){ o[0] = o[1] = o[2] = o[3] = 0.f; return 0; }
#if MT_DX_NEON
    if(A <= 8 && B <= 8){
        static int scalar4 = -1;
        if(scalar4 < 0){ const char *e = getenv("MT_DX_SCALAR"); scalar4 = (e && e[0] == '1') ? 1 : 0; }
        if(!scalar4){
            dx_dot4_neon(type, r0, r1, r2, r3, a, nb, o);
            return 0;
        }
    }
#endif
    o[0] = mt_dx_dot(type, r0, a, nb);
    o[1] = mt_dx_dot(type, r1, a, nb);
    o[2] = mt_dx_dot(type, r2, a, nb);
    o[3] = mt_dx_dot(type, r3, a, nb);
    return 0;
}

float mt_dx_dot(uint32_t type, const uint8_t *row, const block_q8_K *a, int nb){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0) return 0.f;
#if defined(__x86_64__) || defined(__i386__)
    if(A <= 4 && B <= 4){
        dx_lut_init();
        return dx_dot_avx2(type, row, a, nb);
    }
#endif
#if MT_DX_NEON
    if(A <= 8 && B <= 8){
        static int scalar = -1;
        if(scalar < 0){ const char *e = getenv("MT_DX_SCALAR"); scalar = (e && e[0] == '1') ? 1 : 0; }
        if(!scalar) return dx_dot_neon(type, row, a, nb);
    }
#endif
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    int qa[16], qb[16];
    float acc = 0.f;
    for(int blk = 0; blk < nb; blk++){
        const uint8_t *bp = row + (size_t)blk * (size_t)bsz;
        uint16_t hd, hm;
        memcpy(&hd, bp, 2);
        memcpy(&hm, bp + 2, 2);
        float d = fp16_to_fp32(hd);
        float dm = fp16_to_fp32(hm);
        const block_q8_K *ab = a + (size_t)(blk * MT_DX_BLK) / 256;
        int aoff = (blk * MT_DX_BLK) % 256;
        const int16_t *bs = ab->bsums + aoff / 16;
        const int8_t *av = ab->qs + aoff;
        float bacc = 0.f;
        for(int s8 = 0; s8 < DX_NS; s8++){
            const uint8_t *sp = bp + 4 + (size_t)s8 * sub;
            int h = sp[0];
            int cA = sp[1] >> 4, mA = sp[1] & 15;
            int cB = sp[2 + 2 * A] >> 4, mB = sp[2 + 2 * A] & 15;
            float sA = (float)cA * d, sB = (float)cB * d;
            float bA = -(float)mA * dm, bB = -(float)mB * dm;
            dx_get(sp + 2, A, qa);
            dx_get(sp + 3 + 2 * A, B, qb);
            const int *ql = h ? qb : qa;
            const int *qh = h ? qa : qb;
            float sl = h ? sB : sA, sh = h ? sA : sB;
            float ml = h ? bB : bA, mh = h ? bA : bB;
            const int8_t *a0 = av + s8 * 32;
            const int8_t *a1 = a0 + 16;
            int lo = 0, hi = 0;
            for(int j = 0; j < 16; j++) lo += ql[j] * a0[j];
            for(int j = 0; j < 16; j++) hi += qh[j] * a1[j];
            bacc += ml * (float)bs[s8 * 2] + sl * (float)lo;
            bacc += mh * (float)bs[s8 * 2 + 1] + sh * (float)hi;
        }
        acc += bacc * ab->d;
    }
    return acc;
}

uint8_t *mt_dx_quantize_tensor(const void *W, uint32_t stype, int rows, int cols,
                               int a, int b){
    if(!W || rows <= 0 || cols <= 0 || cols % MT_DX_BLK) return NULL;
    int blck = mt_type_blck(stype);
    int tsz = mt_type_size(stype);
    if(blck <= 0 || tsz <= 0 || cols % blck) return NULL;
    size_t srow = (size_t)(cols / blck) * (size_t)tsz;
    size_t rb = mt_dx_row_bytes(a, b, cols);
    uint8_t *out = (uint8_t *)malloc(rb * (size_t)rows);
    float *buf = (float *)malloc((size_t)cols * sizeof(float));
    if(!out || !buf){ free(out); free(buf); return NULL; }
    const uint8_t *src = (const uint8_t *)W;
    for(int r = 0; r < rows; r++){
        if(mt_dequantize_row(stype, src + (size_t)r * srow, buf, cols) != 0 ||
           mt_dx_quantize_row(buf, cols, a, b, out + (size_t)r * rb) != 0){
            free(out); free(buf); return NULL;
        }
    }
    free(buf);
    return out;
}
/* 后面的什么时候写？ */
/* 我不知道啊 */
/* 优化应该是叫@linge写吧 */
/* 好像应该是叫@djb写 */
/* 上面的注释是假的，SMDX是我一个人写的而不是团队，至于djb是什么？你不需要知道 */