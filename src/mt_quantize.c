/* mt_quantize.c —— F32 -> 量化块（Q8_0 / Q4_K / Q5_K / Q6_K）
 *
 * 这些 block 布局与 ggml 完全一致（见 mt_quant.h），所以产出可以直接被本框架
 * 的 vec_dot 使用，也能和 llama.cpp 的 GGUF 互认。
 *
 * 参考实现思路来自 llama.cpp 的 quantize_row_*_ref（MIT License，
 * Copyright (c) 2023-2024 The ggml authors），本项目按其 MIT 条款保留声明，
 * 详见 NOTICE.txt。此处为重写版本：省掉了 llama.cpp 里的多轮 scale 搜索，
 * 改用一次 min/max 求 scale + 用实际 d*sc 回算 q 值，够用且实现简单。
 */

/* Quant */

#include <math.h>
#include <stdint.h>
#include "mt_iq_tables.h"    
#include <string.h>

#include "mt_quant.h"

#define QK_K 256

static inline int nearest_int_local(float f){
    return (int)lrintf(f);
}

 
void mt_quantize_row_q8_0_pub(const float *x, block_q8_0 *y, int64_t k){
    const int nb = (int)(k / 32);
    for(int i = 0; i < nb; i++){
        const float *xp = x + i*32;
        float amax = 0.0f;
        for(int l = 0; l < 32; l++){
            float a = fabsf(xp[l]);
            if(a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for(int l = 0; l < 32; l++)
            y[i].qs[l] = (int8_t)nearest_int_local(xp[l] * id);
    }
}

 

static int mt_mxfp4_nearest(float v){
    static const int8_t tab[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    int best = 0; float bd = 1e30f;
    for(int k = 0; k < 16; k++){
        float dd = fabsf((float)tab[k] - v);
        if(dd < bd){ bd = dd; best = k; }
    }
    return best;
}
static int mt_iq4nl_nearest(float v){
    static const float tab[16] = {-127,-104,-83,-65,-49,-35,-22,-10,
                                   1, 13, 25, 38, 53, 69, 89, 113};
    int best = 0; float bd = 1e30f;
    for(int k = 0; k < 16; k++){
        float dd = fabsf(tab[k] - v);
        if(dd < bd){ bd = dd; best = k; }
    }
    return best;
}

static void set_scale_min_k4(int j, uint8_t *q, uint8_t d, uint8_t m){
    if(j < 4){
        q[j]   = (uint8_t)((q[j]   & 0xC0) | (d & 63));
        q[j+4] = (uint8_t)((q[j+4] & 0xC0) | (m & 63));
    } else {
        q[j+4] = (uint8_t)((d & 0x0F) | ((m & 0x0F) << 4));
        q[j-4] = (uint8_t)((q[j-4] & 0x3F) | ((d >> 4) << 6));
        q[j]   = (uint8_t)((q[j]   & 0x3F) | ((m >> 4) << 6));
    }
}


#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define MT_Q4K_AVX2 __attribute__((target("avx2,f16c,fma")))
static int mt_q4k_has_avx2(void){
    static int c = -1;
    if(c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c") ? 1 : 0;
    return c;
}
MT_Q4K_AVX2 static float q4k_hmin(__m256 v){
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
MT_Q4K_AVX2 static float q4k_hmax(__m256 v){
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
MT_Q4K_AVX2 static void q4k_block_avx2(const float *xp, block_q4_K *y){
    float mins[8], scales[8];
    uint8_t Ls[256];
    float max_scale = 0.f, max_min = 0.f;
    for(int j = 0; j < 8; j++){
        const float *s = xp + 32*j;
        __m256 mn = _mm256_loadu_ps(s), mx = mn;
        for(int l = 8; l < 32; l += 8){
            __m256 v = _mm256_loadu_ps(s + l);
            mn = _mm256_min_ps(mn, v); mx = _mm256_max_ps(mx, v);
        }
        float mnf = q4k_hmin(mn), mxf = q4k_hmax(mx);
        float sc = (mxf - mnf) / 15.0f; if(sc < 0) sc = 0;
        scales[j] = sc; mins[j] = mnf;
        if(sc   > max_scale) max_scale = sc;
        if(-mnf > max_min)   max_min = -mnf;
    }
    if(max_min < 0) max_min = 0;
    const float d = max_scale / 63.0f, dmin = max_min / 63.0f;
    y->d = _cvtss_sh(d, 0); y->dmin = _cvtss_sh(dmin, 0);
    for(int j = 0; j < 8; j++){
        const float *s = xp + 32*j;
        int scl = (int)lrintf(scales[j] / (d ? d : 1e-30f));
        int mnl = (int)lrintf((-mins[j]) / (dmin ? dmin : 1e-30f));
        if(scl < 0) scl = 0; if(scl > 63) scl = 63;
        if(mnl < 0) mnl = 0; if(mnl > 63) mnl = 63;
        set_scale_min_k4(j, y->scales, (uint8_t)scl, (uint8_t)mnl);
        float dd = d * (float)scl, mm = dmin * (float)mnl;
        float inv = dd > 0 ? 1.0f/dd : 0.0f;
        __m256 vmm = _mm256_set1_ps(mm), vinv = _mm256_set1_ps(inv);
        __m256 vlo = _mm256_setzero_ps(), vhi = _mm256_set1_ps(15.0f);
        __m256i r[4];
        for(int t = 0; t < 4; t++){
            __m256 v = _mm256_loadu_ps(s + t*8);
            v = _mm256_mul_ps(_mm256_add_ps(v, vmm), vinv);
            v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v = _mm256_max_ps(vlo, _mm256_min_ps(vhi, v));
            r[t] = _mm256_cvtps_epi32(v);
        }
        __m256i p01 = _mm256_packs_epi32(r[0], r[1]);
        __m256i p23 = _mm256_packs_epi32(r[2], r[3]);
        __m256i u   = _mm256_packus_epi16(p01, p23);
        __m256i perm = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
        __m256i o   = _mm256_permutevar8x32_epi32(u, perm);
        _mm256_storeu_si256((__m256i*)(Ls + 32*j), o);
    }
    for(int j = 0; j < 8; j += 2)
        for(int l = 0; l < 32; l++)
            y->qs[32*(j/2) + l] = (uint8_t)(Ls[32*j + l] | (Ls[32*(j+1) + l] << 4));
}
static int mt_q4k_row_avx2(const float *x, block_q4_K *y, int64_t k){
    if(!mt_q4k_has_avx2() || !x || !y || k <= 0 || (k % QK_K) != 0) return -1;
    for(int64_t i = 0; i < k / QK_K; i++) q4k_block_avx2(x + i*QK_K, y + i);
    return 0;
}
#else
static int mt_q4k_row_avx2(const float *x, block_q4_K *y, int64_t k){ (void)x;(void)y;(void)k; return -1; }
#endif

void mt_quantize_row_q4_K_pub(const float *x, block_q4_K *y, int64_t k){
    if(mt_q4k_row_avx2(x, y, k) == 0) return;
    const int nb = (int)(k / QK_K);
    float mins[8], scales[8];
    uint8_t Ls[256];

    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i * QK_K;
        float max_scale = 0.0f, max_min = 0.0f;

        for(int j = 0; j < 8; j++){
            const float *s = xp + 32*j;
            float mn = s[0], mx = s[0];
            for(int l = 1; l < 32; l++){
                if(s[l] < mn) mn = s[l];
                if(s[l] > mx) mx = s[l];
            }
            float sc = (mx - mn) / 15.0f;
            if(sc < 0) sc = 0;
            scales[j] = sc;
            mins[j]   = mn;
            if(sc  > max_scale) max_scale = sc;
            if(-mn > max_min)   max_min = -mn;       
        }
        if(max_min < 0) max_min = 0;
        const float d    = max_scale / 63.0f;
        const float dmin = max_min  / 63.0f;
        y[i].d    = fp32_to_fp16(d);
        y[i].dmin = fp32_to_fp16(dmin);

        for(int j = 0; j < 8; j++){
            const float *s = xp + 32*j;
            int scl = (int)nearest_int_local(scales[j] / (d ? d : 1e-30f));
            int mnl = (int)nearest_int_local((-mins[j]) / (dmin ? dmin : 1e-30f));
            if(scl < 0) scl = 0;
            if(scl > 63) scl = 63;
            if(mnl < 0) mnl = 0;
            if(mnl > 63) mnl = 63;
            set_scale_min_k4(j, y[i].scales, (uint8_t)scl, (uint8_t)mnl);

             
            float dd = d * (float)scl;
            float mm = dmin * (float)mnl;
            float inv = dd > 0 ? 1.0f/dd : 0.0f;
            for(int l = 0; l < 32; l++){
                int q = (int)nearest_int_local((s[l] + mm) * inv);
                if(q < 0) q = 0;
                if(q > 15) q = 15;
                Ls[32*j + l] = (uint8_t)q;
            }
        }
         
        for(int j = 0; j < 8; j += 2){
            for(int l = 0; l < 32; l++)
                y[i].qs[32*(j/2) + l] = (uint8_t)(Ls[32*j + l] | (Ls[32*(j+1) + l] << 4));
        }
    }
}

 

void mt_quantize_row_q5_K_pub(const float *x, block_q5_K *y, int64_t k){
    const int nb = (int)(k / QK_K);
    float mins[8], scales[8];
    uint8_t Ls[256];

    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i * QK_K;
        float max_scale = 0.0f, max_min = 0.0f;

        for(int j = 0; j < 8; j++){
            const float *s = xp + 32*j;
            float mn = s[0], mx = s[0];
            for(int l = 1; l < 32; l++){
                if(s[l] < mn) mn = s[l];
                if(s[l] > mx) mx = s[l];
            }
            float sc = (mx - mn) / 31.0f;
            if(sc < 0) sc = 0;
            scales[j] = sc;
            mins[j]   = mn;
            if(sc  > max_scale) max_scale = sc;
            if(-mn > max_min)   max_min = -mn;
        }
        const float d    = max_scale / 63.0f;
        const float dmin = max_min  / 63.0f;
        y[i].d    = fp32_to_fp16(d);
        y[i].dmin = fp32_to_fp16(dmin);
        memset(y[i].qh, 0, sizeof y[i].qh);

        for(int j = 0; j < 8; j++){
            const float *s = xp + 32*j;
            int scl = (int)nearest_int_local(scales[j] / (d ? d : 1e-30f));
            int mnl = (int)nearest_int_local((-mins[j]) / (dmin ? dmin : 1e-30f));
            if(scl < 0) scl = 0;
            if(scl > 63) scl = 63;
            if(mnl < 0) mnl = 0;
            if(mnl > 63) mnl = 63;
            set_scale_min_k4(j, y[i].scales, (uint8_t)scl, (uint8_t)mnl);

            float dd = d * (float)scl;
            float mm = dmin * (float)mnl;
            float inv = dd > 0 ? 1.0f/dd : 0.0f;
            for(int l = 0; l < 32; l++){
                int q = (int)nearest_int_local((s[l] + mm) * inv);
                if(q < 0) q = 0;
                if(q > 31) q = 31;
                Ls[32*j + l] = (uint8_t)q;
            }
        }
         
        for(int j = 0; j < 8; j += 2){
            for(int l = 0; l < 32; l++){
                uint8_t a = Ls[32*j + l], b = Ls[32*(j+1) + l];
                y[i].qs[32*(j/2) + l] = (uint8_t)((a & 0x0F) | ((b & 0x0F) << 4));
                uint8_t bit1 = (uint8_t)(1u << (j/2*2));
                uint8_t bit2 = (uint8_t)(1u << (j/2*2 + 1));
                if(a & 0x10) y[i].qh[l] |= bit1;
                if(b & 0x10) y[i].qh[l] |= bit2;
            }
        }
    }
}

 

void mt_quantize_row_q6_K_pub(const float *x, block_q6_K *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i * QK_K;
        float max_abs_scale = 0.0f;
        float sc[16];

        for(int n = 0; n < 16; n++){
            const float *s = xp + 16*n;
            float amax = 0.0f;
            for(int l = 0; l < 16; l++) if(fabsf(s[l]) > amax) amax = fabsf(s[l]);
            sc[n] = amax / 32.0f;
            if(sc[n] > max_abs_scale) max_abs_scale = sc[n];
        }
        const float d = max_abs_scale / 127.0f;
        y[i].d = fp32_to_fp16(d);
        if(d <= 0.0f){ memset(y[i].ql, 0, sizeof y[i].ql); memset(y[i].qh, 0, sizeof y[i].qh); memset(y[i].scales, 0, sizeof y[i].scales); continue; }

        for(int n = 0; n < 16; n++){
            int s8 = (int)nearest_int_local(sc[n] / d);    
            if(s8 < 1) s8 = 1;
            if(s8 > 127) s8 = 127;
            y[i].scales[n] = (int8_t)s8;
        }

        for(int n = 0; n < 2; n++){           
            const float *base = xp + n*128;
            uint8_t *ql = y[i].ql + n*64;
            uint8_t *qh = y[i].qh + n*32;
            const int8_t *scs = y[i].scales + n*8;
            for(int l = 0; l < 32; l++){
                 
                int is = l/16;
                int q1, q2, q3, q4;
                {
                     
                    float dd1 = d*(float)scs[is+0]; if(dd1<=0) dd1=d;
                    float dd2 = d*(float)scs[is+2]; if(dd2<=0) dd2=d;
                    float dd3 = d*(float)scs[is+4]; if(dd3<=0) dd3=d;
                    float dd4 = d*(float)scs[is+6]; if(dd4<=0) dd4=d;
                    q1 = (int)nearest_int_local(base[l+ 0]*(1.0f/dd1)) + 32;
                    q2 = (int)nearest_int_local(base[l+32]*(1.0f/dd2)) + 32;
                    q3 = (int)nearest_int_local(base[l+64]*(1.0f/dd3)) + 32;
                    q4 = (int)nearest_int_local(base[l+96]*(1.0f/dd4)) + 32;
                }
                if(q1<0)q1=0;
                if(q1>63)q1=63;
                if(q2<0)q2=0;
                if(q2>63)q2=63;
                if(q3<0)q3=0;
                if(q3>63)q3=63;
                if(q4<0)q4=0;
                if(q4>63)q4=63;

                ql[l+ 0] = (uint8_t)((ql[l+ 0] & 0xF0) | (q1 & 0x0F));
                ql[l+32] = (uint8_t)((ql[l+32] & 0xF0) | (q2 & 0x0F));
                ql[l+ 0] = (uint8_t)((ql[l+ 0] & 0x0F) | ((q3 & 0x0F) << 4));
                ql[l+32] = (uint8_t)((ql[l+32] & 0x0F) | ((q4 & 0x0F) << 4));

                qh[l] = (uint8_t)(((q1>>4)&3) | (((q2>>4)&3)<<2) | (((q3>>4)&3)<<4) | (((q4>>4)&3)<<6));
            }
        }
    }
}

 
 

 
void mt_quantize_row_q4_0_pub(const float *x, block_q4_0 *y, int64_t k){
    const int nb = (int)(k / QK4_0);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK4_0;
        float amax = 0.0f, mx = 0.0f, mn = 0.0f;
        for(int j = 0; j < QK4_0; j++){
            float a = fabsf(xp[j]);
            if(a > amax) amax = a;
            if(xp[j] > mx) mx = xp[j];
            if(xp[j] < mn) mn = xp[j];
        }
         
        float d = (mx > 0.0f) ? mx / -8.0f : ((mn < 0.0f) ? mn / 8.0f : 0.0f);
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for(int j = 0; j < QK4_0/2; j++){
            int v0 = nearest_int_local(xp[j]*id) + 8;       
            int v1 = nearest_int_local(xp[j+QK4_0/2]*id) + 8;
            if(v0 < 0) v0 = 0;
            if(v0 > 15) v0 = 15;
            if(v1 < 0) v1 = 0;
            if(v1 > 15) v1 = 15;
            y[i].qs[j] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

 
void mt_quantize_row_q4_1_pub(const float *x, block_q4_1 *y, int64_t k){
    const int nb = (int)(k / QK4_1);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK4_1;
        float mx = xp[0], mn = xp[0];
        for(int j = 1; j < QK4_1; j++){
            if(xp[j] > mx) mx = xp[j];
            if(xp[j] < mn) mn = xp[j];
        }
        const float rng = mx - mn;
        float d = rng / 15.0f, m = mn;
        if(rng == 0.0f){ d = 0.0f; m = mx; }
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        y[i].m = fp32_to_fp16(m);
        for(int j = 0; j < QK4_1/2; j++){
            int v0 = nearest_int_local((xp[j] - m)*id);
            int v1 = nearest_int_local((xp[j+QK4_1/2] - m)*id);
            if(v0 < 0) v0 = 0;
            if(v0 > 15) v0 = 15;
            if(v1 < 0) v1 = 0;
            if(v1 > 15) v1 = 15;
            y[i].qs[j] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

 
void mt_quantize_row_q5_0_pub(const float *x, block_q5_0 *y, int64_t k){
    const int nb = (int)(k / QK5_0);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK5_0;
        float amax = 0.0f, mx = 0.0f, mn = 0.0f;
        for(int j = 0; j < QK5_0; j++){
            float a = fabsf(xp[j]);
            if(a > amax) amax = a;
            if(xp[j] > mx) mx = xp[j];
            if(xp[j] < mn) mn = xp[j];
        }
        float d = (amax > 0.0f) ? -amax / 16.0f : 0.0f;    
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        uint32_t qh = 0;
        for(int j = 0; j < QK5_0; j++){
            int v = nearest_int_local(xp[j]*id) + 16;        
            if(v < 0) v = 0;
            if(v > 31) v = 31;
            int half = j / 16;                                
            int idx  = j % 16;
            uint8_t nib = (uint8_t)(v & 0x0F);
            uint8_t hi  = (uint8_t)(v >> 4);
            if(half == 0) y[i].qs[idx] = (uint8_t)(nib);
            else          y[i].qs[idx] = (uint8_t)(y[i].qs[idx] | (nib << 4));
            if(hi) qh |= (1u << (half ? idx + 16 : idx));
        }
        memcpy(y[i].qh, &qh, 4);
    }
}

 
void mt_quantize_row_q5_1_pub(const float *x, block_q5_1 *y, int64_t k){
    const int nb = (int)(k / QK5_1);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK5_1;
        float mx = xp[0], mn = xp[0];
        for(int j = 1; j < QK5_1; j++){
            if(xp[j] > mx) mx = xp[j];
            if(xp[j] < mn) mn = xp[j];
        }
        const float rng = mx - mn;
        float d = rng / 31.0f, m = mn;
        if(rng == 0.0f){ d = 0.0f; m = mx; }
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        y[i].m = fp32_to_fp16(m);
        uint32_t qh = 0;
        for(int j = 0; j < QK5_1; j++){
            int v = nearest_int_local((xp[j] - m)*id);
            if(v < 0) v = 0;
            if(v > 31) v = 31;
            int half = j / 16, idx = j % 16;
            uint8_t nib = (uint8_t)(v & 0x0F);
            uint8_t hi  = (uint8_t)(v >> 4);
            if(half == 0) y[i].qs[idx] = nib;
            else          y[i].qs[idx] = (uint8_t)(y[i].qs[idx] | (nib << 4));
            if(hi) qh |= (1u << (half ? idx + 16 : idx));
        }
        memcpy(y[i].qh, &qh, 4);
    }
}

 
void mt_quantize_row_tq2_0_pub(const float *x, block_tq2_0 *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float amax = 0.0f;
        for(int j = 0; j < QK_K; j++){
            float a = fabsf(xp[j]);
            if(a > amax) amax = a;
        }
         

        float d = amax * 0.6f;
        if(d <= 0.0f) d = 1.0f;
        for(int it = 0; it < 6; it++){
            double num = 0.0, den = 0.0;
            for(int j = 0; j < QK_K; j++){
                float xv = xp[j];
                int   qq = (xv >  d*0.5f) ? 1 : ((xv < -d*0.5f) ? -1 : 0);
                num += (double)xv*qq; den += (double)qq*qq;
            }
            if(den > 0.0){
                float dn = (float)(num/den);
                if(dn < 1e-8f) dn = 1e-8f;
                if(fabsf(dn - d) < 1e-4f*d){ d = dn; break; }
                d = dn;
            } else break;
        }
        y[i].d = fp32_to_fp16(d);
        memset(y[i].qs, 0, sizeof(y[i].qs));
        const float half = 0.5f*d;
        for(int e = 0; e < QK_K; e++){
            int q = (xp[e] >  half) ? 2 : ((xp[e] < -half) ? 0 : 1);
            int g = e / 128;             
            int l = (e % 128) / 32;      
            int m = e % 32;
            int off = g*32 + m;
            y[i].qs[off] = (uint8_t)(y[i].qs[off] | (q << (l*2)));
        }
    }
}

 
static const int8_t mt_mxfp4_codes[16] __attribute__((unused)) = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

void mt_quantize_row_mxfp4_pub(const float *x, block_mxfp4 *y, int64_t k){
    const int nb = (int)(k / QK_MXFP4);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_MXFP4;
        float amax = 0.0f;
        for(int j = 0; j < QK_MXFP4; j++){
            float a = fabsf(xp[j]);
            if(a > amax) amax = a;
        }
         
        int e = 127 + 1;    
        if(amax > 0.0f){
            float dmin = amax / 6.0f;                   
            int ex = (int)ceilf(log2f(dmin));
             
            e = ex + 128;
        } else {
            e = 0;
        }
        if(e < 1) e = 1;
        if(e > 254) e = 254;
        y[i].e = (uint8_t)e;
         
        float d = 1.0f;
        {
            int ee = e - 128;
            while(ee > 0){ d *= 2.0f; ee--; }
            while(ee < 0){ d *= 0.5f; ee++; }
        }
        const float id = d ? 1.0f/d : 0.0f;
        for(int j = 0; j < QK_MXFP4/2; j++){
            int c0 = mt_mxfp4_nearest(xp[j]          * id);
            int c1 = mt_mxfp4_nearest(xp[j+QK_MXFP4/2] * id);
            y[i].qs[j] = (uint8_t)(c0 | (c1 << 4));
        }
    }
}

 
static const float mt_iq4nl_vals[16] __attribute__((unused)) = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

void mt_quantize_row_iq4_nl_pub(const float *x, block_iq4_nl *y, int64_t k){
    const int nb = (int)(k / QK4_0);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK4_0;
        float amax = 0.0f;
        for(int j = 0; j < QK4_0; j++){
            float a = fabsf(xp[j]);
            if(a > amax) amax = a;
        }
         
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for(int j = 0; j < QK4_0/2; j++){
            int c0 = mt_iq4nl_nearest(xp[j]         * id);
            int c1 = mt_iq4nl_nearest(xp[j+QK4_0/2] * id);
            y[i].qs[j] = (uint8_t)(c0 | (c1 << 4));
        }
    }
}

 
void mt_quantize_row_q2_K_pub(const float *x, block_q2_K *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float max_scale = 0.0f, max_min = 0.0f;
        for(int j = 0; j < QK_K/16; j++){
            float vmax = xp[j*16], vmin = xp[j*16];
            for(int l = 1; l < 16; l++){
                float v = xp[j*16+l];
                if(v > vmax) vmax = v;
                if(v < vmin) vmin = v;
            }
            float sc = (vmax - vmin) / 3.0f;       
            if(sc > max_scale) max_scale = sc;
            if(-vmin > max_min) max_min = -vmin;
        }
        const float d  = max_scale / 15.0f;       
        const float dm = max_min   / 15.0f;
        y[i].d    = fp32_to_fp16(d);
        y[i].dmin = fp32_to_fp16(dm);
        memset(y[i].qs, 0, sizeof(y[i].qs));

        const float id  = d  ? 1.0f/d  : 0.0f;
        const float idm = dm ? 1.0f/dm : 0.0f;

        int is = 0;
        for(int n = 0; n < QK_K; n += 128){
            uint8_t *q = y[i].qs + (n/128)*32;
            for(int j = 0; j < 4; j++){
                for(int half = 0; half < 2; half++){
                    int sub = j*2 + half;                  
                    int base = n + j*32 + half*16;
                    float vmax = xp[base], vmin = xp[base];
                    for(int l = 1; l < 16; l++){
                        float v = xp[base+l];
                        if(v > vmax) vmax = v;
                        if(v < vmin) vmin = v;
                    }
                     
                    int sc = nearest_int_local(((vmax - vmin) * id) / 3.0f);
                    if(sc < 0) sc = 0;
                    if(sc > 15) sc = 15;
                     
                    int mm = nearest_int_local((-vmin) * idm);
                    if(mm < 0) mm = 0;
                    if(mm > 15) mm = 15;
                    y[i].scales[is++] = (uint8_t)(sc | (mm << 4));

                    float dl = d * (float)sc, ml = dm * (float)mm;
                    float idl = dl ? 1.0f/dl : 0.0f;
                    for(int l = 0; l < 16; l++){
                        int qv = nearest_int_local((xp[base+l] + ml) * idl);
                        if(qv < 0) qv = 0;
                        if(qv > 3) qv = 3;
                        q[l + half*16] = (uint8_t)(q[l + half*16] | (qv << (2*j)));
                    }
                    (void)sub;
                }
            }
        }
    }
}

 
/* ---- make_q3_quants：照抄 llama.cpp ggml-quants.c（MIT）----
   返回该子块的 scale（float，带符号），L[] 写 0..2*nmax 的无符号量化索引。 */
static float mt_make_q3_quants(int n, int nmax, const float *x, int8_t *L, int do_rmse){
    float max = 0.0f, amax = 0.0f;
    for(int i = 0; i < n; i++){
        float ax = fabsf(x[i]);
        if(ax > amax){ amax = ax; max = x[i]; }
    }
    if(amax < 1e-15f){
        for(int i = 0; i < n; i++) L[i] = 0;
        return 0.0f;
    }
    float iscale = -(float)nmax / max;
    if(do_rmse){
        float sumlx = 0.0f, suml2 = 0.0f;
        for(int i = 0; i < n; i++){
            int l = nearest_int_local(iscale * x[i]);
            if(l < -nmax) l = -nmax;
            if(l > nmax-1) l = nmax-1;
            L[i] = (int8_t)l;
            float w = x[i]*x[i];
            sumlx += w*x[i]*l;
            suml2 += w*(float)(l*l);
        }
        for(int itry = 0; itry < 5; itry++){
            int n_changed = 0;
            for(int i = 0; i < n; i++){
                float w  = x[i]*x[i];
                float slx = sumlx - w*x[i]*L[i];
                if(slx > 0){
                    float sl2 = suml2 - w*(float)L[i]*(float)L[i];
                    int new_l = nearest_int_local(x[i]*sl2/slx);
                    if(new_l < -nmax) new_l = -nmax;
                    if(new_l > nmax-1) new_l = nmax-1;
                    if(new_l != L[i]){
                        slx += w*x[i]*new_l;
                        sl2 += w*(float)new_l*(float)new_l;
                        if(sl2 > 0 && slx*slx*suml2 > sumlx*sumlx*sl2){
                            L[i] = (int8_t)new_l;
                            sumlx = slx; suml2 = sl2;
                            ++n_changed;
                        }
                    }
                }
            }
            if(!n_changed) break;
        }
        for(int i = 0; i < n; i++) L[i] += nmax;
        return suml2 > 0.0f ? sumlx/suml2 : 0.0f;
    }
    for(int i = 0; i < n; i++){
        int l = nearest_int_local(iscale * x[i]);
        if(l < -nmax) l = -nmax;
        if(l > nmax-1) l = nmax-1;
        L[i] = (int8_t)(l + nmax);
    }
    return 1.0f/iscale;
}

 

void mt_quantize_row_q3_K_pub(const float *x, block_q3_K *y, int64_t k){
    const int nb = (int)(k / QK_K);
    int8_t L[QK_K];
    float scales[QK_K/16];

    for(int i = 0; i < nb; i++){
        float max_scale = 0.0f, amax = 0.0f;
        for(int j = 0; j < QK_K/16; j++){
            scales[j] = mt_make_q3_quants(16, 4, x + 16*j, L + 16*j, 1);
            float s = fabsf(scales[j]);
            if(s > amax){ amax = s; max_scale = scales[j]; }
        }

        memset(y[i].scales, 0, 12);
        if(max_scale != 0.0f){
            float iscale = -32.0f/max_scale;
            for(int j = 0; j < QK_K/16; j++){
                int l = nearest_int_local(iscale*scales[j]);
                if(l < -32) l = -32;
                if(l >  31) l =  31;
                l += 32;                                    
                if(j < 8) y[i].scales[j]      = (uint8_t)(l & 0xF);
                else      y[i].scales[j-8]   |= (uint8_t)((l & 0xF) << 4);
                l >>= 4;                                    
                y[i].scales[j%4 + 8] |= (uint8_t)(l << (2*(j/4)));
            }
            y[i].d = fp32_to_fp16(1.0f/iscale);
        } else {
            y[i].d = fp32_to_fp16(0.0f);
        }

        for(int j = 0; j < QK_K/16; j++){
            int sc = (j < 8) ? (y[i].scales[j] & 0xF) : (y[i].scales[j-8] >> 4);
            sc = (sc | (((y[i].scales[8 + j%4] >> (2*(j/4))) & 3) << 4)) - 32;
            float d = fp16_to_fp32(y[i].d) * (float)sc;
            if(d == 0.0f) continue;
            for(int ii = 0; ii < 16; ii++){
                int l = nearest_int_local(x[16*j + ii]/d);
                if(l < -4) l = -4;
                if(l >  3) l =  3;
                L[16*j + ii] = (int8_t)(l + 4);
            }
        }

        memset(y[i].hmask, 0, QK_K/8);
        {
            int m = 0;
            uint8_t hm = 1;
            for(int j = 0; j < QK_K; j++){
                if(L[j] > 3){
                    y[i].hmask[m] |= hm;
                    L[j] -= 4;
                }
                if(++m == QK_K/8){ m = 0; hm <<= 1; }
            }
        }
        for(int j = 0; j < QK_K; j += 128){
            for(int l = 0; l < 32; l++){
                y[i].qs[j/4 + l] = (uint8_t)(L[j+l] | (L[j+l+32] << 2) | (L[j+l+64] << 4) | (L[j+l+96] << 6));
            }
        }

        x += QK_K;
    }
}

 

void mt_quantize_row_tq1_0_pub(const float *x, block_tq1_0 *y, int64_t k){
    const int nb = (int)(k / QK_K);
    const int nqs = (int)sizeof(y->qs);
    const int nqh = (int)sizeof(y->qh);
    for(int i = 0; i < nb; i++){
        float amax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float v = fabsf(x[j]); if(v > amax) amax = v; }
        const float d  = amax;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        for(int j = 0; j < nqs - nqs % 32; j += 32){
            for(int m = 0; m < 32; m++){
                uint8_t q = 0;
                for(int n = 0; n < 5; n++){
                    int xi = (int)lroundf(x[m + n*32]*id) + 1;
                    q = (uint8_t)(q*3 + xi);
                }
                q = (uint8_t)(((uint16_t)q*256 + 242) / 243);
                y[i].qs[j+m] = q;
            }
            x += 5*32;
        }
        for(int j = nqs - nqs % 32; j < nqs; j += 16){
            for(int m = 0; m < 16; m++){
                uint8_t q = 0;
                for(int n = 0; n < 5; n++){
                    int xi = (int)lroundf(x[m + n*16]*id) + 1;
                    q = (uint8_t)(q*3 + xi);
                }
                q = (uint8_t)(((uint16_t)q*256 + 242) / 243);
                y[i].qs[j+m] = q;
            }
            x += 5*16;
        }
        for(int j = 0; j < nqh; j++){
            uint8_t q = 0;
            for(int m = 0; m < 4; m++){
                int xi = (int)lroundf(x[j + m*nqh]*id) + 1;
                q = (uint8_t)(q*3 + xi);
            }
            q = (uint8_t)(q*3);           
            q = (uint8_t)(((uint16_t)q*256 + 242) / 243);
            y[i].qh[j] = q;
        }
        x += 4*nqh;
    }
}

/* IQ4_NL 16 项码本（与 mt_quant.c 的 kvalues_iq4nl 同一份，那边是 static 所以这里复制）
   来源 llama.cpp ggml-common.h（MIT） */
static const int8_t mt_kv_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

 

void mt_quantize_row_iq4_xs_pub(const float *x, block_iq4_xs *y, int64_t k){
    const int nb = (int)(k / QK_K);
    const int nsb = QK_K/32;

    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float dl[32];
        float max_scale = 0.0f, amax_scale = 0.0f;

        for(int ib = 0; ib < nsb; ib++){
            const float *xb = xp + ib*32;
            float amax = 0.0f;
            for(int j = 0; j < 32; j++){ float a = fabsf(xb[j]); if(a > amax) amax = a; }
            float scale = amax > 0.0f ? amax/127.0f : 0.0f;
            if(scale != 0.0f){
                for(int itry = 0; itry < 2; itry++){
                    float sumqx = 0.0f, sumq2 = 0.0f;
                    float inv = 1.0f/scale;
                    for(int j = 0; j < 32; j++){
                        int q = mt_iq4nl_nearest(xb[j]*inv);
                        float fv = (float)mt_kv_iq4nl[q];
                        sumqx += xb[j]*fv;
                        sumq2 += fv*fv;
                    }
                    if(sumq2 > 0.0f) scale = sumqx/sumq2;
                }
            }
            dl[ib] = scale;
            if(fabsf(scale) > amax_scale){ amax_scale = fabsf(scale); max_scale = scale; }
        }

        const float d  = -max_scale/32.0f;
        const float id = d != 0.0f ? 1.0f/d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        y[i].scales_h = 0;
        memset(y[i].scales_l, 0, sizeof(y[i].scales_l));

        for(int ib = 0; ib < nsb; ib++){
            int l = nearest_int_local(id*dl[ib]);
            if(l < -32) l = -32;
            if(l >  31) l =  31;
            float dlv = d*(float)l;
            float idl = dlv != 0.0f ? 1.0f/dlv : 0.0f;
            uint8_t *q = y[i].qs + ib*16;
            for(int j = 0; j < 16; j++){
                int lo = mt_iq4nl_nearest(xp[ib*32 + j]*idl);
                int hi = mt_iq4nl_nearest(xp[ib*32 + j + 16]*idl);
                q[j] = (uint8_t)(lo | (hi << 4));
            }
            l += 32;
            uint8_t ll = (uint8_t)(l & 0xF);
            uint8_t lh = (uint8_t)(l >> 4);
            if(ib % 2 == 0) y[i].scales_l[ib/2]  = ll;
            else            y[i].scales_l[ib/2] |= (uint8_t)(ll << 4);
            y[i].scales_h |= (uint16_t)(lh << (2*ib));
        }
    }
}

 

void mt_quantize_row_iq2_xxs_pub(const float *x, block_iq2_xxs *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float amax[8]; float gmax = 0.0f;
        for(int ib = 0; ib < 8; ib++){
            amax[ib] = 0.0f;
            for(int j = 0; j < 32; j++){
                float a = fabsf(xp[32*ib + j]);
                if(a > amax[ib]) amax[ib] = a;
            }
            if(amax[ib] > gmax) gmax = amax[ib];
        }
        if(gmax <= 0.0f){
            memset(y[i].qs, 0, sizeof(y[i].qs));
            y[i].d = 0;
            continue;
        }

        const float d = gmax/166.625f;           
        y[i].d = fp32_to_fp16(d);

        uint32_t q2[16];
        memset(q2, 0, sizeof(q2));

        for(int ib = 0; ib < 8; ib++){
            const float *xb = xp + 32*ib;
            int sc0 = 0;
            if(d > 0.0f){
                float want = amax[ib]/(0.25f*d);      
                sc0 = nearest_int_local(want - 0.5f);
                if(sc0 < 0)  sc0 = 0;
                if(sc0 > 15) sc0 = 15;
            }
             

            int    best_sc  = sc0;
            float  best_err = 3.4e38f;
            int    best_idx[4];
            uint32_t best_sgn[4];
            memset(best_idx, 0, sizeof(best_idx));
            memset(best_sgn, 0, sizeof(best_sgn));

            for(int t = -1; t <= 1; t++){
                int sc = sc0 + t;
                if(sc < 0)  continue;
                if(sc > 15) continue;
                const float dl = d*(float)(0.5f + (float)sc)*0.25f;
                float err = 0.0f;
                int    idx[4]; uint32_t sg[4];
                for(int kk = 0; kk < 4; kk++){
                    float xval[8]; uint32_t sgn = 0;
                    for(int j = 0; j < 8; j++){
                        float v = xb[8*kk + j];
                        if(v >= 0.0f) xval[j] =  v;
                        else        { xval[j] = -v; sgn |= (1u << j); }
                    }
                     

                    {
                        int nflip = 0;
                        for(int j = 0; j < 8; j++) if(sgn & (1u << j)) nflip++;
                        if(nflip & 1){
                            int imin = 0;
                            for(int j = 1; j < 8; j++) if(xval[j] < xval[imin]) imin = j;
                            xval[imin] = -xval[imin];
                            sgn ^= (1u << imin);
                        }
                        sgn &= 127u;
                    }
                    float bd = 3.4e38f; int bi = 0;
                    for(int g = 0; g < 256; g++){
                        const int8_t *pg = (const int8_t*)(iq2xxs_grid + g);
                        float d2 = 0.0f;
                        for(int j = 0; j < 8; j++){
                            float diff = dl*(float)pg[j] - xval[j];
                            d2 += diff*diff;
                        }
                        if(d2 < bd){ bd = d2; bi = g; }
                    }
                    idx[kk] = bi; sg[kk] = sgn; err += bd;
                }
                if(err < best_err){
                    best_err = err; best_sc = sc;
                    for(int kk = 0; kk < 4; kk++){ best_idx[kk] = idx[kk]; best_sgn[kk] = sg[kk]; }
                }
            }

            for(int kk = 0; kk < 4; kk++){
                q2[2*ib]   |= (uint32_t)best_idx[kk] << (8*kk);
                q2[2*ib+1] |= best_sgn[kk] << (7*kk);
            }
            q2[2*ib+1] |= (uint32_t)best_sc << 28;
        }
        memcpy(y[i].qs, q2, sizeof(y[i].qs));
    }
}

 

 
static int iq_grid_match_u8(const void *grid, int cnt, int per, int stride,
                            const float *absv, float dl, float *err_out){
    int bi = 0; float bd = 3.4e38f;
    for(int g = 0; g < cnt; g++){
        const uint8_t *pg = (const uint8_t*)((const char*)grid + (int64_t)g*stride);
        float d2 = 0.0f;
        for(int j = 0; j < per; j++){
            float diff = dl*(float)pg[j] - absv[j];
            d2 += diff*diff;
        }
        if(d2 < bd){ bd = d2; bi = g; }
    }
    if(err_out) *err_out = bd;
    return bi;
}

 
static int iq_grid_match_i8(const void *grid, int cnt, const float *zv,
                            float delta, float *err_out){
    const int8_t *g8 = (const int8_t*)grid;
    int bi = 0; float bd = 3.4e38f;
    for(int g = 0; g < cnt; g++){
        const int8_t *pg = g8 + g*8;
        float d2 = 0.0f;
        for(int j = 0; j < 8; j++){
            float diff = zv[j] - ((float)pg[j] + delta);
            d2 += diff*diff;
        }
        if(d2 < bd){ bd = d2; bi = g; }
    }
    if(err_out) *err_out = bd;
    return bi;
}

 

static uint8_t iq_sign7_fix(uint32_t *sgn, const float *absv, int per){
    int nf = 0;
    for(int j = 0; j < per; j++) if(*sgn & (1u << j)) nf++;
    if(nf & 1){
        int im = 0;
        for(int j = 1; j < per; j++) if(absv[j] < absv[im]) im = j;
        *sgn ^= (1u << im);
    }
    return (uint8_t)(*sgn & 127u);
}

 
static int iq_est_scale_4(float amax, float d, float mult, float gridmax){
    if(d <= 0.0f) return 0;
    int sc = nearest_int_local(amax/(mult*d*gridmax) - 0.5f);
    if(sc < 0) sc = 0;
    if(sc > 15) sc = 15;
    return sc;
}

 

void mt_quantize_row_iq3_xxs_pub(const float *x, block_iq3_xxs *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        if(gmax <= 0.0f){ memset(y[i].qs, 0, sizeof(y[i].qs)); y[i].d = 0; continue; }
        const float d = gmax/(7.75f*62.0f);    
        y[i].d = fp32_to_fp16(d);

        uint8_t *qs = y[i].qs;
        uint8_t *sa = qs + QK_K/4;
        for(int ib = 0; ib < QK_K/32; ib++){
            const float *xb = xp + 32*ib;
            float am = 0.0f;
            for(int j = 0; j < 32; j++){ float a = fabsf(xb[j]); if(a > am) am = a; }
            int sc0 = iq_est_scale_4(am, d, 0.5f, 62.0f);
            int best_sc = sc0; float best_err = 3.4e38f;
            uint8_t best_g[8]; uint8_t best_sg[4];
            for(int t = -1; t <= 1; t++){
                int sc = sc0 + t; if(sc < 0 || sc > 15) continue;
                const float dl = d*(0.5f + (float)sc)*0.5f;
                float err = 0.0f; uint8_t g[8]; uint8_t sg[4];
                for(int l = 0; l < 4; l++){
                    float av[8]; uint32_t sgn = 0;
                    for(int j = 0; j < 8; j++){
                        float v = xb[8*l + j];
                        if(v >= 0.0f) av[j] =  v;
                        else         { av[j] = -v; sgn |= (1u << j); }
                    }
                    sg[l] = iq_sign7_fix(&sgn, av, 8);
                    float e1, e2;
                    g[2*l+0] = (uint8_t)iq_grid_match_u8(iq3xxs_grid, 256, 4, 4, av,    dl, &e1);
                    g[2*l+1] = (uint8_t)iq_grid_match_u8(iq3xxs_grid, 256, 4, 4, av+4,  dl, &e2);
                    err += e1 + e2;
                }
                if(err < best_err){
                    best_err = err; best_sc = sc;
                    memcpy(best_g, g, 8); memcpy(best_sg, sg, 4);
                }
            }
            for(int l = 0; l < 4; l++){ qs[2*l+0] = best_g[2*l+0]; qs[2*l+1] = best_g[2*l+1]; }
            uint32_t aux = 0;
            for(int l = 0; l < 4; l++) aux |= (uint32_t)best_sg[l] << (7*l);
            aux |= (uint32_t)best_sc << 28;
            memcpy(sa + 4*ib, &aux, 4);
            qs += 8;
        }
    }
}

 

void mt_quantize_row_iq2_xs_pub(const float *x, block_iq2_xs *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        if(gmax <= 0.0f){ memset(y[i].qs, 0, sizeof(y[i].qs)); memset(y[i].scales, 0, sizeof(y[i].scales)); y[i].d = 0; continue; }
        const float d = gmax/(3.875f*43.0f);    
        y[i].d = fp32_to_fp16(d);

        for(int ib = 0; ib < QK_K/32; ib++){
            const float *xb = xp + 32*ib;
            float am0 = 0.0f, am1 = 0.0f;
            for(int j = 0; j < 16; j++){ float a = fabsf(xb[j]);  if(a > am0) am0 = a; }
            for(int j = 16; j < 32; j++){ float a = fabsf(xb[j]); if(a > am1) am1 = a; }
            int s0 = iq_est_scale_4(am0, d, 0.25f, 43.0f);
            int s1 = iq_est_scale_4(am1, d, 0.25f, 43.0f);
            y[i].scales[ib] = (uint8_t)(s0 | (s1 << 4));
            float dl[2] = { d*(0.5f+(float)s0)*0.25f, d*(0.5f+(float)s1)*0.25f };
            for(int l = 0; l < 4; l++){
                float av[8]; uint32_t sgn = 0;
                for(int j = 0; j < 8; j++){
                    float v = xb[8*l + j];
                    if(v >= 0.0f) av[j] =  v;
                    else         { av[j] = -v; sgn |= (1u << j); }
                }
                uint8_t sg = iq_sign7_fix(&sgn, av, 8);
                int idx = iq_grid_match_u8(iq2xs_grid, 512, 8, 8, av, dl[l/2], NULL);
                y[i].qs[4*ib + l] = (uint16_t)(idx | ((uint16_t)sg << 9));
            }
        }
    }
}

 

void mt_quantize_row_iq3_s_pub(const float *x, block_iq3_s *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        if(gmax <= 0.0f){ memset(y[i].qs,0,sizeof(y[i].qs)); memset(y[i].qh,0,sizeof(y[i].qh));
                          memset(y[i].signs,0,sizeof(y[i].signs)); memset(y[i].scales,0,sizeof(y[i].scales)); y[i].d = 0; continue; }
        const float d = gmax/(31.0f*15.0f);    
        y[i].d = fp32_to_fp16(d);

        uint8_t *qs = y[i].qs, *sg = y[i].signs, *qh = y[i].qh;
        for(int p = 0; p < QK_K/64; p++){
            const float *xa = xp + 64*p, *xb = xa + 32;
            float aa = 0.0f, ab = 0.0f;
            for(int j = 0; j < 32; j++){ float a = fabsf(xa[j]); if(a > aa) aa = a; }
            for(int j = 0; j < 32; j++){ float b = fabsf(xb[j]); if(b > ab) ab = b; }
            int s0 = iq_est_scale_4(aa, d, 2.0f, 15.0f);
            int s1 = iq_est_scale_4(ab, d, 2.0f, 15.0f);
            y[i].scales[p] = (uint8_t)(s0 | (s1 << 4));
            float dl[2] = { d*(1.0f + 2.0f*(float)s0), d*(1.0f + 2.0f*(float)s1) };

            for(int half = 0; half < 2; half++){
                const float *xh = half ? xb : xa;
                uint8_t *qhh = qh + half;
                float dlh = dl[half];
                uint32_t sgn[4];
                for(int l = 0; l < 4; l++){
                    uint32_t sg1 = 0;
                    for(int j = 0; j < 8; j++)
                        if(xh[8*l + j] < 0.0f) sg1 |= (1u << j);
                    sgn[l] = sg1;
                }
                int gidx[8];
                 

                for(int pass = 0; pass < 2; pass++){
                    for(int l = 0; l < 4; l++){
                        float av1[4], av2[4];
                        for(int j = 0; j < 4; j++){
                            float v = xh[8*l + j];     av1[j] = v >= 0.0f ? v : -v;
                            v = xh[8*l + 4 + j];       av2[j] = v >= 0.0f ? v : -v;
                        }
                        gidx[2*l+0] = iq_grid_match_u8(iq3s_grid, 512, 4, 4, av1, dlh, NULL);
                        gidx[2*l+1] = iq_grid_match_u8(iq3s_grid, 512, 4, 4, av2, dlh, NULL);
                    }
                    float sxg = 0.0f, sgg = 0.0f;
                    for(int l = 0; l < 8; l++){
                        const uint8_t *pg = (const uint8_t*)(iq3s_grid + gidx[l]);
                        for(int j = 0; j < 4; j++){
                            float a = fabsf(xh[4*l + j]);
                            sxg += a*(float)pg[j];
                            sgg += (float)pg[j]*(float)pg[j];
                        }
                    }
                    if(sgg > 0.0f && d > 0.0f){
                        int sc = nearest_int_local(((sxg/sgg)/d - 1.0f)*0.5f);
                        if(sc < 0)  sc = 0;
                        if(sc > 15) sc = 15;
                        dlh = d*(1.0f + 2.0f*(float)sc);
                        if(half == 0) s0 = sc; else s1 = sc;
                        y[i].scales[p] = (uint8_t)(s0 | (s1 << 4));
                    }
                }
                for(int l = 0; l < 4; l++){
                    sg[l] = (uint8_t)(sgn[l] & 255u);
                    int g1 = gidx[2*l+0], g2 = gidx[2*l+1];
                    qs[2*l+0] = (uint8_t)(g1 & 255);
                    qs[2*l+1] = (uint8_t)(g2 & 255);
                    qhh[0] |= (uint8_t)(((g1 >> 8) & 1) << (2*l));
                    qhh[0] |= (uint8_t)(((g2 >> 8) & 1) << (2*l+1));
                }
                qs += 8; sg += 4;
            }
            qh += 2;
        }
    }
}

 

void mt_quantize_row_iq2_s_pub(const float *x, block_iq2_s *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        if(gmax <= 0.0f){ memset(y[i].qs,0,sizeof(y[i].qs)); memset(y[i].qh,0,sizeof(y[i].qh));
                          memset(y[i].scales,0,sizeof(y[i].scales)); y[i].d = 0; continue; }
        const float d = gmax/(3.875f*43.0f);
        y[i].d = fp32_to_fp16(d);

        uint8_t *qs = y[i].qs;
        uint8_t *sg = qs + QK_K/8;
        const uint8_t *qhp = y[i].qh;
        for(int ib = 0; ib < QK_K/32; ib++){
            const float *xb = xp + 32*ib;
            float am0 = 0.0f, am1 = 0.0f;
            for(int j = 0; j < 16; j++){ float a = fabsf(xb[j]);  if(a > am0) am0 = a; }
            for(int j = 16; j < 32; j++){ float a = fabsf(xb[j]); if(a > am1) am1 = a; }
            int s0 = iq_est_scale_4(am0, d, 0.25f, 43.0f);
            int s1 = iq_est_scale_4(am1, d, 0.25f, 43.0f);
            float dl[2] = { d*(0.5f+(float)s0)*0.25f, d*(0.5f+(float)s1)*0.25f };

             

            int idxs[4];    
            for(int pass = 0; pass < 2; pass++){
                 
                for(int l = 0; l < 4; l++){
                    float av[8];
                    for(int j = 0; j < 8; j++){
                        float v = xb[8*l + j];
                        av[j] = v >= 0.0f ? v : -v;
                    }
                    idxs[l] = iq_grid_match_u8(iq2s_grid, 1024, 8, 8, av, dl[l/2], NULL);
                }
                 
                for(int h = 0; h < 2; h++){
                    float sxg = 0.0f, sgg = 0.0f;
                    for(int l = 2*h; l < 2*h+2; l++){
                        const uint8_t *pg = (const uint8_t*)(iq2s_grid + idxs[l]);
                        for(int j = 0; j < 8; j++){
                            float av = fabsf(xb[8*l + j]);
                            sxg += av*(float)pg[j];
                            sgg += (float)pg[j]*(float)pg[j];
                        }
                    }
                    if(sgg > 0.0f && d > 0.0f){
                        float dnew = sxg/sgg;
                        int sc = nearest_int_local(dnew/(0.25f*d) - 0.5f);
                        if(sc < 0)  sc = 0;
                        if(sc > 15) sc = 15;
                        if(h == 0) s0 = sc; else s1 = sc;
                        dl[h] = d*(0.5f + (float)sc)*0.25f;
                    }
                }
            }
            y[i].scales[ib] = (uint8_t)(s0 | (s1 << 4));
            for(int l = 0; l < 4; l++){
                qs[l] = (uint8_t)(idxs[l] & 255);
                y[i].qh[ib] |= (uint8_t)(((idxs[l] >> 8) & 3) << (2*l));
                 
                uint32_t sgn = 0;
                for(int j = 0; j < 8; j++) if(xb[8*l + j] < 0.0f) sgn |= (1u << j);
                sg[l] = (uint8_t)(sgn & 255u);
            }
            qs += 4; sg += 4;
        }
        (void)qhp;
    }
}

 

#define MT_IQ1S_D_ENC 0.125f
static int iq1_est_scale_7(float amax, float d){
    if(d <= 0.0f) return 0;
    int s = nearest_int_local((amax/(d*1.125f) - 1.0f)/2.0f);
    if(s < 0) s = 0;
    if(s > 7) s = 7;
    return s;
}
void mt_quantize_row_iq1_s_pub(const float *x, block_iq1_s *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        if(gmax <= 0.0f){ memset(y[i].qs,0,sizeof(y[i].qs)); memset(y[i].qh,0,sizeof(y[i].qh)); y[i].d = 0; continue; }
        const float d = gmax/(15.0f*1.125f);
        y[i].d = fp32_to_fp16(d);

        uint8_t *qs = y[i].qs;
        uint16_t *qh = y[i].qh;
        for(int ib = 0; ib < QK_K/32; ib++){
            const float *xb = xp + 32*ib;
            float am = 0.0f, mean = 0.0f;
            for(int j = 0; j < 32; j++){ float a = fabsf(xb[j]); if(a > am) am = a; mean += xb[j]; }
            mean /= 32.0f;
            int s = iq1_est_scale_7(am, d);
            float dl = d*(2*(float)s + 1.0f);
            float delta = mean >= 0.0f ? MT_IQ1S_D_ENC : -MT_IQ1S_D_ENC;
            uint16_t h = (uint16_t)(s << 12);
            if(delta < 0.0f) h |= 0x8000u;
            for(int l = 0; l < 4; l++){
                float zv[8];
                for(int j = 0; j < 8; j++) zv[j] = xb[8*l + j]/dl;
                int idx = iq_grid_match_i8(iq1s_grid, 2048, zv, delta, NULL);
                qs[l] = (uint8_t)(idx & 255);
                h |= (uint16_t)(((idx >> 8) & 7) << (3*l));
            }
            qh[ib] = h;
            qs += 4;
        }
    }
}

 

void mt_quantize_row_iq1_m_pub(const float *x, block_iq1_m *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float *xp = x + (int64_t)i*QK_K;
        float gmax = 0.0f;
        for(int j = 0; j < QK_K; j++){ float a = fabsf(xp[j]); if(a > gmax) gmax = a; }
        memset(y[i].qs, 0, sizeof(y[i].qs));
        memset(y[i].qh, 0, sizeof(y[i].qh));
        memset(y[i].scales, 0, sizeof(y[i].scales));
        if(gmax <= 0.0f) continue;
        const float d = gmax/15.0f;
        uint16_t su = fp32_to_fp16(d);

        uint16_t *sc = (uint16_t*)y[i].scales;
        for(int g = 0; g < QK_K/16; g++){
            const float *xg = xp + 16*g;
            float am = 0.0f, mean = 0.0f;
            for(int j = 0; j < 16; j++){ float a = fabsf(xg[j]); if(a > am) am = a; mean += xg[j]; }
            mean /= 16.0f;
            int s = iq1_est_scale_7(am, d);
            sc[g/4] |= (uint16_t)(s << (3*(g%4)));
            float dl = d*(2*(float)s + 1.0f);
            float delta = mean >= 0.0f ? MT_IQ1S_D_ENC : -MT_IQ1S_D_ENC;
            for(int kk = 0; kk < 2; kk++){
                float zv[8];
                for(int j = 0; j < 8; j++) zv[j] = xg[8*kk + j]/dl;
                int idx = iq_grid_match_i8(iq1s_grid, 2048, zv, delta, NULL);
                y[i].qs[2*g + kk] = (uint8_t)(idx & 255);
                y[i].qh[g] |= (uint8_t)(((idx >> 8) & 7) << (4*kk));
                if(delta < 0.0f) y[i].qh[g] |= (uint8_t)(kk == 0 ? 0x08 : 0x80);
            }
        }
         
        sc[0] |= (uint16_t)((su & 0x000F) << 12);
        sc[1] |= (uint16_t)((su & 0x00F0) <<  8);
        sc[2] |= (uint16_t)((su & 0x0F00) <<  4);
        sc[3] |= (uint16_t)((su & 0xF000) <<  0);
    }
}

int mt_quantize_row(int type, const float *x, void *out, int64_t k){
    switch(type){
        case MT_GGML_TYPE_Q8_0: mt_quantize_row_q8_0_pub(x, (block_q8_0*)out, k); return 0;
        case MT_GGML_TYPE_Q4_K: mt_quantize_row_q4_K_pub(x, (block_q4_K*)out, k); return 0;
        case MT_GGML_TYPE_Q5_K: mt_quantize_row_q5_K_pub(x, (block_q5_K*)out, k); return 0;
        case MT_GGML_TYPE_Q6_K: mt_quantize_row_q6_K_pub(x, (block_q6_K*)out, k); return 0;
        case MT_GGML_TYPE_Q2_K: mt_quantize_row_q2_K_pub(x, (block_q2_K*)out, k); return 0;
        case MT_GGML_TYPE_Q3_K: mt_quantize_row_q3_K_pub(x, (block_q3_K*)out, k); return 0;
        case MT_GGML_TYPE_TQ1_0: mt_quantize_row_tq1_0_pub(x, (block_tq1_0*)out, k); return 0;
        case MT_GGML_TYPE_IQ4_XS: mt_quantize_row_iq4_xs_pub(x, (block_iq4_xs*)out, k); return 0;
        case MT_GGML_TYPE_IQ2_XXS: mt_quantize_row_iq2_xxs_pub(x, (block_iq2_xxs*)out, k); return 0;
        case MT_GGML_TYPE_Q4_0: mt_quantize_row_q4_0_pub(x, (block_q4_0*)out, k); return 0;
        case MT_GGML_TYPE_Q4_1: mt_quantize_row_q4_1_pub(x, (block_q4_1*)out, k); return 0;
        case MT_GGML_TYPE_Q5_0: mt_quantize_row_q5_0_pub(x, (block_q5_0*)out, k); return 0;
        case MT_GGML_TYPE_Q5_1: mt_quantize_row_q5_1_pub(x, (block_q5_1*)out, k); return 0;
        case MT_GGML_TYPE_TQ2_0: mt_quantize_row_tq2_0_pub(x, (block_tq2_0*)out, k); return 0;
        case MT_GGML_TYPE_MXFP4: mt_quantize_row_mxfp4_pub(x, (block_mxfp4*)out, k); return 0;
        case MT_GGML_TYPE_IQ4_NL: mt_quantize_row_iq4_nl_pub(x, (block_iq4_nl*)out, k); return 0;
        case MT_GGML_TYPE_IQ3_XXS: mt_quantize_row_iq3_xxs_pub(x, (block_iq3_xxs*)out, k); return 0;
        case MT_GGML_TYPE_IQ2_XS:  mt_quantize_row_iq2_xs_pub (x, (block_iq2_xs*)out,  k); return 0;
        case MT_GGML_TYPE_IQ3_S:   mt_quantize_row_iq3_s_pub  (x, (block_iq3_s*)out,   k); return 0;
        case MT_GGML_TYPE_IQ2_S:   mt_quantize_row_iq2_s_pub  (x, (block_iq2_s*)out,   k); return 0;
        case MT_GGML_TYPE_IQ1_S:   mt_quantize_row_iq1_s_pub  (x, (block_iq1_s*)out,   k); return 0;
        case MT_GGML_TYPE_IQ1_M:   mt_quantize_row_iq1_m_pub  (x, (block_iq1_m*)out,   k); return 0;
        default: return -1;
    }
}
