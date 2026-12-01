/* x86-64 AVX2 kernels.
 *
 * The default build is portable (-mtune=native, no -march), so the compiler will
 * not emit AVX2 for the generic C code.  The hot quantized dot products are
 * therefore provided twice: the portable C version in mt_quant.c, and the AVX2
 * version here, selected at runtime by mt_x86_avx2().  Files are compiled with
 * plain flags and only the functions below carry target("avx2"), so the binary
 * still runs on pre-AVX2 CPUs (they simply take the C path).
 */

#include "mt_quant.h"

#if defined(__x86_64__) || defined(__i386__)

#include <immintrin.h>
#include <string.h>
#include <stdint.h>

int mt_x86_avx2(void){
    static int ok = -1;
    if(ok < 0){
        __builtin_cpu_init();
        ok = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return ok;
}

#define MT_AVX2 __attribute__((target("avx2")))

/* 32 int8 pairs -> 8 int32 partial sums */
MT_AVX2 static inline __m256i mt_dot32_avx2(const int8_t *a, const int8_t *b){
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i ax = _mm256_sign_epi8(va, va);      /* |a| */
    __m256i sy = _mm256_sign_epi8(vb, va);      /* b * sign(a) */
    __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}

MT_AVX2 static inline int32_t mt_hsum256_avx2(__m256i v){
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* ---- Q4_K ------------------------------------------------------------- */

MT_AVX2 float mt_vec_dot_q4_K_q8_K_avx2(const block_q4_K *w, const block_q8_K *a, int nb){
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    const uint8_t *scales = (const uint8_t*)&utmp[0];
    const uint8_t *mins   = (const uint8_t*)&utmp[2];
    const __m128i m4 = _mm_set1_epi8(0x0F);
    int8_t aux8[QK_K];
    float sumf = 0.f;

    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = a[i].qs;

        int8_t *p = aux8;
        for(int j = 0; j < QK_K/64; j++){
            __m128i v0 = _mm_loadu_si128((const __m128i *)(q4));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(q4 + 16));
            _mm_storeu_si128((__m128i *)(p +  0), _mm_and_si128(v0, m4));
            _mm_storeu_si128((__m128i *)(p + 16), _mm_and_si128(v1, m4));
            _mm_storeu_si128((__m128i *)(p + 32),
                             _mm_and_si128(_mm_srli_epi16(v0, 4), m4));
            _mm_storeu_si128((__m128i *)(p + 48),
                             _mm_and_si128(_mm_srli_epi16(v1, 4), m4));
            p += 64;
            q4 += 32;
        }

        memcpy(utmp, w[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for(int j = 0; j < QK_K/16; j++) sumi += a[i].bsums[j] * mins[j/2];

        __m256i acc = _mm256_setzero_si256();
        const int8_t *pp = aux8;
        for(int j = 0; j < QK_K/32; j++){
            __m256i v = mt_dot32_avx2(pp, q8);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, _mm256_set1_epi32((int)scales[j])));
            q8 += 32; pp += 32;
        }
        sumf += fp16_to_fp32(w[i].d) * a[i].d * (float)mt_hsum256_avx2(acc);
        const float dmin = fp16_to_fp32(w[i].dmin) * a[i].d;
        sumf -= dmin * sumi;
    }
    return sumf;
}

/* ---- Q6_K ------------------------------------------------------------- */

MT_AVX2 float mt_vec_dot_q6_K_q8_K_avx2(const block_q6_K *w, const block_q8_K *a, int nb){
    const __m128i m4  = _mm_set1_epi8(0x0F);
    const __m128i m2  = _mm_set1_epi8(0x03);
    const __m128i c32 = _mm_set1_epi8(32);
    int8_t aux8[QK_K];
    float sumf = 0.f;

    for(int i = 0; i < nb; i++){
        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *q8 = a[i].qs;
        int8_t *p = aux8;

        for(int j = 0; j < QK_K; j += 128){
            for(int h = 0; h < 2; h++){
                __m128i ql0 = _mm_loadu_si128((const __m128i *)(ql + h*16));
                __m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + 32 + h*16));
                __m128i qhv = _mm_loadu_si128((const __m128i *)(qh + h*16));

                __m128i v0 = _mm_or_si128(_mm_and_si128(ql0, m4),
                                          _mm_slli_epi16(_mm_and_si128(qhv, m2), 4));
                __m128i v1 = _mm_or_si128(_mm_and_si128(ql1, m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m2), 4));
                __m128i v2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m2), 4));
                __m128i v3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m4),
                                          _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m2), 4));

                _mm_storeu_si128((__m128i *)(p + h*16 +   0), _mm_sub_epi8(v0, c32));
                _mm_storeu_si128((__m128i *)(p + h*16 +  32), _mm_sub_epi8(v1, c32));
                _mm_storeu_si128((__m128i *)(p + h*16 +  64), _mm_sub_epi8(v2, c32));
                _mm_storeu_si128((__m128i *)(p + h*16 +  96), _mm_sub_epi8(v3, c32));
            }
            p += 128;
            ql += 64; qh += 32;
        }

        __m256i acc = _mm256_setzero_si256();
        const int8_t *pp = aux8;
        const int8_t *s8 = w[i].scales;
        for(int j = 0; j < QK_K/32; j++){
            __m256i v = mt_dot32_avx2(pp, q8);
            /* Q6_K has one int8 scale per 16 values, so the two 128-bit halves
               of the 32-wide dot carry different scales. */
            __m256i s = _mm256_set_m128i(_mm_set1_epi32((int)s8[j*2 + 1]),
                                         _mm_set1_epi32((int)s8[j*2]));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, s));
            q8 += 32; pp += 32;
        }
        sumf += fp16_to_fp32(w[i].d) * a[i].d * (float)mt_hsum256_avx2(acc);
    }
    return sumf;
}

/* ---- f32 dot (prefill: dequantize a weight row once, reuse for every token) */

MT_AVX2 float mt_dot_f32_avx2(const float *a, const float *b, int n){
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for(; i + 16 <= n; i += 16){
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    {
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float r = _mm_cvtss_f32(s);
        for(; i < n; i++) r += a[i] * b[i];
        return r;
    }
}

/* ---- Q8_0 / Q4_0 / Q5_0 ------------------------------------------------ */

MT_AVX2 static inline int32_t mt_dot16_avx2(const __m128i a, const __m128i b){
    __m128i p16 = _mm_maddubs_epi16(_mm_sign_epi8(a, a), _mm_sign_epi8(b, a));
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    p32 = _mm_hadd_epi32(p32, p32);
    p32 = _mm_hadd_epi32(p32, p32);
    return _mm_cvtsi128_si32(p32);
}

MT_AVX2 float mt_vec_dot_q5_0_q8_0_avx2(const block_q5_0 *w, const block_q8_0 *a, int nb){
    const __m128i m4   = _mm_set1_epi8(0x0F);
    const __m128i c16  = _mm_set1_epi8(16);
    const __m128i bits = _mm_setr_epi8(1,2,4,8,16,32,64,(char)0x80,
                                       1,2,4,8,16,32,64,(char)0x80);
    const __m128i sh_lo = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i sh_hi = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m128i zero = _mm_setzero_si128();
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        uint32_t qh32; memcpy(&qh32, w[i].qh, 4);
        __m128i qh = _mm_cvtsi32_si128((int)qh32);
        __m128i qs = _mm_loadu_si128((const __m128i *)w[i].qs);

        /* 5th bit -> 0x10 in the matching lane */
        __m128i b_lo = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, sh_lo), bits), zero);
        __m128i b_hi = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, sh_hi), bits), zero);
        __m128i lo = _mm_or_si128(_mm_and_si128(qs, m4),
                                  _mm_andnot_si128(b_lo, c16));
        __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qs, 4), m4),
                                  _mm_andnot_si128(b_hi, c16));
        lo = _mm_sub_epi8(lo, c16);
        hi = _mm_sub_epi8(hi, c16);

        int32_t sumi = mt_dot16_avx2(lo, _mm_loadu_si128((const __m128i *)a[i].qs))
                     + mt_dot16_avx2(hi, _mm_loadu_si128((const __m128i *)(a[i].qs + 16)));
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

MT_AVX2 float mt_vec_dot_q8_0_q8_0_avx2(const block_q8_0 *w, const block_q8_0 *a, int nb){
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        int32_t sumi = mt_hsum256_avx2(mt_dot32_avx2(w[i].qs, a[i].qs));
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

MT_AVX2 float mt_vec_dot_q4_0_q8_0_avx2(const block_q4_0 *w, const block_q8_0 *a, int nb){
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i c8 = _mm_set1_epi8(8);
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        __m128i q  = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, m4), c8);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m4), c8);
        __m128i a0 = _mm_loadu_si128((const __m128i *)a[i].qs);
        __m128i a1 = _mm_loadu_si128((const __m128i *)(a[i].qs + 16));

        __m128i p0 = _mm_maddubs_epi16(_mm_sign_epi8(lo, lo), _mm_sign_epi8(a0, lo));
        __m128i p1 = _mm_maddubs_epi16(_mm_sign_epi8(hi, hi), _mm_sign_epi8(a1, hi));
        __m128i s  = _mm_add_epi32(_mm_madd_epi16(p0, _mm_set1_epi16(1)),
                                   _mm_madd_epi16(p1, _mm_set1_epi16(1)));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        int32_t sumi = _mm_cvtsi128_si32(s);
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

#else  /* not x86 */

int mt_x86_avx2(void){ return 0; }

/* Stubs keep the dispatch code linkable on ARM and other architectures.
   mt_x86_avx2() is always 0 there, so these are never called. */
float mt_vec_dot_q4_K_q8_K_avx2(const block_q4_K *w, const block_q8_K *a, int nb){
    (void)w; (void)a; (void)nb; return 0.f;
}
float mt_vec_dot_q6_K_q8_K_avx2(const block_q6_K *w, const block_q8_K *a, int nb){
    (void)w; (void)a; (void)nb; return 0.f;
}
float mt_vec_dot_q8_0_q8_0_avx2(const block_q8_0 *w, const block_q8_0 *a, int nb){
    (void)w; (void)a; (void)nb; return 0.f;
}
float mt_vec_dot_q4_0_q8_0_avx2(const block_q4_0 *w, const block_q8_0 *a, int nb){
    (void)w; (void)a; (void)nb; return 0.f;
}
float mt_vec_dot_q5_0_q8_0_avx2(const block_q5_0 *w, const block_q8_0 *a, int nb){
    (void)w; (void)a; (void)nb; return 0.f;
}
float mt_dot_f32_avx2(const float *a, const float *b, int n){
    (void)a; (void)b; (void)n; return 0.f;
}

#endif
