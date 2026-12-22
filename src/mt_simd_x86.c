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
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

static void mt_h2f_init(void);
static void mt_q6s_init(void);

int mt_x86_avx2(void){
    static int ok = -1;
    if(ok < 0){
        __builtin_cpu_init();
        ok = __builtin_cpu_supports("avx2") ? 1 : 0;
        if(ok){ mt_h2f_init(); mt_q6s_init(); mt_dequant_row_x86_hook = mt_dequant_row_x86; }
    }
    return ok;
}

#define MT_AVX2 __attribute__((target("avx2,f16c,fma")))

/* rows are at most a few hundred blocks; keep the scratch buffer in frame */
#define MT_DOT_MAX_BLK 512

MT_AVX2 static inline float mt_d16(uint16_t h){ return _cvtsh_ss(h); }

/* fp16 -> fp32 lookup, 256 KiB, built once: replaces two vpinsrw+vcvtph2ps
   per block with a single scalar load. */
static float g_h2f[65536];
static int   g_h2f_ok = 0;
static void  mt_h2f_init(void){
    if (g_h2f_ok) return;
    for (int i = 0; i < 65536; i++) g_h2f[i] = fp16_to_fp32((uint16_t)i);
    g_h2f_ok = 1;
}
#define MT_H2F(p) g_h2f[*(const uint16_t *)(p)]

MT_AVX2 static inline float mt_hsum256_ps(__m256 v){
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

/* ------------------------------------------------------------------------
 * The kernels below are written straight from the block layouts declared in
 * mt_quant.h.  Each super-block carries its scales/minimums packed in a few
 * bytes; they are unpacked with ordinary integer arithmetic into small local
 * arrays and broadcast per sub-block, so the inner loops only ever touch the
 * quantized payload plus one broadcast each.  A format's zero point is applied
 * as a single scalar correction per super-block rather than being folded into
 * the vector accumulator.
 * ------------------------------------------------------------------------ */

/* ---- Q4_K: 8 sub-blocks x 32 values, 6-bit scale + 6-bit min each ------ */

MT_AVX2 static inline void mt_k4_unpack(int j, const uint8_t *q, int *sc, int *mn){
    if (j < 4){
        *sc = q[j] & 0x3F;
        *mn = q[j + 4] & 0x3F;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

MT_AVX2 static inline __m256i mt_k4_sc16(const uint8_t *s){
    uint32_t u0, u1, u2;
    memcpy(&u0, s, 4); memcpy(&u1, s + 4, 4); memcpy(&u2, s + 8, 4);
    const uint32_t m3f = 0x3F3F3F3Fu, m0f = 0x0F0F0F0Fu, m03 = 0x03030303u;
    const uint32_t a = u0 & m3f;
    const uint32_t b = (u2 & m0f) | (((u0 >> 6) & m03) << 4);
    const uint32_t c = u1 & m3f;
    const uint32_t d = ((u2 >> 4) & m0f) | (((u1 >> 6) & m03) << 4);
    return _mm256_cvtepu8_epi16(_mm_set_epi32((int)d, (int)c, (int)b, (int)a));
}

MT_AVX2 static inline float mt_hsum128_ps(__m128 m){
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

MT_AVX2 static inline float mt_q4k_dot_one(const block_q4_K *w, const block_q8_K *a,
                                           int nb, const __m256i nib){
    __m256 acc  = _mm256_setzero_ps();
    __m128 cacc = _mm_setzero_ps();

    for (int i = 0; i < nb; i++){
        const __m256i sc16 = mt_k4_sc16(w[i].scales);
        int16_t sv[16];
        _mm256_storeu_si256((__m256i *)sv, sc16);

        /* minimum term: one madd over the 16 activation sums of this block */
        const __m128i bs0  = _mm_loadu_si128((const __m128i *)a[i].bsums);
        const __m128i bs1  = _mm_loadu_si128((const __m128i *)(a[i].bsums + 8));
        const __m128i q8s  = _mm_hadd_epi16(bs0, bs1);
        const __m128i mins = _mm256_extracti128_si256(sc16, 1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);

        const uint8_t *qs = w[i].qs;
        const int8_t  *y  = a[i].qs;
        __m256i sumi = _mm256_setzero_si256();

        for (int g = 0; g < 4; g++){
            const __m256i v  = _mm256_loadu_si256((const __m256i *)qs); qs += 32;
            __m256i lo = _mm256_and_si256(v, nib);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
            __m256i y0 = _mm256_loadu_si256((const __m256i *)(y + 64*g));
            __m256i y1 = _mm256_loadu_si256((const __m256i *)(y + 64*g + 32));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(lo, y0), _mm256_set1_epi16(sv[2*g])));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(
                       _mm256_maddubs_epi16(hi, y1), _mm256_set1_epi16(sv[2*g + 1])));
        }

        const float d = a[i].d;
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi),
                               _mm256_set1_ps(MT_H2F(&w[i].d) * d), acc);
        cacc = _mm_fmadd_ps(_mm_cvtepi32_ps(prod),
                            _mm_set1_ps(-MT_H2F(&w[i].dmin) * d), cacc);
    }

    return mt_hsum256_ps(acc) + mt_hsum128_ps(cacc);
}

MT_AVX2 float mt_vec_dot_q4_K_q8_K_avx2(const block_q4_K *w, const block_q8_K *a, int nb){
    return mt_q4k_dot_one(w, a, nb, _mm256_set1_epi8(0x0F));
}

MT_AVX2 static __attribute__((unused)) inline __m256i mt_q4kl_group(const uint8_t *qs, const int8_t *y, int g,
                                            __m256i nib, __m256i c8, __m256i ones){
    __m256i v = _mm256_loadu_si256((const __m256i *)qs);
    if(g == 3) v = _mm256_blend_epi32(v, _mm256_set1_epi32((int)0x88888888u), 0xC0);
    __m256i lo = _mm256_sub_epi8(_mm256_and_si256(v, nib), c8);
    __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(v, 4), nib), c8);
    __m256i y0 = _mm256_loadu_si256((const __m256i *)y);
    __m256i y1 = _mm256_loadu_si256((const __m256i *)(y + 32));
    __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(lo), _mm256_sign_epi8(y0, lo));
    __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(hi), _mm256_sign_epi8(y1, hi));
    return _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
}

MT_AVX2 float mt_vec_dot_q4kl_q8_K(const block_q4kl *w, const block_q8_K *a, int nb){
    const __m256i nib = _mm256_set1_epi8(0x0F);
    const __m256i c8  = _mm256_set1_epi8(8);
    const __m256i ones __attribute__((unused))= _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for(int i = 0; i < nb; i++){
        uint32_t sl; memcpy(&sl, w[i].sc, 4);
        uint32_t sh = w[i].sc[4];
        int sv[8];
        for(int j = 0; j < 6; j++) sv[j] = (int)((sl >> (5*j)) & 31u);
        sv[6] = (int)(((sl >> 30) | (sh << 2)) & 31u);
        sv[7] = (int)((sh >> 3) & 31u);
        __m256i sumi = _mm256_setzero_si256();
        for(int g = 0; g < 4; g++){
            const uint8_t *qs = w[i].qs + g * 32;
            const int8_t *y = a[i].qs + g * 64;
            __m256i v = _mm256_loadu_si256((const __m256i *)qs);
            if(g == 3) v = _mm256_blend_epi32(v, _mm256_set1_epi32((int)0x88888888u), 0xC0);
            __m256i lo = _mm256_sub_epi8(_mm256_and_si256(v, nib), c8);
            __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(v, 4), nib), c8);
            __m256i y0 = _mm256_loadu_si256((const __m256i *)y);
            __m256i y1 = _mm256_loadu_si256((const __m256i *)(y + 32));
            __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(lo), _mm256_sign_epi8(y0, lo));
            __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(hi), _mm256_sign_epi8(y1, hi));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)sv[2*g])));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)sv[2*g+1])));
        }
        float d = MT_H2F(&w[i].d) * a[i].d / 31.0f;
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
    }
    return mt_hsum256_ps(acc);
}
/* ---- Q6_K: 2 halves x 128 values, one int8 scale per 16 values --------- */

/* For group g of a 32-value vector the 16 scale lanes hold scale 2g for the
   first eight lanes and 2g+1 for the rest.  The small index set is generated
   once at startup instead of being written out by hand. */
static uint8_t g_q6s_idx[4][16];
static int     g_q6s_ok = 0;
static void mt_q6s_init(void){
    if (g_q6s_ok) return;
    for (int g = 0; g < 4; g++)
        for (int j = 0; j < 16; j++)
            g_q6s_idx[g][j] = (uint8_t)(j < 8 ? 2*g : 2*g + 1);
    g_q6s_ok = 1;
}

MT_AVX2 float mt_vec_dot_q6_K_q8_K_avx2(const block_q6_K *w, const block_q8_K *a, int nb){
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i mc0 = _mm256_set1_epi8((char)0xC0);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256 acc  = _mm256_setzero_ps();
    __m256 cacc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++){
        const int8_t *sc = w[i].scales;

        /* the stored values are 0..63, the real value is q - 32; the per-block
           activation sums are already available as int16, so the zero point is
           one multiply-accumulate over 16 lanes instead of a scalar loop */
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        const __m256i bs16 = _mm256_loadu_si256((const __m256i *)a[i].bsums);

        const uint8_t *ql = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *y  = a[i].qs;
        __m256i sumi = _mm256_setzero_si256();

        for (int half = 0; half < 2; half++){
            const __m256i qa = _mm256_loadu_si256((const __m256i *)ql); ql += 32;
            const __m256i qb = _mm256_loadu_si256((const __m256i *)ql); ql += 32;
            const __m256i hb = _mm256_loadu_si256((const __m256i *)qh); qh += 32;

            const __m256i lo0 = _mm256_and_si256(qa, m0f);
            const __m256i lo1 = _mm256_and_si256(qb, m0f);
            const __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
            const __m256i lo3 = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

            const __m256i q0 = _mm256_or_si256(lo0,
                _mm256_slli_epi16(_mm256_and_si256(hb, m03), 4));
            const __m256i q1 = _mm256_or_si256(lo1,
                _mm256_slli_epi16(_mm256_and_si256(hb, m0c), 2));
            const __m256i q2 = _mm256_or_si256(lo2,
                _mm256_and_si256(hb, m30));
            const __m256i q3 = _mm256_or_si256(lo3,
                _mm256_srli_epi16(_mm256_and_si256(hb, mc0), 2));

            const int8_t *s  = sc + 8*half;
            const int8_t *yp = y  + 128*half;

            const __m256i p0 = _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i *)(yp)));
            const __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(yp + 32)));
            const __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(yp + 64)));
            const __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(yp + 96)));

            const __m128i s8 = _mm_loadu_si128((const __m128i *)s);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(
                       _mm_shuffle_epi8(s8, _mm_loadu_si128((const __m128i *)g_q6s_idx[0]))), p0));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(
                       _mm_shuffle_epi8(s8, _mm_loadu_si128((const __m128i *)g_q6s_idx[1]))), p1));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(
                       _mm_shuffle_epi8(s8, _mm_loadu_si128((const __m128i *)g_q6s_idx[2]))), p2));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_cvtepi8_epi16(
                       _mm_shuffle_epi8(s8, _mm_loadu_si128((const __m128i *)g_q6s_idx[3]))), p3));
        }

        const float d = a[i].d * MT_H2F(&w[i].d);
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
        cacc = _mm256_fmadd_ps(
                   _mm256_cvtepi32_ps(_mm256_madd_epi16(sc16, bs16)),
                   _mm256_set1_ps(-32.0f * d), cacc);
    }

    return mt_hsum256_ps(_mm256_add_ps(acc, cacc));
}

/* ---- f32 dot (prefill: dequantize a weight row once, reuse for every token) */

MT_AVX2 float mt_dot_f32_avx2(const float *a, const float *b, int n){

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    int i = 0;
    for(; i + 32 <= n; i += 32){
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        __m256 b2 = _mm256_loadu_ps(b + i + 16);
        __m256 b3 = _mm256_loadu_ps(b + i + 24);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      b0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  b1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), b2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), b3, acc3);
    }
    for(; i + 8 <= n; i += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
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

/* ---- Q8_0 / Q4_0 -------------------------------------------------------- */

MT_AVX2 float mt_vec_dot_q8_0_q8_0_avx2(const block_q8_0 *w, const block_q8_0 *a, int nb){
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 1 < nb; i += 2){
        __m256i w0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i w1 = _mm256_loadu_si256((const __m256i *)w[i+1].qs);
        __m256i q0 = _mm256_loadu_si256((const __m256i *)a[i].qs);
        __m256i q1 = _mm256_loadu_si256((const __m256i *)a[i+1].qs);
        __m256i p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(q0, w0)), ones);
        __m256i p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(q1, w1)), ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0),
                              _mm256_set1_ps(mt_d16(w[i].d) * mt_d16(a[i].d)), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1),
                              _mm256_set1_ps(mt_d16(w[i+1].d) * mt_d16(a[i+1].d)), acc);
    }
    for (; i < nb; i++){
        __m256i w0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i q0 = _mm256_loadu_si256((const __m256i *)a[i].qs);
        __m256i p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(q0, w0)), ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0),
                              _mm256_set1_ps(mt_d16(w[i].d) * mt_d16(a[i].d)), acc);
    }
    return mt_hsum256_ps(acc);
}

/* 一块 q4_0（32 权重）配一块 q8_0：低半字节与高半字节拼进同一个 256 位寄存器，
   一次 maddubs 处理 32 个值，结果留在 8 lane 里不落地，块间只做浮点累加。 */
MT_AVX2 static inline __m256 mt_q4_0_blk(const block_q4_0 *wb, const block_q8_0 *ab,
                                 __m256i one, __m128i m4, __m128i c8){
    __m128i q  = _mm_loadu_si128((const __m128i *)wb->qs);
    __m128i lo = _mm_sub_epi8(_mm_and_si128(q, m4), c8);
    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m4), c8);
    __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    __m256i av = _mm256_loadu_si256((const __m256i *)ab->qs);
    __m256i p  = _mm256_maddubs_epi16(_mm256_abs_epi8(wv),
                                      _mm256_sign_epi8(av, wv));
    __m256i s  = _mm256_madd_epi16(p, one);
    float    sc = fp16_to_fp32(wb->d) * fp16_to_fp32(ab->d);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(sc));
}

MT_AVX2 float mt_vec_dot_q4_0_q8_0_avx2(const block_q4_0 *w, const block_q8_0 *a, int nb){
    const __m128i m4  = _mm_set1_epi8(0x0F);
    const __m128i c8  = _mm_set1_epi8(8);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for(; i + 1 < nb; i += 2){
        acc0 = _mm256_add_ps(acc0, mt_q4_0_blk(w + i,     a + i,     one, m4, c8));
        acc1 = _mm256_add_ps(acc1, mt_q4_0_blk(w + i + 1, a + i + 1, one, m4, c8));
    }
    for(; i < nb; i++)
        acc0 = _mm256_add_ps(acc0, mt_q4_0_blk(w + i, a + i, one, m4, c8));
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* ---- Q5_0: 32 values, 4-bit payload + 1 high bit each ------------------ */

MT_AVX2 float mt_vec_dot_q5_0_q8_0_avx2(const block_q5_0 *w, const block_q8_0 *a, int nb){
    const __m256i m4    = _mm256_set1_epi8(0x0F);
    const __m256i ones  = _mm256_set1_epi16(1);
    const __m256i neg16 = _mm256_set1_epi8((char)0xF0);
    /* lane k has to see bit k of the 32 high bits: spread the four bytes of the
       word over the lanes and keep one bit per lane */
    const __m256i bsrc = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
                                          2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmsk = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
                                          1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    __m256 acc = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
    int i = 0;

    for (; i + 3 < nb; i += 4){
        uint32_t h0, h1, h2, h3;
        memcpy(&h0, w[i].qh, 4);   memcpy(&h1, w[i+1].qh, 4);
        memcpy(&h2, w[i+2].qh, 4); memcpy(&h3, w[i+3].qh, 4);
        const __m128i p0 = _mm_loadu_si128((const __m128i *)w[i].qs);
        const __m128i p1 = _mm_loadu_si128((const __m128i *)w[i+1].qs);
        const __m128i p2 = _mm_loadu_si128((const __m128i *)w[i+2].qs);
        const __m128i p3 = _mm_loadu_si128((const __m128i *)w[i+3].qs);
        const __m256i n0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p0, 4), p0), m4);
        const __m256i n1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p1, 4), p1), m4);
        const __m256i n2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p2, 4), p2), m4);
        const __m256i n3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p3, 4), p3), m4);
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h0), bsrc);
        const __m256i s1 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h1), bsrc);
        const __m256i s2 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h2), bsrc);
        const __m256i s3 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h3), bsrc);
        const __m256i q0 = _mm256_or_si256(n0, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s0, bmsk), bmsk), neg16));
        const __m256i q1 = _mm256_or_si256(n1, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s1, bmsk), bmsk), neg16));
        const __m256i q2 = _mm256_or_si256(n2, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s2, bmsk), bmsk), neg16));
        const __m256i q3 = _mm256_or_si256(n3, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s3, bmsk), bmsk), neg16));
        const __m256i y0 = _mm256_loadu_si256((const __m256i *)a[i].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *)a[i+1].qs);
        const __m256i y2 = _mm256_loadu_si256((const __m256i *)a[i+2].qs);
        const __m256i y3 = _mm256_loadu_si256((const __m256i *)a[i+3].qs);
        const __m256i r0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(q0), _mm256_sign_epi8(y0, q0)), ones);
        const __m256i r1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(q1), _mm256_sign_epi8(y1, q1)), ones);
        const __m256i r2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(q2), _mm256_sign_epi8(y2, q2)), ones);
        const __m256i r3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(q3), _mm256_sign_epi8(y3, q3)), ones);
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r0),
                               _mm256_set1_ps(MT_H2F(&w[i].d) * MT_H2F(&a[i].d)), acc);
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1),
                               _mm256_set1_ps(MT_H2F(&w[i+1].d) * MT_H2F(&a[i+1].d)), acc);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2),
                               _mm256_set1_ps(MT_H2F(&w[i+2].d) * MT_H2F(&a[i+2].d)), acc2);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r3),
                               _mm256_set1_ps(MT_H2F(&w[i+3].d) * MT_H2F(&a[i+3].d)), acc2);
    }

    for (; i < nb; i++){
        uint32_t h;
        memcpy(&h, w[i].qh, 4);
        const __m128i p = _mm_loadu_si128((const __m128i *)w[i].qs);
        const __m256i n = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), m4);
        const __m256i s = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h), bsrc);
        const __m256i q = _mm256_or_si256(n, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s, bmsk), bmsk), neg16));
        const __m256i y = _mm256_loadu_si256((const __m256i *)a[i].qs);
        const __m256i r = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(y, q)), ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r),
                              _mm256_set1_ps(MT_H2F(&w[i].d) * MT_H2F(&a[i].d)), acc);
    }
    return mt_hsum256_ps(_mm256_add_ps(acc, acc2));
}

MT_AVX2 static void mt_dq_q8_0_blk(const void *sp, float *y, int nb){
    const block_q8_0 *x = (const block_q8_0 *)sp;
    for(int i = 0; i < nb; i++){
        const __m256i q = _mm256_loadu_si256((const __m256i *)x[i].qs);
        const __m256  d = _mm256_set1_ps(MT_H2F(&x[i].d));
        const __m128i q0 = _mm256_castsi256_si128(q);
        const __m128i q1 = _mm256_extracti128_si256(q, 1);
        _mm256_storeu_ps(y +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), d));
        _mm256_storeu_ps(y +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), d));
        _mm256_storeu_ps(y + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), d));
        _mm256_storeu_ps(y + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), d));
        y += 32;
    }
}

MT_AVX2 static void mt_dq_q5_0_blk(const void *sp, float *y, int nb){
    const block_q5_0 *x = (const block_q5_0 *)sp;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i neg16 = _mm256_set1_epi8((char)0xF0);
    const __m256i bsrc = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
                                          2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmsk = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
                                          1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    for(int i = 0; i < nb; i++){
        const __m128i p = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m256i n = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), m4);
        uint32_t h; memcpy(&h, x[i].qh, 4);
        const __m256i s = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h), bsrc);
        const __m256i q = _mm256_or_si256(n, _mm256_andnot_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(s, bmsk), bmsk), neg16));
        const __m256 d = _mm256_set1_ps(MT_H2F(&x[i].d));
        const __m128i q0 = _mm256_castsi256_si128(q);
        const __m128i q1 = _mm256_extracti128_si256(q, 1);
        _mm256_storeu_ps(y +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), d));
        _mm256_storeu_ps(y +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), d));
        _mm256_storeu_ps(y + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), d));
        _mm256_storeu_ps(y + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), d));
        y += 32;
    }
}

MT_AVX2 static inline void mt_dq32_i8(const __m256i q, float s0, float s1,
                                      float s2, float s3, float *dst){
    const __m128i a = _mm256_castsi256_si128(q);
    const __m128i b = _mm256_extracti128_si256(q, 1);
    _mm256_storeu_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), _mm256_set1_ps(s0)));
    _mm256_storeu_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), _mm256_set1_ps(s1)));
    _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), _mm256_set1_ps(s2)));
    _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))), _mm256_set1_ps(s3)));
}

MT_AVX2 static void mt_dq_q6_K_blk(const void *sp, float *y, int nb){
    const block_q6_K *x = (const block_q6_K *)sp;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i c32 = _mm256_set1_epi8(32);
    for(int i = 0; i < nb; i++){
        const float d = MT_H2F(&x[i].d);
        const uint8_t *ql = x[i].ql, *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        float *yp = y;
        for(int h = 0; h < 2; h++){
            const __m256i l0 = _mm256_loadu_si256((const __m256i *)(ql));
            const __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            const __m256i hb = _mm256_loadu_si256((const __m256i *)(qh));
            const __m256i lo0 = _mm256_and_si256(l0, m4);
            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(l0, 4), m4);
            const __m256i lo1 = _mm256_and_si256(l1, m4);
            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(l1, 4), m4);
            const __m256i b1 = _mm256_slli_epi16(_mm256_and_si256(hb, c3), 4);
            const __m256i b2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), c3), 4);
            const __m256i b3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), c3), 4);
            const __m256i b4 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), c3), 4);
            const __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(lo0, b1), c32);
            const __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(lo1, b2), c32);
            const __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(hi0, b3), c32);
            const __m256i q4 = _mm256_sub_epi8(_mm256_or_si256(hi1, b4), c32);
            const float s0 = d * (float)sc[0], s1 = d * (float)sc[1];
            const float s2 = d * (float)sc[2], s3 = d * (float)sc[3];
            const float s4 = d * (float)sc[4], s5 = d * (float)sc[5];
            const float s6 = d * (float)sc[6], s7 = d * (float)sc[7];
            mt_dq32_i8(q1, s0, s0, s1, s1, yp +  0);
            mt_dq32_i8(q2, s2, s2, s3, s3, yp + 32);
            mt_dq32_i8(q3, s4, s4, s5, s5, yp + 64);
            mt_dq32_i8(q4, s6, s6, s7, s7, yp + 96);
            yp += 128; ql += 64; qh += 32; sc += 8;
        }
        y += 256;
    }
}

int mt_dequant_row_x86(unsigned type, const void *src, float *dst, int64_t n){
    if(!src || !dst || n <= 0) return 0;
    if(!mt_x86_avx2()) return 0;
    if(n % 32 != 0) return 0;
    switch(type){
    case MT_GGML_TYPE_Q5_0: mt_dq_q5_0_blk(src, dst, (int)(n / 32)); return 1;
    case MT_GGML_TYPE_Q8_0: mt_dq_q8_0_blk(src, dst, (int)(n / 32)); return 1;
    case MT_GGML_TYPE_Q6_K: if(n % 256) return 0; mt_dq_q6_K_blk(src, dst, (int)(n / 256)); return 1;
    default: return 0;
    }
}

#define MT_MM5_DEF(N)                                                          \
MT_AVX2 static inline void mt_mm_q5_##N(const block_q5_0 *w,                    \
        const block_q8_0 *const *av, const float *asc, int nb, float *out){      \
    const __m256i m4    = _mm256_set1_epi8(0x0F);                               \
    const __m256i ones  = _mm256_set1_epi16(1);                                 \
    const __m256i neg16 = _mm256_set1_epi8((char)0xF0);                         \
    const __m256i bsrc  = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,    \
                                           2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);    \
    const __m256i bmsk  = _mm256_setr_epi8(1,2,4,8,16,32,64,-128,                \
                                           1,2,4,8,16,32,64,-128,               \
                                           1,2,4,8,16,32,64,-128,               \
                                           1,2,4,8,16,32,64,-128);              \
    __m256 acc[N];                                                              \
    for(int k = 0; k < N; k++) acc[k] = _mm256_setzero_ps();                     \
    for(int i = 0; i < nb; i++){                                                \
        uint32_t h; memcpy(&h, w[i].qh, 4);                                     \
        const __m128i p = _mm_loadu_si128((const __m128i *)w[i].qs);            \
        const __m256i n = _mm256_and_si256(                                     \
            _mm256_set_m128i(_mm_srli_epi16(p, 4), p), m4);                     \
        const __m256i s = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h), bsrc);  \
        const __m256i q = _mm256_or_si256(n, _mm256_andnot_si256(                \
            _mm256_cmpeq_epi8(_mm256_and_si256(s, bmsk), bmsk), neg16));        \
        const __m256i aq = _mm256_abs_epi8(q);                                  \
        const __m256 wd = _mm256_set1_ps(MT_H2F(&w[i].d));                       \
        for(int k = 0; k < N; k++){                                             \
            const __m256i y = _mm256_loadu_si256((const __m256i *)av[k][i].qs);  \
            const __m256i r = _mm256_madd_epi16(_mm256_maddubs_epi16(           \
                aq, _mm256_sign_epi8(y, q)), ones);                             \
            const __m256 ad = _mm256_set1_ps(asc[(size_t)k * nb + i]);         \
            acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(r), wd),  \
                                     ad, acc[k]);                               \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++){                                                 \
        __m128 lo = _mm256_castps256_ps128(acc[k]);                             \
        __m128 hi = _mm256_extractf128_ps(acc[k], 1);                           \
        __m128 r2 = _mm_add_ps(lo, hi);                                         \
        r2 = _mm_hadd_ps(r2, r2); r2 = _mm_hadd_ps(r2, r2);                      \
        out[k] = _mm_cvtss_f32(r2);                                             \
    }                                                                           \
}

#define MT_MM8_DEF(N)                                                          \
MT_AVX2 static inline void mt_mm_q8_##N(const block_q8_0 *w,                    \
        const block_q8_0 *const *av, const float *asc, int nb, float *out){      \
    const __m256i ones = _mm256_set1_epi16(1);                                  \
    __m256 acc[N];                                                              \
    for(int k = 0; k < N; k++) acc[k] = _mm256_setzero_ps();                     \
    for(int i = 0; i < nb; i++){                                                \
        const __m256i q  = _mm256_loadu_si256((const __m256i *)w[i].qs);        \
        const __m256i aq = _mm256_abs_epi8(q);                                  \
        const __m256 wd = _mm256_set1_ps(MT_H2F(&w[i].d));                       \
        for(int k = 0; k < N; k++){                                             \
            const __m256i y = _mm256_loadu_si256((const __m256i *)av[k][i].qs);  \
            const __m256i r = _mm256_madd_epi16(_mm256_maddubs_epi16(           \
                aq, _mm256_sign_epi8(y, q)), ones);                             \
            const __m256 ad = _mm256_set1_ps(asc[(size_t)k * nb + i]);         \
            acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(r), wd),  \
                                     ad, acc[k]);                               \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++){                                                 \
        __m128 lo = _mm256_castps256_ps128(acc[k]);                             \
        __m128 hi = _mm256_extractf128_ps(acc[k], 1);                           \
        __m128 r2 = _mm_add_ps(lo, hi);                                         \
        r2 = _mm_hadd_ps(r2, r2); r2 = _mm_hadd_ps(r2, r2);                      \
        out[k] = _mm_cvtss_f32(r2);                                             \
    }                                                                           \
}

MT_MM5_DEF(2) MT_MM5_DEF(4) MT_MM5_DEF(8) MT_MM5_DEF(12)
MT_MM8_DEF(2) MT_MM8_DEF(4) MT_MM8_DEF(8) MT_MM8_DEF(12)

#if defined(__GNUC__) || defined(__clang__)
#define MT_AVX512V __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,f16c,fma")))
#define MT_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx2,f16c,fma")))
#else
#define MT_AVX512
#endif

static int mt_x86_vnni(void){
    static int c = -1;
    if(c < 0){
        const char *e = getenv("MT_VNNI");
        int want = e ? atoi(e) : 0;
        c = (want && __builtin_cpu_supports("avx512vnni") &&
             __builtin_cpu_supports("avx512f") &&
             __builtin_cpu_supports("avx512bw")) ? 1 : 0;
    }
    return c;
}

static int mt_x86_avx512(void){
    static int c = -1;
    if(c < 0){
        const char *e = getenv("MT_AVX512");
        int want = e ? atoi(e) : 0;
        c = (want && __builtin_cpu_supports("avx512f") &&
             __builtin_cpu_supports("avx512bw")) ? 1 : 0;
    }
    return c;
}

MT_AVX2 static __m256 mt_exp256(__m256 x){
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    __m256 k = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ki = _mm256_cvtps_epi32(k);
    __m256i ex = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ex));
}

MT_AVX2 static void mt_silu_body(float *x, int n){
    int i = 0;
    for(; i + 7 < n; i += 8){
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 nv = _mm256_sub_ps(_mm256_setzero_ps(), v);
        nv = _mm256_max_ps(nv, _mm256_set1_ps(-80.f));
        nv = _mm256_min_ps(nv, _mm256_set1_ps(80.f));
        __m256 e = mt_exp256(nv);
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.f), e)));
    }
    for(; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}


int mt_silu_x86(float *x, int n){
    if(!mt_x86_avx2()) return -1;
    mt_silu_body(x, n);
    return 0;
}

MT_AVX2 static void mt_silu_mul_body(float *a, const float *b, int n){
    int i = 0;
    for(; i + 7 < n; i += 8){
        __m256 v = _mm256_loadu_ps(a + i);
        __m256 nv = _mm256_sub_ps(_mm256_setzero_ps(), v);
        nv = _mm256_max_ps(nv, _mm256_set1_ps(-80.f));
        nv = _mm256_min_ps(nv, _mm256_set1_ps(80.f));
        __m256 e = mt_exp256(nv);
        __m256 s = _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.f), e));
        _mm256_storeu_ps(a + i, _mm256_mul_ps(s, _mm256_loadu_ps(b + i)));
    }
    for(; i < n; i++) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
}

int mt_silu_mul_x86(float *a, const float *b, int n){
    if(!mt_x86_avx2() || !a || !b || n <= 0) return -1;
    mt_silu_mul_body(a, b, n);
    return 0;
}

MT_AVX2 static void mt_rms_norm_body(float *out, const float *x, const float *w, int n, float eps){
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for(; i + 15 < n; i += 16){
        __m256 a = _mm256_loadu_ps(x + i);
        __m256 b = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
        acc1 = _mm256_fmadd_ps(b, b, acc1);
    }
    for(; i + 7 < n; i += 8){
        __m256 a = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(a, a, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    float ss = _mm_cvtss_f32(s);
    for(; i < n; i++) ss += x[i] * x[i];
    float rms = sqrtf(ss / (float)n + eps);
    float inv = 1.0f / rms;
    __m256 vi = _mm256_set1_ps(inv);
    i = 0;
    for(; i + 7 < n; i += 8){
        __m256 xv = _mm256_mul_ps(_mm256_loadu_ps(x + i), vi);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(xv, _mm256_loadu_ps(w + i)));
    }
    for(; i < n; i++) out[i] = x[i] * inv * w[i];
}

int mt_rms_norm_x86(float *out, const float *x, const float *w, int n, float eps){
    if(!mt_x86_avx2() || !out || !x || !w || n <= 0) return -1;
    mt_rms_norm_body(out, x, w, n, eps);
    return 0;
}

MT_AVX2 static void mt_softmax_body(float *x, int n){
    int i = 0;
    __m256 vmax = _mm256_set1_ps(-3.0e38f);
    for(; i + 7 < n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
    __m128 lo = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
    float mx = _mm_cvtss_f32(lo);
    for(; i < n; i++) if(x[i] > mx) mx = x[i];

    __m256 vm = _mm256_set1_ps(mx);
    __m256 vs = _mm256_setzero_ps();
    i = 0;
    for(; i + 7 < n; i += 8){
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vm);
        d = _mm256_max_ps(d, _mm256_set1_ps(-80.f));
        __m256 e = mt_exp256(d);
        _mm256_storeu_ps(x + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(vs), _mm256_extractf128_ps(vs, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    float sum = _mm_cvtss_f32(s);
    for(; i < n; i++){
        float d = x[i] - mx;
        if(d < -80.f) d = -80.f;
        x[i] = expf(d);
        sum += x[i];
    }
    if(sum <= 0.0f) return;
    __m256 vi = _mm256_set1_ps(1.0f / sum);
    i = 0;
    for(; i + 7 < n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vi));
    float inv = 1.0f / sum;
    for(; i < n; i++) x[i] *= inv;
}

int mt_softmax_x86(float *x, int n){
    if(!mt_x86_avx2() || n <= 0) return -1;
    mt_softmax_body(x, n);
    return 0;
}

MT_AVX2 static void mt_mul_body(float *a, const float *b, int n){
    int i = 0;
    for(; i + 7 < n; i += 8)
        _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for(; i < n; i++) a[i] *= b[i];
}

int mt_mul_x86(float *a, const float *b, int n){
    if(!mt_x86_avx2()) return -1;
    mt_mul_body(a, b, n);
    return 0;
}

MT_AVX2 static inline __m256i mt_q5u256(const block_q5_0 *w){
    const __m256i m4    = _mm256_set1_epi8(0x0F);
    const __m256i bsrc  = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
                                           2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmsk  = _mm256_setr_epi8(1,2,4,8,16,32,64,-128,
                                           1,2,4,8,16,32,64,-128,
                                           1,2,4,8,16,32,64,-128,
                                           1,2,4,8,16,32,64,-128);
    const __m256i v16   = _mm256_set1_epi8(0x10);
    uint32_t h; memcpy(&h, w->qh, 4);
    const __m128i p = _mm_loadu_si128((const __m128i *)w->qs);
    const __m256i n = _mm256_and_si256(
        _mm256_set_m128i(_mm_srli_epi16(p, 4), p), m4);
    const __m256i sh = _mm256_shuffle_epi8(_mm256_set1_epi32((int)h), bsrc);
    const __m256i hi = _mm256_and_si256(_mm256_cmpeq_epi8(
        _mm256_and_si256(sh, bmsk), bmsk), v16);
    return _mm256_or_si256(n, hi);
}

MT_AVX512 static inline int mt_hsum512_epi32(__m512i v){
    __m256i a = _mm512_castsi512_si256(v);
    __m256i b = _mm512_extracti64x4_epi64(v, 1);
    a = _mm256_add_epi32(a, b);
    __m128i lo = _mm256_castsi256_si128(a);
    __m128i hi = _mm256_extracti128_si256(a, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

MT_AVX2 static inline int mt_hsum256_epi32(__m256i v){
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

typedef struct {
    int nq, np, nb;
    const block_q8_0 *const *av;
    const float *asc;
    float *scv;
    int32_t *cor;
    uint8_t *ypk;
} mt_q5v_ctx;

void mt_q5v_free(void *h){
    mt_q5v_ctx *c = (mt_q5v_ctx *)h;
    if(!c) return;
    free(c->scv); free(c->cor); free(c->ypk); free(c);
}

void *mt_q5v_prepare(const block_q8_0 *const *av, const float *asc, int nq, int nblk){
    if(!mt_x86_avx2() || !mt_x86_vnni() || nq < 1 || nq > 16 || nblk <= 0) return NULL;
    mt_q5v_ctx *c = (mt_q5v_ctx *)calloc(1, sizeof(*c));
    if(!c) return NULL;
    c->nq = nq; c->nb = nblk; c->np = (nblk + 1) / 2; c->av = av; c->asc = asc;
    size_t n = (size_t)nq * (size_t)c->np * 16;
    c->scv = (float *)aligned_alloc(64, n * sizeof(float));
    c->cor = (int32_t *)aligned_alloc(64, n * sizeof(int32_t));
    c->ypk = (uint8_t *)aligned_alloc(64, n * 64);
    if(!c->scv || !c->cor || !c->ypk){ mt_q5v_free(c); return NULL; }
    for(int k = 0; k < nq; k++){
        for(int p = 0; p < c->np; p++){
            const int i0 = 2*p, i1 = i0 + 1;
            const int has2 = (i1 < nblk);
            float scv[16];
            int32_t corv[16];
            const float sa = asc[(size_t)k*nblk + i0];
            const float sb = has2 ? asc[(size_t)k*nblk + i1] : 0.f;
            int sya = 0, syb = 0;
            for(int j = 0; j < 32; j++) sya += av[k][i0].qs[j];
            if(has2) for(int j = 0; j < 32; j++) syb += av[k][i1].qs[j];
            for(int l = 0; l < 8; l++){ scv[l] = sa; corv[l] = 0; }
            for(int l = 8; l < 16; l++){ scv[l] = sb; corv[l] = 0; }
            corv[0] = -16 * sya;
            corv[8] = -16 * syb;
            memcpy(c->scv + ((size_t)k*c->np + p)*16, scv, 64);
            memcpy(c->cor + ((size_t)k*c->np + p)*16, corv, 64);
            uint8_t *yp = c->ypk + ((size_t)k*c->np + p)*64;
            memcpy(yp, av[k][i0].qs, 32);
            if(has2) memcpy(yp + 32, av[k][i1].qs, 32);
            else memset(yp + 32, 0, 32);
        }
    }
    return c;
}

#define MT_Q5V_DEF(N)                                                          \
MT_AVX512V static void mt_q5v_row_##N(mt_q5v_ctx *c, const block_q5_0 *w, float *out){ \
    const int np = c->np, nb = c->nb;                                          \
    __m512 acc[N];                                                             \
    for(int k = 0; k < N; k++) acc[k] = _mm512_setzero_ps();                    \
    for(int p = 0; p < np; p++){                                               \
        const int i0 = 2*p, i1 = i0 + 1;                                       \
        const int has2 = (i1 < nb);                                            \
        __m512i u;                                                             \
        if(has2)                                                               \
            u = _mm512_inserti64x4(_mm512_castsi256_si512(mt_q5u256(w + i0)),  \
                                   mt_q5u256(w + i1), 1);                      \
        else                                                                   \
            u = _mm512_castsi256_si512(mt_q5u256(w + i0));                     \
        __m512 dwv;                                                            \
        if(has2)                                                               \
            dwv = _mm512_insertf32x8(_mm512_castps256_ps512(                   \
                    _mm256_set1_ps(MT_H2F(&w[i0].d))),                         \
                    _mm256_set1_ps(MT_H2F(&w[i1].d)), 1);                      \
        else                                                                   \
            dwv = _mm512_set1_ps(MT_H2F(&w[i0].d));                            \
        for(int k = 0; k < N; k++){                                            \
            const __m512i y = _mm512_load_si512((const void *)(c->ypk + ((size_t)k*np + p)*64)); \
            __m512i d64 = _mm512_dpbusd_epi32(_mm512_load_si512(                \
                (const void *)(c->cor + ((size_t)k*np + p)*16)), u, y);         \
            __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(d64), dwv);             \
            f = _mm512_mul_ps(f, _mm512_load_ps(c->scv + ((size_t)k*np + p)*16));\
            acc[k] = _mm512_add_ps(acc[k], f);                                 \
        }                                                                      \
    }                                                                          \
    for(int k = 0; k < N; k++) out[k] = _mm512_reduce_add_ps(acc[k]);           \
}

MT_Q5V_DEF(12) MT_Q5V_DEF(8) MT_Q5V_DEF(4) MT_Q5V_DEF(2) MT_Q5V_DEF(1)


MT_AVX512V static void mt_q5v_one_row(mt_q5v_ctx *c, const block_q5_0 *w, float *out){
    const int nq = c->nq;
    switch(nq){
    case 1: mt_q5v_row_1(c, w, out); return;
    case 2: mt_q5v_row_2(c, w, out); return;
    case 4: mt_q5v_row_4(c, w, out); return;
    case 8: mt_q5v_row_8(c, w, out); return;
    case 12: mt_q5v_row_12(c, w, out); return;
    default: break;
    }
    const int np = c->np, nb = c->nb;
    __m512 acc[16];
    for(int k = 0; k < nq; k++) acc[k] = _mm512_setzero_ps();
    for(int p = 0; p < np; p++){
        const int i0 = 2*p, i1 = i0 + 1;
        const int has2 = (i1 < nb);
        __m512i u;
        if(has2)
            u = _mm512_inserti64x4(_mm512_castsi256_si512(mt_q5u256(w + i0)),
                                   mt_q5u256(w + i1), 1);
        else
            u = _mm512_castsi256_si512(mt_q5u256(w + i0));
        const float d0 = MT_H2F(&w[i0].d);
        __m512 dwv;
        if(has2)
            dwv = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)),
                                     _mm256_set1_ps(MT_H2F(&w[i1].d)), 1);
        else
            dwv = _mm512_set1_ps(d0);
        for(int k = 0; k < nq; k++){
            const __m512i y = _mm512_load_si512((const void *)(c->ypk + ((size_t)k*np + p)*64));
            __m512i d64 = _mm512_dpbusd_epi32(_mm512_load_si512(
                (const void *)(c->cor + ((size_t)k*np + p)*16)), u, y);
            __m512 f = _mm512_cvtepi32_ps(d64);
            f = _mm512_mul_ps(f, dwv);
            f = _mm512_mul_ps(f, _mm512_load_ps(c->scv + ((size_t)k*np + p)*16));
            acc[k] = _mm512_add_ps(acc[k], f);
        }
    }
    for(int k = 0; k < nq; k++) out[k] = _mm512_reduce_add_ps(acc[k]);
}

MT_AVX512V static void mt_q4v_one_row(const block_q4_K *w, const block_q8_K *const *av,
                                      int nq, int nb, float *out){
    const __m256i nib = _mm256_set1_epi8(0x0F);
    float res[16];
    for(int k = 0; k < nq; k++) res[k] = 0.f;
    for(int i = 0; i < nb; i++){
        int sc[8], mn[8];
        for(int j = 0; j < 8; j++) mt_k4_unpack(j, w[i].scales, &sc[j], &mn[j]);
        const __m256i mnp = _mm256_setr_epi16(
            (short)mn[0], (short)mn[0], (short)mn[1], (short)mn[1],
            (short)mn[2], (short)mn[2], (short)mn[3], (short)mn[3],
            (short)mn[4], (short)mn[4], (short)mn[5], (short)mn[5],
            (short)mn[6], (short)mn[6], (short)mn[7], (short)mn[7]);
        const float wd  = MT_H2F(&w[i].d);
        const float wdm = MT_H2F(&w[i].dmin);
        __m512i tacc[16];
        for(int k = 0; k < nq; k++) tacc[k] = _mm512_setzero_si512();
        for(int c = 0; c < 4; c++){
            const __m256i v = _mm256_loadu_si256((const __m256i *)(w[i].qs + 32*c));
            const __m256i lo = _mm256_and_si256(v, nib);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), nib);
            const __m512i u = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i sv = _mm512_inserti32x8(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc[2*c])),
                _mm256_set1_epi32(sc[2*c+1]), 1);
            const int bo = 64*c;
            for(int k = 0; k < nq; k++){
                const __m512i y = _mm512_loadu_si512(
                    (const void *)(av[k][i].qs + bo));
                const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, y);
                tacc[k] = _mm512_add_epi32(tacc[k], _mm512_mullo_epi32(d, sv));
            }
        }
        for(int k = 0; k < nq; k++){
            const int64_t dot = (int64_t)mt_hsum512_epi32(tacc[k]);
            const int cc = mt_hsum256_epi32(_mm256_madd_epi16(mnp,
                _mm256_loadu_si256((const __m256i *)av[k][i].bsums)));
            res[k] += wd * av[k][i].d * (float)dot - wdm * av[k][i].d * (float)cc;
        }
    }
    for(int k = 0; k < nq; k++) out[k] = res[k];
}

int mt_q4v_row(const void *wrow, const block_q8_K *const *av, int nq, int nb, float *out){
    if(!mt_x86_avx2() || !mt_x86_vnni() || nq < 2 || nq > 16 || nb <= 0) return 0;
    mt_q4v_one_row((const block_q4_K *)wrow, av, nq, nb, out);
    return 1;
}

int mt_q5v_rows(void *h, const void *wrow, float *out){
    mt_q5v_ctx *c = (mt_q5v_ctx *)h;
    if(!c || !mt_x86_vnni()) return 0;
    mt_q5v_one_row(c, (const block_q5_0 *)wrow, out);
    return 1;
}

int mt_mm_multi_row(unsigned type, const void *wrow,
                    const block_q8_0 *const *av, const float *asc,
                    int nq, int nblk, float *out){
    if(!mt_x86_avx2() || nq < 1 || nblk <= 0) return 0;
    if(type == MT_GGML_TYPE_Q5_0){
        const block_q5_0 *w = (const block_q5_0 *)wrow;
        int k = 0;
        if(nq - k >= 12){ mt_mm_q5_12(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 12; }
        for(; nq - k >= 8; k += 8) mt_mm_q5_8(w, av + k, asc + (size_t)k * nblk, nblk, out + k);
        if(nq - k >= 4){ mt_mm_q5_4(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 4; }
        if(nq - k >= 2){ mt_mm_q5_2(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 2; }
        for(; k < nq; k++)
            out[k] = mt_vec_dot_q5_0_q8_0_avx2(w, av[k], nblk);
        return 1;
    }
    if(type == MT_GGML_TYPE_Q8_0){
        const block_q8_0 *w = (const block_q8_0 *)wrow;
        int k = 0;
        if(nq - k >= 12){ mt_mm_q8_12(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 12; }
        for(; nq - k >= 8; k += 8) mt_mm_q8_8(w, av + k, asc + (size_t)k * nblk, nblk, out + k);
        if(nq - k >= 4){ mt_mm_q8_4(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 4; }
        if(nq - k >= 2){ mt_mm_q8_2(w, av + k, asc + (size_t)k * nblk, nblk, out + k); k += 2; }
        for(; k < nq; k++)
            out[k] = mt_vec_dot_q8_0_q8_0_avx2(w, av[k], nblk);
        return 1;
    }
    return 0;
}


#define MT_MMK4512_DEF(N)                                                      \
MT_AVX512 static void mt_mmk512_q4_##N(const block_q4_K *w,                     \
        const block_q8_K *const *av, int nb, float *out){                       \
    const __m256i nib = _mm256_set1_epi8(0x0F);                                 \
    float res[N];                                                               \
    for(int k = 0; k < N; k++) res[k] = 0.f;                                    \
    for(int i = 0; i < nb; i++){                                                \
        int sc[8], mn[8];                                                       \
        for(int j = 0; j < 8; j++) mt_k4_unpack(j, w[i].scales, &sc[j], &mn[j]);\
        const __m256i mnp = _mm256_setr_epi16(                                  \
            (short)mn[0], (short)mn[0], (short)mn[1], (short)mn[1],             \
            (short)mn[2], (short)mn[2], (short)mn[3], (short)mn[3],             \
            (short)mn[4], (short)mn[4], (short)mn[5], (short)mn[5],             \
            (short)mn[6], (short)mn[6], (short)mn[7], (short)mn[7]);            \
        const float wd  = MT_H2F(&w[i].d);                                      \
        const float wdm = MT_H2F(&w[i].dmin);                                   \
        __m512i acc[N];                                                         \
        for(int k = 0; k < N; k++) acc[k] = _mm512_setzero_si512();             \
        for(int g = 0; g < 4; g++){                                             \
            const __m256i v = _mm256_loadu_si256(                               \
                (const __m256i *)(w[i].qs + 32*g));                             \
            const __m256i lo = _mm256_and_si256(v, nib);                        \
            const __m256i hi = _mm256_and_si256(                                \
                _mm256_srli_epi16(v, 4), nib);                                  \
            const __m512i qq = _mm512_inserti64x4(                              \
                _mm512_castsi256_si512(lo), hi, 1);                             \
            const __m512i sv = _mm512_inserti64x4(                              \
                _mm512_castsi256_si512(_mm256_set1_epi16((short)sc[2*g])),      \
                _mm256_set1_epi16((short)sc[2*g+1]), 1);                        \
            for(int k = 0; k < N; k++){                                         \
                const __m512i yv = _mm512_loadu_si512(                          \
                    (const void *)(av[k][i].qs + 64*g));                        \
                acc[k] = _mm512_add_epi32(acc[k], _mm512_madd_epi16(            \
                    _mm512_maddubs_epi16(qq, yv), sv));                         \
            }                                                                   \
        }                                                                       \
        for(int k = 0; k < N; k++){                                             \
            const float ad = av[k][i].d;                                        \
            const int c = mt_hsum256_epi32(_mm256_madd_epi16(mnp,               \
                _mm256_loadu_si256((const __m256i *)av[k][i].bsums)));          \
            res[k] += wd*ad*(float)mt_hsum512_epi32(acc[k]) - wdm*ad*(float)c;  \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++) out[k] = res[k];                                 \
}

MT_MMK4512_DEF(8) MT_MMK4512_DEF(4) MT_MMK4512_DEF(2)

#define MT_MMK4_DEF(N)                                                         \
MT_AVX2 static __attribute__((unused)) void mt_mmk_q4_##N(const block_q4_K *w,                          \
        const block_q8_K *const *av, int nb, float *out){                       \
    const __m256i nib = _mm256_set1_epi8(0x0F);                                 \
    __m256 facc[N], macc[N];                                                    \
    for(int k = 0; k < N; k++) facc[k] = macc[k] = _mm256_setzero_ps();          \
    for(int i = 0; i < nb; i++){                                                \
        int sc[8], mn[8];                                                       \
        for(int j = 0; j < 8; j++) mt_k4_unpack(j, w[i].scales, &sc[j], &mn[j]);\
        const __m256i mnp = _mm256_setr_epi16(                                  \
            (short)mn[0], (short)mn[0], (short)mn[1], (short)mn[1],             \
            (short)mn[2], (short)mn[2], (short)mn[3], (short)mn[3],             \
            (short)mn[4], (short)mn[4], (short)mn[5], (short)mn[5],             \
            (short)mn[6], (short)mn[6], (short)mn[7], (short)mn[7]);            \
        const float wd  = MT_H2F(&w[i].d);                                      \
        const float wdm = MT_H2F(&w[i].dmin);                                   \
        if(i + 1 < nb){                                                         \
            _mm_prefetch((const char *)(w + i + 1), _MM_HINT_T0);               \
            _mm_prefetch((const char *)(w + i + 1) + 64, _MM_HINT_T0);          \
            _mm_prefetch((const char *)(w + i + 1) + 128, _MM_HINT_T0);         \
        }                                                                       \
        __m256i s0 = _mm256_set1_epi16((short)sc[0]);                           \
        __m256i s1 = _mm256_set1_epi16((short)sc[1]);                           \
        __m256i s2 = _mm256_set1_epi16((short)sc[2]);                           \
        __m256i s3 = _mm256_set1_epi16((short)sc[3]);                           \
        __m256i s4 = _mm256_set1_epi16((short)sc[4]);                           \
        __m256i s5 = _mm256_set1_epi16((short)sc[5]);                           \
        __m256i s6 = _mm256_set1_epi16((short)sc[6]);                           \
        __m256i s7 = _mm256_set1_epi16((short)sc[7]);                           \
        for(int k = 0; k < N; k++){                                             \
            const int8_t *y = av[k][i].qs;                                      \
            __m256i lo = _mm256_and_si256(                                      \
                _mm256_loadu_si256((const __m256i *)(w[i].qs)), nib);           \
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(                    \
                _mm256_loadu_si256((const __m256i *)(w[i].qs)), 4), nib);       \
            __m256i a = _mm256_madd_epi16(_mm256_maddubs_epi16(lo,              \
                _mm256_loadu_si256((const __m256i *)y)), s0);                   \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(hi,  \
                _mm256_loadu_si256((const __m256i *)(y + 32))), s1));           \
            lo = _mm256_and_si256(                                              \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 32)), nib);      \
            hi = _mm256_and_si256(_mm256_srli_epi16(                            \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 32)), 4), nib);  \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(lo,  \
                _mm256_loadu_si256((const __m256i *)(y + 64))), s2));           \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(hi,  \
                _mm256_loadu_si256((const __m256i *)(y + 96))), s3));           \
            lo = _mm256_and_si256(                                              \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 64)), nib);      \
            hi = _mm256_and_si256(_mm256_srli_epi16(                            \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 64)), 4), nib);  \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(lo,  \
                _mm256_loadu_si256((const __m256i *)(y + 128))), s4));          \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(hi,  \
                _mm256_loadu_si256((const __m256i *)(y + 160))), s5));          \
            lo = _mm256_and_si256(                                              \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 96)), nib);      \
            hi = _mm256_and_si256(_mm256_srli_epi16(                            \
                _mm256_loadu_si256((const __m256i *)(w[i].qs + 96)), 4), nib);  \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(lo,  \
                _mm256_loadu_si256((const __m256i *)(y + 192))), s6));          \
            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(hi,  \
                _mm256_loadu_si256((const __m256i *)(y + 224))), s7));          \
            facc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a),                    \
                _mm256_set1_ps(wd * av[k][i].d), facc[k]);                      \
            macc[k] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(mnp,\
                _mm256_loadu_si256((const __m256i *)av[k][i].bsums))),          \
                _mm256_set1_ps(wdm * av[k][i].d), macc[k]);                     \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++)                                                  \
        out[k] = mt_hsum256_ps(_mm256_add_ps(facc[k], macc[k]));                \
}

MT_MMK4_DEF(8) MT_MMK4_DEF(4) MT_MMK4_DEF(2) MT_MMK4_DEF(1)

MT_AVX2 static __attribute__((unused)) inline __m256i mt_q6g(const __m256i q, const int8_t *y, const __m256i sc){
    return _mm256_madd_epi16(sc, _mm256_maddubs_epi16(q, _mm256_loadu_si256((const __m256i *)y)));
}

#define MT_MMK6_DEF(N)                                                         \
MT_AVX2 static __attribute__((unused)) void mt_mmk_q6_##N(const block_q6_K *w,                          \
        const block_q8_K *const *av, int nb, float *out){                       \
    const __m256i m03 = _mm256_set1_epi8(0x03);                                \
    const __m256i m0f = _mm256_set1_epi8(0x0F);                                \
    __m256 facc[N], macc[N];                                                    \
    for(int k = 0; k < N; k++) facc[k] = macc[k] = _mm256_setzero_ps();          \
    for(int i = 0; i < nb; i++){                                                \
        const float wd = MT_H2F(&w[i].d);                                       \
        if(i + 1 < nb){                                                         \
            _mm_prefetch((const char *)(w + i + 1), _MM_HINT_T0);               \
            _mm_prefetch((const char *)(w + i + 1) + 96, _MM_HINT_T0);          \
            _mm_prefetch((const char *)(w + i + 1) + 176, _MM_HINT_T0);         \
        }                                                                       \
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(              \
            (const __m128i *)w[i].scales));                                     \
        for(int k = 0; k < N; k++){                                             \
            __m256i a = _mm256_setzero_si256();                                 \
            for(int half = 0; half < 2; half++){                                \
                const int8_t *y = av[k][i].qs + 128*half;                        \
                const __m256i qa = _mm256_loadu_si256(                          \
                    (const __m256i *)(w[i].ql + 64*half));                      \
                const __m256i qb = _mm256_loadu_si256(                          \
                    (const __m256i *)(w[i].ql + 64*half + 32));                 \
                const __m256i hb = _mm256_loadu_si256(                          \
                    (const __m256i *)(w[i].qh + 32*half));                      \
                const __m128i s8 = _mm_loadu_si128(                             \
                    (const __m128i *)(w[i].scales + 8*half));                   \
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(qa, m0f),   \
                    _mm256_slli_epi16(_mm256_and_si256(hb, m03), 4));            \
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(qb, m0f),   \
                    _mm256_slli_epi16(_mm256_and_si256(                         \
                        _mm256_srli_epi16(hb, 2), m03), 4));                    \
                const __m256i q2 = _mm256_or_si256(                             \
                    _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f),            \
                    _mm256_slli_epi16(_mm256_and_si256(                         \
                        _mm256_srli_epi16(hb, 4), m03), 4));                    \
                const __m256i q3 = _mm256_or_si256(                             \
                    _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f),            \
                    _mm256_slli_epi16(_mm256_and_si256(                         \
                        _mm256_srli_epi16(hb, 6), m03), 4));                    \
                const __m256i s0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(s8,    \
                    _mm_loadu_si128((const __m128i *)g_q6s_idx[0])));           \
                const __m256i s1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(s8,    \
                    _mm_loadu_si128((const __m128i *)g_q6s_idx[1])));           \
                const __m256i s2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(s8,    \
                    _mm_loadu_si128((const __m128i *)g_q6s_idx[2])));           \
                const __m256i s3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(s8,    \
                    _mm_loadu_si128((const __m128i *)g_q6s_idx[3])));           \
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16( \
                    q0, _mm256_loadu_si256((const __m256i *)y)), s0));          \
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16( \
                    q1, _mm256_loadu_si256((const __m256i *)(y + 32))), s1));   \
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16( \
                    q2, _mm256_loadu_si256((const __m256i *)(y + 64))), s2));   \
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16( \
                    q3, _mm256_loadu_si256((const __m256i *)(y + 96))), s3));   \
            }                                                                   \
            const __m256i cc = _mm256_madd_epi16(sc16,                          \
                _mm256_loadu_si256((const __m256i *)av[k][i].bsums));           \
            const __m256 ad = _mm256_set1_ps(wd * av[k][i].d);                  \
            facc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), ad, facc[k]);      \
            macc[k] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(cc),                  \
                _mm256_set1_ps(32.0f * wd * av[k][i].d), macc[k]);              \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++)                                                  \
        out[k] = mt_hsum256_ps(_mm256_add_ps(facc[k], macc[k]));                \
}

MT_MMK6_DEF(8) MT_MMK6_DEF(4) MT_MMK6_DEF(2) MT_MMK6_DEF(1)


int mt_x8_ok(void){
    static int on = -1;
    if(on < 0){
        const char *e = getenv("MT_X8");
        on = (e && e[0] == '1' && e[1] == 0 && mt_x86_avx2()) ? 1 : 0;
    }
    return on;
}

void mt_x8_build(unsigned type, const void *w, int nb, uint8_t *q){
    if(type == MT_GGML_TYPE_Q4_K){
        const block_q4_K *x = (const block_q4_K *)w;
        for(int i = 0; i < nb; i++){
            for(int g = 0; g < 4; g++){
                const uint8_t *qs = x[i].qs + 32*g;
                for(int l = 0; l < 32; l++) q[l]      = (uint8_t)(qs[l] & 0x0F);
                for(int l = 0; l < 32; l++) q[32 + l] = (uint8_t)(qs[l] >> 4);
                q += 64;
            }
        }
        return;
    }
    const block_q6_K *x = (const block_q6_K *)w;
    for(int i = 0; i < nb; i++){
        for(int n = 0; n < 2; n++){
            const uint8_t *ql = x[i].ql + 64*n;
            const uint8_t *qh = x[i].qh + 32*n;
            uint8_t *o = q + 128*n;
            for(int l = 0; l < 32; l++){
                o[l]       = (uint8_t)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4));
                o[32 + l]  = (uint8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4));
                o[64 + l]  = (uint8_t)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4));
                o[96 + l]  = (uint8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4));
            }
        }
        q += 256;
    }
}

void mt_x8_scales(unsigned type, const void *w, int nb, float *sc){
    if(type == MT_GGML_TYPE_Q4_K){
        const block_q4_K *x = (const block_q4_K *)w;
        for(int i = 0; i < nb; i++){
            const float wd = MT_H2F(&x[i].d);
            for(int g = 0; g < 4; g++){
                int s0, m0, s1, m1;
                mt_k4_unpack(2*g,     x[i].scales, &s0, &m0);
                mt_k4_unpack(2*g + 1, x[i].scales, &s1, &m1);
                for(int l = 0; l < 8; l++)  sc[l]      = wd * (float)s0;
                for(int l = 8; l < 16; l++) sc[l]      = wd * (float)s1;
                sc += 16;
            }
        }
        return;
    }
    const block_q6_K *x = (const block_q6_K *)w;
    for(int i = 0; i < nb; i++){
        const float wd = MT_H2F(&x[i].d);
        for(int g = 0; g < 4; g++)
            for(int j = 0; j < 4; j++){
                const float v = wd * (float)x[i].scales[4*g + j];
                for(int l = 0; l < 4; l++) sc[l] = v;
                sc += 4;
            }
    }
}

#define MT_X8_DEF(N)                                                           \
MT_AVX512V static void mt_x8_q4_##N(const uint8_t *qx, const float *scb,       \
        const block_q4_K *w, const block_q8_K *const *av, int nb, float *out){  \
    __m512 acc[N]; __m256 macc[N];                                              \
    for(int k = 0; k < N; k++){ acc[k] = _mm512_setzero_ps(); macc[k] = _mm256_setzero_ps(); }\
    for(int i = 0; i < nb; i++){                                                \
        int sc[8], mn[8];                                                       \
        for(int j = 0; j < 8; j++) mt_k4_unpack(j, w[i].scales, &sc[j], &mn[j]);\
        const __m256i mnp = _mm256_setr_epi16(                                  \
            (short)mn[0], (short)mn[0], (short)mn[1], (short)mn[1],             \
            (short)mn[2], (short)mn[2], (short)mn[3], (short)mn[3],             \
            (short)mn[4], (short)mn[4], (short)mn[5], (short)mn[5],             \
            (short)mn[6], (short)mn[6], (short)mn[7], (short)mn[7]);            \
        const float wdm = MT_H2F(&w[i].dmin);                                   \
        const uint8_t *q = qx + (size_t)i*256;                                  \
        const float   *s = scb + (size_t)i*64;                                  \
        const __m512 s0 = _mm512_loadu_ps(s), s1 = _mm512_loadu_ps(s + 16);       \
        const __m512 s2 = _mm512_loadu_ps(s + 32), s3 = _mm512_loadu_ps(s + 48);  \
        for(int k = 0; k < N; k++){                                             \
            const int8_t *y = av[k][i].qs;                                      \
            __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(   \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q)),                          \
                _mm512_loadu_si512((const void *)(y)))), s0);                   \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 64)),                     \
                _mm512_loadu_si512((const void *)(y + 64)))), s1, f);           \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 128)),                    \
                _mm512_loadu_si512((const void *)(y + 128)))), s2, f);          \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 192)),                    \
                _mm512_loadu_si512((const void *)(y + 192)))), s3, f);          \
            f = _mm512_mul_ps(f, _mm512_set1_ps(av[k][i].d));              \
            acc[k] = _mm512_add_ps(acc[k], f);                                  \
            macc[k] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(   \
                mnp, _mm256_loadu_si256((const __m256i *)av[k][i].bsums))),     \
                _mm256_set1_ps(wdm * av[k][i].d), macc[k]);                     \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++)                                                  \
        out[k] = _mm512_reduce_add_ps(acc[k]) + mt_hsum256_ps(macc[k]);         \
}

#define MT_X8Q6_DEF(N)                                                         \
MT_AVX512V static void mt_x8_q6_##N(const uint8_t *qx, const float *scb,       \
        const block_q6_K *w, const block_q8_K *const *av, int nb, float *out){  \
    __m512 acc[N]; __m256 macc[N];                                              \
    for(int k = 0; k < N; k++){ acc[k] = _mm512_setzero_ps(); macc[k] = _mm256_setzero_ps(); }\
    for(int i = 0; i < nb; i++){                                                \
        const __m256i cc = _mm256_cvtepi8_epi16(_mm_loadu_si128(                \
            (const __m128i *)w[i].scales));                                     \
        const float wd = MT_H2F(&w[i].d);                                       \
        const uint8_t *q = qx + (size_t)i*256;                                  \
        const float   *s = scb + (size_t)i*64;                                  \
        const __m512 s0 = _mm512_loadu_ps(s), s1 = _mm512_loadu_ps(s + 16);       \
        const __m512 s2 = _mm512_loadu_ps(s + 32), s3 = _mm512_loadu_ps(s + 48);  \
        for(int k = 0; k < N; k++){                                             \
            const int8_t *y = av[k][i].qs;                                      \
            __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(   \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q)),                          \
                _mm512_loadu_si512((const void *)(y)))), s0);                   \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 64)),                     \
                _mm512_loadu_si512((const void *)(y + 64)))), s1, f);           \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 128)),                    \
                _mm512_loadu_si512((const void *)(y + 128)))), s2, f);          \
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(         \
                _mm512_setzero_si512(),                                         \
                _mm512_loadu_si512((const void *)(q + 192)),                    \
                _mm512_loadu_si512((const void *)(y + 192)))), s3, f);          \
            f = _mm512_mul_ps(f, _mm512_set1_ps(av[k][i].d));              \
            acc[k] = _mm512_add_ps(acc[k], f);                                  \
            macc[k] = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(   \
                cc, _mm256_loadu_si256((const __m256i *)av[k][i].bsums))),      \
                _mm256_set1_ps(32.0f * wd * av[k][i].d), macc[k]);              \
        }                                                                       \
    }                                                                           \
    for(int k = 0; k < N; k++)                                                  \
        out[k] = _mm512_reduce_add_ps(acc[k]) + mt_hsum256_ps(macc[k]);         \
}

MT_X8_DEF(8) MT_X8_DEF(4) MT_X8_DEF(2) MT_X8_DEF(1)
MT_X8Q6_DEF(8) MT_X8Q6_DEF(4) MT_X8Q6_DEF(2) MT_X8Q6_DEF(1)

int mt_x8_row_k(unsigned type, const uint8_t *qx, const void *w,
                const float *scb, const void *const *av, int nq, int nb, float *out){
    if(nq < 1 || nb <= 0) return 0;
    int k = 0;
    for(; nq - k >= 8; k += 8){
        if(type == MT_GGML_TYPE_Q4_K)
            mt_x8_q4_8(qx, scb, (const block_q4_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        else
            mt_x8_q6_8(qx, scb, (const block_q6_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
    }
    if(nq - k >= 4){
        if(type == MT_GGML_TYPE_Q4_K)
            mt_x8_q4_4(qx, scb, (const block_q4_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        else
            mt_x8_q6_4(qx, scb, (const block_q6_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        k += 4;
    }
    if(nq - k >= 2){
        if(type == MT_GGML_TYPE_Q4_K)
            mt_x8_q4_2(qx, scb, (const block_q4_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        else
            mt_x8_q6_2(qx, scb, (const block_q6_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        k += 2;
    }
    if(nq - k >= 1){
        if(type == MT_GGML_TYPE_Q4_K)
            mt_x8_q4_1(qx, scb, (const block_q4_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
        else
            mt_x8_q6_1(qx, scb, (const block_q6_K *)w, (const block_q8_K *const *)(av + k), nb, out + k);
    }
    return 1;
}

#define MT_AVX512VNNI __attribute__((target("avx512f,avx512bw,avx512vnni,f16c,fma")))

int mt_k16_ok(void){
    static int c = -1;
    if(c < 0){
        const char *e = getenv("MT_K16");
        int want = e ? atoi(e) : 0;
        c = (want && __builtin_cpu_supports("avx512f") &&
             __builtin_cpu_supports("avx512bw") &&
             __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
        if(c) (void)mt_x86_avx2();
    }
    return c;
}

void mt_k16_build_q4(const void *w, int rowstride, int nblk, uint8_t *q, float *sc){
    const uint8_t *base = (const uint8_t *)w;
    for(int i = 0; i < nblk; i++){
        for(int col = 0; col < 16; col++){
            const block_q4_K *b = (const block_q4_K *)(base + (size_t)col * (size_t)rowstride
                                    + (size_t)i * sizeof(block_q4_K));
            int sv[8], mv8[8];
            for(int j = 0; j < 8; j++) mt_k4_unpack(j, b->scales, &sv[j], &mv8[j]);
            const float d = MT_H2F(&b->d), dm = MT_H2F(&b->dmin);
            for(int j = 0; j < 8; j++){
                sc[(size_t)i*256 + (size_t)j*16 + col] = d * (float)sv[j];
                sc[(size_t)i*256 + 128 + (size_t)j*16 + col] = dm * (float)mv8[j];
                const uint8_t *src = b->qs + 32*(j >> 1);
                uint8_t *dst = q + (size_t)i*4096 + (size_t)j*512;
                for(int t = 0; t < 32; t++){
                    const int nib = (j & 1) ? (src[t] >> 4) : (src[t] & 0x0F);
                    dst[(size_t)(t >> 2)*64 + (size_t)col*4 + (size_t)(t & 3)] = (uint8_t)nib;
                }
            }
        }
    }
}

static inline int mt_bsum32(const int16_t *bs, int j){
    return (int)bs[j*2] + (int)bs[j*2+1];
}

MT_AVX512VNNI static void mt_k16_q4_4t(const uint8_t *q, const float *sc,
        const block_q8_K *const *av, int nblk, float *out){
    __m512 facc[4];
    for(int t = 0; t < 4; t++) facc[t] = _mm512_setzero_ps();
    for(int i = 0; i < nblk; i++){
        const uint8_t *qb = q + (size_t)i * 4096;
        const float *sci = sc + (size_t)i * 256;
        for(int j = 0; j < 8; j++){
            __m512i wq[8];
            for(int c = 0; c < 8; c++)
                wq[c] = _mm512_loadu_si512((const void *)(qb + (size_t)j*512 + (size_t)c*64));
            const __m512 sv = _mm512_loadu_ps(sci + (size_t)j*16);
            const __m512 mv = _mm512_loadu_ps(sci + 128 + (size_t)j*16);
            for(int t = 0; t < 4; t++){
                const int8_t *y = av[t][i].qs + j*32;
                __m512i a = _mm512_setzero_si512();
                for(int c = 0; c < 8; c++){
                    int32_t v;
                    __builtin_memcpy(&v, y + c*4, 4);
                    a = _mm512_dpbusd_epi32(a, wq[c], _mm512_set1_epi32(v));
                }
                const float ad = av[t][i].d;
                const int bs = mt_bsum32(av[t][i].bsums, j);
                __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(a), sv);
                facc[t] = _mm512_fmadd_ps(f, _mm512_set1_ps(ad), facc[t]);
                facc[t] = _mm512_fnmadd_ps(mv, _mm512_set1_ps((float)bs * ad), facc[t]);
            }
        }
    }
    for(int t = 0; t < 4; t++) _mm512_storeu_ps(out + t*16, facc[t]);
}


void mt_k16_build_q6(const void *w, int rowstride, int nblk, uint8_t *q, float *sc){
    const uint8_t *base = (const uint8_t *)w;
    for(int i = 0; i < nblk; i++){
        for(int col = 0; col < 16; col++){
            const block_q6_K *b = (const block_q6_K *)(base + (size_t)col * (size_t)rowstride
                                    + (size_t)i * sizeof(block_q6_K));
            const float d = MT_H2F(&b->d);
            uint8_t *dst = q + (size_t)i*4096;
            for(int s = 0; s < 16; s++) sc[(size_t)i*256 + (size_t)s*16 + col] = d * (float)b->scales[s];
            for(int h = 0; h < 2; h++){
                const uint8_t *ql = b->ql + h*64;
                const uint8_t *qh = b->qh + h*32;
                for(int l = 0; l < 32; l++){
                    const int q1 = (ql[l] & 0x0F) | ((qh[l] & 3) << 4);
                    const int q2 = (ql[l+32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                    const int q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    const int q4 = (ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                    const int idx[4] = { h*128 + l, h*128 + l + 32, h*128 + l + 64, h*128 + l + 96 };
                    const int qq[4]  = { q1, q2, q3, q4 };
                    for(int u = 0; u < 4; u++){
                        const int v = idx[u];
                        dst[(size_t)(v >> 4)*256 + (size_t)((v & 15) >> 2)*64
                            + (size_t)col*4 + (size_t)(v & 3)] = (uint8_t)qq[u];
                    }
                }
            }
        }
    }
}

MT_AVX512VNNI static void mt_k16_q6_4t(const uint8_t *q, const float *sc,
        const block_q8_K *const *av, int nblk, float *out){
    __m512 facc[4];
    for(int t = 0; t < 4; t++) facc[t] = _mm512_setzero_ps();
    for(int i = 0; i < nblk; i++){
        const uint8_t *qb = q + (size_t)i * 4096;
        const float *sci = sc + (size_t)i * 256;
        for(int s = 0; s < 16; s++){
            __m512i wq[4];
            for(int c = 0; c < 4; c++)
                wq[c] = _mm512_loadu_si512((const void *)(qb + (size_t)s*256 + (size_t)c*64));
            const __m512 sv = _mm512_loadu_ps(sci + (size_t)s*16);
            for(int t = 0; t < 4; t++){
                const int8_t *y = av[t][i].qs + s*16;
                __m512i a = _mm512_setzero_si512();
                for(int c = 0; c < 4; c++){
                    int32_t v;
                    __builtin_memcpy(&v, y + c*4, 4);
                    a = _mm512_dpbusd_epi32(a, wq[c], _mm512_set1_epi32(v));
                }
                const float ad = av[t][i].d;
                const float bs = (float)av[t][i].bsums[s];
                facc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(a), sv),
                                          _mm512_set1_ps(ad), facc[t]);
                facc[t] = _mm512_fnmadd_ps(sv, _mm512_set1_ps(32.f * bs * ad), facc[t]);
            }
        }
    }
    for(int t = 0; t < 4; t++) _mm512_storeu_ps(out + t*16, facc[t]);
}



void mt_k16_build_q8(const void *w, int rowstride, int nblk, uint8_t *q, float *sc){
    const uint8_t *base = (const uint8_t *)w;
    for(int i = 0; i < nblk; i++)
        for(int col = 0; col < 16; col++){
            const block_q8_0 *b = (const block_q8_0 *)(base + (size_t)col * (size_t)rowstride
                                    + (size_t)i * sizeof(block_q8_0));
            sc[(size_t)i*16 + col] = MT_H2F(&b->d);
            uint8_t *dst = q + (size_t)i*512;
            for(int v = 0; v < 32; v++)
                dst[(size_t)(v>>2)*64 + (size_t)col*4 + (size_t)(v&3)] = (uint8_t)((int)b->qs[v] + 128);
        }
}

MT_AVX512VNNI static void mt_k16_q8_1t(const uint8_t *q, const float *sc,
        const block_q8_0 *av, int nblk, float *out){
    __m512 facc = _mm512_setzero_ps();
    for(int i = 0; i < nblk; i++){
        const uint8_t *qb = q + (size_t)i*512;
        const int8_t *y = av[i].qs;
        __m512i a = _mm512_setzero_si512();
        for(int c = 0; c < 8; c++){
            int32_t v;
            __builtin_memcpy(&v, y + c*4, 4);
            a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512((const void *)(qb + (size_t)c*64)),
                                    _mm512_set1_epi32(v));
        }
        int B = 0;
        for(int u = 0; u < 32; u++) B += y[u];
        __m512 f = _mm512_sub_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(128.f*(float)B));
        facc = _mm512_fmadd_ps(_mm512_mul_ps(f, _mm512_loadu_ps(sc + (size_t)i*16)),
                               _mm512_set1_ps(MT_H2F(&av[i].d)), facc);
    }
    _mm512_storeu_ps(out, facc);
}

int mt_k16_row4(unsigned type, const uint8_t *q, const float *sc,
                const block_q8_K *const *av, int nq, int nblk, float *out){
    if(!mt_k16_ok() || nblk <= 0) return 0;
    if(type == MT_GGML_TYPE_Q8_0){
        if(nq < 1) return 0;
        for(int t8 = 0; t8 < nq; t8++)
            mt_k16_q8_1t(q, sc, (const block_q8_0 *)av[t8], nblk, out + (size_t)t8*16);
        return nq;
    }
    if(type != MT_GGML_TYPE_Q4_K && type != MT_GGML_TYPE_Q6_K) return 0;
    if(nq < 4) return 0;
    int t = 0;
    for(; nq - t >= 4; t += 4){
        if(type == MT_GGML_TYPE_Q4_K)
            mt_k16_q4_4t(q, sc, av + t, nblk, out + (size_t)t*16);
        else
            mt_k16_q6_4t(q, sc, av + t, nblk, out + (size_t)t*16);
    }
    return t;
}

int mt_mm_multi_row_k(unsigned type, const void *wrow,
                      const block_q8_K *const *av, int nq, int nblk, float *out){
    if(!mt_x86_avx2() || nq < 2 || nblk <= 0) return 0;
    if(type == MT_GGML_TYPE_Q4_K){
        const block_q4_K *w = (const block_q4_K *)wrow;
        if(mt_x86_avx512()){
            int k = 0;
            for(; nq - k >= 8; k += 8) mt_mmk512_q4_8(w, av + k, nblk, out + k);
            if(nq - k >= 4){ mt_mmk512_q4_4(w, av + k, nblk, out + k); k += 4; }
            if(nq - k >= 2){ mt_mmk512_q4_2(w, av + k, nblk, out + k); k += 2; }
            for(; k < nq; k++)
                out[k] = mt_vec_dot_q4_K_q8_K_avx2(w, av[k], nblk);
            return 1;
        }
        int k = 0;
        for(; nq - k >= 8; k += 8) mt_mmk_q4_8(w, av + k, nblk, out + k);
        if(nq - k >= 4){ mt_mmk_q4_4(w, av + k, nblk, out + k); k += 4; }
        if(nq - k >= 2){ mt_mmk_q4_2(w, av + k, nblk, out + k); k += 2; }
        for(; k < nq; k++)
            out[k] = mt_vec_dot_q4_K_q8_K_avx2(w, av[k], nblk);
        return 1;
    }
    if(type == MT_GGML_TYPE_Q6_K){
        const block_q6_K *w = (const block_q6_K *)wrow;
        int k = 0;
        for(; nq - k >= 8; k += 8) mt_mmk_q6_8(w, av + k, nblk, out + k);
        if(nq - k >= 4){ mt_mmk_q6_4(w, av + k, nblk, out + k); k += 4; }
        if(nq - k >= 2){ mt_mmk_q6_2(w, av + k, nblk, out + k); k += 2; }
        for(; k < nq; k++)
            out[k] = mt_vec_dot_q6_K_q8_K_avx2(w, av[k], nblk);
        return 1;
    }
    return 0;
}


MT_AVX2 static inline int32_t mt_x_dot_i8x32(__m256i w, __m256i a){
    __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
    __m256i s = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i t = _mm_add_epi32(lo, hi);
    t = _mm_hadd_epi32(t, t);
    t = _mm_hadd_epi32(t, t);
    return _mm_cvtsi128_si32(t);
}

MT_AVX2 float mt_dot_q5r_q8_0_avx2(const int8_t *w, const uint16_t *dw,
                                   const block_q8_0 *a, const float *ad, int nb){
    float acc = 0.f;
    for(int i = 0; i < nb; i++){
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)i * 32));
        __m256i av = _mm256_loadu_si256((const __m256i *)a[i].qs);
        int d = mt_x_dot_i8x32(wv, av);
        acc += (float)d * ad[i] * MT_H2F(&dw[i]);
    }
    return acc;
}

MT_AVX2 void mt_dot_q5r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                                   const float *ad, int nb, float *out4){
    float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q5R4_BLK;
        __m256i av = _mm256_loadu_si256((const __m256i *)a[i].qs);
        int d0 = mt_x_dot_i8x32(_mm256_loadu_si256((const __m256i *)(b + 0)), av);
        int d1 = mt_x_dot_i8x32(_mm256_loadu_si256((const __m256i *)(b + 32)), av);
        int d2 = mt_x_dot_i8x32(_mm256_loadu_si256((const __m256i *)(b + 64)), av);
        int d3 = mt_x_dot_i8x32(_mm256_loadu_si256((const __m256i *)(b + 96)), av);
        uint16_t s0, s1, s2, s3;
        memcpy(&s0, b + 128, 2); memcpy(&s1, b + 130, 2);
        memcpy(&s2, b + 132, 2); memcpy(&s3, b + 134, 2);
        float sc = ad[i];
        f0 += (float)d0 * sc * MT_H2F(&s0);
        f1 += (float)d1 * sc * MT_H2F(&s1);
        f2 += (float)d2 * sc * MT_H2F(&s2);
        f3 += (float)d3 * sc * MT_H2F(&s3);
    }
    out4[0] = f0; out4[1] = f1; out4[2] = f2; out4[3] = f3;
}

MT_AVX2 static inline __m256i mt_x_q4r4_row(const uint8_t *p){
    __m128i q = _mm_loadu_si128((const __m128i *)p);
    __m128i m = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(q, m);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m);
    __m128i z0 = _mm_unpacklo_epi8(lo, hi);
    __m128i z1 = _mm_unpackhi_epi8(lo, hi);
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(z0), z1, 1);
    return _mm256_sub_epi8(v, _mm256_set1_epi8(8));
}

MT_AVX2 void mt_dot_q4r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                                   const float *ad, int nb, float *out4){
    float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q4R4_BLK;
        __m256i av = _mm256_loadu_si256((const __m256i *)a[i].qs);
        int d0 = mt_x_dot_i8x32(mt_x_q4r4_row(b + 0),  av);
        int d1 = mt_x_dot_i8x32(mt_x_q4r4_row(b + 16), av);
        int d2 = mt_x_dot_i8x32(mt_x_q4r4_row(b + 32), av);
        int d3 = mt_x_dot_i8x32(mt_x_q4r4_row(b + 48), av);
        uint16_t s0, s1, s2, s3;
        memcpy(&s0, b + 64, 2); memcpy(&s1, b + 66, 2);
        memcpy(&s2, b + 68, 2); memcpy(&s3, b + 70, 2);
        float sc = ad[i];
        f0 += (float)d0 * sc * MT_H2F(&s0);
        f1 += (float)d1 * sc * MT_H2F(&s1);
        f2 += (float)d2 * sc * MT_H2F(&s2);
        f3 += (float)d3 * sc * MT_H2F(&s3);
    }
    out4[0] = f0; out4[1] = f1; out4[2] = f2; out4[3] = f3;
}

MT_AVX2 void mt_dot_q4r4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a,
                                      const float *ad, int nb, int astride,
                                      float out[4][4]){
    float f[4][4] = {{0}};
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q4R4_BLK;
        __m256i w0 = mt_x_q4r4_row(b + 0);
        __m256i w1 = mt_x_q4r4_row(b + 16);
        __m256i w2 = mt_x_q4r4_row(b + 32);
        __m256i w3 = mt_x_q4r4_row(b + 48);
        uint16_t s0, s1, s2, s3;
        memcpy(&s0, b + 64, 2); memcpy(&s1, b + 66, 2);
        memcpy(&s2, b + 68, 2); memcpy(&s3, b + 70, 2);
        float dw0 = MT_H2F(&s0), dw1 = MT_H2F(&s1), dw2 = MT_H2F(&s2), dw3 = MT_H2F(&s3);
        for(int t = 0; t < 4; t++){
            const block_q8_0 *at = a + (size_t)t * astride + i;
            __m256i av = _mm256_loadu_si256((const __m256i *)at->qs);
            float sc = ad[(size_t)t * astride + i];
            f[t][0] += (float)mt_x_dot_i8x32(w0, av) * sc * dw0;
            f[t][1] += (float)mt_x_dot_i8x32(w1, av) * sc * dw1;
            f[t][2] += (float)mt_x_dot_i8x32(w2, av) * sc * dw2;
            f[t][3] += (float)mt_x_dot_i8x32(w3, av) * sc * dw3;
        }
    }
    for(int t = 0; t < 4; t++)
        for(int k = 0; k < 4; k++) out[t][k] = f[t][k];
}

MT_AVX2 static inline __m128i mt_x_hi_bits(uint32_t h, int sh){
    __m128i xv = _mm_cvtsi32_si128((int)(h >> sh));
    __m128i rep = _mm_shuffle_epi8(xv, _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1));
    __m128i bm = _mm_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    __m128i z = _mm_cmpeq_epi8(_mm_and_si128(rep, bm), _mm_setzero_si128());
    return _mm_andnot_si128(z, _mm_set1_epi8(0x10));
}

MT_AVX2 static inline __m256i mt_x_q5n4_row(const uint8_t *qs16, const uint8_t *qh4){
    uint32_t h; memcpy(&h, qh4, 4);
    __m128i q = _mm_loadu_si128((const __m128i *)qs16);
    __m128i m = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(q, m);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m);
    __m128i b0 = mt_x_hi_bits(h, 0);
    __m128i b1 = mt_x_hi_bits(h, 16);
    __m128i w0 = _mm_sub_epi8(_mm_or_si128(lo, b0), _mm_set1_epi8(16));
    __m128i w1 = _mm_sub_epi8(_mm_or_si128(hi, b1), _mm_set1_epi8(16));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(w0), w1, 1);
}

MT_AVX2 void mt_dot_q5n4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                                   const float *ad, int nb, float *out4){
    float f[4] = {0.f, 0.f, 0.f, 0.f};
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q5N4_BLK;
        __m256i av = _mm256_loadu_si256((const __m256i *)a[i].qs);
        float sc = ad[i];
        for(int r = 0; r < 4; r++){
            __m256i wv = mt_x_q5n4_row(b + r * 16, b + 64 + r * 4);
            uint16_t s; memcpy(&s, b + 80 + r * 2, 2);
            f[r] += (float)mt_x_dot_i8x32(wv, av) * sc * MT_H2F(&s);
        }
    }
    out4[0] = f[0]; out4[1] = f[1]; out4[2] = f[2]; out4[3] = f[3];
}

MT_AVX2 void mt_dot_q5n4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a,
                                      const float *ad, int nb, int astride,
                                      float out[4][4]){
    float f[4][4] = {{0}};
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q5N4_BLK;
        __m256i w0 = mt_x_q5n4_row(b + 0,  b + 64);
        __m256i w1 = mt_x_q5n4_row(b + 16, b + 68);
        __m256i w2 = mt_x_q5n4_row(b + 32, b + 72);
        __m256i w3 = mt_x_q5n4_row(b + 48, b + 76);
        uint16_t s0, s1, s2, s3;
        memcpy(&s0, b + 80, 2); memcpy(&s1, b + 82, 2);
        memcpy(&s2, b + 84, 2); memcpy(&s3, b + 86, 2);
        float dw0 = MT_H2F(&s0), dw1 = MT_H2F(&s1), dw2 = MT_H2F(&s2), dw3 = MT_H2F(&s3);
        for(int t = 0; t < 4; t++){
            const block_q8_0 *at = a + (size_t)t * astride + i;
            __m256i av = _mm256_loadu_si256((const __m256i *)at->qs);
            float sc = ad[(size_t)t * astride + i];
            f[t][0] += (float)mt_x_dot_i8x32(w0, av) * sc * dw0;
            f[t][1] += (float)mt_x_dot_i8x32(w1, av) * sc * dw1;
            f[t][2] += (float)mt_x_dot_i8x32(w2, av) * sc * dw2;
            f[t][3] += (float)mt_x_dot_i8x32(w3, av) * sc * dw3;
        }
    }
    for(int t = 0; t < 4; t++)
        for(int k = 0; k < 4; k++) out[t][k] = f[t][k];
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
int mt_mm_multi_row_k(unsigned type, const void *wrow,
                      const block_q8_K *const *av, int nq, int nblk, float *out){
    (void)type; (void)wrow; (void)av; (void)nq; (void)nblk; (void)out; return 0;
}
int mt_silu_x86(float *x, int n){ (void)x; (void)n; return -1; }
int mt_softmax_x86(float *x, int n){ (void)x; (void)n; return -1; }
int mt_mul_x86(float *a, const float *b, int n){ (void)a; (void)b; (void)n; return -1; }
int mt_silu_mul_x86(float *a, const float *b, int n){ (void)a; (void)b; (void)n; return -1; }
int mt_rms_norm_x86(float *out, const float *x, const float *w, int n, float eps){ (void)out; (void)x; (void)w; (void)n; (void)eps; return -1; }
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
float mt_dot_q5r_q8_0_avx2(const int8_t *w, const uint16_t *dw,
                           const block_q8_0 *a, const float *ad, int nb){
    (void)w; (void)dw; (void)a; (void)ad; (void)nb; return 0.f;
}
void mt_dot_q5r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                           const float *ad, int nb, float *out4){
    (void)w4; (void)a; (void)ad; (void)nb;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.f;
}
void mt_dot_q4r4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                           const float *ad, int nb, float *out4){
    (void)w4; (void)a; (void)ad; (void)nb;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.f;
}
void mt_dot_q4r4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a,
                              const float *ad, int nb, int astride,
                              float out[4][4]){
    (void)w4; (void)a; (void)ad; (void)nb; (void)astride;
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) out[t][k] = 0.f;
}
void mt_dot_q5n4_q8_0_avx2(const uint8_t *w4, const block_q8_0 *a,
                           const float *ad, int nb, float *out4){
    (void)w4; (void)a; (void)ad; (void)nb;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.f;
}
void mt_dot_q5n4_q8_0_b4_avx2(const uint8_t *w4, const block_q8_0 *a,
                              const float *ad, int nb, int astride,
                              float out[4][4]){
    (void)w4; (void)a; (void)ad; (void)nb; (void)astride;
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) out[t][k] = 0.f;
}

#endif

#if defined(__x86_64__) || defined(__i386__)
MT_AVX2 float mt_dotf_avx2(const float *a, const float *b, int n){
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int d = 0;
    for(; d+15 < n; d += 16){
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+d),   _mm256_loadu_ps(b+d),   a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a+d+8), _mm256_loadu_ps(b+d+8), a1);
    }
    for(; d+7 < n; d += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+d), _mm256_loadu_ps(b+d), a0);
    __m256 t = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(t);
    __m128 hi = _mm256_extractf128_ps(t, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float r = _mm_cvtss_f32(lo);
    for(; d < n; d++) r += a[d]*b[d];
    return r;
}
#else
float mt_dotf_avx2(const float *a, const float *b, int n){
    float s0=0,s1=0,s2=0,s3=0;
    int d=0;
    for(; d+3 < n; d+=4){ s0+=a[d]*b[d]; s1+=a[d+1]*b[d+1]; s2+=a[d+2]*b[d+2]; s3+=a[d+3]*b[d+3]; }
    float s=(s0+s1)+(s2+s3);
    for(; d < n; d++) s+=a[d]*b[d];
    return s;
}
#endif
