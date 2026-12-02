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

static void mt_h2f_init(void);
static void mt_q6s_init(void);

int mt_x86_avx2(void){
    static int ok = -1;
    if(ok < 0){
        __builtin_cpu_init();
        ok = __builtin_cpu_supports("avx2") ? 1 : 0;
        if(ok){ mt_h2f_init(); mt_q6s_init(); }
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

MT_AVX2 float mt_vec_dot_q4_K_q8_K_avx2(const block_q4_K *w, const block_q8_K *a, int nb){
    const __m256i nib = _mm256_set1_epi8(0x0F);
    __m256 acc  = _mm256_setzero_ps();
    __m256 cacc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++){
        int sc[8], mn[8];
        for (int k = 0; k < 8; k++) mt_k4_unpack(k, w[i].scales, &sc[k], &mn[k]);

        /* minimum term: one madd over the 16 activation sums of this block */
        const __m256i mnp = _mm256_setr_epi16(
            (short)mn[0], (short)mn[0], (short)mn[1], (short)mn[1],
            (short)mn[2], (short)mn[2], (short)mn[3], (short)mn[3],
            (short)mn[4], (short)mn[4], (short)mn[5], (short)mn[5],
            (short)mn[6], (short)mn[6], (short)mn[7], (short)mn[7]);

        const uint8_t *qs = w[i].qs;
        const int8_t  *y  = a[i].qs;
        __m256i sumi = _mm256_setzero_si256();

        for (int g = 0; g < 4; g++){
            const __m256i v  = _mm256_loadu_si256((const __m256i *)qs); qs += 32;
            const __m256i y0 = _mm256_loadu_si256((const __m256i *)(y + 64*g));
            const __m256i y1 = _mm256_loadu_si256((const __m256i *)(y + 64*g + 32));
            const __m256i p0 = _mm256_maddubs_epi16(_mm256_and_si256(v, nib), y0);
            const __m256i p1 = _mm256_maddubs_epi16(
                                   _mm256_and_si256(_mm256_srli_epi16(v, 4), nib), y1);
            sumi = _mm256_add_epi32(sumi,
                       _mm256_add_epi32(
                           _mm256_madd_epi16(_mm256_set1_epi16((short)sc[2*g]),     p0),
                           _mm256_madd_epi16(_mm256_set1_epi16((short)sc[2*g + 1]), p1)));
        }

        const float d  = a[i].d * MT_H2F(&w[i].d);
        const float dm = a[i].d * MT_H2F(&w[i].dmin);
        acc  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d), acc);
        cacc = _mm256_fmadd_ps(
                   _mm256_cvtepi32_ps(_mm256_madd_epi16(mnp,
                       _mm256_loadu_si256((const __m256i *)a[i].bsums))),
                   _mm256_set1_ps(dm), cacc);
    }

    return mt_hsum256_ps(_mm256_sub_ps(acc, cacc));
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
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m03), 4));
            const __m256i q2 = _mm256_or_si256(lo2,
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m03), 4));
            const __m256i q3 = _mm256_or_si256(lo3,
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m03), 4));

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
static inline __m256 mt_q4_0_blk(const block_q4_0 *wb, const block_q8_0 *ab,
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
