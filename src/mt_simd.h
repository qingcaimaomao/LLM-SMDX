#ifndef MT_SIMD_H
#define MT_SIMD_H
#include <stdint.h>

/* 大事化小 小事跳楼 */

#if defined(__AVX2__) && !defined(MT_FORCE_SCALAR)
#include <immintrin.h>
static inline int32_t mt_dot_i8_16(const int8_t *a, const int8_t *b){
    __m128i va = _mm_loadu_si128((const __m128i*)a);
    __m128i vb = _mm_loadu_si128((const __m128i*)b);
    __m128i ax = _mm_sign_epi8(va, va);       
    __m128i sy = _mm_sign_epi8(vb, va);       
    __m128i p16 = _mm_maddubs_epi16(ax, sy);  
    __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
    p32 = _mm_hadd_epi32(p32, p32);
    p32 = _mm_hadd_epi32(p32, p32);
    return _mm_cvtsi128_si32(p32);
}
static inline int32_t mt_dot_i8_32(const int8_t *a, const int8_t *b){
    return mt_dot_i8_16(a, b) + mt_dot_i8_16(a + 16, b + 16);
}

#elif defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
#include <arm_neon.h>
static inline int32_t mt_dot_i8_16(const int8_t *a, const int8_t *b){
    int16x8_t p0 = vmull_s8(vld1_s8(a),     vld1_s8(b));
    int16x8_t p1 = vmull_s8(vld1_s8(a + 8), vld1_s8(b + 8));
    int32x4_t s = vaddl_s16(vget_low_s16(p0), vget_high_s16(p0));
    s = vaddw_s16(s, vget_low_s16(p1));
    s = vaddw_s16(s, vget_high_s16(p1));
    return vaddvq_s32(s);
}
static inline int32_t mt_dot_i8_32(const int8_t *a, const int8_t *b){
    return mt_dot_i8_16(a, b) + mt_dot_i8_16(a + 16, b + 16);
}

#else
/* SI是什么？ */
 
static inline int32_t mt_dot_i8_16(const int8_t *a, const int8_t *b){
    int32_t s = 0;
    for (int i = 0; i < 16; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
static inline int32_t mt_dot_i8_32(const int8_t *a, const int8_t *b){
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#endif

 
#if defined(__AVX2__) && !defined(MT_FORCE_SCALAR)
typedef __m128i mt_v4;
#define MT_HAVE_V4 1
static inline mt_v4 mt_v4zero(void){ return _mm_setzero_si128(); }
static inline mt_v4 mt_dotv16(const int8_t *a, const int8_t *b){
    __m128i va = _mm_loadu_si128((const __m128i*)a);
    __m128i vb = _mm_loadu_si128((const __m128i*)b);
    __m128i p16 = _mm_maddubs_epi16(_mm_sign_epi8(va, va), _mm_sign_epi8(vb, va));
    return _mm_madd_epi16(p16, _mm_set1_epi16(1));
}
static inline mt_v4 mt_vadd(mt_v4 x, mt_v4 y){ return _mm_add_epi32(x, y); }
static inline mt_v4 mt_vmla(mt_v4 acc, mt_v4 v, int32_t s){
    return _mm_add_epi32(acc, _mm_mullo_epi32(v, _mm_set1_epi32(s)));
}
static inline int32_t mt_vhsum(mt_v4 v){
    v = _mm_hadd_epi32(v, v); v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

#elif defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
typedef int32x4_t mt_v4;
#define MT_HAVE_V4 1
static inline mt_v4 mt_v4zero(void){ return vdupq_n_s32(0); }
static inline mt_v4 mt_dotv16(const int8_t *a, const int8_t *b){
     
    int16x8_t p0 = vmull_s8(vld1_s8(a),     vld1_s8(b));
    int16x8_t p1 = vmull_s8(vld1_s8(a + 8), vld1_s8(b + 8));
    return vpaddlq_s16(vaddq_s16(p0, p1));    
}
static inline mt_v4 mt_vadd(mt_v4 x, mt_v4 y){ return vaddq_s32(x, y); }
static inline mt_v4 mt_vmla(mt_v4 acc, mt_v4 v, int32_t s){ return vmlaq_n_s32(acc, v, s); }
static inline int32_t mt_vhsum(mt_v4 v){ return vaddvq_s32(v); }

#else
typedef struct { int32_t v[4]; } mt_v4;
#define MT_HAVE_V4 1
static inline mt_v4 mt_v4zero(void){ mt_v4 r = {{0,0,0,0}}; return r; }
static inline mt_v4 mt_dotv16(const int8_t *a, const int8_t *b){
    mt_v4 r = {{0,0,0,0}};
    for (int i = 0; i < 16; i++) r.v[i&3] += (int32_t)a[i] * (int32_t)b[i];
    return r;
}
static inline mt_v4 mt_vadd(mt_v4 x, mt_v4 y){
    mt_v4 r; for (int i = 0; i < 4; i++) r.v[i] = x.v[i] + y.v[i]; return r;
}
static inline mt_v4 mt_vmla(mt_v4 acc, mt_v4 v, int32_t s){
    mt_v4 r; for (int i = 0; i < 4; i++) r.v[i] = acc.v[i] + v.v[i] * s; return r;
}
static inline int32_t mt_vhsum(mt_v4 v){ return v.v[0]+v.v[1]+v.v[2]+v.v[3]; }
#endif

#endif
