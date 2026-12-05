#include "mt_dx.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define DX_NS (MT_DX_BLK / 32)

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
            for(int j = 0; j < 16; j++){
                int qv = h ? qb[j] : qa[j];
                float sv = h ? sB : sA;
                float bv = h ? bB : bA;
                d0[j] = bv + (float)qv * sv;
            }
            for(int j = 0; j < 16; j++){
                int qv = h ? qa[j] : qb[j];
                float sv = h ? sA : sB;
                float bv = h ? bA : bB;
                d0[16 + j] = bv + (float)qv * sv;
            }
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define MT_DX_AVX2 __attribute__((target("avx2,fma")))

static uint8_t dx_lut1[256][8];
static int dx_lut_ready = 0;

static void dx_lut_init(void){
    if(__atomic_load_n(&dx_lut_ready, __ATOMIC_ACQUIRE)) return;
    for(int v = 0; v < 256; v++){
        for(int j = 0; j < 8; j++) dx_lut1[v][j] = (uint8_t)((v >> j) & 1);
    }
    __atomic_store_n(&dx_lut_ready, 1, __ATOMIC_RELEASE);
}

MT_DX_AVX2 static inline void dx_unpack16(int w, const uint8_t *src, uint8_t *dst){
    if(w == 8){
        memcpy(dst, src, 16);
        return;
    }
    if(w == 4){
        __m128i x = _mm_loadl_epi64((const __m128i *)src);
        __m128i m = _mm_set1_epi8(0x0f);
        __m128i lo = _mm_and_si128(x, m);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), m);
        _mm_storeu_si128((__m128i *)dst, _mm_unpacklo_epi8(lo, hi));
        return;
    }
    if(w == 2){
        uint32_t v;
        memcpy(&v, src, 4);
        __m128i x = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)v));
        const __m128i m3 = _mm_set1_epi32(3);
        __m128i q0 = _mm_and_si128(x, m3);
        __m128i q1 = _mm_and_si128(_mm_srli_epi32(x, 2), m3);
        __m128i q2 = _mm_and_si128(_mm_srli_epi32(x, 4), m3);
        __m128i q3 = _mm_and_si128(_mm_srli_epi32(x, 6), m3);
        __m128i lo = _mm_packus_epi32(q0, q1);
        __m128i hi = _mm_packus_epi32(q2, q3);
        __m128i p = _mm_packus_epi16(lo, hi);
        const __m128i t = _mm_setr_epi8(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15);
        _mm_storeu_si128((__m128i *)dst, _mm_shuffle_epi8(p, t));
        return;
    }
    if(w == 1){
        for(int k = 0; k < 2; k++) memcpy(dst + 8 * k, dx_lut1[src[k]], 8);
        return;
    }
    int q[16];
    dx_get(src, w, q);
    for(int i = 0; i < 16; i++) dst[i] = (uint8_t)q[i];
}

MT_DX_AVX2 static inline int dx_hsum_epi32(__m128i v){
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

MT_DX_AVX2 static float dx_dot_avx2(uint32_t type, const uint8_t *row,
                                    const block_q8_K *a, int nb){
    int A, B;
    mt_dx_bits(type, &A, &B);
    int sub = 3 + 2 * A + 2 * B;
    int bsz = 4 + DX_NS * sub;
    const __m128i ones = _mm_set1_epi16(1);
    float acc = 0.f;
    uint8_t ha[16], hb[16];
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
            dx_unpack16(A, sp + 2, ha);
            dx_unpack16(B, sp + 3 + 2 * A, hb);
            const int8_t *a0 = av + s8 * 32;
            const int8_t *a1 = a0 + 16;
            __m128i va = _mm_loadu_si128((const __m128i *)(h ? hb : ha));
            __m128i vb = _mm_loadu_si128((const __m128i *)(h ? ha : hb));
            __m128i pa16 = _mm_maddubs_epi16(va, _mm_loadu_si128((const __m128i *)a0));
            __m128i pb16 = _mm_maddubs_epi16(vb, _mm_loadu_si128((const __m128i *)a1));
            int lo = dx_hsum_epi32(_mm_madd_epi16(pa16, ones));
            int hi = dx_hsum_epi32(_mm_madd_epi16(pb16, ones));
            float sl = h ? sB : sA, sh = h ? sA : sB;
            float ml = h ? bB : bA, mh = h ? bA : bB;
            bacc += ml * (float)bs[s8 * 2] + sl * (float)lo;
            bacc += mh * (float)bs[s8 * 2 + 1] + sh * (float)hi;
        }
        acc += bacc * ab->d;
    }
    return acc;
}
#endif

float mt_dx_dot(uint32_t type, const uint8_t *row, const block_q8_K *a, int nb){
    int A, B;
    if(mt_dx_bits(type, &A, &B) != 0) return 0.f;
#if defined(__x86_64__) || defined(__i386__)
    if(A <= 4 && B <= 4){
        dx_lut_init();
        return dx_dot_avx2(type, row, a, nb);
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
