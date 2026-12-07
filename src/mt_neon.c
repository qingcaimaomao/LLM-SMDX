/* NEON */

#include "mt_neon.h"
#include "mt_quant.h"
#include "mt_ref.h"
#include <string.h>
#include <math.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAVE_NEON 1
#else
#define HAVE_NEON 0
#endif

#if HAVE_NEON

 
static inline void mt_neon_sc_m(uint32_t j, const uint8_t *q, uint8_t *d, uint8_t *m){
    if(j < 4){ *d = q[j] & 63; *m = q[j+4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
           *m = (q[j+4] >> 4)  | ((q[j-0] >> 6) << 4); }
}

 
static inline void deq_q4_K_neon(const block_q4_K *x, float *y){
    float d = fp16_to_fp32(x->d);
    float mn = fp16_to_fp32(x->dmin);
    const uint8_t *q = x->qs;
    uint8x8_t mask_low = vdup_n_u8(0x0F);
    for(int j = 0; j < 4; j++){
        uint8_t s0, m0, s1, m1;
         

        mt_neon_sc_m(2*j,   x->scales, &s0, &m0);
        mt_neon_sc_m(2*j+1, x->scales, &s1, &m1);
        float32x4_t d1  = vdupq_n_f32(d  * (float)s0);
        float32x4_t mm1 = vdupq_n_f32(mn * (float)m0);
        float32x4_t d2  = vdupq_n_f32(d  * (float)s1);
        float32x4_t mm2 = vdupq_n_f32(mn * (float)m1);
        for(int l = 0; l < 32; l += 8){
            uint8x8_t q8 = vld1_u8(&q[l]);
            uint8x8_t lo = vand_u8(q8, mask_low);
            uint8x8_t hi = vshr_n_u8(q8, 4);
            uint16x8_t lo16 = vmovl_u8(lo);
            uint16x8_t hi16 = vmovl_u8(hi);
            float32x4_t f_lo0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
            float32x4_t f_lo1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
            float32x4_t f_hi0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
            float32x4_t f_hi1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
            vst1q_f32(&y[j*64 + l],     vsubq_f32(vmulq_f32(d1, f_lo0), mm1));
            vst1q_f32(&y[j*64 + l + 4], vsubq_f32(vmulq_f32(d1, f_lo1), mm1));
            vst1q_f32(&y[j*64 + 32 + l],     vsubq_f32(vmulq_f32(d2, f_hi0), mm2));
            vst1q_f32(&y[j*64 + 32 + l + 4], vsubq_f32(vmulq_f32(d2, f_hi1), mm2));
        }
        q += 32;
    }
}

 
static inline void deq_q6_K_neon(const block_q6_K *x, float *y){
    const float d = fp16_to_fp32(x->d);
    const uint8_t *ql = x->ql;
    const uint8_t *qh = x->qh;
    const int8_t  *sc = x->scales;
    for(int n = 0; n < QK_K; n += 128){
        float tmp[128];
        for(int l = 0; l < 32; l++){
            int is = l / 16;
            tmp[l]    = (float)(((int8_t)((ql[l+0]  & 0xF) | (((qh[l]>>0)&3)<<4)) - 32) * sc[is+0] * d);
            tmp[l+32] = (float)(((int8_t)((ql[l+32] & 0xF) | (((qh[l]>>2)&3)<<4)) - 32) * sc[is+2] * d);
            tmp[l+64] = (float)(((int8_t)((ql[l+0]  >> 4) | (((qh[l]>>4)&3)<<4)) - 32) * sc[is+4] * d);
            tmp[l+96] = (float)(((int8_t)((ql[l+32] >> 4) | (((qh[l]>>6)&3)<<4)) - 32) * sc[is+6] * d);
        }
        for(int i = 0; i < 128; i += 4) vst1q_f32(&y[n+i], vld1q_f32(&tmp[i]));
        ql += 64; qh += 32; sc += 8;
    }
}

 
static inline void deq_q5_K_neon(const block_q5_K *x, float *y){
    const float d = fp16_to_fp32(x->d);
    const float mn = fp16_to_fp32(x->dmin);
    const uint8_t *ql = x->qs;
    const uint8_t *qh = x->qh;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for(int j = 0; j < QK_K; j += 64){
        uint8_t sc0, m0, sc1, m1;
        if(is+0 < 4){ sc0 = x->scales[is]&63; m0 = x->scales[is+4]&63; }
        else { sc0 = (x->scales[is+4]&0xF)|((x->scales[is-4]>>6)<<4);
               m0  = (x->scales[is+4]>>4) |((x->scales[is  ]>>6)<<4); }
        int is2 = is+1;
        if(is2 < 4){ sc1 = x->scales[is2]&63; m1 = x->scales[is2+4]&63; }
        else { sc1 = (x->scales[is2+4]&0xF)|((x->scales[is2-4]>>6)<<4);
               m1  = (x->scales[is2+4]>>4) |((x->scales[is2  ]>>6)<<4); }
        float d1 = d*sc0, mm1 = mn*m0, d2 = d*sc1, mm2 = mn*m1;
        float tmp[64];
        for(int l = 0; l < 32; l++){
            tmp[l]    = d1 * (float)((ql[l]&0x0F) + ((qh[l]&u1)?16:0)) - mm1;
            tmp[l+32] = d2 * (float)((ql[l]>>4)   + ((qh[l]&u2)?16:0)) - mm2;
        }
        for(int i = 0; i < 64; i += 4) vst1q_f32(&y[j+i], vld1q_f32(&tmp[i]));
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}

 
static inline void deq_q3_K_neon(const block_q3_K *x, float *y){
    static const uint32_t kmask1 = 0x03030303;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    const float d_all = fp16_to_fp32(x->d);
    const uint8_t *q = x->qs;
    const uint8_t *hm = x->hmask;
    uint32_t aux[4];
    memcpy(aux, x->scales, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = ((aux[0]     ) & kmask2) | (((tmp     ) & kmask1) << 4);
    aux[1] = ((aux[1]     ) & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *scales = (const int8_t*)aux;
    uint8_t m = 1;
    int is = 0;
    for(int n = 0; n < QK_K; n += 128){
        int shift = 0;
        for(int j = 0; j < 4; j++){
            float d1 = d_all * (float)(scales[is++] - 32);
            float d2 = d_all * (float)(scales[is++] - 32);
            float tmp[32];
            for(int l = 0; l < 16; l++){
                tmp[l]    = d1 * (float)(((q[l]    >> shift) & 3) - ((hm[l]    & m) ? 0 : 4));
                tmp[l+16] = d2 * (float)(((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4));
            }
            for(int i = 0; i < 32; i += 4) vst1q_f32(&y[n + j*32 + i], vld1q_f32(&tmp[i]));
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

 
static __attribute__((unused)) float dot_q4_K_neon(const uint8_t *row, const float *x, int nblk){
    float32x4_t vacc = vdupq_n_f32(0.0f);
    float buf[256];
    for(int b = 0; b < nblk; b++){
        deq_q4_K_neon((const block_q4_K*)row, buf);
        const float *xp = x + b * 256;
        for(int j = 0; j < 256; j += 4)
            vacc = vmlaq_f32(vacc, vld1q_f32(&buf[j]), vld1q_f32(&xp[j]));
        row += sizeof(block_q4_K);
    }
    return vaddvq_f32(vacc);
}

static __attribute__((unused)) float dot_q6_K_neon(const uint8_t *row, const float *x, int nblk){
    float32x4_t vacc = vdupq_n_f32(0.0f);
    float buf[256];
    for(int b = 0; b < nblk; b++){
        deq_q6_K_neon((const block_q6_K*)row, buf);
        const float *xp = x + b * 256;
        for(int j = 0; j < 256; j += 4)
            vacc = vmlaq_f32(vacc, vld1q_f32(&buf[j]), vld1q_f32(&xp[j]));
        row += sizeof(block_q6_K);
    }
    return vaddvq_f32(vacc);
}

static __attribute__((unused)) float dot_q5_K_neon(const uint8_t *row, const float *x, int nblk){
    float32x4_t vacc = vdupq_n_f32(0.0f);
    float buf[256];
    for(int b = 0; b < nblk; b++){
        deq_q5_K_neon((const block_q5_K*)row, buf);
        const float *xp = x + b * 256;
        for(int j = 0; j < 256; j += 4)
            vacc = vmlaq_f32(vacc, vld1q_f32(&buf[j]), vld1q_f32(&xp[j]));
        row += sizeof(block_q5_K);
    }
    return vaddvq_f32(vacc);
}

static __attribute__((unused)) float dot_q3_K_neon(const uint8_t *row, const float *x, int nblk){
    float32x4_t vacc = vdupq_n_f32(0.0f);
    float buf[256];
    for(int b = 0; b < nblk; b++){
        deq_q3_K_neon((const block_q3_K*)row, buf);
        const float *xp = x + b * 256;
        for(int j = 0; j < 256; j += 4)
            vacc = vmlaq_f32(vacc, vld1q_f32(&buf[j]), vld1q_f32(&xp[j]));
        row += sizeof(block_q3_K);
    }
    return vaddvq_f32(vacc);
}

static inline float32x4_t mt_neon_exp(float32x4_t x){
    float32x4_t z = vmulq_n_f32(x, 1.44269504088896341f);
    float32x4_t k = vrndnq_f32(z);
    float32x4_t r = vfmaq_n_f32(x, vnegq_f32(k), 0.6931471805599453f);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_n_f32(p, r, 1.3981999507e-3f);
    p = vfmaq_n_f32(p, r, 8.3334519073e-3f);
    p = vfmaq_n_f32(p, r, 4.1665795894e-2f);
    p = vfmaq_n_f32(p, r, 1.6666665459e-1f);
    p = vfmaq_n_f32(p, r, 5.0000001201e-1f);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), vmulq_f32(r, r), p);
    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t ex = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ex));
}

static inline float32x4_t mt_neon_silu_v(float32x4_t v){
    float32x4_t nv = vmaxq_f32(vnegq_f32(v), vdupq_n_f32(-80.f));
    nv = vminq_f32(nv, vdupq_n_f32(80.f));
    return vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.f), mt_neon_exp(nv)));
}

int mt_neon_silu(float *x, int n){
    int i = 0;
    for(; i + 3 < n; i += 4) vst1q_f32(x + i, mt_neon_silu_v(vld1q_f32(x + i)));
    for(; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
    return 0;
}

int mt_neon_silu_mul(float *a, const float *b, int n){
    int i = 0;
    for(; i + 3 < n; i += 4)
        vst1q_f32(a + i, vmulq_f32(mt_neon_silu_v(vld1q_f32(a + i)), vld1q_f32(b + i)));
    for(; i < n; i++) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
    return 0;
}

int mt_neon_softmax(float *x, int n){
    if(n <= 0) return -1;
    int i = 0;
    float32x4_t vmax = vdupq_n_f32(-3.0e38f);
    for(; i + 3 < n; i += 4) vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
    float mx = vmaxvq_f32(vmax);
    for(; i < n; i++) if(x[i] > mx) mx = x[i];

    float32x4_t vm = vdupq_n_f32(mx);
    float32x4_t vs = vdupq_n_f32(0.f);
    i = 0;
    for(; i + 3 < n; i += 4){
        float32x4_t d = vmaxq_f32(vsubq_f32(vld1q_f32(x + i), vm), vdupq_n_f32(-80.f));
        float32x4_t e = mt_neon_exp(d);
        vst1q_f32(x + i, e);
        vs = vaddq_f32(vs, e);
    }
    float sum = vaddvq_f32(vs);
    for(; i < n; i++){
        float d = x[i] - mx;
        if(d < -80.f) d = -80.f;
        x[i] = expf(d);
        sum += x[i];
    }
    if(sum <= 0.0f) return 0;
    float inv = 1.0f / sum;
    float32x4_t vi = vdupq_n_f32(inv);
    i = 0;
    for(; i + 3 < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vi));
    for(; i < n; i++) x[i] *= inv;
    return 0;
}

int mt_neon_rms_norm(float *out, const float *x, const float *w, int n, float eps){
    if(!out || !x || !w || n <= 0) return -1;
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
    int i = 0;
    for(; i + 7 < n; i += 8){
        float32x4_t u = vld1q_f32(x + i);
        float32x4_t v = vld1q_f32(x + i + 4);
        a0 = vfmaq_f32(a0, u, u);
        a1 = vfmaq_f32(a1, v, v);
    }
    for(; i + 3 < n; i += 4){
        float32x4_t u = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, u, u);
    }
    float ss = vaddvq_f32(vaddq_f32(a0, a1));
    for(; i < n; i++) ss += x[i] * x[i];
    float rms = sqrtf(ss / (float)n + eps);
    float inv = 1.0f / rms;
    float32x4_t vi = vdupq_n_f32(inv);
    i = 0;
    for(; i + 3 < n; i += 4)
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vi), vld1q_f32(w + i)));
    for(; i < n; i++) out[i] = x[i] * inv * w[i];
    return 0;
}

#endif  

#if !HAVE_NEON
int mt_neon_silu(float *x, int n){ (void)x; (void)n; return -1; }
int mt_neon_silu_mul(float *a, const float *b, int n){ (void)a; (void)b; (void)n; return -1; }
int mt_neon_softmax(float *x, int n){ (void)x; (void)n; return -1; }
int mt_neon_rms_norm(float *out, const float *x, const float *w, int n, float eps){
    (void)out; (void)x; (void)w; (void)n; (void)eps; return -1;
}
#endif

int mt_matvec_quant_neon(const void *W, unsigned type,
                         const float *x, float *y, int rows, int cols){
    return mt_ref_matvec_quant(W, type, x, y, rows, cols);
}

 
void mt_dequantize_row_neon(unsigned type, const void *src, float *dst, int64_t n){
#if HAVE_NEON
    int nblk = (int)(n / 256);
    switch(type){
     

    case MT_GGML_TYPE_Q3_K:
        for(int i = 0; i < nblk; i++)
            deq_q3_K_neon((const block_q3_K*)src + i, dst + i*256);
        return;
    case MT_GGML_TYPE_Q4_K:
        for(int i = 0; i < nblk; i++)
            deq_q4_K_neon((const block_q4_K*)src + i, dst + i*256);
        return;
    case MT_GGML_TYPE_Q5_K:
        for(int i = 0; i < nblk; i++)
            deq_q5_K_neon((const block_q5_K*)src + i, dst + i*256);
        return;
    case MT_GGML_TYPE_Q6_K:
        for(int i = 0; i < nblk; i++)
            deq_q6_K_neon((const block_q6_K*)src + i, dst + i*256);
        return;
    default: break;
    }
#endif
     
    mt_dequantize_row(type, src, dst, n);
}

 
float mt_dot_quant_neon(const void *row, unsigned type, const float *x, int cols){
     
    int blck = mt_type_blck(type);
    int tsz  = mt_type_size(type);
    if(blck <= 0 || tsz <= 0 || cols % blck != 0) return 0;
    int nblk = cols / blck;
    const uint8_t *W = row;
    float buf[256];
    float acc = 0;
    for(int b=0; b<nblk; b++){
        mt_dequantize_row(type, W + (size_t)b*tsz, buf, blck);
        const float *xp = x + (size_t)b*blck;
        for(int j=0; j<blck; j++) acc += buf[j] * xp[j];
    }
    return acc;
}

#if defined(__aarch64__) || defined(__arm__)
int   mt_k16_ok(void){ return 0; }
void  mt_k16_build_q4(const void *w,int rs,int nb,uint8_t *q,float *sc){(void)w;(void)rs;(void)nb;(void)q;(void)sc;}
void  mt_k16_build_q6(const void *w,int rs,int nb,uint8_t *q,float *sc){(void)w;(void)rs;(void)nb;(void)q;(void)sc;}
void  mt_k16_build_q8(const void *w,int rs,int nb,uint8_t *q,float *sc){(void)w;(void)rs;(void)nb;(void)q;(void)sc;}
int   mt_k16_row4(unsigned type,const uint8_t *q,const float *sc,
                  const block_q8_K *const *av,int nq,int nblk,float *out){
    (void)type;(void)q;(void)sc;(void)av;(void)nq;(void)nblk;(void)out; return 0;
}
int   mt_x8_ok(void){ return 0; }
void  mt_x8_build(unsigned t,const void *w,int nb,uint8_t *q){(void)t;(void)w;(void)nb;(void)q;}
void  mt_x8_scales(unsigned t,const void *w,int nb,float *sc){(void)t;(void)w;(void)nb;(void)sc;}
int   mt_x8_row_k(unsigned t,const uint8_t *qx,const void *w,const float *scb,
                  const void *const *av,int nq,int nb,float *out){
    (void)t;(void)qx;(void)w;(void)scb;(void)av;(void)nq;(void)nb;(void)out; return 0;
}
int   mt_q4v_row(const void *w,const block_q8_K *const *av,int nq,int nb,float *out){
    (void)w;(void)av;(void)nq;(void)nb;(void)out; return 0;
}
void *mt_q5v_prepare(const block_q8_0 *const *av,const float *asc,int nq,int nblk){
    (void)av;(void)asc;(void)nq;(void)nblk; return 0;
}
int   mt_q5v_rows(void *h,const void *w,float *out){(void)h;(void)w;(void)out; return 0;}
void  mt_q5v_free(void *h){(void)h;}
#endif
