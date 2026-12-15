/* Quant */

#include "mt_quant.h"
#include "mt_dx.h"
#include "mt_iq_tables.h"
#include "mt_simd.h"
#include <stdlib.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define MT_Q_NEON 1
#else
#define MT_Q_NEON 0
#endif
#if defined(__aarch64__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
#include <sys/auxv.h>
#endif

#include <math.h>
#include <string.h>

float fp16_to_fp32(uint16_t h){
#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#endif
    uint32_t s=(h>>15)&1,e=(h>>10)&0x1F,m=h&0x3FF,u;
    if(e==0){
        if(m==0)u=s<<31;
        else{ e=127-15+1; while(!(m&0x400)){m<<=1;e--;} m&=0x3FF;
              u=(s<<31)|(e<<23)|(m<<13);}
    } else if(e==31) u=(s<<31)|0x7F800000|(m<<13);
    else u=(s<<31)|((e-15+127)<<23)|(m<<13);
    float f; memcpy(&f,&u,4); return f;
}
uint16_t fp32_to_fp16(float f){
    uint32_t u; memcpy(&u,&f,4);
    uint32_t s = (u>>16) & 0x8000;
    uint32_t ex = (u>>23) & 0xFF;
    uint32_t m  = u & 0x7FFFFF;

    if(ex == 0xFF)
        return (uint16_t)(s | 0x7C00 | (m ? 0x200 : 0));

    int32_t e = (int32_t)ex - 127 + 15;
    if(e >= 31) return (uint16_t)(s | 0x7C00);

    if(e <= 0){

        if(e < -10) return (uint16_t)s;
        m |= 0x800000;
        int sh = 14 - e;
        uint32_t r = m >> sh;
        if((m >> (sh - 1)) & 1) r++;
        return (uint16_t)(s | r);
    }

    uint32_t r = ((uint32_t)e << 10) | (m >> 13);
    if(m & 0x1000) r++;
    return (uint16_t)(s | r);
}

void dequantize_row_q4_0(const block_q4_0 *x,float *y,int64_t k){
    const int nb=(int)(k/QK4_0);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        for(int j=0;j<QK4_0/2;j++){
            const int x0=(x[i].qs[j]&0x0F)-8;
            const int x1=(x[i].qs[j]>>4)-8;
            y[i*QK4_0+j+0]       = x0*d;
            y[i*QK4_0+j+QK4_0/2] = x1*d;
        }
    }
}

void dequantize_row_q4_1(const block_q4_1 *x,float *y,int64_t k){
    const int nb=(int)(k/QK4_1);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        const float m=fp16_to_fp32(x[i].m);
        for(int j=0;j<QK4_1/2;j++){
            y[i*QK4_1+j+0]       = (x[i].qs[j]&0x0F)*d+m;
            y[i*QK4_1+j+QK4_1/2] = (x[i].qs[j]>>4)  *d+m;
        }
    }
}

void dequantize_row_q5_0(const block_q5_0 *x,float *y,int64_t k){
    const int nb=(int)(k/QK5_0);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        uint32_t qh; memcpy(&qh,x[i].qh,4);
        for(int j=0;j<QK5_0/2;j++){
            const uint8_t xh_0=((qh>>(j+ 0))<<4)&0x10;
            const uint8_t xh_1=((qh>>(j+12))    )&0x10;
            const int32_t x0=((x[i].qs[j]&0x0F)|xh_0)-16;
            const int32_t x1=((x[i].qs[j]>>  4)|xh_1)-16;
            y[i*QK5_0+j+0]       = x0*d;
            y[i*QK5_0+j+QK5_0/2] = x1*d;
        }
    }
}

void dequantize_row_q5_1(const block_q5_1 *x,float *y,int64_t k){
    const int nb=(int)(k/QK5_1);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        const float m=fp16_to_fp32(x[i].m);
        uint32_t qh; memcpy(&qh,x[i].qh,4);
        for(int j=0;j<QK5_1/2;j++){
            const uint8_t xh_0=((qh>>(j+ 0))<<4)&0x10;
            const uint8_t xh_1=((qh>>(j+12))    )&0x10;
            const int32_t x0=((x[i].qs[j]&0x0F)|xh_0);
            const int32_t x1=((x[i].qs[j]>>  4)|xh_1);
            y[i*QK5_1+j+0]       = x0*d+m;
            y[i*QK5_1+j+QK5_1/2] = x1*d+m;
        }
    }
}

void dequantize_row_q8_0(const block_q8_0 *x,float *y,int64_t k){
    const int nb=(int)(k/QK8_0);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        for(int j=0;j<QK8_0;j++) y[i*QK8_0+j]=x[i].qs[j]*d;
    }
}

void dequantize_row_q8_1(const block_q8_1 *x,float *y,int64_t k){
    const int nb=(int)(k/QK8_1);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        for(int j=0;j<QK8_1;j++) y[i*QK8_1+j]=x[i].qs[j]*d;
    }
}

void dequantize_row_q2_K(const block_q2_K *x,float *y,int64_t k){
    const int nb=(int)(k/QK_K);
    for(int i=0;i<nb;i++){
        const float d  =fp16_to_fp32(x[i].d);
        const float min=fp16_to_fp32(x[i].dmin);
        const uint8_t *q=x[i].qs;
        int is=0;
        for(int n=0;n<QK_K;n+=128){
            int shift=0;
            for(int j=0;j<4;j++){
                uint8_t sc=x[i].scales[is++];
                float dl=d*(sc&0x0F), ml=min*(sc>>4);
                for(int l=0;l<16;l++) *y++ = dl*((int8_t)((q[l   ]>>shift)&3))-ml;
                sc=x[i].scales[is++];
                dl=d*(sc&0x0F); ml=min*(sc>>4);
                for(int l=0;l<16;l++) *y++ = dl*((int8_t)((q[l+16]>>shift)&3))-ml;
                shift+=2;
            }
            q+=32;
        }
    }
}

void dequantize_row_q3_K(const block_q3_K *x,float *y,int64_t k){
    static const uint32_t kmask1=0x03030303;
    static const uint32_t kmask2=0x0f0f0f0f;
    const int nb=(int)(k/QK_K);
    for(int i=0;i<nb;i++){
        const float d_all=fp16_to_fp32(x[i].d);
        const uint8_t *q=x[i].qs;
        const uint8_t *hm=x[i].hmask;
        uint8_t m=1;

        uint32_t aux[4];
        const int8_t *scales=(const int8_t*)aux;
        memcpy(aux,x[i].scales,12);
        uint32_t tmp=aux[2];
        aux[2]=((aux[0]>>4)&kmask2)|(((tmp>>4)&kmask1)<<4);
        aux[3]=((aux[1]>>4)&kmask2)|(((tmp>>6)&kmask1)<<4);
        aux[0]=((aux[0]   )&kmask2)|(((tmp   )&kmask1)<<4);
        aux[1]=((aux[1]   )&kmask2)|(((tmp>>2)&kmask1)<<4);

        int is=0;
        for(int n=0;n<QK_K;n+=128){
            int shift=0;
            for(int j=0;j<4;j++){
                float dl=d_all*(scales[is++]-32);
                for(int l=0;l<16;l++)
                    *y++ = dl*((int8_t)((q[l   ]>>shift)&3)-((hm[l   ]&m)?0:4));
                dl=d_all*(scales[is++]-32);
                for(int l=0;l<16;l++)
                    *y++ = dl*((int8_t)((q[l+16]>>shift)&3)-((hm[l+16]&m)?0:4));
                shift+=2;
                m<<=1;
            }
            q+=32;
        }
    }
}

static inline void mt_get_scale_min_k4(int j,const uint8_t *q,uint8_t *d,uint8_t *m){
    if(j<4){ *d=q[j]&63; *m=q[j+4]&63; }
    else   { *d=(q[j+4]&0xF)|((q[j-4]>>6)<<4);
             *m=(q[j+4]>>  4)|((q[j-0]>>6)<<4); }
}
void dequantize_row_q4_K(const block_q4_K *x,float *y,int64_t k){
    const int nb=(int)(k/QK_K);
    for(int i=0;i<nb;i++){
        const uint8_t *q=x[i].qs;
        const float d  =fp16_to_fp32(x[i].d);
        const float min=fp16_to_fp32(x[i].dmin);
        int is=0;
        uint8_t sc,m;
        for(int j=0;j<QK_K;j+=64){
            mt_get_scale_min_k4(is+0,x[i].scales,&sc,&m);
            const float d1=d*sc, m1=min*m;
            mt_get_scale_min_k4(is+1,x[i].scales,&sc,&m);
            const float d2=d*sc, m2=min*m;
            for(int l=0;l<32;l++) *y++ = d1*(q[l]&0x0F)-m1;
            for(int l=0;l<32;l++) *y++ = d2*(q[l] >>4)-m2;
            q+=32; is+=2;
        }
    }
}

/* 676767哈哈，Six seven！ */

void dequantize_row_q6_K(const block_q6_K *x,float *y,int64_t k){
    const int nb=(int)(k/QK_K);
    for(int i=0;i<nb;i++){
        const float d=fp16_to_fp32(x[i].d);
        const uint8_t *ql=x[i].ql;
        const uint8_t *qh=x[i].qh;
        const int8_t  *sc=x[i].scales;
        for(int n=0;n<QK_K;n+=128){
            for(int l=0;l<32;l++){
                int is=l/16;
                const int8_t q1=(int8_t)((ql[l+ 0]&0xF)|(((qh[l]>>0)&3)<<4))-32;
                const int8_t q2=(int8_t)((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32;
                const int8_t q3=(int8_t)((ql[l+ 0]>>4)|(((qh[l]>>4)&3)<<4))-32;
                const int8_t q4=(int8_t)((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
                y[l+ 0]=d*sc[is+0]*q1;
                y[l+32]=d*sc[is+2]*q2;
                y[l+64]=d*sc[is+4]*q3;
                y[l+96]=d*sc[is+6]*q4;
            }
            y+=128; ql+=64; qh+=32; sc+=8;
        }
    }
}

void dequantize_row_q8_K(const block_q8_K *x,float *y,int64_t k){
    const int nb=(int)(k/QK_K);
    for(int i=0;i<nb;i++)
        for(int j=0;j<QK_K;j++) *y++ = x[i].d*x[i].qs[j];
}

/* llama.cpp其实也不错的 */

void quantize_row_q4_0(const float *src,block_q4_0 *dst,int64_t k){
    const int nb=(int)(k/32);
    for(int i=0;i<nb;i++){
        float amax=0;
        for(int j=0;j<32;j++){float a=fabsf(src[i*32+j]);if(a>amax)amax=a;}
        float d=amax/7.0f;
        dst[i].d=fp32_to_fp16(d);
        if(d == 0.0f){ memset(dst[i].qs, 0, sizeof(dst[i].qs)); continue; }
        for(int j=0;j<16;j++){
            int q0=(int)roundf(src[i*32+j   ]/d)+8;
            int q1=(int)roundf(src[i*32+j+16]/d)+8;
            if(q0<0){ q0=0; } if(q0>15){ q0=15; }
            if(q1<0){ q1=0; } if(q1>15){ q1=15; }
            dst[i].qs[j]=(uint8_t)(q0|(q1<<4));
        }
    }
}

void pack_q4_0_to_gpu(const block_q4_0 *src,mt_gpu_q4_block *dst,int64_t n){
    for(int64_t i=0;i<n;i++){
        dst[i].d=(uint32_t)src[i].d;
        memcpy(dst[i].qs,src[i].qs,16);
    }
}

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

void dequantize_row_iq4_nl(const block_iq4_nl *x, float *y, int64_t k){
    const int nb = (int)(k / QK4_0);
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        for(int j = 0; j < QK4_0/2; j++){
            y[i*QK4_0 + j]          = d * kvalues_iq4nl[x[i].qs[j] & 0x0F];
            y[i*QK4_0 + j + QK4_0/2] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
        }
    }
}

void dequantize_row_iq4_xs(const block_iq4_xs *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const uint16_t sh = x[i].scales_h;
        for(int ib = 0; ib < QK_K/32; ib++){
            const int ls = ((x[i].scales_l[ib/2] >> (4*(ib%2))) & 0x0F)
                         | (((sh >> (2*ib)) & 0x03) << 4);
            const float dl = d * (float)(ls - 32);
            const uint8_t *q = x[i].qs + ib*16;
            for(int j = 0; j < 16; j++){
                y[i*QK_K + ib*32 + j]      = dl * kvalues_iq4nl[q[j] & 0x0F];
                y[i*QK_K + ib*32 + j + 16] = dl * kvalues_iq4nl[q[j] >> 4];
            }
        }
    }
}

/* Qwen简直是小模型的神 */

int mt_type_has_vec_dot(uint32_t type){
    switch(type){
    case MT_GGML_TYPE_Q2_K: case MT_GGML_TYPE_Q3_K: case MT_GGML_TYPE_Q4_K:
    case MT_GGML_TYPE_Q5_K: case MT_GGML_TYPE_Q6_K: case MT_GGML_TYPE_Q8_K:
    case MT_GGML_TYPE_Q4_0: case MT_GGML_TYPE_Q5_0: case MT_GGML_TYPE_Q8_0:
    case MT_GGML_TYPE_Q4_0_PACKED:
        return 1;
    default:
        return mt_dx_is(type) ? 1 : 0;
    }
}

static const uint8_t kmask_bits[8] = {1,2,4,8,16,32,64,128};

void dequantize_row_iq2_xxs(const block_iq2_xxs *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    uint32_t aux[2];
    const uint8_t *aux8 = (const uint8_t*)aux;
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        for(int ib = 0; ib < QK_K/32; ib++){
            memcpy(aux, x[i].qs + 4*ib, 2*sizeof(uint32_t));

            const float db = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
            for(int l = 0; l < 4; l++){
                const uint8_t *g = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux[1] >> (7*l)) & 127];
                for(int j = 0; j < 8; j++)
                    y[j] = db * (float)g[j] * ((signs & kmask_bits[j]) ? -1.0f : 1.0f);
                y += 8;
            }
        }
    }
}

void dequantize_row_iq3_xxs(const block_iq3_xxs *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    uint32_t aux;
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *sa = qs + QK_K/4;
        for(int ib = 0; ib < QK_K/32; ib++){
            memcpy(&aux, sa + 4*ib, sizeof(uint32_t));
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for(int l = 0; l < 4; l++){
                const uint8_t signs = ksigns_iq2xs[(aux >> (7*l)) & 127];
                const uint8_t *g1 = (const uint8_t*)(iq3xxs_grid + qs[2*l+0]);
                const uint8_t *g2 = (const uint8_t*)(iq3xxs_grid + qs[2*l+1]);
                for(int j = 0; j < 4; j++){
                    y[j+0] = db * (float)g1[j] * ((signs & kmask_bits[j+0]) ? -1.0f : 1.0f);
                    y[j+4] = db * (float)g2[j] * ((signs & kmask_bits[j+4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dequantize_row_iq2_xs(const block_iq2_xs *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    float db[2];
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        for(int ib = 0; ib < QK_K/32; ib++){

            db[0] = d * (0.5f + (float)(x[i].scales[ib] & 0x0F)) * 0.25f;
            db[1] = d * (0.5f + (float)(x[i].scales[ib] >> 4))   * 0.25f;
            for(int l = 0; l < 4; l++){
                const uint16_t v = x[i].qs[4*ib + l];
                const uint8_t *g = (const uint8_t*)(iq2xs_grid + (v & 511));
                const uint8_t signs = ksigns_iq2xs[v >> 9];
                for(int j = 0; j < 8; j++)
                    y[j] = db[l/2] * (float)g[j] * ((signs & kmask_bits[j]) ? -1.0f : 1.0f);
                y += 8;
            }
        }
    }
}

void dequantize_row_iq3_s(const block_iq3_s *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t *qs = x[i].qs, *qh = x[i].qh, *sg = x[i].signs;
        for(int ib = 0; ib < QK_K/32; ib += 2){
            const float db1 = d * (float)(1 + 2*(x[i].scales[ib/2] & 0x0F));
            const float db2 = d * (float)(1 + 2*(x[i].scales[ib/2] >> 4));
            for(int l = 0; l < 4; l++){
                const uint8_t *g1 = (const uint8_t*)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                const uint8_t *g2 = (const uint8_t*)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                for(int j = 0; j < 4; j++){
                    y[j+0] = db1 * (float)g1[j] * ((sg[l] & kmask_bits[j+0]) ? -1.0f : 1.0f);
                    y[j+4] = db1 * (float)g2[j] * ((sg[l] & kmask_bits[j+4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8; sg += 4;
            for(int l = 0; l < 4; l++){
                const uint8_t *g1 = (const uint8_t*)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                const uint8_t *g2 = (const uint8_t*)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                for(int j = 0; j < 4; j++){
                    y[j+0] = db2 * (float)g1[j] * ((sg[l] & kmask_bits[j+0]) ? -1.0f : 1.0f);
                    y[j+4] = db2 * (float)g2[j] * ((sg[l] & kmask_bits[j+4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qh += 2; qs += 8; sg += 4;
        }
    }
}

void dequantize_row_iq2_s(const block_iq2_s *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    float db[2];
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qhp = x[i].qh;
        const uint8_t *sg = qs + QK_K/8;
        for(int ib = 0; ib < QK_K/32; ib++){
            db[0] = d * (0.5f + (float)(x[i].scales[ib] & 0x0F)) * 0.25f;
            db[1] = d * (0.5f + (float)(x[i].scales[ib] >> 4))   * 0.25f;
            for(int l = 0; l < 4; l++){

                const uint16_t idx = (uint16_t)(qs[l] | ((qhp[ib] << (8-2*l)) & 0x300));
                const uint8_t *g = (const uint8_t*)(iq2s_grid + idx);
                const float dl = db[l/2];
                for(int j = 0; j < 8; j++)
                    y[j] = dl * (float)g[j] * ((sg[l] & kmask_bits[j]) ? -1.0f : 1.0f);
                y += 8;
            }
            qs += 4; sg += 4;
        }
    }
}

#define MT_IQ1S_DELTA 0.125f

void dequantize_row_iq1_s(const block_iq1_s *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t  *qs = x[i].qs;
        const uint16_t *qh = x[i].qh;
        for(int ib = 0; ib < QK_K/32; ib++){
            const float dl = d * (float)(2*((qh[ib] >> 12) & 7) + 1);
            const float delta = (qh[ib] & 0x8000) ? -MT_IQ1S_DELTA : MT_IQ1S_DELTA;
            for(int l = 0; l < 4; l++){
                const int8_t *g = (const int8_t*)(iq1s_grid + (qs[l] | (((qh[ib] >> (3*l)) & 7) << 8)));
                for(int j = 0; j < 8; j++) y[j] = dl * ((float)g[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

void dequantize_row_iq1_m(const block_iq1_m *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    float delta[4];
    uint16_t idx[4];
    for(int i = 0; i < nb; i++){
        const uint16_t *sc = (const uint16_t*)x[i].scales;

        uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0)
                     | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const float d = fp16_to_fp32(su);
        const uint8_t *qs = x[i].qs, *qh = x[i].qh;
        for(int ib = 0; ib < QK_K/32; ib++){
            const float dl1 = d * (float)(2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1);
            const float dl2 = d * (float)(2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);
            idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
            idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
            idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
            idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
            delta[0] = (qh[0] & 0x08) ? -MT_IQ1S_DELTA : MT_IQ1S_DELTA;
            delta[1] = (qh[0] & 0x80) ? -MT_IQ1S_DELTA : MT_IQ1S_DELTA;
            delta[2] = (qh[1] & 0x08) ? -MT_IQ1S_DELTA : MT_IQ1S_DELTA;
            delta[3] = (qh[1] & 0x80) ? -MT_IQ1S_DELTA : MT_IQ1S_DELTA;
            for(int l = 0; l < 2; l++){
                const int8_t *g = (const int8_t*)(iq1s_grid + idx[l]);
                for(int j = 0; j < 8; j++) y[j] = dl1 * ((float)g[j] + delta[l]);
                y += 8;
            }
            for(int l = 2; l < 4; l++){
                const int8_t *g = (const int8_t*)(iq1s_grid + idx[l]);
                for(int j = 0; j < 8; j++) y[j] = dl2 * ((float)g[j] + delta[l]);
                y += 8;
            }
            qs += 4; qh += 2;
        }
    }
}

void dequantize_row_tq1_0(const block_tq1_0 *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        const int nq = (int)sizeof(x->qs);
        int j = 0;

        for(; j + 32 <= nq; j += 32){
            for(int n = 0; n < 5; n++)
                for(int m = 0; m < 32; m++){
                    uint8_t q = (uint8_t)(x[i].qs[j+m] * pow3[n]);
                    int xi = ((uint32_t)q * 3) >> 8;
                    *y++ = (float)(xi - 1) * d;
                }
        }
        for(; j < nq; j += 16){
            for(int n = 0; n < 5; n++)
                for(int m = 0; m < 16; m++){
                    uint8_t q = (uint8_t)(x[i].qs[j+m] * pow3[n]);
                    int xi = ((uint32_t)q * 3) >> 8;
                    *y++ = (float)(xi - 1) * d;
                }
        }

        for(int n = 0; n < 4; n++)
            for(int m = 0; m < (int)sizeof(x->qh); m++){
                uint8_t q = (uint8_t)(x[i].qh[m] * pow3[n]);
                int xi = ((uint32_t)q * 3) >> 8;
                *y++ = (float)(xi - 1) * d;
            }
    }
}

void dequantize_row_tq2_0(const block_tq2_0 *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for(int i = 0; i < nb; i++){
        const float d = fp16_to_fp32(x[i].d);
        for(int j = 0; j < (int)sizeof(x->qs); j += 32)
            for(int l = 0; l < 4; l++)
                for(int m = 0; m < 32; m++){

                    int q = (x[i].qs[j+m] >> (l*2)) & 3;
                    *y++ = (float)(q - 1) * d;
                }
    }
}

static const int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static float e8m0_to_fp32_half(uint8_t e){
    uint32_t bits;
    if(e < 2) bits = 0x00200000u << e;
    else      bits = (uint32_t)(e - 1) << 23;
    union { uint32_t u; float f; } v; v.u = bits;
    return v.f;
}

void dequantize_row_mxfp4(const block_mxfp4 *x, float *y, int64_t k){
    const int nb = (int)(k / QK_MXFP4);
    for(int i = 0; i < nb; i++){
        const float d = e8m0_to_fp32_half(x[i].e);
        for(int j = 0; j < QK_MXFP4/2; j++){
            y[i*QK_MXFP4 + j]          = (float)kvalues_mxfp4[x[i].qs[j] & 0x0F] * d;
            y[i*QK_MXFP4 + j + QK_MXFP4/2] = (float)kvalues_mxfp4[x[i].qs[j] >> 4]   * d;
        }
    }
}

int mt_type_size(uint32_t type){
    if(mt_dx_is(type)) return mt_dx_size(type);
    switch(type){
    case MT_GGML_TYPE_F32:  return 4;
    case MT_GGML_TYPE_F16:  return 2;
    case MT_GGML_TYPE_BF16: return 2;
    case MT_GGML_TYPE_Q4_0: return (int)sizeof(block_q4_0);
    case MT_GGML_TYPE_Q4_0_PACKED: return 18;
    case MT_GGML_TYPE_Q4_1: return (int)sizeof(block_q4_1);
    case MT_GGML_TYPE_Q5_0: return (int)sizeof(block_q5_0);
    case MT_GGML_TYPE_Q5_1: return (int)sizeof(block_q5_1);
    case MT_GGML_TYPE_Q8_0: return (int)sizeof(block_q8_0);
    case MT_GGML_TYPE_Q8_1: return (int)sizeof(block_q8_1);
    case MT_GGML_TYPE_Q2_K: return (int)sizeof(block_q2_K);
    case MT_GGML_TYPE_Q3_K: return (int)sizeof(block_q3_K);
    case MT_GGML_TYPE_Q4_K: return (int)sizeof(block_q4_K);
    case MT_GGML_TYPE_Q5_K: return (int)sizeof(block_q5_K);
    case MT_GGML_TYPE_Q6_K: return (int)sizeof(block_q6_K);
    case MT_GGML_TYPE_Q8_K: return (int)sizeof(block_q8_K);
    case MT_GGML_TYPE_IQ4_NL: return (int)sizeof(block_iq4_nl);
    case MT_GGML_TYPE_IQ4_XS: return (int)sizeof(block_iq4_xs);
    case MT_GGML_TYPE_IQ2_XXS: return (int)sizeof(block_iq2_xxs);
    case MT_GGML_TYPE_IQ3_XXS: return (int)sizeof(block_iq3_xxs);
    case MT_GGML_TYPE_IQ2_XS: return (int)sizeof(block_iq2_xs);
    case MT_GGML_TYPE_IQ3_S: return (int)sizeof(block_iq3_s);
    case MT_GGML_TYPE_IQ2_S: return (int)sizeof(block_iq2_s);
    case MT_GGML_TYPE_IQ1_S: return (int)sizeof(block_iq1_s);
    case MT_GGML_TYPE_IQ1_M: return (int)sizeof(block_iq1_m);
    case MT_GGML_TYPE_TQ1_0: return (int)sizeof(block_tq1_0);
    case MT_GGML_TYPE_TQ2_0: return (int)sizeof(block_tq2_0);
    case MT_GGML_TYPE_MXFP4: return (int)sizeof(block_mxfp4);
    default: return -1;
    }
}
int mt_type_blck(uint32_t type){
    if(mt_dx_is(type)) return MT_DX_BLK;
    switch(type){
    case MT_GGML_TYPE_F32:
    case MT_GGML_TYPE_F16:
    case MT_GGML_TYPE_BF16: return 1;
    case MT_GGML_TYPE_Q4_0:
    case MT_GGML_TYPE_Q4_1:
    case MT_GGML_TYPE_Q5_0:
    case MT_GGML_TYPE_Q5_1:
    case MT_GGML_TYPE_Q8_0:
    case MT_GGML_TYPE_Q8_1:
    case MT_GGML_TYPE_Q4_0_PACKED:
    case MT_GGML_TYPE_IQ4_NL: return 32;
    case MT_GGML_TYPE_Q2_K:
    case MT_GGML_TYPE_Q3_K:
    case MT_GGML_TYPE_Q4_K:
    case MT_GGML_TYPE_Q5_K:
    case MT_GGML_TYPE_Q6_K:
    case MT_GGML_TYPE_Q8_K:
    case MT_GGML_TYPE_IQ4_XS:
    case MT_GGML_TYPE_IQ2_XXS:
    case MT_GGML_TYPE_IQ3_XXS:
    case MT_GGML_TYPE_IQ2_XS:
    case MT_GGML_TYPE_IQ3_S:
    case MT_GGML_TYPE_IQ2_S:
    case MT_GGML_TYPE_IQ1_S:
    case MT_GGML_TYPE_IQ1_M:
    case MT_GGML_TYPE_TQ1_0:
    case MT_GGML_TYPE_TQ2_0: return QK_K;
    case MT_GGML_TYPE_MXFP4: return QK_MXFP4;
    default: return -1;
    }
}
const char *mt_type_name(uint32_t type){
    switch(type){
    case MT_GGML_TYPE_F32:  return "F32";
    case MT_GGML_TYPE_F16:  return "F16";
    case MT_GGML_TYPE_BF16: return "BF16";
    case MT_GGML_TYPE_Q4_0: return "Q4_0";
    case MT_GGML_TYPE_Q4_0_PACKED: return "Q4_0P";
    case MT_GGML_TYPE_Q4_1: return "Q4_1";
    case MT_GGML_TYPE_Q5_0: return "Q5_0";
    case MT_GGML_TYPE_Q5_1: return "Q5_1";
    case MT_GGML_TYPE_Q8_0: return "Q8_0";
    case MT_GGML_TYPE_Q8_1: return "Q8_1";
    case MT_GGML_TYPE_Q2_K: return "Q2_K";
    case MT_GGML_TYPE_Q3_K: return "Q3_K";
    case MT_GGML_TYPE_Q4_K: return "Q4_K";
    case MT_GGML_TYPE_Q5_K: return "Q5_K";
    case MT_GGML_TYPE_Q6_K: return "Q6_K";
    case MT_GGML_TYPE_Q8_K: return "Q8_K";
    case MT_GGML_TYPE_IQ4_NL: return "IQ4_NL";
    case MT_GGML_TYPE_IQ4_XS:  return "IQ4_XS";
    case MT_GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
    case MT_GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
    case MT_GGML_TYPE_IQ2_XS:  return "IQ2_XS";
    case MT_GGML_TYPE_IQ3_S:   return "IQ3_S";
    case MT_GGML_TYPE_IQ2_S:   return "IQ2_S";
    case MT_GGML_TYPE_IQ1_S:   return "IQ1_S";
    case MT_GGML_TYPE_IQ1_M:   return "IQ1_M";
    case MT_GGML_TYPE_TQ1_0:   return "TQ1_0";
    case MT_GGML_TYPE_TQ2_0:   return "TQ2_0";
    case MT_GGML_TYPE_MXFP4:    return "MXFP4";
    default: return "?";
    }
}

int (*mt_dequant_row_x86_hook)(unsigned type, const void *src, float *dst, int64_t n) = 0;

int mt_dequantize_row(uint32_t type,const void *src,float *dst,int64_t n){
    int blck=mt_type_blck(type);
    if(blck<=0||n%blck!=0)return -1;

    if(mt_dequant_row_x86_hook && mt_dequant_row_x86_hook(type, src, dst, n)) return 0;
    if(mt_dx_is(type)){ mt_dx_dequant_row(type, src, dst, n); return 0; }
    switch(type){
    case MT_GGML_TYPE_F32:  memcpy(dst,src,(size_t)n*4); return 0;
    case MT_GGML_TYPE_F16:  {
        const uint16_t *p=src;
        for(int64_t i=0;i<n;i++) dst[i]=fp16_to_fp32(p[i]);
        return 0;
    }
    case MT_GGML_TYPE_BF16: {
        const uint16_t *p=src;
        for(int64_t i=0;i<n;i++){
            uint32_t u=(uint32_t)p[i]<<16;
            float f; memcpy(&f,&u,4); dst[i]=f;
        }
        return 0;
    }
    case MT_GGML_TYPE_Q4_0: dequantize_row_q4_0(src,dst,n); return 0;
    case MT_GGML_TYPE_Q4_1: dequantize_row_q4_1(src,dst,n); return 0;
    case MT_GGML_TYPE_Q5_0: dequantize_row_q5_0(src,dst,n); return 0;
    case MT_GGML_TYPE_Q5_1: dequantize_row_q5_1(src,dst,n); return 0;
    case MT_GGML_TYPE_Q8_0: dequantize_row_q8_0(src,dst,n); return 0;
    case MT_GGML_TYPE_Q8_1: dequantize_row_q8_1(src,dst,n); return 0;
    case MT_GGML_TYPE_IQ4_NL: dequantize_row_iq4_nl((const block_iq4_nl*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ4_XS: dequantize_row_iq4_xs((const block_iq4_xs*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ2_XXS: dequantize_row_iq2_xxs((const block_iq2_xxs*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ3_XXS: dequantize_row_iq3_xxs((const block_iq3_xxs*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ2_XS: dequantize_row_iq2_xs((const block_iq2_xs*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ3_S: dequantize_row_iq3_s((const block_iq3_s*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ2_S: dequantize_row_iq2_s((const block_iq2_s*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ1_S: dequantize_row_iq1_s((const block_iq1_s*)src,dst,n); return 0;
    case MT_GGML_TYPE_IQ1_M: dequantize_row_iq1_m((const block_iq1_m*)src,dst,n); return 0;
    case MT_GGML_TYPE_TQ1_0: dequantize_row_tq1_0((const block_tq1_0*)src,dst,n); return 0;
    case MT_GGML_TYPE_TQ2_0: dequantize_row_tq2_0((const block_tq2_0*)src,dst,n); return 0;
    case MT_GGML_TYPE_MXFP4: dequantize_row_mxfp4((const block_mxfp4*)src,dst,n); return 0;
    case MT_GGML_TYPE_Q2_K: dequantize_row_q2_K(src,dst,n); return 0;
    case MT_GGML_TYPE_Q3_K: dequantize_row_q3_K(src,dst,n); return 0;
    case MT_GGML_TYPE_Q4_K: dequantize_row_q4_K(src,dst,n); return 0;
    case MT_GGML_TYPE_Q5_K: dequantize_row_q5_K(src,dst,n); return 0;
    case MT_GGML_TYPE_Q6_K: dequantize_row_q6_K(src,dst,n); return 0;
    case MT_GGML_TYPE_Q8_K: dequantize_row_q8_K(src,dst,n); return 0;
    default: return -1;
    }
}

void mt_quantize_row_q8_K(const float *x, block_q8_K *y, int k){
    const int nb = k / QK_K;
    for(int i = 0; i < nb; i++){
        float amax = 0.0f;
        for(int j = 0; j < QK_K; j++){
            float a = fabsf(x[i*QK_K+j]);
            if(a > amax) amax = a;
        }
        if(!isfinite(amax) || amax == 0.0f){ y[i].d = 0.0f; memset(y[i].qs, 0, QK_K); continue; }
        float d    = amax / 127.0f;
        float id   = 127.0f / amax;
        y[i].d     = d;
        for(int j = 0; j < QK_K; j++){
            y[i].qs[j] = (int8_t)roundf(x[i*QK_K+j] * id);
        }
        for(int j = 0; j < QK_K/16; j++){
            int s = 0;
            for(int l = 0; l < 16; l++) s += y[i].qs[j*16+l];
            y[i].bsums[j] = (int16_t)s;
        }
    }
}

void mt_quantize_row_q8_0(const float *x, block_q8_0 *y, int k){
    const int nb = k / QK8_0;
    for(int i = 0; i < nb; i++){
        float amax = 0.0f;
        for(int j = 0; j < QK8_0; j++){
            float a = fabsf(x[i*QK8_0+j]);
            if(a > amax) amax = a;
        }
        if(!isfinite(amax) || amax == 0.0f){ y[i].d = 0; memset(y[i].qs, 0, QK8_0); continue; }
        float d = amax / 127.0f;
        float id = 127.0f / amax;
        y[i].d = fp32_to_fp16(d);
        for(int j = 0; j < QK8_0; j++)
            y[i].qs[j] = (int8_t)roundf(x[i*QK8_0+j] * id);
    }
}

static inline __attribute__((unused)) void mt_get_sc_m(uint32_t j, const uint8_t *q, uint8_t *d, uint8_t *m){
    if(j < 4){ *d = q[j] & 63; *m = q[j+4] & 63; }
    else     { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
               *m = (q[j+4] >> 4)  | ((q[j-0] >> 6) << 4); }
}

#if defined(__aarch64__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#if defined(__clang__)
#define MT_DP_ATTR __attribute__((target("dotprod")))
#else
#define MT_DP_ATTR __attribute__((target("+dotprod")))
#endif
#define MT_ARM_DP 1
static int mt_arm_dp(void){
    static int c = -1;
    int v = c;
    if(v < 0){
        v = (getauxval(AT_HWCAP) & (unsigned long)HWCAP_ASIMDDP) ? 1 : 0;
        c = v;
    }
    return v;
}
MT_DP_ATTR static float mt_q4k_acc_dp(const int8_t *p, const int8_t *q8, const uint8_t *scales){
    int32x4_t acc = vdupq_n_s32(0);
    for(int j = 0; j < QK_K/32; j++){
        int32x4_t v = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), vld1q_s8(q8));
        v = vdotq_s32(v, vld1q_s8(p + 16), vld1q_s8(q8 + 16));
        acc = vmlaq_n_s32(acc, v, (int32_t)scales[j]);
        q8 += 32; p += 32;
    }
    return (float)vaddvq_s32(acc);
}
MT_DP_ATTR static float mt_q6k_acc_dp(const int8_t *p, const int8_t *q8, const int8_t *scales){
    int32x4_t acc = vdupq_n_s32(0);
    for(int j = 0; j < QK_K/16; j++){
        int32x4_t v = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), vld1q_s8(q8));
        acc = vmlaq_n_s32(acc, v, (int32_t)scales[j]);
        q8 += 16; p += 16;
    }
    return (float)vaddvq_s32(acc);
}
#else
#define MT_ARM_DP 0
#endif

static int mt_dp_on(void){
#if MT_ARM_DP
    return mt_arm_dp();
#else
    return 0;
#endif
}

static float mt_q4k_acc(const int8_t *p, const int8_t *q8, const uint8_t *scales, int dp){
#if MT_ARM_DP
    if(dp) return mt_q4k_acc_dp(p, q8, scales);
#else
    (void)dp;
#endif
    mt_v4 acc = mt_v4zero();
    for(int j = 0; j < QK_K/32; j++){
        mt_v4 v = mt_vadd(mt_dotv16(p, q8), mt_dotv16(p + 16, q8 + 16));
        acc = mt_vmla(acc, v, (int32_t)scales[j]);
        q8 += 32; p += 32;
    }
    return (float)mt_vhsum(acc);
}

static float mt_q6k_acc(const int8_t *p, const int8_t *q8, const int8_t *scales, int dp){
#if MT_ARM_DP
    if(dp) return mt_q6k_acc_dp(p, q8, scales);
#else
    (void)dp;
#endif
    mt_v4 acc = mt_v4zero();
    for(int j = 0; j < QK_K/16; j++){
        acc = mt_vmla(acc, mt_dotv16(p, q8), (int32_t)scales[j]);
        q8 += 16; p += 16;
    }
    return (float)mt_vhsum(acc);
}

void mt_vec_dot_q4_K_q8_K_multi(const block_q4_K *w, const block_q8_K *const *av,
                                int nq, int nb, float *sumf){
    const int dp = mt_dp_on();
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    int8_t aux8[QK_K];
    for(int q = 0; q < nq; q++) sumf[q] = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].qs;
        int8_t *p = aux8;
        for(int j = 0; j < QK_K/64; j++){
#if MT_Q_NEON
            uint8x16_t b0 = vld1q_u8(q4), b1 = vld1q_u8(q4 + 16);
            uint8x16_t m4 = vdupq_n_u8(0x0F);
            vst1q_s8(p +  0, vreinterpretq_s8_u8(vandq_u8(b0, m4)));
            vst1q_s8(p + 16, vreinterpretq_s8_u8(vandq_u8(b1, m4)));
            vst1q_s8(p + 32, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)));
            vst1q_s8(p + 48, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)));
            p += 64;
#else
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] & 0xF);
            p += 32;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] >> 4);
            p += 32;
#endif
            q4 += 32;
        }
        uint32_t utmp[4];
        memcpy(utmp, w[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const uint8_t *scales = (const uint8_t*)&utmp[0];
        const uint8_t *mins = (const uint8_t*)&utmp[2];
        float d = fp16_to_fp32(w[i].d);
        float dmin = fp16_to_fp32(w[i].dmin);
        for(int q = 0; q < nq; q++){
            const block_q8_K *a = av[q] + i;
            int sumi = 0;
            for(int j = 0; j < QK_K/16; j++) sumi += a->bsums[j] * mins[j/2];
            sumf[q] += d * a->d * mt_q4k_acc(aux8, a->qs, scales, dp);
            sumf[q] -= (dmin * a->d) * (float)sumi;
        }
    }
}

void mt_vec_dot_q6_K_q8_K_multi(const block_q6_K *w, const block_q8_K *const *av,
                                int nq, int nb, float *sumf){
    const int dp = mt_dp_on();
    int8_t aux8[QK_K];
    for(int q = 0; q < nq; q++) sumf[q] = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].ql;
        const uint8_t *qh = w[i].qh;
        int8_t *p = aux8;
        for(int j = 0; j < QK_K; j += 128){
#if MT_Q_NEON
            uint8x16_t m4 = vdupq_n_u8(0x0F);
            uint8x16_t m2 = vdupq_n_u8(3);
            int8x16_t  c32 = vdupq_n_s8(32);
            for(int h = 0; h < 2; h++){
                uint8x16_t ql0 = vld1q_u8(q4 + h*16);
                uint8x16_t ql1 = vld1q_u8(q4 + 32 + h*16);
                uint8x16_t qh0 = vld1q_u8(qh + h*16);
                uint8x16_t v0 = vorrq_u8(vandq_u8(ql0, m4),
                                         vshlq_n_u8(vandq_u8(qh0, m2), 4));
                uint8x16_t v1 = vorrq_u8(vandq_u8(ql1, m4),
                                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m2), 4));
                uint8x16_t v2 = vorrq_u8(vshrq_n_u8(ql0, 4),
                                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m2), 4));
                uint8x16_t v3 = vorrq_u8(vshrq_n_u8(ql1, 4),
                                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 6), m2), 4));
                vst1q_s8(p + h*16 +   0, vsubq_s8(vreinterpretq_s8_u8(v0), c32));
                vst1q_s8(p + h*16 +  32, vsubq_s8(vreinterpretq_s8_u8(v1), c32));
                vst1q_s8(p + h*16 +  64, vsubq_s8(vreinterpretq_s8_u8(v2), c32));
                vst1q_s8(p + h*16 +  96, vsubq_s8(vreinterpretq_s8_u8(v3), c32));
            }
            p += 128;
#else
            for(int l = 0; l < 32; l++){
                p[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                p[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                p[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                p[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            p += 128;
#endif
            q4 += 64; qh += 32;
        }
        float d = fp16_to_fp32(w[i].d);
        for(int q = 0; q < nq; q++){
            const block_q8_K *a = av[q] + i;
            sumf[q] += d * a->d * mt_q6k_acc(aux8, a->qs, w[i].scales, dp);
        }
    }
}

float mt_vec_dot_q4_K_q8_K(const block_q4_K *w, const block_q8_K *a, int nb){
    const int dp = mt_dp_on();
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    const uint8_t *scales = (const uint8_t*)&utmp[0];
    const uint8_t *mins   = (const uint8_t*)&utmp[2];
    int8_t  aux8[QK_K];
    int16_t aux16[8] __attribute__((unused));
    int32_t aux32[8];
    float sums[8];
    memset(sums, 0, sizeof(sums));
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].qs;
        const int8_t  *q8 = a[i].qs;
        memset(aux32, 0, sizeof(aux32));
        int8_t *p = aux8;
        for(int j = 0; j < QK_K/64; j++){
#if MT_Q_NEON
            uint8x16_t a0 = vld1q_u8(q4), a1 = vld1q_u8(q4 + 16);
            uint8x16_t m4 = vdupq_n_u8(0x0F);
            vst1q_s8(p +  0, vreinterpretq_s8_u8(vandq_u8(a0, m4)));
            vst1q_s8(p + 16, vreinterpretq_s8_u8(vandq_u8(a1, m4)));
            vst1q_s8(p + 32, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)));
            vst1q_s8(p + 48, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)));
            p += 64;
#else
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] & 0xF);
            p += 32;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] >> 4);
            p += 32;
#endif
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

        p = aux8;
        sumf += fp16_to_fp32(w[i].d) * a[i].d * mt_q4k_acc(p, q8, scales, dp);
        const float dmin = fp16_to_fp32(w[i].dmin) * a[i].d;
        sumf -= dmin * sumi;
    }
    for(int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

float mt_vec_dot_q5_K_q8_K(const block_q5_K *w, const block_q8_K *a, int nb){
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    const uint8_t *scales = (const uint8_t*)&utmp[0];
    const uint8_t *mins   = (const uint8_t*)&utmp[2];
    int8_t  aux8[QK_K];
    int16_t aux16[8] __attribute__((unused));
    int32_t aux32[8];
    float sums[8];
    memset(sums, 0, sizeof(sums));
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].qs;
        const uint8_t *hm = w[i].qh;
        const int8_t  *q8 = a[i].qs;
        memset(aux32, 0, sizeof(aux32));
        int8_t *p = aux8;
        uint8_t m = 1;
        for(int j = 0; j < QK_K/64; j++){
#if MT_Q_NEON

            uint8x16_t m4v  = vdupq_n_u8(0x0F);
            uint8x16_t zero = vdupq_n_u8(0);
            uint8x16_t v16  = vdupq_n_u8(16);
            for(int h = 0; h < 2; h++){
                uint8x16_t qv = vld1q_u8(q4 + h*16);
                uint8x16_t hv = vld1q_u8(hm + h*16);

                uint8x16_t lo = vandq_u8(qv, m4v);
                uint8x16_t hb = vandq_u8(hv, vdupq_n_u8(m));
                uint8x16_t nz = vmvnq_u8(vceqq_u8(hb, zero));
                lo = vorrq_u8(lo, vandq_u8(nz, v16));
                vst1q_s8(p + h*16, vreinterpretq_s8_u8(lo));

                uint8x16_t hi = vshrq_n_u8(qv, 4);
                uint8x16_t hb2 = vandq_u8(hv, vdupq_n_u8((uint8_t)(m<<1)));
                uint8x16_t nz2 = vmvnq_u8(vceqq_u8(hb2, zero));
                hi = vorrq_u8(hi, vandq_u8(nz2, v16));
                vst1q_s8(p + 32 + h*16, vreinterpretq_s8_u8(hi));
            }
            p += 64; m <<= 2;
#else
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] & 0xF);
            for(int l = 0; l < 32; l++) p[l] += (hm[l] & m ? 16 : 0);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q4[l] >> 4);
            for(int l = 0; l < 32; l++) p[l] += (hm[l] & m ? 16 : 0);
            p += 32; m <<= 1;
#endif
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

        p = aux8;
        mt_v4 acc = mt_v4zero();
        for(int j = 0; j < QK_K/32; j++){
            mt_v4 v = mt_vadd(mt_dotv16(p, q8), mt_dotv16(p + 16, q8 + 16));
            acc = mt_vmla(acc, v, (int32_t)scales[j]);
            q8 += 32; p += 32;
        }
        sumf += fp16_to_fp32(w[i].d) * a[i].d * (float)mt_vhsum(acc);
        const float dmin = fp16_to_fp32(w[i].dmin) * a[i].d;
        sumf -= dmin * sumi;
    }
    for(int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

float mt_vec_dot_q6_K_q8_K(const block_q6_K *w, const block_q8_K *a, int nb){
    const int dp = mt_dp_on();
    int8_t  aux8[QK_K];
    int16_t aux16[8] __attribute__((unused));
    int32_t aux32[8];
    float sums[8];
    memset(sums, 0, sizeof(sums));
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q4 = w[i].ql;
        const uint8_t *qh = w[i].qh;
        const int8_t  *q8 = a[i].qs;
        memset(aux32, 0, sizeof(aux32));
        int8_t *p = aux8;
        for(int j = 0; j < QK_K; j += 128){
#if MT_Q_NEON

            uint8x16_t m4 = vdupq_n_u8(0x0F);
            uint8x16_t m2 = vdupq_n_u8(3);
            int8x16_t  c32 = vdupq_n_s8(32);
            for(int h = 0; h < 2; h++){
                uint8x16_t ql0 = vld1q_u8(q4 + h*16);
                uint8x16_t ql1 = vld1q_u8(q4 + 32 + h*16);
                uint8x16_t qh0 = vld1q_u8(qh + h*16);

                uint8x16_t v0 = vorrq_u8(vandq_u8(ql0, m4),
                                          vshlq_n_u8(vandq_u8(qh0, m2), 4));

                uint8x16_t v1 = vorrq_u8(vandq_u8(ql1, m4),
                                          vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m2), 4));

                uint8x16_t v2 = vorrq_u8(vshrq_n_u8(ql0, 4),
                                          vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m2), 4));

                uint8x16_t v3 = vorrq_u8(vshrq_n_u8(ql1, 4),
                                          vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 6), m2), 4));
                vst1q_s8(p + h*16 +   0, vsubq_s8(vreinterpretq_s8_u8(v0), c32));
                vst1q_s8(p + h*16 +  32, vsubq_s8(vreinterpretq_s8_u8(v1), c32));
                vst1q_s8(p + h*16 +  64, vsubq_s8(vreinterpretq_s8_u8(v2), c32));
                vst1q_s8(p + h*16 +  96, vsubq_s8(vreinterpretq_s8_u8(v3), c32));
            }
            p += 128;
#else
            for(int l = 0; l < 32; l++){
                p[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                p[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                p[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                p[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            p += 128;
#endif
            q4 += 64; qh += 32;
        }
        p = aux8;
        sumf += fp16_to_fp32(w[i].d) * a[i].d * mt_q6k_acc(p, q8, w[i].scales, dp);
    }
    for(int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

float mt_vec_dot_q3_K_q8_K(const block_q3_K *w, const block_q8_K *a, int nb){
    static const uint32_t kmask1 = 0x03030303;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    int8_t  aux8[QK_K];
    int16_t aux16[8] __attribute__((unused));
    int32_t aux32[8];
    float sums[8];
    memset(sums, 0, sizeof(sums));
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){

        if(i + 2 < nb){
            __builtin_prefetch((const char*)&w[i+2], 0, 3);
            __builtin_prefetch((const char*)&w[i+2] + 64, 0, 3);
        }
        const uint8_t *q3 = w[i].qs;
        const uint8_t *hm = w[i].hmask;
        const int8_t  *q8 = a[i].qs;
        memset(aux32, 0, sizeof(aux32));
        int8_t *p = aux8;
        uint8_t m = 1;
        for(int j = 0; j < QK_K; j += 128){
#if MT_Q_NEON

            uint8x16_t mask3 = vdupq_n_u8(3);
            uint8x16_t vec4  = vdupq_n_u8(4);
            for(int round = 0; round < 4; round++){
                int8x16_t shv = vdupq_n_s8((int8_t)(-2*round));
                uint8x16_t mv16 = vdupq_n_u8(m);
                for(int half = 0; half < 2; half++){
                    uint8x16_t qv = vld1q_u8(q3 + half*16);
                    uint8x16_t hv = vld1q_u8(hm + half*16);
                    uint8x16_t lo = vandq_u8(vshlq_u8(qv, shv), mask3);
                    uint8x16_t bit = vandq_u8(hv, mv16);
                    uint8x16_t isz = vceqq_u8(bit, vdupq_n_u8(0));
                    uint8x16_t four = vandq_u8(isz, vec4);
                    vst1q_s8(p + round*32 + half*16,
                             vsubq_s8(vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(four)));
                }
                m <<= 1;
            }
#else
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q3[l] & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 2) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 4) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 6) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
#endif
            q3 += 32;
            if(MT_Q_NEON) p += 128;
        }
        p = aux8;

        uint32_t auxs[4];
        memcpy(auxs, w[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t *scales = (const int8_t*)auxs;

        mt_v4 acc = mt_v4zero();
        for(int j = 0; j < QK_K/16; j++){
            acc = mt_vmla(acc, mt_dotv16(p, q8), (int32_t)scales[j] - 32);
            q8 += 16; p += 16;
        }
        sumf += fp16_to_fp32(w[i].d) * a[i].d * (float)mt_vhsum(acc);
    }
    for(int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

float mt_vec_dot_q3_K_q8_K_neon(const block_q3_K *w, const block_q8_K *a, int nb){
    float sumf = 0.f;
    const uint8x16_t m3   = vdupq_n_u8(3);
    const uint8x16_t four = vdupq_n_u8(4);
    const uint8x16_t zero = vdupq_n_u8(0);

    for(int i = 0; i < nb; i++){
        if(i + 8 < nb){
            __builtin_prefetch((const char*)&w[i+8], 0, 1);
            __builtin_prefetch((const char*)&w[i+8] + 64, 0, 1);
        }
        const uint8_t *q3 = w[i].qs;
        const uint8_t *hm = w[i].hmask;
        const int8_t  *q8 = a[i].qs;

        uint32_t auxs[4];
        memcpy(auxs, w[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        auxs[3] = ((auxs[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        auxs[0] = (auxs[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        auxs[1] = (auxs[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t *sc = (const int8_t*)auxs;

        int32x4_t acc = vdupq_n_s32(0);

#define Q3K_G(SHIFT, MVAL, OFF, SC0, SC1, QOFF) do {                                      \
            uint8x16_t l0 = vandq_u8(vshlq_u8(vld1q_u8(q3 + (OFF)),                           \
                                              vdupq_n_s8((int8_t)-(SHIFT))), m3);             \
            uint8x16_t l1 = vandq_u8(vshlq_u8(vld1q_u8(q3 + (OFF) + 16),                      \
                                              vdupq_n_s8((int8_t)-(SHIFT))), m3);             \
            uint8x16_t h0 = vld1q_u8(hm);                                                     \
            uint8x16_t h1 = vld1q_u8(hm + 16);                                                \
            uint8x16_t mv = vdupq_n_u8(MVAL);                                                 \
            uint8x16_t f0 = vandq_u8(vceqq_u8(vandq_u8(h0, mv), zero), four);                 \
            uint8x16_t f1 = vandq_u8(vceqq_u8(vandq_u8(h1, mv), zero), four);                 \
            int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(l0), vreinterpretq_s8_u8(f0));        \
            int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(l1), vreinterpretq_s8_u8(f1));        \
            int8x16_t b0 = vld1q_s8(q8 + (QOFF));                                             \
            int8x16_t b1 = vld1q_s8(q8 + (QOFF) + 16);                                        \
            int16x8_t p0 = vaddq_s16(vmull_s8(vget_low_s8(v0),  vget_low_s8(b0)),             \
                                     vmull_s8(vget_high_s8(v0), vget_high_s8(b0)));           \
            int16x8_t p1 = vaddq_s16(vmull_s8(vget_low_s8(v1),  vget_low_s8(b1)),             \
                                     vmull_s8(vget_high_s8(v1), vget_high_s8(b1)));           \
            acc = vmlaq_n_s32(acc, vpaddlq_s16(p0), (int32_t)sc[(SC0)] - 32);                 \
            acc = vmlaq_n_s32(acc, vpaddlq_s16(p1), (int32_t)sc[(SC1)] - 32);                 \
        } while(0)

        Q3K_G(0,   1,   0,  0,  1,   0);
        Q3K_G(2,   2,   0,  2,  3,  32);
        Q3K_G(4,   4,   0,  4,  5,  64);
        Q3K_G(6,   8,   0,  6,  7,  96);
        Q3K_G(0,  16,  32,  8,  9, 128);
        Q3K_G(2,  32,  32, 10, 11, 160);
        Q3K_G(4,  64,  32, 12, 13, 192);
        Q3K_G(6, 128,  32, 14, 15, 224);
#undef Q3K_G

        sumf += fp16_to_fp32(w[i].d) * a[i].d * (float)vaddvq_s32(acc);
    }
    return sumf;
}

void mt_vec_dot_q3_K_q8_K_2row_neon(const block_q3_K *w0, const block_q3_K *w1,
                                    const block_q8_K *a, int nb, float *o0, float *o1){
    float s0 = 0.f, s1 = 0.f;
    const uint8x16_t m3   = vdupq_n_u8(3);
    const uint8x16_t four = vdupq_n_u8(4);
    const uint8x16_t zero = vdupq_n_u8(0);

    for(int i = 0; i < nb; i++){
        if(i + 8 < nb){
            __builtin_prefetch((const char*)&w0[i+8], 0, 1);
            __builtin_prefetch((const char*)&w0[i+8] + 64, 0, 1);
            __builtin_prefetch((const char*)&w1[i+8], 0, 1);
            __builtin_prefetch((const char*)&w1[i+8] + 64, 0, 1);
        }
        uint32_t auxs0[4], auxs1[4];
        memcpy(auxs0, w0[i].scales, 12);
        memcpy(auxs1, w1[i].scales, 12);
        uint32_t tmp0 = auxs0[2], tmp1 = auxs1[2];
        auxs0[2] = ((auxs0[0] >> 4) & 0x0f0f0f0fu) | (((tmp0 >> 4) & 0x03030303u) << 4);
        auxs0[3] = ((auxs0[1] >> 4) & 0x0f0f0f0fu) | (((tmp0 >> 6) & 0x03030303u) << 4);
        auxs0[0] = (auxs0[0] & 0x0f0f0f0fu) | (((tmp0 >> 0) & 0x03030303u) << 4);
        auxs0[1] = (auxs0[1] & 0x0f0f0f0fu) | (((tmp0 >> 2) & 0x03030303u) << 4);
        auxs1[2] = ((auxs1[0] >> 4) & 0x0f0f0f0fu) | (((tmp1 >> 4) & 0x03030303u) << 4);
        auxs1[3] = ((auxs1[1] >> 4) & 0x0f0f0f0fu) | (((tmp1 >> 6) & 0x03030303u) << 4);
        auxs1[0] = (auxs1[0] & 0x0f0f0f0fu) | (((tmp1 >> 0) & 0x03030303u) << 4);
        auxs1[1] = (auxs1[1] & 0x0f0f0f0fu) | (((tmp1 >> 2) & 0x03030303u) << 4);
        const int8_t *sc0 = (const int8_t*)auxs0;
        const int8_t *sc1 = (const int8_t*)auxs1;

        int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
        uint8_t m = 1;
        const uint8_t *b0q = w0[i].qs, *b1q = w1[i].qs;
        const uint8_t *hm0 = w0[i].hmask, *hm1 = w1[i].hmask;
        const int8_t  *q8 = a[i].qs;
        for(int r = 0; r < 8; r++){
            int shift = 2 * (r & 3);

            int8x16_t x0 = vld1q_s8(q8);
            int8x16_t x1 = vld1q_s8(q8 + 16);
            uint8x16_t mv = vdupq_n_u8(m);

            uint8x16_t a0l = vandq_u8(vshlq_u8(vld1q_u8(b0q),      vdupq_n_s8((int8_t)-shift)), m3);
            uint8x16_t a0h = vandq_u8(vshlq_u8(vld1q_u8(b0q + 16), vdupq_n_s8((int8_t)-shift)), m3);
            uint8x16_t f00 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm0),     mv), zero), four);
            uint8x16_t f01 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm0 + 16), mv), zero), four);
            int8x16_t v00 = vsubq_s8(vreinterpretq_s8_u8(a0l), vreinterpretq_s8_u8(f00));
            int8x16_t v01 = vsubq_s8(vreinterpretq_s8_u8(a0h), vreinterpretq_s8_u8(f01));
            int16x8_t p00 = vaddq_s16(vmull_s8(vget_low_s8(v00),  vget_low_s8(x0)),
                                      vmull_s8(vget_high_s8(v00), vget_high_s8(x0)));
            int16x8_t p01 = vaddq_s16(vmull_s8(vget_low_s8(v01),  vget_low_s8(x1)),
                                      vmull_s8(vget_high_s8(v01), vget_high_s8(x1)));
            acc0 = vmlaq_n_s32(acc0, vpaddlq_s16(p00), (int32_t)sc0[2*r]     - 32);
            acc0 = vmlaq_n_s32(acc0, vpaddlq_s16(p01), (int32_t)sc0[2*r + 1] - 32);

            uint8x16_t a1l = vandq_u8(vshlq_u8(vld1q_u8(b1q),      vdupq_n_s8((int8_t)-shift)), m3);
            uint8x16_t a1h = vandq_u8(vshlq_u8(vld1q_u8(b1q + 16), vdupq_n_s8((int8_t)-shift)), m3);
            uint8x16_t f10 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm1),     mv), zero), four);
            uint8x16_t f11 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm1 + 16), mv), zero), four);
            int8x16_t v10 = vsubq_s8(vreinterpretq_s8_u8(a1l), vreinterpretq_s8_u8(f10));
            int8x16_t v11 = vsubq_s8(vreinterpretq_s8_u8(a1h), vreinterpretq_s8_u8(f11));
            int16x8_t p10 = vaddq_s16(vmull_s8(vget_low_s8(v10),  vget_low_s8(x0)),
                                      vmull_s8(vget_high_s8(v10), vget_high_s8(x0)));
            int16x8_t p11 = vaddq_s16(vmull_s8(vget_low_s8(v11),  vget_low_s8(x1)),
                                      vmull_s8(vget_high_s8(v11), vget_high_s8(x1)));
            acc1 = vmlaq_n_s32(acc1, vpaddlq_s16(p10), (int32_t)sc1[2*r]     - 32);
            acc1 = vmlaq_n_s32(acc1, vpaddlq_s16(p11), (int32_t)sc1[2*r + 1] - 32);

            if(r == 3){ b0q += 32; b1q += 32; }
            m <<= 1;
            q8 += 32;
        }
        s0 += fp16_to_fp32(w0[i].d) * a[i].d * (float)vaddvq_s32(acc0);
        s1 += fp16_to_fp32(w1[i].d) * a[i].d * (float)vaddvq_s32(acc1);
    }
    *o0 = s0; *o1 = s1;
}

typedef struct { int32x4_t lo, hi; } q3k_dot2;
static inline q3k_dot2 q3k_row16(const uint8_t *qs, const uint8_t *hm,
                                 int shift, uint8_t m, int8x16_t x0, int8x16_t x1){
    const uint8x16_t m3   = vdupq_n_u8(3);
    const uint8x16_t four = vdupq_n_u8(4);
    const uint8x16_t zero = vdupq_n_u8(0);
    uint8x16_t l0 = vandq_u8(vshlq_u8(vld1q_u8(qs),      vdupq_n_s8((int8_t)-shift)), m3);
    uint8x16_t l1 = vandq_u8(vshlq_u8(vld1q_u8(qs + 16), vdupq_n_s8((int8_t)-shift)), m3);
    uint8x16_t mv = vdupq_n_u8(m);
    uint8x16_t f0 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm),      mv), zero), four);
    uint8x16_t f1 = vandq_u8(vceqq_u8(vandq_u8(vld1q_u8(hm + 16), mv), zero), four);
    int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(l0), vreinterpretq_s8_u8(f0));
    int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(l1), vreinterpretq_s8_u8(f1));
    int16x8_t p0 = vaddq_s16(vmull_s8(vget_low_s8(v0),  vget_low_s8(x0)),
                             vmull_s8(vget_high_s8(v0), vget_high_s8(x0)));
    int16x8_t p1 = vaddq_s16(vmull_s8(vget_low_s8(v1),  vget_low_s8(x1)),
                             vmull_s8(vget_high_s8(v1), vget_high_s8(x1)));
    q3k_dot2 d; d.lo = vpaddlq_s16(p0); d.hi = vpaddlq_s16(p1);
    return d;
}

void mt_vec_dot_q3_K_q8_K_4row_neon(const block_q3_K *w0, const block_q3_K *w1,
                                    const block_q3_K *w2, const block_q3_K *w3,
                                    const block_q8_K *a, int nb,
                                    float *o0, float *o1, float *o2, float *o3){
    const block_q3_K *wp[4] = { w0, w1, w2, w3 };
    float s[4] = {0,0,0,0};
    for(int i = 0; i < nb; i++){
        if(i + 8 < nb){
            for(int q = 0; q < 4; q++){
                __builtin_prefetch((const char*)&wp[q][i+8], 0, 1);
                __builtin_prefetch((const char*)&wp[q][i+8] + 64, 0, 1);
            }
        }
        const int8_t *sc[4];
        uint32_t ax[4][4];
        for(int q = 0; q < 4; q++){
            memcpy(ax[q], wp[q][i].scales, 12);
            uint32_t tmp = ax[q][2];
            ax[q][2] = ((ax[q][0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            ax[q][3] = ((ax[q][1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            ax[q][0] = (ax[q][0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            ax[q][1] = (ax[q][1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            sc[q] = (const int8_t*)ax[q];
        }
        int32x4_t acc[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        const int8_t *q8 = a[i].qs;
        uint8_t m = 1;
        for(int r = 0; r < 8; r++){
            int shift = 2 * (r & 3);
            int off = (r >= 4) ? 32 : 0;
            int8x16_t x0 = vld1q_s8(q8);
            int8x16_t x1 = vld1q_s8(q8 + 16);
            for(int q = 0; q < 4; q++){
                q3k_dot2 d = q3k_row16(wp[q][i].qs + off, wp[q][i].hmask, shift, m, x0, x1);
                acc[q] = vmlaq_n_s32(acc[q], d.lo, (int32_t)sc[q][2*r]     - 32);
                acc[q] = vmlaq_n_s32(acc[q], d.hi, (int32_t)sc[q][2*r + 1] - 32);
            }
            m <<= 1;
            q8 += 32;
        }
        for(int q = 0; q < 4; q++)
            s[q] += fp16_to_fp32(wp[q][i].d) * a[i].d * (float)vaddvq_s32(acc[q]);
    }
    *o0 = s[0]; *o1 = s[1]; *o2 = s[2]; *o3 = s[3];
}
#endif

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

void mt_vec_dot_q3_K_q8_K_multi_ilp(const block_q3_K *w, const block_q8_K *const *av,
                                    int nq, int nb, float *sumf){
    static const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    int8_t aux8[QK_K];
    int8_t scales_i8[16];
    for(int q = 0; q < nq; q++) sumf[q] = 0.f;

    for(int i = 0; i < nb; i++){
        if(i + 8 < nb){
            __builtin_prefetch((const char*)&w[i+8], 0, 1);
            __builtin_prefetch((const char*)&w[i+8] + 64, 0, 1);
        }
        const uint8_t *q3 = w[i].qs;
        const uint8_t *hm = w[i].hmask;
        int8_t *p = aux8;
        uint8_t m = 1;
        for(int j = 0; j < QK_K; j += 128){
            uint8x16_t mask3 = vdupq_n_u8(3);
            uint8x16_t vec4  = vdupq_n_u8(4);
            for(int round = 0; round < 4; round++){
                int8x16_t shv = vdupq_n_s8((int8_t)(-2*round));
                uint8x16_t mv16 = vdupq_n_u8(m);
                for(int half = 0; half < 2; half++){
                    uint8x16_t qv = vld1q_u8(q3 + half*16);
                    uint8x16_t hv = vld1q_u8(hm + half*16);
                    uint8x16_t lo = vandq_u8(vshlq_u8(qv, shv), mask3);
                    uint8x16_t bit = vandq_u8(hv, mv16);
                    uint8x16_t isz = vceqq_u8(bit, vdupq_n_u8(0));
                    uint8x16_t four = vandq_u8(isz, vec4);
                    vst1q_s8(p + round*32 + half*16,
                             vsubq_s8(vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(four)));
                }
                m <<= 1;
            }
            q3 += 32;
            p += 128;
        }
        p = aux8;

        uint32_t auxs[4];
        memcpy(auxs, w[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        memcpy(scales_i8, auxs, 16);
        const float dw = fp16_to_fp32(w[i].d);

        int q = 0;
        for(; q + 1 < nq; q += 2){
            const int8_t *q8a = av[q][i].qs,   *q8b = av[q+1][i].qs;
            const int8_t *pp  = p;
            int32x4_t acc_a = vdupq_n_s32(0), acc_b = vdupq_n_s32(0);
            for(int j = 0; j < QK_K/16; j++){
                int32x4_t da = mt_dotv16(pp, q8a);
                int32x4_t db = mt_dotv16(pp, q8b);
                int32_t sv = (int32_t)scales_i8[j] - 32;
                acc_a = vmlaq_n_s32(acc_a, da, sv);
                acc_b = vmlaq_n_s32(acc_b, db, sv);
                q8a += 16; q8b += 16; pp += 16;
            }
            sumf[q]   += dw * av[q][i].d   * (float)vaddvq_s32(acc_a);
            sumf[q+1] += dw * av[q+1][i].d * (float)vaddvq_s32(acc_b);
        }
        if(q < nq){
            const int8_t *q8 = av[q][i].qs;
            const int8_t *pp = p;
            int32x4_t acc = vdupq_n_s32(0);
            for(int j = 0; j < QK_K/16; j++){
                acc = vmlaq_n_s32(acc, mt_dotv16(pp, q8), (int32_t)scales_i8[j] - 32);
                q8 += 16; pp += 16;
            }
            sumf[q] += dw * av[q][i].d * (float)vaddvq_s32(acc);
        }
    }
}
#endif

void mt_vec_dot_q3_K_q8_K_multi(const block_q3_K *w, const block_q8_K *const *av,
                                int nq, int nb, float *sumf){
    static const uint32_t kmask1 = 0x03030303;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    int8_t  aux8[QK_K] = {0};   /* fully written below; zeroed to keep -Wmaybe-uninitialized quiet */
    int8_t  scales_i8[16];
    for(int q = 0; q < nq; q++) sumf[q] = 0.f;
    for(int i = 0; i < nb; i++){
        if(i + 2 < nb){
            __builtin_prefetch((const char*)&w[i+2], 0, 3);
            __builtin_prefetch((const char*)&w[i+2] + 64, 0, 3);
        }
        const uint8_t *q3 = w[i].qs;
        const uint8_t *hm = w[i].hmask;
        int8_t *p = aux8;
        uint8_t m = 1;
        for(int j = 0; j < QK_K; j += 128){
#if MT_Q_NEON
            uint8x16_t mask3 = vdupq_n_u8(3);
            uint8x16_t vec4  = vdupq_n_u8(4);
            for(int round = 0; round < 4; round++){
                int8x16_t shv = vdupq_n_s8((int8_t)(-2*round));
                uint8x16_t mv16 = vdupq_n_u8(m);
                for(int half = 0; half < 2; half++){
                    uint8x16_t qv = vld1q_u8(q3 + half*16);
                    uint8x16_t hv = vld1q_u8(hm + half*16);
                    uint8x16_t lo = vandq_u8(vshlq_u8(qv, shv), mask3);
                    uint8x16_t bit = vandq_u8(hv, mv16);
                    uint8x16_t isz = vceqq_u8(bit, vdupq_n_u8(0));
                    uint8x16_t four = vandq_u8(isz, vec4);
                    vst1q_s8(p + round*32 + half*16,
                             vsubq_s8(vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(four)));
                }
                m <<= 1;
            }
#else
            for(int l = 0; l < 32; l++) p[l] = (int8_t)(q3[l] & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 2) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 4) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for(int l = 0; l < 32; l++) p[l] = (int8_t)((q3[l] >> 6) & 3);
            for(int l = 0; l < 32; l++) p[l] -= (hm[l] & m ? 0 : 4);
#endif
            q3 += 32;
            if(MT_Q_NEON) p += 128;
        }
        p = aux8;

        uint32_t auxs[4];
        memcpy(auxs, w[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        memcpy(scales_i8, auxs, 16);

        const float dw = fp16_to_fp32(w[i].d);
        for(int q = 0; q < nq; q++){
            const int8_t *q8 = av[q][i].qs;
            const int8_t *pp = p;
            mt_v4 acc = mt_v4zero();
            for(int j = 0; j < QK_K/16; j++){
                acc = mt_vmla(acc, mt_dotv16(pp, q8), (int32_t)scales_i8[j] - 32);
                q8 += 16; pp += 16;
            }
            sumf[q] += dw * av[q][i].d * (float)mt_vhsum(acc);
        }
    }
}

float mt_vec_dot_q2_K_q8_K(const block_q2_K *w, const block_q8_K *a, int nb){
    float sumf = 0.f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q2 = w[i].qs;
        const int8_t  *q8 = a[i].qs;
        const uint8_t *sc = w[i].scales;

        int summs = 0;
        for(int j = 0; j < 16; j++) summs += a[i].bsums[j] * (sc[j] >> 4);

        const float dall = a[i].d * fp16_to_fp32(w[i].d);
        const float dmin = a[i].d * fp16_to_fp32(w[i].dmin);

        int isum = 0, is = 0;
        for(int k = 0; k < QK_K/128; k++){
            int shift = 0;
            for(int j = 0; j < 4; j++){
                int dq = sc[is++] & 0xF;
                int isuml = 0;
                for(int l = 0; l < 16; l++) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += dq * isuml;
                dq = sc[is++] & 0xF;
                isuml = 0;
                for(int l = 16; l < 32; l++) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += dq * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    return sumf;
}

float mt_vec_dot_q8_K_q8_K(const block_q8_K *w, const block_q8_K *a, int nb){
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        int sumi = 0;
        for(int j = 0; j < QK_K; j++) sumi += w[i].qs[j] * a[i].qs[j];
        sumf += w[i].d * a[i].d * (float)sumi;
    }
    return sumf;
}

float mt_vec_dot_q4_0_q8_0(const block_q4_0 *w, const block_q8_0 *a, int nb){
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        int sumi = 0;
        for(int j = 0; j < 16; j++){
            int w0 = (w[i].qs[j] & 0xF) - 8;
            int w1 = (w[i].qs[j] >> 4)  - 8;
            sumi += w0 * a[i].qs[j] + w1 * a[i].qs[j+16];
        }
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

#if MT_Q_NEON

static inline void mt_q4_block_acc(int8x16_t wlo, int8x16_t whi,
                                   int8x16_t a0, int8x16_t a1,
                                   int32x4_t *acc){
    *acc = vpadalq_s16(*acc, vmull_s8(vget_low_s8(wlo),  vget_low_s8(a0)));
    *acc = vpadalq_s16(*acc, vmull_high_s8(wlo, a0));
    *acc = vpadalq_s16(*acc, vmull_s8(vget_low_s8(whi),  vget_low_s8(a1)));
    *acc = vpadalq_s16(*acc, vmull_high_s8(whi, a1));
}

float mt_vec_dot_q4_0_q8_0_neon(const block_q4_0 *w, const block_q8_0 *a, int nb){
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t  s8 = vdupq_n_s8(8);
    float sumf = 0.0f;
    int i = 0;
    for(; i + 4 <= nb; i += 4){
        uint8x16_t q0 = vld1q_u8(w[i+0].qs), q1 = vld1q_u8(w[i+1].qs);
        uint8x16_t q2 = vld1q_u8(w[i+2].qs), q3 = vld1q_u8(w[i+3].qs);
        int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4)), s8);
        int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4)), s8);
        int8x16_t l2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4)), s8);
        int8x16_t l3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4)), s8);
        int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8);
        int8x16_t h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8);
        int8x16_t h2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8);
        int8x16_t h3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8);
        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
        int32x4_t c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
        mt_q4_block_acc(l0, h0, vld1q_s8(a[i+0].qs), vld1q_s8(a[i+0].qs+16), &c0);
        mt_q4_block_acc(l1, h1, vld1q_s8(a[i+1].qs), vld1q_s8(a[i+1].qs+16), &c1);
        mt_q4_block_acc(l2, h2, vld1q_s8(a[i+2].qs), vld1q_s8(a[i+2].qs+16), &c2);
        mt_q4_block_acc(l3, h3, vld1q_s8(a[i+3].qs), vld1q_s8(a[i+3].qs+16), &c3);
        sumf += fp16_to_fp32(w[i+0].d)*fp16_to_fp32(a[i+0].d)*(float)vaddvq_s32(c0);
        sumf += fp16_to_fp32(w[i+1].d)*fp16_to_fp32(a[i+1].d)*(float)vaddvq_s32(c1);
        sumf += fp16_to_fp32(w[i+2].d)*fp16_to_fp32(a[i+2].d)*(float)vaddvq_s32(c2);
        sumf += fp16_to_fp32(w[i+3].d)*fp16_to_fp32(a[i+3].d)*(float)vaddvq_s32(c3);
    }
    for(; i < nb; i++){
        uint8x16_t qs = vld1q_u8(w[i].qs);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, m4)), s8);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), s8);
        int32x4_t acc = vdupq_n_s32(0);
        mt_q4_block_acc(wlo, whi, vld1q_s8(a[i].qs), vld1q_s8(a[i].qs+16), &acc);
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)vaddvq_s32(acc);
    }
    return sumf;
}
#endif

float mt_vec_dot_q4_0_q8_0_packed(const uint8_t *qs, const uint16_t *d,
                                  const block_q8_0 *a, int nb){
#if MT_Q_NEON
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t  s8 = vdupq_n_s8(8);
    float sumf = 0.0f;
    int i = 0;
    for(; i + 1 < nb; i += 2){
        uint8x16_t q0 = vld1q_u8(qs + (size_t)(i+0) * 16);
        uint8x16_t q1 = vld1q_u8(qs + (size_t)(i+1) * 16);
        int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4)), s8);
        int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4)), s8);
        int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8);
        int8x16_t h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8);
        int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
        int8x16_t a00 = vld1q_s8(a[i+0].qs), a01 = vld1q_s8(a[i+0].qs+16);
        int8x16_t a10 = vld1q_s8(a[i+1].qs), a11 = vld1q_s8(a[i+1].qs+16);
        c0 = vpadalq_s16(c0, vmull_s8(vget_low_s8(l0),  vget_low_s8(a00)));
        c0 = vpadalq_s16(c0, vmull_high_s8(l0, a00));
        c0 = vpadalq_s16(c0, vmull_s8(vget_low_s8(h0),  vget_low_s8(a01)));
        c0 = vpadalq_s16(c0, vmull_high_s8(h0, a01));
        c1 = vpadalq_s16(c1, vmull_s8(vget_low_s8(l1),  vget_low_s8(a10)));
        c1 = vpadalq_s16(c1, vmull_high_s8(l1, a10));
        c1 = vpadalq_s16(c1, vmull_s8(vget_low_s8(h1),  vget_low_s8(a11)));
        c1 = vpadalq_s16(c1, vmull_high_s8(h1, a11));
        sumf += fp16_to_fp32(d[i+0]) * fp16_to_fp32(a[i+0].d) * (float)vaddvq_s32(c0);
        sumf += fp16_to_fp32(d[i+1]) * fp16_to_fp32(a[i+1].d) * (float)vaddvq_s32(c1);
    }
    for(; i < nb; i++){
        uint8x16_t q = vld1q_u8(qs + (size_t)i * 16);
        int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), s8);
        int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8);
        int8x16_t a0 = vld1q_s8(a[i].qs);
        int8x16_t a1 = vld1q_s8(a[i].qs + 16);
        int32x4_t acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wlo),  vget_low_s8(a0)));
        acc = vpadalq_s16(acc, vmull_high_s8(wlo, a0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(whi),  vget_low_s8(a1)));
        acc = vpadalq_s16(acc, vmull_high_s8(whi, a1));
        sumf += fp16_to_fp32(d[i]) * fp16_to_fp32(a[i].d) * (float)vaddvq_s32(acc);
    }
    return sumf;
#else
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        const uint8_t *q = qs + (size_t)i * 16;
        int sumi = 0;
        for(int j = 0; j < 16; j++){
            int w0 = (q[j] & 0xF) - 8;
            int w1 = (q[j] >> 4) - 8;
            sumi += w0 * a[i].qs[j] + w1 * a[i].qs[j+16];
        }
        sumf += fp16_to_fp32(d[i]) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
#endif
}

float mt_vec_dot_q5_0_q8_0(const block_q5_0 *w, const block_q8_0 *a, int nb){
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        uint32_t qh; memcpy(&qh, w[i].qh, 4);
        int sumi = 0;
        for(int j = 0; j < 16; j++){
            int xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            int xh_1 = ((qh >> (j + 12))     ) & 0x10;
            int w0 = ((w[i].qs[j] & 0xF) | xh_0) - 16;
            int w1 = ((w[i].qs[j] >> 4)  | xh_1) - 16;
            sumi += w0 * a[i].qs[j] + w1 * a[i].qs[j+16];
        }
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

#if MT_Q_NEON

float mt_vec_dot_q5_0_q8_0_neon(const block_q5_0 *w, const block_q8_0 *a, int nb){
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const int8_t  sh_lo[16] = {0,-1,-2,-3,-4,-5,-6,-7, 0,-1,-2,-3,-4,-5,-6,-7};
    const uint8x16_t idxl = vld1q_u8(idx_lo);
    const uint8x16_t idxh = vld1q_u8(idx_hi);
    const int8x16_t  sh   = vld1q_s8(sh_lo);
    const uint8x16_t one  = vdupq_n_u8(1);
    const int8x16_t  sub16= vdupq_n_s8(16);
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        const uint8x16_t qh = vld1q_u8(w[i].qh);
        const uint8x16_t qs = vld1q_u8(w[i].qs);

        uint8x16_t qlo = vandq_u8(qs, vdupq_n_u8(0x0F));
        uint8x16_t qhi = vshrq_n_u8(qs, 4);

        uint8x16_t b_lo = vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one);
        uint8x16_t b_hi = vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one);
        b_lo = vshlq_n_u8(b_lo, 4);
        b_hi = vshlq_n_u8(b_hi, 4);

        int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(qlo, b_lo)), sub16);
        int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(qhi, b_hi)), sub16);
        int8x16_t a_lo = vld1q_s8(a[i].qs);
        int8x16_t a_hi = vld1q_s8(a[i].qs + 16);

        int32x4_t acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo),  vget_low_s8(a_lo)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi),  vget_low_s8(a_hi)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));

        int sumi = vaddvq_s32(acc);
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

float mt_vec_dot_q8_0_q8_0_neon(const block_q8_0 *w, const block_q8_0 *a, int nb){
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        const int8x16_t w_lo = vld1q_s8(w[i].qs);
        const int8x16_t w_hi = vld1q_s8(w[i].qs + 16);
        const int8x16_t a_lo = vld1q_s8(a[i].qs);
        const int8x16_t a_hi = vld1q_s8(a[i].qs + 16);
        int32x4_t acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo),  vget_low_s8(a_lo)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi),  vget_low_s8(a_hi)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)vaddvq_s32(acc);
    }
    return sumf;
}
#endif

float mt_vec_dot_q8_0_q8_0(const block_q8_0 *w, const block_q8_0 *a, int nb){
    float sumf = 0.0f;
    for(int i = 0; i < nb; i++){
        int sumi = 0;
        for(int j = 0; j < QK8_0; j++) sumi += w[i].qs[j] * a[i].qs[j];
        sumf += fp16_to_fp32(w[i].d) * fp16_to_fp32(a[i].d) * (float)sumi;
    }
    return sumf;
}

void dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k){
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float d  = fp16_to_fp32(x[i].d);
        const float mn = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            int k0 = is+0, k1 = is+1;
            if(k0 < 4){ sc0 = x[i].scales[k0] & 63; m0 = x[i].scales[k0+4] & 63; }
            else { sc0 = (x[i].scales[k0+4] & 0xF) | ((x[i].scales[k0-4] >> 6) << 4);
                   m0  = (x[i].scales[k0+4] >> 4)  | ((x[i].scales[k0]   >> 6) << 4); }
            if(k1 < 4){ sc1 = x[i].scales[k1] & 63; m1 = x[i].scales[k1+4] & 63; }
            else { sc1 = (x[i].scales[k1+4] & 0xF) | ((x[i].scales[k1-4] >> 6) << 4);
                   m1  = (x[i].scales[k1+4] >> 4)  | ((x[i].scales[k1]   >> 6) << 4); }
            const float d1 = d * sc0, mm1 = mn * m0;
            const float d2 = d * sc1, mm2 = mn * m1;
            for (int l = 0; l < 32; ++l)
                *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
            for (int l = 0; l < 32; ++l)
                *y++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mm2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

#if MT_Q_NEON

#if defined(__ARM_FEATURE_DOTPROD)
#define MT_MM_MAC(acc, w, a)  vdotq_s32(acc, w, a)
#define MT_MM_MAC_RESET()     vdupq_n_s32(0)
#else
#define MT_MM_MAC(acc, w, a)  vpadalq_s16(acc, vmull_s8(w, a))
#define MT_MM_MAC_RESET()     vdupq_n_s32(0)
#endif

#if defined(__ARM_FEATURE_DOTPROD)
#define MT_MM_LANES(acc, wv, av) acc = MT_MM_MAC(acc, wv, av)
#else
#define MT_MM_LANES(acc, wv, av) \
    acc = MT_MM_MAC(acc, vget_low_s8(wv),  vget_low_s8(av));  \
    acc = MT_MM_MAC(acc, vget_high_s8(wv), vget_high_s8(av))
#endif

#define MT_MM5_NEON_DEF(N)                                                      \
static void mt_mm_q5_neon_##N(const block_q5_0 *w,                               \
        const block_q8_0 *const *av, const float *asc, int nb, float *out){       \
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};         \
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};         \
    static const int8_t  sh_lo[16] = {0,-1,-2,-3,-4,-5,-6,-7, 0,-1,-2,-3,-4,-5,-6,-7}; \
    const uint8x16_t idxl = vld1q_u8(idx_lo);                                     \
    const uint8x16_t idxh = vld1q_u8(idx_hi);                                     \
    const int8x16_t  sh   = vld1q_s8(sh_lo);                                      \
    const uint8x16_t one  = vdupq_n_u8(1);                                        \
    const int8x16_t  sub16= vdupq_n_s8(16);                                       \
    int32x4_t  ai[N]; float32x4_t af[N];                                          \
    for(int k = 0; k < N; k++){ ai[k] = vdupq_n_s32(0); af[k] = vdupq_n_f32(0); } \
    for(int i = 0; i < nb; i++){                                                  \
        const uint8x16_t qh = vld1q_u8(w[i].qh);                                  \
        const uint8x16_t qs = vld1q_u8(w[i].qs);                                  \
        uint8x16_t qlo = vandq_u8(qs, vdupq_n_u8(0x0F));                          \
        uint8x16_t qhi = vshrq_n_u8(qs, 4);                                       \
        uint8x16_t b_lo = vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one);       \
        uint8x16_t b_hi = vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one);       \
        b_lo = vshlq_n_u8(b_lo, 4); b_hi = vshlq_n_u8(b_hi, 4);                   \
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(qlo, b_lo)), sub16); \
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(qhi, b_hi)), sub16); \
        const float wd = fp16_to_fp32(w[i].d);                                    \
        for(int k = 0; k < N; k++){                                              \
            const int8x16_t a_lo = vld1q_s8(av[k][i].qs);                         \
            const int8x16_t a_hi = vld1q_s8(av[k][i].qs + 16);                    \
            ai[k] = vdupq_n_s32(0);                                               \
            MT_MM_LANES(ai[k], w_lo, a_lo);                                       \
            MT_MM_LANES(ai[k], w_hi, a_hi);                                       \
            af[k] = vfmaq_n_f32(af[k], vcvtq_f32_s32(ai[k]), wd * asc[(size_t)k * nb + i]); \
        }                                                                        \
    }                                                                            \
    for(int k = 0; k < N; k++) out[k] = vaddvq_f32(af[k]);                        \
}

#define MT_MM8_NEON_DEF(N)                                                      \
static void mt_mm_q8_neon_##N(const block_q8_0 *w,                               \
        const block_q8_0 *const *av, const float *asc, int nb, float *out){       \
    int32x4_t  ai[N]; float32x4_t af[N];                                          \
    for(int k = 0; k < N; k++){ ai[k] = vdupq_n_s32(0); af[k] = vdupq_n_f32(0); } \
    for(int i = 0; i < nb; i++){                                                  \
        const int8x16_t w_lo = vld1q_s8(w[i].qs);                                 \
        const int8x16_t w_hi = vld1q_s8(w[i].qs + 16);                            \
        const float wd = fp16_to_fp32(w[i].d);                                    \
        for(int k = 0; k < N; k++){                                              \
            const int8x16_t a_lo = vld1q_s8(av[k][i].qs);                         \
            const int8x16_t a_hi = vld1q_s8(av[k][i].qs + 16);                    \
            ai[k] = vdupq_n_s32(0);                                              \
            MT_MM_LANES(ai[k], w_lo, a_lo);                                       \
            MT_MM_LANES(ai[k], w_hi, a_hi);                                       \
            af[k] = vfmaq_n_f32(af[k], vcvtq_f32_s32(ai[k]), wd * asc[(size_t)k * nb + i]); \
        }                                                                        \
    }                                                                            \
    for(int k = 0; k < N; k++) out[k] = vaddvq_f32(af[k]);                        \
}

MT_MM5_NEON_DEF(2) MT_MM5_NEON_DEF(4)
MT_MM8_NEON_DEF(2) MT_MM8_NEON_DEF(4)

int mt_mm_multi_row(unsigned type, const void *wrow,
                    const block_q8_0 *const *av, const float *asc,
                    int nq, int nblk, float *out){
    if(nq < 2 || nq > 4 || nblk <= 0) return 0;
    if(type == MT_GGML_TYPE_Q5_0){
        const block_q5_0 *w = (const block_q5_0 *)wrow;
        if(nq == 4){ mt_mm_q5_neon_4(w, av, asc, nblk, out); return 1; }
        mt_mm_q5_neon_2(w, av, asc, nblk, out); return 1;
    }
    if(type == MT_GGML_TYPE_Q8_0){
        const block_q8_0 *w = (const block_q8_0 *)wrow;
        if(nq == 4){ mt_mm_q8_neon_4(w, av, asc, nblk, out); return 1; }
        mt_mm_q8_neon_2(w, av, asc, nblk, out); return 1;
    }
    (void)out;
    return 0;
}

#elif !defined(__x86_64__) && !defined(__i386__)
int mt_mm_multi_row(unsigned type, const void *wrow,
                    const block_q8_0 *const *av, const float *asc,
                    int nq, int nblk, float *out){
    (void)type; (void)wrow; (void)av; (void)asc; (void)nq; (void)nblk; (void)out;
    return 0;
}
#endif

void mt_repack_q5_0_row(const void *src, int8_t *dst_qs, uint16_t *dst_d, int nblk){
    const block_q5_0 *w = (const block_q5_0*)src;
    for(int i = 0; i < nblk; i++){
        const uint8_t *qh = w[i].qh;
        const uint8_t *qs = w[i].qs;
        dst_d[i] = w[i].d;

        for(int j = 0; j < 32; j++){
            int lo = (j < 16) ? (qs[j] & 0x0F) : (qs[j-16] >> 4);
            int hi = (qh[j >> 3] >> (j & 7)) & 1;
            dst_qs[i*32 + j] = (int8_t)((lo | (hi << 4)) - 16);
        }
    }
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

float mt_dot_q5r_q8_0(const int8_t *w, const uint16_t *dw,
                      const block_q8_0 *a, const float *ad, int nb){
    float32x4_t facc = vdupq_n_f32(0.0f);
    int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for(; i + 1 < nb; i += 2){
        int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
        s0 = vdotq_s32(s0, vld1q_s8(w),      vld1q_s8(a[i].qs));
        s0 = vdotq_s32(s0, vld1q_s8(w + 16), vld1q_s8(a[i].qs + 16));
        s1 = vdotq_s32(s1, vld1q_s8(w + 32), vld1q_s8(a[i+1].qs));
        s1 = vdotq_s32(s1, vld1q_s8(w + 48), vld1q_s8(a[i+1].qs + 16));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s0), ad[i]     * fp16_to_fp32(dw[i]));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s1), ad[i + 1] * fp16_to_fp32(dw[i + 1]));
        w += 64;
    }
    for(; i < nb; i++){
        int32x4_t s0 = vdupq_n_s32(0);
        s0 = vdotq_s32(s0, vld1q_s8(w),      vld1q_s8(a[i].qs));
        s0 = vdotq_s32(s0, vld1q_s8(w + 16), vld1q_s8(a[i].qs + 16));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s0), ad[i] * fp16_to_fp32(dw[i]));
        w += 32;
    }
#else
    for(; i + 1 < nb; i += 2){
        int8x16_t w0 = vld1q_s8(w),      w1 = vld1q_s8(w + 16);
        int8x16_t w2 = vld1q_s8(w + 32), w3 = vld1q_s8(w + 48);
        int8x16_t a0 = vld1q_s8(a[i].qs),   a1 = vld1q_s8(a[i].qs + 16);
        int8x16_t b0 = vld1q_s8(a[i+1].qs), b1 = vld1q_s8(a[i+1].qs + 16);
        int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(w0),  vget_low_s8(a0)));
        s0 = vpadalq_s16(s0, vmull_high_s8(w0, a0));
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(w1),  vget_low_s8(a1)));
        s0 = vpadalq_s16(s0, vmull_high_s8(w1, a1));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(w2),  vget_low_s8(b0)));
        s1 = vpadalq_s16(s1, vmull_high_s8(w2, b0));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(w3),  vget_low_s8(b1)));
        s1 = vpadalq_s16(s1, vmull_high_s8(w3, b1));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s0), ad[i]     * fp16_to_fp32(dw[i]));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s1), ad[i + 1] * fp16_to_fp32(dw[i + 1]));
        w += 64;
    }
    for(; i < nb; i++){
        int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);
        int8x16_t a0 = vld1q_s8(a[i].qs), a1 = vld1q_s8(a[i].qs + 16);
        int32x4_t s0 = vdupq_n_s32(0);
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
        s0 = vpadalq_s16(s0, vmull_high_s8(w0, a0));
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
        s0 = vpadalq_s16(s0, vmull_high_s8(w1, a1));
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(s0), ad[i] * fp16_to_fp32(dw[i]));
        w += 32;
    }
#endif
    return vaddvq_f32(facc);
}
#else
float mt_dot_q5r_q8_0(const int8_t *w, const uint16_t *dw,
                      const block_q8_0 *a, const float *ad, int nb){
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()) return mt_dot_q5r_q8_0_avx2(w, dw, a, ad, nb);
#endif
    float acc = 0.f;
    for(int i = 0; i < nb; i++){
        const int8_t *wp = w + (size_t)i * 32;
        const int8_t *ap = a[i].qs;
        int sum = 0;
        for(int j = 0; j < 32; j++) sum += (int)wp[j] * (int)ap[j];
        acc += fp16_to_fp32(dw[i]) * ad[i] * (float)sum;
    }
    return acc;
}
#endif

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

float mt_dot_f32_neon(const float *a, const float *b, int n){
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for(; i + 15 < n; i += 16){
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float r = vaddvq_f32(s);
    for(; i < n; i++) r += a[i] * b[i];
    return r;
}
#endif

#define MT_Q5R4_BLK (128 + 8)
#define MT_Q5N4_BLK (64 + 16 + 8)

void mt_repack_q5_0_4rows(const void *s0, const void *s1, const void *s2, const void *s3,
                          uint8_t *dst, int nblk){
    int8_t tmp[4][32];
    const void *src[4] = { s0, s1, s2, s3 };
    for(int b = 0; b < nblk; b++){
        uint16_t *d4 = (uint16_t*)(dst + 128);
        for(int r = 0; r < 4; r++){
            mt_repack_q5_0_row((const uint8_t*)src[r] + (size_t)b * 22, tmp[r], &d4[r], 1);
            memcpy(dst + r * 32, tmp[r], 32);
        }
        dst += MT_Q5R4_BLK;
    }
}


void mt_dot_q5_0_q8_0_t8(const void *wrow, const block_q8_0 *a, const float *ad,
                          int nb, int astride, float out[8]){
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
    const block_q5_0 *w = (const block_q5_0*)wrow;
    for(int t = 0; t < 8; t++){
        const block_q8_0 *at = a + (size_t)t * astride;
        float s = 0.f;
        for(int i = 0; i < nb; i++){
            uint32_t h; memcpy(&h, w[i].qh, 4);
            int sumi = 0;
            for(int j = 0; j < 16; j++){
                int xh0 = ((h >> j) << 4) & 0x10;
                int xh1 = (h >> (j + 12)) & 0x10;
                int w0 = ((w[i].qs[j] & 0xF) | xh0) - 16;
                int w1 = ((w[i].qs[j] >> 4) | xh1) - 16;
                sumi += w0 * at[i].qs[j] + w1 * at[i].qs[j + 16];
            }
            s += fp16_to_fp32(w[i].d) * ad[(size_t)t * astride + i] * (float)sumi;
        }
        out[t] = s;
    }
#else
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const int8_t  sh_lo[16] = {0,-1,-2,-3,-4,-5,-6,-7, 0,-1,-2,-3,-4,-5,-6,-7};
    const uint8x16_t idxl = vld1q_u8(idx_lo), idxh = vld1q_u8(idx_hi);
    const int8x16_t sh = vld1q_s8(sh_lo);
    const uint8x16_t one = vdupq_n_u8(1), m4 = vdupq_n_u8(0x0F);
    const int8x16_t sub16 = vdupq_n_s8(16);
    float32x4_t f[8];
    for(int t = 0; t < 8; t++) f[t] = vdupq_n_f32(0.f);
    for(int i = 0; i < nb; i++){
        const uint8_t *p = (const uint8_t*)wrow + (size_t)i * 22;
        const uint8x16_t qs = vld1q_u8(p + 6);
        const uint8x16_t qh = vcombine_u8(vld1_u8(p + 2), vdup_n_u8(0));
        const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
        const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
        uint16_t dh; memcpy(&dh, p, 2);
        const float ds = fp16_to_fp32(dh);
        for(int t = 0; t < 8; t++){
            const block_q8_0 *at = a + (size_t)t * astride + i;
            const int8x16_t a0 = vld1q_s8(at->qs);
            const int8x16_t a1 = vld1q_s8(at->qs + 16);
            int32x4_t q = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(w_lo), vget_low_s8(a0)));
            q = vpadalq_s16(q, vmull_high_s8(w_lo, a0));
            q = vpadalq_s16(q, vmull_s8(vget_low_s8(w_hi), vget_low_s8(a1)));
            q = vpadalq_s16(q, vmull_high_s8(w_hi, a1));
            f[t] = vfmaq_n_f32(f[t], vcvtq_f32_s32(q), ds * ad[(size_t)t * astride + i]);
        }
    }
    for(int t = 0; t < 8; t++) out[t] = vaddvq_f32(f[t]);
#endif
}

void mt_repack_q5_0_4rows_nat(const void *s0, const void *s1, const void *s2, const void *s3,
                              uint8_t *dst, int nblk){
    const uint8_t *src[4] = { (const uint8_t*)s0, (const uint8_t*)s1,
                              (const uint8_t*)s2, (const uint8_t*)s3 };
    for(int b = 0; b < nblk; b++){
        for(int r = 0; r < 4; r++){
            const uint8_t *p = src[r] + (size_t)b * 22;
            memcpy(dst + r * 16, p + 6, 16);
            memcpy(dst + 64 + r * 4, p + 2, 4);
            memcpy(dst + 80 + r * 2, p, 2);
        }
        dst += MT_Q5N4_BLK;
    }
}

void mt_dot_q5n4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4);

void mt_dot_q5n4_q8_0_b4(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                         int nb, int astride, float out[4][4]){
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()){ mt_dot_q5n4_q8_0_b4_avx2(w4, a, ad, nb, astride, out); return; }
#endif
    for(int t = 0; t < 4; t++)
        mt_dot_q5n4_q8_0(w4, a + (size_t)t * astride, ad + (size_t)t * astride, nb, out[t]);
#else
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const int8_t  sh_lo[16] = {0,-1,-2,-3,-4,-5,-6,-7, 0,-1,-2,-3,-4,-5,-6,-7};
    const uint8x16_t idxl = vld1q_u8(idx_lo), idxh = vld1q_u8(idx_hi);
    const int8x16_t sh = vld1q_s8(sh_lo);
    const uint8x16_t one = vdupq_n_u8(1), m4 = vdupq_n_u8(0x0F);
    const int8x16_t sub16 = vdupq_n_s8(16);
    float32x4_t f[4][4];
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) f[t][k] = vdupq_n_f32(0.f);
    for(int i = 0; i < nb; i++){
        int8x16_t wl[4], wh[4];
        for(int r = 0; r < 4; r++){
            const uint8x16_t qs = vld1q_u8(w4 + r * 16);
            const uint8x16_t qh = vcombine_u8(vld1_u8(w4 + 64 + r * 4), vdup_n_u8(0));
            const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
            const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
            wl[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
            wh[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
        }
        const float32x4_t dv = vcvt_f32_f16(vld1_f16((const float16_t*)(w4 + 80)));
        for(int t = 0; t < 4; t++){
            const block_q8_0 *at = a + (size_t)t * astride + i;
            const int8x16_t a0 = vld1q_s8(at->qs);
            const int8x16_t a1 = vld1q_s8(at->qs + 16);
            const float32x4_t sc = vmulq_n_f32(dv, ad[(size_t)t * astride + i]);
            int32x4_t q0, q1, q2, q3;
            q0 = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(wl[0]), vget_low_s8(a0)));
            q0 = vpadalq_s16(q0, vmull_high_s8(wl[0], a0));
            q0 = vpadalq_s16(q0, vmull_s8(vget_low_s8(wh[0]), vget_low_s8(a1)));
            q0 = vpadalq_s16(q0, vmull_high_s8(wh[0], a1));
            q1 = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(wl[1]), vget_low_s8(a0)));
            q1 = vpadalq_s16(q1, vmull_high_s8(wl[1], a0));
            q1 = vpadalq_s16(q1, vmull_s8(vget_low_s8(wh[1]), vget_low_s8(a1)));
            q1 = vpadalq_s16(q1, vmull_high_s8(wh[1], a1));
            q2 = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(wl[2]), vget_low_s8(a0)));
            q2 = vpadalq_s16(q2, vmull_high_s8(wl[2], a0));
            q2 = vpadalq_s16(q2, vmull_s8(vget_low_s8(wh[2]), vget_low_s8(a1)));
            q2 = vpadalq_s16(q2, vmull_high_s8(wh[2], a1));
            q3 = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(wl[3]), vget_low_s8(a0)));
            q3 = vpadalq_s16(q3, vmull_high_s8(wl[3], a0));
            q3 = vpadalq_s16(q3, vmull_s8(vget_low_s8(wh[3]), vget_low_s8(a1)));
            q3 = vpadalq_s16(q3, vmull_high_s8(wh[3], a1));
            f[t][0] = vfmaq_laneq_f32(f[t][0], vcvtq_f32_s32(q0), sc, 0);
            f[t][1] = vfmaq_laneq_f32(f[t][1], vcvtq_f32_s32(q1), sc, 1);
            f[t][2] = vfmaq_laneq_f32(f[t][2], vcvtq_f32_s32(q2), sc, 2);
            f[t][3] = vfmaq_laneq_f32(f[t][3], vcvtq_f32_s32(q3), sc, 3);
        }
        w4 += MT_Q5N4_BLK;
    }
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) out[t][k] = vaddvq_f32(f[t][k]);
#endif
}

void mt_dot_q5n4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4){
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()){ mt_dot_q5n4_q8_0_avx2(w4, a, ad, nb, out4); return; }
#endif
    float s[4] = {0.f,0.f,0.f,0.f};
    for(int i = 0; i < nb; i++){
        for(int r = 0; r < 4; r++){
            const uint8_t *qs = w4 + r * 16;
            const uint8_t *qh = w4 + 64 + r * 4;
            uint32_t h; memcpy(&h, qh, 4);
            int sumi = 0;
            for(int j = 0; j < 16; j++){
                int xh0 = ((h >> j) << 4) & 0x10;
                int xh1 = (h >> (j + 12)) & 0x10;
                int w0 = ((qs[j] & 0xF) | xh0) - 16;
                int w1 = ((qs[j] >> 4) | xh1) - 16;
                sumi += w0 * a[i].qs[j] + w1 * a[i].qs[j + 16];
            }
            uint16_t d; memcpy(&d, w4 + 80 + r * 2, 2);
            s[r] += fp16_to_fp32(d) * ad[i] * (float)sumi;
        }
        w4 += MT_Q5N4_BLK;
    }
    out4[0] = s[0]; out4[1] = s[1]; out4[2] = s[2]; out4[3] = s[3];
#else
    static const uint8_t idx_lo[16] = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    static const uint8_t idx_hi[16] = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const int8_t  sh_lo[16] = {0,-1,-2,-3,-4,-5,-6,-7, 0,-1,-2,-3,-4,-5,-6,-7};
    const uint8x16_t idxl = vld1q_u8(idx_lo), idxh = vld1q_u8(idx_hi);
    const int8x16_t sh = vld1q_s8(sh_lo);
    const uint8x16_t one = vdupq_n_u8(1), m4 = vdupq_n_u8(0x0F);
    const int8x16_t sub16 = vdupq_n_s8(16);
    float32x4_t f0 = vdupq_n_f32(0.f), f1 = f0, f2 = f0, f3 = f0;
    for(int i = 0; i < nb; i++){
        const int8x16_t a_lo = vld1q_s8(a[i].qs);
        const int8x16_t a_hi = vld1q_s8(a[i].qs + 16);
        const float16x4_t dh = vld1_f16((const float16_t*)(w4 + 80));
        const float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(dh), ad[i]);
        int32x4_t t0, t1, t2, t3;
        {
            const uint8x16_t qs = vld1q_u8(w4);
            const uint8x16_t qh = vcombine_u8(vld1_u8(w4 + 64), vdup_n_u8(0));
            const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
            const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo), vget_low_s8(a_lo)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi), vget_low_s8(a_hi)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));
            t0 = acc;
        }
        {
            const uint8x16_t qs = vld1q_u8(w4 + 16);
            const uint8x16_t qh = vcombine_u8(vld1_u8(w4 + 68), vdup_n_u8(0));
            const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
            const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo), vget_low_s8(a_lo)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi), vget_low_s8(a_hi)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));
            t1 = acc;
        }
        {
            const uint8x16_t qs = vld1q_u8(w4 + 32);
            const uint8x16_t qh = vcombine_u8(vld1_u8(w4 + 72), vdup_n_u8(0));
            const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
            const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo), vget_low_s8(a_lo)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi), vget_low_s8(a_hi)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));
            t2 = acc;
        }
        {
            const uint8x16_t qs = vld1q_u8(w4 + 48);
            const uint8x16_t qh = vcombine_u8(vld1_u8(w4 + 76), vdup_n_u8(0));
            const uint8x16_t b_lo = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxl), sh), one), 4);
            const uint8x16_t b_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(qh, idxh), sh), one), 4);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), b_lo)), sub16);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), b_hi)), sub16);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_lo), vget_low_s8(a_lo)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_lo, a_lo));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi), vget_low_s8(a_hi)));
            acc = vpadalq_s16(acc, vmull_high_s8(w_hi, a_hi));
            t3 = acc;
        }
        f0 = vfmaq_laneq_f32(f0, vcvtq_f32_s32(t0), sc, 0);
        f1 = vfmaq_laneq_f32(f1, vcvtq_f32_s32(t1), sc, 1);
        f2 = vfmaq_laneq_f32(f2, vcvtq_f32_s32(t2), sc, 2);
        f3 = vfmaq_laneq_f32(f3, vcvtq_f32_s32(t3), sc, 3);
        w4 += MT_Q5N4_BLK;
    }
    out4[0] = vaddvq_f32(f0);
    out4[1] = vaddvq_f32(f1);
    out4[2] = vaddvq_f32(f2);
    out4[3] = vaddvq_f32(f3);
#endif
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

void mt_dot_q5r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4){
    float32x4_t f0 = vdupq_n_f32(0.f), f1 = f0, f2 = f0, f3 = f0;
    for(int i = 0; i < nb; i++){
        const int8x16_t a0 = vld1q_s8(a[i].qs);
        const int8x16_t a1 = vld1q_s8(a[i].qs + 16);
        const int8x16_t r0 = vld1q_s8((const int8_t*)w4);
        const int8x16_t r1 = vld1q_s8((const int8_t*)w4 + 16);
        const int8x16_t r2 = vld1q_s8((const int8_t*)w4 + 32);
        const int8x16_t r3 = vld1q_s8((const int8_t*)w4 + 48);
        const int8x16_t r4 = vld1q_s8((const int8_t*)w4 + 64);
        const int8x16_t r5 = vld1q_s8((const int8_t*)w4 + 80);
        const int8x16_t r6 = vld1q_s8((const int8_t*)w4 + 96);
        const int8x16_t r7 = vld1q_s8((const int8_t*)w4 + 112);

        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
#if defined(__ARM_FEATURE_DOTPROD)

        s0 = vdotq_s32(s0, r0, a0); s0 = vdotq_s32(s0, r1, a1);
        s1 = vdotq_s32(s1, r2, a0); s1 = vdotq_s32(s1, r3, a1);
        s2 = vdotq_s32(s2, r4, a0); s2 = vdotq_s32(s2, r5, a1);
        s3 = vdotq_s32(s3, r6, a0); s3 = vdotq_s32(s3, r7, a1);
#else
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r0), vget_low_s8(a0)));
        s0 = vpadalq_s16(s0, vmull_high_s8(r0, a0));
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r1), vget_low_s8(a1)));
        s0 = vpadalq_s16(s0, vmull_high_s8(r1, a1));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r2), vget_low_s8(a0)));
        s1 = vpadalq_s16(s1, vmull_high_s8(r2, a0));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r3), vget_low_s8(a1)));
        s1 = vpadalq_s16(s1, vmull_high_s8(r3, a1));
        s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r4), vget_low_s8(a0)));
        s2 = vpadalq_s16(s2, vmull_high_s8(r4, a0));
        s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r5), vget_low_s8(a1)));
        s2 = vpadalq_s16(s2, vmull_high_s8(r5, a1));
        s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r6), vget_low_s8(a0)));
        s3 = vpadalq_s16(s3, vmull_high_s8(r6, a0));
        s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r7), vget_low_s8(a1)));
        s3 = vpadalq_s16(s3, vmull_high_s8(r7, a1));
#endif
        const float16x4_t dh = vld1_f16((const float16_t*)(w4 + 128));
        float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(dh), ad[i]);
        f0 = vfmaq_laneq_f32(f0, vcvtq_f32_s32(s0), sc, 0);
        f1 = vfmaq_laneq_f32(f1, vcvtq_f32_s32(s1), sc, 1);
        f2 = vfmaq_laneq_f32(f2, vcvtq_f32_s32(s2), sc, 2);
        f3 = vfmaq_laneq_f32(f3, vcvtq_f32_s32(s3), sc, 3);
        w4 += MT_Q5R4_BLK;
    }
    out4[0] = vaddvq_f32(f0);
    out4[1] = vaddvq_f32(f1);
    out4[2] = vaddvq_f32(f2);
    out4[3] = vaddvq_f32(f3);
}
#else
void mt_dot_q5r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4){
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()){ mt_dot_q5r4_q8_0_avx2(w4, a, ad, nb, out4); return; }
#endif
    float f[4] = {0.f, 0.f, 0.f, 0.f};
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q5R4_BLK;
        for(int r = 0; r < 4; r++){
            const int8_t *wp = (const int8_t *)(b + r * 32);
            int sum = 0;
            for(int j = 0; j < 32; j++) sum += (int)wp[j] * (int)a[i].qs[j];
            uint16_t d; memcpy(&d, b + 128 + r * 2, 2);
            f[r] += fp16_to_fp32(d) * ad[i] * (float)sum;
        }
    }
    out4[0] = f[0]; out4[1] = f[1]; out4[2] = f[2]; out4[3] = f[3];
}
#endif

#define MT_Q4R4_BLK (64 + 8)

void mt_repack_f32_4rows_4bit(const float *w0, const float *w1,
                              const float *w2, const float *w3,
                              uint8_t *dst, int cols, double *err2, double *sig2){
    const float *src[4] = { w0, w1, w2, w3 };
    int nblk = cols / 32;
    static int slow = -1;
    if(slow < 0){ const char *e = getenv("MT_RR4_SLOW"); slow = (e && e[0] == '1') ? 1 : 0; }
    for(int b = 0; b < nblk; b++){
        uint8_t *qp0 = dst + (size_t)b * MT_Q4R4_BLK;
        uint16_t *d4 = (uint16_t*)(qp0 + 64);
        for(int r = 0; r < 4; r++){
            const float *v = src[r] + (size_t)b * 32;
            float amax = 0.f;
            for(int j = 0; j < 32; j++){ float a = fabsf(v[j]); if(a > amax) amax = a; }
            float dq = 0.f;
            if(amax > 0.f){
                dq = amax / 7.0f;
                if(slow){
                    for(int it = 0; it < 2; it++){
                        float num = 0.f, den = 0.f;
                        for(int j = 0; j < 32; j++){
                            int q = (int)lrintf(v[j] / dq);
                            if(q < -8) q = -8; else if(q > 7) q = 7;
                            num += v[j] * (float)q; den += (float)(q * q);
                        }
                        if(den <= 0.f) break;
                        float nd = num / den;
                        if(fabsf(nd - dq) <= 1e-6f * fabsf(dq)) break;
                        dq = nd;
                    }
                }
            }
            uint8_t *qp = qp0 + r * 16;
            memset(qp, 0x88, 16);
            for(int j = 0; j < 32; j++){
                int q = 0;
                if(amax > 0.f){
                    q = (int)lrintf(v[j] / dq);
                    if(q < -8) q = -8; else if(q > 7) q = 7;
                }
                if(err2){
                    float rec = (float)q * dq;
                    float e = v[j] - rec;
                    *err2 += (double)e * (double)e;
                    *sig2 += (double)v[j] * (double)v[j];
                }
                uint8_t nb = (uint8_t)(q + 8);
                if(j & 1) qp[j >> 1] = (uint8_t)((qp[j >> 1] & 0x0F) | (uint8_t)(nb << 4));
                else      qp[j >> 1] = (uint8_t)((qp[j >> 1] & 0xF0) | nb);
            }
            d4[r] = fp32_to_fp16(amax > 0.f ? dq : 0.f);
        }
    }
}

void mt_repack_q5_0_4rows_4bit(const void *s0, const void *s1, const void *s2, const void *s3,
                               uint8_t *dst, int nblk){
    const void *src[4] = { s0, s1, s2, s3 };
    int u[32];
    for(int b = 0; b < nblk; b++){
        uint16_t *d4 = (uint16_t*)(dst + 64);
        for(int r = 0; r < 4; r++){
            const uint8_t *p = (const uint8_t*)src[r] + (size_t)b * 22;
            uint16_t dh; memcpy(&dh, p, 2);
            const float d = fp16_to_fp32(dh);
            const uint8_t *qh = p + 2, *qs = p + 6;
            int amax = 0;
            for(int j = 0; j < 32; j++){
                int lo = (j < 16) ? (qs[j] & 0x0F) : (qs[j-16] >> 4);
                int hi = (qh[j >> 3] >> (j & 7)) & 1;
                int q = (lo | (hi << 4)) - 16;
                u[j] = q;
                int a = q < 0 ? -q : q;
                if(a > amax) amax = a;
            }
            uint8_t *qp = dst + r * 16;
            memset(qp, 0x88, 16);
            float dq = 0.f;
            if(amax > 0){

                float k = 7.0f / (float)amax;
                for(int it = 0; it < 2; it++){
                    long num = 0, den = 0;
                    for(int j = 0; j < 32; j++){
                        int s = (int)lrintf((float)u[j] * k);
                        if(s < -8) s = -8; else if(s > 7) s = 7;
                        num += (long)u[j] * s; den += (long)s * s;
                    }
                    if(den == 0 || num == 0) break;
                    float nk = (float)den / (float)num;
                    if(fabsf(nk - k) < 1e-6f * k){ k = nk; break; }
                    k = nk;
                }
                long num = 0, den = 0;
                for(int j = 0; j < 32; j++){
                    int s = (int)lrintf((float)u[j] * k);
                    if(s < -8) s = -8; else if(s > 7) s = 7;
                    uint8_t nb = (uint8_t)(s + 8);
                    if(j & 1) qp[j >> 1] = (uint8_t)((qp[j >> 1] & 0x0F) | (uint8_t)(nb << 4));
                    else      qp[j >> 1] = (uint8_t)((qp[j >> 1] & 0xF0) | nb);
                    num += (long)u[j] * s; den += (long)s * s;
                }
                dq = (num > 0) ? d * ((float)num / (float)den) : d * (1.0f / k);
            }
            d4[r] = fp32_to_fp16(dq);
        }
        dst += MT_Q4R4_BLK;
    }
}

void mt_dequant_q4r4_row(const uint8_t *group, size_t group_bytes, int row,
                         float *out, int cols){
    (void)group_bytes;
    const int nblk = cols / 32;
    for(int b = 0; b < nblk; b++){
        const uint8_t *gb = group + (size_t)b * MT_Q4R4_BLK;
        uint16_t dh; memcpy(&dh, gb + 64 + row * 2, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *q = gb + row * 16;
        for(int j = 0; j < 32; j++){
            int nb = (j & 1) ? (int)(q[j >> 1] >> 4) : (int)(q[j >> 1] & 0x0F);
            out[b * 32 + j] = d * (float)(nb - 8);
        }
    }
}

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

static inline void mt_unpack_int4x32(const uint8_t *p, int8x16_t *lo, int8x16_t *hi){
    const uint8x16_t q  = vld1q_u8(p);
    const uint8x16_t l  = vandq_u8(q, vdupq_n_u8(0x0F));
    const uint8x16_t h  = vshrq_n_u8(q, 4);
    const int8x16_t eight = vdupq_n_s8(8);
    *lo = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(l, h)), eight);
    *hi = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(l, h)), eight);
}

void mt_dot_q4r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4){
    float32x4_t f0 = vdupq_n_f32(0.f), f1 = f0, f2 = f0, f3 = f0;
    for(int i = 0; i < nb; i++){
        if(i + 12 < nb) __builtin_prefetch(w4 + (size_t)12 * MT_Q4R4_BLK, 0, 3);
        const int8x16_t a0 = vld1q_s8(a[i].qs);
        const int8x16_t a1 = vld1q_s8(a[i].qs + 16);
        int8x16_t r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h;
        mt_unpack_int4x32(w4,      &r0l, &r0h);
        mt_unpack_int4x32(w4 + 16, &r1l, &r1h);
        mt_unpack_int4x32(w4 + 32, &r2l, &r2h);
        mt_unpack_int4x32(w4 + 48, &r3l, &r3h);

        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
#if defined(__ARM_FEATURE_DOTPROD)
        s0 = vdotq_s32(s0, r0l, a0); s0 = vdotq_s32(s0, r0h, a1);
        s1 = vdotq_s32(s1, r1l, a0); s1 = vdotq_s32(s1, r1h, a1);
        s2 = vdotq_s32(s2, r2l, a0); s2 = vdotq_s32(s2, r2h, a1);
        s3 = vdotq_s32(s3, r3l, a0); s3 = vdotq_s32(s3, r3h, a1);
#else
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r0l), vget_low_s8(a0)));
        s0 = vpadalq_s16(s0, vmull_high_s8(r0l, a0));
        s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r0h), vget_low_s8(a1)));
        s0 = vpadalq_s16(s0, vmull_high_s8(r0h, a1));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r1l), vget_low_s8(a0)));
        s1 = vpadalq_s16(s1, vmull_high_s8(r1l, a0));
        s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r1h), vget_low_s8(a1)));
        s1 = vpadalq_s16(s1, vmull_high_s8(r1h, a1));
        s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r2l), vget_low_s8(a0)));
        s2 = vpadalq_s16(s2, vmull_high_s8(r2l, a0));
        s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r2h), vget_low_s8(a1)));
        s2 = vpadalq_s16(s2, vmull_high_s8(r2h, a1));
        s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r3l), vget_low_s8(a0)));
        s3 = vpadalq_s16(s3, vmull_high_s8(r3l, a0));
        s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r3h), vget_low_s8(a1)));
        s3 = vpadalq_s16(s3, vmull_high_s8(r3h, a1));
#endif
        const float16x4_t dh = vld1_f16((const float16_t*)(w4 + 64));
        const float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(dh), ad[i]);
        f0 = vfmaq_laneq_f32(f0, vcvtq_f32_s32(s0), sc, 0);
        f1 = vfmaq_laneq_f32(f1, vcvtq_f32_s32(s1), sc, 1);
        f2 = vfmaq_laneq_f32(f2, vcvtq_f32_s32(s2), sc, 2);
        f3 = vfmaq_laneq_f32(f3, vcvtq_f32_s32(s3), sc, 3);
        w4 += MT_Q4R4_BLK;
    }
    out4[0] = vaddvq_f32(f0);
    out4[1] = vaddvq_f32(f1);
    out4[2] = vaddvq_f32(f2);
    out4[3] = vaddvq_f32(f3);
}
#else
void mt_dot_q4r4_q8_0(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                      int nb, float *out4){
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()){ mt_dot_q4r4_q8_0_avx2(w4, a, ad, nb, out4); return; }
#endif
    float f[4] = {0.f, 0.f, 0.f, 0.f};
    for(int i = 0; i < nb; i++){
        const uint8_t *b = w4 + (size_t)i * MT_Q4R4_BLK;
        for(int r = 0; r < 4; r++){
            const uint8_t *q = b + r * 16;
            int sum = 0;
            for(int j = 0; j < 32; j++){
                int nb2 = (j & 1) ? (int)(q[j >> 1] >> 4) : (int)(q[j >> 1] & 0x0F);
                sum += (nb2 - 8) * (int)a[i].qs[j];
            }
            uint16_t d; memcpy(&d, b + 64 + r * 2, 2);
            f[r] += fp16_to_fp32(d) * ad[i] * (float)sum;
        }
    }
    out4[0] = f[0]; out4[1] = f[1]; out4[2] = f[2]; out4[3] = f[3];
}
#endif

#if defined(__ARM_NEON) && !defined(MT_FORCE_SCALAR)

void mt_dot_q4r4_q8_0_b4(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                         int nb, int astride, float out[4][4]){
    float32x4_t f[4][4];
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) f[t][k] = vdupq_n_f32(0.f);
    for(int i = 0; i < nb; i++){
        if(i + 12 < nb) __builtin_prefetch(w4 + (size_t)12 * MT_Q4R4_BLK, 0, 3);
        int8x16_t r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h;
        mt_unpack_int4x32(w4,      &r0l, &r0h);
        mt_unpack_int4x32(w4 + 16, &r1l, &r1h);
        mt_unpack_int4x32(w4 + 32, &r2l, &r2h);
        mt_unpack_int4x32(w4 + 48, &r3l, &r3h);
        const float16x4_t dh = vld1_f16((const float16_t*)(w4 + 64));
        const float32x4_t dv = vcvt_f32_f16(dh);
        for(int t = 0; t < 4; t++){
            const block_q8_0 *at = a + (size_t)t * astride + i;
            const int8x16_t a0 = vld1q_s8(at->qs);
            const int8x16_t a1 = vld1q_s8(at->qs + 16);
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
#if defined(__ARM_FEATURE_DOTPROD)
            s0 = vdotq_s32(s0, r0l, a0); s0 = vdotq_s32(s0, r0h, a1);
            s1 = vdotq_s32(s1, r1l, a0); s1 = vdotq_s32(s1, r1h, a1);
            s2 = vdotq_s32(s2, r2l, a0); s2 = vdotq_s32(s2, r2h, a1);
            s3 = vdotq_s32(s3, r3l, a0); s3 = vdotq_s32(s3, r3h, a1);
#else
            s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r0l), vget_low_s8(a0)));
            s0 = vpadalq_s16(s0, vmull_high_s8(r0l, a0));
            s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(r0h), vget_low_s8(a1)));
            s0 = vpadalq_s16(s0, vmull_high_s8(r0h, a1));
            s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r1l), vget_low_s8(a0)));
            s1 = vpadalq_s16(s1, vmull_high_s8(r1l, a0));
            s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(r1h), vget_low_s8(a1)));
            s1 = vpadalq_s16(s1, vmull_high_s8(r1h, a1));
            s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r2l), vget_low_s8(a0)));
            s2 = vpadalq_s16(s2, vmull_high_s8(r2l, a0));
            s2 = vpadalq_s16(s2, vmull_s8(vget_low_s8(r2h), vget_low_s8(a1)));
            s2 = vpadalq_s16(s2, vmull_high_s8(r2h, a1));
            s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r3l), vget_low_s8(a0)));
            s3 = vpadalq_s16(s3, vmull_high_s8(r3l, a0));
            s3 = vpadalq_s16(s3, vmull_s8(vget_low_s8(r3h), vget_low_s8(a1)));
            s3 = vpadalq_s16(s3, vmull_high_s8(r3h, a1));
#endif
            const float32x4_t sc = vmulq_n_f32(dv, ad[(size_t)t * astride + i]);
            f[t][0] = vfmaq_laneq_f32(f[t][0], vcvtq_f32_s32(s0), sc, 0);
            f[t][1] = vfmaq_laneq_f32(f[t][1], vcvtq_f32_s32(s1), sc, 1);
            f[t][2] = vfmaq_laneq_f32(f[t][2], vcvtq_f32_s32(s2), sc, 2);
            f[t][3] = vfmaq_laneq_f32(f[t][3], vcvtq_f32_s32(s3), sc, 3);
        }
        w4 += MT_Q4R4_BLK;
    }
    for(int t = 0; t < 4; t++) for(int k = 0; k < 4; k++) out[t][k] = vaddvq_f32(f[t][k]);
}
#else
void mt_dot_q4r4_q8_0_b4(const uint8_t *w4, const block_q8_0 *a, const float *ad,
                         int nb, int astride, float out[4][4]){
#if defined(__x86_64__) || defined(__i386__)
    if(mt_x86_avx2()){ mt_dot_q4r4_q8_0_b4_avx2(w4, a, ad, nb, astride, out); return; }
#endif
    for(int t = 0; t < 4; t++)
        mt_dot_q4r4_q8_0(w4, a + (size_t)t * astride, ad + (size_t)t * astride, nb, out[t]);
}
#endif

int mt_arm_hw_dotprod(void){
#if defined(__linux__) && defined(__aarch64__)
    static int r = -1;
    if(r < 0){
        r = 0;
        extern unsigned long getauxval(unsigned long);
        if(getauxval(6) & (1UL << 20)) r = 1;
    }
    return r;
#else
    return 0;
#endif
}
