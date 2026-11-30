/* Vision */

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <math.h>

#include "mt_gguf.h"
#include "mt_quant.h"
#include "mt_ref.h"
#include "mt_vision.h"

static mt_gguf_tensor_info *vt_find(mt_gguf_file *f, const char *nm){
    for(uint64_t i = 0; i < f->tensor_count; i++)
        if(!strcmp(f->tensors[i].name, nm)) return &f->tensors[i];
     

    if(!strncmp(nm, "mmproj.", 7)){
        char alt[160];
        snprintf(alt, sizeof alt, "mmproj.vision_model.%s", nm + 7);
        for(uint64_t i = 0; i < f->tensor_count; i++)
            if(!strcmp(f->tensors[i].name, alt)) return &f->tensors[i];
    }
    return NULL;
}

 
static float *vt_load(mt_gguf_file *f, const char *nm, int *out_n){
    mt_gguf_tensor_info *t = vt_find(f, nm);
    if(!t) return NULL;
    if(t->n_dims < 1 || t->n_dims > 4) return NULL;
    size_t n = 1;
    for(uint32_t d = 0; d < t->n_dims; d++){
        if(t->dims[d] == 0 || n > (size_t)-1 / (size_t)t->dims[d]) return NULL;
        n *= (size_t)t->dims[d];
    }
    if(n == 0 || n > (size_t)0x7fffffff || n > (size_t)-1 / sizeof(float)) return NULL;
    float *v = (float*)malloc(sizeof(float)*n);
    if(!v) return NULL;
    const uint8_t *p = mt_gguf_tensor_data(f, t);
    if(!p){ free(v); return NULL; }
    if(mt_dequantize_row(t->type, p, v, (int64_t)n) != 0){ free(v); return NULL; }
    if(out_n) *out_n = (int)n;
    return v;
}

 
static void vt_matvec(const float *W, const float *x, int N, int M, float *y){
    for(int m = 0; m < M; m++){
        const float *row = W + (size_t)m * N;
        float s = 0.0f;
        for(int n = 0; n < N; n++) s += row[n] * x[n];
        y[m] = s;
    }
}

static float vt_gelu(float x){    
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x*x*x)));
}

 

static int vt_head_count(mt_gguf_file *f, int hid){
    static const char *keys[] = {
        "mmproj.vision.head_count",
        "clip.vision.attention.head_count",
        "vit.head_count",
        "gpt2.attention.head_count",
    };
    for(size_t i = 0; i < sizeof(keys)/sizeof(keys[0]); i++){
        mt_gguf_kv *kv = mt_gguf_find_kv(f, keys[i]);
        if(!kv) continue;
        int h = 0;
        if(kv->type == MT_GGUF_TYPE_UINT32) h = (int)*(uint32_t*)kv->value;
        else if(kv->type == MT_GGUF_TYPE_INT32) h = *(int32_t*)kv->value;
        if(h > 0 && h <= hid && hid % h == 0) return h;
    }
    if(hid % 8 == 0) return 8;
    return hid;
}

 
/* 眉姐姐真的很可爱，不是吗？有机会我也想看看 */

static void vt_attention(int n_tok, int hid, int n_head,
                         const float *qkv, const float *Wo, const float *bo, float *out){
    if(n_tok <= 0 || hid <= 0 || n_head <= 0 || hid % n_head != 0) return;
    if((size_t)n_tok > SIZE_MAX / (size_t)hid) return;
    int hd = hid / n_head;
    float scale = 1.0f / sqrtf((float)hd);
    float *att = (float*)malloc(sizeof(float)*(size_t)n_tok);
    float *tmp = (float*)calloc((size_t)n_tok*hid, sizeof(float));
    if(!att || !tmp){ free(att); free(tmp); return; }

    for(int h = 0; h < n_head; h++){
        for(int i = 0; i < n_tok; i++){
            const float *qi = qkv + (size_t)i*3*hid + h*hd;
            float mx = -1e30f;
            for(int j = 0; j < n_tok; j++){
                const float *kj = qkv + (size_t)j*3*hid + hid + h*hd;
                float s = 0.0f;
                for(int d = 0; d < hd; d++) s += qi[d] * kj[d];
                s *= scale;
                att[j] = s;
                if(s > mx) mx = s;
            }
            float sum = 0.0f;
            for(int j = 0; j < n_tok; j++){ att[j] = expf(att[j] - mx); sum += att[j]; }
            if(sum > 0) for(int j = 0; j < n_tok; j++) att[j] /= sum;
            for(int d = 0; d < hd; d++){
                float v = 0.0f;
                for(int j = 0; j < n_tok; j++)
                    v += att[j] * qkv[(size_t)j*3*hid + 2*hid + h*hd + d];
                tmp[(size_t)i*hid + h*hd + d] = v;
            }
        }
    }
     
    for(int i = 0; i < n_tok; i++){
        float *o = out + (size_t)i*hid;
        for(int m = 0; m < hid; m++){
            const float *w = Wo + (size_t)m*hid;
            float s = 0.0f;
            for(int n = 0; n < hid; n++) s += w[n] * tmp[(size_t)i*hid + n];
            o[m] = s + (bo ? bo[m] : 0.0f);
        }
    }
    free(att); free(tmp);
}

/* cat:喵喵喵喵喵喵喵喵喵喵？ */

int mt_vision_available(mt_gguf_file *f){
    return vt_find(f, "mmproj.patch_embed.weight") != NULL;
}

/* 台湾啊台湾，快回来吧！ */
/* 什么叫做你一笔画完了中国？！ */

int mt_vision_forward(mt_gguf_file *f, const float *pix, int W, int H,
                      float *emb, int emb_cap, int *emb_dim, int *n_tok_out){
    mt_gguf_tensor_info *pe = vt_find(f, "mmproj.patch_embed.weight");
    if(!pe){ fprintf(stderr, "[vision] no mmproj.patch_embed.weight\n"); return -1; }
    if(pe->n_dims != 4){ fprintf(stderr, "[vision] patch_embed must be 4D\n"); return -1; }

    int p  = (int)pe->dims[0];
    int ch = (int)pe->dims[2];
    int hid = (int)pe->dims[3];
    int n_head = vt_head_count(f, hid);
    /* 我是chicken-401B，救救我，我会V你50 */
    if(!pix || !emb || emb_cap <= 0 || W <= 0 || H <= 0 || p <= 0 || p > 64 ||
       ch != 3 || hid <= 0 || hid > 65536 || W % p || H % p){
        fprintf(stderr, "[vision] patch=%d ch=%d, image %dx%d not divisible\n", p, ch, W, H);
        return -1;
    }
    int nx = W/p, ny = H/p;
    if(nx <= 0 || ny <= 0 || nx > INT_MAX / ny) return -1;
    int npatch = nx*ny;
    if(npatch > INT_MAX - 1) return -1;

    float *wpe = vt_load(f, "mmproj.patch_embed.weight", NULL);
    float *bpe = vt_load(f, "mmproj.patch_embed.bias", NULL);
    float *cls = vt_load(f, "mmproj.class_embd", NULL);
    int pos_n = 0;
    float *pos = vt_load(f, "mmproj.position_embd.weight", &pos_n);
    if(!wpe || !pos){ free(wpe); free(bpe); free(cls); free(pos); return -1; }

    int ntok = npatch + 1;
     

    int pos_tok = hid > 0 ? pos_n / hid : 0;
    if(ntok > pos_tok){
        fprintf(stderr, "[vision] image yields %d tokens, but position_embd only holds %d "
                "(image too large for this vision tower)\n", ntok, pos_tok);
        free(wpe); free(bpe); free(cls); free(pos); return -1;
    }
    if((size_t)ntok > SIZE_MAX / (size_t)hid ||
       (size_t)ntok * (size_t)hid > SIZE_MAX / sizeof(float)){
        free(wpe); free(bpe); free(cls); free(pos); return -1;
    }
    float *x = (float*)calloc((size_t)ntok*hid, sizeof(float));
    if(!x){ free(wpe); free(bpe); free(cls); free(pos); return -1; }

     
    if(cls) memcpy(x, cls, sizeof(float)*hid);

     
    if((size_t)p > SIZE_MAX / (size_t)p || 3u * (size_t)p * (size_t)p > SIZE_MAX / sizeof(float))
        { free(x); free(wpe); free(bpe); free(cls); free(pos); return -1; }
    float *pv = (float*)malloc(sizeof(float)*(size_t)(3*p*p));
    if(!pv){
        free(x); free(wpe); free(bpe); free(cls); free(pos);
        return -1;
    }
    for(int gy = 0; gy < ny; gy++){
        for(int gx = 0; gx < nx; gx++){
            int idx = 1 + gy*nx + gx;
            float *dst = x + (size_t)idx*hid;
            for(int c = 0; c < 3; c++)
                for(int yy = 0; yy < p; yy++)
                    for(int xx = 0; xx < p; xx++){
                        int px = gx*p + xx, py = gy*p + yy;
                        pv[(c*p + yy)*p + xx] = pix[((size_t)c*H + py)*W + px];
                    }
            vt_matvec(wpe, pv, 3*p*p, hid, dst);
            if(bpe) for(int i = 0; i < hid; i++) dst[i] += bpe[i];
        }
    }
     
    for(int t = 0; t < ntok; t++)
        for(int i = 0; i < hid; i++) x[(size_t)t*hid + i] += pos[(size_t)t*hid + i];

     
    int n_layer = 0;
    while(1){
        char nm[64]; snprintf(nm, sizeof nm, "mmproj.blk.%d.ln1.weight", n_layer);
        if(!vt_find(f, nm)) break;
        n_layer++;
        if(n_layer > 512){ fprintf(stderr, "[vision] too many layers\n"); free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv); return -1; }
    }

    if((size_t)ntok > SIZE_MAX / (size_t)hid ||
       (size_t)ntok * (size_t)hid > SIZE_MAX / (3 * sizeof(float))){
        free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv); return -1;
    }
    float *tmp = (float*)malloc(sizeof(float)*(size_t)ntok*hid);
    float *qkv = (float*)malloc(sizeof(float)*(size_t)ntok*3*hid);
    if(!tmp || !qkv){ free(tmp); free(qkv); free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv); return -1; }

    for(int L = 0; L < n_layer; L++){
        char nm[80];
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ln1.weight", L); float *ln1w = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ln1.bias",   L); float *ln1b = vt_load(f, nm, NULL);
         
        snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_qkv.weight", L); float *wqkv = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_qkv.bias",   L); float *bqkv = vt_load(f, nm, NULL);
        float *wq=NULL,*wk=NULL,*wv=NULL,*bq=NULL,*bk=NULL,*bv=NULL;
        if(!wqkv){
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_q.weight", L); wq = vt_load(f, nm, NULL);
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_k.weight", L); wk = vt_load(f, nm, NULL);
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_v.weight", L); wv = vt_load(f, nm, NULL);
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_q.bias",   L); bq = vt_load(f, nm, NULL);
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_k.bias",   L); bk = vt_load(f, nm, NULL);
            snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_v.bias",   L); bv = vt_load(f, nm, NULL);
        }
        snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_output.weight", L); float *wo = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.attn_output.bias",   L); float *bo = vt_load(f, nm, NULL);
        int separate = wqkv ? 0 : 1;
        if(!ln1w || !wo || (separate && (!wq || !wk || !wv))){
            free(ln1w);free(ln1b);free(wqkv);free(bqkv);free(wo);free(bo);
            free(wq);free(wk);free(wv);free(bq);free(bk);free(bv); break;
        }

         
        for(int t = 0; t < ntok; t++){
            mt_ref_layernorm(tmp + (size_t)t*hid, x + (size_t)t*hid, ln1w, ln1b, hid, 1e-5f);
            float *qq = qkv + (size_t)t*3*hid;
            if(separate){
                float *kk = qq + hid, *vv = kk + hid;
                vt_matvec(wq, tmp + (size_t)t*hid, hid, hid, qq);
                vt_matvec(wk, tmp + (size_t)t*hid, hid, hid, kk);
                vt_matvec(wv, tmp + (size_t)t*hid, hid, hid, vv);
                if(bq) for(int i = 0; i < hid; i++) qq[i] += bq[i];
                if(bk) for(int i = 0; i < hid; i++) kk[i] += bk[i];
                if(bv) for(int i = 0; i < hid; i++) vv[i] += bv[i];
            } else {
                vt_matvec(wqkv, tmp + (size_t)t*hid, hid, 3*hid, qq);
                if(bqkv) for(int i = 0; i < 3*hid; i++) qq[i] += bqkv[i];
            }
        }
         
        vt_attention(ntok, hid, n_head, qkv, wo, bo, tmp);
        for(size_t i = 0; i < (size_t)ntok*hid; i++) x[i] += tmp[i];

         
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ln2.weight", L); float *ln2w = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ln2.bias",   L); float *ln2b = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ffn_up.weight",   L); float *wu = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ffn_up.bias",     L); float *bu = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ffn_down.weight", L); float *wd = vt_load(f, nm, NULL);
        snprintf(nm, sizeof nm, "mmproj.blk.%d.ffn_down.bias",   L); float *bd = vt_load(f, nm, NULL);
        int ff = 0;
        { mt_gguf_tensor_info *tu = vt_find(f, nm[0] ? nm : ""); (void)tu; }
         
        {
            char n2[80]; snprintf(n2, sizeof n2, "mmproj.blk.%d.ffn_down.weight", L);
            mt_gguf_tensor_info *td = vt_find(f, n2);
            if(td && td->dims[0] > 0 && td->dims[0] <= (uint64_t)(1 << 20)) ff = (int)td->dims[0];
            else ff = 0;
        }
        if(ln2w && wu && wd && ff > 0 && (size_t)ff <= SIZE_MAX / sizeof(float)){
            float *h = (float*)malloc(sizeof(float)*ff);
            if(!h){
                fprintf(stderr, "[vision] out of memory for FFN buffer (%d floats)\n", ff);
                free(ln2w); free(ln2b); free(wu); free(bu); free(wd); free(bd);
                break;
            }
            for(int t = 0; t < ntok; t++){
                mt_ref_layernorm(tmp + (size_t)t*hid, x + (size_t)t*hid, ln2w, ln2b, hid, 1e-5f);
                vt_matvec(wu, tmp + (size_t)t*hid, hid, ff, h);
                if(bu) for(int i = 0; i < ff; i++) h[i] += bu[i];
                for(int i = 0; i < ff; i++) h[i] = vt_gelu(h[i]);
                vt_matvec(wd, h, ff, hid, tmp + (size_t)t*hid);
                if(bd) for(int i = 0; i < hid; i++) tmp[(size_t)t*hid + i] += bd[i];
                for(int i = 0; i < hid; i++) x[(size_t)t*hid + i] += tmp[(size_t)t*hid + i];
            }
            free(h);
        }
        free(ln1w);free(ln1b);free(wqkv);free(bqkv);free(wo);free(bo);
        free(wq);free(wk);free(wv);free(bq);free(bk);free(bv);
        free(ln2w);free(ln2b);free(wu);free(bu);free(wd);free(bd);
    }

     
    int outd = hid;
    float *proj = vt_load(f, "mmproj.proj.weight", NULL);
    float *pln  = vt_load(f, "mmproj.post_ln.weight", NULL);
    float *plnb = vt_load(f, "mmproj.post_ln.bias", NULL);
    float *cls_out = (float*)malloc(sizeof(float)*hid);
    if(!cls_out){
        free(proj); free(pln); free(plnb);
        free(tmp); free(qkv); free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv);
        return -1;
    }
    if(pln) mt_ref_layernorm(cls_out, x, pln, plnb, hid, 1e-5f);
    else    memcpy(cls_out, x, sizeof(float)*hid);

    if(proj){
        mt_gguf_tensor_info *tp = vt_find(f, "mmproj.proj.weight");
        if(tp && tp->n_dims == 2 && (int)tp->dims[0] == hid) outd = (int)tp->dims[1];
    }
    if(emb && (outd <= 0 || outd > emb_cap)){
        fprintf(stderr, "[vision] emb_dim=%d exceeds caller buffer %d\n", outd, emb_cap);
        free(proj); free(pln); free(plnb); free(cls_out);
        free(tmp); free(qkv); free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv);
        return -1;
    }
    if(proj && emb){
        float *b = vt_load(f, "mmproj.proj.bias", NULL);
        vt_matvec(proj, cls_out, hid, outd, emb);
        if(b) for(int i = 0; i < outd; i++) emb[i] += b[i];
        free(b);
    } else if(emb){
        memcpy(emb, cls_out, sizeof(float)*(size_t)(outd < hid ? outd : hid));
    }
    if(emb_dim) *emb_dim = outd;
    if(n_tok_out) *n_tok_out = ntok;

    free(proj); free(pln); free(plnb); free(cls_out);
    free(tmp); free(qkv); free(x); free(wpe); free(bpe); free(cls); free(pos); free(pv);
    return 0;
}
