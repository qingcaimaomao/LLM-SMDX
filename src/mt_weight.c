/* Weight */

#include <stdio.h>

/* 我为何做梦都离不开学校 */
/* 我为什么在梦里都会被打骂 */
/* 去他妈的世界 */
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include "mt_mtmd.h"
#include "mt_quant.h"
#include <limits.h>

uint16_t fp32_to_fp16(float f);    

#define MT_R  "\033[0m"
#define MT_C  "\033[1;36m"
#define MT_S  "\033[1;35m"
#define MT_O  "\033[1;33m"
#define MT_D  "\033[2m"
#define MT_G  "\033[32m"
#define MT_E  "\033[1;91m"

 
static void w32(uint8_t *p, uint32_t v){ p[0]=v&255; p[1]=(v>>8)&255; p[2]=(v>>16)&255; p[3]=(v>>24)&255; }
static void w64(uint8_t *p, uint64_t v){ w32(p,(uint32_t)v); w32(p+4,(uint32_t)(v>>32)); }
static uint32_t r32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static uint64_t r64(const uint8_t *p){ return (uint64_t)r32(p)|((uint64_t)r32(p+4)<<32); }

 
 
static const char *jval(const char *obj, const char *key, char *out, size_t outsz){
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if(!p) return NULL;
    p += strlen(pat);
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    if(*p != ':') return NULL;
    p++;
    while(*p==' '||*p=='\t'||*p=='\n'||*p=='\r') p++;
    size_t n = 0;
    if(*p=='"'){
        p++;
        while(*p && *p!='"' && n+1<outsz) out[n++] = *p++;
    } else {
        while(*p && *p!=',' && *p!='}' && *p!=']' && n+1<outsz){
            if(*p!=' ' && *p!='\n' && *p!='\t' && *p!='\r') out[n++] = *p;
            p++;
        }
    }
    out[n] = 0;
    return out;
}

 
static int jarray(const char *obj, const char *key, uint64_t *out, int maxn){
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(obj, pat);
    if(!p) return 0;
    p = strchr(p, '[');
    if(!p) return 0;
    p++;
    int n = 0;
    while(*p && n < maxn){
        while(*p && *p != ']' && (*p < '0' || *p > '9')) p++;    
        if(!*p || *p == ']') break;
        char *q = NULL;
        uint64_t v = strtoull(p, &q, 10);
        if(!q || q == p) break;
        out[n++] = v;
        p = q;
    }
    return n;
}

static int jint(const char *obj, const char *key, int def){
    char b[64];
    const char *v = jval(obj, key, b, sizeof b);
    return v ? atoi(b) : def;
}
static double jfloat(const char *obj, const char *key, double def){
    char b[64];
    const char *v = jval(obj, key, b, sizeof b);
    return v ? atof(b) : def;
}

 
static const char *obj_end(const char *p){
    int depth = 0;
    const char *q = p;
    if(*q != '{') return NULL;
    for(; *q; q++){
        if(*q=='{') depth++;
        else if(*q=='}'){ depth--; if(depth==0) return q; }
        else if(*q=='"'){ q++; while(*q && *q!='"') { if(*q=='\\') q++; q++; } }
    }
    return NULL;
}

 
typedef struct {
    char     hf_name[160];
    char     gguf_name[200];
    char     dtype[12];
    int      ndim;
    uint64_t shape[4];
    uint64_t begin, end;       
    char     file[512];
} wtensor;

static int dtype_type_id(const char *d){
    if(!strcmp(d,"F32"))  return MT_GGML_TYPE_F32;
    if(!strcmp(d,"F16"))  return MT_GGML_TYPE_F16;
    if(!strcmp(d,"BF16")) return MT_GGML_TYPE_BF16;
    return -1;
}

static __attribute__((unused)) const char *type_name(int t){
    switch(t){
        case MT_GGML_TYPE_F32: return "F32";
        case MT_GGML_TYPE_F16: return "F16";
        case MT_GGML_TYPE_BF16: return "BF16";
        default: return "?";
    }
}

 
static int map_name(const char *hf, char *out, size_t outsz){
     
    if(strstr(hf,"vision") || strstr(hf,"visual") || strstr(hf,"mmproj")){
        if(strncmp(hf,"mmproj.",7)==0) snprintf(out,outsz,"%s",hf);
        else snprintf(out,outsz,"mmproj.%s",hf);
        return 1;
    }
    if(!strcmp(hf,"wte.weight"))  { snprintf(out,outsz,"token_embd.weight"); return 0; }
    if(!strcmp(hf,"wpe.weight"))  { snprintf(out,outsz,"position_embd.weight"); return 0; }
    if(!strcmp(hf,"ln_f.weight")) { snprintf(out,outsz,"output_norm.weight"); return 0; }
    if(!strcmp(hf,"ln_f.bias"))   { snprintf(out,outsz,"output_norm.bias"); return 0; }
    if(!strcmp(hf,"lm_head.weight")){ snprintf(out,outsz,"output.weight"); return 0; }

     
    int L; char rest[128];
    if(sscanf(hf,"h.%d.%127s",&L,rest)==2){
        if(!strcmp(rest,"ln_1.weight"))    snprintf(out,outsz,"blk.%d.attn_norm.weight",L);
        else if(!strcmp(rest,"ln_1.bias")) snprintf(out,outsz,"blk.%d.attn_norm.bias",L);
        else if(!strcmp(rest,"attn.c_attn.weight")) snprintf(out,outsz,"blk.%d.attn_qkv.weight",L);
        else if(!strcmp(rest,"attn.c_attn.bias"))   snprintf(out,outsz,"blk.%d.attn_qkv.bias",L);
        else if(!strcmp(rest,"attn.c_proj.weight")) snprintf(out,outsz,"blk.%d.attn_output.weight",L);
        else if(!strcmp(rest,"attn.c_proj.bias"))   snprintf(out,outsz,"blk.%d.attn_output.bias",L);
        else if(!strcmp(rest,"ln_2.weight"))    snprintf(out,outsz,"blk.%d.ffn_norm.weight",L);
        else if(!strcmp(rest,"ln_2.bias"))      snprintf(out,outsz,"blk.%d.ffn_norm.bias",L);
        else if(!strcmp(rest,"mlp.c_fast.weight")) snprintf(out,outsz,"blk.%d.ffn_up.weight",L);
        else if(!strcmp(rest,"mlp.c_fast.bias"))   snprintf(out,outsz,"blk.%d.ffn_up.bias",L);
        else if(!strcmp(rest,"mlp.c_proj.weight")) snprintf(out,outsz,"blk.%d.ffn_down.weight",L);
        else if(!strcmp(rest,"mlp.c_proj.bias"))   snprintf(out,outsz,"blk.%d.ffn_down.bias",L);
        else return -1;
        return 0;
    }

     
    if(!strcmp(hf,"model.embed_tokens.weight")){ snprintf(out,outsz,"token_embd.weight"); return 0; }
    if(!strcmp(hf,"model.norm.weight"))        { snprintf(out,outsz,"output_norm.weight"); return 0; }
    if(sscanf(hf,"model.layers.%d.%127s",&L,rest)==2){
        if(!strcmp(rest,"input_layernorm.weight"))  snprintf(out,outsz,"blk.%d.attn_norm.weight",L);
        else if(!strcmp(rest,"post_attention_layernorm.weight")) snprintf(out,outsz,"blk.%d.ffn_norm.weight",L);
        else if(!strncmp(rest,"self_attn.q_proj",16)) snprintf(out,outsz,"blk.%d.attn_q%s",L,rest+16);
        else if(!strncmp(rest,"self_attn.k_proj",16)) snprintf(out,outsz,"blk.%d.attn_k%s",L,rest+16);
        else if(!strncmp(rest,"self_attn.v_proj",16)) snprintf(out,outsz,"blk.%d.attn_v%s",L,rest+16);
        else if(!strncmp(rest,"self_attn.o_proj",16)) snprintf(out,outsz,"blk.%d.attn_output%s",L,rest+16);
        else if(!strncmp(rest,"mlp.gate_proj",13)) snprintf(out,outsz,"blk.%d.ffn_gate%s",L,rest+13);
        else if(!strncmp(rest,"mlp.up_proj",11))   snprintf(out,outsz,"blk.%d.ffn_up%s",L,rest+11);
        else if(!strncmp(rest,"mlp.down_proj",13)) snprintf(out,outsz,"blk.%d.ffn_down%s",L,rest+13);
        else return -1;
        return 0;
    }
    return -1;
}

 
static char  **g_tokens = NULL;
static int     g_ntok   = 0;
static int    *g_toktype = NULL;
static char  **g_merges = NULL;
static int     g_nmerge = 0;
static mt_gguf_file *g_vocab_src = NULL;

static void load_vocab(const char *path){
    g_vocab_src = mt_gguf_open(path, 0);
    if(!g_vocab_src){ fprintf(stderr, MT_E "error: " MT_R "cannot open vocab source %s\n", path); return; }

/*
 * 中式教育毁了无数的孩子，衡水中学是中国最恐怖的地方
 */
    mt_gguf_kv *kv;
    if((kv = mt_gguf_find_kv(g_vocab_src, "tokenizer.ggml.tokens")) && kv->type == MT_GGUF_TYPE_ARRAY){
        mt_gguf_array *a = (mt_gguf_array*)kv->value;
        if(a->count > (uint64_t)INT_MAX) { fprintf(stderr, MT_E "error: " MT_R "too many vocab tokens\n"); return; }
        g_tokens = (char**)a->items; g_ntok = (int)a->count;
    }
    if((kv = mt_gguf_find_kv(g_vocab_src, "tokenizer.ggml.token_type")) && kv->type == MT_GGUF_TYPE_ARRAY){
        mt_gguf_array *a = (mt_gguf_array*)kv->value;
        if(a->count > (uint64_t)INT_MAX) return;
        g_toktype = (int*)malloc(sizeof(int) * (size_t)(a->count ? a->count : 1));
        if(!g_toktype){ fprintf(stderr, MT_E "error: " MT_R "out of memory for token types\n"); return; }
        for(uint64_t i = 0; i < a->count; i++) g_toktype[i] = ((void**)a->items)[i] ? *(int*)((void**)a->items)[i] : 0;
    }
    if((kv = mt_gguf_find_kv(g_vocab_src, "tokenizer.ggml.merges")) && kv->type == MT_GGUF_TYPE_ARRAY){
        mt_gguf_array *a = (mt_gguf_array*)kv->value;
        if(a->count > (uint64_t)INT_MAX) { fprintf(stderr, MT_E "error: " MT_R "too many merges\n"); return; }
        g_merges = (char**)a->items; g_nmerge = (int)a->count;
    }
    printf("  " MT_D "vocab borrowed: %d tokens, %d merges" MT_R "\n", g_ntok, g_nmerge);
}

 
static wtensor *T = NULL;
static int nT = 0, capT = 0;

static int add_tensor(const char *hf, const char *file, const char *dtype,
                      int ndim, uint64_t *shape, uint64_t b, uint64_t e){
    char g[200];
    int kind = map_name(hf, g, sizeof g);
    if(kind < 0) return 0;                  
    if(nT == capT){
        if(capT > INT_MAX / 2) return -1;
        int newcap = capT ? capT*2 : 256;
        wtensor *nt = (wtensor*)realloc(T, (size_t)newcap * sizeof(wtensor));
        if(!nt) return -1;
        T = nt; capT = newcap;
    }
    wtensor *t = &T[nT++];
    memset(t, 0, sizeof *t);
    snprintf(t->hf_name, sizeof t->hf_name, "%s", hf);
    snprintf(t->gguf_name, sizeof t->gguf_name, "%s", g);
    snprintf(t->dtype, sizeof t->dtype, "%s", dtype);
    t->ndim = ndim;
    for(int i=0;i<ndim && i<4;i++) t->shape[i] = shape[i];
    t->begin = b; t->end = e;
    snprintf(t->file, sizeof t->file, "%.*s", (int)sizeof t->file - 1, file);
    return 1;
}

static int read_safetensors(const char *path){
    FILE *fp = fopen(path, "rb");
    if(!fp){ fprintf(stderr, MT_E "error: " MT_R "cannot open %s\n", path); return -1; }
    uint8_t h8[8];
    if(fread(h8,1,8,fp)!=8){ fclose(fp); return -1; }
    uint64_t hlen = r64(h8);
    if(hlen == 0 || hlen > (1u<<26)){ fclose(fp); return -1; }
    struct stat sst;
    if(fstat(fileno(fp), &sst) != 0 || sst.st_size < 0 ||
       (uint64_t)sst.st_size < 8 + hlen){ fclose(fp); return -1; }
    uint64_t data_start = 8 + hlen;
    uint64_t file_size = (uint64_t)sst.st_size;
    char *hdr = (char*)malloc((size_t)hlen+1);
    if(!hdr){ fclose(fp); return -1; }
    if(fread(hdr,1,(size_t)hlen,fp)!=(size_t)hlen){ free(hdr); fclose(fp); return -1; }
    hdr[hlen] = 0;

    const char *p = hdr;
    while((p = strchr(p, '"')) != NULL){
        const char *ks = ++p;
        const char *ke = strchr(ks, '"');
        if(!ke) break;
        char key[160]; size_t kl = (size_t)(ke-ks); if(kl>=sizeof key) kl = sizeof key-1;
        memcpy(key, ks, kl); key[kl]=0;
        p = ke+1;
        while(*p==' '||*p==':') p++;
        if(*p!='{'){ p = ke+1; continue; }
        const char *oe = obj_end(p);
        if(!oe){ p = ke+1; continue; }
        if(strcmp(key,"__metadata__")!=0){
            char dt[16]={0};
            uint64_t shape[4]={0,0,0,0}, offs[2]={0,0};
            if(jval(p,"dtype",dt,sizeof dt)){
                int ndim = jarray(p,"shape",shape,4);
                int nof  = jarray(p,"data_offsets",offs,2);
                if(ndim > 0 && nof == 2 &&
                   offs[0] <= offs[1] &&
                   offs[1] <= file_size - data_start){
                     
                    int added = add_tensor(key, path, dt, ndim, shape,
                               offs[0] + data_start, offs[1] + data_start);
                    if(added < 0){ free(hdr); fclose(fp); return -1; }
                }
            }
        }
        p = oe + 1;
    }
    free(hdr); fclose(fp);
    return 0;
}

static uint8_t *build_kv(const char *arch, const char *name, int n_layer, int n_ctx,
                         int n_embd, int n_ff, int n_head, double eps,
                         const char **tokens, int n_tok, int *toktypes, int n_merges,
                         const char **merges, int bos, int eos, size_t *out_len, int *out_nkv){
    size_t cap = 1u<<20, len = 0;
    uint8_t *b = (uint8_t*)malloc(cap);
    if(!b) return NULL;
#define KV_GROW(n) do{ size_t _need=(n); if(len+_need>cap){ \
        size_t _nc=len+_need+4096; uint8_t *_nb=(uint8_t*)realloc(b,_nc); \
        if(!_nb){ free(b); return NULL; } b=_nb; cap=_nc; } }while(0)
#define KVSTR(k,v) do{ size_t _kl=strlen(k), _vl=strlen(v); \
        KV_GROW(8+_kl+4+8+_vl); \
        w64(b+len,_kl); memcpy(b+len+8,k,_kl); len+=8+_kl; w32(b+len,8); len+=4; \
        w64(b+len,_vl); memcpy(b+len+8,v,_vl); len+=8+_vl; }while(0)
#define KVU32(k,v) do{ size_t _kl=strlen(k); \
        KV_GROW(8+_kl+4+4); \
        w64(b+len,_kl); memcpy(b+len+8,k,_kl); len+=8+_kl; w32(b+len,4); len+=4; \
        w32(b+len,(uint32_t)(v)); len+=4; }while(0)
#define KVF32(k,v) do{ size_t _kl=strlen(k); \
        KV_GROW(8+_kl+4+4); \
        w64(b+len,_kl); memcpy(b+len+8,k,_kl); len+=8+_kl; w32(b+len,6); len+=4; \
        { float _fv=(float)(v); memcpy(b+len,&_fv,4); } len+=4; }while(0)

    char key[96];
    int nkv = 0;

    snprintf(key,sizeof key,"general.architecture"); KVSTR(key, arch); nkv++;
    snprintf(key,sizeof key,"general.name");         KVSTR(key, name); nkv++;
    snprintf(key,sizeof key,"%s.block_count",arch);        KVU32(key,n_layer); nkv++;
    snprintf(key,sizeof key,"%s.context_length",arch);     KVU32(key,n_ctx); nkv++;
    snprintf(key,sizeof key,"%s.embedding_length",arch);   KVU32(key,n_embd); nkv++;
    snprintf(key,sizeof key,"%s.feed_forward_length",arch);KVU32(key,n_ff); nkv++;
    snprintf(key,sizeof key,"%s.attention.head_count",arch);KVU32(key,n_head); nkv++;
    snprintf(key,sizeof key,"%s.attention.layer_norm_epsilon",arch); KVF32(key,eps); nkv++;
    snprintf(key,sizeof key,"general.file_type"); KVU32(key,0); nkv++;

    snprintf(key,sizeof key,"tokenizer.ggml.model"); KVSTR(key,"gpt2"); nkv++;
    if(tokens && n_tok>0){
        snprintf(key,sizeof key,"tokenizer.ggml.tokens");
        size_t kl = strlen(key);
        size_t n = 8+kl+4+4+8;
        for(int i=0;i<n_tok;i++) n += 8+strlen(tokens[i]);
        if(len+n>cap){ cap=len+n+4096; b=realloc(b,cap); }
        w64(b+len,kl); memcpy(b+len+8,key,kl); len+=8+kl;
        w32(b+len,9); len+=4; w32(b+len,8); len+=4; w64(b+len,(uint64_t)n_tok); len+=8;
        for(int i=0;i<n_tok;i++){ size_t sl=strlen(tokens[i]); w64(b+len,sl); memcpy(b+len+8,tokens[i],sl); len+=8+sl; }
        nkv++;
        if(toktypes){
            snprintf(key,sizeof key,"tokenizer.ggml.token_type");
            size_t kl2 = strlen(key); size_t n2 = 8+kl2+4+4+8+4*(size_t)n_tok;
            if(len+n2>cap){ cap=len+n2+4096; b=realloc(b,cap); }
            w64(b+len,kl2); memcpy(b+len+8,key,kl2); len+=8+kl2;
            w32(b+len,9); len+=4; w32(b+len,5); len+=4; w64(b+len,(uint64_t)n_tok); len+=8;
            for(int i=0;i<n_tok;i++){ w32(b+len,(uint32_t)toktypes[i]); len+=4; }
            nkv++;
        }
    }
    if(merges && n_merges>0){
        snprintf(key,sizeof key,"tokenizer.ggml.merges");
        size_t kl = strlen(key);
        size_t n = 8+kl+4+4+8;
        for(int i=0;i<n_merges;i++) n += 8+strlen(merges[i]);
        if(len+n>cap){ cap=len+n+4096; b=realloc(b,cap); }
        w64(b+len,kl); memcpy(b+len+8,key,kl); len+=8+kl;
        w32(b+len,9); len+=4; w32(b+len,8); len+=4; w64(b+len,(uint64_t)n_merges); len+=8;
        for(int i=0;i<n_merges;i++){ size_t sl=strlen(merges[i]); w64(b+len,sl); memcpy(b+len+8,merges[i],sl); len+=8+sl; }
        nkv++;
    }
     
    if(bos<0 || eos<0){
        for(int i = 0; i < n_tok; i++){
            const char *t = tokens[i];
            if(!t) continue;
            if(bos<0 && (strstr(t,"<bos>") || !strcmp(t,"<s>") || !strcmp(t,"<|startoftext|>"))) bos = i;
            if(eos<0 && (strstr(t,"<eos>") || !strcmp(t,"</s>") || !strcmp(t,"<|endoftext|>"))) eos = i;
        }
    }
    if(bos>=0){ snprintf(key,sizeof key,"tokenizer.ggml.bos_token_id"); KVU32(key,bos); nkv++; }
    if(eos>=0){ snprintf(key,sizeof key,"tokenizer.ggml.eos_token_id"); KVU32(key,eos); nkv++; }
#undef KVSTR
#undef KVU32
#undef KVF32
    *out_len = len;
    if(out_nkv) *out_nkv = nkv;
    return b;
}

/* 好想买安伯尼克的cubexx */

int main(int argc, char **argv){
    if(argc < 3){ goto help; }
    const char *dir = argv[1];
    const char *out = argv[2];
    int to_f16 = 0, want_mtmd = 0;
    const char *force_arch = NULL, *model_name = "converted", *vocab_from = NULL;
    int qtype = -1;

    for(int i=3;i<argc;i++){
        if(!strcmp(argv[i],"--f16")) to_f16 = 1;
        else if(!strcmp(argv[i],"--mtmd")) want_mtmd = 1;
        else if(!strcmp(argv[i],"--arch") && i+1<argc) force_arch = argv[++i];
        else if(!strcmp(argv[i],"--name") && i+1<argc) model_name = argv[++i];
        else if(!strcmp(argv[i],"--vocab-from") && i+1<argc) vocab_from = argv[++i];
        else if(!strcmp(argv[i],"--quant") && i+1<argc){
            const char *q = argv[++i];
            if(!strcmp(q,"q8_0"))      qtype = MT_GGML_TYPE_Q8_0;
            else if(!strcmp(q,"q6_k")) qtype = MT_GGML_TYPE_Q6_K;
            else if(!strcmp(q,"q5_k")) qtype = MT_GGML_TYPE_Q5_K;
            else if(!strcmp(q,"q5_1")) qtype = MT_GGML_TYPE_Q5_1;
            else if(!strcmp(q,"q5_0")) qtype = MT_GGML_TYPE_Q5_0;
            else if(!strcmp(q,"q4_k")) qtype = MT_GGML_TYPE_Q4_K;
            else if(!strcmp(q,"q3_k")) qtype = MT_GGML_TYPE_Q3_K;
            else if(!strcmp(q,"q2_k")) qtype = MT_GGML_TYPE_Q2_K;
            else if(!strcmp(q,"q4_1")) qtype = MT_GGML_TYPE_Q4_1;
            else if(!strcmp(q,"q4_0")) qtype = MT_GGML_TYPE_Q4_0;
            else if(!strcmp(q,"iq4_nl")) qtype = MT_GGML_TYPE_IQ4_NL;
            else if(!strcmp(q,"iq4_xs")) qtype = MT_GGML_TYPE_IQ4_XS;
            else if(!strcmp(q,"iq2_xxs")) qtype = MT_GGML_TYPE_IQ2_XXS;
            else if(!strcmp(q,"iq3_xxs")) qtype = MT_GGML_TYPE_IQ3_XXS;
            else if(!strcmp(q,"iq2_xs"))  qtype = MT_GGML_TYPE_IQ2_XS;
            else if(!strcmp(q,"iq3_s"))   qtype = MT_GGML_TYPE_IQ3_S;
            else if(!strcmp(q,"iq2_s"))   qtype = MT_GGML_TYPE_IQ2_S;
            else if(!strcmp(q,"iq1_s"))   qtype = MT_GGML_TYPE_IQ1_S;
            else if(!strcmp(q,"iq1_m"))   qtype = MT_GGML_TYPE_IQ1_M;
            else if(!strcmp(q,"mxfp4")) qtype = MT_GGML_TYPE_MXFP4;
            else if(!strcmp(q,"tq2_0")) qtype = MT_GGML_TYPE_TQ2_0;
            else if(!strcmp(q,"tq1_0")) qtype = MT_GGML_TYPE_TQ1_0;
            else { fprintf(stderr, MT_E "error: " MT_R "unknown --quant %s\n", q); return 1; }
        }
        else if(!strcmp(argv[i],"-h")||!strcmp(argv[i],"--help")) goto help;
    }

     
    char cfgp[600]; snprintf(cfgp,sizeof cfgp,"%s/config.json",dir);
    char *cfg = NULL; size_t cfg_len = 0;
    { FILE *fp=fopen(cfgp,"rb"); if(fp){ fseek(fp,0,SEEK_END); cfg_len=(size_t)ftell(fp); fseek(fp,0,SEEK_SET);
        cfg=(char*)malloc(cfg_len+1); if(cfg && fread(cfg,1,cfg_len,fp)==cfg_len){ cfg[cfg_len]=0; } else { free(cfg); cfg=NULL; } fclose(fp);} }
    if(!cfg){ fprintf(stderr, MT_E "error: " MT_R "%s not found (是 HF 目录吗？)\n", cfgp); return 1; }

    char arch[32] = "gpt2";
    if(force_arch) snprintf(arch,sizeof arch,"%s",force_arch);
    else {
        char m[64]={0};
        if(jval(cfg,"model_type",m,sizeof m) || jval(cfg,"architectures",m,sizeof m)){
            if(strstr(m,"llama")||strstr(m,"mistral")||strstr(m,"qwen2")) snprintf(arch,sizeof arch,"llama");
            else if(strstr(m,"gpt2")) snprintf(arch,sizeof arch,"gpt2");
        }
    }
    int n_layer = jint(cfg,"n_layer", jint(cfg,"num_hidden_layers",12));
    int n_embd  = jint(cfg,"n_embd",  jint(cfg,"hidden_size",768));
    int n_ff    = jint(cfg,"n_inner", jint(cfg,"intermediate_size",4*n_embd));
    int n_head  = jint(cfg,"n_head",  jint(cfg,"num_attention_heads",12));
    int n_ctx   = jint(cfg,"n_positions", jint(cfg,"max_position_embeddings",1024));
    double eps  = jfloat(cfg,"layer_norm_epsilon", jfloat(cfg,"rms_norm_eps",1e-5));
    int vocab   = jint(cfg,"vocab_size",50257);
    int bos     = jint(cfg,"bos_token_id",-1);
    int eos     = jint(cfg,"eos_token_id",-1);
     

    printf("\n  " MT_C "llm-smdx-weight" MT_R "  %s\n", dir);
    printf("  " MT_D "arch=%s layers=%d embd=%d ff=%d heads=%d ctx=%d eps=%.1e vocab=%d" MT_R "\n",
           arch,n_layer,n_embd,n_ff,n_head,n_ctx,eps,vocab);

     
    DIR *d = opendir(dir);
    if(!d){ fprintf(stderr, MT_E "error: " MT_R "cannot open dir\n"); return 1; }
    struct dirent *de;
    int nfiles = 0;
    while((de = readdir(d))){
        size_t L = strlen(de->d_name);
        if(L > 12 && !strcmp(de->d_name + L - 12, ".safetensors")){
            char fp[700]; snprintf(fp,sizeof fp,"%s/%s",dir,de->d_name);
            read_safetensors(fp); nfiles++;
        }
    }
    closedir(d);
    if(!nfiles){ fprintf(stderr, MT_E "error: " MT_R "no *.safetensors in %s\n", dir); return 1; }

    int nvis = 0; for(int i=0;i<nT;i++) if(!strncmp(T[i].gguf_name,"mmproj.",7)) nvis++;
    printf("  " MT_D "tensors: %d mapped, %d of them visual" MT_R "\n", nT, nvis);

     
    if(vocab_from) load_vocab(vocab_from);
    (void)vocab;

     
    size_t kv_len = 0; int nkv = 0;
    uint8_t *kv = build_kv(arch, model_name, n_layer, n_ctx, n_embd, n_ff, n_head, eps,
                           (const char**)g_tokens, g_ntok, g_toktype, g_nmerge,
                           (const char**)g_merges, bos, eos, &kv_len, &nkv);
    if(!kv){ fprintf(stderr, MT_E "error: " MT_R "oom\n"); return 1; }

     
    uint64_t *offs = (uint64_t*)calloc((size_t)nT, sizeof(uint64_t));
    uint32_t *ofty = (uint32_t*)calloc((size_t)nT, sizeof(uint32_t));
    uint64_t *ofnb = (uint64_t*)calloc((size_t)nT, sizeof(uint64_t));
    uint64_t total = 0;
    int n_skip_q = 0; long skip_rows = 0;       

    for(int i = 0; i < nT; i++){
        int nd = T[i].ndim;
        int64_t ne[4] = {1,1,1,1};
        for(int k = 0; k < nd; k++) ne[k] = (int64_t)T[i].shape[nd - 1 - k];    
        int src_ty = dtype_type_id(T[i].dtype);
        int ty = src_ty;
        if(to_f16 && ty == MT_GGML_TYPE_F32) ty = MT_GGML_TYPE_F16;
        if(qtype >= 0 && nd >= 2 && src_ty == MT_GGML_TYPE_F32){
            int blk = mt_type_blck((uint32_t)qtype);
             
            int keep_f32 = !strncmp(T[i].gguf_name,"token_embd",10) ||
                           !strncmp(T[i].gguf_name,"output.",7)     ||
                           !strncmp(T[i].gguf_name,"position_embd",13);
            if(!keep_f32 && ne[0] % blk == 0) ty = qtype;
            else if(!keep_f32 && qtype >= 0){ n_skip_q++; skip_rows = ne[0]; }
        }
        uint32_t ue[4] = {(uint32_t)ne[0],(uint32_t)ne[1],(uint32_t)ne[2],(uint32_t)ne[3]};
        long nb = (ty == src_ty && !to_f16 && qtype < 0)
                    ? (long)(T[i].end - T[i].begin)
                    : mt_mtml_nbytes((uint32_t)ty, (uint32_t)nd, ue);
        if(nb <= 0) nb = (long)(T[i].end - T[i].begin);
        ofty[i] = (uint32_t)ty;
        ofnb[i] = (uint64_t)nb;
        offs[i] = total;
        if((uint64_t)nb > UINT64_MAX - total){
            fprintf(stderr, MT_E "error: " MT_R "tensor data too large\n"); return 1;
        }
        total += (uint64_t)nb;
    }

     
    size_t dir_len = 0;
    for(int i = 0; i < nT; i++){
        size_t nl = strlen(T[i].gguf_name);
        size_t add = 8 + nl + 4 + 8*(size_t)T[i].ndim + 4 + 8;
        if(nl > SIZE_MAX - add || dir_len > SIZE_MAX - add){
            fprintf(stderr, MT_E "error: " MT_R "tensor dir too large\n"); return 1;
        }
        dir_len += add;
    }
    uint8_t *dirb = (uint8_t*)malloc(dir_len);
    if(!dirb){ fprintf(stderr, MT_E "error: " MT_R "out of memory for tensor dir\n"); return 1; }
    uint8_t *p = dirb;
    for(int i = 0; i < nT; i++){
        int nd = T[i].ndim;
        size_t nl = strlen(T[i].gguf_name);
        w64(p, nl); memcpy(p+8, T[i].gguf_name, nl); p += 8+nl;
        w32(p, (uint32_t)nd); p += 4;
        for(int k = nd-1; k >= 0; k--){ w64(p, T[i].shape[k]); p += 8; }    
        w32(p, ofty[i]); p += 4;
        w64(p, offs[i]); p += 8;
    }

    if(kv_len > UINT64_MAX - dir_len - 64 || total > UINT64_MAX - 32){
        fprintf(stderr, MT_E "error: " MT_R "GGUF too large\n"); return 1;
    }
    uint64_t data_off = (24 + kv_len + dir_len + 31)/32*32;
    uint64_t data_len = ((total + 31)/32)*32;
    if(data_len > UINT64_MAX - data_off){
        fprintf(stderr, MT_E "error: " MT_R "GGUF data too large\n"); return 1;
    }
    uint64_t file_end  = data_off + data_len;

    FILE *of = fopen(out, "wb");
    if(!of){ fprintf(stderr, MT_E "error: " MT_R "cannot create %s\n", out); return 1; }
    uint8_t h4[24];
    memcpy(h4,"GGUF",4); w32(h4+4,3); w64(h4+8,(uint64_t)nT); w64(h4+16,(uint64_t)nkv);
    if(fwrite(h4,1,24,of) != 24 ||
       fwrite(kv,1,kv_len,of) != kv_len ||
       fwrite(dirb,1,dir_len,of) != dir_len){
        fprintf(stderr, MT_E "error: " MT_R "short write while writing GGUF header\n");
        fclose(of); remove(out); return 1;
    }
    long pad = (long)(data_off - (24+kv_len+dir_len));
    for(long i2=0;i2<pad;i2++) if(fputc(0, of) == EOF){ fclose(of); return 1; }

     
    {
        uint8_t *f32buf = NULL;
        size_t f32cap = 0;
        for(int i = 0; i < nT; i++){
            FILE *sf = fopen(T[i].file, "rb");
            if(!sf){ fprintf(stderr, MT_E "error: " MT_R "reopen %s\n", T[i].file); fclose(of); return 1; }
            if(fseeko(sf, (off_t)T[i].begin, SEEK_SET) != 0){
                fprintf(stderr, MT_E "error: " MT_R "seek %s\n", T[i].file); fclose(sf); fclose(of); return 1;
            }
            uint64_t raw = T[i].end - T[i].begin;
            if(raw == 0 || raw > (uint64_t)SIZE_MAX){
                fprintf(stderr, MT_E "error: " MT_R "bad tensor size\n"); fclose(of); return 1;
            }
            uint8_t *buf = (uint8_t*)malloc((size_t)raw);
            if(!buf){ fprintf(stderr, MT_E "error: " MT_R "out of memory for %s\n", T[i].gguf_name); fclose(of); return 1; }
            if(fread(buf,1,(size_t)raw,sf) != (size_t)raw){ fclose(sf); free(buf); fclose(of); return 1; }
            fclose(sf);

            int src_ty = dtype_type_id(T[i].dtype);
            if(ofty[i] == (uint32_t)src_ty && ofnb[i] == raw){
                if(fwrite(buf,1,(size_t)raw,of) != (size_t)raw){ free(buf); fclose(of); return 1; }   
            } else if(ofty[i] == MT_GGML_TYPE_F16 && src_ty == MT_GGML_TYPE_F32){
                uint16_t *h = (uint16_t*)buf;
                for(uint64_t k=0;k<raw/4;k++)
                    h[k] = fp32_to_fp16(((const float*)buf)[k]);    
                if(fwrite(buf,1,(size_t)raw/2,of) != (size_t)raw/2){ free(buf); fclose(of); return 1; }
            } else if(src_ty == MT_GGML_TYPE_F32){
                 
                int64_t nel = (int64_t)(raw/4);
                if((size_t)raw > f32cap){
                    uint8_t *nb = (uint8_t*)realloc(f32buf, (size_t)raw);
                    if(!nb){ free(buf); fclose(of); return 1; }
                    f32buf = nb; f32cap = (size_t)raw;
                }
                memcpy(f32buf, buf, (size_t)raw);
                uint8_t *qbuf = (uint8_t*)malloc((size_t)ofnb[i]);
                if(!qbuf){ free(buf); fclose(of); return 1; }
                if(mt_quantize_row((int)ofty[i], (const float*)f32buf, qbuf, nel) != 0){
                    fprintf(stderr, MT_E "error: " MT_R "quantize failed for %s\n", T[i].gguf_name);
                    free(qbuf); free(buf); fclose(of); return 1;
                }
                if(fwrite(qbuf,1,(size_t)ofnb[i],of) != (size_t)ofnb[i]){ free(qbuf); free(buf); fclose(of); return 1; }
                free(qbuf);
            } else {
                if(fwrite(buf,1,(size_t)raw,of) != (size_t)raw){ free(buf); fclose(of); return 1; }   
            }
            free(buf);
        }
        free(f32buf);
         
        long cur = ftell(of);
        if(cur < 0 || ferror(of)){ fclose(of); remove(out); return 1; }
        while((uint64_t)cur < file_end){
            if(fputc(0, of) == EOF){ fclose(of); remove(out); return 1; }
            cur++;
        }
    }
    if(ferror(of)){ fclose(of); remove(out); return 1; }
    fclose(of);

    struct stat st;
    if(stat(out,&st) != 0){ fprintf(stderr, MT_E "error: " MT_R "stat %s failed\n", out); return 1; }
    printf("  " MT_G "wrote" MT_R " %s  %.2f MB  %d tensors\n", out, (double)st.st_size/1048576.0, nT);
    if(n_skip_q > 0)
        printf("  " MT_O "warn" MT_R " %d tensors kept F32: row width %ld not divisible by the\n"
               "       quant block (256 for K-quants / iq / tq).  Small models (n_embd < 256)\n"
               "       hit this for every 256-element format -- the file stays mostly F32.\n",
               n_skip_q, skip_rows);
    printf("\n");

    free(kv); free(dirb); free(offs); free(ofty); free(ofnb); free(T); free(cfg);

    if(want_mtmd){
        printf("  " MT_C "[mtmd]" MT_R " packing into single-file container...\n");
        char tmp[720]; snprintf(tmp, sizeof tmp, "%s.tmp.gguf", out);
        if(rename(out, tmp) != 0){ fprintf(stderr, MT_E "error: " MT_R "rename failed\n"); return 1; }
        int rc = mt_mtmd_pack(tmp, out, 0, 0, 1);
        unlink(tmp);
        return rc == 0 ? 0 : 1;
    }
    return 0;

help:
    printf(
"\n  " MT_C "llm-smdx-weight" MT_R "  " MT_D "-" MT_R "  HuggingFace weights -> GGUF / .mtmd\n"
"\n" MT_S "USAGE" MT_R "\n"
"  " MT_G "llm-smdx-weight <hf_dir> <out.gguf>" MT_R "            convert to GGUF\n"
"  " MT_G "llm-smdx-weight <hf_dir> <out.mtmd> --mtmd" MT_R "      convert + pack single-file .mtmd\n"
"\n" MT_S "OPTIONS" MT_R "\n"
"  " MT_O "--f16" MT_R "            store tensors as F16 (halves the file)\n"
"  " MT_O "--quant" MT_R " <q>        quantize 2D weights (quality per byte, high to low):\n"
"                          K-quants, 256-elem blocks: q6_k | q5_k | q4_k | q3_k | q2_k\n"
"                          legacy 32-elem blocks:     q8_0 | q5_1 | q5_0 | q4_1 | q4_0\n"
"                          codebook / special:        iq4_nl | iq4_xs | iq2_xxs | mxfp4 | tq2_0 | tq1_0\n"
        "                          (tq2_0 2.06bpw / tq1_0 1.69bpw = 三值格式，误差约 34%% / 50%%，\n"
        "                           只适合参数量大的模型；小模型会崩，别用在 <50M 上)\n"
"                     " MT_D "(1D norms/biases stay F32; needs inner dim divisible by 32/256)" MT_R "\n"
"  " MT_O "--arch" MT_R " <name>    force architecture: gpt2 | llama\n"
"  " MT_O "--name" MT_R " <str>     model name written into metadata\n"
"  " MT_O "--vocab-from" MT_R " <gguf>  borrow tokenizer tokens/merges from an existing gguf\n"
"                         " MT_D "(safetensors carries no vocab, this is required to run)" MT_R "\n"
"\n" MT_S "MULTIMODAL (plan B, single file)" MT_R "\n"
"  any tensor whose name contains vision / visual / mmproj is renamed to\n"
"  " MT_O "mmproj.<orig>" MT_R " and kept in the same weight directory, so the packed\n"
"  .mtmd carries text + vision weights together; visuals.mtmv only indexes them.\n"
"\n"
"  " MT_D "input : config.json + *.safetensors in <hf_dir>" MT_R "\n"
"  " MT_D "output: GGUF v3, F32 by default (F16 with --f16)" MT_R "\n"
"  " MT_D "note  : tokenizer tokens/merges are not copied yet; for GPT-2 you can" MT_R "\n"
"  " MT_D "        reuse the vocab from an existing gpt2 gguf." MT_R "\n"
"\n");
    return 1;
}
