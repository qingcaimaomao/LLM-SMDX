#include "mt_mtmd.h"
#include "mt_zip.h"
#include "mt_quant.h"
#include "mt_log.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>

 
static void w32(uint8_t *p, uint32_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }
static uint32_t r32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static void w64(uint8_t *p, uint64_t v){ w32(p,(uint32_t)v); w32(p+4,(uint32_t)(v>>32)); }
static uint64_t r64(const uint8_t *p){ return (uint64_t)r32(p)|((uint64_t)r32(p+4)<<32); }

long mt_mtml_nbytes(uint32_t type, uint32_t ndim, const uint32_t ne[4]){
     
    int blk = mt_type_blck(type);
    int tsz = mt_type_size(type);
    if(blk <= 0 || tsz <= 0) return -1;
    uint64_t total = (uint64_t)ne[0] / (uint64_t)blk;
    for(uint32_t d = 1; d < ndim && d < 4; d++) total *= ne[d];
    return (long)(total * (uint64_t)tsz);
}

 

 
static int kv_str_array(mt_gguf_file *f, const char *key, const char ***out, uint64_t *n){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv || kv->type != MT_GGUF_TYPE_ARRAY || !kv->value){ *out = NULL; *n = 0; return -1; }
    mt_gguf_array *a = (mt_gguf_array*)kv->value;
    if(a->type != MT_GGUF_TYPE_STRING){ *out = NULL; *n = 0; return -1; }
    *out = (const char**)a->items; *n = a->count;
    return 0;
}

static int kv_u32(mt_gguf_file *f, const char *key, uint32_t *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv) return -1;
    if(kv->type == MT_GGUF_TYPE_UINT32){ *out = (uint32_t)*(uint32_t*)kv->value; return 0; }
    if(kv->type == MT_GGUF_TYPE_INT32) { *out = (uint32_t)*(int32_t*)kv->value;  return 0; }
    return -1;
}
static int kv_f32(mt_gguf_file *f, const char *key, float *out){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv || kv->type != MT_GGUF_TYPE_FLOAT32) return -1;
    *out = *(float*)kv->value; return 0;
}

 
static uint8_t *build_mtmk(mt_gguf_file *f, size_t *out_len){
    const char **toks = NULL, **merges = NULL;
    uint64_t nt = 0, nm = 0;
    kv_str_array(f, "tokenizer.ggml.tokens", &toks, &nt);
    kv_str_array(f, "tokenizer.ggml.merges", &merges, &nm);

     
    size_t cap = 64;
    for(uint64_t i = 0; i < nt; i++) cap += 4 + (toks[i] ? strlen(toks[i]) : 0);
    for(uint64_t i = 0; i < nm; i++) cap += 4 + (merges[i] ? strlen(merges[i]) : 0);
    cap += 64;

    uint8_t *b = (uint8_t*)malloc(cap);
    if(!b) return NULL;
    memset(b, 0, 40);
    memcpy(b, "MTMK", 4);
    w32(b + 4, MTMD_VERSION);
    w32(b + 8, (uint32_t)nt);
    w32(b + 12, (uint32_t)nm);
     
    const char *sp[6] = {"tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id",
                         "tokenizer.ggml.unknown_token_id","tokenizer.ggml.padding_token_id",
                         "tokenizer.ggml.add_bos_token","tokenizer.ggml.eos_token_id"};
    for(int i = 0; i < 4; i++){
        uint32_t v = 0xFFFFFFFFu;
        kv_u32(f, sp[i], &v);
        w32(b + 16 + i*4, v);
    }
    w32(b + 32, 0); w32(b + 36, 0);

    size_t p = 40;
    for(uint64_t i = 0; i < nt; i++){
        const char *s = toks[i] ? toks[i] : "";
        size_t L = strlen(s);
        if(p + 4 + L > cap) break;
        w32(b + p, (uint32_t)L); p += 4;
        memcpy(b + p, s, L); p += L;
    }
    for(uint64_t i = 0; i < nm; i++){
        const char *s = merges[i] ? merges[i] : "";
        size_t L = strlen(s);
        if(p + 4 + L > cap) break;
        w32(b + p, (uint32_t)L); p += 4;
        memcpy(b + p, s, L); p += L;
    }
    *out_len = p;
    return b;
}

 

static int is_visual_name(const char *nm){
    return (strncmp(nm, "mmproj.", 7) == 0) ||
           (strncmp(nm, "vision.", 7) == 0) ||
           (strncmp(nm, "visual.", 7) == 0);
}

static uint8_t *build_mtmv(mt_gguf_file *f, size_t *out_len){
     

    int nv = 0;
    for(int i = 0; i < (int)f->tensor_count; i++)
        if(is_visual_name(f->tensors[i].name)) nv++;

    size_t len = 16 + (nv ? (32 + 4 + (size_t)nv * 4) : 0);
    uint8_t *b = (uint8_t*)calloc(1, len ? len : 16);
    if(!b) return NULL;
    memcpy(b, "MTMV", 4);
    w32(b + 4, MTMD_VERSION);
    w32(b + 8, nv ? 1u : 0u);             
    w32(b + 12, 0);                       
    if(nv){
        uint8_t *p = b + 16;
        snprintf((char*)p, 32, "%s", "vision");
        w32(p + 32, (uint32_t)nv);
        uint32_t *idx = (uint32_t*)(p + 36);
        int k = 0;
        for(int i = 0; i < (int)f->tensor_count; i++)
            if(is_visual_name(f->tensors[i].name)) idx[k++] = (uint32_t)i;
    }
    *out_len = len;
    return b;
}

 
static char *build_config_json(mt_gguf_file *f, size_t *out_len){
    const char *arch = "unknown";
    mt_gguf_kv *ka = mt_gguf_find_kv(f, "general.architecture");
    if(ka && ka->type == MT_GGUF_TYPE_STRING) arch = (const char*)ka->value;
    const char *name_c = "";
    mt_gguf_kv *kn = mt_gguf_find_kv(f, "general.name");
    if(kn && kn->type == MT_GGUF_TYPE_STRING) name_c = (const char*)kn->value;

    char key[128]; uint32_t v = 0;
    char buf[2048];
    int p = 0;
    p += snprintf(buf + p, sizeof buf - p,
        "{\n"
        "  \"format\": \"mtmd\",\n"
        "  \"format_version\": %d,\n"
        "  \"arch\": \"%s\",\n"
        "  \"name\": \"%s\",\n",
        MTMD_VERSION, arch, name_c);
    #define PUT_U(suffix, disp) \
        snprintf(key,sizeof key,"%s.%s",arch,suffix); \
        if(kv_u32(f,key,&v)==0) p += snprintf(buf+p, sizeof buf - p, "  \"%s\": %u,\n", disp, v); else \
                                p += snprintf(buf+p, sizeof buf - p, "  \"%s\": null,\n", disp);
    PUT_U("block_count", "n_layers")
    PUT_U("embedding_length", "n_embd")
    PUT_U("attention.head_count", "n_heads")
    PUT_U("attention.head_count_kv", "n_kv_heads")
    PUT_U("feed_forward_length", "n_ff")
    #undef PUT_U
    float fv = 0;
    snprintf(key,sizeof key,"%s.attention.layer_norm_rms_epsilon",arch);
    if(kv_f32(f,key,&fv)==0) p += snprintf(buf+p, sizeof buf - p, "  \"rms_eps\": %.8g,\n", fv);
    snprintf(key,sizeof key,"%s.rope.freq_base",arch);
    if(kv_f32(f,key,&fv)==0) p += snprintf(buf+p, sizeof buf - p, "  \"rope_theta\": %.8g,\n", fv);
    const char **toks = NULL; uint64_t nt = 0;
    kv_str_array(f, "tokenizer.ggml.tokens", &toks, &nt);
    p += snprintf(buf + p, sizeof buf - p, "  \"vocab_size\": %llu\n}\n", (unsigned long long)nt);
    *out_len = (size_t)p;
    char *out = (char*)malloc((size_t)p + 1);
    memcpy(out, buf, (size_t)p + 1);
    return out;
}

static char *build_mtmd_json(mt_gguf_file *f, const char *src, size_t *out_len,
                             long wbytes, int ntensors){
    char buf[1024];
    int p = snprintf(buf, sizeof buf,
        "{\n"
        "  \"format\": \"mtmd\",\n"
        "  \"version\": %d,\n"
        "  \"container\": \"zip (stored)\",\n"
        "  \"source\": \"%s\",\n"
        "  \"quant\": \"%s\",\n"
        "  \"tensors\": %d,\n"
        "  \"weight_bytes\": %ld,\n"
        "  \"members\": [\n"
        "    \"config.json\",\n"
        "    \"model.mtml\",\n"
        "    \"visuals.mtmv\",\n"
        "    \"vocab.mtmk\",\n"
        "    \"meta.mtb\"\n"
        "  ],\n"
        "  \"notes\": \"block layout follows GGUF quant types; see meta.mtb\",\n"
        "  \"created\": \"llm-smdx-mtmd\"\n"
        "}\n",
        MTMD_VERSION, src, "k-quant / gguf", ntensors, wbytes);
    *out_len = (size_t)p;
    char *out = (char*)malloc((size_t)p + 1);
    memcpy(out, buf, (size_t)p + 1);
    (void)f;
    return out;
}

/* 我觉得.mtmd格式是最烂的东西 */

int mt_mtmd_pack(const char *gguf_path, const char *out_path, int verbose){
    mt_gguf_file *f = mt_gguf_open(gguf_path, 1);
    if(!f){ mt_log_emit("[mtmd] cannot open %s\n", gguf_path); return -1; }

    mt_log_emit("[mtmd] source: %s (%llu MB, %llu tensors)\n",
            gguf_path, (unsigned long long)(f->file_size / 1048576),
            (unsigned long long)f->tensor_count);

     
    int n = (int)f->tensor_count;
    mtml_entry *ent = (mtml_entry*)calloc((size_t)n, sizeof(mtml_entry));
    if(!ent){ mt_gguf_close(f); return -1; }
    long total = 0;
    for(int i = 0; i < n; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        snprintf(ent[i].name, 64, "%s", ti->name ? ti->name : "");
        ent[i].type = ti->type;
        ent[i].ndim = ti->n_dims;
        for(int d = 0; d < 4; d++) ent[i].ne[d] = (d < (int)ti->n_dims) ? (uint32_t)ti->dims[d] : 1;
        long nb = mt_mtml_nbytes(ti->type, ti->n_dims, ent[i].ne);
        if(nb <= 0){
            mt_log_emit("[mtmd] unsupported tensor type %u for %s\n", ti->type, ti->name);
            free(ent); mt_gguf_close(f); return -1;
        }
        ent[i].nbytes = (uint64_t)nb;
        ent[i].offset = (uint64_t)total;
        total += nb;
    }

     
    size_t mk_len = 0, mv_len = 0, cfg_len = 0, meta_len = 0, mj_len = 0;
    uint8_t *mk  = build_mtmk(f, &mk_len);
    uint8_t *mv  = build_mtmv(f, &mv_len);
    char    *cfg = build_config_json(f, &cfg_len);
    char    *mj  = build_mtmd_json(f, gguf_path, &mj_len, total, n);
    uint8_t *meta = (uint8_t*)malloc((size_t)f->data_section_offset);
    if(!mv || !cfg || !mj || !meta){
        free(mk); free(mv); free(cfg); free(mj); free(ent); mt_gguf_close(f); return -1;
    }
    memcpy(meta, f->map_base, (size_t)f->data_section_offset);
    meta_len = (size_t)f->data_section_offset;

     
    size_t hdr_len = MTML_DATA_ALIGN;
    size_t dir_bytes = (size_t)n * MTML_DIR_ENTRY;
    if(hdr_len < 64 + dir_bytes) hdr_len = 64 + dir_bytes + 4096;
    uint8_t *mtml = (uint8_t*)calloc(1, hdr_len);
    if(!mtml){ fprintf(stderr,"[mtmd] oom\n"); return -1; }
    memcpy(mtml, "MTML", 4);
    w32(mtml + 4, MTMD_VERSION);
    w32(mtml + 8, (uint32_t)n);
    w32(mtml + 12, 1);                    
    w64(mtml + 16, 64);                   
    w64(mtml + 24, (uint64_t)hdr_len);    
    for(int i = 0; i < n; i++){
        uint8_t *e = mtml + 64 + (size_t)i * MTML_DIR_ENTRY;
        memset(e, 0, MTML_DIR_ENTRY);
        memcpy(e, ent[i].name, 63);           
        w32(e + 64, ent[i].type);
        w32(e + 68, ent[i].ndim);
        for(int d = 0; d < 4; d++) w32(e + 72 + d*4, ent[i].ne[d]);
        w64(e + 88, ent[i].offset);
        w64(e + 96, ent[i].nbytes);
    }

     
    mt_zip_writer *z = mt_zip_begin(out_path);
    if(!z){ fprintf(stderr,"[mtmd] cannot create %s\n", out_path); return -1; }

     
    if(mt_zip_add(z, "mtmd.json", mj, mj_len) != 0 ||
       mt_zip_add(z, "config.json", cfg, cfg_len) != 0 ||
       mt_zip_add(z, "vocab.mtmk", mk, mk_len) != 0 ||
       mt_zip_add(z, "visuals.mtmv", mv, mv_len) != 0 ||
       mt_zip_add(z, "meta.mtb", meta, meta_len) != 0){
        mt_log_emit("[mtmd] zip member write fail\n"); return -1;
    }

     

    uint64_t mtml_start = mt_zip_tell(z) + 30 + strlen("model.mtml");
    uint64_t my_data_off = (uint64_t)hdr_len;
    while(((mtml_start + my_data_off) % 32) != 0) my_data_off++;
    w64(mtml + 24, my_data_off);
    if(my_data_off != (uint64_t)hdr_len){
         
        size_t nh = (size_t)my_data_off;
        uint8_t *nm2 = (uint8_t*)calloc(1, nh);
        if(!nm2){ mt_log_emit("[mtmd] header realloc fail\n"); return -1; }
        memcpy(nm2, mtml, (size_t)hdr_len);
        free(mtml); mtml = nm2; hdr_len = nh;
        w64(mtml + 24, my_data_off);
    }

     

    if(mt_zip_stream_begin(z, "model.mtml", (uint64_t)hdr_len + (uint64_t)total) != 0){
        mt_log_emit("[mtmd] stream begin fail\n"); return -1;
    }
    if(mt_zip_stream_write(z, mtml, hdr_len) != 0){
        mt_log_emit("[mtmd] stream header write fail\n"); return -1;
    }
    for(int i = 0; i < n; i++){
        mt_gguf_tensor_info *ti = &f->tensors[i];
        uint64_t dbase = f->data_section_offset;
        if(dbase > f->file_size ||
           ti->offset > f->file_size - dbase ||
           ent[i].nbytes > f->file_size - dbase - ti->offset){
            mt_log_emit("[mtmd] tensor out of range: %s\n", ti->name);
            return -1;
        }
        const uint8_t *src = f->data_base + ti->offset;    
        if(mt_zip_stream_write(z, src, (size_t)ent[i].nbytes) != 0){
            mt_log_emit("[mtmd] tensor copy fail: %s\n", ti->name);
            return -1;
        }
    }
    if(mt_zip_stream_end(z) != 0){
        mt_log_emit("[mtmd] stream end fail\n"); return -1;
    }
    if(mt_zip_end(z) != 0){
        mt_log_emit("[mtmd] zip end fail\n"); return -1;
    }

    struct stat st; stat(out_path, &st);
    mt_log_emit("[mtmd] wrote %s (%.1f MB)\n",
            out_path, (double)st.st_size / 1048576.0);
    if(verbose){
        mt_log_emit("[mtmd] %d tensors, data %.1f MB, header %zu B, members 6\n",
                n, (double)total / 1048576.0, hdr_len);
    }

    free(mtml); free(meta); free(mk); free(mv); free(cfg); free(mj); free(ent);
    mt_gguf_close(f);
    return 0;
}

 

static int try_layout(const uint8_t *ml, uint32_t n, int ent, int nl){
    int top = (int)(n < 6 ? n : 6);
    for(int i = 0; i < top; i++){
        const uint8_t *e = ml + 64 + (size_t)i * ent;
        int seen_nul = 0;
        for(int k = 0; k < nl; k++){
            uint8_t c = e[k];
            if(c == 0){ seen_nul = 1; break; }
            if(c < 32 || c > 126) return 0;
        }
        if(!seen_nul) return 0;
        uint32_t ty = r32(e + nl);
        uint32_t nd = r32(e + nl + 4);
        if(ty > 41) return 0;
        if(nd < 1 || nd > 4) return 0;
    }
    return 1;
}

 

int mt_mtml_layout(const uint8_t *ml, uint32_t n, int *nmlen, int *f_type, int *f_ndim, int *f_ne, int *f_off){
    if(try_layout(ml, n, 104, 64)){
        if(nmlen) *nmlen=64;
        if(f_type) *f_type=64;
        if(f_ndim) *f_ndim=68;
        if(f_ne) *f_ne=72;
        if(f_off) *f_off=88;
        return 104;
    }
    if(try_layout(ml, n, 72, 32)){
        if(nmlen) *nmlen=32;
        if(f_type) *f_type=32;
        if(f_ndim) *f_ndim=36;
        if(f_ne) *f_ne=40;
        if(f_off) *f_off=56;
        return 72;
    }
    if(nmlen) *nmlen=64;
    if(f_type) *f_type=64;
    if(f_ndim) *f_ndim=68;
    if(f_ne) *f_ne=72;
    if(f_off) *f_off=88;
    return 104;
}

mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap){
    mt_zip *z = mt_zip_open(path);
    if(!z){ mt_log_emit("[mtmd] not a zip: %s\n", path); return NULL; }

    const mt_zip_entry *e_meta = mt_zip_find(z, "meta.mtb");
    const mt_zip_entry *e_ml   = mt_zip_find(z, "model.mtml");
    if(!e_meta || !e_ml){
        mt_log_emit("[mtmd] missing meta.mtb or model.mtml\n");
        mt_zip_close(z); return NULL;
    }

     
    size_t meta_len = 0;
    uint8_t *meta = mt_zip_read(z, e_meta, &meta_len);
    if(!meta){ mt_zip_close(z); return NULL; }

    mt_gguf_file *f = (mt_gguf_file*)calloc(1, sizeof(*f));
    if(!f){ free(meta); mt_zip_close(z); return NULL; }
    if(mt_gguf_parse_header(meta, (uint64_t)meta_len, f) != 0){
        mt_log_emit("[mtmd] meta.mtb parse failed\n");
        free(meta); free(f); mt_zip_close(z); return NULL;
    }
     

    f->meta_buf = meta;

     
    int fd = open(path, O_RDONLY);
    if(fd < 0){ mt_gguf_close(f); mt_zip_close(z); return NULL; }
    struct stat st; fstat(fd, &st);
    uint64_t fsz = (uint64_t)st.st_size;
    uint8_t *base = NULL; int mm_ok = 0;
    if(prefer_mmap){
        void *m = mmap(NULL, fsz, PROT_READ, MAP_SHARED, fd, 0);
        if(m != MAP_FAILED){ base = (uint8_t*)m; mm_ok = 1;
            madvise(m, fsz, MADV_SEQUENTIAL); }
    }
    if(!base){
        base = (uint8_t*)malloc(fsz);
        if(!base){ close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL; }
        if(pread(fd, base, fsz, 0) != (ssize_t)fsz){ free(base); close(fd); mt_gguf_close(f); return NULL; }
    }

     
    uint64_t ml_abs = e_ml->data_off;          
    uint64_t ml_len = e_ml->csize;
    if(ml_abs > fsz || ml_len < 64 || ml_len > fsz - ml_abs){
        mt_log_emit("[mtmd] model.mtml out of range\n");
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    const uint8_t *ml = base + ml_abs;
    if(memcmp(ml, "MTML", 4) != 0){
        mt_log_emit("[mtmd] model.mtml magic mismatch\n");
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    uint32_t n    = r32(ml + 8);
    uint64_t doff = r64(ml + 24);
    if(n > (uint32_t)((ml_len - 64) / 72) || doff > ml_len){
        mt_log_emit("[mtmd] model.mtml directory out of range (n=%u, doff=%llu)\n",
                    n, (unsigned long long)doff);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }

     

    int ent, nmlen, f_type, f_ndim, f_ne, f_off;
    int probe_n = (int)(n < 6 ? n : 6);
    int can104 = (64 + probe_n * 104 <= ml_len);
    int can72  = (64 + probe_n * 72  <= ml_len);
    if(can72 && try_layout(ml, n, 72, 32)){
        ent = 72; nmlen = 32; f_type = 32; f_ndim = 36; f_ne = 40; f_off = 56;
    } else if(can104 && try_layout(ml, n, MTML_DIR_ENTRY, 64)){
        ent = MTML_DIR_ENTRY; nmlen = 64; f_type = 64; f_ndim = 68; f_ne = 72; f_off = 88;
    } else {
        ent = MTML_DIR_ENTRY; nmlen = 64; f_type = 64; f_ndim = 68; f_ne = 72; f_off = 88;
        mt_log_emit("[mtmd] WARN: could not verify tensor dir layout, assuming %d bytes\n", ent);
    }
    if(g_mt_verbose)
        mt_log_emit("[mtmd] dir entry = %d bytes (n=%u, doff=%llu)\n", ent, n, (unsigned long long)doff);
    if((uint64_t)n * (uint64_t)ent + 64 > ml_len){
        mt_log_emit("[mtmd] tensor dir overruns model.mtml (n=%u, ent=%d)\n", n, ent);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }

     
    mt_gguf_tensor_info *ti = (mt_gguf_tensor_info*)calloc(n ? n : 1, sizeof(*ti));
    if(!ti){
        mt_log_emit("[mtmd] tensor info alloc failed (n=%u)\n", n);
        if(mm_ok) munmap(base, fsz); else free(base);
        close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
    }
    for(uint32_t i = 0; i < n; i++){
        const uint8_t *e = ml + 64 + (size_t)i * ent;
        char nm[65]; memcpy(nm, e, nmlen); nm[nmlen] = 0;
        ti[i].name = strdup(nm);
        if(!ti[i].name){
            for(uint32_t j = 0; j < i; j++) free(ti[j].name);
            free(ti);
            if(mm_ok) munmap(base, fsz); else free(base);
            close(fd); mt_gguf_close(f); mt_zip_close(z); return NULL;
        }
        ti[i].type = r32(e + f_type);
        ti[i].n_dims = r32(e + f_ndim);
        for(int d = 0; d < 4; d++) ti[i].dims[d] = r32(e + f_ne + d*4);
        ti[i].offset = r64(e + f_off);
    }

     
    for(uint64_t i = 0; i < f->tensor_count; i++) free(f->tensors[i].name);
    free(f->tensors);
    f->tensors = ti;
    f->tensor_count = n;

    f->fd = fd;
    f->file_size = fsz;
    f->map_base = base;
    f->map_len = fsz;
    f->use_mmap = mm_ok;
    f->data_section_offset = ml_abs + doff;
    f->data_base = base + f->data_section_offset;

    mt_zip_close(z);
    if(g_mt_verbose)
        mt_log_emit(MTC_DIM "[mtmd] loaded %s (%u tensors, data@%llu)" MTC_RST "\n",
                path, n, (unsigned long long)f->data_section_offset);
    return f;
}
