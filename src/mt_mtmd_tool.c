#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mt_mtmd.h"
#include "mt_zip.h"
#include "mt_gguf.h"
#include "mt_quant.h"
#include "mt_dx.h"

static const char *type_name(uint32_t t){
    if(mt_dx_is(t)){
        static char dxn[16];
        int a = 0, b = 0;
        mt_dx_bits(t, &a, &b);
        snprintf(dxn, sizeof(dxn), "dx%d_%d", a, b);
        return dxn;
    }
    switch(t){
        case MT_GGML_TYPE_F32:  return "F32";
        case MT_GGML_TYPE_F16:  return "F16";
        case MT_GGML_TYPE_BF16: return "BF16";
        case MT_GGML_TYPE_Q4_0: return "Q4_0";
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
        case MT_GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case MT_GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case MT_GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case MT_GGML_TYPE_IQ1_S:   return "IQ1_S";
        case MT_GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case MT_GGML_TYPE_IQ3_S:   return "IQ3_S";
        case MT_GGML_TYPE_IQ2_S:   return "IQ2_S";
        case MT_GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case MT_GGML_TYPE_IQ1_M:   return "IQ1_M";
        case MT_GGML_TYPE_TQ1_0:   return "TQ1_0";
        case MT_GGML_TYPE_TQ2_0:   return "TQ2_0";
        case MT_GGML_TYPE_MXFP4:   return "MXFP4";
        default: return "?";
    }
}

static void usage(const char *a0){
    printf("\n\033[1;36mllm-smdx-mtmd\033[0m  \033[2m-\033[0m  GGUF <-> .mtmd container\n"
           "\n\033[1;35mUSAGE\033[0m\n"
           "  \033[32m%s convert <in.gguf> <out.mtmd> [-dx dx4_2]\033[0m   pack\n"
           "  \033[32m%s info    <file.mtmd>\033[0m        show config\n"
           "  \033[32m%s list    <file.mtmd>\033[0m        list members\n"
           "\n\033[1;35mFORMAT\033[0m\n"
           "  .mtmd = standard ZIP (stored, no compression)\n"
           "    mtmd.json      manifest\n"
           "    config.json    human readable hyper-parameters\n"
           "    model.mtml     weights (MTML v1: dir + blocks)\n"
           "    visuals.mtmv   multimodal (MTMV v1; empty for text-only)\n"
           "    vocab.mtmk     tokenizer (MTMK v1: tokens + merges)\n"
           "    meta.mtb       GGUF metadata mirror\n"
           "\n", a0, a0, a0);
}

static int parse_dx(const char *s, int *a, int *b){
    int x = 0, y = 0;
    if(!s || strncmp(s, "dx", 2) != 0) return -1;
    if(sscanf(s + 2, "%d_%d", &x, &y) != 2) return -1;
    if(x < 1 || x > 16 || y < 1 || y > 16) return -1;
    *a = x; *b = y;
    return 0;
}

static int cmd_convert(const char *in, const char *out, int dxa, int dxb){
    return mt_mtmd_pack(in, out, dxa, dxb, 1) == 0 ? 0 : 1;
}

static int cmd_info_gguf(const char *path){
    mt_gguf_file *f = mt_gguf_open(path, 0);
    if(!f){ fprintf(stderr, "cannot open %s\n", path); return 1; }
    printf("\033[1;36m[gguf]\033[0m %s  (%llu tensors)\n\n", path, (unsigned long long)f->tensor_count);
    printf("\033[1;35march\033[0m ");
    mt_gguf_kv *kv = mt_gguf_find_kv(f, "general.architecture");
    printf("%s\n", (kv && kv->value) ? (const char*)kv->value : "?");
    printf("\n\033[1;35m%-40s %-9s %s\033[0m\n", "TENSOR", "TYPE", "NE");
    int nbias = 0;
    for(uint64_t i=0;i<f->tensor_count;i++){
        mt_gguf_tensor_info *t = &f->tensors[i];
        printf("  %-40s %-9s [", t->name, type_name(t->type));
        for(uint32_t d=0; d<t->n_dims && d<4u; d++)
            printf("%llu%s", (unsigned long long)t->dims[d], d+1<t->n_dims?",":"");
        printf("]\n");
        if(strstr(t->name, ".bias")) nbias++;
    }
    printf("\n  bias tensors: %d\n", nbias);
    return 0;
}

static int cmd_list(const char *path){
    mt_zip *z = mt_zip_open(path);
    if(!z){ fprintf(stderr, "not a zip / .mtmd: %s\n", path); return 1; }
    printf("\033[1;35mmembers of\033[0m %s\n", path);
    for(int i = 0; i < z->n; i++){
        const mt_zip_entry *e = &z->entries[i];
        printf("  \033[1;33m%-14s\033[0m %8llu B  (method %u)\n", e->name,
               (unsigned long long)e->usize, e->method);
    }
    mt_zip_close(z);
    return 0;
}

 
static int cmd_info_gguf(const char *path);
static int cmd_info_mtmd(const char *path);

static int cmd_info(const char *path){
    FILE *fp = fopen(path, "rb");
    if(fp){
        unsigned char m[4] = {0};
        if(fread(m, 1, 4, fp) == 4){
            fclose(fp);
            if(memcmp(m, "GGUF", 4) == 0) return cmd_info_gguf(path);
        } else fclose(fp);
    }
    return cmd_info_mtmd(path);
}

static int cmd_info_mtmd(const char *path){
    mt_zip *z = mt_zip_open(path);
    if(!z){ fprintf(stderr, "not a .mtmd: %s\n", path); return 1; }

    const mt_zip_entry *m = mt_zip_find(z, "mtmd.json");
    if(m){
        size_t L = 0;
        uint8_t *b = mt_zip_read(z, m, &L);
         

        if(b){ printf("%.*s\n", (int)L, (char*)b); free(b); }
    }

    const mt_zip_entry *ml = mt_zip_find(z, "model.mtml");
    if(!ml){ mt_zip_close(z); return 1; }

     
    uint8_t hdr[64];
    FILE *fp = fopen(path, "rb");
    if(!fp){ mt_zip_close(z); return 1; }
    fseek(fp, (long)ml->data_off, SEEK_SET);
    if(fread(hdr, 1, 64, fp) != 64){ fclose(fp); mt_zip_close(z); return 1; }
    if(memcmp(hdr, "MTML", 4) != 0){
        printf("model.mtml magic mismatch\n");
        fclose(fp); mt_zip_close(z); return 1;
    }
    uint32_t n = *(uint32_t*)(hdr + 8);
    uint64_t doff = *(uint64_t*)(hdr + 24);

     
    const mt_zip_entry *mv = mt_zip_find(z, "visuals.mtmv");
    if(mv){
        size_t L = 0;
        uint8_t *b = mt_zip_read(z, mv, &L);
        if(b && L >= 16 && memcmp(b, "MTMV", 4) == 0){
            uint32_t nmod = *(uint32_t*)(b + 8);
            printf("\n\033[1;35mvisuals\033[0m  n_mod=%u%s\n", nmod, nmod ? "" : " \033[2m(text-only)\033[0m");
            size_t off = 16;
            for(uint32_t k = 0; k < nmod && off + 36 <= L; k++){
                char mn[33]; memcpy(mn, b + off, 32); mn[32] = 0;
                uint32_t tn = *(uint32_t*)(b + off + 32);
                printf("  \033[1;33m%s\033[0m  %u tensors: ", mn, tn);
                for(uint32_t t = 0; t < tn && off + 36 + 4*(t+1) <= L; t++)
                    printf("%u ", *(uint32_t*)(b + off + 36 + 4*t));
                printf("\n");
                off += 36 + (size_t)tn * 4;
            }
        }
        free(b);
    }

    printf("\n\033[1;35mweights\033[0m  %u tensors, data at +%llu\n",
           n, (unsigned long long)doff);
    printf("  \033[2m%-28s %-8s %-22s %s\033[0m\n", "name", "type", "shape", "bytes");
     
    int nl_len = 64, f_type_o = 64, f_ndim_o = 68, f_ne_o = 72, f_off_o = 88;
    uint8_t probe[64 + 6*MTML_DIR_ENTRY];
    fseek(fp, (long)ml->data_off, SEEK_SET);
    size_t pr = fread(probe, 1, sizeof probe, fp);
    int ent_sz = mt_mtml_layout(probe, n, &nl_len, &f_type_o, &f_ndim_o, &f_ne_o, &f_off_o);
    int f_nb_o = ent_sz - 8;
    (void)pr;
    long total = 0;
    for(uint32_t i = 0; i < n; i++){
        uint8_t e[128];
        fseek(fp, (long)(ml->data_off + 64 + (uint64_t)i * ent_sz), SEEK_SET);
        if(fread(e, 1, ent_sz, fp) != (size_t)ent_sz) break;
        char nm[65]; memcpy(nm, e, nl_len); nm[nl_len] = 0;
        uint32_t ty = *(uint32_t*)(e + f_type_o);
        uint32_t nd = *(uint32_t*)(e + f_ndim_o);
        uint32_t ne[4];
        for(int d = 0; d < 4; d++) ne[d] = *(uint32_t*)(e + f_ne_o + d*4);
        uint64_t nb = *(uint64_t*)(e + f_nb_o);
        char shape[32];
        if(nd == 1) snprintf(shape, sizeof shape, "%u", ne[0]);
        else if(nd == 2) snprintf(shape, sizeof shape, "%u x %u", ne[0], ne[1]);
        else snprintf(shape, sizeof shape, "%u x %u x %u", ne[0], ne[1], ne[2]);
        printf("  %-28s %-8s %-22s %llu\n", nm, type_name(ty), shape,
               (unsigned long long)nb);
        total += (long)nb;
    }
    printf("\n  total \033[1;33m%.1f MB\033[0m\n", (double)total / 1048576.0);
    fclose(fp);
    mt_zip_close(z);
    return 0;
}

int main(int argc, char **argv){
    if(argc < 2){ usage(argv[0]); return 1; }
    const char *cmd = argv[1];
    if(!strcmp(cmd, "-h") || !strcmp(cmd, "--help") || !strcmp(cmd, "help")){
        usage(argv[0]); return 0;
    }
    if(!strcmp(cmd, "convert") && argc >= 4){
        const char *pos[2] = {NULL, NULL};
        int np = 0, dxa = 0, dxb = 0;
        for(int i = 2; i < argc; i++){
            if(!strcmp(argv[i], "-dx") && i + 1 < argc){
                if(parse_dx(argv[++i], &dxa, &dxb) != 0){
                    fprintf(stderr, "bad -dx value, expected dx1_1..dx16_16\n");
                    return 1;
                }
            } else if(np < 2) pos[np++] = argv[i];
        }
        if(np < 2 || !pos[0] || !pos[1]){ usage(argv[0]); return 1; }
        if(dxa) printf("\033[1;36m[mtmd]\033[0m packing %s -> %s  dx%d_%d\n", pos[0], pos[1], dxa, dxb);
        else    printf("\033[1;36m[mtmd]\033[0m packing %s -> %s\n", pos[0], pos[1]);
        if(dxa) printf("\033[1;36m[mtmd]\033[0m dx mode: dx%d_%d\n", dxa, dxb);
        return cmd_convert(pos[0], pos[1], dxa, dxb);
    }
    if(!strcmp(cmd, "info") && argc >= 3) return cmd_info(argv[2]);
    if(!strcmp(cmd, "list") && argc >= 3) return cmd_list(argv[2]);
    usage(argv[0]);
    return 1;
}
