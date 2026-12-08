#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mt_mtmd.h"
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
           "  \033[32m%s convert <in.gguf> <out.mtmd> [-dx dx4_2] [-q4c]\033[0m  pack\n"
           "  \033[32m%s info    <file>\033[0m                show config\n"
           "  \033[32m%s list    <file>\033[0m                list tensors\n"
           "\n\033[1;35mFORMAT\033[0m\n"
           "  .mtmd = standalone contiguous binary, own metadata, no GGUF header.\n"
           "    header 192B -> kv / dir / data / vocab / visuals / q4c sections\n"
           "    tensors keep ggml block layout (k-quant), DX mixed precision optional\n"
           "    -q4c embeds precomputed Q4_K caches: ~2x size, faster load, slower gen\n"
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

static void print_tensor(const mt_gguf_tensor_info *t, long *total){
    char shape[48];
    uint32_t nd = t->n_dims;
    if(nd == 1) snprintf(shape, sizeof shape, "%llu", (unsigned long long)t->dims[0]);
    else if(nd == 2) snprintf(shape, sizeof shape, "%llu x %llu",
                              (unsigned long long)t->dims[0], (unsigned long long)t->dims[1]);
    else snprintf(shape, sizeof shape, "%llu x %llu x %llu",
                  (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
                  (unsigned long long)t->dims[2]);
    uint32_t ne[4] = {1,1,1,1};
    for(uint32_t d = 0; d < nd && d < 4; d++) ne[d] = (uint32_t)t->dims[d];
    long nb = mt_mtml_nbytes(t->type, nd, ne);
    printf("  %-40s %-9s %-22s %lld\n", t->name, type_name(t->type), shape,
           nb > 0 ? (long long)nb : -1LL);
    if(nb > 0 && total) *total += nb;
}

static int cmd_info(const char *path){
    mt_gguf_file *f = mt_gguf_open(path, 0);
    if(!f){ fprintf(stderr, "cannot open %s\n", path); return 1; }
    int is_mtmd = mt_mtmd_is_file(path);

    printf("\033[1;36m[%s]\033[0m %s  (%llu tensors, size %.1f MB)\n\n",
           is_mtmd ? "mtmd" : "gguf", path,
           (unsigned long long)f->tensor_count, (double)f->file_size / 1048576.0);

    static const char *keys[] = {
        "general.architecture", "general.name",
        "tokenizer.ggml.model", "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges", NULL
    };
    for(int k = 0; keys[k]; k++){
        mt_gguf_kv *kv = mt_gguf_find_kv(f, keys[k]);
        if(!kv) continue;
        if(kv->type == MT_GGUF_TYPE_STRING){
            printf("  \033[1;35m%-28s\033[0m %s\n", keys[k], (const char*)kv->value);
        } else if(kv->type == MT_GGUF_TYPE_ARRAY){
            mt_gguf_array *a = (mt_gguf_array*)kv->value;
            printf("  \033[1;35m%-28s\033[0m %llu items\n", keys[k],
                   (unsigned long long)(a ? a->count : 0));
        } else if(kv->type == MT_GGUF_TYPE_UINT32){
            printf("  \033[1;35m%-28s\033[0m %u\n", keys[k], *(uint32_t*)kv->value);
        }
    }

    printf("\n\033[1;35mWEIGHTS\033[0m\n");
    printf("  \033[2m%-40s %-9s %-22s %s\033[0m\n", "TENSOR", "TYPE", "NE", "BYTES");
    long total = 0;
    int nbias = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        print_tensor(&f->tensors[i], &total);
        if(strstr(f->tensors[i].name, ".bias")) nbias++;
    }
    printf("\n  bias tensors: %d\n", nbias);
    printf("  total \033[1;33m%.1f MB\033[0m\n", (double)total / 1048576.0);
    mt_gguf_close(f);
    return 0;
}

static int cmd_list(const char *path){
    mt_gguf_file *f = mt_gguf_open(path, 0);
    if(!f){ fprintf(stderr, "cannot open %s\n", path); return 1; }
    int is_mtmd = mt_mtmd_is_file(path);
    printf("\033[1;35m%s\033[0m  (%s, %llu tensors)\n", path,
           is_mtmd ? "mtmd" : "gguf", (unsigned long long)f->tensor_count);
    long total = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++)
        print_tensor(&f->tensors[i], &total);
    printf("\n  total \033[1;33m%.1f MB\033[0m\n", (double)total / 1048576.0);
    mt_gguf_close(f);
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
            } else if(!strcmp(argv[i], "-q4c")){
                setenv("MT_MTMD_Q4C", "1", 1);
            } else if(!strcmp(argv[i], "-no-q4c")){
                setenv("MT_MTMD_Q4C", "0", 1);
            } else if(np < 2) pos[np++] = argv[i];
        }
        if(np < 2 || !pos[0] || !pos[1]){ usage(argv[0]); return 1; }
        if(dxa) printf("\033[1;36m[mtmd]\033[0m packing %s -> %s  dx%d_%d\n", pos[0], pos[1], dxa, dxb);
        else    printf("\033[1;36m[mtmd]\033[0m packing %s -> %s\n", pos[0], pos[1]);
        return cmd_convert(pos[0], pos[1], dxa, dxb);
    }
    if(!strcmp(cmd, "info") && argc >= 3) return cmd_info(argv[2]);
    if(!strcmp(cmd, "list") && argc >= 3) return cmd_list(argv[2]);
    usage(argv[0]);
    return 1;
}
