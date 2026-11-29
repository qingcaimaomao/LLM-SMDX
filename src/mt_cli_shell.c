#include "mt_cli_shell.h"
#include <unistd.h>
#include <stdlib.h>
#include "mt_family.h"
#include "mt_gpu.h"
#include "mt_npu.h"
#include "mt_ref.h"
#include "mt_quant.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

const char *mt_shell_quant_hint(const char *path){
    const char *tags[]={"Q8_K","Q6_K","Q5_K","Q5_1","Q5_0","Q4_K","Q4_1","Q4_0",
                        "Q3_K","Q2_K","Q8_0","Q8_1","IQ2","IQ1","F16","F32",NULL};
    if(!path) return "unknown";
    char *up = (char*)malloc(strlen(path)+1);
    if(!up) return "unknown";
    for(size_t i=0;path[i];i++) up[i]=(char)toupper((unsigned char)path[i]);
    up[strlen(path)]=0;
    const char *hit="unknown";
    for(int i=0;tags[i];i++) if(strstr(up,tags[i])){ hit=tags[i]; break; }
    free(up);
    return hit;
}

static const char *mt_ggml_type_label(uint32_t t){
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
        case MT_GGML_TYPE_IQ1_S:   return "IQ1_S";
        case MT_GGML_TYPE_IQ1_M:   return "IQ1_M";
        case MT_GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case MT_GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case MT_GGML_TYPE_IQ2_S:   return "IQ2_S";
        case MT_GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case MT_GGML_TYPE_IQ3_S:   return "IQ3_S";
        case MT_GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case MT_GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case MT_GGML_TYPE_TQ1_0:   return "TQ1_0";
        case MT_GGML_TYPE_TQ2_0:   return "TQ2_0";
        case MT_GGML_TYPE_MXFP4:   return "MXFP4";
        default: return NULL;
    }
}

/* 量化档位优先从 GGUF 张量类型判断，文件名只作为兜底。 */
const char *mt_shell_quant_hint_file(const char *path, const mt_gguf_file *f){
    const char *hint = mt_shell_quant_hint(path);
    if(hint && strcmp(hint, "unknown") != 0) return hint;
    if(f){
        int best = 0;
        const char *best_name = NULL;
        for(uint64_t i=0;i<f->tensor_count;i++){
            const mt_gguf_tensor_info *ti=&f->tensors[i];
            if(ti->n_dims < 2) continue;
            if(ti->name && (strstr(ti->name,".bias") || strstr(ti->name,"norm"))) continue;
            const char *name=mt_ggml_type_label(ti->type);
            if(!name) continue;
            int count=0;
            for(uint64_t j=0;j<f->tensor_count;j++){
                const mt_gguf_tensor_info *tj=&f->tensors[j];
                if(tj->type==ti->type && tj->n_dims>=2 &&
                   !(tj->name && (strstr(tj->name,".bias") || strstr(tj->name,"norm")))
                  ) count++;
            }
            if(count>best){ best=count; best_name=name; }
        }
        if(best_name) return best_name;
    }
    return "unknown";
}

void mt_shell_banner(const mt_cli_args *a, const mt_cfg *cfg, int vocab, const mt_gguf_file *f){
    const char *qf = mt_shell_quant_hint_file(a->model_path, f);
    printf("\n#<LLM-SMDX>#\n");
    printf("<QF>%s\n", qf);
    printf("<CTX>%d\n", a->ctx);
    printf("<model>%s\n", a->model_path);
    {    
        int ready = mt_gpu_ready();
        if(a->gpu_layers>0 && ready && cfg->is_hybrid)
             

            printf("\033[33m<GPU>\033[0mrequested ngl=%d but hybrid GDN model runs on CPU only (ignored)\n", a->gpu_layers);
        else if(a->gpu_layers>0 && ready)
            printf("\033[32m<GPU>\033[0mon (ngl=%d/%d, backend=%s)\n", a->gpu_layers, cfg->n_layers, mt_gpu_backend_name());
        else if(a->gpu_layers>0)
            printf("<GPU>off (requested ngl=%d, backend not ready, ignored)\n", a->gpu_layers);
        else
            printf("\033[90m<GPU>\033[0moff (ngl=0/%d)\n", cfg->n_layers);
    }
    printf("\033[32m<CPU>\033[0mon (t=%d, cpus_allowed=%s)\n", a->threads, mt_ref_bind_info());
     

    if(a->npu_layers > 0 && mt_npu_usable())
        printf("\033[32m<NPU>\033[0mon (%s, ngl=%d, f32 weights ~9x bandwidth -> usually slower than CPU)\n", mt_npu_name(), a->npu_layers);
    else if(mt_npu_ready())
        printf("\033[90m<NPU>\033[0m%s (ngl=0, no usable hook)\n",
               mt_npu_name()[0] ? mt_npu_name() : "detected");
    else
        printf("\033[90m<NPU>\033[0mnone\n");
    printf("<vocab>%d\n", vocab);
    printf("<arch>layers=%d embd=%d heads=%d kv=%d ff=%d\n\n",
           cfg->n_layers,cfg->n_embd,cfg->n_heads,cfg->n_kv_heads,cfg->n_ff);
    printf("<family>%s (arch=%s, rope=%s, chat=%s)\n",
           mt_family_name(cfg->info.family),
           cfg->info.arch ? cfg->info.arch : "?",
           mt_rope_name(cfg->info.rope_type),
           mt_chat_name(cfg->info.chat_format));
    printf("<bias>qkv=%d qonly=%d tied=%d bos=%d eos=%d im_end=%d\n",
           cfg->info.has_qkv_bias, cfg->info.has_q_bias_only,
           cfg->info.tied_embedding,
           cfg->info.bos_id, cfg->info.eos_id, cfg->tok_im_end);
    printf(">>> ");
    fflush(stdout);
}

void mt_shell_prompt(void){
    printf(">>> ");
    fflush(stdout);
}
