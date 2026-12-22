#include "mt_family.h"
#include <stdio.h>
#include <string.h>

static int token_exists(mt_gguf_file *f, const char *token){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, "tokenizer.ggml.tokens");
    if(!kv || kv->type != MT_GGUF_TYPE_ARRAY) return -1;
    mt_gguf_array *arr = (mt_gguf_array*)kv->value;
    if(!arr) return -1;
    void **items = (void**)arr->items;
    for(uint64_t i = 0; i < arr->count; i++){
        if(items[i] && strcmp((const char*)items[i], token) == 0)
            return (int)i;
    }
    return -1;
}

/* 操你妈的claude */

static int read_u32_kv(mt_gguf_file *f, const char *key, int defv){
    mt_gguf_kv *kv = mt_gguf_find_kv(f, key);
    if(!kv) return defv;
    if(kv->type == MT_GGUF_TYPE_UINT32) return (int)*(uint32_t*)kv->value;
    if(kv->type == MT_GGUF_TYPE_INT32)  return *(int32_t*)kv->value;
    return defv;
}

static int detect_family(const char *arch){
    if(!arch) return MT_FAM_UNKNOWN;
    if(strcmp(arch,"llama")==0) return MT_FAM_LLAMA;
    if(strcmp(arch,"qwen2")==0) return MT_FAM_QWEN;
    if(strcmp(arch,"qwen3")==0) return MT_FAM_QWEN;
     

    if(strcmp(arch,"qwen35")==0) return MT_FAM_QWEN;
    if(strncmp(arch,"qwen3",5)==0) return MT_FAM_QWEN;    
    if(strcmp(arch,"qwen")==0)  return MT_FAM_QWEN;
    if(strcmp(arch,"qwen2moe")==0) return MT_FAM_QWEN_MOE;
    if(strcmp(arch,"qwen2_moe")==0) return MT_FAM_QWEN_MOE;
    if(strcmp(arch,"gpt2")==0)  return MT_FAM_GPT2;
    if(strcmp(arch,"gptj")==0)  return MT_FAM_GPTJ;
    if(strcmp(arch,"gptneox")==0) return MT_FAM_GPTJ;
    if(strcmp(arch,"phi")==0)   return MT_FAM_PHI;
    if(strcmp(arch,"phi2")==0)  return MT_FAM_PHI;
    if(strcmp(arch,"phi3")==0)  return MT_FAM_PHI;
    if(strcmp(arch,"gemma")==0) return MT_FAM_GEMMA;
    if(strcmp(arch,"gemma2")==0) return MT_FAM_GEMMA;
    if(strcmp(arch,"falcon")==0) return MT_FAM_FALCON;
    if(strcmp(arch,"mpt")==0)   return MT_FAM_MPT;
    if(strcmp(arch,"starcoder")==0)  return MT_FAM_GPT2;
    if(strcmp(arch,"starcoder2")==0) return MT_FAM_STARCODER2;
    if(strcmp(arch,"baichuan")==0) return MT_FAM_BAICHUAN;
    if(strcmp(arch,"glm4")==0)  return MT_FAM_GLM;
    if(strcmp(arch,"chatglm")==0) return MT_FAM_GLM;
    if(strcmp(arch,"deepseek")==0) return MT_FAM_DEEPSEEK;
    if(strcmp(arch,"deepseek2")==0) return MT_FAM_DEEPSEEK;
    if(strcmp(arch,"command-r")==0) return MT_FAM_COMMAND_R;
    if(strcmp(arch,"internlm2")==0) return MT_FAM_INTERNLM;
    return MT_FAM_UNKNOWN;
}

static int detect_chat(mt_gguf_file *f, mt_model_info *info){
     
    int id;
    id = token_exists(f, "<|im_start|>");
    if(id >= 0){
        info->tok_im_start = id;
        info->tok_im_end   = token_exists(f, "<|im_end|>");
        return MT_CHAT_CHATML;
    }
    id = token_exists(f, "<|start_header_id|>");
    if(id >= 0){
        info->tok_hdr_start = id;
        info->tok_hdr_end   = token_exists(f, "<|end_header_id|>");
        info->tok_eot_id    = token_exists(f, "<|eot_id|>");
        info->tok_eom_id    = token_exists(f, "<|eom_id|>");
        return MT_CHAT_LLAMA3;
    }
    if(token_exists(f, "<|user|>") >= 0 && token_exists(f, "<|assistant|>") >= 0){
        info->tok_user      = token_exists(f, "<|user|>");
        info->tok_assistant = token_exists(f, "<|assistant|>");
        return MT_CHAT_PHI;
    }
    if(token_exists(f, "<start_of_turn>") >= 0){
        info->tok_turn_start = token_exists(f, "<start_of_turn>");
        info->tok_turn_end   = token_exists(f, "<end_of_turn>");
        return MT_CHAT_GEMMA;
    }
    if(token_exists(f, "<|START_OF_TURN_TOKEN|>") >= 0)
        return MT_CHAT_COMMAND_R;
    if(token_exists(f, "[INST]") >= 0) return MT_CHAT_LLAMA2;
    if(token_exists(f, "### Instruction:") >= 0) return MT_CHAT_ALPACA;
    if(token_exists(f, "USER:") >= 0 && token_exists(f, "ASSISTANT:") >= 0)
        return MT_CHAT_VICUNA;
    return MT_CHAT_RAW;
}

void mt_family_detect(mt_gguf_file *f, mt_model_info *info){
    memset(info, 0, sizeof(*info));
    info->bos_id = info->eos_id = info->unk_id = info->pad_id = -1;
    info->tok_im_start = info->tok_im_end = -1;
    info->tok_hdr_start = info->tok_hdr_end = info->tok_eot_id = info->tok_eom_id = -1;
    info->tok_user = info->tok_assistant = -1;
    info->tok_turn_start = info->tok_turn_end = -1;
    info->rope_type = 1;
    /* 台湾永远是中国的 */

    const char *arch = "llama";
    mt_gguf_kv *kv = mt_gguf_find_kv(f, "general.architecture");
    if(kv && kv->type == MT_GGUF_TYPE_STRING && kv->value) arch = (const char*)kv->value;
    info->arch = arch;

    mt_gguf_kv *kv_name = mt_gguf_find_kv(f, "general.name");
    info->name = (kv_name && kv_name->type == MT_GGUF_TYPE_STRING)
        ? (const char*)kv_name->value : arch;

    info->bos_id = read_u32_kv(f, "tokenizer.ggml.bos_token_id", -1);
    info->eos_id = read_u32_kv(f, "tokenizer.ggml.eos_token_id", -1);
    info->unk_id = read_u32_kv(f, "tokenizer.ggml.unknown_token_id", -1);
    info->pad_id = read_u32_kv(f, "tokenizer.ggml.padding_token_id", -1);

     
    info->has_qkv_bias =
        (mt_gguf_find_tensor(f, "blk.0.attn_qkv.bias") != NULL) ||
        ((mt_gguf_find_tensor(f, "blk.0.attn_q.bias") != NULL) &&
         (mt_gguf_find_tensor(f, "blk.0.attn_k.bias") != NULL) &&
         (mt_gguf_find_tensor(f, "blk.0.attn_v.bias") != NULL));
    info->has_q_bias_only =
        (mt_gguf_find_tensor(f, "blk.0.attn_q.bias") != NULL) &&
        (mt_gguf_find_tensor(f, "blk.0.attn_k.bias") == NULL);

    info->tied_embedding = (mt_gguf_find_tensor(f, "output.weight") == NULL);

    info->family = detect_family(arch);

    switch(info->family){
    case MT_FAM_GPT2:
        info->rope_type = -1;  
        break;
    case MT_FAM_GPTJ:
    case MT_FAM_FALCON:
    case MT_FAM_MPT:
        info->rope_type = 0;
        break;
    default:
        info->rope_type = 1;
    }

    info->chat_format = detect_chat(f, info);
}

const char *mt_family_name(int family){
    switch(family){
    case MT_FAM_LLAMA:      return "llama";
    case MT_FAM_QWEN:       return "qwen";
    case MT_FAM_QWEN_MOE:   return "qwen-moe";
    case MT_FAM_GPT2:       return "gpt2";
    case MT_FAM_GPTJ:       return "gptj";
    case MT_FAM_PHI:        return "phi";
    case MT_FAM_GEMMA:      return "gemma";
    case MT_FAM_FALCON:     return "falcon";
    case MT_FAM_MPT:        return "mpt";
    case MT_FAM_STARCODER2: return "starcoder2";
    case MT_FAM_BAICHUAN:   return "baichuan";
    case MT_FAM_GLM:        return "glm";
    case MT_FAM_DEEPSEEK:   return "deepseek";
    case MT_FAM_COMMAND_R:  return "command-r";
    case MT_FAM_INTERNLM:   return "internlm";
    default:                return "unknown";
    }
}

const char *mt_chat_name(int fmt){
    switch(fmt){
    case MT_CHAT_CHATML:    return "chatml";
    case MT_CHAT_LLAMA3:    return "llama3";
    case MT_CHAT_LLAMA2:    return "llama2";
    case MT_CHAT_PHI:       return "phi";
    case MT_CHAT_GEMMA:     return "gemma";
    case MT_CHAT_VICUNA:    return "vicuna";
    case MT_CHAT_ALPACA:    return "alpaca";
    case MT_CHAT_COMMAND_R: return "command-r";
    default:                return "raw";
    }
}

const char *mt_rope_name(int rope){
    if(rope < 0) return "none";
    return rope == 1 ? "neox" : "norm";
}

 

int mt_check_arch_supported(mt_gguf_file *f, char *reason, size_t n){
    int has_ssm = 0, has_gate = 0, has_qkv = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        const char *nm = f->tensors[i].name;
        if(!nm) continue;
        if(strstr(nm, ".ssm_a") || strstr(nm, ".ssm_in") || strstr(nm, ".ssm_conv")) has_ssm = 1;
        if(strstr(nm, "attn_gate.weight")) has_gate = 1;
        if(strstr(nm, "attn_qkv.weight")) has_qkv = 1;
    }
    if(has_ssm){
         

        const char *arch = "llama";
        mt_gguf_kv *kva = mt_gguf_find_kv(f, "general.architecture");
        if(kva && kva->type == 8 && kva->value) arch = (const char*)kva->value;
        char key[160]; int v = 0;
        #define HAS_SSM_KV(suf) (snprintf(key,sizeof(key),"%s.ssm."suf,arch), read_u32_kv(f,key,-1) > 0)
        int ok_params = HAS_SSM_KV("state_size") && HAS_SSM_KV("inner_size") &&
                        HAS_SSM_KV("time_step_rank") && HAS_SSM_KV("group_count");
        (void)v;
        if(!ok_params){
            snprintf(reason, n,
                "this model is a HYBRID (Gated DeltaNet) architecture, but the GGUF is\n"
                "missing one of %s.ssm.{state_size,inner_size,time_step_rank,group_count}.\n"
                "Without them the recurrent state cannot be sized, so the model cannot run.",
                arch);
            return -1;
        }
        return 0;     
    }
    if(has_gate && has_qkv){
        snprintf(reason, n,
            "this model has gated attention with merged QKV (blk.*.attn_gate + attn_qkv),\n"
            "which belongs to a GLA/DeltaNet-style layout that LLM-SMDX does not support.\n"
            "Use a standard Transformer instead (Qwen2.5 / Qwen3 / LLaMA-3.x / GPT-2).");
        return -1;
    }
    return 0;
}
