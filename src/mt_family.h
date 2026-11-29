#include <stddef.h>
#ifndef MT_FAMILY_H
#define MT_FAMILY_H
#include "mt_gguf.h"

enum mt_family {
    MT_FAM_UNKNOWN = 0,
    MT_FAM_LLAMA,        
    MT_FAM_QWEN,         
    MT_FAM_QWEN_MOE,     
    MT_FAM_GPT2,         
    MT_FAM_GPTJ,         
    MT_FAM_PHI,          
    MT_FAM_GEMMA,        
    MT_FAM_FALCON,
    MT_FAM_MPT,
    MT_FAM_STARCODER2,
    MT_FAM_BAICHUAN,
    MT_FAM_GLM,          
    MT_FAM_DEEPSEEK,
    MT_FAM_COMMAND_R,
    MT_FAM_INTERNLM,
};

enum mt_chat_format {
    MT_CHAT_RAW = 0,
    MT_CHAT_CHATML,      
    MT_CHAT_LLAMA3,      
    MT_CHAT_LLAMA2,      
    MT_CHAT_PHI,         
    MT_CHAT_GEMMA,       
    MT_CHAT_VICUNA,      
    MT_CHAT_ALPACA,      
    MT_CHAT_COMMAND_R,   
};

typedef struct {
    int family;
    int chat_format;
    int rope_type;        
    int has_qkv_bias;
    int has_q_bias_only;
    int tied_embedding;
    int bos_id, eos_id, unk_id, pad_id;
    const char *arch;
    const char *name;
     
    int tok_im_start, tok_im_end;        
    int tok_hdr_start, tok_hdr_end;      
    int tok_eot_id, tok_eom_id;          
    int tok_user, tok_assistant;         
    int tok_turn_start, tok_turn_end;    
} mt_model_info;

void mt_family_detect(mt_gguf_file *f, mt_model_info *info);
int  mt_check_arch_supported(mt_gguf_file *f, char *reason, size_t n);
const char *mt_family_name(int family);
const char *mt_chat_name(int fmt);
const char *mt_rope_name(int rope);

#endif
