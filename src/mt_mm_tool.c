/* MM */

 

#include "mt_gguf.h"
#include "mt_forward.h"
#include "mt_kv.h"
#include "mt_bpe.h"
#include "mt_ref.h"
#include "mt_vision.h"
#include "mt_family.h"
#include "mt_image.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mt_log.h"
#include "mt_ccr.h"

#define C_T "\033[0m"
#define C_G "\033[32m"
#define C_D "\033[2m"
#define C_O "\033[33m"
#define C_C "\033[36m"

/* 咕咕嘎嘎！ */
/* 打劫！给我1块石头 */

int main(int argc, char **argv){
    mt_ccr_apply(argv[0]);
    if(argc < 3 || !strcmp(argv[1], "-h")){
        printf("\n  " C_C "llm-smdx-mm" C_T "  " C_D "-" C_T "  image -> text end to end (vision tower + LLM)\n"
               "\n" C_O "USAGE" C_T "\n"
               "  " C_G "llm-smdx-mm <model.gguf> <img.(ppm|png|jpg)> [opts]" C_T "\n"
               "\n" C_D "opts:  -n <int>  max tokens (default 24)   -t <int> threads (default 2)\n"
               "        -kv <f32|f16|q8_0>  KV type (default f16)\n"
               "        -v  verbose\n\n" C_T);
        return 1;
    }
    const char *mp = argv[1], *ip = argv[2];
    int n_predict = 24, threads = 2, verbose = 0;
    int kv_type = MT_KV_F16;
    for(int i = 3; i < argc; i++){
        if(!strcmp(argv[i], "-n") && i+1 < argc) n_predict = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-t") && i+1 < argc) threads = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-v")) verbose = 1;
        else if(!strcmp(argv[i], "-kv") && i+1 < argc){
            i++;
            if(!strcmp(argv[i], "f32")) kv_type = MT_KV_F32;
            else if(!strcmp(argv[i], "f16")) kv_type = MT_KV_F16;
            else if(!strcmp(argv[i], "q8_0")) kv_type = MT_KV_Q8_0;
            else { fprintf(stderr, "unknown kv type %s\n", argv[i]); return 1; }
        }
    }
    mt_forward_deq_cache_clear();
    mt_gguf_file *f = mt_gguf_open(mp, 0);
    if(!f){ fprintf(stderr, "open: unable to load %s\n", mp); return 1; }
    mt_forward_prerepack(f);
    if(!mt_vision_available(f)){
        fprintf(stderr, "error: no mmproj.* tensors in this model\n");
        return 1;
    }
    mt_cfg cfg; memset(&cfg, 0, sizeof(cfg));
    if(mt_cfg_read(f, &cfg) != 0){ fprintf(stderr, "error: cfg\n"); return 1; }
    mt_family_detect(f, &cfg.info);
    cfg.rope_type = cfg.info.rope_type;

    int W, H;
    float *pix = mt_image_load(ip, &W, &H);
    if(!pix){ fprintf(stderr, "error: cannot read image %s\n", ip); return 1; }

    float emb[8192];
    int dim = 0, ntok = 0;
    if(mt_vision_forward(f, pix, W, H, emb, 8192, &dim, &ntok) != 0){
        fprintf(stderr, "error: vision forward failed\n"); return 1;
    }
    if(verbose)
        fprintf(stderr, "  " C_D "[vision]" C_T " img %dx%d  patch tokens=%d  emb_dim=%d  (llm n_embd=%d)\n",
                W, H, ntok, dim, cfg.n_embd);
    if(dim != cfg.n_embd){
        fprintf(stderr, "error: vision emb_dim=%d != llm n_embd=%d\n", dim, cfg.n_embd);
        return 1;
    }

    mt_bpe *bpe = mt_bpe_load(f);
    if(!bpe){ fprintf(stderr, "error: tokenizer unreadable\n"); return 1; }
    mt_ref_set_threads(threads);

    int ctx = n_predict + 16;
    if(cfg.n_pos > 0 && ctx > cfg.n_pos) ctx = cfg.n_pos;
    if(ctx < 32) ctx = 32;
    mt_kv_cache *kv = mt_kv_create_typed_map(cfg.n_layers, ctx, cfg.kv_dim, kv_type,
                                            cfg.is_recr);
    if(!kv){ fprintf(stderr, "error: kv alloc\n"); return 1; }

    /* the tower projects a single pooled vector (the class token), so exactly one
       soft prompt embedding goes in; ntok only describes the patch grid */
    float *logits = mt_forward_step_emb(f, &cfg, kv, emb, 0);
    if(!logits){
        fprintf(stderr, "error: forward(emb) failed\n");
        mt_kv_free(kv); mt_bpe_free(bpe); mt_gguf_close(f); free(pix);
        return 1;
    }

     

    int bos = cfg.info.bos_id >= 0 && cfg.info.bos_id < cfg.vocab_size ? cfg.info.bos_id : -1;
    int pos = 1;
    if(bos >= 0){
         
        free(logits); logits = NULL;
        logits = mt_forward_step_gpt2(f, &cfg, kv, bos, pos++);
        if(!logits){
            fprintf(stderr, "error: forward(bos) failed\n");
            mt_kv_free(kv); mt_bpe_free(bpe); mt_gguf_close(f); free(pix);
            return 1;
        }
    }

    int eos = cfg.info.eos_id >= 0 ? cfg.info.eos_id : (cfg.vocab_size - 1);
    printf("  " C_D "[image]" C_T " %s  " C_O "->" C_T " ", ip);
    fflush(stdout);
    int n_out = 0;
    int prev = 0, mid_cjk = 0;
    for(int i = 0; i < n_predict && pos < ctx; i++){
        int best = 0;
        for(int v = 1; v < cfg.vocab_size; v++) if(logits[v] > logits[best]) best = v;
        if(best == eos) break;
        char tb[64] = {0};
        int nb = mt_bpe_token_to_bytes(bpe, best, tb, sizeof(tb));
        if(nb > 0){
             

            static char pend[256]; static int npend = 0;
            if(npend + nb > (int)sizeof pend){
                fwrite(pend, 1, (size_t)npend, stdout); npend = 0;
            }
            memcpy(pend + npend, tb, (size_t)nb); npend += nb;
            if(npend >= 3){ fwrite(pend, 1, (size_t)npend, stdout); npend = 0; }
        }
        fflush(stdout);
        n_out++; prev = best; mid_cjk = 1;
        free(logits); logits = NULL;
        logits = mt_forward_step_gpt2(f, &cfg, kv, best, pos++);
        if(!logits){ fprintf(stderr, "error: forward(gen) failed\n"); break; }
    }
    (void)prev; (void)mid_cjk;
    printf("\n  " C_D "[gen] %d tok, 1 soft image token (%d patches) + %d text\n\n" C_T,
           n_out, ntok, n_out);

    free(logits);
    mt_kv_free(kv); mt_bpe_free(bpe); mt_gguf_close(f); free(pix);
    return 0;
}
