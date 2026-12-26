#ifndef MT_CLI_ARGS_H
#define MT_CLI_ARGS_H

#define MT_VERSION "11.87"

typedef struct {
    const char *model_path;
    const char *system_prompt;
    int   gpu_layers;
    int   threads;
    int   ctx;
    int   active_cores;
    float temp;
    int   top_k;
    float top_p;
    int   n_predict;
    float repeat_penalty;
    int   repeat_last_n;
    int   think;
    int   help;
    int   version;
    int   verbose;
    int   force_f32;
    int   no_chatml;
    int   no_system;
    int   prefill_batch;
    int   no_mmap;
    int   dev;
    unsigned seed;
    int   kv_type;
    int   npu_layers;
    int   mem_guard_mb;
    int   rr_bits;
    int   rq_x8;
    int   rr_ffn;
    int   q4l;
    int   w4;
    int   cand;
    int   cand_refresh;
    int   http;
    int   no_error;
    int   no_loop;
    int   http_port;
    const char *http_key;
    int   no_ep;
    int   ep_yes;
    int   ep_no;
    int   web;
    int   web_port;
    const char *web_lang;
    const char *cekv_path;
    const char *idsm_path;
    int   idsm_kv_only;
    int   avx512;
    int   no_avx512;
    int   wsp;
} mt_cli_args;

static inline int mt_cpu_has_avx512(void){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#else
    return 0;
#endif
}

void mt_args_default(mt_cli_args *a);
int  mt_args_parse(int argc, char **argv, mt_cli_args *a);
void mt_args_help(void);

#endif
