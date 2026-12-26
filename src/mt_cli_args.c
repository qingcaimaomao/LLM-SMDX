#include "mt_cli_args.h"
#include "mt_kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
#include <limits.h>
#include <unistd.h>

/* 我退学了，但是我永远也离不开学校 */
/* 操他妈的校园霸凌和孤立 */
/* 如果你在中国，请不要成为一个三观正的人 */
/* 操他妈的老天 */
/* 操他妈的中国教育局 */
/* 我不如去死 */
void mt_args_default(mt_cli_args *a){
    memset(a, 0, sizeof(*a));
    a->mem_guard_mb = 300;
    a->gpu_layers   = 0;

    { long nc = sysconf(_SC_NPROCESSORS_ONLN); a->threads = (nc > 0 && nc < 4) ? (int)nc : 4; }
    a->ctx          = 2048;
    a->active_cores = 4;
    a->temp         = 0.8f;
    a->top_k        = 40;
    a->top_p        = 0.95f;
    a->n_predict    = 256;
    a->repeat_penalty = 1.1f;
    a->repeat_last_n  = 64;
    a->prefill_batch = 0;
    a->think        = 0;
    a->http         = 0;
    a->rr_bits      = 0;
    a->rr_ffn       = 0;
    a->w4           = 0;
    a->q4l          = -1;
    a->cand         = 0;
    a->cand_refresh = 16;
    a->no_error     = 0;
    a->http_port    = 13005;
    a->http_key     = NULL;
    a->no_ep        = 0;
    a->ep_yes       = 0;
    a->ep_no        = 0;
    a->web          = 0;
    a->web_port     = 8080;
    a->web_lang     = "cn";
    a->cekv_path    = NULL;
    a->idsm_path    = NULL;
    a->idsm_kv_only = 0;
    a->wsp = 0;
}

void mt_args_help(void){
#define MT_R "\033[0m"
#define MT_C "\033[1;36m"
#define MT_S "\033[1;35m"
#define MT_O "\033[1;33m"
#define MT_D "\033[2m"
#define MT_G "\033[32m"

    fprintf(stderr,
        "\n" MT_C "LLM-SMDX" MT_R "  " MT_D "-" MT_R "  Mobile GGUF inference engine\n"
        "\n" MT_S "USAGE" MT_R "\n"
        "  " MT_G "LLM-SMDX -m model.gguf [options]" MT_R "\n"
        "\n" MT_S "MODEL" MT_R "\n"
        "  " MT_O "-m" MT_R " <path>        model file (.gguf)                    " MT_D "[required]" MT_R "\n"
        "\n" MT_S "PERFORMANCE" MT_R "\n"
        "  " MT_O "-t" MT_R " <N>           CPU threads                             " MT_D "[default min(4,cores)]" MT_R "\n"
        "               " MT_D "4 threads measured fastest on an 8-core homogeneous chip; more threads get dragged by little cores" MT_R "\n"
        "  " MT_O "-ctx" MT_R " <N>         context window, tokens                  " MT_D "[default 2048]" MT_R "\n"
        "  " MT_O "-pb" MT_R " <N>          prefill batch size                      " MT_D "[default auto]" MT_R "\n"
        "  " MT_O "-no-mmap" MT_R "       load weights into heap, skip page cache\n"
        "  " MT_O "-no-avx512" MT_R "     disable AVX512 / AVX512-VNNI kernels " MT_D "[default auto on supported x86]" MT_R "\n"
        "  " MT_O "-wsp" MT_R "            one-pass weight-streaming batching (bit-exact)" MT_D "[default off]" MT_R "\n"
        "\n" MT_S "BACKENDS" MT_R "\n"
        "  " MT_O "-gpu" MT_R " <N>         offload N layers to GPU backend         " MT_D "[default 0]" MT_R "\n"
        "  " MT_O "-npu" MT_R " <N>         offload N layers to NPU                 " MT_D "[experimental]" MT_R "\n"
        "               " MT_D "or set" MT_R " " MT_O "MT_NPU=N" MT_R " " MT_D "in the environment" MT_R "\n"
        "  " MT_O "-kv" MT_R " <type>       KV cache: f32|f16|q8_0|q5_1|q4_1|q4_0\n"
        "               " MT_D "f32 4.0B/cell ... q5_1 0.75B (best trade-off) ... q4_0 0.56B" MT_R "\n"
        "               " MT_D "[default f32]" MT_R "\n"
        "\n" MT_S "SAMPLING" MT_R "\n"
        "  " MT_O "-temp" MT_R " <f>        temperature                            " MT_D "[default 0.80]" MT_R "\n"
        "  " MT_O "-topk" MT_R " <N>        top-k sampling                         " MT_D "[default 40]" MT_R "\n"
        "  " MT_O "-topp" MT_R " <f>        top-p sampling                         " MT_D "[default 0.95]" MT_R "\n"
        "  " MT_O "-n" MT_R " <N>           max new tokens                         " MT_D "[default 256]" MT_R "\n"
        "  " MT_O "-seed" MT_R " <N>        fixed RNG seed                         " MT_D "[default random]" MT_R "\n"
        "  " MT_O "-no-loop" MT_R "      disable the repetitive-output stop\n"
        "\n" MT_S "PROMPT" MT_R "\n"
        "  " MT_O "-system" MT_R " <str>    custom system prompt\n"
        "  " MT_O "-no-system" MT_R "      skip system prompt\n"
        "  " MT_O "-no-chatml" MT_R "      disable ChatML template\n"
        "\n" MT_S "SAFETY" MT_R "\n"
        "  " MT_O "-mem-guard" MT_R " <MB> stop if available RAM drops below     " MT_D "[default 300, 0=off]" MT_R "\n"
        "\n" MT_S "HTTP" MT_R "\n"
        "  " MT_O "-http" MT_R "          start an OpenAI-style endpoint on port 13005\n"
        "               " MT_D "shares this CLI's context, personal use only" MT_R "\n"
        "  " MT_O "-no-error" MT_R "      skip the pre-flight memory check (run at your own risk)\n"
        "  " MT_O "-http-port" MT_R " <N>  change the listen port\n"
        "  " MT_O "-http-key" MT_R " <str> require Authorization: Bearer <str>\n"
        "  " MT_O "-cekv" MT_R " <path>     persistent KV cache file (mmap)      " MT_D "[default off]" MT_R "\n"
        "               " MT_D "reuse system-prompt KV across restarts" MT_R "\n"
        "  " MT_O "-idsm" MT_R " [kv] [path] private disk-backed memory pool     " MT_D "[default off]" MT_R "\n"
        "               " MT_D "KV cache lives in a preallocated file; no root needed" MT_R "\n"
        "\n" MT_S "WEB" MT_R "\n"
        "  " MT_O "-web" MT_R " <cn|en> [port] serve web/ folder as chat UI  " MT_D "[default off]" MT_R "\n"
        "               " MT_D "port default 8080; shares this CLI's context" MT_R "\n"
        "               " MT_D "example: -web cn 8080" MT_R "\n"
        "\n" MT_S "EXTENSIONS" MT_R "\n"
        "  " MT_O "-no-ep" MT_R "         skip loading ep/*.sxep packages\n"
        "  " MT_O "-ep-yes" MT_R "        auto-approve extensions that ask to take over the CLI loop\n"
        "  " MT_O "-ep-no" MT_R "         refuse to load them at all\n"
        "\n" MT_S "DEBUG" MT_R "\n"
        "  " MT_O "-Rr" MT_R " <4bit|5bit>  Q5_0 weight reorder precision            " MT_D "[default 5bit]" MT_R "\n"
        "               " MT_D "4bit reads ~1/4 fewer bytes but changes values (re-quantized)" MT_R "\n"
        "  " MT_O "-Rrffn" MT_R " <4bit|5bit>  compress ffn_down(Q6_K) to int4 too    " MT_D "[default 5bit]" MT_R "\n"
        "  " MT_O "-Rw" MT_R " <off|ffn|all> compress weights to int4 4-row (4.5bit/val)" MT_D "[default off]" MT_R "\n"
        "               " MT_D "ffn packs only FFN gate/up/down; all also packs attention and vocab head" MT_R "\n"
        "  " MT_O "-Rq" MT_R " <8bit|off>  widen Q4_K/Q6_K to 1 byte/val for VNNI    " MT_D "[default off]" MT_R "\n"
        "  " MT_O "-Rk" MT_R " <off|all|ffn> Q4_K-lite cache (3.97bit/val)           " MT_D "[default off]" MT_R "\n"
        "               " MT_D "ffn packs only FFN gate/up, least quality risk; all includes output layer" MT_R "\n"
        "  " MT_O "-Rc" MT_R " <N>          compute only top-N candidate token rows    " MT_D "[default off]" MT_R "\n"
        "  " MT_O "-Rcr" MT_R " <N>         refresh the candidate set fully every N steps" MT_D "[default 16]" MT_R "\n"
        "               " MT_D "4bit makes prefill down stage use a 4-token x 4-row kernel; changes values" MT_R "\n"
        "  " MT_O "-dev" MT_R "           print kv_check / prefill / profile timings\n"
        "  " MT_O "-v" MT_R "             verbose output\n"
        "\n" MT_S "SHELL" MT_R "\n"
        "  " MT_O "-h, --help" MT_R "    this help\n"
        "  " MT_O "/exit, /quit" MT_R "   leave the shell\n"
        "  " MT_O "/clear" MT_R "        reset context\n"
        "  " MT_O "/info" MT_R "         show current state\n"
        "  " MT_O "/save" MT_R " <path>   dump KV cache\n"
        "  " MT_O "/load" MT_R " <path>   restore KV cache\n"
        "\n");
}

static int parse_long_opt(const char *v, long minv, long maxv, long *out){
    if(!v || !*v) return -1;
    errno = 0; char *ep = NULL;
    long x = strtol(v, &ep, 10);
    if(errno || ep == v || *ep || x < minv || x > maxv) return -1;
    *out = x;
    return 0;
}

static int parse_float_opt(const char *v, double minv, double maxv, float *out){
    if(!v || !*v) return -1;
    errno = 0; char *ep = NULL;
    double x = strtod(v, &ep);
    if(errno || ep == v || *ep || !isfinite(x) || x < minv || x > maxv) return -1;
    *out = (float)x;
    return 0;
}

int mt_args_parse(int argc, char **argv, mt_cli_args *a){
    mt_args_default(a);
    for(int i=1;i<argc;i++){
        const char *k = argv[i];
        if(!strcmp(k,"-h")||!strcmp(k,"--help")){ a->help=1; continue; }
        if(!strcmp(k,"--version")){ a->version=1; continue; }
        if(!strcmp(k,"-think")){ a->think=1; continue; }
        if(!strcmp(k,"-v")){ a->verbose=1; continue; }
        if(!strcmp(k,"-f32")){ a->force_f32=1; continue; }
        if(!strcmp(k,"-no-chatml")){ a->no_chatml=1; continue; }
        if(!strcmp(k,"-no-system")){ a->no_system=1; continue; }
        if(!strcmp(k,"-no-mmap")){ a->no_mmap=1; continue; }
        if(!strcmp(k,"-no-loop")||!strcmp(k,"--no-loop")){ a->no_loop=1; continue; }
        if(!strcmp(k,"-mmap")){ a->no_mmap=0; continue; }
        if(!strcmp(k,"-avx512")){
            a->avx512=1; a->no_avx512=0;
            setenv("MT_AVX512", "1", 1);
            setenv("MT_VNNI", "1", 1);
            continue;
        }
        if(!strcmp(k,"-no-avx512")){
            a->avx512=0; a->no_avx512=1;
            setenv("MT_AVX512", "0", 1);
            setenv("MT_VNNI", "0", 1);
            setenv("MT_I8", "0", 1);
            continue;
        }
        if(!strcmp(k,"-wsp")){
            a->wsp=1;
            setenv("MT_UNIFY_I8", "1", 1);
            continue;
        }
        if(!strcmp(k,"-dev")||!strcmp(k,"-debug")){ a->dev=1; continue; }
        if(!strcmp(k,"-Rk") && i+1<argc){
            const char *v = argv[++i];
            if(!strcmp(v,"off")||!strcmp(v,"0")){ a->q4l = 0; setenv("MT_DX_Q4L", "0", 1); }
            else if(!strcmp(v,"all")||!strcmp(v,"1")){ a->q4l = 1; setenv("MT_DX_Q4L", "1", 1); }
            else if(!strcmp(v,"ffn")){ a->q4l = 2; setenv("MT_DX_Q4L", "ffn", 1); }
            else { fprintf(stderr,"-Rk must be off, all or ffn, got: %s\n", v); return -1; }
            continue;
        }
        if(!strcmp(k,"-Rc") && i+1<argc){
            long x = 0;
            if(parse_long_opt(argv[++i], 1, 1000000, &x)){ fprintf(stderr,"bad value for -Rc: %s\n", argv[i]); return -1; }
            a->cand = (int)x;
            continue;
        }
        if(!strcmp(k,"-Rcr") && i+1<argc){
            long x = 0;
            if(parse_long_opt(argv[++i], 1, 100000, &x)){ fprintf(stderr,"bad value for -Rcr: %s\n", argv[i]); return -1; }
            a->cand_refresh = (int)x;
            continue;
        }
        if(!strcmp(k,"-Rrffn") && i+1<argc){
            const char *v = argv[++i];
            if(!strcmp(v,"4bit")||!strcmp(v,"4")){ a->rr_ffn = 4; setenv("MT_RR_FFN", "1", 1); }
            else if(!strcmp(v,"5bit")||!strcmp(v,"5")){ a->rr_ffn = 5; setenv("MT_RR_FFN", "0", 1); }
            else { fprintf(stderr,"-Rrffn must be 4bit or 5bit, got: %s\n", v); return -1; }
            continue;
        }
        if(!strcmp(k,"-Rw") && i+1<argc){
            const char *v = argv[++i];
            if(!strcmp(v,"off")||!strcmp(v,"0")){ a->w4 = 0; setenv("MT_W4", "0", 1); }
            else if(!strcmp(v,"ffn")||!strcmp(v,"1")){ a->w4 = 1; setenv("MT_W4", "1", 1); }
            else if(!strcmp(v,"all")||!strcmp(v,"2")){ a->w4 = 2; setenv("MT_W4", "2", 1); }
            else { fprintf(stderr,"-Rw must be off, ffn or all, got: %s\n", v); return -1; }
            continue;
        }
        if(!strcmp(k,"-Rq") && i+1<argc){
            const char *v = argv[++i];
            if(!strcmp(v,"8bit")||!strcmp(v,"8")){ a->rq_x8 = 1; setenv("MT_X8", "1", 1); }
            else if(!strcmp(v,"off")||!strcmp(v,"0")){ a->rq_x8 = 0; setenv("MT_X8", "0", 1); }
            else { fprintf(stderr,"-Rq must be 8bit or off, got: %s\n", v); return -1; }
            continue;
        }
        if(!strcmp(k,"-Rr") && i+1<argc){
            const char *v = argv[++i];
            if(!strcmp(v,"4bit")||!strcmp(v,"4")){ a->rr_bits = 4; setenv("MT_Q5R", "3", 1); }
            else if(!strcmp(v,"5bit")||!strcmp(v,"5")){ a->rr_bits = 5; setenv("MT_Q5R", "4", 1); }
            else { fprintf(stderr,"-Rr must be 4bit or 5bit, got: %s\n", v); return -1; }
            continue;
        }
        if(!strcmp(k,"-http")){ a->http=1; continue; }
        if(!strcmp(k,"-no-ep")){ a->no_ep=1; continue; }
        if(!strcmp(k,"-ep-yes")){ a->ep_yes=1; continue; }
        if(!strcmp(k,"-ep-no")){ a->ep_no=1; continue; }
        if(!strcmp(k,"-no-error")){ a->no_error=1; continue; }
        if(!strcmp(k,"-cekv") && i+1<argc){ a->cekv_path = argv[++i]; continue; }
        if(!strcmp(k,"-idsm")){
            if(i+1 < argc && !strcmp(argv[i+1], "kv")){ a->idsm_kv_only = 1; i++; }
            if(i+1 < argc && argv[i+1][0] != '-') a->idsm_path = argv[++i];
            if(!a->idsm_path) a->idsm_path = "smdx.idsm";
            continue;
        }
        if(!strcmp(k,"-web") && i+1<argc){
            const char *lang = argv[++i];
            if(strcmp(lang,"cn") && strcmp(lang,"en")){
                fprintf(stderr,"-web language must be cn or en, got: %s\n", lang); return -1;
            }
            a->web = 1;
            a->web_lang = lang;
            if(i+1<argc && argv[i+1][0] != '-'){
                long x = 0;
                if(parse_long_opt(argv[++i], 1, 65535, &x)){
                    fprintf(stderr,"-web port must be 1..65535\n"); return -1;
                }
                a->web_port = (int)x;
            }
            a->http = 1;
            a->http_port = a->web_port;
            continue;
        }
        if(i+1>=argc){
            fprintf(stderr,"missing value for %s\n",k); return -1;
        }
        const char *v = argv[++i];
        long x = 0;
        if(!strcmp(k,"-m")) a->model_path = v;
        else if(!strcmp(k,"-gpu") || !strcmp(k,"-gpu-n")){
            if(parse_long_opt(v, 0, 512, &x)) { fprintf(stderr,"bad value for %s: %s\n",k,v); return -1; }
            a->gpu_layers = (int)x;
        }
        else if(!strcmp(k,"-t") || !strcmp(k,"-cpu-n")){
            if(parse_long_opt(v, 0, 16, &x)) { fprintf(stderr,"bad value for %s: %s\n",k,v); return -1; }
            a->threads = (int)x;
        }
        else if(!strcmp(k,"-ctx")){
            if(parse_long_opt(v, 8, 65536, &x)) { fprintf(stderr,"-ctx must be 8..65536\n"); return -1; }
            a->ctx = (int)x;
        }
        else if(!strcmp(k,"-ag")){
            if(parse_long_opt(v, 1, 16, &x)) { fprintf(stderr,"bad value for -ag: %s\n",v); return -1; }
            a->active_cores = (int)x;
        }
        else if(!strcmp(k,"-temp")){
            if(parse_float_opt(v, 0.0, 5.0, &a->temp)) { fprintf(stderr,"-temp must be 0..5\n"); return -1; }
        }
        else if(!strcmp(k,"-topk")){
            if(parse_long_opt(v, 1, 4096, &x)) { fprintf(stderr,"-topk must be 1..4096\n"); return -1; }
            a->top_k = (int)x;
        }
        else if(!strcmp(k,"-topp")){
            if(parse_float_opt(v, 0.0, 1.0, &a->top_p)) { fprintf(stderr,"-topp must be 0..1\n"); return -1; }
        }
        else if(!strcmp(k,"-n")){
            if(parse_long_opt(v, 1, 8192, &x)) { fprintf(stderr,"-n must be 1..8192\n"); return -1; }
            a->n_predict = (int)x;
        }
        else if(!strcmp(k,"-r")||!strcmp(k,"--repeat-penalty")){
            if(parse_float_opt(v, 0.5, 3.0, &a->repeat_penalty)) { fprintf(stderr,"bad repeat penalty\n"); return -1; }
        }
        else if(!strcmp(k,"-rn")||!strcmp(k,"--repeat-last-n")){
            if(parse_long_opt(v, 0, 65536, &x)) { fprintf(stderr,"bad repeat-last-n\n"); return -1; }
            a->repeat_last_n = (int)x;
        }
        else if(!strcmp(k,"-system")) a->system_prompt = v;
        else if(!strcmp(k,"-pb")){
            if(parse_long_opt(v, 1, 512, &x)) { fprintf(stderr,"-pb must be 1..512\n"); return -1; }
            a->prefill_batch = (int)x;
        }
        else if(!strcmp(k,"-seed")){
            if(parse_long_opt(v, 0, (long)UINT_MAX, &x)) { fprintf(stderr,"bad seed\n"); return -1; }
            a->seed = (unsigned)x;
        }
        else if(!strcmp(k,"-npu")||!strcmp(k,"-npu-n")){
            if(parse_long_opt(v, 0, 512, &x)) { fprintf(stderr,"bad npu layer count\n"); return -1; }
            a->npu_layers = (int)x;
        }
        else if(!strcmp(k,"-mem-guard")||!strcmp(k,"-memguard")){
            if(parse_long_opt(v, 0, 65536, &x)) { fprintf(stderr,"-mem-guard must be 0..65536 MB\n"); return -1; }
            a->mem_guard_mb = (int)x;
        }
        else if(!strcmp(k,"-http-port")){
            if(parse_long_opt(v, 1, 65535, &x)) { fprintf(stderr,"-http-port must be 1..65535\n"); return -1; }
            a->http_port = (int)x;
        }
        else if(!strcmp(k,"-http-key")){
            if(strlen(v) > 256){ fprintf(stderr,"-http-key too long (max 256)\n"); return -1; }
            a->http_key = v;
        }
        else if(!strcmp(k,"-kv")||!strcmp(k,"-kv-type")){
            if(!strcmp(v,"f32"))                a->kv_type = MT_KV_F32;
            else if(!strcmp(v,"f16"))           a->kv_type = MT_KV_F16;
            else if(!strcmp(v,"q8")||!strcmp(v,"q8_0")) a->kv_type = MT_KV_Q8_0;
            else if(!strcmp(v,"q5_1"))          a->kv_type = MT_KV_Q5_1;
            else if(!strcmp(v,"q4_1"))          a->kv_type = MT_KV_Q4_1;
            else if(!strcmp(v,"q4")||!strcmp(v,"q4_0")) a->kv_type = MT_KV_Q4_0;
            else { fprintf(stderr, "-kv: f32|f16|q8_0|q5_1|q4_1|q4_0\n"); return -1; }
        }
        else { fprintf(stderr,"unknown arg: %s\n",k); return -1; }
    }
    if(a->help || a->version) return 0;
    if(!a->no_avx512 && mt_cpu_has_avx512() && !getenv("MT_AVX512")){
        setenv("MT_AVX512", "1", 1);
        setenv("MT_VNNI", "1", 1);
        a->avx512 = 1;
    }
    { const char *e = getenv("MT_AVX512");
      if(!a->avx512 && !(e && atoi(e)) && mt_cpu_has_avx512())
          fprintf(stderr, "检测到设备允许AVX512，可使用-avx512来启用 / Device detected AVX512 support. You can use -avx512 to enable it\n"); }
    if(a->http_key && a->http_key[0]) a->http = 1;
    if(!a->model_path){ fprintf(stderr,"-m <model.gguf> required\n"); return -1; }
    if(a->ctx < 8 || a->ctx > 65536){ fprintf(stderr,"-ctx must be 8..65536\n"); return -1; }
    if(a->n_predict < 1 || a->n_predict > 8192){ fprintf(stderr,"-n must be 1..8192\n"); return -1; }
    if(a->gpu_layers < 0 || a->npu_layers < 0) return -1;
    return 0;
}
