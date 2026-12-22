#define _GNU_SOURCE
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "mt_gguf.h"
#include "mt_quant.h"
#include "mt_forward.h"
#include "mt_kv.h"
#include "mt_sampler.h"
#include "mt_bpe.h"
#include "mt_log.h"
#include "mt_ref.h"
#include "mt_cekv.h"
#include "mt_idsm.h"
#include "mt_gpu.h"
#include "mt_npu.h"
#include "mt_cli_args.h"
#include "mt_ccr.h"

void mt_forward_set_ngl(int);
void mt_forward_set_force_f32(int);

typedef struct {
    const char *model;
    const char *prompt;
    const char *prompt_file;
    const char *stop;
    const char *system_prompt;
    const char *cekv_path;
    const char *idsm_path;
    int    idsm_kv_only;
    int    n_predict;
    int    threads;
    int    ctx;
    float  temp;
    int    top_k;
    float  top_p;
    float  repeat_penalty;
    int    repeat_last_n;
    unsigned seed;
    int    kv_type;
    int    no_bos;
    int    no_echo;
    int    ignore_eos;
    int    topk_logits;
    int    dev;
    int    help;
    int    version;
    int    no_loop;
    int    no_mmap;
    int    force_f32;
    int    prefill_batch;
    int    gpu_layers;
    int    npu_layers;
    int    mem_guard_mb;
    int    cand;
    int    cand_refresh;
    int    no_error;
    int    no_system;
    int    no_chatml;
    int    think;
    int    q4l;
    int    rr_bits;
    int    rr_ffn;
    int    w4;
    int    rq_x8;
} comp_args;

#define MT_R "\033[0m"
#define MT_C "\033[1;36m"
#define MT_S "\033[1;35m"
#define MT_O "\033[1;33m"
#define MT_D "\033[2m"
#define MT_G "\033[32m"

static void usage(void){
    printf(
"\n"
"  " MT_C "llm-smdx-completion" MT_R "  " MT_D "-" MT_R "  raw text completion (no chat templating)\n"
"\n"
MT_S "USAGE" MT_R "\n"
"  " MT_G "llm-smdx-completion -m model.gguf -p \"text\" [options]" MT_R "\n"
"\n"
MT_S "MODEL" MT_R "\n"
"  " MT_O "-m" MT_R " <path>            model file (.gguf)                " MT_D "[required]" MT_R "\n"
"\n"
MT_S "PROMPT" MT_R "\n"
"  " MT_O "-p" MT_R " <text>            prompt text; " MT_O "-" MT_R " reads from stdin\n"
"      " MT_O "--prompt-file" MT_R " <path>  read prompt from a file\n"
"  " MT_O "-system" MT_R " <str>       prepend raw system text\n"
"  " MT_O "-no-system" MT_R "          ignore " MT_O "-system" MT_R "\n"
"  " MT_O "-no-chatml" MT_R "          accepted for CLI compatibility (no template here)\n"
"\n"
MT_S "GENERATION" MT_R "\n"
"  " MT_O "-n" MT_R " <N>               tokens to generate                  " MT_D "[default 128; 0 = logits only]" MT_R "\n"
"  " MT_O "-t" MT_R " <N>               threads (also " MT_O "-cpu-n" MT_R ")            " MT_D "[default min(4,cores)]" MT_R "\n"
"      " MT_O "--ctx" MT_R " <N>           KV context limit                    " MT_D "[default 512]" MT_R "\n"
"      " MT_O "--temp" MT_R " <f>          temperature                         " MT_D "[default 0.80; 0 = greedy]" MT_R "\n"
"      " MT_O "--top-k" MT_R " <N>         top-k                               " MT_D "[default 40; 0 = off]" MT_R "\n"
"      " MT_O "--top-p" MT_R " <f>         top-p                               " MT_D "[default 0.95; 1.0 = off]" MT_R "\n"
"      " MT_O "--seed" MT_R " <N>          RNG seed                            " MT_D "[default 0 = time-based]" MT_R "\n"
"  " MT_O "-r" MT_R " <f>, " MT_O "--repeat-penalty" MT_R " <f>  repetition penalty\n"
"  " MT_O "-rn" MT_R " <N>, " MT_O "--repeat-last-n" MT_R " <N>  repetition window       " MT_D "[default 64]" MT_R "\n"
"  " MT_O "-no-loop" MT_R "            disable repetitive-output stop\n"
"  " MT_O "-pb" MT_R " <N>              prefill batch size               " MT_D "[default 64]" MT_R "\n"
"  " MT_O "-mem-guard" MT_R " <MB>        stop if free RAM drops below  " MT_D "[default 300; 0 = off]" MT_R "\n"
"  " MT_O "-f32" MT_R "                 force FP32 compute path\n"
"\n"
MT_S "BACKENDS" MT_R "\n"
"  " MT_O "-gpu" MT_R " <N>             offload N layers to GPU backend      " MT_D "[default 0]" MT_R "\n"
"  " MT_O "-npu" MT_R " <N>             offload N layers to NPU              " MT_D "[default 0]" MT_R "\n"
"\n"
MT_S "KV CACHE" MT_R "\n"
"      " MT_O "--kv" MT_R " <type>       f32|f16|q8_0|q4_0|q4_1|q5_0|q5_1     " MT_D "[default f32]" MT_R "\n"
"  " MT_O "-cekv" MT_R " <path>          persistent KV cache file (mmap)\n"
"  " MT_O "-idsm" MT_R " [kv] [path]     disk-backed memory pool for the KV cache\n"
"\n"
MT_S "BEHAVIOUR" MT_R "\n"
"      " MT_O "--no-bos" MT_R "          do not add BOS                      " MT_D "[official GPT-2 way]" MT_R "\n"
"      " MT_O "--no-echo" MT_R "         do not echo the prompt\n"
"      " MT_O "--ignore-eos" MT_R "      keep generating even after EOS\n"
"      " MT_O "--stop" MT_R " <str>        stop when this string appears\n"
"  " MT_O "-mmap" MT_R " / " MT_O "-no-mmap" MT_R "     use or skip mmap for model weights\n"
"  " MT_O "-no-error" MT_R "           skip pre-flight checks\n"
"  " MT_O "-think" MT_R "              accepted for CLI compatibility\n"
"\n"
MT_S "DEBUG" MT_R "\n"
"  " MT_O "-Rr" MT_R " <4bit|5bit>      Q5_0 weight reorder precision\n"
"  " MT_O "-Rrffn" MT_R " <4bit|5bit>   compress ffn_down(Q6_K) to int4\n"
"  " MT_O "-Rw" MT_R " <off|ffn|all>    compress weights to int4 4-row\n"
"  " MT_O "-Rq" MT_R " <8bit|off>       widen Q4_K/Q6_K to 1 byte/val\n"
"  " MT_O "-Rk" MT_R " <off|all|ffn>    Q4_K-lite cache\n"
"  " MT_O "-Rc" MT_R " <N>              compute only top-N candidate rows\n"
"  " MT_O "-Rcr" MT_R " <N>             refresh candidate set every N steps  " MT_D "[default 16]" MT_R "\n"
"      " MT_O "--top-k-logits" MT_R " <N>  print top-N logits of the last prompt token\n"
"  " MT_O "-dev" MT_R "                print shape / timing details\n"
"  " MT_O "-v" MT_R "                  verbose loader logs\n"
"  " MT_O "--version" MT_R "            print version\n"
"  " MT_O "-h" MT_R ", " MT_O "--help" MT_R "            this help\n"
"\n"
MT_S "NOTE" MT_R "\n"
"  byte-level models (GPT-2 / this mini chat model) spend ~3 tokens per CJK char.\n"
"  Give " MT_O "-n" MT_R " at least 150 for one full Chinese sentence, or you only get\n"
"  a few characters before the budget runs out.\n"
"  \n");
}

static int kv_type_from_name(const char *s){
    if(!s) return 0;
    if(!strcmp(s,"f32"))  return MT_KV_F32;
    if(!strcmp(s,"f16"))  return MT_KV_F16;
    if(!strcmp(s,"q8")||!strcmp(s,"q8_0")) return MT_KV_Q8_0;
    if(!strcmp(s,"q4")||!strcmp(s,"q4_0")) return MT_KV_Q4_0;
    if(!strcmp(s,"q4_1")) return MT_KV_Q4_1;
    if(!strcmp(s,"q5_1")) return MT_KV_Q5_1;
    return -1;
}

static int is_opt(const char *a, const char *shortn, const char *longn){
    return (shortn && !strcmp(a, shortn)) || (longn && !strcmp(a, longn));
}

static int parse(int argc, char **argv, comp_args *c){
    for(int i = 1; i < argc; i++){
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i+1] : NULL;
        int need = 0;
#define NEED_VALUE() do{ \
            if(!v){ fprintf(stderr, "missing value for %s\n", a); return -1; } \
        }while(0)
        if(is_opt(a,"-m","--model")){ NEED_VALUE(); c->model = v; need=1; }
        else if(is_opt(a,"-p","--prompt")){ NEED_VALUE(); c->prompt = v; need=1; }
        else if(is_opt(a,NULL,"--prompt-file")){ NEED_VALUE(); c->prompt_file = v; need=1; }
        else if(is_opt(a,"-n","--n-predict")){ NEED_VALUE(); c->n_predict = atoi(v); need=1; }
        else if(is_opt(a,"-t","--threads")||is_opt(a,"-cpu-n",NULL)){ NEED_VALUE(); c->threads = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--ctx")||is_opt(a,"-ctx",NULL)){ NEED_VALUE(); c->ctx = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--temp")||is_opt(a,"-temp",NULL)){ NEED_VALUE(); c->temp = (float)atof(v); need=1; }
        else if(is_opt(a,NULL,"--top-k")||is_opt(a,"-topk",NULL)){ NEED_VALUE(); c->top_k = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--top-p")||is_opt(a,"-topp",NULL)){ NEED_VALUE(); c->top_p = (float)atof(v); need=1; }
        else if(is_opt(a,NULL,"--seed")||is_opt(a,"-seed",NULL)){ NEED_VALUE(); c->seed = (unsigned)strtoul(v,NULL,10); need=1; }
        else if(is_opt(a,NULL,"--kv")||is_opt(a,"-kv",NULL)||is_opt(a,"-kv-type",NULL)){
            NEED_VALUE();
            c->kv_type = kv_type_from_name(v);
            if(c->kv_type < 0){ fprintf(stderr,"bad --kv value\n"); return -1; }
            need=1;
        }
        else if(is_opt(a,NULL,"--stop")){ NEED_VALUE(); c->stop = v; need=1; }
        else if(is_opt(a,NULL,"--top-k-logits")){ NEED_VALUE(); c->topk_logits = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--no-bos")){ c->no_bos = 1; }
        else if(is_opt(a,NULL,"--no-echo")){ c->no_echo = 1; }
        else if(is_opt(a,NULL,"--ignore-eos")){ c->ignore_eos = 1; }
        else if(is_opt(a,"-r","--repeat-penalty")){ NEED_VALUE(); c->repeat_penalty = (float)atof(v); need=1; }
        else if(is_opt(a,"-rn","--repeat-last-n")){ NEED_VALUE(); c->repeat_last_n = atoi(v); need=1; }
        else if(is_opt(a,"-no-loop","--no-loop")){ c->no_loop = 1; }
        else if(is_opt(a,"-pb",NULL)){ NEED_VALUE(); c->prefill_batch = atoi(v); need=1; }
        else if(is_opt(a,"-mem-guard","-memguard")){ NEED_VALUE(); c->mem_guard_mb = atoi(v); need=1; }
        else if(is_opt(a,"-f32",NULL)){ c->force_f32 = 1; }
        else if(is_opt(a,"-gpu","-gpu-n")){ NEED_VALUE(); c->gpu_layers = atoi(v); need=1; }
        else if(is_opt(a,"-npu","-npu-n")){ NEED_VALUE(); c->npu_layers = atoi(v); need=1; }
        else if(is_opt(a,"-no-mmap",NULL)){ c->no_mmap = 1; }
        else if(is_opt(a,"-mmap",NULL)){ c->no_mmap = 0; }
        else if(is_opt(a,"-no-error",NULL)){ c->no_error = 1; }
        else if(is_opt(a,"-system",NULL)){ NEED_VALUE(); c->system_prompt = v; need=1; }
        else if(is_opt(a,"-no-system",NULL)){ c->no_system = 1; }
        else if(is_opt(a,"-no-chatml",NULL)){ c->no_chatml = 1; }
        else if(is_opt(a,"-think",NULL)){ c->think = 1; }
        else if(is_opt(a,"-ag",NULL)){ NEED_VALUE(); need=1; }
        else if(is_opt(a,"-cekv",NULL)){ NEED_VALUE(); c->cekv_path = v; need=1; }
        else if(is_opt(a,"-idsm",NULL)){
            if(i+1 < argc && !strcmp(argv[i+1], "kv")){ c->idsm_kv_only = 1; i++; }
            if(i+1 < argc && argv[i+1][0] != '-') c->idsm_path = argv[++i];
            if(!c->idsm_path) c->idsm_path = "smdx.idsm";
        }
        else if(is_opt(a,"-Rk",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"off")||!strcmp(v,"0")){ c->q4l = 0; setenv("MT_DX_Q4L", "0", 1); }
            else if(!strcmp(v,"all")||!strcmp(v,"1")){ c->q4l = 1; setenv("MT_DX_Q4L", "1", 1); }
            else if(!strcmp(v,"ffn")){ c->q4l = 2; setenv("MT_DX_Q4L", "ffn", 1); }
            else { fprintf(stderr,"-Rk must be off, all or ffn, got: %s\n", v); return -1; }
            need=1;
        }
        else if(is_opt(a,"-Rc",NULL)){ NEED_VALUE(); c->cand = atoi(v); need=1; }
        else if(is_opt(a,"-Rcr",NULL)){ NEED_VALUE(); c->cand_refresh = atoi(v); need=1; }
        else if(is_opt(a,"-Rrffn",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"4bit")||!strcmp(v,"4")){ c->rr_ffn = 4; setenv("MT_RR_FFN", "1", 1); }
            else if(!strcmp(v,"5bit")||!strcmp(v,"5")){ c->rr_ffn = 5; setenv("MT_RR_FFN", "0", 1); }
            else { fprintf(stderr,"-Rrffn must be 4bit or 5bit, got: %s\n", v); return -1; }
            need=1;
        }
        else if(is_opt(a,"-Rw",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"off")||!strcmp(v,"0")){ c->w4 = 0; setenv("MT_W4", "0", 1); }
            else if(!strcmp(v,"ffn")||!strcmp(v,"1")){ c->w4 = 1; setenv("MT_W4", "1", 1); }
            else if(!strcmp(v,"all")||!strcmp(v,"2")){ c->w4 = 2; setenv("MT_W4", "2", 1); }
            else { fprintf(stderr,"-Rw must be off, ffn or all, got: %s\n", v); return -1; }
            need=1;
        }
        else if(is_opt(a,"-Rq",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"8bit")||!strcmp(v,"8")){ c->rq_x8 = 1; setenv("MT_X8", "1", 1); }
            else if(!strcmp(v,"off")||!strcmp(v,"0")){ c->rq_x8 = 0; setenv("MT_X8", "0", 1); }
            else { fprintf(stderr,"-Rq must be 8bit or off, got: %s\n", v); return -1; }
            need=1;
        }
        else if(is_opt(a,"-Rr",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"4bit")||!strcmp(v,"4")){ c->rr_bits = 4; setenv("MT_Q5R", "3", 1); }
            else if(!strcmp(v,"5bit")||!strcmp(v,"5")){ c->rr_bits = 5; setenv("MT_Q5R", "4", 1); }
            else { fprintf(stderr,"-Rr must be 4bit or 5bit\n"); return -1; }
            need=1;
        }
        else if(is_opt(a,"-http",NULL)||is_opt(a,"-web",NULL)||is_opt(a,"-no-ep",NULL)||
                is_opt(a,"-ep-yes",NULL)||is_opt(a,"-ep-no",NULL)){
            fprintf(stderr, "warn: %s is not supported by llm-smdx-completion; ignored\n", a);
        }
        else if(is_opt(a,"-http-port",NULL)||is_opt(a,"-http-key",NULL)){
            NEED_VALUE(); need=1;
            fprintf(stderr, "warn: %s is not supported by llm-smdx-completion; ignored\n", a);
        }
        else if(is_opt(a,"-dev","-debug")){ c->dev = 1; }
        else if(is_opt(a,"--version",NULL)){ c->version = 1; }
        else if(is_opt(a,"-h","--help")){ c->help = 1; }
        else if(is_opt(a,"-v",NULL)){ g_mt_verbose = 1; }
        else { fprintf(stderr, "unknown option: %s\n", a); return -1; }
        if(need) i++;
#undef NEED_VALUE
    }
    if(c->help) return 1;
    if(c->version) return 2;
    if(!c->model){ fprintf(stderr, "need -m model\n"); return -1; }
    if(!c->prompt && !c->prompt_file){ fprintf(stderr, "need -p prompt or --prompt-file\n"); return -1; }
    return 0;
}

static char *load_prompt(comp_args *c){
    if(c->prompt_file){
        FILE *fp = fopen(c->prompt_file, "rb");
        if(!fp){ fprintf(stderr, "cannot open prompt file %s\n", c->prompt_file); return NULL; }
        size_t cap = 4096, len = 0;
        char *buf = malloc(cap);
        if(!buf){ fclose(fp); return NULL; }
        while(1){
            if(len + 2048 > cap){
                size_t nc = cap * 2;
                char *nb = realloc(buf, nc);
                if(!nb){ free(buf); fclose(fp); return NULL; }
                buf = nb; cap = nc;
            }
            size_t got = fread(buf + len, 1, 2048, fp);
            len += got;
            if(got < 2048) break;
        }
        fclose(fp);
        buf[len] = 0;
        return buf;
    }
    if(!strcmp(c->prompt, "-")){
        size_t cap = 4096, len = 0;
        char *buf = malloc(cap);
        if(!buf) return NULL;
        while(1){
            if(len + 2048 > cap){
                size_t nc = cap * 2;
                char *nb = realloc(buf, nc);
                if(!nb){ free(buf); return NULL; }
                buf = nb; cap = nc;
            }
            size_t got = fread(buf + len, 1, 2048, stdin);
            len += got;
            if(got < 2048) break;
        }
        buf[len] = 0;
        return buf;
    }
    return strdup(c->prompt);
}

static void dump_topk(const float *logits, int vocab, int k, mt_bpe *bpe){
    if(k <= 0) k = 5;
    if(k > vocab) k = vocab;
    int *idx = malloc((size_t)k * sizeof(int));
    float *val = malloc((size_t)k * sizeof(float));
    if(!idx || !val){ free(idx); free(val); return; }
    int cnt = 0;
    for(int i = 0; i < vocab; i++){
        float x = logits[i];
        if(cnt < k){
            int j = cnt++;
            while(j > 0 && val[j-1] < x){ val[j]=val[j-1]; idx[j]=idx[j-1]; j--; }
            val[j]=x; idx[j]=i;
        } else if(x > val[k-1]){
            int j = k-1;
            while(j > 0 && val[j-1] < x){ val[j]=val[j-1]; idx[j]=idx[j-1]; j--; }
            val[j]=x; idx[j]=i;
        }
    }
    fprintf(stderr, MTC_ACC "[logits]" MTC_RST " vocab=%d  logits[0..7]=", vocab);
    for(int i = 0; i < 8 && i < vocab; i++) fprintf(stderr, " %.4f", logits[i]);
    fprintf(stderr, "\n");
    char *txt = NULL;
    for(int i = 0; i < cnt; i++){
        int ids[1] = { idx[i] };
        txt = mt_bpe_decode(bpe, ids, 1);

        char show[64]; int p = 0;
        for(int q = 0; txt && txt[q] && p < 60; q++){
            unsigned char ch = (unsigned char)txt[q];
            if(ch == '\n'){ show[p++]='\\'; show[p++]='n'; }
            else if(ch == '\t'){ show[p++]='\\'; show[p++]='t'; }
            else if(ch < 32 || ch == 127){
                if(p + 6 > (int)sizeof show) break;
                p += snprintf(show+p, 6, "\\x%02x", ch);
            }
            else show[p++] = (char)ch;
        }
        show[p] = 0;
        fprintf(stderr, "  #%d id=%-6d val=%9.4f  \"%s\"\n", i+1, idx[i], val[i], show);
        free(txt); txt = NULL;
    }
    free(idx); free(val);
}

static double now_ms(void){
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double cpu_ms(void){
    struct timespec ts;
    if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return -1.0;
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static long mem_avail_kb(void){
    FILE *fp = fopen("/proc/meminfo", "r");
    if(!fp) return -1;
    char line[128]; long kb = -1;
    while(fgets(line, sizeof line, fp)){
        if(sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(fp);
    return kb;
}

typedef struct { float s; int id; } mt_cand_node;
static void mt_cand_down(mt_cand_node *h, int n, int i){
    for(;;){
        int l = i*2+1, r = l+1, m = i;
        if(l < n && h[l].s < h[m].s) m = l;
        if(r < n && h[r].s < h[m].s) m = r;
        if(m == i) break;
        mt_cand_node t = h[i]; h[i] = h[m]; h[m] = t; i = m;
    }
}
static void mt_cand_update(const float *lg, int vocab, int C){
    if(!lg || vocab <= 0 || C <= 0 || C >= vocab){ mt_ref_cand_clear(); return; }
    mt_cand_node *h = (mt_cand_node *)malloc((size_t)C * sizeof(mt_cand_node));
    int *idx = (int *)malloc((size_t)C * sizeof(int));
    if(!h || !idx){ free(h); free(idx); mt_ref_cand_clear(); return; }
    for(int i = 0; i < C; i++){ h[i].s = lg[i]; h[i].id = i; }
    for(int i = C/2-1; i >= 0; i--) mt_cand_down(h, C, i);
    for(int i = C; i < vocab; i++){
        if(lg[i] > h[0].s){ h[0].s = lg[i]; h[0].id = i; mt_cand_down(h, C, 0); }
    }
    for(int i = 0; i < C; i++) idx[i] = h[i].id;
    mt_ref_cand_set(idx, C);
    free(h); free(idx);
}

static mt_cekv *g_cekv = NULL;
static mt_idsm *g_idsm = NULL;
static void *comp_idsm_alloc_cb(size_t n){ return mt_idsm_alloc(g_idsm, n); }

static void mt_print_banner(const mt_gguf_file *f, const mt_cfg *cfg,
                            const char *path, int ctx, int nthreads,
                            const char *kvname, double load_ms){

    if(!isatty(STDERR_FILENO)) return;
    uint32_t qt = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        if(f->tensors[i].type == 6u){ continue; }
        if(!qt) qt = f->tensors[i].type;
    }
    const char *qname = qt ? mt_type_name(qt) : "F32";
    double mb = (double)f->file_size / (1024.0*1024.0);
    double params = 0;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        double n = 1;
        for(uint32_t d = 0; d < f->tensors[i].n_dims && d < 4; d++) n *= (double)f->tensors[i].dims[d];
        params += n;
    }
    double bpw = params > 0 ? (double)f->file_size * 8.0 / params : 0;

    const char *bar = MTC_DIM;
    const char *rst = MTC_RST;
    fprintf(stderr, "\n%s╭──────────────────────────────────────────────────────╮%s\n", bar, rst);
    fprintf(stderr, "%s│%s " MTC_OK "LLM-SMDX" MTC_RST "  " MTC_DIM "%s%s\n",
            bar, rst, path, rst);
    fprintf(stderr, "%s│%s " MTC_INFO "quant" MTC_RST "  " MTC_ACC "%s" MTC_RST
                    "  " MTC_DIM "avg %.2f bpw%s\n", bar, rst, qname, bpw, rst);
    fprintf(stderr, "%s│%s " MTC_INFO "size " MTC_RST "  %s%.1f MiB  %s%llu 张量%s\n",
            bar, rst, MTC_ACC, mb, rst, (unsigned long long)f->tensor_count, rst);
    fprintf(stderr, "%s│%s " MTC_INFO "arch " MTC_RST "  %s  %s%d 层 / %d embd / %d ff / vocab %d%s\n",
            bar, rst, cfg->is_gpt2 ? "gpt2" : "llama-like", MTC_DIM,
            cfg->n_layers, cfg->n_embd, cfg->n_ff, cfg->vocab_size, rst);
    fprintf(stderr, "%s│%s " MTC_INFO "ctx  " MTC_RST "  %s%d%s  " MTC_INFO "kv" MTC_RST " %s%s%s  "
                    MTC_INFO "threads" MTC_RST " %s%d%s\n",
            bar, rst, MTC_ACC, ctx, rst, "", kvname, "", MTC_ACC, nthreads, rst);
    fprintf(stderr, "%s│%s " MTC_INFO "load " MTC_RST "  %s%.0f ms%s\n",
            bar, rst, MTC_ACC, load_ms, rst);
    fprintf(stderr, "%s╰──────────────────────────────────────────────────────╯%s\n", bar, rst);
}

static const char *mt_tps_color(double tps){
    if(tps >= 500.0) return MTC_OK;
    if(tps >= 100.0) return MTC_ACC;
    return MTC_ERR;
}

/* 我觉得这个项目在github上能有3颗星就不错了 */

int main(int argc, char **argv){
    mt_ccr_apply(argv[0]);
    comp_args c;
    memset(&c, 0, sizeof c);
    c.n_predict = 128;
    { long nc = sysconf(_SC_NPROCESSORS_ONLN); c.threads = (nc > 0 && nc < 4) ? (int)nc : 4; }
    c.ctx       = 512;
    c.temp      = 0.8f;
    c.top_k     = 40;
    c.top_p     = 0.95f;
    c.kv_type   = MT_KV_F32;
    c.repeat_penalty = 1.0f;
    c.repeat_last_n  = 64;
    c.mem_guard_mb   = 300;
    c.cand_refresh   = 16;
    c.q4l            = -1;

    int pr = parse(argc, argv, &c);
    if(pr == 1){ usage(); return 0; }
    if(pr == 2){ printf("LLM-SMDX %s\n", MT_VERSION); return 0; }
    if(pr < 0) return 2;
    if(c.ctx < 8){
        fprintf(stderr, "error: --ctx must be >= 8 (got %d)\n", c.ctx);
        return 2;
    }
    if(c.dev) g_mt_dev = 1;

    if(c.q4l == 0){ if(!getenv("MT_DX_Q4L")) setenv("MT_DX_Q4L", "0", 1); }
    else if(c.q4l == 1) setenv("MT_DX_Q4L", "1", 1);
    else if(c.q4l == 2) setenv("MT_DX_Q4L", "ffn", 1);
    if(c.cand <= 0){ const char *e = getenv("MT_CAND"); if(e && e[0]) c.cand = atoi(e); }
    if(c.rr_ffn == 4) setenv("MT_RR_FFN", "1", 1);
    else if(c.rr_ffn == 5) setenv("MT_RR_FFN", "0", 1);
    if(c.rq_x8){
        setenv("MT_X8", "1", 1);
#if !defined(__x86_64__) && !defined(_M_X64)
        fprintf(stderr, "note: -Rq 8bit only applies to x86 AVX2 hosts; ignored here\n");
#endif
    }
    if(c.rr_bits == 4) setenv("MT_Q5R", "3", 1);
    else if(c.rr_bits == 5) setenv("MT_Q5R", "4", 1);
    if(c.w4 > 0) setenv("MT_W4", c.w4 == 1 ? "1" : "2", 1);

    double t_load0 = now_ms();
    mt_forward_deq_cache_clear();
    mt_gguf_file *f = mt_gguf_open(c.model, c.no_mmap ? 0 : 1);
    if(f){

        char why[512];
        if(mt_check_arch_supported(f, why, sizeof why) != 0){
            fprintf(stderr, MTC_ERR "error: " MTC_RST "unsupported model architecture\n%s\n", why);
            mt_gguf_close(f);
            return 1;
        }
    }
    if(!f){
        fprintf(stderr, MTC_ERR "error: " MTC_RST "cannot open model %s\n", c.model);
        {
            char cwd[512]; const char *wd = getcwd(cwd, sizeof cwd) ? cwd : "?";
            fprintf(stderr, "       path : %s\n", c.model);
            fprintf(stderr, "       cwd  : %s\n", wd);
            if(c.model[0] != '/' && strncmp(c.model, "./", 2) != 0 && strncmp(c.model, "../", 3) != 0)
                fprintf(stderr, "       hint : relative names are resolved against the cwd; try ./%s or an absolute path\n", c.model);
            else
                fprintf(stderr, "       hint : this path does not exist here - run ls in that directory, or pass the full path (e.g. $HOME/text.mtmd)\n");
            fprintf(stderr, "       note : .gguf and .mtmd are both accepted\n");
        }
        return 1;
    }
    /* 什么东西，哦，什么东西 */
    mt_cfg cfg;
    if(mt_cfg_read(f, &cfg) != 0){
        fprintf(stderr, MTC_ERR "error: " MTC_RST "model config unreadable\n");
        return 1;
    }

    mt_family_detect(f, &cfg.info);
    cfg.rope_type = cfg.info.rope_type;
    cfg.tok_im_start = cfg.info.tok_im_start;
    cfg.tok_im_end   = cfg.info.tok_im_end;
    cfg.partial_rotary_factor = 1.0f;
    mt_bpe *bpe = mt_bpe_load(f);
    if(!bpe){
        fprintf(stderr, MTC_ERR "error: " MTC_RST "tokenizer unreadable\n");
        return 1;
    }
    if(c.threads < 1) c.threads = 1;
    mt_ref_set_threads(c.threads);

    int use_gpu = 0;
    if(c.gpu_layers > 0){
        if(mt_gpu_init(f, c.gpu_layers)){
            mt_forward_set_ngl(c.gpu_layers);
            use_gpu = 1;
        } else {
            fprintf(stderr, MTC_WARN "warn: " MTC_RST "GPU init failed, falling back to CPU\n");
        }
    }
    if(c.gpu_layers > 0 && !mt_gpu_ready()){
        fprintf(stderr, "[gpu] ngl=%d ignored: no GPU backend library, or no Q4_K tensor / self-test failed\n",
                c.gpu_layers);
    }
    mt_npu_init(c.npu_layers);
    mt_forward_set_force_f32(c.force_f32);

    int n_layers = cfg.n_layers;
    int ctx      = c.ctx;
    if(ctx > cfg.n_pos && cfg.is_gpt2) ctx = cfg.n_pos;

    if(c.idsm_path){
        int nkv = 0;
        double per_ctx = 0;
        double need = mt_kv_plan_bytes(cfg.n_layers, ctx, cfg.kv_dim, c.kv_type,
                                       cfg.is_recr, &nkv, &per_ctx);
        size_t bytes = (size_t)need + 32u*1024u*1024u;
        char ierr[256] = {0};
        g_idsm = mt_idsm_create(c.idsm_path, bytes, ierr, sizeof ierr);
        if(!g_idsm){
            fprintf(stderr, "[idsm] refuse to start: %s (path=%s need=%.0fMB)\n",
                    ierr[0] ? ierr : "create failed", c.idsm_path, (double)bytes/1048576.0);
            return 3;
        }
        mt_kv_set_ext_alloc(comp_idsm_alloc_cb);
        fprintf(stderr, "[idsm] enabled: %s cap=%.0fMB used=%.0fMB\n",
                mt_idsm_path(g_idsm), (double)mt_idsm_capacity(g_idsm)/1048576.0,
                (double)mt_idsm_used(g_idsm)/1048576.0);
    }

    mt_kv_cache *kv = mt_kv_create_typed_map(n_layers, ctx, cfg.kv_dim, c.kv_type,
                                             cfg.is_recr);
    if(kv && cfg.is_hybrid){

        int hk = cfg.ssm_d_state, nk = cfg.ssm_n_group;
        int nv = cfg.ssm_dt_rank, hv = (nv>0) ? cfg.ssm_d_inner/nv : hk;
        int conv_dim = hk*nk*2 + hv*nv;
        if(mt_kv_init_gdn(kv, cfg.ssm_d_conv, conv_dim, nv, hv, hk) != 0){
            fprintf(stderr, MTC_ERR "error: " MTC_RST "gdn state alloc failed\n");
            return 1;
        }
    }
    if(!kv){
        fprintf(stderr, MTC_ERR "error: " MTC_RST "kv alloc failed (ctx=%d, layers=%d)\n", ctx, n_layers);
        return 1;
    }
    if(c.cekv_path){
        g_cekv = mt_cekv_open(c.cekv_path, kv, 64);
        if(!g_cekv) fprintf(stderr, "cekv open failed: %s (disabled)\n", c.cekv_path);
        else fprintf(stderr, "cekv enabled: %s\n", c.cekv_path);
    }
    mt_forward_prerepack(f);
    mt_forward_k16_prebuild(f, cfg.n_layers, cfg.n_embd, cfg.n_ff);
    mt_forward_i8_prebuild(f, cfg.n_layers, cfg.n_embd, cfg.n_ff);
    double t_load1 = now_ms();

    mt_print_banner(f, &cfg, c.model, ctx, c.threads,
                    mt_kv_type_name(c.kv_type), t_load1 - t_load0);
    if(c.dev){
        fprintf(stderr, "  eps=%.6g kv_type=%s threads=%d gpu=%s npu=%d load=%.0fms\n",
                cfg.rms_eps, mt_kv_type_name(c.kv_type), c.threads, use_gpu ? "on" : "off",
                c.npu_layers, t_load1 - t_load0);
    }

    char *prompt = load_prompt(&c);
    if(!prompt){ return 1; }

    int syslen = (c.system_prompt && !c.no_system) ? (int)strlen(c.system_prompt) : 0;
    int cap_ids = (int)strlen(prompt) + syslen + 16;
    int *ids = malloc((size_t)cap_ids * sizeof(int));
    int n_ids = 0;
    if(!c.no_bos){
        int bos = -1;
        if(cfg.is_gpt2){

            bos = 50256;
        } else {
            bos = cfg.info.bos_id;
        }
        if(bos >= 0 && bos < cfg.vocab_size && n_ids < cap_ids) ids[n_ids++] = bos;
    }
    if(syslen > 0){
        n_ids += mt_bpe_encode(bpe, c.system_prompt, ids + n_ids, cap_ids - n_ids);
        n_ids += mt_bpe_encode(bpe, "\n\n", ids + n_ids, cap_ids - n_ids);
    }
    n_ids += mt_bpe_encode(bpe, prompt, ids + n_ids, cap_ids - n_ids);
    if(n_ids <= 0){
        fprintf(stderr, MTC_ERR "error: " MTC_RST "prompt is empty\n");
        return 1;
    }
    if(n_ids >= ctx - 1){
        /* Same policy as the CLI and the HTTP server: keep a 64-token head plus
           the tail, drop the middle, and say exactly how much was dropped. */
        int keep = ctx - 4;
        if(keep < 8) keep = 8;
        int head = 64;
        if(head > keep / 2) head = keep / 2;
        int tail = keep - head;
        if(tail < 1){ head = 0; tail = keep; }
        int dropped = n_ids - keep;
        memmove(ids + head, ids + n_ids - tail, (size_t)tail * sizeof(int));
        n_ids = head + tail;
        fprintf(stderr, MTC_WARN "warn: " MTC_RST
                "prompt truncated: kept head=%d tail=%d, dropped=%d tokens (ctx=%d)\n",
                head, tail, dropped, ctx);
    }

    if(!c.no_echo && c.n_predict > 0){

        if(isatty(STDOUT_FILENO)) printf("%s%s%s", MTC_DIM, prompt, MTC_RST);
        else printf("%s", prompt);
        fflush(stdout);
    }

    if(c.dev){
        fprintf(stderr, "  prompt tokens n=%d:", n_ids);
        for(int i = 0; i < n_ids && i < 16; i++) fprintf(stderr, " %d", ids[i]);
        if(n_ids > 16) fprintf(stderr, " ...");
        fprintf(stderr, "\n");
    }

    double t_pf0 = now_ms();
    int pos = 0;
    float *logits = NULL;
    int cekv_reuse = g_cekv && !cfg.is_hybrid && !cfg.is_gpt2;
    int common = cekv_reuse ? mt_cekv_match(g_cekv, ids, n_ids, kv) : 0;
    if(cekv_reuse && common == n_ids){
        pos = n_ids - 1;
        logits = mt_forward_step(f, &cfg, kv, ids[pos], pos);
        if(logits) pos++;
        fprintf(stderr, "[cekv] prompt restored: %d tokens\n", n_ids);
    } else {
        int pf_batch = c.prefill_batch > 0 ? c.prefill_batch : 64;
        if(pf_batch < 1) pf_batch = 1;
        if(pf_batch > 512) pf_batch = 512;
        for(int i = 0; i < n_ids; ){
            int cnt = n_ids - i;
            if(cnt > pf_batch) cnt = pf_batch;
            if(logits) free(logits);
            if(cnt == 1) logits = mt_forward_step(f, &cfg, kv, ids[i], pos);
            else         logits = mt_forward_batch(f, &cfg, kv, ids + i, cnt, pos);
            int advanced = cnt;
            if(!logits && cnt > 1){

                fprintf(stderr, MTC_WARN "[batch]" MTC_RST " fallback to per-token from pos %d\n", pos);
                pf_batch = 1;
                logits = mt_forward_step(f, &cfg, kv, ids[i], pos);
                advanced = 1;
            }
            if(!logits){
                fprintf(stderr, MTC_ERR "error: " MTC_RST "forward failed at token %d\n", i);
                return 1;
            }

            pos += advanced;
            i   += advanced;
        }
        if(cekv_reuse && logits) mt_cekv_insert(g_cekv, ids, n_ids, kv);
    }
    double t_pf1 = now_ms();

    if(c.dev) fprintf(stderr, "  prefill %d tok in %.0fms (%.2f tok/s)  pos=%d\n",
                      n_ids, t_pf1 - t_pf0, n_ids / ((t_pf1 - t_pf0) / 1000.0), pos);

    if(c.topk_logits > 0) dump_topk(logits, cfg.vocab_size, c.topk_logits, bpe);
    if(c.cand > 0 && logits) mt_cand_update(logits, cfg.vocab_size, c.cand);

    if(c.n_predict <= 0){
        if(c.topk_logits <= 0) dump_topk(logits, cfg.vocab_size, 5, bpe);
        fprintf(stderr, MTC_OK "\n[done]" MTC_RST " logits only, no generation\n");
        return 0;
    }

    mt_sampler s;
    mt_sampler_init(&s);
    s.temperature = c.temp;
    s.top_k       = c.top_k;
    s.top_p       = c.top_p;
    s.rng         = c.seed ? c.seed : (unsigned)time(NULL);
    s.loop_guard  = c.no_loop ? 0 : 1;
    s.repeat_penalty = c.repeat_penalty;
    s.repeat_last_n  = c.repeat_last_n;

    int eos = cfg.info.eos_id;
    int n_gen = 0;
    int hit_stop = 0;

    size_t stop_cap = 0;
    char *genbuf = NULL;
    if(c.stop){
        size_t L = strlen(c.stop);
        if(L > ((size_t)-1 - 4) / 2){
            fprintf(stderr, MTC_ERR "error: " MTC_RST "--stop string too long\n");
            return 2;
        }
        stop_cap = L * 2 + 4;
        genbuf = malloc(stop_cap);
        if(!genbuf){
            fprintf(stderr, MTC_ERR "error: " MTC_RST "out of memory for --stop buffer\n");
            return 1;
        }
        genbuf[0] = 0;
    }
    size_t genlen = 0;
    double t_gen0 = now_ms();
    double cpu0 = cpu_ms();

    for(int i = 0; i < c.n_predict; i++){
        if(pos >= ctx - 1){
            fprintf(stderr, MTC_WARN "\nwarn: " MTC_RST "context full (%d)\n", ctx);
            break;
        }
        if(c.mem_guard_mb > 0){
            long avail = mem_avail_kb();
            if(avail >= 0 && avail < (long)c.mem_guard_mb * 1024){
                fprintf(stderr, MTC_WARN "\n[mem] " MTC_RST "available %ldMB < %dMB, stopping\n",
                        avail/1024, c.mem_guard_mb);
                break;
            }
        }
        int next = mt_sample(logits, cfg.vocab_size, &s);
        if(next < 0) break;
        mt_sampler_push(&s, next);
        if(mt_sampler_is_loop(&s)){
            fprintf(stderr, MTC_WARN "\n[loop] " MTC_RST "repetitive output detected, stopped\n");
            break;
        }
        if(!c.ignore_eos && next == eos) break;

        char buf[256];
        int m = mt_bpe_token_to_bytes(bpe, next, buf, (int)sizeof buf);
        if(m > 0){ fwrite(buf, 1, (size_t)m, stdout); fflush(stdout); }
        n_gen++;

        if(c.stop && m > 0){
            size_t total = genlen + (size_t)m;
            size_t keep = stop_cap - 1;
            if(total > keep){
                size_t drop = total - keep;
                if(drop >= genlen){

                    memcpy(genbuf, buf + (size_t)m - keep, keep);
                } else {
                    memmove(genbuf, genbuf + drop, genlen - drop);
                    memcpy(genbuf + (genlen - drop), buf, (size_t)m);
                }
                genlen = keep;
            } else {
                memcpy(genbuf + genlen, buf, (size_t)m);
                genlen = total;
            }
            genbuf[genlen] = 0;
            if(strstr(genbuf, c.stop)){ hit_stop = 1; break; }
        }

        int rf = (c.cand > 0 && c.cand_refresh > 0 && ((i + 1) % c.cand_refresh) == 0);
        if(rf) mt_ref_cand_clear();
        if(logits) free(logits);
        logits = mt_forward_step(f, &cfg, kv, next, pos);
        if(!logits){
            fprintf(stderr, MTC_ERR "\nerror: " MTC_RST "forward failed at gen %d\n", i);
            break;
        }
        pos++;
        if(rf && logits) mt_cand_update(logits, cfg.vocab_size, c.cand);
    }
    double t_gen1 = now_ms();
    double cpu1 = cpu_ms();

    if(logits) free(logits);

    double sec = (t_gen1 - t_gen0) / 1000.0;
    double tps = (sec > 0 && n_gen > 0) ? n_gen / sec : 0;
    double cpupct = (cpu0 >= 0.0 && cpu1 >= 0.0 && sec > 0)
                    ? (cpu1 - cpu0) / (sec * 1000.0) * 100.0 : 0.0;
    if(cpupct < 0.0) cpupct = 0.0;
    double cpucap = (double)(c.threads > 0 ? c.threads : 1) * 100.0;
    if(cpupct > cpucap) cpupct = cpucap;
    printf("\n");
    fflush(stdout);
    fprintf(stderr, MTC_OK "[gen]" MTC_RST " %d tok in %.2fs  %s%.2f tok/s%s  %s%.1f ms/tok%s  "
                    MTC_DIM "cpu %.0f%%" MTC_RST "\n",
            n_gen, sec,
            mt_tps_color(tps), tps, MTC_RST,
            mt_tps_color(tps), n_gen > 0 ? 1000.0 / tps : 0.0, MTC_RST,
            cpupct);
    if(hit_stop) fprintf(stderr, MTC_INFO "[gen]" MTC_RST " stopped by --stop\n");
    free(genbuf);

    free(ids);
    free(prompt);
    mt_gpu_stats();
    mt_cekv_close(g_cekv);
    mt_kv_free(kv);
    mt_idsm_close(g_idsm);
    mt_bpe_free(bpe);
    mt_gguf_close(f);
    return 0;
}
