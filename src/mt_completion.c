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

typedef struct {
    const char *model;
    const char *prompt;
    const char *prompt_file;
    const char *stop;
    int    n_predict;
    int    threads;
    int    ctx;
    float  temp;
    int    top_k;
    float  top_p;
    unsigned seed;
    int    kv_type;
    int    no_bos;
    int    no_echo;
    int    ignore_eos;
    int    topk_logits;
    int    dev;
    int    help;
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
"\n"
MT_S "GENERATION" MT_R "\n"
"  " MT_O "-n" MT_R " <N>               tokens to generate                  " MT_D "[default 128; 0 = logits only]" MT_R "\n"
"  " MT_O "-t" MT_R " <N>               threads                             " MT_D "[default 4]" MT_R "\n"
"      " MT_O "--ctx" MT_R " <N>           KV context limit                    " MT_D "[default 512]" MT_R "\n"
"      " MT_O "--temp" MT_R " <f>          temperature                         " MT_D "[default 0.80; 0 = greedy]" MT_R "\n"
"      " MT_O "--top-k" MT_R " <N>         top-k                               " MT_D "[default 40; 0 = off]" MT_R "\n"
"      " MT_O "--top-p" MT_R " <f>         top-p                               " MT_D "[default 0.95; 1.0 = off]" MT_R "\n"
"      " MT_O "--seed" MT_R " <N>          RNG seed                            " MT_D "[default 0 = time-based]" MT_R "\n"
"\n"
MT_S "KV CACHE" MT_R "\n"
"      " MT_O "--kv" MT_R " <type>       f32|f16|q8_0|q4_0|q4_1|q5_0|q5_1     " MT_D "[default f32]" MT_R "\n"
"\n"
MT_S "BEHAVIOUR" MT_R "\n"
"      " MT_O "--no-bos" MT_R "          do not add BOS                      " MT_D "[official GPT-2 way]" MT_R "\n"
"      " MT_O "--no-echo" MT_R "         do not echo the prompt\n"
"      " MT_O "--ignore-eos" MT_R "      keep generating even after EOS\n"
"      " MT_O "--stop" MT_R " <str>        stop when this string appears\n"
"\n"
MT_S "DEBUG" MT_R "\n"
"      " MT_O "--top-k-logits" MT_R " <N>  print top-N logits of the last prompt token\n"
"  " MT_O "-dev" MT_R "                print shape / timing details\n"
"  " MT_O "-v" MT_R "                  verbose loader logs\n"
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
    if(!strcmp(s,"q8_0")) return MT_KV_Q8_0;
    if(!strcmp(s,"q4_0")) return MT_KV_Q4_0;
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
        else if(is_opt(a,"-t","--threads")){ NEED_VALUE(); c->threads = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--ctx")){ NEED_VALUE(); c->ctx = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--temp")){ NEED_VALUE(); c->temp = (float)atof(v); need=1; }
        else if(is_opt(a,NULL,"--top-k")){ NEED_VALUE(); c->top_k = atoi(v); need=1; }
        else if(is_opt(a,NULL,"--top-p")){ NEED_VALUE(); c->top_p = (float)atof(v); need=1; }
        else if(is_opt(a,NULL,"--seed")){ NEED_VALUE(); c->seed = (unsigned)strtoul(v,NULL,10); need=1; }
        else if(is_opt(a,NULL,"--kv")){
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
        else if(is_opt(a,"-Rr",NULL)){
            NEED_VALUE();
            if(!strcmp(v,"4bit")||!strcmp(v,"4")) setenv("MT_Q5R","3",1);
            else if(!strcmp(v,"5bit")||!strcmp(v,"5")) setenv("MT_Q5R","2",1);
            else { fprintf(stderr,"-Rr must be 4bit or 5bit\n"); return -1; }
            need=1;
        }
        else if(is_opt(a,"-dev",NULL)){ c->dev = 1; }
        else if(is_opt(a,"-h","--help")){ c->help = 1; }
        else if(is_opt(a,"-v",NULL)){ g_mt_verbose = 1; }
        else { fprintf(stderr, "unknown option: %s\n", a); return -1; }
        if(need) i++;
#undef NEED_VALUE
    }
    if(c->help) return 1;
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

static double cpu_pct(void){

    FILE *fp = fopen("/proc/self/stat", "r");
    if(!fp) return -1;
    char buf[512];
    if(!fgets(buf, sizeof buf, fp)){ fclose(fp); return -1; }
    fclose(fp);

    char *p = buf;
    for(int i = 0; i < 13 && p; i++){
        p = strchr(p, ' ');
        if(p) p++;
    }
    unsigned long ut = 0, st = 0;
    if(!p || sscanf(p, "%lu %lu", &ut, &st) != 2) return -1;
    long hz = 100;
    return (double)(ut + st) * 1000.0 / (double)hz;
}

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
    comp_args c;
    memset(&c, 0, sizeof c);
    c.n_predict = 128;
    { long nc = sysconf(_SC_NPROCESSORS_ONLN); c.threads = (nc > 0 && nc < 4) ? (int)nc : 4; }
    c.ctx       = 512;
    c.temp      = 0.8f;
    c.top_k     = 40;
    c.top_p     = 0.95f;
    c.kv_type   = MT_KV_F32;

    int pr = parse(argc, argv, &c);
    if(pr == 1){ usage(); return 0; }
    if(pr < 0) return 2;
    if(c.ctx < 8){
        fprintf(stderr, "error: --ctx must be >= 8 (got %d)\n", c.ctx);
        return 2;
    }
    if(c.dev) g_mt_dev = 1;

    double t_load0 = now_ms();
    mt_forward_deq_cache_clear();
    mt_gguf_file *f = mt_gguf_open(c.model, 0);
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
    mt_forward_prerepack(f);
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

    int n_layers = cfg.n_layers;
    int ctx      = c.ctx;
    if(ctx > cfg.n_pos && cfg.is_gpt2) ctx = cfg.n_pos;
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
    mt_forward_i8_prebuild(f, cfg.n_layers, cfg.n_embd, cfg.n_ff);
    double t_load1 = now_ms();

    mt_print_banner(f, &cfg, c.model, ctx, c.threads,
                    mt_kv_type_name(c.kv_type), t_load1 - t_load0);
    if(c.dev){
        fprintf(stderr, "  eps=%.6g kv_type=%s threads=%d  load=%.0fms\n",
                cfg.rms_eps, mt_kv_type_name(c.kv_type), c.threads, t_load1 - t_load0);
    }

    char *prompt = load_prompt(&c);
    if(!prompt){ return 1; }

    int cap_ids = (int)strlen(prompt) + 8;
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
    {
        int pf_batch = 64;
        if(pf_batch < 1) pf_batch = 1;
        if(pf_batch > 64) pf_batch = 64;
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
    }
    double t_pf1 = now_ms();

    if(c.dev) fprintf(stderr, "  prefill %d tok in %.0fms (%.2f tok/s)  pos=%d\n",
                      n_ids, t_pf1 - t_pf0, n_ids / ((t_pf1 - t_pf0) / 1000.0), pos);

    if(c.topk_logits > 0) dump_topk(logits, cfg.vocab_size, c.topk_logits, bpe);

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

    for(int i = 0; i < c.n_predict; i++){
        if(pos >= ctx - 1){
            fprintf(stderr, MTC_WARN "\nwarn: " MTC_RST "context full (%d)\n", ctx);
            break;
        }
        int next = mt_sample(logits, cfg.vocab_size, &s);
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

        if(logits) free(logits);
        logits = mt_forward_step(f, &cfg, kv, next, pos);
        if(!logits){
            fprintf(stderr, MTC_ERR "\nerror: " MTC_RST "forward failed at gen %d\n", i);
            break;
        }
        pos++;
    }
    double t_gen1 = now_ms();

    if(logits) free(logits);

    double sec = (t_gen1 - t_gen0) / 1000.0;
    double tps = (sec > 0 && n_gen > 0) ? n_gen / sec : 0;
    printf("\n");
    fflush(stdout);
    fprintf(stderr, MTC_OK "[gen]" MTC_RST " %d tok in %.2fs  %s%.2f tok/s%s  %s%.1f ms/tok%s  "
                    MTC_DIM "cpu %.0f%%" MTC_RST "\n",
            n_gen, sec,
            mt_tps_color(tps), tps, MTC_RST,
            mt_tps_color(tps), n_gen > 0 ? 1000.0 / tps : 0.0, MTC_RST,
            sec > 0 ? (cpu_pct() / (sec * 1000.0)) * 100.0 : 0.0);
    if(hit_stop) fprintf(stderr, MTC_INFO "[gen]" MTC_RST " stopped by --stop\n");
    free(genbuf);

    free(ids);
    free(prompt);
    mt_kv_free(kv);
    mt_bpe_free(bpe);
    mt_gguf_close(f);
    return 0;
}
