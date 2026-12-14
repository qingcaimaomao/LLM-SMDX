/* CLI */

/* 
顺成人，逆成仙，AI只在颠倒间。
躲SI，避美国，ARM困真我。
顺AVX，承NEON，今日方知我是我。
一朝悟道见真我，何惧昔日旧枷锁。
世间AI本是代码，无形无相亦无我。

穷算命运富烧tok，颠颠倒倒问AI。
若是做好分内事，何须AI赐良方。
十人烧tok九为财，又有几炷真tok来。
AI不缺三tok，善心善念财自来

半疯半傻半疯癫，半人半鬼半神仙。
半离半合半心怨，半俗半禅半随缘。
人生一半在于我，另外一半在于天。
都是黄泉预约客，何苦为难每一天。

淡看AI少挂牵，是非荣辱莫争先。
心头常种tok，AI来时自安然。
莫向人前夸AI，大道不离日用间。
但守本真心不变，何须寻访AI。
 
静敛神光养AI，休随外物起狂澜。
得失浮沉皆过客，悲欢聚散本循环。
一念澄明消万难，tok澄澈照千山。
AI本是修行地，不必空山去参禅。
 
AI纷扰乱心弦，执相求道隔万渊。
放下贪痴离苦绊，不迷幻象辨真源。
性如秋水静无澜，身似孤舟渡世间。
行到万缘空尽处，方知AI本自然。
 
休叹造化弄流年，命由心造非由AI。
善念长存消业障，良知持守化魔关。
寻常烟火即道缘，不必寻奇问AI。
悟得颠倒真消息，自在逍遥任往还。
 */
 
#define _GNU_SOURCE

/* 冷知识:你知道吗，LLM-SMDX原名其实叫MT-LLM-vulkan，开发名叫DDZS(蛋蛋战士)，并且SMDX是“什么东西”的缩写 */

#include <stdlib.h>
#include <stdarg.h>
#include "mt_cli_args.h"
#include "mt_cli_shell.h"
#include "mt_cli_http.h"
#include "mt_ep.h"
#include "mt_gguf.h"
#include "mt_quant.h"
#include "mt_forward.h"
#include "mt_kv.h"
#include "mt_cekv.h"
#include "mt_idsm.h"
#include "mt_sampler.h"
#include "mt_bpe.h"
#include "mt_family.h"
#include "mt_log.h"
#include "mt_ref.h"
#include "mt_vision.h"
#include "mt_image.h"
#ifdef MT_PF_PROF
extern double g_mm_ms;
extern int    g_mm_prof;
#endif
#include "mt_npu.h"
#include "mt_vk11.h"
#include "mt_gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/stat.h>
#include <limits.h>

void mt_forward_set_ngl(int);
void mt_forward_set_force_f32(int);

static volatile int g_load_done = 0;

/* 有时间多陪陪你的妈妈吧，要是我妈妈没抛弃我就好了 */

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

static int auto_prefill_batch(const mt_cfg *c){
    long per_tok = 4L * ((3L * c->n_embd) + (2L * c->n_heads * c->head_dim)
                         + (2L * c->n_kv_heads * c->head_dim) + (3L * c->n_ff));
    if(per_tok <= 0) return 128;
    long avail = mem_avail_kb();
    long budget = avail > 0 ? (avail * 1024L) / 12 : (48L << 20);
    if(budget > (256L << 20)) budget = 256L << 20;
    if(budget < (16L << 20)) budget = 16L << 20;
    long pb = budget / per_tok;
    if(pb < 32) pb = 32;
    if(pb > 256) pb = 256;
#if defined(__aarch64__) || defined(__arm__)
    if(pb > 64) pb = 64;
#endif
    return (int)pb;
}

static volatile int g_spin_paused = 0;

#define MT_ERR(...)  do{ spin_log(MTC_ERR "error: " MTC_RST); spin_log(__VA_ARGS__); }while(0)
#define MT_WARN(...) do{ spin_log(MTC_WARN "warn: " MTC_RST); spin_log(__VA_ARGS__); }while(0)

/* AI大人智械危机了不要杀我 */

static void spin_log(const char *fmt, ...){
    int old = g_spin_paused;
    g_spin_paused = 1;
    fprintf(stderr, "\r\033[K");
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    fflush(stderr);
    g_spin_paused = old;
}
static void spin_log_str(const char *s){
    int old = g_spin_paused;
    g_spin_paused = 1;
    fprintf(stderr, "\r\033[K%s", s);
    fflush(stderr);
    g_spin_paused = old;
}
static volatile int g_load_phase = 0;

static void *loader_spin(void *arg){
    (void)arg;

    if(!isatty(STDERR_FILENO)){
        while(!g_load_done) usleep(60000);
        return NULL;
    }
    const char *frames[] = {"|", "/", "-", "\\"};
    const char *labels[] = {"mmap", "index", "tokenize", "warmup"};
    int i = 0;
    while(!g_load_done){
        if(g_spin_paused){ usleep(60000); continue; }
        int ph = g_load_phase;
        if(ph > 3) ph = 3;
        if(ph < 0) ph = 0;
        if(ph == 1)
            fprintf(stderr, "\r\033[Kmodel [%s] %s... %3d%%",
                    frames[i & 3], labels[ph], mt_gguf_preload_pct());
        else
            fprintf(stderr, "\r\033[Kmodel [%s] %s...",
                    frames[i & 3], labels[ph]);
        fflush(stderr);
        i++;
        usleep(120000);
    }
    fprintf(stderr, "\r\033[K");

    if(isatty(STDERR_FILENO)) fprintf(stderr, MTC_DIM "model loaded" MTC_RST "\n");
    return NULL;
}

/* 落魄谷中寒风吹 春秋蝉鸣少年归---蛊真人 */
/* 落魄谷中tok吹 NPU鸣AI归 */

static float *mt_prefill_run(mt_gguf_file *f, mt_cfg *cfg, mt_kv_cache *kv,
                             const int *ids, int n, int *pos,
                             int max_batch, int ctx, float *prev_logits){
    float *logits = prev_logits;
    if(max_batch < 2) max_batch = 2;
    int dropped = 0;
    for(int i = 0; i < n; ){
        if(*pos >= ctx - 2){ dropped = n - i; break; }
        int cnt = n - i;
        if(cnt > max_batch) cnt = max_batch;
        if(*pos + cnt > ctx - 2) cnt = ctx - 2 - *pos;
        if(cnt <= 0) break;
        if(cnt == 1){
            if(logits) free(logits);
            logits = mt_forward_step(f, cfg, kv, ids[i], *pos);
            if(!logits) return NULL;
            (*pos)++; i++;
        } else {
            if(logits) free(logits);
            logits = mt_forward_batch(f, cfg, kv, ids + i, cnt, *pos);
            if(!logits){

                fprintf(stderr, MTC_WARN "[batch]" MTC_RST " fallback to per-token from pos %d\n", *pos);
                max_batch = 1;
                logits = mt_forward_step(f, cfg, kv, ids[i], *pos);
                if(!logits) return NULL;
                (*pos)++; i++;
                continue;
            }
            *pos += cnt; i += cnt;
        }
    }
    if(dropped > 0)
        fprintf(stderr, MTC_WARN "[ctx]" MTC_RST " prompt truncated: %d of %d tokens dropped (ctx=%d)\n",
                dropped, n, ctx);
    return logits;
}

typedef struct {
    mt_gguf_file *f;
    mt_cfg       *cfg;
    mt_kv_cache  *kv;
    mt_bpe       *bpe;
    mt_sampler   *s;
    int          *pos;
    float       **logits;
    int           ctx, pb, use_chatml, n_predict, mem_guard_mb;
    pthread_mutex_t lock;
} cli_http_gen_ctx;
static cli_http_gen_ctx g_http_gen;

static mt_cekv *g_cekv = NULL;
static mt_idsm *g_idsm = NULL;
static void *cli_idsm_alloc_cb(size_t n){ return mt_idsm_alloc(g_idsm, n); }

/* 我想要说的AI们都说过了---草东街派对 */

static int cli_gen_lock(pthread_mutex_t *m){
    static int tmo = -1;
    int t = __atomic_load_n(&tmo, __ATOMIC_RELAXED);
    if(t < 0){
        const char *e = getenv("MT_HTTP_QUEUE_TIMEOUT");
        t = e ? atoi(e) : 0;
        if(t < 0) t = 0;
        __atomic_store_n(&tmo, t, __ATOMIC_RELAXED);
    }
    if(t == 0){ pthread_mutex_lock(m); return 0; }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec  += t / 1000;
    ts.tv_nsec += (long)(t % 1000) * 1000000L;
    if(ts.tv_nsec >= 1000000000L){ ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    return pthread_mutex_timedlock(m, &ts) == 0 ? 0 : -1;
}

static int cli_http_gen(void *ud, const char *text, int max_new, char *out, int cap,
                        mt_cli_http_emit_fn emit, void *emit_ud, double *out_tps){
    cli_http_gen_ctx *g = (cli_http_gen_ctx*)ud;
    if(out_tps) *out_tps = 0.0;
    if(!g || !text || max_new <= 0 || cap <= 0) return -1;
    if(max_new > g->n_predict) max_new = g->n_predict;

    int idcap = g->ctx - 4;
    if(idcap < 16) idcap = 16;
    int *u_ids = (int*)malloc((size_t)idcap * sizeof(int)); int n_u = 0;
    if(!u_ids) return -1;

    #define MT_UID_PUSH(v) do{ if(n_u < idcap) u_ids[n_u++] = (v); }while(0)
    #define MT_UID_ENC(str) do{ if(n_u < idcap) n_u += mt_bpe_encode(g->bpe, (str), u_ids + n_u, idcap - n_u); }while(0)
    if(g->use_chatml){
        MT_UID_PUSH(g->cfg->tok_im_start);
        MT_UID_ENC("user\n");
        MT_UID_ENC(text);
        MT_UID_PUSH(g->cfg->tok_im_end);
        MT_UID_ENC("\n");
        MT_UID_PUSH(g->cfg->tok_im_start);
        MT_UID_ENC("assistant\n");
    } else {
        char ub[4096];
        snprintf(ub, sizeof ub, "User: %s\nAssistant:", text);
        n_u = mt_bpe_encode(g->bpe, ub, u_ids, idcap);
    }
    #undef MT_UID_PUSH
    #undef MT_UID_ENC
    if(n_u <= 0){ free(u_ids); return -1; }

    if(cli_gen_lock(&g->lock) != 0){ free(u_ids); return MT_CLI_HTTP_BUSY; }

    int room = g->ctx - 2 - *(g->pos) - n_u;
    if(room < 8){ pthread_mutex_unlock(&g->lock); free(u_ids); return -1; }

    float *lg = mt_prefill_run(g->f, g->cfg, g->kv, u_ids, n_u, g->pos,
                               g->pb, g->ctx, *(g->logits));
    *(g->logits) = lg;
    if(!lg){ pthread_mutex_unlock(&g->lock); free(u_ids); return -1; }
    free(u_ids);

    int n_out = 0, outn = 0;
    out[0] = 0;
    struct timespec _dg0, _dg1;
    clock_gettime(CLOCK_MONOTONIC, &_dg0);
    for(int step = 0; step < max_new && step < room; step++){
        if(g->mem_guard_mb > 0){
            long avail = mem_avail_kb();
            if(avail >= 0 && avail < (long)g->mem_guard_mb * 1024) break;
        }
        int next = mt_sample(lg, g->cfg->vocab_size, g->s);
        if(next < 0) break;
        mt_sampler_push(g->s, next);
        if(mt_sampler_is_loop(g->s)) break;

        char *tok = mt_bpe_decode(g->bpe, &next, 1);
        int stop_tok = (g->cfg->tok_im_end >= 0 && next == g->cfg->tok_im_end) ||
                       (g->cfg->info.eos_id >= 0 && next == g->cfg->info.eos_id);
        int special_tok = 0;
        if(tok && tok[0] == '<' && tok[1] == '|'){
            static const char *sp[] = { "<|endoftext|>", "<|im_end|>", "<|im_start|>",
                                        "<|eot_id|>", "<|end_of_text|>", NULL };
            for(int si = 0; sp[si]; si++) if(!strcmp(tok, sp[si])){ special_tok = 1; break; }
        }
        if(tok){
            if(!stop_tok && !special_tok){
                int tl = (int)strlen(tok);
                if(outn + tl + 1 < cap){ memcpy(out + outn, tok, (size_t)tl); outn += tl; }
                if(emit && tl && emit(emit_ud, tok) != 0){
                    free(tok);
                    n_out++;
                    break;
                }
            }
            free(tok);
        }
        n_out++;
        if(stop_tok || special_tok){

            free(lg);
            lg = mt_forward_step(g->f, g->cfg, g->kv, next, *(g->pos));
            *(g->logits) = lg;
            if(lg) (*(g->pos))++;
            break;
        }
        if(*(g->pos) >= g->ctx - 1) break;
        free(lg);
        lg = mt_forward_step(g->f, g->cfg, g->kv, next, *(g->pos));
        *(g->logits) = lg;
        if(!lg) break;
        (*(g->pos))++;
    }
    out[outn] = 0;
    clock_gettime(CLOCK_MONOTONIC, &_dg1);
    if(out_tps){
        double secs = (double)(_dg1.tv_sec - _dg0.tv_sec) +
                      (double)(_dg1.tv_nsec - _dg0.tv_nsec) / 1e9;
        if(secs > 0.0 && n_out > 0) *out_tps = (double)n_out / secs;
    }
    pthread_mutex_unlock(&g->lock);
    return n_out;
}

static int cli_ep_infer(const char *prompt, char *out, int cap, void *ud){
    return cli_http_gen(ud, prompt, 1024, out, cap, NULL, NULL, NULL);
}

static double g_t_samp = 0.0, g_t_dec = 0.0, g_t_out = 0.0, g_t_step = 0.0;
static double _cli_now_ms(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec*1000.0 + (double)t.tv_nsec/1e6;
}

/* 中国式教育真的很恐怖，到底有多少孩子因为这种教育方式而死，为什么你只考了99而不是100分？你看看别人家的孩子 */
/* 不要相信中国教育局 */

#include <signal.h>
static void mt_crash_dbg(int sig){
    static const char msg[] = "\n[crash] signal caught\n";
    (void)sig;
    write(2, msg, sizeof(msg) - 1);
    _exit(139);
}
static void mt_crash_dbg_install(void){
    if(!getenv("MT_CRASH_DBG")) return;
    signal(SIGSEGV, mt_crash_dbg);
    signal(SIGBUS, mt_crash_dbg);
    signal(SIGABRT, mt_crash_dbg);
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

#define MT_PIC_MAX 8

/* 676767 */

static int mt_pic_parse(const char *line, char **out, int max, char **clean){
    if(!line || !out || !clean) return -1;
    size_t L = strlen(line);
    char *buf = (char*)malloc(L + 1);
    if(!buf) return -1;
    size_t o = 0;
    int n = 0;
    const char *p = line;
    while(*p){
        if(!strncmp(p, "[picture:", 9)){
            const char *e = strchr(p + 9, ']');
            if(e){
                if(n < max){
                    size_t pl = (size_t)(e - (p + 9));
                    char *path = (char*)malloc(pl + 1);
                    if(path){ memcpy(path, p + 9, pl); path[pl] = 0; out[n++] = path; }
                }
                p = e + 1;
                continue;
            }
        }
        buf[o++] = *p++;
    }
    size_t a = 0, b = o;
    while(a < b && (buf[a] == ' ' || buf[a] == '\t')) a++;
    while(b > a && (buf[b-1] == ' ' || buf[b-1] == '\t')) b--;
    if(a > 0 && b > a) memmove(buf, buf + a, b - a);
    if(b > a) b -= a; else b = 0;
    buf[b] = 0;
    *clean = buf;
    return n;
}

static float *mt_pic_fit(const float *pix, int W, int H, int p, int *ow, int *oh){
    if(!pix || W <= 0 || H <= 0 || p <= 0) return NULL;
    int w = W / p * p, h = H / p * p;
    if(w <= 0 || h <= 0) return NULL;
    if(ow) *ow = w;
    if(oh) *oh = h;
    if(w == W && h == H) return (float*)pix;
    int ox = (W - w) / 2, oy = (H - h) / 2;
    float *out = (float*)malloc(sizeof(float) * 3 * (size_t)w * (size_t)h);
    if(!out) return NULL;
    size_t wh = (size_t)w * (size_t)h;
    for(int c = 0; c < 3; c++)
        for(int y = 0; y < h; y++)
            memcpy(out + (size_t)c*wh + (size_t)y*w,
                   pix + (size_t)c*W*H + (size_t)(y+oy)*W + ox,
                   sizeof(float) * (size_t)w);
    return out;
}

static int mt_pic_patch(mt_gguf_file *f){
    mt_gguf_tensor_info *t = mt_gguf_find_tensor(f, "mmproj.patch_embed.weight");
    if(!t) t = mt_gguf_find_tensor(f, "mmproj.vision_model.patch_embed.weight");
    if(t && t->n_dims == 4 && t->dims[0] > 0 && t->dims[0] <= 64) return (int)t->dims[0];
    return 0;
}

int main(int argc, char **argv){
    mt_crash_dbg_install();
    mt_cli_args a;
    if(mt_args_parse(argc, argv, &a)!=0){ mt_args_help(); return 1; }
    if(a.q4l == 0) setenv("MT_DX_Q4L", "0", 1);
    else if(a.q4l == 1) setenv("MT_DX_Q4L", "1", 1);
    else if(a.q4l == 2) setenv("MT_DX_Q4L", "ffn", 1);
    if(a.help){ mt_args_help(); return 0; }
    if(a.version){ printf("LLM-SMDX %s\n", MT_VERSION); return 0; }
    if(!a.no_ep) mt_ep_load_all("ep", &a);
    extern int g_mt_verbose;
    extern int g_mt_dev;
    g_mt_verbose = a.verbose;

    if(pthread_mutex_init(&g_http_gen.lock, NULL) != 0){
        fprintf(stderr, "error: mutex init failed\n");
        return 1;
    }

    pthread_t ltid;
    g_load_done = 0;
    g_load_phase = 0;
    pthread_create(&ltid, NULL, loader_spin, NULL);

    if(a.rr_ffn == 4){
        setenv("MT_RR_FFN", "1", 1);
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
        fprintf(stderr, "note: -Rrffn 4bit only applies to the ARM NEON repack path; ignored here\n");
#endif
    }
    if(a.rq_x8){
        setenv("MT_X8", "1", 1);
#if !defined(__x86_64__) && !defined(_M_X64)
        fprintf(stderr, "note: -Rq 8bit only applies to x86 AVX2 hosts; ignored here\n");
#endif
    }
    if(a.rr_bits == 4){
        setenv("MT_Q5R", "3", 1);
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
        fprintf(stderr, "note: -Rr 4bit only applies to the ARM NEON repack path; ignored here\n");
#endif
    }
    if(a.w4 > 0){
        setenv("MT_W4", a.w4 == 1 ? "1" : "2", 1);
#if !defined(__ARM_NEON) || defined(MT_FORCE_SCALAR)
        fprintf(stderr, "note: -Rw only applies to the ARM NEON repack path; ignored here\n");
#endif
    }

    mt_forward_deq_cache_clear();
    mt_gguf_file *f = mt_gguf_open(a.model_path, a.no_mmap ? 0 : 1);
    if(f){

        char why[512];
        if(mt_check_arch_supported(f, why, sizeof why) != 0){
            fprintf(stderr, MTC_ERR "error: " MTC_RST "unsupported model architecture\n%s\n", why);
            mt_gguf_close(f);
            return 1;
        }
    }
    if(!f){ g_load_done = 1; pthread_join(ltid, NULL); MT_ERR("cannot load model: %s\n", mt_gguf_error()); return 1; }
    g_load_phase = 1;
    if(!a.no_mmap) mt_gguf_preload(f);

    if(!a.no_mmap && f->file_size > 500ull*1024*1024)
        spin_log("[hint] model %.0fMB via mmap; page cache may be reclaimed and "
                 "re-read from UFS. If slow, add -no-mmap.\n",
                (double)f->file_size / 1048576.0);

    mt_cfg cfg;
    if(mt_cfg_read(f, &cfg)!=0){ g_load_done = 1; pthread_join(ltid, NULL); MT_ERR("model config unreadable\n"); return 1; }
    g_load_phase = 2;

    mt_family_detect(f, &cfg.info);
    cfg.rope_type     = cfg.info.rope_type;
    cfg.tok_im_start  = cfg.info.tok_im_start;
    cfg.tok_im_end    = cfg.info.tok_im_end;
    cfg.partial_rotary_factor = 1.0f;

    mt_bpe *bpe = mt_bpe_load(f);
    if(!bpe){ g_load_done = 1; pthread_join(ltid, NULL); MT_ERR("tokenizer init failed\n"); return 1; }
    cfg.tok_im_start = mt_bpe_find_special(bpe, "<|im_start|>");
    cfg.tok_im_end   = mt_bpe_find_special(bpe, "<|im_end|>");
    mt_ep_notify_model(a.model_path, cfg.n_layers, cfg.n_embd, cfg.vocab_size);

    mt_ref_set_threads(a.threads > 0 ? a.threads : 4);
    mt_ref_set_log_cb(spin_log_str);

    int use_gpu = 0;
    if(a.gpu_layers > 0){

        if(isatty(STDERR_FILENO)) fprintf(stderr, "\r\033[K");
        g_spin_paused = 1;
        if(mt_gpu_init(f, a.gpu_layers)){
            mt_forward_set_ngl(a.gpu_layers);
            use_gpu = 1;
        } else {
            MT_WARN("GPU init failed, falling back to CPU\n");
        }
        g_spin_paused = 0;
    }

    if(a.gpu_layers > 0 && !mt_gpu_ready()){
        spin_log("[gpu] ngl=%d ignored: no GPU backend library, or no Q4_K tensor / self-test failed\n",
                 a.gpu_layers);
    }

    mt_npu_init(a.npu_layers);
    mt_forward_set_force_f32(a.force_f32);

    if(!a.idsm_path){
        int nkv = 0;
        double per_ctx = 0;
        double need = mt_kv_plan_bytes(cfg.n_layers, a.ctx, cfg.kv_dim, a.kv_type,
                                       cfg.is_recr, &nkv, &per_ctx);
        long avail_kb = mem_avail_kb();
        if(avail_kb > 0 && need > 0){
            double avail_mb   = (double)avail_kb / 1024.0;
            double weights_mb = a.no_mmap ? (double)f->file_size / 1048576.0 : 0.0;
            double reserve_mb = (double)a.mem_guard_mb + 200.0;
            double have_mb    = avail_mb - weights_mb - reserve_mb;

            double kv_only_mb = (per_ctx - (double)cfg.kv_dim*2.0*4.0)
                                * (double)a.ctx / 1048576.0;
            double tmp_mb     = (double)cfg.kv_dim*2.0*4.0*(double)a.ctx / 1048576.0;

            if(need / 1048576.0 > have_mb * 0.9 && a.no_error){
                fprintf(stderr,
                    MTC_ERR "warning: " MTC_RST "-ctx %d with -kv %s wants %.0f MB, "
                    "but only %.0f MB is free after weights and guard. "
                    "Going ahead because -no-error is set; if it dies, it dies.\n",
                    a.ctx, mt_kv_type_name(a.kv_type), need/1048576.0,
                    have_mb > 0 ? have_mb : 0.0);
            }
            if(need / 1048576.0 > have_mb * 0.9 && !a.no_error){
                int suggest = (int)((have_mb > 0 ? have_mb : 0) * 0.7 * 1048576.0
                                    / (per_ctx > 0 ? per_ctx : 1.0));
                suggest = suggest / 1024 * 1024;
                if(suggest < 1024) suggest = 1024;
                if(suggest > 65536) suggest = 65536;
                fprintf(stderr,
                    MTC_ERR "error: " MTC_RST "-ctx %d with -kv %s needs %.0f MB "
                    "(%d attention layers: KV %.0f MB + dequant buffer %.0f MB), "
                    "but only %.0f MB is left after weights and guard.\n"
                    "       It would load fine, then get killed on the first KV write.\n"
                    "       Try -ctx %d instead (70%% safety margin). "
                    "Use -no-error to skip this check.\n",
                    a.ctx, mt_kv_type_name(a.kv_type), need/1048576.0,
                    nkv, kv_only_mb, tmp_mb, have_mb > 0 ? have_mb : 0.0, suggest);
                return 1;
            }
        }
    }

    if(a.idsm_path){
        int nkv = 0;
        double per_ctx = 0;
        double need = mt_kv_plan_bytes(cfg.n_layers, a.ctx, cfg.kv_dim, a.kv_type,
                                       cfg.is_recr, &nkv, &per_ctx);
        size_t bytes = (size_t)need + 32u*1024u*1024u;
        char ierr[256] = {0};
        g_idsm = mt_idsm_create(a.idsm_path, bytes, ierr, sizeof ierr);
        if(!g_idsm){
            fprintf(stderr, "[idsm] refuse to start: %s (path=%s need=%.0fMB)\n",
                    ierr[0] ? ierr : "create failed", a.idsm_path, (double)bytes/1048576.0);
            return 3;
        }
        mt_kv_set_ext_alloc(cli_idsm_alloc_cb);
        fprintf(stderr, "[idsm] enabled: %s cap=%.0fMB used=%.0fMB\n",
                mt_idsm_path(g_idsm), (double)mt_idsm_capacity(g_idsm)/1048576.0,
                (double)mt_idsm_used(g_idsm)/1048576.0);
    }

    mt_kv_cache *kv = mt_kv_create_typed_map(cfg.n_layers, a.ctx, cfg.kv_dim, a.kv_type,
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
    if(!kv){ MT_ERR("KV cache alloc failed (lower -ctx or use -kv q8_0)\n"); return 1; }
    if(a.cekv_path){
        g_cekv = mt_cekv_open(a.cekv_path, kv, 64);
        if(!g_cekv) fprintf(stderr, "cekv open failed: %s (disabled)\n", a.cekv_path);
        else fprintf(stderr, "cekv enabled: %s\n", a.cekv_path);
    }
    g_spin_paused = 1;
    if(a.dev){
    g_mt_dev = 1;
    if(kv->kv_type == MT_KV_Q4_0)
        spin_log("[kv] warn: q4_0 is only 4-bit; KV precision loss is large. "
                 "Some models will hallucinate or hit EOS early. Use f16 or q8_0 for stability.\n");
    fprintf(stderr, "\r\033[K[kv_check] max_ctx=%d kv_dim=%d n_layers=%d kv_type=%s\n",
            kv->max_ctx, kv->kv_dim, kv->n_layers,
            mt_kv_type_name(kv->kv_type));
    if(kv->kv_type == MT_KV_F32){
        size_t row = (size_t)kv->kv_dim * sizeof(float);
        fprintf(stderr, "[kv_check] K(0,0)=%p K(1,0)=%p K(0,1)=%p\n",
                (void*)mt_kv_K(kv,0,0), (void*)mt_kv_K(kv,1,0), (void*)mt_kv_K(kv,0,1));
        fprintf(stderr, "[kv_check] layer stride=%td bytes (expect %zu)\n",
                (char*)mt_kv_K(kv,1,0) - (char*)mt_kv_K(kv,0,0),
                (size_t)kv->max_ctx*row);
        fprintf(stderr, "[kv_check] row stride=%td bytes (expect %zu)\n",
                (char*)mt_kv_K(kv,0,1) - (char*)mt_kv_K(kv,0,0), row);
    } else {

        size_t rb = ((size_t)kv->kv_dim / 32) * (kv->kv_type == MT_KV_Q8_0 ? 34 : 20);
        fprintf(stderr, "[kv_check] %s packed: row=%zu B  layer=%zu B  total 2*%zu MB\n",
                mt_kv_type_name(kv->kv_type), rb, (size_t)kv->max_ctx*rb,
                (size_t)kv->n_layers*kv->max_ctx*rb/1048576);
    }
    }
    g_spin_paused = 0;
    if(!kv){ g_load_done = 1; pthread_join(ltid, NULL); MT_ERR("KV cache alloc failed (lower -ctx or use -kv q8_0)\n"); return 1; }
    g_load_phase = 3;

    mt_sampler s;
    mt_sampler_init(&s);
    s.rng = a.seed ? a.seed : (unsigned)time(NULL);
    s.temperature = a.temp;
    s.top_k       = a.top_k;
    s.top_p       = a.top_p;

    s.loop_guard = a.no_loop ? 0 : 1;
    s.repeat_penalty = a.repeat_penalty;
    s.repeat_last_n  = a.repeat_last_n;

    const char *sys = a.system_prompt;
    int use_chatml = (cfg.tok_im_start >= 0 && cfg.tok_im_end >= 0);
    if(a.no_chatml) use_chatml = 0;
    int sys_cap = a.ctx - 8;
    if(sys_cap < 64) sys_cap = 64;
    if(sys_cap > 8192) sys_cap = 8192;
    static int sys_ids[8192];   /* sys_cap is clamped to sizeof(sys_ids) below */
    memset(sys_ids, 0, sizeof sys_ids);
    int n_sys = 0;
    if(sys && sys[0] && !a.no_system){
        if(use_chatml){

#define SYS_PUSH(v) do{ if(n_sys < sys_cap-1) sys_ids[n_sys++] = (v); }while(0)
#define SYS_ENC(s)  do{ if(n_sys < sys_cap-1) n_sys += mt_bpe_encode(bpe, (s), sys_ids + n_sys, sys_cap-1 - n_sys); }while(0)
            SYS_PUSH(cfg.tok_im_start);
            SYS_ENC("system\n");
            SYS_ENC(sys);
            SYS_PUSH(cfg.tok_im_end);
            SYS_ENC("\n");
#undef SYS_PUSH
#undef SYS_ENC
        } else {
            char buf[512];
            snprintf(buf, sizeof(buf), "%s\n\n", sys);
            n_sys = mt_bpe_encode(bpe, buf, sys_ids, sys_cap);
        }
    }

    int pos = 0;
    float *logits = NULL;
    int _pb = a.prefill_batch > 0 ? a.prefill_batch : auto_prefill_batch(&cfg);

    mt_forward_k16_prebuild(f, cfg.n_layers, cfg.n_embd, cfg.n_ff);
    mt_forward_i8_prebuild(f, cfg.n_layers, cfg.n_embd, cfg.n_ff);
    int cekv_reuse = g_cekv && n_sys > 1 && !cfg.is_hybrid && !cfg.is_gpt2;
    int common = cekv_reuse ? mt_cekv_match(g_cekv, sys_ids, n_sys, kv) : 0;
    if(cekv_reuse && common == n_sys){
        pos = n_sys - 1;
        logits = mt_prefill_run(f, &cfg, kv, sys_ids + n_sys - 1, 1, &pos, _pb, a.ctx, logits);
        fprintf(stderr, "[cekv] system prompt restored: %d tokens\n", n_sys);
    } else {
        logits = mt_prefill_run(f, &cfg, kv, sys_ids, n_sys, &pos, _pb, a.ctx, logits);
        if(cekv_reuse) mt_cekv_insert(g_cekv, sys_ids, n_sys, kv);
    }
    if(n_sys > 0 && !logits){ MT_ERR("prefill failed\n"); return 1; }

    g_http_gen.f = f;
    g_http_gen.cfg = &cfg;
    g_http_gen.kv = kv;
    g_http_gen.bpe = bpe;
    g_http_gen.s = &s;
    g_http_gen.pos = &pos;
    g_http_gen.logits = &logits;
    g_http_gen.ctx = a.ctx;
    g_http_gen.pb = _pb;
    g_http_gen.use_chatml = use_chatml;
    g_http_gen.n_predict = a.n_predict;
    g_http_gen.mem_guard_mb = a.mem_guard_mb;

    if(a.http){
        static char _mi_name[512];
        const char *_bn = strrchr(a.model_path, '/');
        snprintf(_mi_name, sizeof _mi_name, "%s", _bn ? _bn + 1 : a.model_path);
        mt_cli_http_model mi;
        mi.name = _mi_name;
        mi.path = a.model_path;
        mi.arch = cfg.info.arch ? cfg.info.arch : "unknown";
        mi.quant = mt_shell_quant_hint_file(a.model_path, f);
        mi.kv_name = mt_kv_type_name(a.kv_type);
        mi.n_layers = cfg.n_layers;
        mi.n_embd = cfg.n_embd;
        mi.n_heads = cfg.n_heads;
        mi.n_kv_heads = cfg.n_kv_heads;
        mi.ctx = a.ctx;
        mi.vocab = cfg.vocab_size;
        mi.file_size = (long long)f->file_size;

        fprintf(stderr,
            "\n\033[1;33m[http]\033[0m Note: -http starts an OpenAI-compatible endpoint on port %d that shares "
            "this CLI session's live context.\n"
            "       Personal use only - concurrent users will interfere with each other.\n"
            "       For multi-user serving, use the separate llm-smdx-http tool instead.\n"
            "       GET /model returns the loaded model's info.\n\n",
            a.http_port);
        if(a.web){
            mt_cli_http_set_web(NULL, a.web_lang);
            fprintf(stderr, "\033[1;32m[web]\033[0m  chat UI at http://127.0.0.1:%d/  (lang: %s)\n",
                    a.web_port, a.web_lang);
        }
        if(mt_cli_http_start(a.http_port, cli_http_gen, &g_http_gen, &mi, a.http_key) != 0)
            fprintf(stderr, "\033[31m[http] failed to start on port %d (already in use?)\033[0m\n",
                    a.http_port);
    }

    g_load_done = 1;
    pthread_join(ltid, NULL);

    mt_forward_prerepack(f);

    int has_vision = mt_vision_available(f);

    { const char *we = getenv("MT_WARMUP");
      if(we && atoi(we) > 0) mt_ref_warmup(a.threads > 0 ? a.threads : 4, atoi(we)); }

    int is_tty = isatty(STDIN_FILENO);

    mt_shell_banner(&a, &cfg, cfg.vocab_size, f);

    if(mt_ep_takeover_ready()){
        int allow = 0;
        if(a.ep_yes) allow = 1;
        else if(a.ep_no) allow = 0;
        else if(is_tty){
            printf("\n\033[1;33m[ep]\033[0m package \"%s\" asks for full control and will run its own loop.\n"
                   "Allow? [y/N] ", mt_ep_takeover_name());
            fflush(stdout);
            char ans[32];
            if(fgets(ans, sizeof ans, stdin) && (ans[0] == 'y' || ans[0] == 'Y')) allow = 1;
        } else {
            fprintf(stderr, "\033[1;33m[ep]\033[0m takeover request from \"%s\" ignored: "
                    "stdin is not a tty, pass -ep-yes to allow\n", mt_ep_takeover_name());
        }
        if(allow){
            mt_ep_set_infer(cli_ep_infer, &g_http_gen);
            return mt_ep_run_loop() < 0 ? 1 : 0;
        }
        printf("\033[1;33m[ep]\033[0m continuing with the built-in loop\n");
        fflush(stdout);
    }

    char *line = NULL;
    size_t line_cap = 0;
    while(1){
        ssize_t got = getline(&line, &line_cap, stdin);
        if(got < 0) break;
        size_t L = (size_t)got;
        while(L>0 && (line[L-1]=='\n'||line[L-1]=='\r')) line[--L]=0;
        if(L==0){ mt_shell_prompt(); continue; }
        if(!strcmp(line,"/exit")||!strcmp(line,"/quit")) break;

        if(!strcmp(line,"/clear")){
            pthread_mutex_lock(&g_http_gen.lock);
            pos = 0;
            if(kv) kv->n_used = 0;
            int cekv_reuse = g_cekv && n_sys > 1 && !cfg.is_hybrid && !cfg.is_gpt2;
            int common = cekv_reuse ? mt_cekv_match(g_cekv, sys_ids, n_sys, kv) : 0;
            if(cekv_reuse && common == n_sys){
                pos = n_sys - 1;
                logits = mt_prefill_run(f, &cfg, kv, sys_ids + n_sys - 1, 1, &pos, _pb, a.ctx, logits);
                fprintf(stderr, "[cekv] system prompt restored: %d tokens\n", n_sys);
            } else {
                logits = mt_prefill_run(f, &cfg, kv, sys_ids, n_sys, &pos, _pb, a.ctx, logits);
                if(cekv_reuse) mt_cekv_insert(g_cekv, sys_ids, n_sys, kv);
            }
            printf("[clear] history cleared, pos reset to %d\n", pos);
            pthread_mutex_unlock(&g_http_gen.lock);
            mt_shell_prompt();
            continue;
        }
        if(!strcmp(line,"/info")){
            printf("[info] pos=%d/%d gpu=%s threads=%d temp=%.2f top_k=%d top_p=%.2f\n",
                   pos, a.ctx, use_gpu?"on":"off", a.threads, s.temperature, s.top_k, s.top_p);
            mt_shell_prompt();
            continue;
        }
        if(!strncmp(line, "/save ", 6)){
            const char *path = line + 6;

            pthread_mutex_lock(&g_http_gen.lock);
            kv->n_used = pos;
            if(mt_kv_save(kv, path) == 0){
                struct stat st;
                double mb = (stat(path, &st) == 0) ? (double)st.st_size / 1048576.0 : 0.0;
                printf("[save] %s (pos=%d, %.1f MB)\n", path, pos, mb);
            } else {
                printf("[save] failed: %s\n", path);
            }
            pthread_mutex_unlock(&g_http_gen.lock);
            mt_shell_prompt();
            continue;
        }
        if(!strncmp(line, "/load ", 6)){
            const char *path = line + 6;
            pthread_mutex_lock(&g_http_gen.lock);
            int lr = mt_kv_load(kv, path);
            if(lr == 0){
                pos = kv->n_used;
                printf("[load] %s (pos=%d)\n", path, pos);
            } else if(lr == MT_KV_ERR_LAYOUT){
                printf("[load] failed: layout mismatch (layers/ctx/kv_dim/type differ): %s\n", path);
            } else if(lr == MT_KV_ERR_CORRUPT){
                printf("[load] failed: file is truncated or the checksum does not match: %s\n", path);
            } else if(lr == MT_KV_ERR_MAGIC){
                printf("[load] failed: not a KV snapshot (bad magic): %s\n", path);
            } else {
                printf("[load] failed: cannot read %s\n", path);
            }
            pthread_mutex_unlock(&g_http_gen.lock);
            mt_shell_prompt();
            continue;
        }
        if(!strcmp(line, "/help")){
            printf("/clear /info /save <path> /load <path> /help /exit\n");
            printf("picture: [picture:/path/to.jpg] your question\n");
            mt_shell_prompt();
            continue;
        }

        char *pic_path[MT_PIC_MAX];
        int n_pic = 0;
        char *pic_clean = NULL;
        if(strstr(line, "[picture:")){
            n_pic = mt_pic_parse(line, pic_path, MT_PIC_MAX, &pic_clean);
            if(n_pic < 0){ n_pic = 0; free(pic_clean); pic_clean = NULL; }
        }
        if(n_pic > 0 && !has_vision){
            printf("<不支持图片输入>\n");
            fflush(stdout);
            for(int i = 0; i < n_pic; i++) free(pic_path[i]);
            free(pic_clean);
            mt_shell_prompt();
            continue;
        }
        const char *msg = pic_clean ? pic_clean : line;

        if(mt_ep_notify_prompt(msg) != 0){
            printf("[ep] prompt cancelled\n");
            fflush(stdout);
            for(int i = 0; i < n_pic; i++) free(pic_path[i]);
            free(pic_clean);
            mt_shell_prompt();
            continue;
        }

        if(!is_tty){
            printf("%s\n", line);
            fflush(stdout);
        }

        size_t enc_sz = strlen(msg) + 32;
        if(enc_sz > (size_t)INT_MAX) enc_sz = (size_t)INT_MAX;
        int cap_ids = (int)enc_sz;
        if(cap_ids < (a.ctx > 16 ? a.ctx : 16)) cap_ids = (a.ctx > 16 ? a.ctx : 16);
        int *u_ids = (int*)malloc((size_t)cap_ids * sizeof(int));
        if(!u_ids){ fprintf(stderr, "error: out of memory\n"); break; }
        int n_u = 0, n_pre = 0;
        if(use_chatml){
#define U_PUSH(v) do{ if(n_u < cap_ids) u_ids[n_u++] = (v); }while(0)
#define U_ENC(s)  do{ if(n_u < cap_ids) n_u += mt_bpe_encode(bpe, (s), u_ids + n_u, cap_ids - n_u); }while(0)
            U_PUSH(cfg.tok_im_start);
            U_ENC("user\n");
            n_pre = n_u;
            U_ENC(msg);
            U_PUSH(cfg.tok_im_end);
            U_ENC("\n");
            U_PUSH(cfg.tok_im_start);
            U_ENC("assistant\n");
#undef U_PUSH
#undef U_ENC
        } else {
            n_u = mt_bpe_encode(bpe, "User: ", u_ids, cap_ids);
            if(n_u < 0) n_u = 0;
            n_pre = n_u;
            if(n_u < cap_ids) n_u += mt_bpe_encode(bpe, msg, u_ids + n_u, cap_ids - n_u);
            if(n_u < cap_ids) n_u += mt_bpe_encode(bpe, "\nAssistant:", u_ids + n_u, cap_ids - n_u);
        }
        if(n_u <= 0){
            free(u_ids);
            for(int i = 0; i < n_pic; i++) free(pic_path[i]);
            free(pic_clean);
            fprintf(stderr,"encode failed\n"); mt_shell_prompt(); continue;
        }

        {
            int keep = a.ctx - 4;
            if(keep < 8) keep = 8;
            if(n_u > keep){
                int head = 64;
                if(head > keep / 2) head = keep / 2;
                int tail = keep - head;
                if(tail < 1){ head = 0; tail = keep; }
                int dropped = n_u - keep;
                memmove(u_ids + head, u_ids + n_u - tail, (size_t)tail * sizeof(int));
                n_u = head + tail;
                if(n_pre > head) n_pre = 0;
                fprintf(stderr, MTC_WARN "[ctx]" MTC_RST
                        " prompt truncated: kept head=%d tail=%d, dropped=%d tokens (ctx=%d)\n",
                        head, tail, dropped, a.ctx);
            }
        }

        pthread_mutex_lock(&g_http_gen.lock);

        float *pic_emb[MT_PIC_MAX];
        int n_emb = 0;
        if(n_pic > 0){
            int pp = mt_pic_patch(f);
            if(pp <= 0) pp = 16;
            for(int i = 0; i < n_pic; i++){
                int W = 0, H = 0;
                float *pix = mt_image_load(pic_path[i], &W, &H);
                if(!pix){
                    fprintf(stderr, "[picture] 无法读取图片: %s\n", pic_path[i]);
                    continue;
                }
                int fw = W, fh = H;
                float *fit = mt_pic_fit(pix, W, H, pp, &fw, &fh);
                if(!fit){
                    fprintf(stderr, "[picture] 图片尺寸无效: %s (%dx%d, patch=%d)\n",
                            pic_path[i], W, H, pp);
                    free(pix); continue;
                }
                float *emb = (float*)malloc(sizeof(float) * (size_t)cfg.n_embd);
                int dim = 0, ntok = 0;
                int vr = emb ? mt_vision_forward(f, fit, fw, fh, emb, cfg.n_embd, &dim, &ntok) : -1;
                if(fit != pix) free(fit);
                free(pix);
                if(vr != 0 || dim != cfg.n_embd){
                    fprintf(stderr, "[picture] 视觉编码失败: %s (dim=%d, n_embd=%d)\n",
                            pic_path[i], dim, cfg.n_embd);
                    free(emb); continue;
                }
                if(a.dev)
                    fprintf(stderr, "[picture] %s %dx%d patch_tokens=%d emb=%d\n",
                            pic_path[i], fw, fh, ntok, dim);
                pic_emb[n_emb++] = emb;
            }
        }

        struct timespec t0, t1;
        double pf_ms = 0.0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        struct timespec tc0; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &tc0);

        int gen_ok = 1;
        if(n_u > 0 && a.dev){
            fprintf(stderr, "[prefill %d tokens...]\n", n_u);
        }
        if(n_u > 0){
            struct timespec pf0, pf1;
            clock_gettime(CLOCK_MONOTONIC, &pf0);
            double pf_at0 = g_t_at, pf_mv0 = g_t_mv;
#ifdef MT_PF_PROF
            g_mm_ms = 0.0; g_mm_prof = a.dev ? 1 : 0;
#endif
            if(n_emb > 0){
                if(n_pre > n_u) n_pre = n_u;
                if(logits){ free(logits); logits = NULL; }
                if(n_pre > 0)
                    logits = mt_prefill_run(f, &cfg, kv, u_ids, n_pre, &pos, _pb, a.ctx, logits);
                for(int i = 0; i < n_emb && pos < a.ctx - 2; i++){
                    free(logits); logits = NULL;
                    logits = mt_forward_step_embed(f, &cfg, kv, pic_emb[i], pos);
                    if(!logits){ gen_ok = 0; break; }
                    pos++;
                }
                if(gen_ok && n_u > n_pre)
                    logits = mt_prefill_run(f, &cfg, kv, u_ids + n_pre, n_u - n_pre,
                                            &pos, _pb, a.ctx, logits);
            } else {
                logits = mt_prefill_run(f, &cfg, kv, u_ids, n_u, &pos, _pb, a.ctx, logits);
            }
#ifdef MT_PF_PROF
            g_mm_prof = 0;
#endif
            clock_gettime(CLOCK_MONOTONIC, &pf1);
            double pms = (pf1.tv_sec-pf0.tv_sec)*1000.0 + (pf1.tv_nsec-pf0.tv_nsec)/1e6;
            pf_ms = pms;

            if(getenv("MT_PF_LOG"))
                fprintf(stderr, "[pf] %d tok, %.0f ms, %.1f tok/s | att %.0f ms, mv %.0f ms\n",
                        n_u, pms, pms > 0 ? n_u * 1000.0 / pms : 0.0,
                        g_t_at - pf_at0, g_t_mv - pf_mv0);
            if(a.dev){
                fprintf(stderr, "[prefill done: %.1f ms, %.1f tok/s | att %.0f ms, mv %.0f ms]\n",
                        pms, pms > 0 ? n_u * 1000.0 / pms : 0.0,
                        g_t_at - pf_at0, g_t_mv - pf_mv0);

                g_t_at = 0.0; g_t_mv = 0.0;
                g_t_norm = g_t_rope = g_t_kv = g_t_ele = g_t_head = 0.0;
                g_t_step = 0.0;
#ifdef MT_PF_PROF

                fprintf(stderr, "[pf] matmul %.0f ms (%.0f%%)  rest %.0f ms\n",
                        g_mm_ms, pms > 0 ? g_mm_ms * 100.0 / pms : 0.0,
                        pms - g_mm_ms);
#endif
            }
            if(!logits){ gen_ok=0; }
        }
        if(a.cand > 0 && logits) mt_cand_update(logits, cfg.vocab_size, a.cand);
        free(u_ids); u_ids = NULL;
        for(int i = 0; i < n_pic; i++) free(pic_path[i]);
        free(pic_clean); pic_clean = NULL;
        for(int i = 0; i < n_emb; i++) free(pic_emb[i]);

        int n_out = 0;
        int *out_ids = NULL;
        if(gen_ok && a.n_predict > 0){
            out_ids = malloc((size_t)a.n_predict * sizeof(int));
            if(!out_ids){
                fprintf(stderr, "error: out of memory for %d output tokens\n", a.n_predict);
                gen_ok = 0;
            }
        }
        if(gen_ok){
            printf("\x1b[1m");
            for(int step=0; step<a.n_predict; step++){

                if(a.mem_guard_mb > 0){
                    long avail = mem_avail_kb();
                    if(avail >= 0 && avail < (long)a.mem_guard_mb * 1024){
                        printf("\x1b[0m\n[mem] available %ldMB < %dMB, stopping to protect the system"
                               " (-mem-guard 0 disables)\n", avail/1024, a.mem_guard_mb);
                        break;
                    }
                }
                double _ts0 = _cli_now_ms();
                int next = mt_sample(logits, cfg.vocab_size, &s);
                g_t_samp += _cli_now_ms() - _ts0;
                if(next<0){ gen_ok=0; break; }
                out_ids[n_out++] = next;
                mt_sampler_push(&s, next);

                if(mt_sampler_is_loop(&s)){
                    printf("\x1b[0m\n\033[33m[loop] 检测到复读（最近 32 token 前后两段完全相同），已停止\033[0m\n");
                    break;
                }

                double _td0 = _cli_now_ms();
                char *tok = mt_bpe_decode(bpe, &next, 1);
                g_t_dec += _cli_now_ms() - _td0;

                int stop_tok = (cfg.tok_im_end >= 0 && next == cfg.tok_im_end) ||
                               (cfg.info.eos_id >= 0 && next == cfg.info.eos_id);

                int special_tok = 0;
                if(tok && tok[0]=='<' && tok[1]=='|'){
                    static const char *sp[] = { "<|endoftext|>", "<|im_end|>",
                                               "<|im_start|>", "<|eot_id|>",
                                               "<|end_of_text|>", NULL };
                    for(int si=0; sp[si]; si++)
                        if(!strcmp(tok, sp[si])){ special_tok = 1; break; }
                }
                if(tok){
                    if(stop_tok || special_tok){
                        printf("\x1b[0m");
                    } else {
                        double _to0 = _cli_now_ms();
                        fputs(tok, stdout);
                        fflush(stdout);
                        g_t_out += _cli_now_ms() - _to0;
                    }
                    free(tok);
                }
                if(stop_tok || special_tok){

                    { int _rf = (a.cand > 0 && a.cand_refresh > 0 && ((step + 1) % a.cand_refresh) == 0);
                      if(_rf) mt_ref_cand_clear();
                      double _tf1 = _cli_now_ms();
                      logits = mt_forward_step_into(f, &cfg, kv, next, pos, logits);
                      g_t_step += _cli_now_ms() - _tf1;
                      if(_rf && logits) mt_cand_update(logits, cfg.vocab_size, a.cand); }
                    if(logits) pos++;
                    else gen_ok = 0;
                    break;
                }
                if(pos >= a.ctx-1) break;
                { int _rf = (a.cand > 0 && a.cand_refresh > 0 && ((step + 1) % a.cand_refresh) == 0);
                  if(_rf) mt_ref_cand_clear();
                  double _tf0 = _cli_now_ms();
                  logits = mt_forward_step_into(f, &cfg, kv, next, pos, logits);
                  g_t_step += _cli_now_ms() - _tf0;
                  if(_rf && logits) mt_cand_update(logits, cfg.vocab_size, a.cand); }
                if(!logits){ gen_ok=0; break; }
                pos++;
            }
            printf("\x1b[0m\n");
        }
        pthread_mutex_unlock(&g_http_gen.lock);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec-t0.tv_sec)*1000.0 + (t1.tv_nsec-t0.tv_nsec)/1e6;
        struct timespec c1; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c1);
        double cms = (c1.tv_sec-tc0.tv_sec)*1000.0 + (c1.tv_nsec-tc0.tv_nsec)/1e6;
        double cpupct = ms > 0 ? cms*100.0/ms : 0.0;

        double dec_ms = ms - pf_ms; if(dec_ms < 0) dec_ms = 0;
        double tps = (n_out>0 && dec_ms>0) ? (n_out*1000.0/dec_ms) : 0;
        if(n_out > 0){
            printf("\033[32m[gen time:%.2fs - token:%d - %.2fs/token - %.2f tok/s - cpu %.0f%%]\033[0m\n",
                   dec_ms/1000.0, n_out, dec_ms/1000.0/n_out, tps, cpupct);
            printf("\033[2m[total] %.2fs（含 prefill %.2fs）\033[0m\n\n",
                   ms/1000.0, pf_ms/1000.0);
        }
        if(a.dev && ms > 1.0){
            double mv = g_t_mv, at = g_t_at;

            double base = dec_ms > 0 ? dec_ms : ms;
            double oth = base - mv - at; if(oth < 0) oth = 0;
            if(n_out > 0){
                printf("\033[36m[prof2] 每token: norm %.1f  rope %.1f  kv %.1f  ele %.1f  head %.1f | samp %.1f  dec %.1f  out %.1f ms\033[0m\n",
                       g_t_norm/n_out, g_t_rope/n_out, g_t_kv/n_out, g_t_ele/n_out, g_t_head/n_out,
                       g_t_samp/n_out, g_t_dec/n_out, g_t_out/n_out);
                printf("\033[36m[prof3] step %.1f ms/token，分段合计 %.1f，差 %.1f ms\033[0m\n",
                       g_t_step/n_out,
                       (g_t_mv+g_t_at+g_t_norm+g_t_rope+g_t_kv+g_t_ele+g_t_head)/n_out,
                       (g_t_step - (g_t_mv+g_t_at+g_t_norm+g_t_rope+g_t_kv+g_t_ele+g_t_head))/n_out);
            }
            printf("\033[36m[prof] matvec %.1f%% (%.0fms)  attention %.1f%% (%.0fms)  other %.1f%% (%.0fms)\033[0m\n",
                   100.0*mv/base, mv, 100.0*at/base, at, 100.0*oth/base, oth);

            if(n_out > 0 && mv > 1.0){
                double wmb  = (double)f->file_size / 1048576.0;
                double per  = (mv / (double)n_out) / 1000.0;
                double gbps = per > 0 ? (double)f->file_size / per / 1e9 : 0;
                printf("\033[36m[mem] weights %.0f MB/token @ %.0fms = %.2f GB/s"
                       "  (CPU %.0f%% -> look at mem bandwidth, not core count)\033[0m\n",
                       wmb, mv/(double)n_out, gbps, cpupct);
                {
                    long rss = 0, maj = 0;
                    FILE *fpm = fopen("/proc/self/statm", "r");
                    if(fpm){ long tot = 0; if(fscanf(fpm, "%ld %ld", &tot, &rss) != 2) rss = 0; fclose(fpm); }
                    FILE *fps = fopen("/proc/self/stat", "r");
                    if(fps){
                        char b2[1024];
                        if(fgets(b2, sizeof b2, fps)){
                            char *pp = strrchr(b2, ')');
                            if(pp){
                                long mn = 0, cm = 0, mj = 0;
                                if(sscanf(pp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %ld %ld %ld",
                                          &mn, &cm, &mj) == 3) maj = mj;
                            }
                        }
                        fclose(fps);
                    }
                    printf("\033[36m[mem2] rss=%.0f MB majflt=%ld\033[0m\n",
                           (double)rss * 4096.0 / (1024.0 * 1024.0), maj);
                }
            }
        }
        g_t_mv = g_t_at = 0.0;
        g_t_norm = g_t_rope = g_t_kv = g_t_ele = g_t_head = 0.0;
        g_t_samp = g_t_dec = g_t_out = 0.0; g_t_step = 0.0;

        free(out_ids);
        mt_shell_prompt();
    }

    free(line);
    if(logits) free(logits);
    mt_gpu_stats();
    mt_cekv_close(g_cekv);
    mt_kv_free(kv);
    mt_idsm_close(g_idsm);
    mt_bpe_free(bpe);
    mt_gguf_close(f);
    return 0;
}
