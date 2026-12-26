/* HTTP */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <sys/time.h>
#include <ctype.h>
#include <strings.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <pthread.h>

#include "mt_gguf.h"
#include "mt_forward.h"
#include "mt_kv.h"
#include "mt_bpe.h"
#include "mt_sampler.h"
#include "mt_ref.h"
#include "mt_family.h"
#include "mt_ccr.h"
#include "mt_json.h"
#include "mt_prefix.h"
#include "mt_cekv.h"
#include "mt_idsm.h"
#include "mt_cli_args.h"
#include "mt_quant.h"

/* 你可以去看看Lake Hodges周边的百年蚂蚁大战，就和我们的一战一样 */
static mt_gguf_file *g_f = NULL;
static mt_cfg         g_cfg;
static mt_kv_cache   *g_kv = NULL;
static mt_bpe        *g_bpe = NULL;
static mt_sampler     g_s;
static int g_ctx = 2048;
static int g_max_tokens = 512;
static float g_def_temp = 0.7f;
static int   g_def_topk = 40;
static float g_def_topp = 0.9f;

static int *g_cache_ids = NULL;
static int  g_cache_n __attribute__((unused)) = 0;
static mt_prefix *g_prefix = NULL;
static int g_prefix_on = 1;
static int g_prefix_nodes = 4096;
static mt_cekv *g_cekv = NULL;
static const char *g_cekv_path = NULL;
static int g_cekv_entries = 512;
static mt_idsm *g_idsm = NULL;
static const char *g_idsm_path = NULL;
static int g_idsm_kv_only = 0;
static void *idsm_alloc_cb(size_t n){ return mt_idsm_alloc(g_idsm, n); }
static const char *g_sys = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
static const char *g_served_name = "LLM-SMDX";
/* 有什么是Vim能做，而Emacs做不到的？ */
/* 帮助乌干达的可怜儿童 */
static long now_ms(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000L + t.tv_nsec/1000000L;
}

static void json_escape(const char *s, char *out, int cap){
    size_t n = 0;
    if(cap <= 0) return;
    for(; *s && n + 1 < (size_t)cap; s++){
        unsigned char c = (unsigned char)*s;
        if(c == '"' || c == '\\'){
            if(n + 2 >= (size_t)cap) break;
            out[n++] = '\\'; out[n++] = c;
        } else if(c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f'){
            if(n + 2 >= (size_t)cap) break;
            out[n++] = '\\';
            out[n++] = c == '\n' ? 'n' : c == '\r' ? 'r' : c == '\t' ? 't' : c == '\b' ? 'b' : 'f';
        } else if(c < 0x20){
            if(n + 6 >= (size_t)cap) break;
            out[n++] = '\\'; out[n++] = 'u'; out[n++] = '0'; out[n++] = '0';
            out[n++] = (char)('0' + ((c >> 4) & 0xF));
            out[n++] = (char)((c & 0xF) < 10 ? '0' + (c & 0xF) : 'a' + (c & 0xF) - 10);
        } else out[n++] = (char)c;
    }
    out[n] = 0;
}

static pthread_mutex_t g_gen_lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int    g_busy = 0;

static int       g_queued = 0;
static int       g_serving = 0;
static int       g_served = 0;
static long long g_wait_ms_total = 0;
static long long g_pfx_hits = 0;
static long long g_pfx_tok = 0;

static int  utf8_cut(const char *b, int n);
static int  send_chunk(int fd, const char *data, int len);
static int  send_all(int fd, const char *buf, int len);

static __attribute__((unused)) int gen_lock_acquire(void){
    static int tmo = -1;
    int t = __atomic_load_n(&tmo, __ATOMIC_RELAXED);
    if(t < 0){
        const char *e = getenv("MT_HTTP_QUEUE_TIMEOUT");
        t = e ? atoi(e) : 0;
        if(t < 0) t = 0;
        __atomic_store_n(&tmo, t, __ATOMIC_RELAXED);
    }
    if(t == 0){ pthread_mutex_lock(&g_gen_lock); return 0; }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec  += t / 1000;
    ts.tv_nsec += (long)(t % 1000) * 1000000L;
    if(ts.tv_nsec >= 1000000000L){ ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    return pthread_mutex_timedlock(&g_gen_lock, &ts) == 0 ? 0 : -1;
}

static __attribute__((unused)) void send_busy(int fd, int stream_started){
    if(stream_started){
        /* SSE 头已经发出去了，改不了状态码，补一个 error 事件再关流 */
        static const char ev[] = "event: error\ndata: {\"error\":\"server busy: queue wait timed out\"}\n\n";
        send_all(fd, ev, (int)(sizeof ev - 1));
        return;
    }
    const char *body = "{\"error\":{\"message\":\"server busy: queue wait timed out\"}}";
    char hdr[256];
    int n = snprintf(hdr, sizeof hdr,
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %d\r\n"
        "Retry-After: 1\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n", (int)strlen(body));
    send_all(fd, hdr, n);
    send_all(fd, body, (int)strlen(body));
}

/* ---- prompt building (token level, keeps special tokens exact) ---- */

#define MT_PROMPT_ID_MAX 65536
#define MT_PROMPT_BYTE_MAX (64 * 1024)

typedef struct { int *v; int n; } mt_ids;

static void id_push(mt_ids *a, int cap, int tok){
    if(a->n < cap) a->v[a->n++] = tok;
}

static void id_text(mt_ids *a, int cap, const char *s){
    if(a->n >= cap || !s || !s[0]) return;
    int w = mt_bpe_encode(g_bpe, s, a->v + a->n, cap - a->n);
    if(w > 0) a->n += w;
}

static const char *msg_role(const mt_json_value *m){
    const char *r = mt_json_get_string(m, "role");
    if(r && !strcmp(r, "system"))    return "system";
    if(r && !strcmp(r, "assistant")) return "assistant";
    return "user";
}

static int emit_chatml(mt_ids *a, int cap, const char *role, const char *text){
    id_push(a, cap, g_cfg.tok_im_start);
    id_text(a, cap, role);
    id_text(a, cap, "\n");
    id_text(a, cap, text);
    id_push(a, cap, g_cfg.tok_im_end);
    id_text(a, cap, "\n");
    return 0;
}

/* Expand messages[] (or a plain content/prompt) into token ids.
   Returns 0 ok, -1 oom, -2 prompt too large, -3 empty prompt. */
static int prompt_ids(mt_json_value *j, mt_ids *a){
    int cap = MT_PROMPT_ID_MAX;
    a->v = (int*)malloc((size_t)cap * sizeof(int));
    if(!a->v) return -1;
    a->n = 0;

    const int chatml = (g_cfg.tok_im_start >= 0 && g_cfg.tok_im_end >= 0);
    const int nmsg = mt_json_array_size(j, "messages");

    if(nmsg <= 0){
        const char *s = mt_json_get_string(j, "content");
        if(!s) s = mt_json_get_string(j, "prompt");
        if(!s || !s[0]) return -3;   /* nothing to answer */
        if(strlen(s) > MT_PROMPT_BYTE_MAX) return -2;
        if(chatml){
            emit_chatml(a, cap, "system", g_sys);
            emit_chatml(a, cap, "user", s);
            id_push(a, cap, g_cfg.tok_im_start);
            id_text(a, cap, "assistant\n");
        } else {
            id_text(a, cap, g_sys);
            id_text(a, cap, "\n\nUser: ");
            id_text(a, cap, s);
            id_text(a, cap, "\nAssistant:");
        }
        return 0;
    }

    size_t bytes = 0;
    const char *sysmsg = NULL;
    for(int i = 0; i < nmsg; i++){
        const mt_json_value *m = mt_json_array_at(j, "messages", i);
        if(!m) continue;
        const char *c = mt_json_get_string(m, "content");
        if(!c || !c[0]) continue;
        bytes += strlen(c);
        if(bytes > MT_PROMPT_BYTE_MAX) return -2;
        if(!sysmsg && !strcmp(msg_role(m), "system")) sysmsg = c;
    }

    if(chatml){
        emit_chatml(a, cap, "system", sysmsg ? sysmsg : g_sys);
        for(int i = 0; i < nmsg; i++){
            const mt_json_value *m = mt_json_array_at(j, "messages", i);
            if(!m) continue;
            const char *c = mt_json_get_string(m, "content");
            if(!c) continue;
            const char *role = msg_role(m);
            if(!strcmp(role, "system")) continue;
            emit_chatml(a, cap, role, c);
        }
        id_push(a, cap, g_cfg.tok_im_start);
        id_text(a, cap, "assistant\n");
    } else {
        /* non-ChatML templates: flatten to a transcript */
        if(sysmsg){ id_text(a, cap, sysmsg); id_text(a, cap, "\n\n"); }
        for(int i = 0; i < nmsg; i++){
            const mt_json_value *m = mt_json_array_at(j, "messages", i);
            if(!m) continue;
            const char *c = mt_json_get_string(m, "content");
            if(!c) continue;
            const char *role = msg_role(m);
            if(!strcmp(role, "system")) continue;
            id_text(a, cap, !strcmp(role, "assistant") ? "Assistant: " : "User: ");
            id_text(a, cap, c);
            id_text(a, cap, "\n");
        }
        id_text(a, cap, "Assistant:");
    }
    return 0;
}

/* Longest suffix of s[0..n) that is a proper prefix of a stop string.
   Those bytes must not be streamed yet: a stop sequence may still complete. */
static int stop_holdback(const char *s, int n, const char *const *stops, int ns){
    int best = 0;
    if(!stops || ns <= 0) return 0;
    for(int i = 0; i < ns; i++){
        const char *st = stops[i];
        int sl = st ? (int)strlen(st) : 0;
        if(sl <= 1) continue;
        int maxk = sl - 1;
        if(maxk > n) maxk = n;
        for(int k = maxk; k > best; k--){
            if(memcmp(s + n - k, st, (size_t)k) == 0){ best = k; break; }
        }
    }
    return best;
}

static int sse_text(int fd, int is_chat, const char *s, int n){
    int off = 0;
    while(off < n){
        int take = n - off;
        if(take > 512) take = 512;
        int cut = utf8_cut(s + off, take);
        if(cut <= 0) break;
        char esc[3400];
        char ev[4000];
        json_escape(s + off, esc, (int)sizeof esc);
        int el;
        if(is_chat)
            el = snprintf(ev, sizeof ev,
                "data: {\"id\":\"chatcmpl-mt\",\"object\":\"chat.completion.chunk\","
                "\"model\":\"%s\",\"choices\":[{\"index\":0,"
                "\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", g_served_name, esc);
        else
            el = snprintf(ev, sizeof ev,
                "data: {\"id\":\"cmpl-mt\",\"object\":\"text_completion\","
                "\"model\":\"%s\",\"choices\":[{\"index\":0,"
                "\"text\":\"%s\",\"finish_reason\":null}]}\n\n", g_served_name, esc);
        if(el <= 0 || el >= (int)sizeof ev) el = (int)sizeof ev - 1;
        if(send_chunk(fd, ev, el) != 0) return -1;
        off += cut;
    }
    return 0;
}

static void send_sse_error(int fd, const char *msg){
    char ev[512];
    int n = snprintf(ev, sizeof ev,
                     "data: {\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}\n\n",
                     msg ? msg : "error");
    send_chunk(fd, ev, n);
    send_chunk(fd, "data: [DONE]\n\n", (int)sizeof("data: [DONE]\n\n") - 1);
    send_all(fd, "0\r\n\r\n", 5);
}

#define BE_MAX 64

typedef struct be_job {
    int kind;
    mt_kv_cache *kvc;
    int token, pos;
    int *ids; int n_ids;
    int start_pos;
    float *out;
    int done, rc;
    pthread_cond_t cv;
    struct be_job *next;
} be_job;

static pthread_mutex_t be_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  be_go  = PTHREAD_COND_INITIALIZER;
static be_job *be_head = NULL, *be_tail = NULL;
static float *be_logits = NULL;
static int be_max = 32;
static int be_n = 0;
static int g_kv_type = MT_KV_F16;
static pthread_mutex_t g_kernel_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_slot_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_slot_cv  = PTHREAD_COND_INITIALIZER;
static int g_active_gen = 0;

static void *be_thread(void *arg){
    (void)arg;
    int idle_streak = 0;
    for(;;){
        pthread_mutex_lock(&be_mtx);
        while(!be_head) pthread_cond_wait(&be_go, &be_mtx);
        if(be_n < 6 && idle_streak < 4){
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            long wait_ns = idle_streak < 2 ? 2500000 : 300000;
            ts.tv_nsec += wait_ns;
            if(ts.tv_nsec >= 1000000000){ ts.tv_sec++; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&be_go, &be_mtx, &ts);
        }
        be_job *pf[16], *dc[BE_MAX];
        int npf = 0, ndc = 0, T = 0;
        be_job **pp = &be_head, *last = NULL;
        while(*pp){
            be_job *jb = *pp;
            if(jb->kind == 1 && npf < 16 && T + jb->n_ids <= 4096){
                pf[npf++] = jb; T += jb->n_ids; *pp = jb->next; last = jb;
            } else if(jb->kind == 0 && ndc < be_max){
                dc[ndc++] = jb; *pp = jb->next; last = jb;
            } else if(npf == 0 && ndc == 0){
                if(jb->kind == 1){ pf[npf++] = jb; T += jb->n_ids; *pp = jb->next; }
                else { dc[ndc++] = jb; *pp = jb->next; }
                last = jb;
            } else {
                last = jb;
                pp = &jb->next;
            }
        }
        be_tail = be_head ? last : NULL;
        be_n -= (npf + ndc);
        if(npf + ndc <= 1) idle_streak++; else idle_streak = 0;
        pthread_mutex_unlock(&be_mtx);

        if(npf > 0){
            mt_kv_cache *ks[16];
            int *ids[16]; int lens[16];
            for(int i = 0; i < npf; i++){ ks[i] = pf[i]->kvc; ids[i] = pf[i]->ids; lens[i] = pf[i]->n_ids; }
            int rc;
            pthread_mutex_lock(&g_kernel_lock);
            if(npf == 1){
                float *lg = mt_forward_batch(g_f, &g_cfg, ks[0], ids[0], lens[0], 0);
                if(lg){ memcpy(pf[0]->out, lg, (size_t)g_cfg.vocab_size * sizeof(float)); free(lg); rc = 0; }
                else rc = -1;
            } else {
                rc = mt_forward_prefill_multi(g_f, &g_cfg, ks, ids, lens, npf, be_logits);
            }
            pthread_mutex_unlock(&g_kernel_lock);
            pthread_mutex_lock(&be_mtx);
            for(int i = 0; i < npf; i++){
                if(rc == 0 && npf > 1)
                    memcpy(pf[i]->out, be_logits + (size_t)i * g_cfg.vocab_size,
                           (size_t)g_cfg.vocab_size * sizeof(float));
                pf[i]->rc = rc;
                pf[i]->done = 1;
                pthread_cond_signal(&pf[i]->cv);
            }
            pthread_mutex_unlock(&be_mtx);
        }

        if(ndc > 0){
            mt_kv_cache *ks[BE_MAX];
            int toks[BE_MAX], poss[BE_MAX];
            for(int i = 0; i < ndc; i++){ ks[i] = dc[i]->kvc; toks[i] = dc[i]->token; poss[i] = dc[i]->pos; }
            int rc;
            pthread_mutex_lock(&g_kernel_lock);
            if(ndc == 1)
                rc = mt_forward_decode_batch(g_f, &g_cfg, ks, toks, poss, 1, dc[0]->out);
            else
                rc = mt_forward_decode_batch(g_f, &g_cfg, ks, toks, poss, ndc, be_logits);
            pthread_mutex_unlock(&g_kernel_lock);
            pthread_mutex_lock(&be_mtx);
            for(int i = 0; i < ndc; i++){
                if(rc == 0 && ndc > 1)
                    memcpy(dc[i]->out, be_logits + (size_t)i * g_cfg.vocab_size,
                           (size_t)g_cfg.vocab_size * sizeof(float));
                dc[i]->rc = rc;
                dc[i]->done = 1;
                pthread_cond_signal(&dc[i]->cv);
            }
            pthread_mutex_unlock(&be_mtx);
        }
    }
    return NULL;
}

static int gen_batch_step(mt_kv_cache *kvc, int token, int pos, float *out){
    be_job jb;
    jb.kind = 0; jb.kvc = kvc; jb.token = token; jb.pos = pos;
    jb.ids = NULL; jb.n_ids = 0; jb.start_pos = 0; jb.out = out;
    jb.done = 0; jb.rc = -1; jb.next = NULL;
    pthread_cond_init(&jb.cv, NULL);
    pthread_mutex_lock(&be_mtx);
    if(be_tail) be_tail->next = &jb; else be_head = &jb;
    be_tail = &jb;
    be_n++;
    pthread_cond_signal(&be_go);
    while(!jb.done) pthread_cond_wait(&jb.cv, &be_mtx);
    pthread_mutex_unlock(&be_mtx);
    pthread_cond_destroy(&jb.cv);
    return jb.rc;
}

static int gen_batch_prefill(mt_kv_cache *kvc, int *ids, int n_ids, float *out, int start_pos){
    if(start_pos > 0){
        pthread_mutex_lock(&g_kernel_lock);
        float *lg = mt_forward_batch(g_f, &g_cfg, kvc, ids, n_ids, start_pos);
        pthread_mutex_unlock(&g_kernel_lock);
        if(!lg) return -1;
        memcpy(out, lg, (size_t)g_cfg.vocab_size * sizeof(float));
        free(lg);
        return 0;
    }
    be_job jb;
    jb.kind = 1; jb.kvc = kvc; jb.token = 0; jb.pos = 0;
    jb.ids = ids; jb.n_ids = n_ids; jb.start_pos = 0; jb.out = out;
    jb.done = 0; jb.rc = -1; jb.next = NULL;
    pthread_cond_init(&jb.cv, NULL);
    pthread_mutex_lock(&be_mtx);
    if(be_tail) be_tail->next = &jb; else be_head = &jb;
    be_tail = &jb;
    be_n++;
    pthread_cond_signal(&be_go);
    while(!jb.done) pthread_cond_wait(&jb.cv, &be_mtx);
    pthread_mutex_unlock(&be_mtx);
    pthread_cond_destroy(&jb.cv);
    return jb.rc;
}

static void gen_slot_acquire(void){
    pthread_mutex_lock(&g_slot_mtx);
    while(g_active_gen >= be_max) pthread_cond_wait(&g_slot_cv, &g_slot_mtx);
    g_active_gen++;
    pthread_mutex_unlock(&g_slot_mtx);
}

static void gen_slot_release(void){
    pthread_mutex_lock(&g_slot_mtx);
    g_active_gen--;
    pthread_cond_signal(&g_slot_cv);
    pthread_mutex_unlock(&g_slot_mtx);
}

static mt_kv_cache *kvc_pool[BE_MAX];
static pthread_mutex_t kvc_pool_mtx = PTHREAD_MUTEX_INITIALIZER;

static mt_kv_cache *make_kvc(void){
    mt_kv_cache *k = mt_kv_create_typed_map(g_cfg.n_layers, g_ctx, g_cfg.kv_dim,
                                            g_kv_type, g_cfg.is_recr);
    if(!k) return NULL;
    if(g_cfg.is_hybrid){
        int hk = g_cfg.ssm_d_state, nk = g_cfg.ssm_n_group;
        int nv = g_cfg.ssm_dt_rank, hv = (nv > 0) ? g_cfg.ssm_d_inner / nv : hk;
        int conv_dim = hk * nk * 2 + hv * nv;
        if(mt_kv_init_gdn(k, g_cfg.ssm_d_conv, conv_dim, nv, hv, hk) != 0){
            mt_kv_free(k); return NULL;
        }
    }
    return k;
}

static mt_kv_cache *kvc_acquire(void){
    pthread_mutex_lock(&kvc_pool_mtx);
    for(int i = 0; i < BE_MAX; i++){
        if(kvc_pool[i]){
            mt_kv_cache *k = kvc_pool[i];
            kvc_pool[i] = NULL;
            pthread_mutex_unlock(&kvc_pool_mtx);
            k->n_used = 0;
            return k;
        }
    }
    pthread_mutex_unlock(&kvc_pool_mtx);
    return make_kvc();
}

static void kvc_release(mt_kv_cache *k){
    if(!k) return;
    k->n_used = 0;
    pthread_mutex_lock(&kvc_pool_mtx);
    for(int i = 0; i < BE_MAX; i++){
        if(!kvc_pool[i]){
            kvc_pool[i] = k;
            pthread_mutex_unlock(&kvc_pool_mtx);
            return;
        }
    }
    pthread_mutex_unlock(&kvc_pool_mtx);
    mt_kv_free(k);
}

static __thread float *g_req_logits = NULL;
static __thread int g_req_logits_cap = 0;

static int gen_from_prompt(mt_json_value *j, int is_chat, char *out, int cap, int max_tokens,
                           int *prompt_n, int *finish, int sfd, mt_sampler *samp,
                           const char *const *stops, int n_stops, int *client_gone,
                           int *truncated_out, mt_kv_cache *kvc){
    mt_ids ids = {NULL, 0};
    int pr = prompt_ids(j, &ids);
    if(pr != 0){
        free(ids.v);
        out[0] = 0;
        return pr;
    }
    int n = ids.n, *iv = ids.v;
    if(n <= 0){ free(iv); out[0] = 0; return -2; }
    if(finish) *finish = 0;

    int keep = g_ctx - 4;
    if(keep < 8) keep = 8;
    int trunc = 0;
    if(n > keep){
        int head = 64;
        if(head > keep / 2) head = keep / 2;
        int tail = keep - head;
        if(tail < 1){ head = 0; tail = keep; }
        int dropped = n - keep;
        memmove(iv + head, iv + n - tail, (size_t)tail * sizeof(int));
        n = head + tail;
        trunc = 1;
        fprintf(stderr, "[http] prompt too long: kept head=%d tail=%d, dropped=%d tokens\n",
                head, tail, dropped);
    }

    if(truncated_out) *truncated_out = trunc;

    int common = 0;
    int cekv_hit = 0;
    int can_reuse = !g_cfg.is_hybrid && !g_cfg.is_gpt2 && n > 1;
    if(can_reuse && g_prefix_on && g_prefix){
        common = mt_prefix_match(g_prefix, iv, n, kvc);
        if(common > 0){
            __atomic_add_fetch(&g_pfx_hits, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_pfx_tok, common, __ATOMIC_RELAXED);
        }
    }
    if(can_reuse && common < n && g_cekv){
        int c = mt_cekv_match(g_cekv, iv, n, kvc);
        if(c > common){
            common = c;
            if(c == n) cekv_hit = 1;
            __atomic_add_fetch(&g_pfx_hits, 1, __ATOMIC_RELAXED);
            __atomic_add_fetch(&g_pfx_tok, common, __ATOMIC_RELAXED);
        }
    }
    if(common >= n) common = n - 1;

    int pos = n;
    if(g_req_logits_cap < g_cfg.vocab_size){
        float *p = (float*)realloc(g_req_logits, (size_t)g_cfg.vocab_size * sizeof(float));
        if(!p){ free(iv); return -1; }
        g_req_logits = p; g_req_logits_cap = g_cfg.vocab_size;
    }
    float *lgb = g_req_logits;
    if(common > 0){
        if(gen_batch_prefill(kvc, iv + common, n - common, lgb, common) != 0){
            free(iv); return -1;
        }
    } else {
        if(gen_batch_prefill(kvc, iv, n, lgb, 0) != 0){ free(iv); return -1; }
    }

    int eos = g_cfg.info.eos_id;
    int *gen = (int*)malloc((size_t)max_tokens * sizeof(int));
    if(!gen){ free(iv); return -1; }

    size_t tcap = 4096, tlen = 0, sent = 0;
    char *txt = (char*)malloc(tcap);
    if(!txt){ free(gen); free(iv); return -1; }
    txt[0] = 0;

    long t0 = now_ms();
    int why = 1;                       /* 1 = length unless we hit EOS/stop */
    int gn = 0, stop_hit = 0, gone = 0;
    for(int k = 0; k < max_tokens; k++){
        if(pos >= g_ctx - 1) break;
        int tok = mt_sample(lgb, g_cfg.vocab_size, samp);
        if(tok < 0){ why = 0; break; }
        if(tok == eos){ why = 0; break; }
        gen[gn++] = tok;
        mt_sampler_push(samp, tok);

        char tb[64];
        int nb = mt_bpe_token_to_bytes(g_bpe, tok, tb, (int)sizeof tb);
        if(nb > 0){
            if(tlen + (size_t)nb + 1 > tcap){
                size_t nc = tcap * 2 + (size_t)nb;
                char *nt = (char*)realloc(txt, nc);
                if(!nt){ gone = 1; break; }
                txt = nt; tcap = nc;
            }
            memcpy(txt + tlen, tb, (size_t)nb);
            tlen += (size_t)nb;
            txt[tlen] = 0;
        }

        int cut_at = -1;
        for(int si = 0; si < n_stops; si++){
            const char *st = stops[si];
            if(!st || !st[0]) continue;
            char *p = strstr(txt, st);
            if(p){
                int q = (int)(p - txt);
                if(cut_at < 0 || q < cut_at) cut_at = q;
            }
        }
        if(cut_at >= 0){ tlen = (size_t)cut_at; txt[tlen] = 0; stop_hit = 1; why = 0; }

        if(sfd > 0){
            size_t target = tlen;
            if(!stop_hit){
                int hb = stop_holdback(txt, (int)tlen, stops, n_stops);
                target = ((size_t)hb < target) ? target - (size_t)hb : 0;
            }
            if(target > sent){
                if(sse_text(sfd, is_chat, txt + sent, (int)(target - sent)) != 0) gone = 1;
                else sent = target;
            }
        }
        if(gone) break;
        if(stop_hit) break;

        if(gen_batch_step(kvc, tok, pos, lgb) != 0) break;
        pos++;
        if(k == max_tokens - 1) why = 1;
    }
    long t1 = now_ms();
    if(gone && client_gone) *client_gone = 1;
    if(finish) *finish = why;

    if(sfd > 0 && !gone){
        if(sent < tlen) sse_text(sfd, is_chat, txt + sent, (int)(tlen - sent));
        char fin[256];
        int fl = is_chat
            ? snprintf(fin, sizeof fin,
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                why ? "length" : "stop")
            : snprintf(fin, sizeof fin,
                "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}\n\n",
                why ? "length" : "stop");
        if(send_chunk(sfd, fin, fl) == 0){
            /* 14 bytes: "data: [DONE]\n\n" without the terminating NUL */
            send_chunk(sfd, "data: [DONE]\n\n", (int)sizeof("data: [DONE]\n\n") - 1);
        }
    }

    snprintf(out, (size_t)cap, "%s", txt);

    if(prompt_n) *prompt_n = n;

    if(!cekv_hit && !gone && !trunc && !g_cfg.is_hybrid && !g_cfg.is_gpt2 && n > 1){
        if(g_prefix_on && g_prefix && common < n)
            mt_prefix_insert(g_prefix, iv, n, kvc);
        if(g_cekv)
            mt_cekv_insert(g_cekv, iv, n, kvc);
    }

    fprintf(stderr, "[http] prompt=%d (cached %d) gen=%d%s%s  %.0fms  %.2f tok/s\n",
            n, common, gn, trunc ? " [truncated]" : "", gone ? " [client-gone]" : "",
            (double)(t1-t0), gn > 0 ? gn*1000.0/(double)(t1-t0) : 0.0);

    free(txt);
    free(gen);
    free(iv);
    return gn;
}

/* 我是茶壶，你有茶叶吗？ */

static int send_all(int fd, const char *buf, int len){
    while(len > 0){
        ssize_t w = send(fd, buf, (size_t)len, MSG_NOSIGNAL);
        if(w < 0 && errno == EINTR) continue;
        if(w <= 0) return -1;
        buf += w; len -= (int)w;
    }
    return 0;
}

static int utf8_cut(const char *b, int n){
    int i = n;

    for(int back = 0; back < 4 && i > 0; back++){
        i--;
        unsigned char ch = (unsigned char)b[i];
        if((ch & 0x80) == 0) return i + 1;
        if((ch & 0xC0) == 0x80) continue;

        int need = (ch & 0xE0) == 0xC0 ? 2 : (ch & 0xF0) == 0xE0 ? 3 : (ch & 0xF8) == 0xF0 ? 4 : 1;
        return (n - i >= need) ? i + need : i;
    }
    return 0;
}

static int send_chunk(int fd, const char *data, int len){
    if(len <= 0) return 0;
    char sz[32];
    int sn = snprintf(sz, sizeof sz, "%x\r\n", (unsigned)len);
    char buf[4096];
    if(sn > 0 && sn + len + 2 <= (int)sizeof buf){
        memcpy(buf, sz, (size_t)sn);
        memcpy(buf + sn, data, (size_t)len);
        buf[sn + len] = '\r'; buf[sn + len + 1] = '\n';
        return send_all(fd, buf, sn + len + 2);
    }
    if(send_all(fd, sz, sn) != 0) return -1;
    if(send_all(fd, data, len) != 0) return -1;
    return send_all(fd, "\r\n", 2);
}

/* 我不能处理你的AI模型，因为我是个茶壶 */

static void respond(int fd, int code, const char *ctype, const char *body){
    char hdr[256];
    snprintf(hdr, sizeof hdr,
             "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
             "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
             code, code == 200 ? "OK" : "Error", ctype, strlen(body));
    send_all(fd, hdr, (int)strlen(hdr));
    send_all(fd, body, (int)strlen(body));
}

/* 网站:请接受我的曲奇饼干 */
/* 我想你看见了这条注释，救救我，我因为不接受网站的曲奇被封印在了代码里 */

static const char *g_api_key = NULL;

static int http_header(const char *req, int hdr_end, const char *name, char *out, size_t cap){
    if(!req || hdr_end <= 0 || !name || !out || cap == 0) return 0;
    const char *end = req + hdr_end;
    const char *line = req;
    size_t nlen = strlen(name);
    while(line < end){
        const char *nl = memchr(line, '\n', (size_t)(end - line));
        if(!nl) break;
        size_t len = (size_t)(nl - line);
        if(len && line[len-1] == '\r') len--;
        if(len > nlen && line[nlen] == ':' && strncasecmp(line, name, nlen) == 0){
            const char *v = line + nlen + 1;
            const char *ve = line + len;
            while(v < ve && (*v == ' ' || *v == '\t')) v++;
            while(ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vn = (size_t)(ve - v);
            if(vn >= cap) return -1;
            memcpy(out, v, vn);
            out[vn] = 0;
            return 1;
        }
        line = nl + 1;
    }
    return 0;
}

/* 常量时间比较：不因首个不同字节提前返回，避免按响应时间逐字节猜 key */
static int ct_equal(const char *a, size_t la, const char *b, size_t lb){
    if(la != lb) return 0;
    unsigned char d = 0;
    for(size_t i = 0; i < la; i++) d |= (unsigned char)a[i] ^ (unsigned char)b[i];
    return d == 0;
}

static int http_authorized(const char *req, int hdr_end, const char *query){
    if(!g_api_key || !g_api_key[0]) return 1;
    size_t klen = strlen(g_api_key);
    char auth[512];
    int hr = http_header(req, hdr_end, "Authorization", auth, sizeof auth);
    if(hr > 0){
        const char *p = auth;
        if(strncasecmp(p, "Bearer ", 7) == 0) p += 7;
        if(ct_equal(p, strlen(p), g_api_key, klen)) return 1;
    }
    const char *q = query ? strstr(query, "key=") : NULL;
    if(q){
        q += 4;
        const char *e = q;
        while(*e && *e != '&' && *e != ' ') e++;
        if(ct_equal(q, (size_t)(e - q), g_api_key, klen)) return 1;
    }
    return 0;
}

static int send_error(int fd, int code, const char *msg){
    char body[256];
    snprintf(body, sizeof body, "{\"error\":{\"message\":\"%s\"}}", msg ? msg : "error");
    respond(fd, code, "application/json", body);
    return 0;
}

static int handle_one(int fd){
    enum { MAX_REQ = 1 << 20, MAX_HEADER = 64 << 10, INIT_CAP = 8 << 10 };
    /* 缓冲区从 8KB 起按需翻倍，不再每连接固定占 1MB */
    size_t cap = INIT_CAP;
    char *req = (char*)malloc(cap + 1);
    if(!req) return -1;
    req[0] = 0;
    int total = 0, hdr_end = -1;
    long long cl = -1;
    int read_error = 0;
    size_t scanned = 0;                 /* 头部已扫描到的位置，避免每轮重扫全文 */

    while(total < MAX_REQ){
        if((size_t)total + 1 >= cap){
            size_t ncap = cap * 2;
            if(ncap > (size_t)MAX_REQ) ncap = (size_t)MAX_REQ;
            if(ncap <= cap) break;      /* 已到上限 */
            char *np = (char*)realloc(req, ncap + 1);
            if(!np){ free(req); return -1; }
            req = np; cap = ncap;
        }
        ssize_t r = recv(fd, req + total, cap - (size_t)total, 0);
        if(r < 0 && errno == EINTR) continue;
        if(r <= 0) break;
        total += (int)r;
        if(hdr_end < 0){
            req[total] = 0;
            size_t from = scanned > 3 ? scanned - 3 : 0;   /* 回退 3 字节处理跨块边界 */
            char *p = (from < (size_t)total) ? strstr(req + from, "\r\n\r\n") : NULL;
            scanned = (size_t)total;
            if(p){
                hdr_end = (int)(p - req) + 4;
                if(hdr_end > MAX_HEADER){ read_error = 431; break; }
                char cv[64];
                int hr = http_header(req, hdr_end, "Content-Length", cv, sizeof cv);
                if(hr < 0){ read_error = 400; break; }
                if(hr > 0){
                    errno = 0;
                    char *ep = NULL;
                    cl = strtoll(cv, &ep, 10);
                    if(errno || ep == cv || *ep || cl < 0){ read_error = 400; break; }
                    if(cl > MAX_REQ - hdr_end){ read_error = 413; break; }
                }
            }
        }
        if(hdr_end > 0 && cl >= 0 && total >= hdr_end + (int)cl) break;
        if(hdr_end > 0 && cl < 0 && total >= hdr_end) break;
    }
    if(total <= 0){ free(req); return -1; }
    if(read_error){
        send_error(fd, read_error, read_error == 413 ? "request body too large" :
                   read_error == 431 ? "request headers too large" : "bad request");
        free(req); return 0;
    }
    if(hdr_end <= 0){ send_error(fd, 400, "bad request"); free(req); return 0; }
    if(cl < 0){
        if(strncmp(req, "POST ", 5) == 0){ send_error(fd, 411, "Content-Length required"); free(req); return 0; }
        cl = 0;
    }
    if(total < hdr_end + (int)cl){ send_error(fd, 400, "truncated request body"); free(req); return 0; }
    req[total] = 0;

    char method[8] = {0}, path[256] = {0};
    if(sscanf(req, "%7s %255s", method, path) != 2){ send_error(fd, 400, "bad request line"); free(req); return 0; }

    /* strip the query string so routing matches the bare path */
    char *query = NULL;
    {
        char *qm = strchr(path, '?');
        if(qm){ *qm = 0; query = qm + 1; }
    }

    if(!strcmp(method, "OPTIONS")){
        static const char opt[] = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                                  "Access-Control-Allow-Headers: *\r\n"
                                  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                  "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(fd, opt, (int)strlen(opt));
        free(req); return 0;
    }

    if(!strcmp(method, "GET")){
        if(!strcmp(path, "/health") || !strcmp(path, "/")){
            char body[512];
            long long wt = __atomic_load_n(&g_wait_ms_total, __ATOMIC_RELAXED);
            int qd = __atomic_load_n(&g_queued, __ATOMIC_RELAXED);
            int sv = __atomic_load_n(&g_serving, __ATOMIC_RELAXED);
            int sd = __atomic_load_n(&g_served, __ATOMIC_RELAXED);
            long long ph = __atomic_load_n(&g_pfx_hits, __ATOMIC_RELAXED);
            long long pt = __atomic_load_n(&g_pfx_tok, __ATOMIC_RELAXED);
            snprintf(body, sizeof body,
                     "{\"status\":\"ok\",\"model\":\"%s\",\"ctx\":%d,\"engine\":\"LLM-SMDX\","
                     "\"busy\":%s,\"queued\":%d,\"serving\":%d,\"served\":%d,\"avg_wait_ms\":%.1f,"
                     "\"pfx_hits\":%lld,\"pfx_cached_tok\":%lld}",
                     g_served_name, g_ctx, g_busy ? "true" : "false", qd, sv, sd,
                     sd > 0 ? (double)wt / (double)sd : 0.0, ph, pt);
            respond(fd, 200, "application/json", body);
        } else if(!strcmp(path, "/v1/models")){
            if(!http_authorized(req, hdr_end, query)){ send_error(fd, 401, "unauthorized"); free(req); return 0; }
            char body[512];
            snprintf(body, sizeof body,
                     "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"local\"}]}",
                     g_served_name);
            respond(fd, 200, "application/json", body);
        } else respond(fd, 404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
        free(req); return 0;
    }

    const int is_chat = !strcmp(path, "/v1/chat/completions");
    if(strcmp(method, "POST") || (!is_chat && strcmp(path, "/v1/completions"))){
        send_error(fd, 404, "not found");
        free(req); return 0;
    }
    if(!http_authorized(req, hdr_end, query)){ send_error(fd, 401, "unauthorized"); free(req); return 0; }
    if(cl <= 0){ send_error(fd, 400, "empty request body"); free(req); return 0; }

    char *body = req + hdr_end;
    char jerr[128];
    mt_json_value *j = mt_json_parse(body, jerr, sizeof jerr);
    if(!j){ send_error(fd, 400, "invalid JSON"); free(req); return 0; }

    { const char *rm = mt_json_get_string(j, "model");
      if(rm && rm[0] && strcmp(rm, g_served_name) != 0){
          char eb[256];
          snprintf(eb, sizeof eb, "model '%s' not found; this server serves '%s'", rm, g_served_name);
          mt_json_free(j); free(req); send_error(fd, 404, eb); return 0;
      } }

    int req_max = g_max_tokens;
    int v = 0, ir = mt_json_get_int(j, "max_tokens", &v);
    if(ir < 0){ mt_json_free(j); send_error(fd, 400, "max_tokens must be an integer"); free(req); return 0; }
    if(ir > 0){
        if(v <= 0 || v > 1000000){ mt_json_free(j); send_error(fd, 400, "invalid max_tokens"); free(req); return 0; }
        if(v < req_max) req_max = v;
    }
    if(req_max < 1) req_max = 1;
    if(req_max > g_ctx - 1) req_max = g_ctx - 1;
    int stream = 0, br = mt_json_get_bool(j, "stream", &stream);
    if(br < 0){ mt_json_free(j); send_error(fd, 400, "stream must be boolean"); free(req); return 0; }

    /* per-request sampling parameters (OpenAI compatible) */
    mt_sampler samp = g_s;
    double dv = 0;
    int nr = mt_json_get_number(j, "temperature", &dv);
    if(nr < 0 || (nr > 0 && (dv < 0.0 || dv > 2.0))){
        mt_json_free(j); send_error(fd, 400, "temperature must be a number in [0,2]"); free(req); return 0;
    }
    if(nr > 0) samp.temperature = (float)dv;
    nr = mt_json_get_number(j, "top_p", &dv);
    if(nr < 0 || (nr > 0 && (dv <= 0.0 || dv > 1.0))){
        mt_json_free(j); send_error(fd, 400, "top_p must be a number in (0,1]"); free(req); return 0;
    }
    if(nr > 0) samp.top_p = (float)dv;
    int iv = 0;
    nr = mt_json_get_int(j, "top_k", &iv);
    if(nr < 0 || (nr > 0 && (iv < 0 || iv > 100000))){
        mt_json_free(j); send_error(fd, 400, "top_k must be a non-negative integer"); free(req); return 0;
    }
    if(nr > 0) samp.top_k = iv;
    nr = mt_json_get_int(j, "seed", &iv);
    if(nr < 0){ mt_json_free(j); send_error(fd, 400, "seed must be an integer"); free(req); return 0; }
    if(nr > 0) samp.rng = (unsigned)iv ? (unsigned)iv : 1u;

    const char *stopv[4]; int nstop = 0;
    {
        const char *one = mt_json_get_string(j, "stop");
        if(one && one[0]) stopv[nstop++] = one;
        else {
            int na = mt_json_array_size(j, "stop");
            for(int i = 0; i < na && nstop < 4; i++){
                const char *s = mt_json_as_string(mt_json_array_at(j, "stop", i));
                if(s && s[0]) stopv[nstop++] = s;
            }
        }
    }

    int sfd = -1;
    if(stream){
        sfd = fd;
        static const char SSE_HDR[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        if(send_all(fd, SSE_HDR, (int)strlen(SSE_HDR)) != 0){
            mt_json_free(j); free(req); return 0;
        }
    }

    char *out = (char*)calloc(1, 1 << 16);
    if(!out){ mt_json_free(j); free(req); return -1; }
    long t0 = now_ms();
    int pn = 0, why = 0, gone = 0, trunc = 0;
    g_busy = 1;
    __atomic_add_fetch(&g_queued, 1, __ATOMIC_RELAXED);
    gen_slot_acquire();
    long tq = now_ms();
    __atomic_sub_fetch(&g_queued, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_serving, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_wait_ms_total, (tq > t0 ? tq - t0 : 0), __ATOMIC_RELAXED);

    { const char *rr = mt_json_get_string(j, "Rr");
      if(rr && rr[0]){
          int m = -1;
          if(!strcmp(rr, "4bit") || !strcmp(rr, "4")) m = 3;
          else if(!strcmp(rr, "5bit") || !strcmp(rr, "5")) m = 2;
          if(m < 0){
              gen_slot_release();
              __atomic_sub_fetch(&g_serving, 1, __ATOMIC_RELAXED);
              g_busy = 0;
              mt_json_free(j); free(req); free(out);
              send_error(fd, 400, "Rr must be \"4bit\" or \"5bit\"");
              return 0;
          }
          if(g_active_gen <= 1){
              pthread_mutex_lock(&g_kernel_lock);
              mt_forward_set_q5r_mode(m);
              pthread_mutex_unlock(&g_kernel_lock);
          }
      } }

    { const char *rf = mt_json_get_string(j, "Rrffn");
      if(rf && rf[0]){
          int on = -1;
          if(!strcmp(rf, "4bit") || !strcmp(rf, "4")) on = 1;
          else if(!strcmp(rf, "5bit") || !strcmp(rf, "5")) on = 0;
          if(on < 0){
              gen_slot_release();
              __atomic_sub_fetch(&g_serving, 1, __ATOMIC_RELAXED);
              g_busy = 0;
              mt_json_free(j); free(req); free(out);
              send_error(fd, 400, "Rrffn must be \"4bit\" or \"5bit\"");
              return 0;
          }
          if(g_active_gen <= 1){
              pthread_mutex_lock(&g_kernel_lock);
              mt_forward_set_rrffn(on);
              pthread_mutex_unlock(&g_kernel_lock);
          }
      } }
    mt_kv_cache *kvc = kvc_acquire();
    int gn;
    if(!kvc){
        gn = -1;
    } else {
        gn = gen_from_prompt(j, is_chat, out, 1 << 16, req_max, &pn, &why, sfd, &samp,
                             stopv, nstop, &gone, &trunc, kvc);
        kvc_release(kvc);
    }
    gen_slot_release();
    __atomic_sub_fetch(&g_serving, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_served, 1, __ATOMIC_RELAXED);
    g_busy = 0;
    long t1 = now_ms();
    mt_json_free(j);
    if(gn < 0){
        const char *msg = gn == -2 ? "prompt too large" : gn == -3 ? "empty prompt" : "generation failed";
        int code = gn == -2 ? 413 : gn == -3 ? 400 : 500;
        if(sfd > 0){
            if(!gone) send_sse_error(fd, msg);
        } else {
            send_error(fd, code, msg);
        }
        free(out); free(req);
        return 0;
    }

    char *esc = (char*)malloc(1 << 17);
    char *resp = (char*)malloc(1 << 18);
    if(!esc || !resp){ free(esc); free(resp); free(out); free(req); return -1; }
    json_escape(out, esc, 1 << 17);
    if(is_chat)
        snprintf(resp, 1 << 18,
             "{\"id\":\"chatcmpl-mt\",\"object\":\"chat.completion\",\"created\":%ld,"
             "\"model\":\"%s\",\"choices\":[{\"index\":0,"
             "\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
             "\"finish_reason\":\"%s\"}],"
             "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}%s}",
             (long)time(NULL), g_served_name, esc, why ? "length" : "stop",
             pn, gn > 0 ? gn : 0, pn + (gn > 0 ? gn : 0),
             trunc ? ",\"mt_prompt_truncated\":true" : "");
    else
        snprintf(resp, 1 << 18,
             "{\"id\":\"cmpl-mt\",\"object\":\"text_completion\",\"created\":%ld,"
             "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\","
             "\"finish_reason\":\"%s\"}],"
             "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}%s}",
             (long)time(NULL), g_served_name, esc, why ? "length" : "stop",
             pn, gn > 0 ? gn : 0, pn + (gn > 0 ? gn : 0),
             trunc ? ",\"mt_prompt_truncated\":true" : "");
    if(sfd > 0){
        send_all(fd, "0\r\n\r\n", 5);
    } else {
        respond(fd, 200, "application/json", resp);
    }
    fprintf(stderr, "[http] %.0fms total\n", (double)(t1-t0));
    free(resp); free(esc); free(out); free(req);
    return 0;
}

/* 这么近那么美周末到广东 */

static pthread_mutex_t g_conn_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_conns = 0;

static void *conn_main(void *p){
    int fd = (int)(intptr_t)p;
    handle_one(fd);
    shutdown(fd, SHUT_RDWR);
    close(fd);
    pthread_mutex_lock(&g_conn_lock);
    g_conns--;
    pthread_mutex_unlock(&g_conn_lock);
    return NULL;
}

int main(int argc, char **argv){
    mt_ccr_apply(argv[0]);
    const char *model = NULL;
    const char *host = "127.0.0.1";
    int port = 10250;
    int threads = 0;
    int kv_type = MT_KV_F16;
    int avx512 = 0;
    int no_avx512 = 0;

    g_api_key = getenv("MT_HTTP_KEY");

    for(int i = 1; i < argc; i++){
        if(!strcmp(argv[i], "-m") && i+1 < argc) model = argv[++i];
        else if(!strcmp(argv[i], "-model") && i+1 < argc) g_served_name = argv[++i];
        else if(!strcmp(argv[i], "-host") && i+1 < argc) host = argv[++i];
        else if(!strcmp(argv[i], "-cekv") && i+1 < argc) g_cekv_path = argv[++i];
        else if(!strcmp(argv[i], "-idsm")){
            if(i+1 < argc && !strcmp(argv[i+1], "kv")){ g_idsm_kv_only = 1; i++; }
            if(i+1 < argc && argv[i+1][0] != '-') g_idsm_path = argv[++i];
            if(!g_idsm_path) g_idsm_path = "smdx.idsm";
        }
        else if(!strcmp(argv[i], "-port") && i+1 < argc){
            char *ep = NULL; errno = 0;
            long v = strtol(argv[++i], &ep, 10);
            if(errno || ep == argv[i] || *ep || v < 1 || v > 65535){
                fprintf(stderr, "invalid -port (1..65535)\n"); return 2;
            }
            port = (int)v;
        }
        else if(!strcmp(argv[i], "-t") && i+1 < argc){
            char *ep = NULL; errno = 0;
            long v = strtol(argv[++i], &ep, 10);
            if(errno || ep == argv[i] || *ep || v < 0 || v > 16){
                fprintf(stderr, "invalid -t (0..16)\n"); return 2;
            }
            threads = (int)v;
        }
        else if(!strcmp(argv[i], "-ctx") && i+1 < argc){
            char *ep = NULL; errno = 0;
            long v = strtol(argv[++i], &ep, 10);
            if(errno || ep == argv[i] || *ep || v < 8 || v > 65536){
                fprintf(stderr, "invalid -ctx (8..65536)\n"); return 2;
            }
            g_ctx = (int)v;
        }
        else if(!strcmp(argv[i], "-n") && i+1 < argc){
            char *ep = NULL; errno = 0;
            long v = strtol(argv[++i], &ep, 10);
            if(errno || ep == argv[i] || *ep || v < 1 || v > 8192){
                fprintf(stderr, "invalid -n (1..8192)\n"); return 2;
            }
            g_max_tokens = (int)v;
        }
        else if(!strcmp(argv[i], "-temp") && i+1 < argc){
            char *ep = NULL; errno = 0;
            double v = strtod(argv[++i], &ep);
            if(errno || ep == argv[i] || *ep || v < 0.0 || v > 2.0){
                fprintf(stderr, "invalid -temp (0..2)\n"); return 2;
            }
            g_def_temp = (float)v;
        }
        else if(!strcmp(argv[i], "-topk") && i+1 < argc){
            char *ep = NULL; errno = 0;
            long v = strtol(argv[++i], &ep, 10);
            if(errno || ep == argv[i] || *ep || v < 0 || v > 100000){
                fprintf(stderr, "invalid -topk (0..100000)\n"); return 2;
            }
            g_def_topk = (int)v;
        }
        else if(!strcmp(argv[i], "-topp") && i+1 < argc){
            char *ep = NULL; errno = 0;
            double v = strtod(argv[++i], &ep);
            if(errno || ep == argv[i] || *ep || v <= 0.0 || v > 1.0){
                fprintf(stderr, "invalid -topp (0..1]\n"); return 2;
            }
            g_def_topp = (float)v;
        }
        else if(!strcmp(argv[i], "-system") && i+1 < argc) g_sys = argv[++i];
        else if(!strcmp(argv[i], "-key") && i+1 < argc) g_api_key = argv[++i];
        else if(!strcmp(argv[i], "-kv") && i+1 < argc){
            const char *v = argv[++i];
            if(!strcmp(v, "f32")) kv_type = MT_KV_F32;
            else if(!strcmp(v, "q8_0")) kv_type = MT_KV_Q8_0;
            else if(!strcmp(v, "f16")) kv_type = MT_KV_F16;
            else { fprintf(stderr, "invalid -kv (f16|q8_0|f32)\n"); return 2; }
        }
        else if(!strcmp(argv[i], "-avx512")){
            avx512 = 1; no_avx512 = 0;
            setenv("MT_AVX512", "1", 1);
            setenv("MT_VNNI", "1", 1);
        }
        else if(!strcmp(argv[i], "-no-avx512")){
            avx512 = 0; no_avx512 = 1;
            setenv("MT_AVX512", "0", 1);
            setenv("MT_VNNI", "0", 1);
            setenv("MT_I8", "0", 1);
        }
        else if(!strcmp(argv[i], "-wsp")){
            setenv("MT_UNIFY_I8", "1", 1);
        }
        else if(!strcmp(argv[i], "--version")){ printf("LLM-SMDX %s\n", "11.87"); return 0; }
        else if(!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")){
            printf("\n\033[1;36mllm-smdx-http\033[0m  \033[2m-\033[0m  OpenAI-compatible inference server\n"
                   "\n\033[1;35mUSAGE\033[0m\n"
                   "  \033[32mllm-smdx-http -m model.gguf [options]\033[0m\n"
                   "\n\033[1;35mOPTIONS\033[0m\n"
                   "  \033[1;33m-m\033[0m <path>        model file (.gguf)                 \033[2m[required]\033[0m\n"
                   "  \033[1;33m-model\033[0m <name>     served model name (API \"model\" field) \033[2m[default LLM-SMDX]\033[0m\n"
                   "  \033[1;33m-host\033[0m <addr>     bind address (IPv4)                \033[2m[default 127.0.0.1]\033[0m\n"
                   "  \033[1;33m-port\033[0m <N>       listen port                        \033[2m[default 10250]\033[0m\n"
                   "  \033[1;33m-ctx\033[0m <N>        context window, tokens             \033[2m[default 2048; max 65536]\033[0m\n"
                   "  \033[1;33m-t\033[0m <N>          CPU threads                        \033[2m[default auto]\033[0m\n"
                   "  \033[1;33m-no-avx512\033[0m       disable AVX512 / AVX512-VNNI kernels \033[2m[default auto on supported x86]\033[0m\n"
                   "  \033[1;33m-wsp\033[0m             one-pass weight-streaming batching (bit-exact) \033[2m[default off]\033[0m\n"
                   "  \033[1;33m-n\033[0m <N>          max new tokens per request         \033[2m[default 512; max 8192]\033[0m\n"
                   "  \033[1;33m-kv\033[0m <type>      KV cache: f16|q8_0|f32              \033[2m[default f16]\033[0m\n"
                   "  \033[1;33m-temp\033[0m <x>       default temperature                  \033[2m[default 0.7]\033[0m\n"
                   "  \033[1;33m-topk\033[0m <N>       default top-k                        \033[2m[default 40]\033[0m\n"
                   "  \033[1;33m-topp\033[0m <x>       default top-p                        \033[2m[default 0.9]\033[0m\n"
                   "  \033[1;33m-key\033[0m <token>    require Bearer token or ?key=      \033[2m[default none]\033[0m\n"
                   "  \033[1;33m-cekv\033[0m <path>    persistent KV cache file (mmap)     \033[2m[default off]\033[0m\n"
                   "  \033[1;33m-idsm\033[0m [kv] [path] private disk-backed memory pool \033[2m[default off]\033[0m\n"
                   "  \033[1;33m-system\033[0m <str>   custom system prompt\n"
                   "\n\033[1;35mENDPOINTS\033[0m\n"
                   "  \033[1;33mGET\033[0m  /health, /v1/models\n"
                   "  \033[1;33mPOST\033[0m /v1/chat/completions   {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}\n"
                   "  \033[1;33mPOST\033[0m /v1/completions        {\"prompt\":\"...\"}\n"
                   "\n");
            return 0;
        }
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    if(!model){ fprintf(stderr, "usage: %s -m model.gguf [options]\n", argv[0]); return 1; }
    if(!no_avx512 && mt_cpu_has_avx512() && !getenv("MT_AVX512")){
        setenv("MT_AVX512", "1", 1);
        setenv("MT_VNNI", "1", 1);
        avx512 = 1;
    }
    { const char *e = getenv("MT_AVX512");
      if(!avx512 && !(e && atoi(e)) && mt_cpu_has_avx512())
          fprintf(stderr, "检测到设备允许AVX512，可使用-avx512来启用 / Device detected AVX512 support. You can use -avx512 to enable it\n"); }
    if(strcmp(host, "127.0.0.1") != 0 && (!g_api_key || !g_api_key[0])){
        fprintf(stderr, "refusing to bind %s without -key (use loopback or set a bearer key)\n", host);
        return 2;
    }
    mt_forward_deq_cache_clear();
    g_f = mt_gguf_open(model, 1);
    if(!g_f){ fprintf(stderr, "cannot load model: %s\n", mt_gguf_error()); return 1; }

    /* 微软大战代码是什么？ */
    mt_forward_prerepack(g_f);

    char why[512];
    if(mt_check_arch_supported(g_f, why, sizeof why) != 0){
        fprintf(stderr, "unsupported model architecture:\n%s\n", why);
        mt_gguf_close(g_f); g_f = NULL; return 1;
    }
    if(mt_cfg_read(g_f, &g_cfg) != 0){ fprintf(stderr, "cfg read failed\n"); mt_gguf_close(g_f); g_f = NULL; return 1; }

    mt_family_detect(g_f, &g_cfg.info);
    g_cfg.rope_type = g_cfg.info.rope_type;
    g_cfg.tok_im_start = g_cfg.info.tok_im_start;
    g_cfg.tok_im_end = g_cfg.info.tok_im_end;

    g_bpe = mt_bpe_load(g_f);
    if(!g_bpe){ fprintf(stderr, "tokenizer init failed\n"); mt_gguf_close(g_f); g_f = NULL; return 1; }
    g_cfg.tok_im_start = mt_bpe_find_special(g_bpe, "<|im_start|>");
    g_cfg.tok_im_end   = mt_bpe_find_special(g_bpe, "<|im_end|>");

    if(threads <= 0){
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        threads = (nc > 0 ? (int)nc : 4) * 2;
        if(threads < 4) threads = 4;
    }
    mt_ref_set_threads(threads);
    { const char *e = getenv("MT_BE_MAX");
      if(e){
          int v = atoi(e);
          if(v < 1) v = 1;
          if(v > BE_MAX) v = BE_MAX;
          be_max = v;
      }
    }

    g_kv_type = kv_type;
    if(g_idsm_path){
        int nkv_layers = g_cfg.n_layers;
        for(int l = 0; l < g_cfg.n_layers; l++) if(g_cfg.is_recr[l]) nkv_layers--;
        size_t rowb = (size_t)g_cfg.kv_dim * (size_t)mt_type_size((uint32_t)kv_type);
        size_t one_kv = (size_t)nkv_layers * (size_t)g_ctx * rowb * 2;
        size_t one_tmp = (size_t)g_ctx * (size_t)g_cfg.kv_dim * 2 * sizeof(float);
        size_t need = (one_kv + one_tmp + 1024*1024) * be_max
                    + (size_t)be_max * g_cfg.vocab_size * sizeof(float)
                    + 32u*1024u*1024u;
        char ierr[256] = {0};
        g_idsm = mt_idsm_create(g_idsm_path, need, ierr, sizeof ierr);
        if(!g_idsm){
            fprintf(stderr, "[idsm] refuse to start: %s (path=%s need=%.0fMB)\n",
                    ierr[0] ? ierr : "create failed", g_idsm_path, (double)need/1048576.0);
            return 3;
        }
        mt_kv_set_ext_alloc(idsm_alloc_cb);
        fprintf(stderr, "[idsm] enabled: %s cap=%.0fMB used=%.0fMB mode=%s\n",
                mt_idsm_path(g_idsm), (double)mt_idsm_capacity(g_idsm)/1048576.0,
                (double)mt_idsm_used(g_idsm)/1048576.0,
                g_idsm_kv_only ? "kv" : "general");
    }
    g_kv = mt_kv_create_typed_map(g_cfg.n_layers, g_ctx, g_cfg.kv_dim, kv_type,
                                  g_cfg.is_recr);
    if(!g_kv){ fprintf(stderr, "kv alloc failed (ctx=%d)\n", g_ctx); return 1; }
    if(g_idsm){
        pthread_mutex_lock(&kvc_pool_mtx);
        for(int i = 0; i < BE_MAX; i++){
            mt_kv_cache *k = make_kvc();
            if(!k){ fprintf(stderr, "[idsm] prewarm kvc failed at %d\n", i); pthread_mutex_unlock(&kvc_pool_mtx); return 3; }
            kvc_pool[i] = k;
        }
        pthread_mutex_unlock(&kvc_pool_mtx);
        fprintf(stderr, "[idsm] prewarmed %d kvc, used=%.0fMB\n",
                BE_MAX, (double)mt_idsm_used(g_idsm)/1048576.0);
    }
    g_prefix = mt_prefix_new(g_ctx, g_prefix_nodes);
    if(!g_prefix){ fprintf(stderr, "prefix cache alloc failed\n"); return 1; }
    if(g_cekv_path){
        g_cekv = mt_cekv_open(g_cekv_path, g_kv, g_cekv_entries);
        if(!g_cekv) fprintf(stderr, "cekv open failed: %s (disabled)\n", g_cekv_path);
        else fprintf(stderr, "cekv enabled: %s\n", g_cekv_path);
    }
    if(g_cfg.is_hybrid){
        int hk = g_cfg.ssm_d_state, nk = g_cfg.ssm_n_group;
        int nv = g_cfg.ssm_dt_rank, hv = (nv > 0) ? g_cfg.ssm_d_inner / nv : hk;
        int conv_dim = hk * nk * 2 + hv * nv;
        if(mt_kv_init_gdn(g_kv, g_cfg.ssm_d_conv, conv_dim, nv, hv, hk) != 0){
            fprintf(stderr, "gdn state alloc failed\n"); return 1;
        }
    }

    g_cache_ids = (int*)malloc((size_t)g_ctx * sizeof(int));
    if(!g_cache_ids){ fprintf(stderr, "cache alloc failed (ctx=%d)\n", g_ctx); return 1; }

    be_logits = (float*)(g_idsm && !g_idsm_kv_only
                  ? idsm_alloc_cb((size_t)be_max * g_cfg.vocab_size * sizeof(float))
                  : malloc((size_t)be_max * g_cfg.vocab_size * sizeof(float)));
    if(!be_logits){ fprintf(stderr, "batch logits alloc failed (vocab=%d)\n", g_cfg.vocab_size); return 1; }
    { pthread_t th;
      if(pthread_create(&th, NULL, be_thread, NULL) != 0){
          fprintf(stderr, "batch engine thread start failed\n"); return 1;
      }
      pthread_detach(th); }

    mt_sampler_init(&g_s);
    g_s.temperature = g_def_temp;
    g_s.top_k = g_def_topk;
    g_s.top_p = g_def_topp;
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if(srv < 0){ perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct timeval tv = { .tv_sec = 30, .tv_usec = 0 };
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(srv, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if(inet_pton(AF_INET, host, &sa.sin_addr) != 1){
        if(strchr(host, ':'))
            fprintf(stderr, "invalid -host address: %s (only IPv4 is supported)\n", host);
        else
            fprintf(stderr, "invalid -host address: %s\n", host);
        close(srv); return 2;
    }
    if(bind(srv, (struct sockaddr*)&sa, sizeof sa) != 0){ perror("bind"); close(srv); return 1; }
    if(listen(srv, 64) != 0){ perror("listen"); close(srv); return 1; }

    fprintf(stderr,
            "[llm-smdx-http] listening on %s:%d  ctx=%d kv=%s max_tokens=%d%s\n"
            "  POST /v1/chat/completions  {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}\n"
            "  POST /v1/completions       {\"prompt\":\"...\"}\n"
            "  GET  /health, /v1/models\n",
            host, port, g_ctx,
            kv_type==MT_KV_F32?"f32":(kv_type==MT_KV_Q8_0?"q8_0":"f16"), g_max_tokens,
            (g_api_key && g_api_key[0]) ? "  auth=on" : "  auth=off");


    while(1){
        int fd = accept(srv, NULL, NULL);
        if(fd < 0){ if(errno == EINTR) continue; if(errno == EAGAIN || errno == EWOULDBLOCK) continue; break; }
        { int nd = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd); }
        { struct timeval z = {0, 0};
          setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &z, sizeof z);
          setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &z, sizeof z); }

        pthread_mutex_lock(&g_conn_lock);
        int full = (g_conns >= 64);
        if(!full) g_conns++;
        pthread_mutex_unlock(&g_conn_lock);
        if(full){
            char body[128], hdr[256];
            snprintf(body, sizeof body, "{\"error\":{\"message\":\"server busy\"}}");
            snprintf(hdr, sizeof hdr,
                     "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n", strlen(body));
            send_all(fd, hdr, (int)strlen(hdr));
            send_all(fd, body, (int)strlen(body));
            close(fd);
            continue;
        }

        pthread_t th;
        if(pthread_create(&th, NULL, conn_main, (void*)(intptr_t)fd) == 0){
            pthread_detach(th);
        } else {
            handle_one(fd);
            close(fd);
            pthread_mutex_lock(&g_conn_lock);
            g_conns--;
            pthread_mutex_unlock(&g_conn_lock);
        }
    }
    close(srv);
    mt_cekv_close(g_cekv);
    mt_prefix_free(g_prefix);
    mt_idsm_close(g_idsm);
    return 0;
}
