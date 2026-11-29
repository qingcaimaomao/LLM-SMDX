/* HTTP */

 

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <ctype.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "mt_gguf.h"
#include "mt_forward.h"
#include "mt_kv.h"
#include "mt_bpe.h"
#include "mt_sampler.h"
#include "mt_ref.h"

static mt_gguf_file *g_f = NULL;
static mt_cfg         g_cfg;
static mt_kv_cache   *g_kv = NULL;
static mt_bpe        *g_bpe = NULL;
static mt_sampler     g_s;
static int g_ctx = 2048;
static int g_max_tokens = 512;
 

static int g_cache_ids[8192];
static int g_cache_n = 0;
static const char *g_sys = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

static long now_ms(void){
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000L + t.tv_nsec/1000000L;
}

 
 
static int json_str(const char *json, const char *key, char *out, int cap){
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if(!p) return 0;
    p += strlen(pat);
    while(*p && *p != ':') p++;
    if(*p != ':') return 0;
    p++;
    while(*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if(*p != '"') return 0;
    p++;
    int n = 0;
    while(*p && *p != '"' && n < cap-1){
        if(*p == '\\' && p[1]){
            p++;
            switch(*p){
                case 'n': out[n++] = '\n'; break;
                case 't': out[n++] = '\t'; break;
                case 'r': out[n++] = '\r'; break;
                case '"': out[n++] = '"';  break;
                case '\\': out[n++] = '\\'; break;
                case 'u': {
                     
                    unsigned v = 0;
                    for(int i = 0; i < 4 && p[1]; i++){ p++; char c = *p;
                        if(c >= '0' && c <= '9') v = v*16 + (unsigned)(c-'0');
                        else if(c >= 'a' && c <= 'f') v = v*16 + (unsigned)(c-'a'+10);
                        else if(c >= 'A' && c <= 'F') v = v*16 + (unsigned)(c-'A'+10);
                    }
                    if(v < 0x80) out[n++] = (char)v;
                    else { out[n++] = '?'; }
                    break;
                }
                default: out[n++] = *p; break;
            }
            p++;
        } else out[n++] = *p++;
    }
    out[n] = 0;
    return 1;
}

 
static int json_last_content(const char *json, char *out, int cap){
    char pat[] = "\"content\"";
    const char *p = json, *last = NULL;
    while((p = strstr(p, pat)) != NULL){ last = p; p += strlen(pat); }
    if(!last) return 0;
     
    const char *q = last + strlen(pat);
    while(*q && *q != ':') q++;
    if(*q != ':') return 0;
    q++;
    while(*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
    if(*q != '"') return 0;
    q++;
    int n = 0;
    while(*q && *q != '"' && n < cap-1){
        if(*q == '\\' && q[1]){
            q++;
            switch(*q){
                case 'n': out[n++] = '\n'; break;
                case 't': out[n++] = '\t'; break;
                case 'r': out[n++] = '\r'; break;
                case '"': out[n++] = '"';  break;
                case '\\': out[n++] = '\\'; break;
                case 'u': {
                    unsigned v = 0;
                    for(int i = 0; i < 4 && q[1]; i++){ q++; char c = *q;
                        if(c >= '0' && c <= '9') v = v*16 + (unsigned)(c-'0');
                        else if(c >= 'a' && c <= 'f') v = v*16 + (unsigned)(c-'a'+10);
                        else if(c >= 'A' && c <= 'F') v = v*16 + (unsigned)(c-'A'+10);
                    }
                    if(v < 0x80) out[n++] = (char)v;
                    else { out[n++] = '?'; }
                    break;
                }
                default: out[n++] = *q; break;
            }
            q++;
        } else out[n++] = *q++;
    }
    out[n] = 0;
    return 1;
}

 
static void json_escape(const char *s, char *out, int cap){
    int n = 0;
    for(; *s && n < cap-8; s++){
        unsigned char c = (unsigned char)*s;
        if(c == '"' || c == '\\'){ out[n++] = '\\'; out[n++] = c; }
        else if(c == '\n'){ out[n++] = '\\'; out[n++] = 'n'; }
        else if(c == '\r'){ out[n++] = '\\'; out[n++] = 'r'; }
        else if(c == '\t'){ out[n++] = '\\'; out[n++] = 't'; }
        else if(c < 0x20) {   }
        else out[n++] = (char)c;
    }
    out[n] = 0;
}

static int json_int(const char *json, const char *key){
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if(!p) return 0;
    p += strlen(pat);
    while(*p && *p != ':') p++;
    if(*p != ':') return 0;
    p++;
    while(*p == ' ' || *p == '\t') p++;
    return atoi(p);
}

static int  utf8_cut(const char *b, int n);
static void send_chunk(int fd, const char *data, int len);

 
static int gen_from_prompt(const char *user_text, char *out, int cap, int max_tokens,
                           int *prompt_n, int sfd){
    int ids[4096];
    int n = 0;

     
    if(g_cfg.tok_im_start >= 0 && g_cfg.tok_im_end >= 0){
#define H_PUSH(tok) do{ if(n < 4095) ids[n++] = (tok); }while(0)
#define H_ENC(str)  do{ if(n < 4095) n += mt_bpe_encode(g_bpe, (str), ids+n, 4095-n); }while(0)
        H_PUSH(g_cfg.tok_im_start);
        H_ENC("system\n");
        H_ENC(g_sys);
        H_PUSH(g_cfg.tok_im_end);
        H_ENC("\n");

        H_PUSH(g_cfg.tok_im_start);
        H_ENC("user\n");
        H_ENC(user_text);
        H_PUSH(g_cfg.tok_im_end);
        H_ENC("\n");

        H_PUSH(g_cfg.tok_im_start);
        H_ENC("assistant\n");
#undef H_PUSH
#undef H_ENC
    } else {
        char buf[4096];
        snprintf(buf, sizeof buf, "%s\n\nUser: %s\nAssistant:", g_sys, user_text);
        n = mt_bpe_encode(g_bpe, buf, ids, 4096);
    }
    if(n <= 0){ out[0] = 0; return 0; }
     

    int keep = g_ctx - 4;
    if(keep > 4095) keep = 4095;
    if(n > keep){
        int head = 64;
        if(head > keep / 2) head = keep / 2;
        int tail = keep - head;
        if(tail < 1){ head = 0; tail = keep; }
        int dropped = n - keep;
        memmove(ids + head, ids + n - tail, (size_t)tail * sizeof(int));
        n = head + tail;
        fprintf(stderr, "[http] prompt too long: kept head=%d tail=%d, dropped=%d tokens\n",
                head, tail, dropped);
    }
    if(n <= 0){
        fprintf(stderr, "[http] prompt has no token left after ctx truncation\n");
        return -1;
    }

     
    int common = 0;
    while(common < n && common < g_cache_n && ids[common] == g_cache_ids[common]) common++;
    if(common > g_ctx - 2) common = g_ctx - 2;
     
    if(common >= n) common = n - 1;
    if(common < 0) common = 0;

    int pos = common;
    float *logits = NULL;
     
    int pb = 8;
    for(int i = common; i < n; ){
        int bn = n - i;
        if(bn > pb) bn = pb;
        if(pos + bn >= g_ctx - 2) bn = g_ctx - 2 - pos;
        if(bn <= 0) break;
         

        if(logits) free(logits);
        logits = mt_forward_batch(g_f, &g_cfg, g_kv, ids + i, bn, pos);
        if(!logits) return -1;
        pos += bn;
        i += bn;
    }
    if(!logits){
        fprintf(stderr, "[http] prefill produced no logits (prompt=%d ctx=%d)\n", n, g_ctx);
        return -1;
    }

    int eos = g_cfg.info.eos_id;
    int gen[4096]; int gn = 0;
     
    char pend[512]; int pn = 0;
    long t0 = now_ms();
    for(int k = 0; k < max_tokens; k++){
        if(pos >= g_ctx - 1) break;
        int tok = mt_sample(logits, g_cfg.vocab_size, &g_s);
        if(tok == eos) break;
        if(gn < 4096) gen[gn++] = tok;

        if(sfd > 0){
            int nb = mt_bpe_token_to_bytes(g_bpe, tok, pend + pn, 512 - pn);
            if(nb > 0){
                pn += nb;
                int cut = utf8_cut(pend, pn);
                if(cut > 0){
                    char esc[600];
                    json_escape(pend, esc, (int)sizeof esc);
                     
                    char ev[1024];
                    int el = snprintf(ev, sizeof ev,
                        "data: {\"id\":\"chatcmpl-mt\",\"object\":\"chat.completion.chunk\","
                        "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,"
                        "\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", esc);
                    send_chunk(sfd, ev, el);
                    memmove(pend, pend + cut, (size_t)(pn - cut));
                    pn -= cut;
                }
            }
        }

         
        if(logits) free(logits);
        logits = mt_forward_step(g_f, &g_cfg, g_kv, tok, pos);
        if(!logits) break;
        pos++;
    }
    long t1 = now_ms();
    if(sfd > 0){
         
        if(pn > 0){
            char esc[600]; json_escape(pend, esc, (int)sizeof esc);
            char ev[1024];
            int el = snprintf(ev, sizeof ev,
                "data: {\"id\":\"chatcmpl-mt\",\"object\":\"chat.completion.chunk\","
                "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,"
                "\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n", esc);
            send_chunk(sfd, ev, el);
        }
        char fin[256];
        int fl = snprintf(fin, sizeof fin,
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
        send_chunk(sfd, fin, fl);
        send_chunk(sfd, "data: [DONE]\n\n", 16);
    }

    char *s = mt_bpe_decode(g_bpe, gen, gn);
    if(s){
        snprintf(out, cap, "%s", s);
        free(s);
    } else out[0] = 0;

    if(prompt_n) *prompt_n = n;
     
    memcpy(g_cache_ids, ids, (size_t)n * sizeof(int));
    g_cache_n = n;
    if(gn > 0){
        int extra = 0;
        for(int i = 0; i < gn && n + i < 8192 - 1; i++){
            g_cache_ids[n + i] = gen[i];
            extra++;
        }
        g_cache_n = n + extra;
    }
    fprintf(stderr, "[http] prompt=%d (cached %d) gen=%d  %.0fms  %.2f tok/s\n",
            n, common, gn, (double)(t1-t0), gn > 0 ? gn*1000.0/(double)(t1-t0) : 0.0);
    if(logits) free(logits);
    return gn;
}

 
/* 我是茶壶，你有茶叶吗？ */

static void send_all(int fd, const char *buf, int len){
    while(len > 0){
        int w = (int)send(fd, buf, (size_t)len, 0);
        if(w <= 0) return;
        buf += w; len -= w;
    }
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

static void send_chunk(int fd, const char *data, int len){
    char sz[32];
    snprintf(sz, sizeof sz, "%x\r\n", (unsigned)len);
    send_all(fd, sz, (int)strlen(sz));
    send_all(fd, data, len);
    send_all(fd, "\r\n", 2);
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

static int handle_one(int fd){
    char *req = (char*)calloc(1, 1<<20);    
    if(!req) return -1;
    int got = 0, total = 0, hdr_end = -1;
    while(got < (1<<20)-1){
        int r = (int)recv(fd, req+total, (size_t)((1<<20)-1-total), 0);
        if(r <= 0) break;
        total += r;
        if(hdr_end < 0){
            char *p = strstr(req, "\r\n\r\n");
            if(p){ hdr_end = (int)(p - req) + 4; }
        }
        if(hdr_end > 0){
             
            int cl = 0;
            char *p = strstr(req, "Content-Length:");
            if(!p) p = strstr(req, "content-length:");
            if(p) cl = atoi(p + 15);
            if(total >= hdr_end + cl) break;
        }
    }
    if(total <= 0){ free(req); return -1; }

    char method[8] = {0}, path[256] = {0};
    sscanf(req, "%7s %255s", method, path);

    if(!strcmp(method, "GET")){
        char body[512];
        snprintf(body, sizeof body,
                 "{\"status\":\"ok\",\"model\":\"%s\",\"ctx\":%d,\"engine\":\"LLM-SMDX\"}",
                 "LLM-SMDX", g_ctx);
        respond(fd, 200, "application/json", body);
    } else if(!strcmp(method, "POST") &&
              (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/completions"))){
        char *body = req + (hdr_end > 0 ? hdr_end : 0);
        char user[8192] = {0};
        char prompt[8192] = {0};
        if(!json_last_content(body, user, sizeof user)){
            json_str(body, "prompt", prompt, sizeof prompt);
            snprintf(user, sizeof user, "%s", prompt);
        }
        if(!user[0]){
            respond(fd, 400, "application/json",
                    "{\"error\":{\"message\":\"empty prompt\"}}");
            free(req); return 0;
        }
         

         
        int req_max = g_max_tokens;
        { int v = json_int(body, "max_tokens");
          if(v > 0) req_max = v; }
        int sfd = -1;
        {
            const char *sp = strstr(body, "\"stream\"");
            int want_stream = 0;
            if(sp){
                sp += 8;
                while(*sp && *sp != ':') sp++;
                if(*sp == ':'){ sp++;
                    while(*sp == ' ' || *sp == '\t') sp++;
                    if(strncmp(sp, "true", 4) == 0) want_stream = 1;
                }
            }
            if(want_stream){
                sfd = fd;
                static const char SSE_HDR[] =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n";
                send_all(fd, SSE_HDR, (int)strlen(SSE_HDR));
            }
        }

        char *out = (char*)malloc(1<<16);
        if(!out){ free(req); return -1; }
        out[0] = 0;
        long t0 = now_ms();
        int pn = 0;
        (void)t0;
        int gn = gen_from_prompt(user, out, 1<<16, req_max, &pn, sfd);
        long t1 = now_ms();

        char *esc = (char*)malloc(1<<17);
        if(!esc){ free(out); free(req); return -1; }
        json_escape(out, esc, 1<<17);

        char *resp = (char*)malloc(1<<18);
        if(!resp){ free(esc); free(out); free(req); return -1; }
        snprintf(resp, 1<<18,
                 "{\"id\":\"chatcmpl-mt\",\"object\":\"chat.completion\",\"created\":%ld,"
                 "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,"
                 "\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                 "\"finish_reason\":\"stop\"}],"
                 "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                 (long)time(NULL), esc, pn, gn > 0 ? gn : 0, pn + (gn > 0 ? gn : 0));
        if(sfd > 0){
             
            send_all(fd, "0\r\n\r\n", 5);
        } else {
            respond(fd, 200, "application/json", resp);
        }
        fprintf(stderr, "[http] %.0fms total\n", (double)(t1-t0));
        free(resp); free(esc); free(out);
    } else {
        respond(fd, 404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
    }
    free(req);
    return 0;
}

/* 这么近那么美周末到广东 */

int main(int argc, char **argv){
    const char *model = NULL;
    int port = 10250;
    int threads = 0;
    int kv_type = MT_KV_F16;

    for(int i = 1; i < argc; i++){
        if(!strcmp(argv[i], "-m") && i+1 < argc) model = argv[++i];
        else if(!strcmp(argv[i], "-port") && i+1 < argc) port = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-t") && i+1 < argc) threads = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-ctx") && i+1 < argc) g_ctx = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-n") && i+1 < argc) g_max_tokens = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-system") && i+1 < argc) g_sys = argv[++i];
        else if(!strcmp(argv[i], "-kv") && i+1 < argc){
            const char *v = argv[++i];
            if(!strcmp(v, "f32")) kv_type = MT_KV_F32;
            else if(!strcmp(v, "q8_0")) kv_type = MT_KV_Q8_0;
            else kv_type = MT_KV_F16;
        }
        else if(!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")){
            printf("\n\033[1;36mllm-smdx-http\033[0m  \033[2m-\033[0m  OpenAI-compatible inference server\n"
                   "\n\033[1;35mUSAGE\033[0m\n"
                   "  \033[32mllm-smdx-http -m model.gguf [options]\033[0m\n"
                   "\n\033[1;35mOPTIONS\033[0m\n"
                   "  \033[1;33m-m\033[0m <path>        model file (.gguf)                 \033[2m[required]\033[0m\n"
                   "  \033[1;33m-port\033[0m <N>       listen port                        \033[2m[default 10250]\033[0m\n"
                   "  \033[1;33m-ctx\033[0m <N>        context window, tokens             \033[2m[default 2048]\033[0m\n"
                   "  \033[1;33m-t\033[0m <N>          CPU threads                        \033[2m[default auto]\033[0m\n"
                   "  \033[1;33m-n\033[0m <N>          max new tokens per request         \033[2m[default 512]\033[0m\n"
                   "  \033[1;33m-kv\033[0m <type>      KV cache: f16|q8_0|f32              \033[2m[default f16]\033[0m\n"
                   "  \033[1;33m-system\033[0m <str>   custom system prompt\n"
                   "\n\033[1;35mENDPOINTS\033[0m\n"
                   "  \033[1;33mGET\033[0m  /health\n"
                   "  \033[1;33mPOST\033[0m /v1/chat/completions   {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}\n"
                   "  \033[1;33mPOST\033[0m /v1/completions        {\"prompt\":\"...\"}\n"
                   "\n\033[1;35mEXAMPLE\033[0m\n"
                   "  \033[32m./build/llm-smdx-http -m model.gguf -port 10250\033[0m\n"
                   "  \033[32mcurl http://127.0.0.1:10250/health\033[0m\n"
                   "\n");
            return 0;
        }
    }
    if(!model){
        fprintf(stderr, "usage: %s -m model.gguf [-port 10250] [-ctx 2048] [-t N] [-n N] [-kv f16|q8_0|f32]\n", argv[0]);
        return 1;
    }
    if(g_ctx < 8){
        fprintf(stderr, "-ctx must be >= 8 (got %d)\n", g_ctx);
        return 1;
    }
    if(g_max_tokens < 0) g_max_tokens = 0;
    if(g_max_tokens > 8192) g_max_tokens = 8192;

    mt_forward_deq_cache_clear();       
    g_f = mt_gguf_open(model, 1);
    if(!g_f){ fprintf(stderr, "gguf open failed: %s\n", model); return 1; }
    if(mt_cfg_read(g_f, &g_cfg) != 0){ fprintf(stderr, "cfg read failed\n"); return 1; }

    g_bpe = mt_bpe_load(g_f);
    if(!g_bpe){ fprintf(stderr, "tokenizer init failed\n"); return 1; }

    if(threads > 0) mt_ref_set_threads(threads);
    g_kv = mt_kv_create_typed_map(g_cfg.n_layers, g_ctx, g_cfg.kv_dim, kv_type,
                                  g_cfg.is_recr);
    if(!g_kv){ fprintf(stderr, "kv alloc failed (ctx=%d)\n", g_ctx); return 1; }

    mt_sampler_init(&g_s);
    g_s.temperature = 0.7f;
    g_s.top_k = 40;
    g_s.top_p = 0.9f;

    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if(srv < 0){ perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_ANY);
    sa.sin_port = htons((unsigned short)port);
    if(bind(srv, (struct sockaddr*)&sa, sizeof sa) != 0){
        perror("bind"); close(srv); return 1;
    }
    if(listen(srv, 8) != 0){ perror("listen"); close(srv); return 1; }

    fprintf(stderr,
            "[llm-smdx-http] listening on 0.0.0.0:%d  ctx=%d kv=%s max_tokens=%d\n"
            "  POST /v1/chat/completions  {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}\n"
            "  POST /v1/completions       {\"prompt\":\"...\"}\n"
            "  GET  /health\n",
            port, g_ctx,
            kv_type==MT_KV_F32?"f32":(kv_type==MT_KV_Q8_0?"q8_0":"f16"), g_max_tokens);

    while(1){
        int fd = accept(srv, NULL, NULL);
        if(fd < 0){ if(errno == EINTR) continue; break; }
        handle_one(fd);
        close(fd);
    }
    close(srv);
    return 0;
}
