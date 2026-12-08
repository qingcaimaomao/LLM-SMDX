#define _GNU_SOURCE
#include "mt_cli_http.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include "mt_json.h"

static mt_cli_http_gen_fn g_fn = NULL;
static void *g_ud = NULL;
static mt_cli_http_model g_mi;
static int  g_have_mi = 0;
static const char *g_key = NULL;    

static char g_web_dir[512] = "web";
static char g_web_lang[8]  = "cn";
static int  g_web_on = 0;

static void send_all(int fd, const char *buf, size_t len);

void mt_cli_http_set_web(const char *dir, const char *lang){
    if(dir && *dir) snprintf(g_web_dir, sizeof g_web_dir, "%s", dir);
    else {
        const char *env = getenv("MT_WEB_DIR");
        if(env && *env) snprintf(g_web_dir, sizeof g_web_dir, "%s", env);
    }
    if(lang && (!strcmp(lang,"cn") || !strcmp(lang,"en")))
        snprintf(g_web_lang, sizeof g_web_lang, "%s", lang);
    g_web_on = 1;
}

static int send_static(int fd, const char *path){
    FILE *fp = fopen(path, "rb");
    if(!fp) return -1;
    if(fseek(fp, 0, SEEK_END) != 0){ fclose(fp); return -1; }
    long sz = ftell(fp);
    if(sz < 0 || sz > (8 << 20)){ fclose(fp); return -1; }
    rewind(fp);

    const char *mime = "application/octet-stream";
    const char *dot = strrchr(path, '.');
    if(dot){
        if(!strcmp(dot,".html")||!strcmp(dot,".htm")) mime = "text/html; charset=utf-8";
        else if(!strcmp(dot,".css"))  mime = "text/css; charset=utf-8";
        else if(!strcmp(dot,".js"))   mime = "application/javascript; charset=utf-8";
        else if(!strcmp(dot,".json")) mime = "application/json; charset=utf-8";
        else if(!strcmp(dot,".svg"))  mime = "image/svg+xml";
        else if(!strcmp(dot,".png"))  mime = "image/png";
        else if(!strcmp(dot,".ico"))  mime = "image/x-icon";
    }
    char hd[512];
    int hn = snprintf(hd, sizeof hd,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %ld\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n", mime, sz);
    send_all(fd, hd, (size_t)hn);

    char buf[16384];
    size_t r;
    while((r = fread(buf, 1, sizeof buf, fp)) > 0) send_all(fd, buf, r);
    fclose(fp);
    return 0;
}

static int send_index(int fd){
    char path[640];
    snprintf(path, sizeof path, "%s/index.html", g_web_dir);
    FILE *fp = fopen(path, "rb");
    if(!fp) return -1;
    if(fseek(fp, 0, SEEK_END) != 0){ fclose(fp); return -1; }
    long sz = ftell(fp);
    if(sz < 0 || sz > (8 << 20)){ fclose(fp); return -1; }
    rewind(fp);
    char *html = (char*)malloc((size_t)sz + 1);
    if(!html){ fclose(fp); return -1; }
    size_t got = fread(html, 1, (size_t)sz, fp);
    fclose(fp);
    html[got] = 0;

    const char *tok = "__MT_LANG__";
    size_t tl = strlen(tok), ll = strlen(g_web_lang);
    int hits = 0;
    for(const char *p = html; (p = strstr(p, tok)) != NULL; p += tl) hits++;
    size_t outsz = got + (size_t)hits * ll + 1;
    char *out = (char*)malloc(outsz);
    if(!out){ free(html); return -1; }
    size_t o = 0;
    for(const char *p = html; *p; ){
        const char *q = strstr(p, tok);
        if(!q){ size_t n = strlen(p); memcpy(out + o, p, n); o += n; break; }
        size_t n = (size_t)(q - p);
        memcpy(out + o, p, n); o += n;
        memcpy(out + o, g_web_lang, ll); o += ll;
        p = q + tl;
    }
    out[o] = 0;
    free(html);

    char hd[512];
    int hn = snprintf(hd, sizeof hd,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/html; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n", o);
    send_all(fd, hd, (size_t)hn);
    send_all(fd, out, o);
    free(out);
    return 0;
}

 

 

static void json_escape(const char *s, char *out, int cap){
    size_t n = 0;
    if(cap <= 0) return;
    for(; *s && n + 1 < (size_t)cap; s++){
        unsigned char c = (unsigned char)*s;
        if(c == '"' || c == '\\'){
            if(n + 2 >= (size_t)cap) break;
            out[n++] = '\\'; out[n++] = (char)c;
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

 

static void send_all(int fd, const char *buf, size_t len){
    while(len > 0){
        ssize_t w = send(fd, buf, len, 0);
        if(w < 0 && errno == EINTR) continue;
        if(w <= 0) return;
        buf += w; len -= (size_t)w;
    }
}

static void send_json(int fd, int code, const char *body){
    char head[256];
    int hl = snprintf(head, sizeof head,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        code, code == 200 ? "OK" : "Bad Request", strlen(body));
    send_all(fd, head, (size_t)hl);
    send_all(fd, body, strlen(body));
}

typedef struct {
    int fd;
    int is_chat;
} sse_ctx;

static void sse_chunk(int fd, const char *data, int len){
    if(len <= 0) return;
    char sz[32];
    int n = snprintf(sz, sizeof sz, "%x\r\n", (unsigned)len);
    send_all(fd, sz, (size_t)n);
    send_all(fd, data, (size_t)len);
    send_all(fd, "\r\n", 2);
}

static int sse_emit(void *ud, const char *token_text){
    sse_ctx *sc = (sse_ctx*)ud;
    if(!sc || !token_text || !*token_text) return 0;
    char esc[2048], ev[2600];
    json_escape(token_text, esc, (int)sizeof esc);
    int el;
    if(sc->is_chat)
        el = snprintf(ev, sizeof ev,
            "data: {\"id\":\"llm-smdx-chatcmpl\",\"object\":\"chat.completion.chunk\","
            "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
            "\"finish_reason\":null}]}\n\n", esc);
    else
        el = snprintf(ev, sizeof ev,
            "data: {\"id\":\"llm-smdx-cmpl\",\"object\":\"text_completion.chunk\","
            "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"text\":\"%s\","
            "\"finish_reason\":null}]}\n\n", esc);
    if(el <= 0 || el >= (int)sizeof ev) el = (int)sizeof ev - 1;
    sse_chunk(sc->fd, ev, el);
    return 0;
}

static void sse_headers(int fd){
    static const char HDR[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: keep-alive\r\n\r\n";
    send_all(fd, HDR, sizeof(HDR) - 1);
}

static void sse_finish(int fd, int is_chat, int ntok, double tps){
    char ev[640];
    int el;
    if(is_chat)
        el = snprintf(ev, sizeof ev,
            "data: {\"id\":\"llm-smdx-chatcmpl\",\"object\":\"chat.completion.chunk\","
            "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"delta\":{},"
            "\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":%d,"
            "\"total_tokens\":%d,\"tokens_per_second\":%.2f}}\n\n", ntok, ntok, tps);
    else
        el = snprintf(ev, sizeof ev,
            "data: {\"id\":\"llm-smdx-cmpl\",\"object\":\"text_completion.chunk\","
            "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"text\":\"\","
            "\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":%d,"
            "\"total_tokens\":%d,\"tokens_per_second\":%.2f}}\n\n", ntok, ntok, tps);
    if(el > 0 && el < (int)sizeof ev) sse_chunk(fd, ev, el);
    sse_chunk(fd, "data: [DONE]\n\n", (int)sizeof("data: [DONE]\n\n") - 1);
    send_all(fd, "0\r\n\r\n", 5);
}

 
static int hdr_value(const char *req, int hdr_end, const char *name, char *out, size_t cap);
static int authorized(const char *req, const char *query){
    if(!g_key || !g_key[0]) return 1;
    char hv[256];
    const char *he = strstr(req, "\r\n\r\n");
    int hdr_end = he ? (int)(he - req) + 4 : (int)strlen(req);
    if(hdr_value(req, hdr_end, "Authorization", hv, sizeof hv) > 0){
        const char *a = hv;
        while(*a == ' ' || *a == '\t') a++;
        if(!strncasecmp(a, "Bearer ", 7)){
            a += 7;
            while(*a == ' ' || *a == '\t') a++;
            if(strlen(a) == strlen(g_key) && !memcmp(a, g_key, strlen(a))) return 1;
        }
    }
    const char *q = query ? strstr(query, "key=") : NULL;
    if(q){
        q += 4;
        const char *e = q;
        while(*e && *e != '&' && *e != ' ') e++;
        if((size_t)(e - q) == strlen(g_key) && !memcmp(q, g_key, (size_t)(e - q))) return 1;
    }
    return 0;
}

static int hdr_value(const char *req, int hdr_end, const char *name, char *out, size_t cap){
    if(!req || hdr_end <= 0 || !name || !out || cap == 0) return 0;
    const char *line = req;
    const char *end = req + hdr_end;
    size_t nlen = strlen(name);
    while(line < end){
        const char *nl = memchr(line, '\n', (size_t)(end - line));
        if(!nl) break;
        size_t len = (size_t)(nl - line);
        if(len && line[len-1] == '\r') len--;
        if(len > nlen && line[nlen] == ':' && strncasecmp(line, name, nlen) == 0){
            const char *v = line + nlen + 1, *ve = line + len;
            while(v < ve && (*v == ' ' || *v == '\t')) v++;
            while(ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vn = (size_t)(ve - v);
            if(vn >= cap) return -1;
            memcpy(out, v, vn); out[vn] = 0; return 1;
        }
        line = nl + 1;
    }
    return 0;
}

static void handle_conn(int fd){
    enum { MAX_REQ = 1 << 20, MAX_HEADER = 64 << 10, INIT_CAP = 8 << 10 };
    /* 从 8KB 起按需翻倍，不再每连接固定占 1MB */
    size_t cap = INIT_CAP;
    char *req = (char*)malloc(cap + 1);
    if(!req){ close(fd); return; }
    req[0] = 0;
    int total = 0, hdr_end = -1;
    long long cl = -1;
    int read_error = 0;
    size_t scanned = 0;

    while(total < MAX_REQ){
        if((size_t)total + 1 >= cap){
            size_t ncap = cap * 2;
            if(ncap > (size_t)MAX_REQ) ncap = (size_t)MAX_REQ;
            if(ncap <= cap) break;
            char *np = (char*)realloc(req, ncap + 1);
            if(!np){ free(req); close(fd); return; }
            req = np; cap = ncap;
        }
        ssize_t r = recv(fd, req + total, cap - (size_t)total, 0);
        if(r < 0 && errno == EINTR) continue;
        if(r <= 0) break;
        total += (int)r;
        if(hdr_end < 0){
            req[total] = 0;
            size_t from = scanned > 3 ? scanned - 3 : 0;
            char *p = (from < (size_t)total) ? strstr(req + from, "\r\n\r\n") : NULL;
            scanned = (size_t)total;
            if(p){
                hdr_end = (int)(p - req) + 4;
                if(hdr_end > MAX_HEADER){ read_error = 431; break; }
                char cv[64];
                int hr = hdr_value(req, hdr_end, "Content-Length", cv, sizeof cv);
                if(hr < 0){ read_error = 400; break; }
                if(hr > 0){
                    errno = 0; char *ep = NULL;
                    cl = strtoll(cv, &ep, 10);
                    if(errno || ep == cv || *ep || cl < 0){ read_error = 400; break; }
                    if(cl > MAX_REQ - hdr_end){ read_error = 413; break; }
                }
            }
        }
        if(hdr_end > 0 && cl >= 0 && total >= hdr_end + (int)cl) break;
        if(hdr_end > 0 && cl < 0 && total >= hdr_end) break;
    }
    if(total <= 0){ free(req); close(fd); return; }
    if(read_error){
        send_json(fd, read_error, read_error == 413 ? "{\"error\":{\"message\":\"body too large\"}}" :
                  read_error == 431 ? "{\"error\":{\"message\":\"headers too large\"}}" : "{\"error\":{\"message\":\"bad request\"}}");
        free(req); close(fd); return;
    }
    if(hdr_end <= 0){ send_json(fd, 400, "{\"error\":{\"message\":\"bad request\"}}"); free(req); close(fd); return; }
    if(cl < 0){
        if(strncmp(req, "POST ", 5) == 0){ send_json(fd, 411, "{\"error\":{\"message\":\"Content-Length required\"}}"); free(req); close(fd); return; }
        cl = 0;
    }
    if(total < hdr_end + (int)cl){ send_json(fd, 400, "{\"error\":{\"message\":\"truncated body\"}}"); free(req); close(fd); return; }
    req[total] = 0;

    char method[16] = {0}, path[256] = {0};
    if(sscanf(req, "%15s %255s", method, path) != 2){
        send_json(fd, 400, "{\"error\":{\"message\":\"bad request line\"}}"); free(req); close(fd); return;
    }

    /* keep routing on the bare path, auth reads the query string */
    char *query = NULL;
    {
        char *qm = strchr(path, '?');
        if(qm){ *qm = 0; query = qm + 1; }
    }

    if(g_web_on && !strcmp(method, "GET")){
        if(!strcmp(path, "/") || !strcmp(path, "/index.html")){
            if(send_index(fd) == 0){ free(req); close(fd); return; }
        } else if(path[0] == '/' && !strstr(path, "..") && !strstr(path, "/.")){
            const char *p = path + 1;
            size_t plen = strlen(p);
            int ok_ext = 0;
            static const char *allow[] = { ".css",".js",".json",".svg",".png",".ico",".html", NULL };
            for(int ai = 0; allow[ai]; ai++){
                size_t al = strlen(allow[ai]);
                if(plen >= al && !strcmp(p + plen - al, allow[ai])){ ok_ext = 1; break; }
            }
            if(ok_ext && plen + sizeof(g_web_dir) + 2 < sizeof(path) + sizeof(g_web_dir)){
                char full[640];
                int fn = snprintf(full, sizeof full, "%s/%s", g_web_dir, p);
                if(fn > 0 && (size_t)fn < sizeof full){
                    if(send_static(fd, full) == 0){ free(req); close(fd); return; }
                }
            }
        }
    }

    if(!strcmp(method, "GET") &&
       (!strcmp(path, "/model") || !strcmp(path, "/v1/models"))){
        if(!authorized(req, query)){
            send_json(fd, 401, "{\"error\":{\"message\":\"unauthorized: send Authorization: Bearer <key>\"}}");
            free(req); close(fd); return;
        }
        char body[4096];
        if(!g_have_mi){
            snprintf(body, sizeof body, "{\"object\":\"model\",\"id\":\"LLM-SMDX\"}");
        } else if(!strcmp(path, "/v1/models")){
            char esc[512]; json_escape(g_mi.name ? g_mi.name : "LLM-SMDX", esc, sizeof esc);
            snprintf(body, sizeof body,
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                "\"owned_by\":\"LLM-SMDX\"}]}", esc);
        } else {
            char nm[512], pp[1024], ar[128], qu[64], kv[64];
            json_escape(g_mi.name  ? g_mi.name  : "?", nm, sizeof nm);
            json_escape(g_mi.path  ? g_mi.path  : "?", pp, sizeof pp);
            json_escape(g_mi.arch  ? g_mi.arch  : "?", ar, sizeof ar);
            json_escape(g_mi.quant ? g_mi.quant : "?", qu, sizeof qu);
            json_escape(g_mi.kv_name ? g_mi.kv_name : "?", kv, sizeof kv);
            snprintf(body, sizeof body,
                "{\"object\":\"model\",\"id\":\"%s\",\"path\":\"%s\",\"arch\":\"%s\","
                "\"quant\":\"%s\",\"kv_type\":\"%s\",\"layers\":%d,\"embd\":%d,"
                "\"heads\":%d,\"kv_heads\":%d,\"ctx\":%d,\"vocab\":%d,\"file_size\":%lld}",
                nm, pp, ar, qu, kv,
                g_mi.n_layers, g_mi.n_embd, g_mi.n_heads, g_mi.n_kv_heads,
                g_mi.ctx, g_mi.vocab, g_mi.file_size);
        }
        send_json(fd, 200, body);
        free(req); close(fd); return;
    }

    if(!strcmp(method, "OPTIONS")){
        char head[] = "HTTP/1.1 204 No Content\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: *\r\n"
                      "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
                      "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(fd, head, sizeof head - 1);
        free(req); close(fd); return;
    }

    if(!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/"))){
        char body[128];
        snprintf(body, sizeof body, "{\"status\":\"ok\",\"service\":\"LLM-SMDX\"}");
        send_json(fd, 200, body);
        free(req); close(fd); return;
    }

    if(!strcmp(method, "POST") &&
       (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/completions"))){
        if(!authorized(req, query)){
            send_json(fd, 401, "{\"error\":{\"message\":\"unauthorized: send Authorization: Bearer <key>\"}}");
            free(req); close(fd); return;
        }
        if(cl <= 0){ send_json(fd, 400, "{\"error\":{\"message\":\"empty body\"}}"); free(req); close(fd); return; }
        char *body = req + hdr_end;
        char jerr[128];
        mt_json_value *j = mt_json_parse(body, jerr, sizeof jerr);
        if(!j){ send_json(fd, 400, "{\"error\":{\"message\":\"invalid JSON\"}}"); free(req); close(fd); return; }

        const char *s = mt_json_get_last_string(j, "content");
        if(!s) s = mt_json_get_string(j, "prompt");
        char prompt[8192];
        int have_prompt = 0;
        if(!s || !s[0]){
            /* no plain content/prompt: flatten the conversation so history is kept */
            int nmsg = mt_json_array_size(j, "messages");
            size_t off = 0;
            prompt[0] = 0;
            for(int i = 0; i < nmsg; i++){
                const mt_json_value *m = mt_json_array_at(j, "messages", i);
                if(!m) continue;
                const char *c = mt_json_get_string(m, "content");
                if(!c || !c[0]) continue;
                const char *r = mt_json_get_string(m, "role");
                const char *tag = (!r || !strcmp(r, "user")) ? "user" :
                                  !strcmp(r, "assistant") ? "assistant" :
                                  !strcmp(r, "system") ? "system" : "user";
                int w = snprintf(prompt + off, sizeof prompt - off, "%s: %s\n", tag, c);
                if(w < 0 || (size_t)w >= sizeof prompt - off){
                    mt_json_free(j); send_json(fd, 413, "{\"error\":{\"message\":\"prompt too large\"}}");
                    free(req); close(fd); return;
                }
                off += (size_t)w;
            }
            have_prompt = (off > 0);
        } else {
            if(strlen(s) >= sizeof prompt){
                mt_json_free(j); send_json(fd, 413, "{\"error\":{\"message\":\"prompt too large\"}}");
                free(req); close(fd); return;
            }
            strcpy(prompt, s);
            have_prompt = 1;
        }
        if(!have_prompt){
            mt_json_free(j); send_json(fd, 400, "{\"error\":{\"message\":\"no prompt/content field\"}}");
            free(req); close(fd); return;
        }

        int stream = 0, sr = mt_json_get_bool(j, "stream", &stream);
        if(sr < 0){ mt_json_free(j); send_json(fd, 400, "{\"error\":{\"message\":\"stream must be boolean\"}}"); free(req); close(fd); return; }

        int max_new = 0;
        int mr = mt_json_get_int(j, "max_tokens", &max_new);
        if(mr < 0){ mt_json_free(j); send_json(fd, 400, "{\"error\":{\"message\":\"max_tokens must be an integer\"}}"); free(req); close(fd); return; }
        if(mr == 0){
            int npr = mt_json_get_int(j, "n_predict", &max_new);
            if(npr < 0){ mt_json_free(j); send_json(fd, 400, "{\"error\":{\"message\":\"n_predict must be an integer\"}}"); free(req); close(fd); return; }
        }
        if(max_new <= 0) max_new = 512;
        if(max_new > 8192) max_new = 8192;
        mt_json_free(j);

        char *out = (char*)calloc(1, 1 << 16);
        if(!out){ send_json(fd, 500, "{\"error\":{\"message\":\"oom\"}}"); free(req); close(fd); return; }
        int is_chat = !strcmp(path, "/v1/chat/completions");
        sse_ctx sc; sc.fd = fd; sc.is_chat = is_chat;
        if(stream) sse_headers(fd);
        double tps = 0.0;
        int ntok = 0;
        if(g_fn) ntok = g_fn(g_ud, prompt, max_new, out, 1 << 16,
                             stream ? sse_emit : NULL, stream ? (void*)&sc : NULL, &tps);
        if(ntok == MT_CLI_HTTP_BUSY || ntok < 0){
            /* 队列等待超时：503 + Retry-After，让客户端退避而不是无限挂着 */
            const char *msg = (ntok == MT_CLI_HTTP_BUSY)
                ? "server busy: queue wait timed out" : "generation failed (context full?)";
            if(stream){
                char ev[512];
                int el = snprintf(ev, sizeof ev,
                    "data: {\"error\":{\"message\":\"%s\"}}\n\n", msg);
                if(el > 0 && el < (int)sizeof ev) sse_chunk(fd, ev, el);
                sse_chunk(fd, "data: [DONE]\n\n", (int)sizeof("data: [DONE]\n\n") - 1);
                send_all(fd, "0\r\n\r\n", 5);
            } else if(ntok == MT_CLI_HTTP_BUSY){
                const char *b = "{\"error\":{\"message\":\"server busy: queue wait timed out\"}}";
                char hd[256];
                int hn = snprintf(hd, sizeof hd,
                    "HTTP/1.1 503 Service Unavailable\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: %d\r\n"
                    "Retry-After: 1\r\n"
                    "Connection: close\r\n\r\n", (int)strlen(b));
                send_all(fd, hd, (size_t)hn); send_all(fd, b, (int)strlen(b));
            } else {
                send_json(fd, 500, "{\"error\":{\"message\":\"generation failed (context full?)\"}}");
            }
            free(out); free(req); close(fd); return;
        }

        if(stream){
            sse_finish(fd, is_chat, ntok, tps);
            free(out); free(req); close(fd); return;
        }

        char *esc = (char*)calloc(1, 1 << 19);
        char *resp = (char*)calloc(1, 1 << 19);
        if(!esc || !resp){ free(esc); free(resp); free(out); free(req); close(fd); return; }
        json_escape(out, esc, 1 << 19);

        long now = (long)time(NULL);
        /* hitting the token budget means truncated, not a natural stop */
        const char *fin = (ntok >= max_new) ? "length" : "stop";
        if(is_chat){
            snprintf(resp, 1 << 19,
                "{\"id\":\"llm-smdx-chatcmpl-%ld\",\"object\":\"chat.completion\",\"created\":%ld,"
                "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"message\":"
                "{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"completion_tokens\":%d,\"total_tokens\":%d,\"tokens_per_second\":%.2f}}",
                now, now, esc, fin, ntok, ntok, tps);
        } else {
            snprintf(resp, 1 << 19,
                "{\"id\":\"llm-smdx-textcmpl-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
                "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                "\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"completion_tokens\":%d,\"total_tokens\":%d,\"tokens_per_second\":%.2f}}",
                now, now, esc, fin, ntok, ntok, tps);
        }
        send_json(fd, 200, resp);
        free(esc); free(resp); free(out);
        free(req); close(fd); return;
    }

    send_json(fd, 404, "{\"error\":{\"message\":\"use POST /v1/chat/completions or /v1/completions\"}}");
    free(req);
    close(fd);
}

static void *conn_thread(void *p){
    handle_conn((int)(intptr_t)p);
    return NULL;
}

static void *srv_thread(void *arg){
    int port = (int)(intptr_t)arg;
    signal(SIGPIPE, SIG_IGN);    

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if(srv < 0) return NULL;
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)port);
    if(bind(srv, (struct sockaddr*)&a, sizeof a) != 0){
        perror("[http] bind");
        close(srv);
        return NULL;
    }
    if(listen(srv, 8) != 0){
        perror("[http] listen");
        close(srv);
        return NULL;
    }
    fprintf(stderr, "[http] listening on 127.0.0.1:%d (shared context, auth: %s)\n",
            port, (g_key && g_key[0]) ? "Bearer key required" : "off - local use only");
    while(1){
        int fd = accept(srv, NULL, NULL);
        if(fd < 0) continue;
        /* 每连接一线程：慢请求不再堵住 accept，并发进来的请求在生成锁上排队 */
        pthread_t th;
        if(pthread_create(&th, NULL, conn_thread, (void*)(intptr_t)fd) == 0) pthread_detach(th);
        else handle_conn(fd);
    }
    return NULL;
}

int mt_cli_http_start(int port, mt_cli_http_gen_fn fn, void *ud,
                      const mt_cli_http_model *mi, const char *api_key){
    if(port <= 0 || port > 65535) return -1;
    g_fn = fn; g_ud = ud;
    if(mi){ g_mi = *mi; g_have_mi = 1; }
    g_key = api_key;
    pthread_t th;
    if(pthread_create(&th, NULL, srv_thread, (void*)(intptr_t)port) != 0) return -2;
    pthread_detach(th);
    return 0;
}
