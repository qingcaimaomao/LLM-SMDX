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

static mt_cli_http_gen_fn g_fn = NULL;
static void *g_ud = NULL;
static mt_cli_http_model g_mi;
static int  g_have_mi = 0;
static const char *g_key = NULL;    

 

 

static int json_last_str(const char *json, const char *key, char *out, int cap){
    char pat[72];
    snprintf(pat, sizeof pat, "\"%s\"", key);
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
    while(*q && *q != '"' && n < cap - 1){
        if(*q == '\\' && q[1]){
            q++;
            switch(*q){
            case 'n': out[n++] = '\n'; break;
            case 't': out[n++] = '\t'; break;
            case 'r': out[n++] = '\r'; break;
            case 'b': out[n++] = '\b'; break;
            case 'f': out[n++] = '\f'; break;
            case '"': out[n++] = '"';  break;
            case '\\': out[n++] = '\\'; break;
            case '/': out[n++] = '/';  break;
            case 'u': {
                unsigned v = 0;
                for(int i = 0; i < 4 && q[1]; i++){
                    q++;
                    char c = *q;
                    if(c >= '0' && c <= '9') v = v*16u + (unsigned)(c - '0');
                    else if(c >= 'a' && c <= 'f') v = v*16u + (unsigned)(c - 'a' + 10);
                    else if(c >= 'A' && c <= 'F') v = v*16u + (unsigned)(c - 'A' + 10);
                }
                 
                if(v < 0x80){ out[n++] = (char)v; }
                else if(v >= 0x4e00 && v <= 0x9fff && n + 3 < cap){
                    out[n++] = (char)(0xE0 | (v >> 12));
                    out[n++] = (char)(0x80 | ((v >> 6) & 0x3F));
                    out[n++] = (char)(0x80 | (v & 0x3F));
                } else if(n + 2 < cap){
                     
                    out[n++] = '?';
                }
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

static int json_int(const char *json, const char *key, int dflt){
    char pat[72];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if(!p) return dflt;
    p += strlen(pat);
    while(*p && *p != ':') p++;
    if(*p != ':') return dflt;
    p++;
    while(*p == ' ' || *p == '\t') p++;
    if(*p < '0' || *p > '9') return dflt;
    return (int)strtol(p, NULL, 10);
}

static void json_escape(const char *s, char *out, int cap){
    int n = 0;
    for(; *s && n < cap - 8; s++){
        unsigned char c = (unsigned char)*s;
        if(c == '"' || c == '\\'){
            out[n++] = '\\'; out[n++] = (char)c;
        } else if(c == '\n'){ out[n++] = '\\'; out[n++] = 'n'; }
        else if(c == '\r'){ out[n++] = '\\'; out[n++] = 'r'; }
        else if(c == '\t'){ out[n++] = '\\'; out[n++] = 't'; }
        else if(c < 0x20){   }
        else out[n++] = (char)c;
    }
    out[n] = 0;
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
    send(fd, head, (size_t)hl, 0);
    send(fd, body, strlen(body), 0);
}

 
static char *req_body(char *req, size_t len){
    char *p = strstr(req, "\r\n\r\n");
    if(!p) return NULL;
    p += 4;
    if((size_t)(p - req) >= len) return NULL;
    return p;
}

 

static int authorized(const char *req, const char *path){
    if(!g_key || !g_key[0]) return 1;
    const char *a = strcasestr(req, "authorization:");
    if(a){
        a += strlen("authorization:");
        while(*a == ' ' || *a == '\t') a++;
        if(!strncasecmp(a, "Bearer ", 7)){
            a += 7;
            const char *e = a;
            while(*e && *e != '\r' && *e != '\n' && *e != ' ') e++;
            if((size_t)(e - a) == strlen(g_key) && !memcmp(a, g_key, (size_t)(e - a))) return 1;
        }
    }
    const char *q = strstr(path, "key=");
    if(q){
        q += 4;
        const char *e = q;
        while(*e && *e != '&' && *e != ' ') e++;
        if((size_t)(e - q) == strlen(g_key) && !memcmp(q, g_key, (size_t)(e - q))) return 1;
    }
    return 0;
}

static void handle_conn(int fd){
    char *req = calloc(1, 1 << 16);        
    if(!req){ close(fd); return; }
    int total = 0;
    while(total < (1 << 16) - 1){
        int r = (int)recv(fd, req + total, (size_t)((1 << 16) - 1 - total), 0);
        if(r <= 0) break;
        total += r;
        if(strstr(req, "\r\n\r\n") && !strcasestr(req, "content-length")) break;
        char *h = strstr(req, "\r\n\r\n");
        if(h){
            int want = 0;
            char *cl = strcasestr(req, "content-length:");
            if(cl) want = atoi(cl + 15);
            if(total >= (int)(h - req) + 4 + want) break;
        }
    }
    req[total] = 0;

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);

    if(!strcmp(method, "GET") &&
       (!strcmp(path, "/model") || !strcmp(path, "/v1/models"))){
        if(!authorized(req, path)){
            send_json(fd, 401, "{\"error\":\"unauthorized: send Authorization: Bearer <key>\"}");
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
        send(fd, head, sizeof head - 1, 0);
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
        if(!authorized(req, path)){
            send_json(fd, 401, "{\"error\":\"unauthorized: send Authorization: Bearer <key>\"}");
            free(req); close(fd); return;
        }
        char *body = req_body(req, (size_t)total);
        if(!body){ send_json(fd, 400, "{\"error\":\"empty body\"}"); free(req); close(fd); return; }

        char prompt[4096];
        if(!json_last_str(body, "content", prompt, sizeof prompt) &&
           !json_last_str(body, "prompt", prompt, sizeof prompt)){
            send_json(fd, 400, "{\"error\":\"no prompt/content field\"}");
            free(req); close(fd); return;
        }

        int max_new = json_int(body, "max_tokens", -1);
        if(max_new < 0) max_new = json_int(body, "n_predict", -1);
        if(max_new <= 0) max_new = 512;

        char *out = calloc(1, 1 << 16);
        if(!out){ send_json(fd, 500, "{\"error\":\"oom\"}"); free(req); close(fd); return; }
        int ntok = 0;
        if(g_fn) ntok = g_fn(g_ud, prompt, max_new, out, 1 << 16);
        if(ntok < 0){
            send_json(fd, 500, "{\"error\":\"generation failed (context full?)\"}");
            free(out); free(req); close(fd); return;
        }

        char *esc = calloc(1, 1 << 17);
        char *resp = calloc(1, 1 << 17);
        if(!esc || !resp){ free(out); free(req); close(fd); return; }
        json_escape(out, esc, 1 << 17);

        long now = (long)time(NULL);
        if(!strcmp(path, "/v1/chat/completions")){
            snprintf(resp, 1 << 17,
                "{\"id\":\"llm-smdx-chatcmpl-%ld\",\"object\":\"chat.completion\",\"created\":%ld,"
                "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"message\":"
                "{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"completion_tokens\":%d,\"total_tokens\":%d}}",
                now, now, esc, ntok, ntok);
        } else {
            snprintf(resp, 1 << 17,
                "{\"id\":\"llm-smdx-textcmpl-%ld\",\"object\":\"text_completion\",\"created\":%ld,"
                "\"model\":\"LLM-SMDX\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"completion_tokens\":%d,\"total_tokens\":%d}}",
                now, now, esc, ntok, ntok);
        }
        send_json(fd, 200, resp);
        free(esc); free(resp); free(out);
        free(req); close(fd); return;
    }

    send_json(fd, 400, "{\"error\":\"use POST /v1/chat/completions or /v1/completions\"}");
    free(req);
    close(fd);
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
    a.sin_addr.s_addr = htonl(INADDR_ANY);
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
    fprintf(stderr, "[http] listening on 0.0.0.0:%d (shared context, auth: %s)\n",
            port, (g_key && g_key[0]) ? "Bearer key required" : "off - local use only");
    while(1){
        int fd = accept(srv, NULL, NULL);
        if(fd < 0) continue;
        handle_conn(fd);        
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
