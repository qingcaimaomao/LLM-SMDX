/* mt_http_proxy.c
 * SMDX 并行代理：把 N 个 llm-smdx-http worker 聚合成单一 OpenAI 兼容端点。
 * 每个 worker 独立加载模型、独立生成锁；代理按最少在途请求分发，SSE 流式透传。
 * 用法: mt_http_proxy -port 10250 -backends 127.0.0.1:10301,127.0.0.1:10302 ...
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#include <ctype.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <stdint.h>

#define MAX_BACKENDS 64
#define REQ_CAP      (4 << 20)

typedef struct {
    char   host[64];
    int    port;
    int    inflight;
    long long served;
} backend_t;

static backend_t g_be[MAX_BACKENDS];
static int g_nbe = 0;

static int send_all(int fd, const char *buf, size_t len){
    while(len > 0){
        ssize_t w = send(fd, buf, len, MSG_NOSIGNAL);
        if(w < 0 && errno == EINTR) continue;
        if(w <= 0) return -1;
        buf += w; len -= (size_t)w;
    }
    return 0;
}

static int parse_backends(const char *s){
    if(!s || !*s) return -1;
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s", s);
    char *save = NULL;
    char *tok = strtok_r(tmp, ",", &save);
    while(tok && g_nbe < MAX_BACKENDS){
        char *colon = strrchr(tok, ':');
        if(!colon) { tok = strtok_r(NULL, ",", &save); continue; }
        *colon = 0;
        snprintf(g_be[g_nbe].host, sizeof g_be[g_nbe].host, "%s", tok);
        g_be[g_nbe].port = atoi(colon + 1);
        if(g_be[g_nbe].port <= 0 || g_be[g_nbe].port > 65535){
            tok = strtok_r(NULL, ",", &save); continue;
        }
        g_be[g_nbe].inflight = 0;
        g_be[g_nbe].served = 0;
        g_nbe++;
        tok = strtok_r(NULL, ",", &save);
    }
    return g_nbe > 0 ? 0 : -1;
}

/* 选在途请求最少的后端；相同则轮询打散 */
static int pick_backend(void){
    static unsigned long rr = 0;
    int best = 0;
    int bv = g_be[0].inflight;
    unsigned long start = __atomic_fetch_add(&rr, 1, __ATOMIC_RELAXED) % (unsigned long)g_nbe;
    for(int k = 0; k < g_nbe; k++){
        int i = (int)((start + (unsigned long)k) % (unsigned long)g_nbe);
        int v = __atomic_load_n(&g_be[i].inflight, __ATOMIC_RELAXED);
        if(v < bv){ bv = v; best = i; }
    }
    __atomic_fetch_add(&g_be[best].inflight, 1, __ATOMIC_RELAXED);
    return best;
}

static int connect_backend(backend_t *b){
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if(fd < 0) return -1;
    struct timeval tv = { .tv_sec = 5, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)b->port);
    if(inet_pton(AF_INET, b->host, &a.sin_addr) != 1){ close(fd); return -1; }
    if(connect(fd, (struct sockaddr*)&a, sizeof a) != 0){ close(fd); return -1; }
    int nd = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd);
    struct timeval z = {0,0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &z, sizeof z);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &z, sizeof z);
    return fd;
}

/* 把后端响应流式回传客户端；Content-Length 模式与 SSE/chunked 模式都支持 */
static void pump(int cfd, int bfd){
    char buf[8192];
    while(1){
        ssize_t n = recv(bfd, buf, sizeof buf, 0);
        if(n < 0 && errno == EINTR) continue;
        if(n <= 0) break;
        if(send_all(cfd, buf, (size_t)n) != 0) break;
    }
}

static void health_json(int cfd){
    char body[4096];
    int n = snprintf(body, sizeof body, "{\"status\":\"ok\",\"engine\":\"smdx-proxy\",\"workers\":[");
    for(int i = 0; i < g_nbe; i++){
        int inf = __atomic_load_n(&g_be[i].inflight, __ATOMIC_RELAXED);
        long long sv = __atomic_load_n(&g_be[i].served, __ATOMIC_RELAXED);
        n += snprintf(body + n, sizeof body - (size_t)n,
                      "%s{\"host\":\"%s\",\"port\":%d,\"inflight\":%d,\"served\":%lld}",
                      i ? "," : "", g_be[i].host, g_be[i].port, inf, sv);
    }
    n += snprintf(body + n, sizeof body - (size_t)n, "]}");
    char hdr[256];
    int hn = snprintf(hdr, sizeof hdr,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", n);
    send_all(cfd, hdr, (size_t)hn);
    send_all(cfd, body, (size_t)n);
}

static void *conn_main(void *p){
    int cfd = (int)(intptr_t)p;
    int nd = 1; setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd);
    size_t cap = 8192;
    char *req = (char*)malloc(cap + 1);
    if(!req){ close(cfd); return NULL; }
    size_t total = 0; req[0] = 0;
    int hdr_end = -1; long long cl = -1;
    while(total < cap - 1){
        size_t want = cap - total;
        ssize_t r = recv(cfd, req + total, want, 0);
        if(r < 0 && errno == EINTR) continue;
        if(r <= 0) break;
        total += (size_t)r; req[total] = 0;
        if(hdr_end < 0){
            char *p2 = strstr(req, "\r\n\r\n");
            if(p2){
                hdr_end = (int)(p2 - req) + 4;
                char *cv = strcasestr(req, "Content-Length:");
                if(cv && cv < p2){
                    cv += 15; while(*cv == ' ' || *cv == '\t') cv++;
                    cl = strtoll(cv, NULL, 10);
                }
            }
        }
        if(hdr_end > 0 && cl >= 0 && total >= (size_t)hdr_end + (size_t)cl) break;
        if(hdr_end > 0 && cl < 0) break; /* GET / no body */
        if(total == cap - 1){
            if(cap * 2 > REQ_CAP) break;
            cap *= 2; char *np = realloc(req, cap + 1);
            if(!np){ free(req); close(cfd); return NULL; }
            req = np;
        }
    }
    if(total == 0){ free(req); close(cfd); return NULL; }

    char method[16] = {0}, path[512] = {0};
    if(sscanf(req, "%15s %511s", method, path) != 2){
        free(req); close(cfd); return NULL;
    }
    char *qm = strchr(path, '?'); if(qm) *qm = 0;

    if(!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/"))){
        health_json(cfd);
        free(req); close(cfd); return NULL;
    }
    if(!strcmp(method, "OPTIONS")){
        static const char opt[] =
            "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(cfd, opt, sizeof opt - 1);
        free(req); close(cfd); return NULL;
    }

    int bi = pick_backend();
    backend_t *b = &g_be[bi];
    int bfd = connect_backend(b);
    if(bfd < 0){
        static const char e[] =
            "HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: 43\r\n"
            "Connection: close\r\n\r\n{\"error\":{\"message\":\"no backend\"}}";
        send_all(cfd, e, sizeof e - 1);
    } else {
        send_all(bfd, req, total);
        pump(cfd, bfd);
        close(bfd);
        __atomic_add_fetch(&b->served, 1, __ATOMIC_RELAXED);
    }
    __atomic_sub_fetch(&b->inflight, 1, __ATOMIC_RELAXED);
    free(req);
    shutdown(cfd, SHUT_RDWR);
    close(cfd);
    return NULL;
}

int main(int argc, char **argv){
    const char *host = "127.0.0.1";
    int port = 10250;
    const char *blist = NULL;
    for(int i = 1; i < argc; i++){
        if(!strcmp(argv[i], "-port") && i+1 < argc) port = atoi(argv[++i]);
        else if(!strcmp(argv[i], "-host") && i+1 < argc) host = argv[++i];
        else if(!strcmp(argv[i], "-backends") && i+1 < argc) blist = argv[++i];
        else if(!strcmp(argv[i], "-h")){
            fprintf(stderr, "usage: mt_http_proxy -port 10250 -backends host:port,host:port\n");
            return 0;
        }
    }
    if(port <= 0 || port > 65535){ fprintf(stderr, "bad -port\n"); return 2; }
    if(parse_backends(blist) != 0){ fprintf(stderr, "bad -backends\n"); return 2; }

    signal(SIGPIPE, SIG_IGN);
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if(srv < 0){ perror("socket"); return 1; }
    int one = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
    if(inet_pton(AF_INET, host, &a.sin_addr) != 1){ fprintf(stderr, "bad -host\n"); return 2; }
    if(bind(srv, (struct sockaddr*)&a, sizeof a) != 0){ perror("bind"); return 1; }
    if(listen(srv, 128) != 0){ perror("listen"); return 1; }

    fprintf(stderr, "[smdx-proxy] :%d -> %d backend(s):\n", port, g_nbe);
    for(int i = 0; i < g_nbe; i++)
        fprintf(stderr, "  [%d] %s:%d\n", i, g_be[i].host, g_be[i].port);

    while(1){
        int fd = accept(srv, NULL, NULL);
        if(fd < 0){ if(errno == EINTR) continue; continue; }
        pthread_t th;
        if(pthread_create(&th, NULL, conn_main, (void*)(intptr_t)fd) == 0) pthread_detach(th);
        else close(fd);
    }
    close(srv);
    return 0;
}
