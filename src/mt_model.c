/*
 * llm-smdx-model - model downloader for LLM-SMDX
 *
 * Hand-written HTTPS client (OpenSSL), no libcurl. Resolves a 3-level alias
 * chain from an official server, then downloads the final file with
 * multi-threaded ranged requests and resumable .part files into ./model.
 *
 * Usage:
 *   llm-smdx-model [-t N] [-k] [-o DIR] [LEVEL1[/LEVEL2]]
 *
 * Env:
 *   LLM_MODEL_BASE      override base url (default https://qingcai.l2.ink/llmmodel/)
 *   LLM_MODEL_INSECURE  1 to skip TLS certificate verification
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <openssl/ssl.h>
#include <openssl/err.h>
#include <openssl/x509v3.h>

typedef struct {
    char scheme[16];
    char host[256];
    int  port;
    char path[2048];
    int  tls;
} Url;

static void url_init(Url *u) { memset(u, 0, sizeof(*u)); }

static int url_parse(const char *s, Url *u)
{
    url_init(u);
    if (!s || !*s) return -1;
    const char *p = s;
    const char *sep = strstr(s, "://");
    if (sep) {
        size_t n = (size_t)(sep - s);
        if (n == 0 || n >= sizeof(u->scheme)) return -1;
        memcpy(u->scheme, s, n); u->scheme[n] = 0;
        if (!strcasecmp(u->scheme, "https")) { u->tls = 1; u->port = 443; }
        else if (!strcasecmp(u->scheme, "http")) { u->tls = 0; u->port = 80; }
        else return -1;
        p = sep + 3;
    } else {
        u->tls = 0; u->port = 80;
        strcpy(u->scheme, "http");
    }
    const char *q = p;
    while (*q && *q != '/' && *q != '?' && *q != '#') q++;
    size_t hn = (size_t)(q - p);
    if (!hn) return -1;
    const char *at = memchr(p, '@', hn);
    if (at) { hn -= (size_t)(at - p + 1); p = at + 1; }
    char hostbuf[512];
    if (hn == 0 || hn >= sizeof(hostbuf)) return -1;
    memcpy(hostbuf, p, hn); hostbuf[hn] = 0;
    if (hostbuf[0] == '[') {
        char *e = strchr(hostbuf, ']');
        if (!e) return -1;
        *e = 0;
        snprintf(u->host, sizeof(u->host), "%s", hostbuf + 1);
        e++;
        if (*e == ':') u->port = atoi(e + 1);
    } else {
        char *col = strrchr(hostbuf, ':');
        if (col && *(col + 1)) {
            char *d = col + 1; int numeric = 1;
            for (; *d; d++) if (*d < '0' || *d > '9') { numeric = 0; break; }
            if (numeric) { *col = 0; u->port = atoi(col + 1); }
        }
        snprintf(u->host, sizeof(u->host), "%s", hostbuf);
    }
    if (!u->port) u->port = u->tls ? 443 : 80;
    if (*q == '/' ) {
        size_t pn = strlen(q);
        if (pn >= sizeof(u->path)) return -1;
        memcpy(u->path, q, pn + 1);
    } else {
        u->path[0] = '/'; u->path[1] = 0;
    }
    return 0;
}

static void url_str(const Url *u, char *out, size_t cap)
{
    if ((u->tls && u->port != 443) || (!u->tls && u->port != 80))
        snprintf(out, cap, "%s://%s:%d%s", u->tls ? "https" : "http", u->host, u->port, u->path);
    else
        snprintf(out, cap, "%s://%s%s", u->tls ? "https" : "http", u->host, u->path);
}

static void url_join(const Url *base, const char *rel, Url *out)
{
    if (strstr(rel, "://")) { url_parse(rel, out); return; }
    if (rel[0] == '/' && rel[1] == '/') {
        char tmp[2048];
        snprintf(tmp, sizeof(tmp), "%s:%s", base->tls ? "https" : "http", rel);
        url_parse(tmp, out);
        return;
    }
    *out = *base;
    if (!rel || !*rel) return;
    if (rel[0] == '?') {
        snprintf(out->path, sizeof(out->path), "%s%s", base->path, rel);
        return;
    }
    if (rel[0] == '/') {
        snprintf(out->path, sizeof(out->path), "%s", rel);
        return;
    }
    char dir[2048];
    snprintf(dir, sizeof(dir), "%s", base->path);
    char *slash = strrchr(dir, '/');
    if (slash) *(slash + 1) = 0; else dir[0] = 0;
    snprintf(out->path, sizeof(out->path), "%s%s", dir, rel);
}

static char *url_basename(const char *url)
{
    Url u;
    if (url_parse(url, &u)) return strdup("model.bin");
    const char *p = strrchr(u.path, '/');
    p = p ? p + 1 : u.path;
    size_t n = strlen(p);
    char *q = strchr(p, '?');
    if (q) n = (size_t)(q - p);
    if (!n) return strdup("model.bin");
    char *out = malloc(n + 1);
    memcpy(out, p, n); out[n] = 0;
    return out;
}

static SSL_CTX *g_ctx = NULL;
static int g_insecure = 1;

static int ssl_init(void)
{
    const SSL_METHOD *m = TLS_client_method();
    g_ctx = SSL_CTX_new(m);
    if (!g_ctx) return -1;
    SSL_CTX_set_options(g_ctx, SSL_OP_NO_SSLv2 | SSL_OP_NO_SSLv3);
    static const unsigned char alpn[] = { 8, 'h','t','t','p','/','1','.','1' };
    SSL_CTX_set_alpn_protos(g_ctx, alpn, sizeof(alpn));
    if (!g_insecure) {
        SSL_CTX_set_verify(g_ctx, SSL_VERIFY_PEER, NULL);
        SSL_CTX_set_default_verify_paths(g_ctx);
    } else {
        SSL_CTX_set_verify(g_ctx, SSL_VERIFY_NONE, NULL);
    }
    return 0;
}

typedef struct { int fd; SSL *ssl; } Conn;

static void conn_close(Conn *c)
{
    if (c->ssl) { SSL_shutdown(c->ssl); SSL_free(c->ssl); c->ssl = NULL; }
    if (c->fd >= 0) { close(c->fd); c->fd = -1; }
}

static int conn_open(Conn *c, const Url *u)
{
    memset(c, 0, sizeof(*c)); c->fd = -1;
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char pstr[16]; snprintf(pstr, sizeof(pstr), "%d", u->port);
    if (getaddrinfo(u->host, pstr, &hints, &res)) return -1;
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = { 20, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return -1;
    c->fd = fd;
    if (u->tls) {
        c->ssl = SSL_new(g_ctx);
        if (!c->ssl) { conn_close(c); return -1; }
        SSL_set_fd(c->ssl, fd);
        SSL_set_tlsext_host_name(c->ssl, u->host);
        if (!g_insecure) SSL_set1_host(c->ssl, u->host);
        if (SSL_connect(c->ssl) != 1) { conn_close(c); return -1; }
    }
    return 0;
}

static int c_read(Conn *c, void *buf, size_t n)
{
    if (c->ssl) {
        for (;;) {
            int r = SSL_read(c->ssl, buf, (int)(n > INT_MAX ? INT_MAX : n));
            if (r > 0) return r;
            int e = SSL_get_error(c->ssl, r);
            if (e == SSL_ERROR_WANT_READ || e == SSL_ERROR_WANT_WRITE) {
                struct pollfd p = { c->fd, (short)(e == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT), 0 };
                if (poll(&p, 1, 20000) > 0) continue;
                return -1;
            }
            return -1;
        }
    }
    return (int)recv(c->fd, buf, n, 0);
}

static int c_write(Conn *c, const void *buf, size_t n)
{
    size_t off = 0;
    while (off < n) {
        int r;
        if (c->ssl) {
            r = SSL_write(c->ssl, (const char *)buf + off, (int)(n - off));
            if (r <= 0) {
                int e = SSL_get_error(c->ssl, r);
                if (e == SSL_ERROR_WANT_WRITE || e == SSL_ERROR_WANT_READ) continue;
                return -1;
            }
        } else {
            r = (int)send(c->fd, (const char *)buf + off, n - off, 0);
            if (r <= 0) return -1;
        }
        off += (size_t)r;
    }
    return (int)off;
}

typedef struct { Conn *c; unsigned char buf[8192]; int pos, len; } Buf;

static int bgetc(Buf *b)
{
    if (b->pos >= b->len) {
        int r = c_read(b->c, b->buf, sizeof(b->buf));
        if (r <= 0) return -1;
        b->len = r; b->pos = 0;
    }
    return b->buf[b->pos++];
}

static int bread_line(Buf *b, char *out, size_t cap)
{
    size_t n = 0; int ch;
    while ((ch = bgetc(b)) >= 0) {
        if (ch == '\n') break;
        if (ch != '\r' && n + 1 < cap) out[n++] = (char)ch;
    }
    out[n] = 0;
    return ch < 0 ? -1 : (int)n;
}

typedef int (*body_cb)(void *user, const char *buf, size_t len);

static int b_read_body(Buf *b, long long len, int chunked, body_cb cb, void *user)
{
    unsigned char tmp[16384];
    if (chunked) {
        for (;;) {
            char line[128];
            if (bread_line(b, line, sizeof(line)) < 0) return -1;
            char *semi = strchr(line, ';'); if (semi) *semi = 0;
            char *p = line; while (*p == ' ' || *p == '\t') p++;
            unsigned long long sz = strtoull(p, NULL, 16);
            if (sz == 0) {
                for (;;) { char t[512]; int r = bread_line(b, t, sizeof(t)); if (r < 0 || r == 0) break; }
                return 0;
            }
            long long left = (long long)sz;
            while (left > 0) {
                if (b->pos < b->len) {
                    size_t av = (size_t)(b->len - b->pos);
                    if ((long long)av > left) av = (size_t)left;
                    if (cb && cb(user, (char *)b->buf + b->pos, av) != 0) return -2;
                    b->pos += (int)av; left -= (long long)av;
                } else {
                    int want = (left < (long long)sizeof(tmp)) ? (int)left : (int)sizeof(tmp);
                    int r = c_read(b->c, tmp, (size_t)want);
                    if (r <= 0) return -1;
                    if (cb && cb(user, (char *)tmp, (size_t)r) != 0) return -2;
                    left -= r;
                }
            }
            char crlf[16]; bread_line(b, crlf, sizeof(crlf));
        }
    }
    long long remain = len;
    for (;;) {
        if (remain == 0) return 0;
        if (b->pos < b->len) {
            size_t av = (size_t)(b->len - b->pos);
            if (remain > 0 && (long long)av > remain) av = (size_t)remain;
            if (cb && cb(user, (char *)b->buf + b->pos, av) != 0) return -2;
            b->pos += (int)av;
            if (remain > 0) remain -= (long long)av;
        } else {
            int r = c_read(b->c, tmp, sizeof(tmp));
            if (r <= 0) { return remain > 0 ? -1 : 0; }
            size_t use = (size_t)r;
            if (remain > 0 && (long long)use > remain) use = (size_t)remain;
            if (cb && cb(user, (char *)tmp, use) != 0) return -2;
            b->pos = b->len;
            if (remain > 0) remain -= (long long)use;
            if ((long long)use < r && remain > 0) {
            }
        }
    }
}

typedef struct {
    int   status;
    long long content_length;
    long long cr_start, cr_end, cr_total;
    char  location[1024];
    int   chunked;
    int   have_range;
} HttpResp;

static int fetch(const char *urlstr, const char *range, HttpResp *resp,
                 body_cb cb, void *user, int depth)
{
    if (depth > 10) return -1;
    Url u;
    if (url_parse(urlstr, &u)) return -1;
    char hostport[512];
    if ((u.tls && u.port != 443) || (!u.tls && u.port != 80))
        snprintf(hostport, sizeof(hostport), "%s:%d", u.host, u.port);
    else
        snprintf(hostport, sizeof(hostport), "%s", u.host);

    Conn c;
    if (conn_open(&c, &u)) return -1;
    char req[4096];
    int n = snprintf(req, sizeof(req),
        "GET %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "User-Agent: Mozilla/5.0 (Linux; Android 12) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36\r\n"
        "Accept: */*\r\n"
        "Connection: close\r\n", u.path, hostport);
    if (range && *range) n += snprintf(req + n, sizeof(req) - n, "Range: bytes=%s\r\n", range);
    n += snprintf(req + n, sizeof(req) - n, "\r\n");
    if (c_write(&c, req, (size_t)n) != n) { conn_close(&c); return -1; }

    Buf b; memset(&b, 0, sizeof(b)); b.c = &c;
    char line[2048];
    if (bread_line(&b, line, sizeof(line)) < 0) { conn_close(&c); return -1; }
    int status = 0;
    if (sscanf(line, "HTTP/%*15s %d", &status) != 1) { conn_close(&c); return -1; }

    memset(resp, 0, sizeof(*resp));
    resp->content_length = -1;
    resp->status = status;
    for (;;) {
        int r = bread_line(&b, line, sizeof(line));
        if (r < 0 || r == 0) break;
        char *col = strchr(line, ':');
        if (!col) continue;
        *col = 0;
        char *val = col + 1;
        while (*val == ' ' || *val == '\t') val++;
        if (!strcasecmp(line, "Content-Length")) resp->content_length = atoll(val);
        else if (!strcasecmp(line, "Transfer-Encoding") && strcasestr(val, "chunked")) resp->chunked = 1;
        else if (!strcasecmp(line, "Location")) snprintf(resp->location, sizeof(resp->location), "%s", val);
        else if (!strcasecmp(line, "Accept-Ranges") && strcasestr(val, "bytes")) resp->have_range = 1;
        else if (!strcasecmp(line, "Content-Range")) {
            char *p = val; while (*p == ' ') p++;
            if (!strncasecmp(p, "bytes", 5)) {
                p += 5; while (*p == ' ') p++;
                char *dash = strchr(p, '-'), *slash = strchr(p, '/');
                if (dash && slash) {
                    resp->cr_start = atoll(p);
                    resp->cr_end = atoll(dash + 1);
                    resp->cr_total = atoll(slash + 1);
                    if (resp->cr_total > 0) resp->have_range = 1;
                }
            }
        }
    }

    if (status >= 300 && status < 400 && resp->location[0]) {
        Url nu;
        if (strstr(resp->location, "://")) url_parse(resp->location, &nu);
        else if (resp->location[0] == '/' && resp->location[1] == '/') {
            char tmp[2048];
            snprintf(tmp, sizeof(tmp), "%s:%s", u.tls ? "https" : "http", resp->location);
            url_parse(tmp, &nu);
        } else url_join(&u, resp->location, &nu);
        char next[2048]; url_str(&nu, next, sizeof(next));
        conn_close(&c);
        return fetch(next, range, resp, cb, user, depth + 1);
    }

    int br = 0;
    if (status == 200 || status == 206)
        br = b_read_body(&b, resp->content_length, resp->chunked, cb, user);
    else
        b_read_body(&b, resp->content_length, resp->chunked, NULL, NULL);
    conn_close(&c);
    if (br == -2) return -2;
    if (br < 0) return -1;
    if (status < 200 || status >= 300) return -1;
    return 0;
}

typedef struct { char *data; size_t len, cap; } StrBuf;

static int sb_cb(void *user, const char *buf, size_t n)
{
    StrBuf *s = user;
    if (s->len + n + 1 > s->cap) {
        size_t nc = s->cap ? s->cap : 1024;
        while (nc < s->len + n + 1) nc *= 2;
        char *p = realloc(s->data, nc);
        if (!p) return -2;
        s->data = p; s->cap = nc;
    }
    memcpy(s->data + s->len, buf, n);
    s->len += n; s->data[s->len] = 0;
    return 0;
}

static char *fetch_text(const char *url)
{
    HttpResp r; StrBuf s = {0};
    int rc = fetch(url, NULL, &r, sb_cb, &s, 0);
    if (rc) { free(s.data); return NULL; }
    if (!s.data) s.data = calloc(1, 1);
    return s.data;
}

typedef struct { char key[256]; char val[512]; } Alias;

static int alias_parse(const char *text, Alias *a, int max)
{
    int n = 0;
    if (!text) return 0;
    const char *p = text;
    while (*p && n < max) {
        char line[1024]; size_t k = 0;
        while (*p && *p != '\n' && k < sizeof(line) - 1) line[k++] = *p++;
        if (*p == '\n') p++;
        line[k] = 0;
        char *t = line;
        while (*t == ' ' || *t == '\t') t++;
        if (!*t || *t == '#' || *t == ';') continue;
        char *eq = strchr(t, '=');
        if (!eq) continue;
        *eq = 0;
        char *ke = eq;
        while (ke > t && (ke[-1] == ' ' || ke[-1] == '\t')) ke--;
        *ke = 0;
        char *v = eq + 1;
        while (*v == ' ' || *v == '\t') v++;
        char *ve = v + strlen(v);
        while (ve > v && (ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        *ve = 0;
        if (!*t || !*v) continue;
        snprintf(a[n].key, sizeof(a[n].key), "%s", t);
        snprintf(a[n].val, sizeof(a[n].val), "%s", v);
        n++;
    }
    return n;
}

static const char *alias_lookup(Alias *a, int n, const char *key)
{
    for (int i = 0; i < n; i++)
        if (!strcasecmp(a[i].key, key)) return a[i].val;
    for (int i = 0; i < n; i++) {
        size_t kl = strlen(a[i].key);
        if (kl > 0 && a[i].key[kl - 1] == '*' &&
            strncasecmp(a[i].key, key, kl - 1) == 0)
            return a[i].val;
    }
    return NULL;
}

static int print_name_list(const char *text, int page, int *total_out)
{
    int n = 0, shown = 0;
    if (total_out) *total_out = 0;
    if (!text) return 0;
    int start = (page - 1) * 20;
    int end = start + 20;
    const char *p = text;
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        char line[1024];
        if (len >= sizeof(line)) len = sizeof(line) - 1;
        memcpy(line, p, len); line[len] = 0;
        p = e ? e + 1 : p + len;
        char *t = line;
        while (*t == ' ' || *t == '\t' || *t == '\r') t++;
        char *te = t + strlen(t);
        while (te > t && (te[-1] == '\r' || te[-1] == ' ' || te[-1] == '\t')) te--;
        *te = 0;
        if (!*t || *t == '#' || *t == ';') continue;
        if (n >= start && n < end) { printf("  %s\n", t); shown++; }
        n++;
    }
    if (total_out) *total_out = n;
    return shown;
}

static char *join_base(const char *base, const char *rel)
{
    if (strstr(rel, "://")) return strdup(rel);
    size_t bl = strlen(base), rl = strlen(rel);
    int need = (bl && base[bl - 1] != '/') ? 1 : 0;
    char *out = malloc(bl + (size_t)need + rl + 1);
    memcpy(out, base, bl);
    if (need) out[bl] = '/';
    memcpy(out + bl + need, rel, rl + 1);
    return out;
}

static char *norm_folder(const char *v)
{
    const char *p = v;
    while (!strncmp(p, "./", 2)) p += 2;
    while (*p == '/') p++;
    size_t n = strlen(p);
    while (n && p[n - 1] == '/') n--;
    char *out = malloc(n + 1);
    memcpy(out, p, n); out[n] = 0;
    return out;
}

static char *first_url(const char *text)
{
    if (!text) return NULL;
    const char *p = text;
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        char line[2048];
        if (n >= sizeof(line)) n = sizeof(line) - 1;
        memcpy(line, p, n); line[n] = 0;
        p = e ? e + 1 : p + n;
        char *t = line;
        while (*t == ' ' || *t == '\t' || *t == '\r') t++;
        if (!*t || *t == '#' || *t == ';') continue;
        if (!strncasecmp(t, "https://", 8) || !strncasecmp(t, "http://", 7)) {
            char *x = t + strlen(t);
            while (x > t && (x[-1] == '\r' || x[-1] == ' ' || x[-1] == '\t')) x--;
            *x = 0;
            return strdup(t);
        }
    }
    return NULL;
}

static char **all_urls(const char *text, int *count)
{
    *count = 0;
    if (!text) return NULL;
    char **out = calloc(1024, sizeof(char *));
    if (!out) return NULL;
    const char *p = text;
    while (*p) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        char line[2048];
        if (n >= sizeof(line)) n = sizeof(line) - 1;
        memcpy(line, p, n); line[n] = 0;
        p = e ? e + 1 : p + n;
        char *t = line;
        while (*t == ' ' || *t == '\t' || *t == '\r') t++;
        if (!*t || *t == '#' || *t == ';') continue;
        if (!strncasecmp(t, "https://", 8) || !strncasecmp(t, "http://", 7)) {
            char *x = t + strlen(t);
            while (x > t && (x[-1] == '\r' || x[-1] == ' ' || x[-1] == '\t')) x--;
            *x = 0;
            if (*count < 1024) out[(*count)++] = strdup(t);
        }
    }
    if (!*count) { free(out); return NULL; }
    return out;
}

typedef struct { FILE *f; _Atomic long long *g; } Writer;

static int w_cb(void *user, const char *buf, size_t n)
{
    Writer *w = user;
    if (n) {
        if (fwrite(buf, 1, n, w->f) != n) return -2;
        atomic_fetch_add(w->g, (long long)n);
    }
    return 0;
}

static long long fsize(const char *path)
{
    struct stat st;
    if (stat(path, &st)) return -1;
    return (long long)st.st_size;
}

typedef struct {
    char url[2048];
    char part[2048];
    long long start, end;
    _Atomic long long *g_done;
    int ok;
} Task;

static void *dl_thread(void *arg)
{
    Task *t = arg;
    long long seglen = t->end - t->start + 1;
    long long have = fsize(t->part);
    if (have < 0) have = 0;
    if (have > seglen) have = 0;
    if (have == seglen) { t->ok = 1; return NULL; }

    char rng[128];
    snprintf(rng, sizeof(rng), "%lld-%lld", t->start + have, t->end);
    FILE *f = fopen(t->part, "ab");
    if (!f) { atomic_fetch_sub(t->g_done, have); t->ok = 0; return NULL; }
    Writer w = { f, t->g_done };
    HttpResp r;
    int rc = fetch(t->url, rng, &r, w_cb, &w, 0);
    fclose(f);
    if (rc || r.status != 206) {
        long long now = fsize(t->part);
        long long added = (now > have) ? (now - have) : 0;
        atomic_fetch_sub(t->g_done, added);
        t->ok = 0;
        return NULL;
    }
    long long now = fsize(t->part);
    if (now > seglen) {
        if (truncate(t->part, (off_t)seglen) == 0) {
            atomic_fetch_sub(t->g_done, now - seglen);
            now = seglen;
        }
    }
    t->ok = (now >= seglen);
    return NULL;
}

typedef struct { _Atomic long long *done; long long total; _Atomic int *stop; } Prog;

static void *prog_thread(void *arg)
{
    Prog *p = arg;
    long long last = 0;
    struct timespec ts = { 0, 400000000 };
    time_t t0 = time(NULL);
    for (;;) {
        nanosleep(&ts, NULL);
        long long d = atomic_load(p->done);
        if (p->total > 0) {
            double pct = 100.0 * (double)d / (double)p->total;
            if (pct > 100) pct = 100;
            double dt = (double)(time(NULL) - t0);
            double sp = dt > 0 ? (double)(d - last) / dt : 0;
            if (sp > (1 << 20)) printf("\r  %.1f%%  %lld/%lld  %.2f MB/s   ", pct, d, p->total, sp / (1 << 20));
            else printf("\r  %.1f%%  %lld/%lld  %.0f KB/s   ", pct, d, p->total, sp / 1024.0);
            fflush(stdout);
            last = d;
        } else {
            printf("\r  %lld bytes   ", d);
            fflush(stdout);
        }
        if (atomic_load(p->stop)) break;
    }
    printf("\n");
    return NULL;
}

static int probe(const char *url, long long *total, int *range_ok)
{
    HttpResp r;
    int rc = fetch(url, "0-0", &r, NULL, NULL, 0);
    if (rc) return -1;
    if (r.status == 206 && r.cr_total > 0) { *total = r.cr_total; *range_ok = 1; return 0; }
    if (r.status == 200 && r.content_length > 0) { *total = r.content_length; *range_ok = 0; return 0; }
    if (r.status == 200) { *total = -1; *range_ok = 0; return 0; }
    return -1;
}

static int download(const char *url, const char *outdir, int threads)
{
    char *fname = url_basename(url);
    char final[2048], tmpp[2048];
    snprintf(final, sizeof(final), "%s/%s", outdir, fname);
    snprintf(tmpp, sizeof(tmpp), "%s/.%s.part", outdir, fname);
    mkdir(outdir, 0755);

    long long total = -1;
    int range_ok = 0;
    printf("[model] probing %s\n", url);
    if (probe(url, &total, &range_ok)) {
        fprintf(stderr, "[model] error: cannot reach download url\n");
        free(fname); return -1;
    }

    _Atomic long long g_done = 0;
    _Atomic int stop = 0;
    Prog prog = { &g_done, total, &stop };
    pthread_t pt;
    pthread_create(&pt, NULL, prog_thread, &prog);
    int ok = 1;

    if (range_ok && total > 0 && threads > 1) {
        int n = threads;
        if ((long long)n > total) n = (int)total;
        if (n < 1) n = 1;
        long long chunk = (total + n - 1) / n;
        Task *tasks = calloc((size_t)n, sizeof(Task));
        pthread_t *th = calloc((size_t)n, sizeof(pthread_t));
        for (int i = 0; i < n; i++) {
            snprintf(tasks[i].url, sizeof(tasks[i].url), "%s", url);
            snprintf(tasks[i].part, sizeof(tasks[i].part), "%s/.%s.part%d", outdir, fname, i);
            tasks[i].start = (long long)i * chunk;
            tasks[i].end = ((long long)(i + 1) * chunk - 1 < total - 1) ? ((long long)(i + 1) * chunk - 1) : (total - 1);
            tasks[i].g_done = &g_done;
            long long have = fsize(tasks[i].part);
            if (have > 0) {
                long long seg = tasks[i].end - tasks[i].start + 1;
                if (have > seg) have = seg;
                atomic_fetch_add(&g_done, have);
            }
            pthread_create(&th[i], NULL, dl_thread, &tasks[i]);
        }
        for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
        for (int i = 0; i < n; i++) {
            long long seg = tasks[i].end - tasks[i].start + 1;
            if (!tasks[i].ok || fsize(tasks[i].part) != seg) { ok = 0; break; }
        }
        if (ok) {
            FILE *out = fopen(final, "wb");
            if (!out) ok = 0;
            else {
                unsigned char buf[262144];
                for (int i = 0; i < n; i++) {
                    FILE *in = fopen(tasks[i].part, "rb");
                    if (!in) { ok = 0; break; }
                    size_t r;
                    while ((r = fread(buf, 1, sizeof(buf), in)) > 0)
                        if (fwrite(buf, 1, r, out) != r) { ok = 0; break; }
                    fclose(in);
                    if (!ok) break;
                }
                fclose(out);
            }
        }
        for (int i = 0; i < n; i++) {
            long long seg = tasks[i].end - tasks[i].start + 1;
            if (ok && fsize(tasks[i].part) == seg) unlink(tasks[i].part);
        }
        free(tasks); free(th);
    } else {
        long long have = fsize(tmpp);
        if (have > 0 && !range_ok) { unlink(tmpp); have = 0; }
        if (have > 0) atomic_fetch_add(&g_done, have);
        FILE *f = fopen(tmpp, have > 0 ? "ab" : "wb");
        if (!f) ok = 0;
        else {
            char rng[128] = {0};
            if (have > 0) snprintf(rng, sizeof(rng), "%lld-", have);
            HttpResp r; Writer w = { f, &g_done };
            int rc = fetch(url, have > 0 ? rng : NULL, &r, w_cb, &w, 0);
            fclose(f);
            if (rc || (r.status != 200 && r.status != 206)) ok = 0;
            long long sz = fsize(tmpp);
            if (total > 0 && sz != total) ok = 0;
        }
        if (ok) {
            unlink(final);
            if (rename(tmpp, final)) ok = 0;
        }
    }

    atomic_store(&stop, 1);
    pthread_join(pt, NULL);
    free(fname);

    if (!ok) {
        fprintf(stderr, "[model] download incomplete; .part kept, rerun to resume\n");
        return -1;
    }
    printf("[model] saved: %s (%lld bytes)\n", final, fsize(final));
    return 0;
}

static void usage(const char *prog)
{
    printf("Usage: %s [-t N] [-k] [-o DIR] -m MODEL\n", prog);
    printf("       %s -list [PAGE]\n", prog);
    printf("  -t N      threads for ranged download (default 4)\n");
    printf("  -k        skip TLS certificate verification\n");
    printf("  -o DIR    output dir (default ./model, beside web/)\n");
    printf("  -m MODEL  model to download (e.g. -m qwen-q4km)\n");
    printf("  -list [PAGE] list AI models, 20 per page (default page 1)\n");
    printf("\nExamples:\n");
    printf("  %s                       show this help\n", prog);
    printf("  %s -list                 list AI models (model2.txt)\n", prog);
    printf("  %s -list 2               list AI models page 2\n", prog);
    printf("  %s -m qwen-q4km          download a model\n", prog);
    printf("  %s -t 8 -m qwen-q4km\n", prog);
}

int main(int argc, char **argv)
{
    int threads = 4;
    int list_mode = 0;
    int list_page = 1;
    const char *outdir = "model";
    const char *model_arg = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) model_arg = argv[++i];
        else if (!strcmp(argv[i], "-k") || !strcmp(argv[i], "--insecure")) g_insecure = 1;
        else if (!strcmp(argv[i], "-list")) {
            list_mode = 1;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') {
                int all = 1;
                for (const char *d = argv[i + 1]; *d; d++) if (*d < '0' || *d > '9') { all = 0; break; }
                if (all) list_page = atoi(argv[++i]);
            }
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else if (argv[i][0] == '-') { fprintf(stderr, "[model] unknown option: %s\n", argv[i]); return 1; }
    }
    if (list_page < 1) list_page = 1;
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (getenv("LLM_MODEL_INSECURE")) g_insecure = 1;

    if (!model_arg && !list_mode) { usage(argv[0]); return 0; }

    if (ssl_init()) { fprintf(stderr, "[model] error: OpenSSL init failed\n"); return 1; }

    const char *envbase = getenv("LLM_MODEL_BASE");
    const char *bases[4];
    int nb = 0;
    if (envbase && *envbase) {
        char eb[2048]; snprintf(eb, sizeof(eb), "%s", envbase);
        char *tok = strtok(eb, "|");
        while (tok && nb < 4) { bases[nb++] = tok; tok = strtok(NULL, "|"); }
    } else {
        bases[nb++] = "https://qingcai.l2.ink/llmmodel/";
        bases[nb++] = "http://aiai.zh.kg/llmmodel/";
    }

    if (list_mode) {
        for (int bi = 0; bi < nb; bi++) {
            char *ul = join_base(bases[bi], "model2.txt");
            printf("[model] %s\n", ul);
            char *tl = fetch_text(ul);
            if (tl) {
                int total = 0;
                int pages = 1;
                printf("[model] AI list (page %d):\n", list_page);
                int shown = print_name_list(tl, list_page, &total);
                if (total > 0) pages = (total + 19) / 20;
                printf("[model] page %d/%d, %d model(s) shown, %d total\n", list_page, pages, shown, total);
                free(tl); free(ul);
                return 0;
            }
            fprintf(stderr, "[model] primary unreachable, trying fallback server...\n");
            free(ul);
        }
        fprintf(stderr, "[model] error: cannot fetch AI list from any server\n");
        return 1;
    }

    char *u1 = NULL, *txt1 = NULL;
    const char *active_base = NULL;
    for (int bi = 0; bi < nb; bi++) {
        u1 = join_base(bases[bi], "model.txt");
        printf("[model] %s\n", u1);
        txt1 = fetch_text(u1);
        if (txt1) { active_base = bases[bi]; break; }
        fprintf(stderr, "[model] primary unreachable, trying fallback server...\n");
        free(u1); u1 = NULL;
    }
    if (!txt1) { fprintf(stderr, "[model] error: cannot fetch model list from any server\n"); return 1; }
    Alias a1[512];
    int n1 = alias_parse(txt1, a1, 512);

    char key1[256];
    const char *slash = strchr(model_arg, '/');
    if (slash) {
        size_t k = (size_t)(slash - model_arg);
        if (k >= sizeof(key1)) k = sizeof(key1) - 1;
        memcpy(key1, model_arg, k); key1[k] = 0;
    } else snprintf(key1, sizeof(key1), "%s", model_arg);

    const char *v1 = alias_lookup(a1, n1, key1);
    if (!v1) {
        fprintf(stderr, "[model] error: unknown model '%s'\n", key1);
        free(txt1); free(u1); return 1;
    }
    char *folder = norm_folder(v1);
    printf("[model] %s -> %s\n", key1, folder);
    free(txt1); free(u1);

    char *dir2 = join_base(active_base, folder);
    char *u2full = join_base(dir2, "model.txt");

    printf("[model] %s\n", u2full);
    char *txt2 = fetch_text(u2full);
    if (!txt2) { fprintf(stderr, "[model] error: cannot fetch second-level list\n"); free(u2full); free(dir2); free(folder); return 1; }
    Alias a2[512];
    int n2 = alias_parse(txt2, a2, 512);

    char *key2 = NULL;
    if (slash && slash[1]) {
        key2 = strdup(slash + 1);
    } else {
        key2 = strdup(model_arg);
    }
    const char *v2 = alias_lookup(a2, n2, key2);
    if (!v2) {
        fprintf(stderr, "[model] error: unknown model '%s'\n", key2);
        free(key2); free(txt2); free(u2full); free(dir2); free(folder); return 1;
    }
    printf("[model] %s -> %s\n", key2, v2);
    free(txt2); free(u2full);

    char *pageUrl = join_base(dir2, v2);
    printf("[model] %s\n", pageUrl);
    char *page = fetch_text(pageUrl);
    if (!page) { fprintf(stderr, "[model] error: cannot fetch model page\n"); free(pageUrl); free(dir2); free(folder); free(key2); return 1; }
    int nurls = 0;
    char **urls = all_urls(page, &nurls);
    if (!urls) {
        fprintf(stderr, "[model] error: no download url in page:\n%s\n", page);
        free(page); free(pageUrl); free(dir2); free(folder); free(key2); return 1;
    }
    free(page); free(pageUrl); free(dir2); free(folder); free(key2);

    printf("[model] threads=%d, output=%s/\n", threads, outdir);
    if (nurls > 1) printf("[model] %d parts (sharded model)\n", nurls);
    int rc = 0;
    for (int i = 0; i < nurls; i++) {
        if (nurls > 1) printf("[model] --- part %d/%d ---\n", i + 1, nurls);
        int r = download(urls[i], outdir, threads);
        if (r) { rc = r; break; }
    }
    for (int i = 0; i < nurls; i++) free(urls[i]);
    free(urls);
    return rc;
}
