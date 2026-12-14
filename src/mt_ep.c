#define _GNU_SOURCE
#include "mt_ep.h"
#include "mt_ep_api.h"
#include "mt_cli_args.h"
#include "mt_zip.h"
#include "mt_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <errno.h>
#include <dlfcn.h>

/* 冷知识:我以前的项目也存在ep扩展功能 */

#define EP_NAME_MAX    96
#define EP_SCRIPT_MAX  (1 << 20)
#define EP_OUT_MAX     (8 << 10)
#define EP_ERR_MAX     (6 << 10)
#define EP_MAX_SO      64
#define EP_CACHE_TAG   "sxep-cache-1"

static const char *EP_API_HEADER =
    "#ifndef MT_EP_API_H\n"
    "#define MT_EP_API_H\n"
    "\n"
    "#include <stdint.h>\n"
    "\n"
    "#define SXEP_ABI 1u\n"
    "\n"
    "#if defined(__GNUC__)\n"
    "#define SXEP_EXPORT __attribute__((visibility(\"default\")))\n"
    "#else\n"
    "#define SXEP_EXPORT\n"
    "#endif\n"
    "\n"
    "enum {\n"
    "    SXEP_OK     = 0,\n"
    "    SXEP_EPERM  = -1,\n"
    "    SXEP_ENOSYS = -2,\n"
    "    SXEP_EINVAL = -3\n"
    "};\n"
    "\n"
    "typedef struct sxep_api {\n"
    "    uint32_t    abi_version;\n"
    "    const char *package;\n"
    "    void       *host;\n"
    "\n"
    "    void  (*log)(void *host, int level, const char *msg);\n"
    "\n"
    "    int   (*cfg_get_int)(void *host, const char *key, int def);\n"
    "    int   (*cfg_set_int)(void *host, const char *key, int val);\n"
    "    float (*cfg_get_float)(void *host, const char *key, float def);\n"
    "    int   (*cfg_set_float)(void *host, const char *key, float val);\n"
    "\n"
    "    int   (*kernel_register)(void *host, const char *name, void *fn);\n"
    "    int   (*hook_register)(void *host, const char *name, void *fn, void *user);\n"
    "\n"
    "    char *(*read_line)(void *host);\n"
    "    int   (*infer)(void *host, const char *prompt, char *out, int cap);\n"
    "    void  (*print)(void *host, const char *text);\n"
    "} sxep_api;\n"
    "\n"
    "SXEP_EXPORT int  sxep_main(sxep_api *api);\n"
    "SXEP_EXPORT uint32_t sxep_abi(void);\n"
    "SXEP_EXPORT void sxep_on_model(const char *path, int n_layers, int n_embd, int n_vocab);\n"
    "SXEP_EXPORT int  sxep_on_prompt(const char *text);\n"
    "SXEP_EXPORT int  sxep_loop(sxep_api *api);\n"
    "\n"
    "#endif\n"
    "\n";

typedef struct {
    const char *pkg;
    mt_cli_args *args;
} ep_host;

typedef struct {
    unsigned log:1, cfg:1, kernel:1, hook:1, full:1, takeover:1;
} ep_perms;

static void *g_so[EP_MAX_SO];
static unsigned char g_so_hook[EP_MAX_SO];
static unsigned char g_so_takeover[EP_MAX_SO];
static sxep_api g_api[EP_MAX_SO];
static ep_host  g_ep_host[EP_MAX_SO];
static char     g_pkg[EP_MAX_SO][EP_NAME_MAX];
static int      g_nso = 0;

static int (*g_infer)(const char *prompt, char *out, int cap, void *ud);
static void *g_infer_ud;

#define EP_OFF(f) ((int)offsetof(mt_cli_args, f))

static const struct { const char *k; int off; } g_int_keys[] = {
    {"threads",       EP_OFF(threads)},
    {"ctx",           EP_OFF(ctx)},
    {"top_k",         EP_OFF(top_k)},
    {"n_predict",     EP_OFF(n_predict)},
    {"kv_type",       EP_OFF(kv_type)},
    {"gpu_layers",    EP_OFF(gpu_layers)},
    {"repeat_last_n", EP_OFF(repeat_last_n)},
    {"prefill_batch", EP_OFF(prefill_batch)},
    {"npu_layers",    EP_OFF(npu_layers)},
    {"mem_guard_mb",  EP_OFF(mem_guard_mb)},
    {NULL, 0}
};

static const struct { const char *k; int off; } g_flt_keys[] = {
    {"temp",           EP_OFF(temp)},
    {"top_p",          EP_OFF(top_p)},
    {"repeat_penalty", EP_OFF(repeat_penalty)},
    {NULL, 0}
};

static uint64_t ep_fnv(const void *p, size_t n, uint64_t h){
    const unsigned char *b = (const unsigned char*)p;
    for(size_t i = 0; i < n; i++){ h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static int ep_run_argv(char *const argv[], char *out, size_t cap){
    int pfd[2];
    if(pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if(pid < 0){ close(pfd[0]); close(pfd[1]); return -1; }
    if(pid == 0){
        int dn = open("/dev/null", O_RDONLY);
        if(dn >= 0){ dup2(dn, 0); if(dn > 2) close(dn); }
        dup2(pfd[1], 1);
        dup2(pfd[1], 2);
        close(pfd[0]); close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    size_t n = 0;
    while(n + 1 < cap){
        ssize_t r = read(pfd[0], out + n, cap - 1 - n);
        if(r <= 0) break;
        n += (size_t)r;
    }
    out[n] = 0;
    close(pfd[0]);
    int st = 0;
    while(waitpid(pid, &st, 0) < 0 && errno == EINTR){}
    if(!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static char g_cc[64];
static char g_cc_ver[128];

static int ep_probe_cc(void){
    if(g_cc[0]) return 0;
    static const char *cand[] = {"clang", "gcc", "cc", NULL};
    for(int i = 0; cand[i]; i++){
        char *argv[] = {(char*)cand[i], (char*)"--version", NULL};
        char buf[512];
        buf[0] = 0;
        if(ep_run_argv(argv, buf, sizeof buf) == 0 && buf[0]){
            snprintf(g_cc, sizeof g_cc, "%s", cand[i]);
            char *nl = strchr(buf, '\n');
            if(nl) *nl = 0;
            snprintf(g_cc_ver, sizeof g_cc_ver, "%s", buf);
            return 0;
        }
    }
    return -1;
}

static int ep_mkdir_p(const char *path){
    char tmp[1400];
    snprintf(tmp, sizeof tmp, "%s", path);
    for(char *p = tmp + 1; *p; p++){
        if(*p != '/') continue;
        *p = 0;
        if(mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
        struct stat st;
        if(stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
        *p = '/';
    }
    if(mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if(stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    return 0;
}

static int ep_write_file(const char *path, const void *data, size_t n){
    char dir[1400];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if(slash){ *slash = 0; if(ep_mkdir_p(dir) != 0) return -1; }
    FILE *f = fopen(path, "wb");
    if(!f) return -1;
    size_t w = n ? fwrite(data, 1, n, f) : 0;
    int bad = ferror(f);
    if(fclose(f) != 0) bad = 1;
    return (bad || w != n) ? -1 : 0;
}

static void ep_rm_rf(const char *dir){
    DIR *d = opendir(dir);
    if(!d) return;
    struct dirent *de;
    while((de = readdir(d))){
        if(!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char p[1600];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        struct stat st;
        if(lstat(p, &st) != 0) continue;
        if(S_ISDIR(st.st_mode)) ep_rm_rf(p);
        else unlink(p);
    }
    closedir(d);
    rmdir(dir);
}

static void ep_tmp_clean(const char *base){
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/tmp", base);
    DIR *d = opendir(dir);
    if(!d) return;
    struct dirent *de;
    while((de = readdir(d))){
        if(!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char p[1400];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        struct stat st;
        if(lstat(p, &st) != 0) continue;
        if(S_ISDIR(st.st_mode)) ep_rm_rf(p);
        else unlink(p);
    }
    closedir(d);
}

static int ep_cache_has(const char *path){
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

static void ep_cache_gc(const char *base, const char *pkg, const char *keep){
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/cache", base);
    DIR *d = opendir(dir);
    if(!d) return;
    size_t pl = strlen(pkg);
    struct dirent *de;
    while((de = readdir(d))){
        const char *fn = de->d_name;
        if(strncmp(fn, pkg, pl) != 0 || fn[pl] != '-') continue;
        char p[1400];
        snprintf(p, sizeof p, "%s/%s", dir, fn);
        if(keep && strcmp(p, keep) == 0) continue;
        unlink(p);
    }
    closedir(d);
}

static void ep_api_log(void *host, int level, const char *msg){
    ep_host *h = (ep_host*)host;
    const char *tag = level >= 2 ? "error" : level == 1 ? "warn" : "info";
    if(!msg) return;
    if(h && h->pkg) printf("[%s] %s: %s\n", h->pkg, tag, msg);
    else printf("[%s] %s\n", tag, msg);
}

static int ep_api_cfg_get_int(void *host, const char *key, int def){
    ep_host *h = (ep_host*)host;
    if(!h || !h->args || !key) return def;
    for(int i = 0; g_int_keys[i].k; i++)
        if(!strcmp(g_int_keys[i].k, key))
            return *(int*)((char*)h->args + g_int_keys[i].off);
    return def;
}

static int ep_api_cfg_set_int(void *host, const char *key, int val){
    ep_host *h = (ep_host*)host;
    if(!h || !h->args || !key) return SXEP_EINVAL;
    for(int i = 0; g_int_keys[i].k; i++)
        if(!strcmp(g_int_keys[i].k, key)){
            *(int*)((char*)h->args + g_int_keys[i].off) = val;
            return SXEP_OK;
        }
    return SXEP_EINVAL;
}

static float ep_api_cfg_get_float(void *host, const char *key, float def){
    ep_host *h = (ep_host*)host;
    if(!h || !h->args || !key) return def;
    for(int i = 0; g_flt_keys[i].k; i++)
        if(!strcmp(g_flt_keys[i].k, key))
            return *(float*)((char*)h->args + g_flt_keys[i].off);
    return def;
}

static int ep_api_cfg_set_float(void *host, const char *key, float val){
    ep_host *h = (ep_host*)host;
    if(!h || !h->args || !key) return SXEP_EINVAL;
    for(int i = 0; g_flt_keys[i].k; i++)
        if(!strcmp(g_flt_keys[i].k, key)){
            *(float*)((char*)h->args + g_flt_keys[i].off) = val;
            return SXEP_OK;
        }
    return SXEP_EINVAL;
}

static char g_line_buf[4096];

static char *ep_api_read_line(void *host){
    (void)host;
    if(!fgets(g_line_buf, sizeof g_line_buf, stdin)) return NULL;
    size_t L = strlen(g_line_buf);
    while(L > 0 && (g_line_buf[L-1] == '\n' || g_line_buf[L-1] == '\r')) g_line_buf[--L] = 0;
    return g_line_buf;
}

static void ep_api_print(void *host, const char *text){
    (void)host;
    if(!text) return;
    fputs(text, stdout);
    fflush(stdout);
}

static int ep_api_infer(void *host, const char *prompt, char *out, int cap){
    (void)host;
    if(!g_infer || !prompt || !out || cap <= 0) return -1;
    return g_infer(prompt, out, cap, g_infer_ud);
}

void mt_ep_set_infer(int (*fn)(const char *prompt, char *out, int cap, void *ud), void *ud){
    g_infer = fn;
    g_infer_ud = ud;
}

static void ep_perms_parse(mt_json_value *cfg, ep_perms *p){
    memset(p, 0, sizeof *p);
    int n = mt_json_array_size(cfg, "permissions");
    for(int i = 0; i < n; i++){
        const mt_json_value *el = mt_json_array_at(cfg, "permissions", i);
        const char *s = el ? mt_json_as_string(el) : NULL;
        if(!s) continue;
        if(!strcmp(s, "log")) p->log = 1;
        else if(!strcmp(s, "cfg") || !strncmp(s, "cfg:", 4)) p->cfg = 1;
        else if(!strncmp(s, "kernel:", 7)) p->kernel = 1;
        else if(!strncmp(s, "hook:", 5)) p->hook = 1;
        else if(!strcmp(s, "full") || !strncmp(s, "full:", 5)) p->full = 1;
        else if(!strcmp(s, "takeover") || !strncmp(s, "takeover:", 9)) p->takeover = 1;
    }
    if(p->full){ p->log = 1; p->cfg = 1; p->kernel = 1; p->hook = 1; }
    if(p->takeover){ p->log = 1; p->cfg = 1; p->hook = 1; }
}

static int ep_dlopen(const char *so, const char *pkg, mt_cli_args *args,
                     const ep_perms *perm, char *err, size_t errcap){
    if(g_nso >= EP_MAX_SO){
        snprintf(err, errcap, "too many extensions (max %d)", EP_MAX_SO);
        return -1;
    }

    void *h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if(!h){
        const char *e = dlerror();
        snprintf(err, errcap, "dlopen: %s", e ? e : "unknown");
        return -1;
    }

    void *sym = dlsym(h, "sxep_main");
    if(!sym){
        snprintf(err, errcap, "missing exported symbol: sxep_main");
        dlclose(h);
        return -1;
    }
    int (*fn)(sxep_api*) = NULL;
    memcpy(&fn, &sym, sizeof fn);

    void *asym = dlsym(h, "sxep_abi");
    if(asym){
        uint32_t (*abifn)(void) = NULL;
        memcpy(&abifn, &asym, sizeof abifn);
        uint32_t got = abifn();
        if(got != SXEP_ABI){
            snprintf(err, errcap, "abi mismatch: package=%u host=%u", got, SXEP_ABI);
            dlclose(h);
            return -1;
        }
    }

    int slot = g_nso;
    snprintf(g_pkg[slot], EP_NAME_MAX, "%s", pkg);
    g_ep_host[slot].pkg = g_pkg[slot];
    g_ep_host[slot].args = args;

    sxep_api *api = &g_api[slot];
    memset(api, 0, sizeof *api);
    api->abi_version = SXEP_ABI;
    api->package = g_pkg[slot];
    api->host = &g_ep_host[slot];
    if(perm->log) api->log = ep_api_log;
    if(perm->cfg){
        api->cfg_get_int = ep_api_cfg_get_int;
        api->cfg_set_int = ep_api_cfg_set_int;
        api->cfg_get_float = ep_api_cfg_get_float;
        api->cfg_set_float = ep_api_cfg_set_float;
    }
    if(perm->takeover){
        api->read_line = ep_api_read_line;
        api->infer = ep_api_infer;
        api->print = ep_api_print;
    }

    int rc = fn(api);
    if(rc != SXEP_OK){
        if(rc == SXEP_EPERM)
            snprintf(err, errcap, "permission denied: declare the needed capability in config.json");
        else if(rc == SXEP_ENOSYS)
            snprintf(err, errcap, "unsupported: this host does not provide the requested feature");
        else if(rc == SXEP_EINVAL)
            snprintf(err, errcap, "invalid argument (abi mismatch?)");
        else
            snprintf(err, errcap, "sxep_main returned %d", rc);
        dlclose(h);
        return -1;
    }

    g_so[slot] = h;
    g_so_hook[slot] = perm->hook ? 1 : 0;
    g_so_takeover[slot] = perm->takeover ? 1 : 0;
    g_nso = slot + 1;
    return 0;
}

static uint64_t ep_cache_key(char **rel, char **data, size_t *dlen, int nfile){
    uint32_t abi = SXEP_ABI;
    uint64_t h = 1469598103934665603ULL;
    h = ep_fnv(EP_CACHE_TAG, strlen(EP_CACHE_TAG), h);
    h = ep_fnv(&abi, sizeof abi, h);
    for(int i = 0; i < nfile; i++){
        h = ep_fnv(rel[i], strlen(rel[i]), h);
        h = ep_fnv(data[i], dlen[i], h);
    }
    return h;
}

static int ep_build(const char *base, const char *pkg,
                    char **rel, char **data, size_t *dlen, int nfile,
                    mt_cli_args *args, const ep_perms *perm, char *err, size_t errcap){
    uint64_t h = ep_cache_key(rel, data, dlen, nfile);

    char cache_dir[1024], cache_path[1400];
    snprintf(cache_dir, sizeof cache_dir, "%s/cache", base);
    snprintf(cache_path, sizeof cache_path, "%s/%s-%016llx.so",
             cache_dir, pkg, (unsigned long long)h);

    if(ep_cache_has(cache_path)){
        return ep_dlopen(cache_path, pkg, args, perm, err, errcap);
    }

    if(ep_probe_cc() != 0){
        snprintf(err, errcap, "no C compiler found (tried clang, gcc, cc)");
        return -1;
    }
    if(ep_mkdir_p(cache_dir) != 0){
        snprintf(err, errcap, "%s: not writable", cache_dir);
        return -1;
    }

    char tmp[1400];
    snprintf(tmp, sizeof tmp, "%s/tmp/%s-%ld", base, pkg, (long)getpid());
    if(ep_mkdir_p(tmp) != 0){
        snprintf(err, errcap, "%s: not writable", tmp);
        return -1;
    }

    char hdr[1500];
    snprintf(hdr, sizeof hdr, "%s/mt_ep_api.h", tmp);
    if(ep_write_file(hdr, EP_API_HEADER, strlen(EP_API_HEADER)) != 0){
        snprintf(err, errcap, "cannot write api header to %s", tmp);
        return -1;
    }

    char **cargv = (char**)calloc((size_t)nfile + 16, sizeof(char*));
    char **paths = (char**)calloc((size_t)nfile, sizeof(char*));
    if(!cargv || !paths){ free(cargv); free(paths); snprintf(err, errcap, "out of memory"); return -1; }

    int na = 0, np = 0;
    char incbuf[1600], tmpso[1400];
    snprintf(incbuf, sizeof incbuf, "-I%s", tmp);
    snprintf(tmpso, sizeof tmpso, "%s/out.so", tmp);

    cargv[na++] = g_cc;
    cargv[na++] = "-O2";
    cargv[na++] = "-fPIC";
    cargv[na++] = "-shared";
    cargv[na++] = "-fvisibility=hidden";
    cargv[na++] = "-pthread";
    cargv[na++] = "-w";
    cargv[na++] = incbuf;
    cargv[na++] = "-o";
    cargv[na++] = tmpso;

    int nsrc = 0;
    for(int i = 0; i < nfile; i++){
        size_t L = strlen(rel[i]);
        if(L < 3 || strcmp(rel[i] + L - 2, ".c") != 0) continue;
        char dst[1600];
        snprintf(dst, sizeof dst, "%s/%s", tmp, rel[i]);
        if(ep_write_file(dst, data[i], dlen[i]) != 0){
            snprintf(err, errcap, "%s: write failed", rel[i]);
            goto fail;
        }
        paths[np] = strdup(dst);
        if(!paths[np]){ snprintf(err, errcap, "out of memory"); goto fail; }
        cargv[na++] = paths[np];
        np++;
        nsrc++;
    }

    for(int i = 0; i < nfile; i++){
        size_t L = strlen(rel[i]);
        if(L < 3 || strcmp(rel[i] + L - 2, ".h") != 0) continue;
        char dst[1600];
        snprintf(dst, sizeof dst, "%s/%s", tmp, rel[i]);
        ep_write_file(dst, data[i], dlen[i]);
    }

    if(nsrc == 0){
        snprintf(err, errcap, "no .c file listed in load");
        goto fail;
    }

    cargv[na++] = "-lm";
    cargv[na] = NULL;

    {
        char *out = (char*)malloc(EP_ERR_MAX);
        if(!out){ snprintf(err, errcap, "out of memory"); goto fail; }
        out[0] = 0;
        int rc = ep_run_argv(cargv, out, EP_ERR_MAX);
        if(rc != 0){
            size_t L = strlen(out);
            if(L == 0) snprintf(out, EP_ERR_MAX, "compiler exited with %d", rc);
            snprintf(err, errcap, "compile failed:\n%s", out);
            free(out);
            goto fail;
        }
        free(out);
    }

    if(rename(tmpso, cache_path) != 0){
        snprintf(err, errcap, "cannot cache %s: %s", cache_path, strerror(errno));
        goto fail;
    }

    for(int i = 0; i < np; i++) free(paths[i]);
    free(paths); free(cargv);

    if(ep_dlopen(cache_path, pkg, args, perm, err, errcap) != 0) return -1;
    ep_cache_gc(base, pkg, cache_path);
    return 0;

fail:
    for(int i = 0; i < np; i++) free(paths[i]);
    free(paths); free(cargv);
    return -1;
}

static char *ep_member_str(mt_zip *z, const char *name, size_t *out_len){
    const mt_zip_entry *e = mt_zip_find(z, name);
    if(!e) return NULL;
    size_t n = 0;
    uint8_t *b = mt_zip_read(z, e, &n);
    if(!b) return NULL;
    char *s = (char*)malloc(n + 1);
    if(!s){ free(b); return NULL; }
    memcpy(s, b, n);
    s[n] = 0;
    free(b);
    if(out_len) *out_len = n;
    return s;
}

static int ep_run_script(const char *body, const char *env_name, char *out, size_t cap){
    char tmpl[] = "/tmp/sxepXXXXXX";
    int fd = mkstemp(tmpl);
    if(fd < 0){ snprintf(out, cap, "cannot create temp file"); return -1; }
    size_t len = strlen(body), off = 0;
    while(off < len){
        ssize_t w = write(fd, body + off, len - off);
        if(w <= 0) break;
        off += (size_t)w;
    }
    close(fd);
    if(off != len){ unlink(tmpl); snprintf(out, cap, "short write to temp file"); return -1; }

    int pfd[2];
    if(pipe(pfd) != 0){ unlink(tmpl); snprintf(out, cap, "pipe failed"); return -1; }

    pid_t pid = fork();
    if(pid < 0){
        close(pfd[0]); close(pfd[1]); unlink(tmpl);
        snprintf(out, cap, "fork failed");
        return -1;
    }
    if(pid == 0){
        int dn = open("/dev/null", O_RDONLY);
        if(dn >= 0){ dup2(dn, 0); if(dn > 2) close(dn); }
        dup2(pfd[1], 1);
        dup2(pfd[1], 2);
        close(pfd[0]); close(pfd[1]);
        setenv("SXEP_NAME", env_name ? env_name : "", 1);
        execl("/bin/sh", "sh", tmpl, (char*)NULL);
        _exit(127);
    }

    close(pfd[1]);
    size_t n = 0;
    while(n + 1 < cap){
        ssize_t r = read(pfd[0], out + n, cap - 1 - n);
        if(r <= 0) break;
        n += (size_t)r;
    }
    out[n] = 0;
    close(pfd[0]);
    while(n > 0 && (out[n-1] == '\n' || out[n-1] == '\r')) out[--n] = 0;

    int st = 0;
    while(waitpid(pid, &st, 0) < 0 && errno == EINTR){}
    unlink(tmpl);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int ep_load_one(const char *base, const char *path, const char *fallback, mt_cli_args *cli){
    mt_zip *z = mt_zip_open(path);
    char name[EP_NAME_MAX];
    snprintf(name, sizeof name, "%s", fallback);

    if(!z){
        printf("[%s]Error:\nnot a valid .sxep (expected an uncompressed zip)\n", name);
        return -1;
    }

    char *sj = ep_member_str(z, "sxep.json", NULL);
    if(sj){
        char err[128];
        mt_json_value *j = mt_json_parse(sj, err, sizeof err);
        if(j){
            const char *nm = mt_json_get_string(j, "name");
            if(nm && nm[0]) snprintf(name, sizeof name, "%s", nm);
            mt_json_free(j);
        }
        free(sj);
    }

    char *cj = ep_member_str(z, "config.json", NULL);
    if(!cj){
        printf("[%s]OK\n", name);
        mt_zip_close(z);
        return 0;
    }

    char err[128];
    mt_json_value *cfg = mt_json_parse(cj, err, sizeof err);
    if(!cfg){
        printf("[%s]Error:\nconfig.json: %s\n", name, err);
        free(cj); mt_zip_close(z);
        return -1;
    }

    ep_perms perm;
    ep_perms_parse(cfg, &perm);

    if(cli && cli->ep_no && perm.takeover){
        printf("[%s]skipped: takeover not allowed (-ep-no)\n", name);
        mt_json_free(cfg); free(cj); mt_zip_close(z);
        return 0;
    }

    int nload = mt_json_array_size(cfg, "load");
    if(nload < 0) nload = 0;

    char **rel = (char**)calloc((size_t)nload + 1, sizeof(char*));
    char **dat = (char**)calloc((size_t)nload + 1, sizeof(char*));
    size_t *dln = (size_t*)calloc((size_t)nload + 1, sizeof(size_t));
    int nfile = 0;

    char *script = (char*)malloc(EP_SCRIPT_MAX);
    size_t slen = 0;
    if(script) script[0] = 0;

    const char *bad = NULL;
    char badbuf[256];

    if(!rel || !dat || !dln || !script){
        printf("[%s]Error:\nout of memory\n", name);
        mt_json_free(cfg); free(cj); mt_zip_close(z);
        free(rel); free(dat); free(dln); free(script);
        return -1;
    }

    for(int i = 0; i < nload; i++){
        const mt_json_value *el = mt_json_array_at(cfg, "load", i);
        const char *r = el ? mt_json_as_string(el) : NULL;
        if(!r || !r[0]) continue;
        if(strstr(r, "..")){
            snprintf(badbuf, sizeof badbuf, "%s: path escapes the package", r);
            bad = badbuf;
            break;
        }
        const mt_zip_entry *e = mt_zip_find(z, r);
        if(!e){
            snprintf(badbuf, sizeof badbuf, "%s: not found in package", r);
            bad = badbuf;
            break;
        }
        size_t n = 0;
        uint8_t *b = mt_zip_read(z, e, &n);
        if(!b){
            snprintf(badbuf, sizeof badbuf, "%s: unreadable (needs stored/uncompressed entry)", r);
            bad = badbuf;
            break;
        }

        size_t L = strlen(r);
        int is_c = (L >= 2 && !strcmp(r + L - 2, ".c"));
        int is_h = (L >= 2 && !strcmp(r + L - 2, ".h"));
        int is_sh = (L >= 3 && !strcmp(r + L - 3, ".sh"));

        if(is_c || is_h){
            rel[nfile] = strdup(r);
            dat[nfile] = (char*)b;
            dln[nfile] = n;
            if(!rel[nfile]){ free(b); snprintf(badbuf, sizeof badbuf, "out of memory"); bad = badbuf; break; }
            nfile++;
        } else if(is_sh){
            if(slen + n + 2 >= EP_SCRIPT_MAX){
                free(b);
                snprintf(badbuf, sizeof badbuf, "%s: package code exceeds %d bytes", r, EP_SCRIPT_MAX);
                bad = badbuf;
                break;
            }
            memcpy(script + slen, b, n);
            slen += n;
            if(n == 0 || script[slen-1] != '\n') script[slen++] = '\n';
            script[slen] = 0;
            free(b);
        } else {
            free(b);
            snprintf(badbuf, sizeof badbuf, "%s: unsupported file type (expect .c, .h or .sh)", r);
            bad = badbuf;
            break;
        }
    }

    if(bad){
        printf("[%s]Error:\n%s\n", name, bad);
        for(int i = 0; i < nfile; i++){ free(rel[i]); free(dat[i]); }
        free(rel); free(dat); free(dln); free(script);
        mt_json_free(cfg); free(cj); mt_zip_close(z);
        return -1;
    }

    int rc = 0;
    char ebuf[EP_ERR_MAX];
    ebuf[0] = 0;

    if(nfile > 0){
        char cache_dir[1024], probe_path[1400];
        snprintf(cache_dir, sizeof cache_dir, "%s/cache", base);
        uint64_t h = ep_cache_key(rel, dat, dln, nfile);
        snprintf(probe_path, sizeof probe_path, "%s/%s-%016llx.so",
                 cache_dir, name, (unsigned long long)h);
        if(!ep_cache_has(probe_path)) printf("[%s]compiling...\n", name);

        if(ep_build(base, name, rel, dat, dln, nfile, cli, &perm, ebuf, sizeof ebuf) != 0){
            printf("[%s]Error:\n%s\n", name, ebuf);
            rc = -1;
        }
    }

    if(rc == 0 && slen > 0){
        char *out = (char*)malloc(EP_OUT_MAX);
        if(!out){
            printf("[%s]Error:\nout of memory\n", name);
            rc = -1;
        } else {
            int s = ep_run_script(script, name, out, EP_OUT_MAX);
            if(s != 0){
                printf("[%s]Error:\n%s\n", name, out[0] ? out : "script exited with an error");
                rc = -1;
            }
            free(out);
        }
    }

    if(rc == 0) printf("[%s]OK\n", name);

    for(int i = 0; i < nfile; i++){ free(rel[i]); free(dat[i]); }
    free(rel); free(dat); free(dln); free(script);
    mt_json_free(cfg); free(cj); mt_zip_close(z);
    return rc;
}

static int ep_cmp(const void *a, const void *b){
    return strcmp(*(const char *const*)a, *(const char *const*)b);
}

int mt_ep_load_all(const char *dir, mt_cli_args *args){
    DIR *d = opendir(dir);
    if(!d) return 0;

    ep_tmp_clean(dir);

    char **names = NULL;
    int n = 0, cap = 0;
    struct dirent *de;
    while((de = readdir(d))){
        const char *fn = de->d_name;
        size_t l = strlen(fn);
        if(l < 6 || strcmp(fn + l - 5, ".sxep") != 0) continue;
        if(n == cap){
            int nc = cap ? cap * 2 : 8;
            char **np = (char**)realloc(names, (size_t)nc * sizeof(char*));
            if(!np) break;
            names = np; cap = nc;
        }
        names[n] = strdup(fn);
        if(!names[n]) break;
        n++;
    }
    closedir(d);
    if(n == 0){ free(names); return 0; }

    qsort(names, (size_t)n, sizeof(char*), ep_cmp);

    int failed = 0;
    for(int i = 0; i < n; i++){
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        char base[EP_NAME_MAX];
        snprintf(base, sizeof base, "%s", names[i]);
        char *dot = strrchr(base, '.');
        if(dot) *dot = 0;
        if(ep_load_one(dir, path, base, args) != 0) failed++;
        free(names[i]);
    }
    free(names);
    fflush(stdout);
    return failed;
}

void mt_ep_notify_model(const char *path, int n_layers, int n_embd, int n_vocab){
    for(int i = 0; i < g_nso; i++){
        void *sym = dlsym(g_so[i], "sxep_on_model");
        if(!sym) continue;
        void (*fn)(const char*, int, int, int) = NULL;
        memcpy(&fn, &sym, sizeof fn);
        fn(path, n_layers, n_embd, n_vocab);
    }
    fflush(stdout);
}

int mt_ep_notify_prompt(const char *text){
    int cancel = 0;
    for(int i = 0; i < g_nso; i++){
        if(!g_so_hook[i]) continue;
        void *sym = dlsym(g_so[i], "sxep_on_prompt");
        if(!sym) continue;
        int (*fn)(const char*) = NULL;
        memcpy(&fn, &sym, sizeof fn);
        if(fn(text) != 0) cancel = 1;
    }
    fflush(stdout);
    return cancel;
}

int mt_ep_takeover_ready(void){
    for(int i = 0; i < g_nso; i++)
        if(g_so_takeover[i] && dlsym(g_so[i], "sxep_loop")) return 1;
    return 0;
}

const char *mt_ep_takeover_name(void){
    for(int i = 0; i < g_nso; i++)
        if(g_so_takeover[i] && dlsym(g_so[i], "sxep_loop")) return g_pkg[i];
    return "";
}

int mt_ep_run_loop(void){
    for(int i = 0; i < g_nso; i++){
        if(!g_so_takeover[i]) continue;
        void *sym = dlsym(g_so[i], "sxep_loop");
        if(!sym) continue;
        int (*fn)(sxep_api*) = NULL;
        memcpy(&fn, &sym, sizeof fn);
        return fn(&g_api[i]);
    }
    return 0;
}
