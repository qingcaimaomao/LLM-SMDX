#include "mt_ccr.h"
#include "mt_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

const mt_ccr_item mt_ccr_items[] = {
    { "Rr",    "Q5_0 weight reorder 4bit",    "MT_Q5R",     "3"   },
    { "Rrffn", "ffn_down(Q6_K) to int4",      "MT_RR_FFN",  "1"   },
    { "Rw",    "int4 4-row weights (ffn)",    "MT_W4",      "1"   },
    { "Rq",    "Q4_K/Q6_K widen to 8bit VNNI","MT_X8",      "1"   },
    { "Rk",    "Q4_K-lite cache (ffn)",       "MT_DX_Q4L",  "ffn" },
    { "Rc",    "top-256 candidate logits",    "MT_CAND",    "256" },
};
const int mt_ccr_count = (int)(sizeof(mt_ccr_items) / sizeof(mt_ccr_items[0]));

static int file_exists(const char *p){
    struct stat st;
    return p && *p && stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static void dir_of(const char *argv0, char *out, size_t cap){
    const char *slash = strrchr(argv0, '/');
    if(!slash){ snprintf(out, cap, "."); return; }
    size_t n = (size_t)(slash - argv0);
    if(n == 0) n = 1;
    if(n >= cap) n = cap - 1;
    memcpy(out, argv0, n);
    out[n] = '\0';
}

const char *mt_ccr_path(const char *argv0, char *buf, size_t cap){
    char dir[1024];
    char cand[3][1088];
    int nc = 0;

    if(argv0 && *argv0){
        dir_of(argv0, dir, sizeof(dir));
        snprintf(cand[nc++], sizeof(cand[0]), "%s/ccr.json", dir);
    }
    snprintf(cand[nc++], sizeof(cand[0]), "build/ccr.json");
    snprintf(cand[nc++], sizeof(cand[0]), "ccr.json");

    for(int i = 0; i < nc; i++){
        if(file_exists(cand[i])){
            snprintf(buf, cap, "%s", cand[i]);
            return buf;
        }
    }
    snprintf(buf, cap, "%s", cand[0]);
    return buf;
}

static int is_on_val(const mt_json_value *v, const char *key){
    const char *s = mt_json_get_string(v, key);
    if(s && *s){
        return !strcasecmp(s, "ON") || !strcasecmp(s, "true") ||
               !strcasecmp(s, "yes") || !strcmp(s, "1");
    }
    int b = 0;
    if(mt_json_get_bool(v, key, &b) == 0) return b;
    int n = 0;
    if(mt_json_get_int(v, key, &n) == 0) return n != 0;
    return 0;
}

int mt_ccr_read(const char *path, int *on){
    for(int i = 0; i < mt_ccr_count; i++) on[i] = 0;
    FILE *fp = fopen(path, "rb");
    if(!fp) return -1;
    if(fseek(fp, 0, SEEK_END) != 0){ fclose(fp); return -1; }
    long sz = ftell(fp);
    if(sz < 0 || sz > 262144){ fclose(fp); return -1; }
    rewind(fp);
    char *buf = (char*)malloc((size_t)sz + 1);
    if(!buf){ fclose(fp); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    char err[256] = {0};
    mt_json_value *v = mt_json_parse(buf, err, sizeof(err));
    free(buf);
    if(!v) return -1;
    for(int i = 0; i < mt_ccr_count; i++)
        on[i] = is_on_val(v, mt_ccr_items[i].name);
    mt_json_free(v);
    return 0;
}

int mt_ccr_write(const char *path, const int *on){
    FILE *fp = fopen(path, "wb");
    if(!fp) return -1;
    fprintf(fp, "{\n");
    for(int i = 0; i < mt_ccr_count; i++){
        fprintf(fp, "  \"%s\": \"%s\"%s\n", mt_ccr_items[i].name,
                on[i] ? "ON" : "OFF", i + 1 < mt_ccr_count ? "," : "");
    }
    fprintf(fp, "}\n");
    if(fclose(fp) != 0) return -1;
    return 0;
}

void mt_ccr_apply(const char *argv0){
    char path[1088];
    mt_ccr_path(argv0, path, sizeof(path));
    int on[16];
    if(mt_ccr_count > 16) return;
    if(mt_ccr_read(path, on) != 0) return;
    for(int i = 0; i < mt_ccr_count; i++){
        if(on[i]) setenv(mt_ccr_items[i].env, mt_ccr_items[i].on_val, 1);
    }
}
