#include "mt_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <math.h>

/* 
我们走在通往明天的路上
幻想着幸福 噢幻想着方向
你说我还拥有希望和力量
可为什么我的心里
却还是充满这绝望
我们走在通往明天的路上
幻想着幸福 噢幻想着方向
你说我还拥有希望和力量
可为什么我的心里
却还是充满这绝望
有人忙着破碎 有人拼命完整
从工厂到病房 这共享的剧本
你说这是温床噢这里是天堂
可为什么我的面前
有的却只是一堵墙
一堵墙
一堵墙
一堵墙
到底哪里才是通往幸福的阶梯
千万不同脸庞却还刻着同种悲伤
我们是否沉默 接受变幻 接受苦难
难道世上唯一公平
真的就只剩这死亡
这死亡
这死亡
这死亡
*/
typedef enum {
    JV_NULL = 0,
    JV_BOOL,
    JV_NUM,
    JV_STR,
    JV_ARR,
    JV_OBJ
} jtype;

struct mt_json_value {
    jtype type;
    union {
        int boolean;
        double number;
        char *str;
        struct { mt_json_value **items; size_t n; } arr;
        struct { char **keys; mt_json_value **vals; size_t n; } obj;
    } u;
};

typedef struct {
    char  *p;
    size_t len;
    size_t cap;
    int    err;
} jstrbuf;

typedef struct {
    const char *base;
    const char *p;
    const char *end;
    char       *err;
    size_t      errlen;
    int         depth;
} jparser;

static void jerr(jparser *ps, const char *msg){
    if(ps->err && ps->errlen)
        snprintf(ps->err, ps->errlen, "%s near byte %ld", msg, (long)(ps->p - ps->base));
}

static int js_reserve(jstrbuf *b, size_t extra){
    if(b->err) return -1;
    if(extra > SIZE_MAX - b->len - 1){ b->err = 1; return -1; }
    size_t need = b->len + extra + 1;
    if(need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 64;
    while(cap < need){
        if(cap > SIZE_MAX / 2){ cap = need; break; }
        cap *= 2;
    }
    char *p = (char*)realloc(b->p, cap);
    if(!p){ b->err = 1; return -1; }
    b->p = p; b->cap = cap;
    return 0;
}

static int js_putc(jstrbuf *b, unsigned char c){
    if(js_reserve(b, 1) != 0) return -1;
    b->p[b->len++] = (char)c;
    b->p[b->len] = 0;
    return 0;
}

static int js_put_utf8(jstrbuf *b, unsigned cp){
    if(cp == 0) return -1; /* C strings cannot represent embedded NUL safely */
    if(cp <= 0x7f) return js_putc(b, (unsigned char)cp);
    if(cp <= 0x7ff){
        if(js_putc(b, (unsigned char)(0xC0 | (cp >> 6))) != 0) return -1;
        return js_putc(b, (unsigned char)(0x80 | (cp & 0x3F)));
    }
    if(cp <= 0xffff){
        if(js_putc(b, (unsigned char)(0xE0 | (cp >> 12))) != 0) return -1;
        if(js_putc(b, (unsigned char)(0x80 | ((cp >> 6) & 0x3F))) != 0) return -1;
        return js_putc(b, (unsigned char)(0x80 | (cp & 0x3F)));
    }
    if(cp <= 0x10ffff){
        if(js_putc(b, (unsigned char)(0xF0 | (cp >> 18))) != 0) return -1;
        if(js_putc(b, (unsigned char)(0x80 | ((cp >> 12) & 0x3F))) != 0) return -1;
        if(js_putc(b, (unsigned char)(0x80 | ((cp >> 6) & 0x3F))) != 0) return -1;
        return js_putc(b, (unsigned char)(0x80 | (cp & 0x3F)));
    }
    return -1;
}

static void skip_ws(jparser *ps){
    while(ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\r' || *ps->p == '\n')) ps->p++;
}

static int hexval(char c){
    if(c >= '0' && c <= '9') return c - '0';
    if(c >= 'a' && c <= 'f') return c - 'a' + 10;
    if(c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex4(jparser *ps, unsigned *out){
    if(ps->end - ps->p < 4) return -1;
    unsigned v = 0;
    for(int i = 0; i < 4; i++){
        int h = hexval(ps->p[i]);
        if(h < 0) return -1;
        v = (v << 4) | (unsigned)h;
    }
    ps->p += 4;
    *out = v;
    return 0;
}

static char *parse_string(jparser *ps){
    if(ps->p >= ps->end || *ps->p != '"'){ jerr(ps, "expected string"); return NULL; }
    ps->p++;
    jstrbuf b = {0};
    while(ps->p < ps->end){
        unsigned char c = (unsigned char)*ps->p++;
        if(c == '"'){
            if(b.err){ free(b.p); return NULL; }
            if(!b.p){ b.p = (char*)calloc(1, 1); if(!b.p) return NULL; }
            return b.p;
        }
        if(c < 0x20){ jerr(ps, "control character in string"); free(b.p); return NULL; }
        if(c != '\\'){
            if(js_putc(&b, c) != 0){ jerr(ps, "out of memory"); free(b.p); return NULL; }
            continue;
        }
        if(ps->p >= ps->end){ jerr(ps, "truncated escape"); free(b.p); return NULL; }
        unsigned char e = (unsigned char)*ps->p++;
        switch(e){
            case '"': case '\\': case '/': if(js_putc(&b, e) != 0) goto oom; break;
            case 'b': if(js_putc(&b, '\b') != 0) goto oom; break;
            case 'f': if(js_putc(&b, '\f') != 0) goto oom; break;
            case 'n': if(js_putc(&b, '\n') != 0) goto oom; break;
            case 'r': if(js_putc(&b, '\r') != 0) goto oom; break;
            case 't': if(js_putc(&b, '\t') != 0) goto oom; break;
            case 'u': {
                unsigned cp = 0;
                if(parse_hex4(ps, &cp) != 0){ jerr(ps, "bad \\u escape"); free(b.p); return NULL; }
                if(cp >= 0xD800 && cp <= 0xDBFF){
                    if(ps->end - ps->p < 6 || ps->p[0] != '\\' || ps->p[1] != 'u'){
                        jerr(ps, "missing low surrogate"); free(b.p); return NULL;
                    }
                    ps->p += 2;
                    unsigned lo = 0;
                    if(parse_hex4(ps, &lo) != 0 || lo < 0xDC00 || lo > 0xDFFF){
                        jerr(ps, "bad low surrogate"); free(b.p); return NULL;
                    }
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if(cp >= 0xDC00 && cp <= 0xDFFF){
                    jerr(ps, "unexpected low surrogate"); free(b.p); return NULL;
                }
                if(js_put_utf8(&b, cp) != 0){ jerr(ps, "invalid unicode code point"); free(b.p); return NULL; }
                break;
            }
            default:
                jerr(ps, "bad escape"); free(b.p); return NULL;
        }
    }
    jerr(ps, "unterminated string");
    free(b.p);
    return NULL;
oom:
    jerr(ps, "out of memory");
    free(b.p);
    return NULL;
}

static mt_json_value *parse_value(jparser *ps);
static void free_value(mt_json_value *v);

static mt_json_value *new_value(jtype t){
    mt_json_value *v = (mt_json_value*)calloc(1, sizeof(*v));
    if(v) v->type = t;
    return v;
}

static mt_json_value *parse_array(jparser *ps){
    if(ps->depth++ > 64){ jerr(ps, "JSON nesting too deep"); ps->depth--; return NULL; }
    mt_json_value *v = new_value(JV_ARR);
    if(!v){ ps->depth--; return NULL; }
    ps->p++; /* [ */
    skip_ws(ps);
    if(ps->p < ps->end && *ps->p == ']'){ ps->p++; ps->depth--; return v; }
    size_t cap = 0;                       /* 分配容量只在本函数内有效；items 多分配不影响 n 与释放 */
    while(ps->p < ps->end){
        mt_json_value *item = parse_value(ps);
        if(!item) goto fail;
        if(v->u.arr.n == cap){
            size_t ncap = cap ? cap * 2 : 8;
            if(ncap < cap || ncap > SIZE_MAX / sizeof(v->u.arr.items[0])){
                free_value(item); jerr(ps, "array too large"); goto fail;
            }
            mt_json_value **p = (mt_json_value**)realloc(v->u.arr.items, ncap * sizeof(*p));
            if(!p){ free_value(item); jerr(ps, "out of memory"); goto fail; }
            v->u.arr.items = p;
            cap = ncap;
        }
        v->u.arr.items[v->u.arr.n++] = item;
        skip_ws(ps);
        if(ps->p >= ps->end) goto fail;
        if(*ps->p == ']'){ ps->p++; ps->depth--; return v; }
        if(*ps->p != ','){ jerr(ps, "expected , or ]"); goto fail; }
        ps->p++;
    }
fail:
    free_value(v);
    ps->depth--;
    return NULL;
}

static mt_json_value *parse_object(jparser *ps){
    if(ps->depth++ > 64){ jerr(ps, "JSON nesting too deep"); ps->depth--; return NULL; }
    mt_json_value *v = new_value(JV_OBJ);
    if(!v){ ps->depth--; return NULL; }
    ps->p++; /* { */
    skip_ws(ps);
    if(ps->p < ps->end && *ps->p == '}'){ ps->p++; ps->depth--; return v; }
    while(ps->p < ps->end){
        char *key = parse_string(ps);
        if(!key) goto fail;
        skip_ws(ps);
        if(ps->p >= ps->end || *ps->p != ':'){ free(key); jerr(ps, "expected :"); goto fail; }
        ps->p++;
        mt_json_value *val = parse_value(ps);
        if(!val){ free(key); goto fail; }
        if(v->u.obj.n >= SIZE_MAX / sizeof(v->u.obj.keys[0])){ free(key); free_value(val); jerr(ps, "object too large"); goto fail; }
        char **kp = (char**)realloc(v->u.obj.keys, (v->u.obj.n + 1) * sizeof(*kp));
        if(!kp){ free(key); free_value(val); jerr(ps, "out of memory"); goto fail; }
        v->u.obj.keys = kp;
        mt_json_value **vp = (mt_json_value**)realloc(v->u.obj.vals, (v->u.obj.n + 1) * sizeof(*vp));
        if(!vp){ free(key); free_value(val); jerr(ps, "out of memory"); goto fail; }
        v->u.obj.vals = vp;
        v->u.obj.keys[v->u.obj.n] = key;
        v->u.obj.vals[v->u.obj.n] = val;
        v->u.obj.n++;
        skip_ws(ps);
        if(ps->p >= ps->end) goto fail;
        if(*ps->p == '}'){ ps->p++; ps->depth--; return v; }
        if(*ps->p != ','){ jerr(ps, "expected , or }"); goto fail; }
        ps->p++;
        skip_ws(ps);
    }
fail:
    free_value(v);
    ps->depth--;
    return NULL;
}

static mt_json_value *parse_value(jparser *ps){
    skip_ws(ps);
    if(ps->p >= ps->end){ jerr(ps, "unexpected end"); return NULL; }
    switch(*ps->p){
        case 'n':
            if(ps->end - ps->p >= 4 && memcmp(ps->p, "null", 4) == 0){ ps->p += 4; return new_value(JV_NULL); }
            jerr(ps, "invalid literal"); return NULL;
        case 't':
            if(ps->end - ps->p >= 4 && memcmp(ps->p, "true", 4) == 0){ ps->p += 4; mt_json_value *v = new_value(JV_BOOL); if(v) v->u.boolean = 1; return v; }
            jerr(ps, "invalid literal"); return NULL;
        case 'f':
            if(ps->end - ps->p >= 5 && memcmp(ps->p, "false", 5) == 0){ ps->p += 5; return new_value(JV_BOOL); }
            jerr(ps, "invalid literal"); return NULL;
        case '"': {
            char *s = parse_string(ps);
            if(!s) return NULL;
            mt_json_value *v = new_value(JV_STR);
            if(!v){ free(s); return NULL; }
            v->u.str = s;
            return v;
        }
        case '[': return parse_array(ps);
        case '{': return parse_object(ps);
        default: break;
    }
    if(*ps->p == '-' || (*ps->p >= '0' && *ps->p <= '9')){
        char *endptr = NULL;
        errno = 0;
        double d = strtod(ps->p, &endptr);
        if(endptr == ps->p || errno == ERANGE || !isfinite(d)){ jerr(ps, "bad number"); return NULL; }
        ps->p = endptr;
        mt_json_value *v = new_value(JV_NUM);
        if(!v) return NULL;
        v->u.number = d;
        return v;
    }
    jerr(ps, "unexpected token");
    return NULL;
}

mt_json_value *mt_json_parse(const char *text, char *err, size_t errlen){
    if(!text){ if(err && errlen) snprintf(err, errlen, "empty JSON"); return NULL; }
    jparser ps = { text, text, text + strlen(text), err, errlen, 0 };
    if(err && errlen) err[0] = 0;
    mt_json_value *v = parse_value(&ps);
    if(!v) return NULL;
    skip_ws(&ps);
    if(ps.p != ps.end){ jerr(&ps, "trailing data"); free_value(v); return NULL; }
    return v;
}

static void free_value(mt_json_value *v){
    if(!v) return;
    if(v->type == JV_STR){ free(v->u.str); }
    else if(v->type == JV_ARR){
        for(size_t i = 0; i < v->u.arr.n; i++) free_value(v->u.arr.items[i]);
        free(v->u.arr.items);
    } else if(v->type == JV_OBJ){
        for(size_t i = 0; i < v->u.obj.n; i++){ free(v->u.obj.keys[i]); free_value(v->u.obj.vals[i]); }
        free(v->u.obj.keys);
        free(v->u.obj.vals);
    }
    free(v);
}

void mt_json_free(mt_json_value *v){ free_value(v); }

static mt_json_value *obj_get(const mt_json_value *v, const char *key){
    if(!v || v->type != JV_OBJ || !key) return NULL;
    mt_json_value *found = NULL;
    for(size_t i = 0; i < v->u.obj.n; i++)
        if(strcmp(v->u.obj.keys[i], key) == 0) found = v->u.obj.vals[i];
    return found;
}

const char *mt_json_get_string(const mt_json_value *v, const char *key){
    mt_json_value *x = obj_get(v, key);
    return (x && x->type == JV_STR) ? x->u.str : NULL;
}

static const char *last_string_rec(const mt_json_value *v, const char *key){
    if(!v) return NULL;
    if(v->type == JV_ARR){
        const char *found = NULL;
        for(size_t i = 0; i < v->u.arr.n; i++){
            const char *s = last_string_rec(v->u.arr.items[i], key);
            if(s) found = s;
        }
        return found;
    }
    if(v->type != JV_OBJ) return NULL;
    const char *found = NULL;
    for(size_t i = 0; i < v->u.obj.n; i++){
        if(strcmp(v->u.obj.keys[i], key) == 0 && v->u.obj.vals[i]->type == JV_STR)
            found = v->u.obj.vals[i]->u.str;
        const char *sub = last_string_rec(v->u.obj.vals[i], key);
        if(sub) found = sub;
    }
    return found;
}

const char *mt_json_get_last_string(const mt_json_value *v, const char *key){
    return last_string_rec(v, key);
}

int mt_json_get_int(const mt_json_value *v, const char *key, int *out){
    mt_json_value *x = obj_get(v, key);
    if(!x) return 0;
    if(x->type != JV_NUM || x->u.number < (double)INT_MIN || x->u.number > (double)INT_MAX || floor(x->u.number) != x->u.number)
        return -1;
    *out = (int)x->u.number;
    return 1;
}

int mt_json_get_number(const mt_json_value *v, const char *key, double *out){
    mt_json_value *x = obj_get(v, key);
    if(!x) return 0;
    if(x->type != JV_NUM || !isfinite(x->u.number)) return -1;
    *out = x->u.number;
    return 1;
}

const char *mt_json_as_string(const mt_json_value *v){
    return (v && v->type == JV_STR) ? v->u.str : NULL;
}

int mt_json_as_int(const mt_json_value *v, int *out){
    if(!v || v->type != JV_NUM) return -1;
    if(v->u.number < (double)INT_MIN || v->u.number > (double)INT_MAX || floor(v->u.number) != v->u.number)
        return -1;
    *out = (int)v->u.number;
    return 0;
}

int mt_json_get_bool(const mt_json_value *v, const char *key, int *out){
    mt_json_value *x = obj_get(v, key);
    if(!x) return 0;
    if(x->type != JV_BOOL) return -1;
    *out = x->u.boolean;
    return 1;
}

int mt_json_array_size(const mt_json_value *v, const char *key){
    const mt_json_value *x = obj_get(v, key);
    if(!x || x->type != JV_ARR) return -1;
    if(x->u.arr.n > (size_t)INT_MAX) return -1;
    return (int)x->u.arr.n;
}

const mt_json_value *mt_json_array_at(const mt_json_value *v, const char *key, int idx){
    const mt_json_value *x = obj_get(v, key);
    if(!x || x->type != JV_ARR || idx < 0 || (size_t)idx >= x->u.arr.n) return NULL;
    return x->u.arr.items[idx];
}
