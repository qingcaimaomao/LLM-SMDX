/* GGUF */

#include "mt_gguf.h"
#include "mt_quant.h"
#include "mt_log.h"
#include <stdio.h>
#include <stdarg.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>

static char g_gguf_err[256];

static void gguf_set_err(const char *fmt, ...){
    va_list ap; va_start(ap, fmt);
    vsnprintf(g_gguf_err, sizeof g_gguf_err, fmt, ap);
    va_end(ap);
}

const char *mt_gguf_error(void){
    return g_gguf_err[0] ? g_gguf_err : "unknown error";
}

static uint16_t rd_u16(const uint8_t *p){return (uint16_t)p[0]|((uint16_t)p[1]<<8);}
static uint32_t rd_u32(const uint8_t *p){return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);}
static uint64_t rd_u64(const uint8_t *p){return (uint64_t)rd_u32(p)|((uint64_t)rd_u32(p+4)<<32);}
static uint64_t align_up(uint64_t v,uint64_t a){return (v+a-1)&~(a-1);}

static char *read_str(const uint8_t *buf,uint64_t len,uint64_t *pos){
    if(*pos>len||len-*pos<8)return NULL;
    uint64_t n=rd_u64(buf+*pos);*pos+=8;

    if(n>len-*pos)return NULL;
    char *s=malloc(n+1); if(!s)return NULL;
    memcpy(s,buf+*pos,n);s[n]=0;*pos+=n;return s;
}

static void free_kv_value(uint32_t type, void *v);

static int read_val_impl(const uint8_t *buf,uint64_t len,uint64_t *pos,uint32_t type,void **out,int depth){
    if(depth > 64) return -1;
    if(!out) return -1;
    *out = NULL;

    #define MT_NEED(k) do{ if(*pos>=len || len-*pos<(uint64_t)(k)) return -1; }while(0)
    switch(type){
    case MT_GGUF_TYPE_UINT8:  MT_NEED(1);*out=malloc(1);if(!*out)return -1;*(uint8_t*)*out=buf[(*pos)++];return 0;
    case MT_GGUF_TYPE_INT8:   MT_NEED(1);*out=malloc(1);if(!*out)return -1;*(int8_t*)*out=(int8_t)buf[(*pos)++];return 0;
    case MT_GGUF_TYPE_UINT16: MT_NEED(2);*out=malloc(2);if(!*out)return -1;*(uint16_t*)*out=rd_u16(buf+*pos);*pos+=2;return 0;
    case MT_GGUF_TYPE_INT16:  MT_NEED(2);*out=malloc(2);if(!*out)return -1;*(int16_t*)*out=(int16_t)rd_u16(buf+*pos);*pos+=2;return 0;
    case MT_GGUF_TYPE_UINT32: MT_NEED(4);*out=malloc(4);if(!*out)return -1;*(uint32_t*)*out=rd_u32(buf+*pos);*pos+=4;return 0;
    case MT_GGUF_TYPE_INT32:  MT_NEED(4);*out=malloc(4);if(!*out)return -1;*(int32_t*)*out=(int32_t)rd_u32(buf+*pos);*pos+=4;return 0;
    case MT_GGUF_TYPE_FLOAT32:MT_NEED(4);{uint32_t u=rd_u32(buf+*pos);float v;memcpy(&v,&u,4);*out=malloc(4);if(!*out)return -1;*(float*)*out=v;*pos+=4;return 0;}
    case MT_GGUF_TYPE_BOOL:   MT_NEED(1);*out=malloc(1);if(!*out)return -1;*(uint8_t*)*out=buf[(*pos)++]?1:0;return 0;
    case MT_GGUF_TYPE_UINT64: MT_NEED(8);*out=malloc(8);if(!*out)return -1;*(uint64_t*)*out=rd_u64(buf+*pos);*pos+=8;return 0;
    case MT_GGUF_TYPE_INT64:  MT_NEED(8);*out=malloc(8);if(!*out)return -1;*(int64_t*)*out=(int64_t)rd_u64(buf+*pos);*pos+=8;return 0;
    case MT_GGUF_TYPE_FLOAT64:MT_NEED(8);{uint64_t u=rd_u64(buf+*pos);double v;memcpy(&v,&u,8);*out=malloc(8);if(!*out)return -1;*(double*)*out=v;*pos+=8;return 0;}
    case MT_GGUF_TYPE_STRING: *out=read_str(buf,len,pos);return *out?0:-1;
    case MT_GGUF_TYPE_ARRAY:{
        if(*pos+12>len)return -1;
        uint32_t et=rd_u32(buf+*pos);*pos+=4;
        uint64_t cnt=rd_u64(buf+*pos);*pos+=8;
        if(cnt > (1ULL << 20) || cnt > len-*pos) return -1;
        uint64_t min_elem = 1;
        if(et == MT_GGUF_TYPE_STRING) min_elem = 8;
        else if(et == MT_GGUF_TYPE_ARRAY) min_elem = 12;
        else if(et == MT_GGUF_TYPE_UINT16 || et == MT_GGUF_TYPE_INT16) min_elem = 2;
        else if(et == MT_GGUF_TYPE_UINT32 || et == MT_GGUF_TYPE_INT32 ||
                et == MT_GGUF_TYPE_FLOAT32) min_elem = 4;
        else if(et == MT_GGUF_TYPE_UINT64 || et == MT_GGUF_TYPE_INT64 ||
                et == MT_GGUF_TYPE_FLOAT64) min_elem = 8;
        if(min_elem && cnt > (len-*pos) / min_elem) return -1;
        void **items=calloc(cnt?cnt:1,sizeof(void*));
        if(!items)return -1;
        for(uint64_t i=0;i<cnt;i++){
            if(read_val_impl(buf,len,pos,et,&items[i],depth+1)!=0){
                for(uint64_t j=0;j<i;j++)free(items[j]);
                free(items);return -1;
            }
        }
        mt_gguf_array *arr = calloc(1, sizeof(mt_gguf_array));
        if(!arr){ for(uint64_t j=0;j<cnt;j++) free_kv_value(et, items[j]); free(items); return -1; }
        arr->type = et;
        arr->count = cnt;
        arr->items = items;
        *out = arr;
        return 0;
    }
    default:return -1;
    }
    #undef MT_NEED
}

static int read_val(const uint8_t *buf,uint64_t len,uint64_t *pos,uint32_t type,void **out){
    return read_val_impl(buf,len,pos,type,out,0);
}

mt_gguf_file *mt_mtmd_open(const char *path, int prefer_mmap);

static uint64_t mt_tensor_bytes(const mt_gguf_tensor_info *ti);

static int mt_build_name_idx(mt_gguf_file *f);

mt_gguf_file *mt_gguf_open(const char *path,int prefer_mmap){
    g_gguf_err[0] = 0;
    {
        int t = open(path, O_RDONLY);
        if(t >= 0){
            uint8_t h[8];
            if(pread(t, h, 8, 0) == 8 && memcmp(h, "MTMD", 4) == 0){
                close(t);
                return mt_mtmd_open(path, prefer_mmap);
            }
            close(t);
        }
    }
    int fd=open(path,O_RDONLY); if(fd<0){
        gguf_set_err("cannot open '%s': %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if(fstat(fd,&st)!=0 || st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX){
        gguf_set_err("cannot stat '%s': %s", path, strerror(errno));
        close(fd); return NULL;
    }
    uint64_t file_size=(uint64_t)st.st_size;
    uint8_t *base=NULL; int mmap_ok=0;

    if(prefer_mmap&&file_size>=24){
        void *m=mmap(NULL,file_size,PROT_READ,MAP_SHARED,fd,0);
        if(m!=MAP_FAILED){base=m;mmap_ok=1;madvise(m,file_size,MADV_SEQUENTIAL);
            posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);}
    }
    if(!base){
        base=malloc(file_size);
        if(!base){

            void *m=mmap(NULL,file_size,PROT_READ,MAP_SHARED,fd,0);
            if(m==MAP_FAILED){
                gguf_set_err("out of memory reading '%s'", path);
                close(fd); return NULL;
            }
            base=m;mmap_ok=1;
            madvise(m,file_size,MADV_SEQUENTIAL);
        }else{

            size_t got=0;
            while(got<file_size){
                ssize_t r=pread(fd,base+got,file_size-got,(off_t)got);
                if(r<=0){
                    gguf_set_err("read error on '%s': %s", path, strerror(errno));
                    free(base); close(fd); return NULL;
                }
                got+=(size_t)r;
            }
        }
    }

    mt_gguf_file *f=calloc(1,sizeof(*f));
    if(!f){ free(base); close(fd); return NULL; }
    f->fd=-1;
    f->fd=fd;f->file_size=file_size;f->use_mmap=mmap_ok;
    f->map_base=base;f->map_len=file_size;

    if(mt_gguf_parse_header(base, file_size, f) != 0) goto fail;

    mt_build_name_idx(f);
    f->data_base=base+f->data_section_offset;
    return f;

fail:
    if(!g_gguf_err[0])
        gguf_set_err("'%s' is not a valid GGUF file (corrupt or truncated)", path);
    mt_gguf_close(f); return NULL;
}

int mt_gguf_validate_tensor_layout(mt_gguf_file *f);

int mt_gguf_parse_header(const uint8_t *base, uint64_t file_size, mt_gguf_file *f){
    if(file_size<24){
        gguf_set_err("file is too small to be GGUF (%llu bytes)", (unsigned long long)file_size);
        return -1;
    }
    if(rd_u32(base)!=MT_GGUF_MAGIC){
        gguf_set_err("bad GGUF magic (not a GGUF/MTMD file)");
        return -1;
    }
    f->version=rd_u32(base+4);
    f->tensor_count=rd_u64(base+8);
    f->kv_count=rd_u64(base+16);
    if(f->version < 2 || f->version > 3){
        gguf_set_err("unsupported GGUF version %u (need 2 or 3)", f->version);
        return -1;
    }
    if(f->tensor_count > (1ULL << 20) || f->kv_count > (1ULL << 20)){
        gguf_set_err("implausible header counts (%llu tensors, %llu metadata)",
                     (unsigned long long)f->tensor_count, (unsigned long long)f->kv_count);
        return -1;
    }
    uint64_t remain = file_size - 24;
    if(f->kv_count > remain / 13 + 1 || f->tensor_count > remain / 24 + 1) return -1;
    uint64_t pos=24;

    f->kvs=calloc(f->kv_count?f->kv_count:1,sizeof(mt_gguf_kv));
    if(!f->kvs)return -1;
    for(uint64_t i=0;i<f->kv_count;i++){
        char *key=read_str(base,file_size,&pos); if(!key)return -1;
        if(pos+4>file_size){free(key);return -1;}
        uint32_t type=rd_u32(base+pos);pos+=4;
        void *val=NULL;
        if(read_val(base,file_size,&pos,type,&val)!=0){free(key);return -1;}
        f->kvs[i].key=key;f->kvs[i].type=type;f->kvs[i].value=val;
    }

    f->tensors=calloc(f->tensor_count?f->tensor_count:1,sizeof(mt_gguf_tensor_info));
    if(!f->tensors)return -1;
    for(uint64_t i=0;i<f->tensor_count;i++){
        char *name=read_str(base,file_size,&pos);
        if(!name||pos+4>file_size){free(name);return -1;}
        uint32_t nd=rd_u32(base+pos);pos+=4;
        if(nd==0 || nd>4 || pos > file_size || (file_size-pos) < (uint64_t)nd*8+12){free(name);return -1;}
        f->tensors[i].name=name;f->tensors[i].n_dims=nd;
        for(uint32_t d=0;d<nd;d++){f->tensors[i].dims[d]=rd_u64(base+pos);pos+=8;}
        f->tensors[i].type=rd_u32(base+pos);pos+=4;
        f->tensors[i].offset=rd_u64(base+pos);pos+=8;
    }

    f->data_section_offset=align_up(pos,MT_TENSOR_ALIGNMENT);
    if(f->data_section_offset>file_size)return -1;
    if(f->file_size >= f->data_section_offset && mt_gguf_validate_tensor_layout(f) != 0) return -1;
    return 0;
}

static void free_kv_value(uint32_t type, void *v){
    if(!v) return;
    if(type == MT_GGUF_TYPE_ARRAY){
        mt_gguf_array *a = (mt_gguf_array*)v;
        void **items = (void**)a->items;
        for(uint64_t i = 0; i < a->count; i++) free_kv_value(a->type, items ? items[i] : NULL);
        free(a->items);
        free(a);
        return;
    }
    free(v);
}

void mt_gguf_close(mt_gguf_file *f){
    if(!f)return;
    if(f->meta_buf){ free(f->meta_buf); f->meta_buf = NULL; }
    if(f->tensors){
        for(uint64_t i = 0; i < f->tensor_count; i++){
            if(f->tensors[i].q4_cache){ free(f->tensors[i].q4_cache); f->tensors[i].q4_cache = NULL; }
            if(f->tensors[i].q5r_cache && !f->tensors[i].q5r_borrowed){ free(f->tensors[i].q5r_cache); }
            f->tensors[i].q5r_cache = NULL;
            f->tensors[i].q4_bytes = 0;
        }
    }
    if(f->q4_out_cache){ free(f->q4_out_cache); f->q4_out_cache = NULL; f->q4_out_bytes = 0; }

    if(f->name_idx){ free(f->name_idx); f->name_idx = NULL; }
    if(f->map_base){
        if(f->use_mmap)munmap(f->map_base,f->map_len);
        else free(f->map_base);
    }
    if(f->fd>=0)close(f->fd);
    if(f->kvs){
        for(uint64_t i=0;i<f->kv_count;i++){free(f->kvs[i].key);free_kv_value(f->kvs[i].type, f->kvs[i].value);}
        free(f->kvs);
    }
    if(f->tensors){
        for(uint64_t i=0;i<f->tensor_count;i++)free(f->tensors[i].name);
        free(f->tensors);
    }
    free(f);
}

static uint64_t mt_tensor_bytes(const mt_gguf_tensor_info *ti){
    if(!ti || ti->n_dims == 0 || ti->n_dims > 4) return 0;
    uint64_t n = 1;
    for(uint32_t i = 0; i < ti->n_dims && i < 4; i++){
        if(ti->dims[i] == 0) return 0;
        if(n > ((uint64_t)-1) / ti->dims[i]) return 0;
        n *= ti->dims[i];
    }
    int blck = mt_type_blck(ti->type), tsz = mt_type_size(ti->type);
    if(blck <= 0 || tsz <= 0) return 0;
    if(n % (uint64_t)blck != 0) return 0;
    uint64_t blocks = n / (uint64_t)blck;
    if(blocks > UINT64_MAX / (uint64_t)tsz) return 0;
    return blocks * (uint64_t)tsz;
}

typedef struct { uint64_t off, end; } mt_span;
static int span_cmp(const void *a, const void *b){
    const mt_span *x = (const mt_span*)a, *y = (const mt_span*)b;
    return x->off < y->off ? -1 : (x->off > y->off ? 1 : 0);
}

int mt_gguf_validate_tensor_layout(mt_gguf_file *f){
    if(!f) return -1;
    uint64_t data_size = f->file_size - f->data_section_offset;
    if(f->tensor_count == 0) return 0;
    mt_span *spans = (mt_span*)malloc((size_t)f->tensor_count * sizeof(*spans));
    if(!spans) return -1;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        mt_gguf_tensor_info *t = &f->tensors[i];
        uint64_t bytes = mt_tensor_bytes(t);
        if(bytes == 0 || (t->offset % MT_TENSOR_ALIGNMENT) != 0){
            free(spans); return -1;
        }
        if(t->offset > data_size || bytes > data_size - t->offset){
            free(spans); return -1;
        }
        spans[i].off = t->offset;
        spans[i].end = t->offset + bytes;
    }
    qsort(spans, (size_t)f->tensor_count, sizeof(*spans), span_cmp);
    for(uint64_t i = 1; i < f->tensor_count; i++){
        if(spans[i].off < spans[i-1].end &&
           !(spans[i].off == spans[i-1].off && spans[i].end == spans[i-1].end)){
            free(spans); return -1;
        }
    }
    free(spans);
    return 0;
}

const uint8_t *mt_gguf_tensor_data(mt_gguf_file *f,const mt_gguf_tensor_info *ti){

    if(!f || !f->data_base || !ti) return NULL;
    uint64_t bytes = mt_tensor_bytes(ti);
    if(bytes == 0) return NULL;
    if(f->data_section_offset > ((uint64_t)-1) - ti->offset) return NULL;
    uint64_t abs = f->data_section_offset + ti->offset;
    if(abs >= f->file_size || abs > ((uint64_t)-1) - bytes) return NULL;
    if(abs + bytes > f->file_size) return NULL;
    return f->data_base + ti->offset;
}

int mt_gguf_tensor_pread(mt_gguf_file *f,const mt_gguf_tensor_info *ti,
                         void *dst,size_t len){
    if(!f || !ti || !dst) return -1;
    uint64_t bytes = mt_tensor_bytes(ti);
    if(bytes == 0 || (uint64_t)len > bytes) return -1;
    if(f->data_section_offset > ((uint64_t)-1) - ti->offset) return -1;
    uint64_t abs = f->data_section_offset + ti->offset;
    if(abs >= f->file_size || (uint64_t)len > f->file_size - abs) return -1;
    ssize_t got = pread(f->fd, dst, len, (off_t)abs);
    return got == (ssize_t)len ? 0 : -1;
}

mt_gguf_kv *mt_gguf_find_kv(mt_gguf_file *f,const char *key){
    for(uint64_t i=0;i<f->kv_count;i++)
        if(strcmp(f->kvs[i].key,key)==0)return &f->kvs[i];
    return NULL;
}
static uint32_t mt_name_hash(const char *s){
    uint32_t h = 2166136261u;
    while(*s){ h ^= (uint32_t)(unsigned char)*s++; h *= 16777619u; }
    return h ? h : 1u;
}

static int mt_build_name_idx(mt_gguf_file *f){
    uint64_t cap = 1;

    if(f->tensor_count > (1ull<<23)) return -1;
    while(cap < f->tensor_count*2) cap <<= 1;
    uint32_t *idx = (uint32_t*)calloc((size_t)cap, sizeof(uint32_t));
    if(!idx) return -1;
    for(uint64_t i = 0; i < f->tensor_count; i++){
        uint32_t h = mt_name_hash(f->tensors[i].name) & (uint32_t)(cap-1);
        while(idx[h]) h = (h+1) & (uint32_t)(cap-1);
        idx[h] = (uint32_t)(i+1);
    }
    f->name_idx = idx;
    f->name_idx_cap = (uint32_t)cap;
    return 0;
}

mt_gguf_tensor_info *mt_gguf_find_tensor(mt_gguf_file *f,const char *name){
    if(f->tensor_count == 0) return NULL;
    if(!f->name_idx && mt_build_name_idx(f) != 0){
        for(uint64_t i=0;i<f->tensor_count;i++)
            if(strcmp(f->tensors[i].name,name)==0)return &f->tensors[i];
        return NULL;
    }
    uint32_t cap = f->name_idx_cap;
    uint32_t h = mt_name_hash(name) & (cap-1);
    for(uint32_t probe = 0; probe < cap; probe++){
        uint32_t v = f->name_idx[h];
        if(!v) return NULL;
        mt_gguf_tensor_info *t = &f->tensors[v-1];
        if(strcmp(t->name, name) == 0) return t;
        h = (h+1) & (cap-1);
    }
    return NULL;
}

void mt_gguf_dump(mt_gguf_file *f){
    printf("[GGUF] version=%u tensors=%llu kv=%llu mmap=%s data_off=%llu\n",
           f->version,(unsigned long long)f->tensor_count,
           (unsigned long long)f->kv_count,f->use_mmap?"on":"off",
           (unsigned long long)f->data_section_offset);
    for(uint64_t i=0;i<f->kv_count&&i<8;i++)
        printf("  kv[%llu] %s type=%u\n",(unsigned long long)i,
               f->kvs[i].key,f->kvs[i].type);
    for(uint64_t i=0;i<f->tensor_count&&i<6;i++){
        mt_gguf_tensor_info *t=&f->tensors[i];
        printf("  tensor[%llu] %s dims=%u type=%u off=%llu\n",
               (unsigned long long)i,t->name,t->n_dims,t->type,
               (unsigned long long)t->offset);
    }
}

static volatile int g_preload_pct = 0;
static volatile size_t g_preload_hit = 0;

int mt_gguf_preload_pct(void){ return g_preload_pct; }

typedef struct {
    const char *base;
    size_t start, end;
    size_t step;
} pre_arg;

static void *pre_worker(void *p){
    pre_arg *a = (pre_arg*)p;
    volatile unsigned char sink = 0;
    for(size_t off = a->start; off < a->end; off += a->step){
        sink += a->base[off];
    }
    (void)sink;
    __atomic_add_fetch(&g_preload_hit, a->end - a->start, __ATOMIC_RELAXED);
    return NULL;
}

void mt_gguf_preload(mt_gguf_file *f){
    if(!f || !f->use_mmap || !f->map_base || f->map_len == 0) return;
    size_t total = f->map_len;
    g_preload_hit = 0; g_preload_pct = 0;

    size_t hint = total > (64u<<20) ? (64u<<20) : total;
    madvise((char*)f->map_base, hint, MADV_WILLNEED);

    int nth = 4;
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if(ncpu > 0 && ncpu < 8) nth = ncpu;
    if(nth < 1) nth = 1;

    pthread_t th[8];
    pre_arg arg[8];
    size_t per = total / nth;
    for(int i = 0; i < nth; i++){
        arg[i].base  = (const char*)f->map_base;
        arg[i].start = i * per;
        arg[i].end   = (i == nth-1) ? total : (i+1)*per;
        arg[i].step  = 4096;

        if(pthread_create(&th[i], NULL, pre_worker, &arg[i]) != 0){
            th[i] = 0;
            pre_worker(&arg[i]);
        }
    }
    for(int i = 0; i < nth; i++) if(th[i]) pthread_join(th[i], NULL);
    g_preload_pct = 100;
}
