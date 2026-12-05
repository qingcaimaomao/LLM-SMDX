#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "mt_zip.h"
#include "mt_mtmd.h"
#include "mt_dx.h"

static uint32_t r32(const uint8_t *p){ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static uint64_t r64(const uint8_t *p){ return (uint64_t)r32(p)|((uint64_t)r32(p+4)<<32); }

#define MT_R  "\033[0m"
#define MT_C  "\033[1;36m"
#define MT_S  "\033[1;35m"
#define MT_O  "\033[1;33m"
#define MT_D  "\033[2m"
#define MT_G  "\033[32m"
#define MT_E  "\033[1;91m"

static void usage(void){
    printf(
"\n"
"  " MT_C "llm-smdx-gguf-mtmd" MT_R "  " MT_D "-" MT_R "  unpack a .mtmd container back to .gguf\n"
"\n" MT_S "USAGE" MT_R "\n"
"  " MT_G "llm-smdx-gguf-mtmd <in.mtmd> <out.gguf>" MT_R "   restore the original GGUF\n"
"  " MT_G "llm-smdx-gguf-mtmd -i <in.mtmd>" MT_R "            list tensors only, write nothing\n"
"\n" MT_S "HOW IT IS LOSSLESS" MT_R "\n"
"  " MT_O "meta.mtb" MT_R "   is the original GGUF header+kv+tensor-directory, byte for byte\n"
"  " MT_O "model.mtml" MT_R " holds the raw quantized blocks (MTML v1: 64B header + dir + data)\n"
"  so restoring means: write meta.mtb back, then copy each tensor to its original offset.\n"
"\n"
"  " MT_D "note: vision weights live inside model.mtml with a mmproj. prefix;" MT_R "\n"
"  " MT_D "      visuals.mtmv only indexes them, so a single .mtmd is self-contained." MT_R "\n"
"\n");
}

typedef struct {
    char     name[68];
    uint64_t g_off;      
    uint32_t type;
} gtens;

 
static long skip_value_impl(const uint8_t *b, long pos, long len, uint32_t type, int depth){
    if(depth > 64 || pos < 0 || len < 0 || pos > len) return -1;
    switch(type){
        case 0: case 1: case 7:   return pos+1 <= len ? pos+1 : -1;
        case 2: case 3:           return pos+2 <= len ? pos+2 : -1;
        case 4: case 5: case 6:   return pos+4 <= len ? pos+4 : -1;
        case 10: case 11: case 12:return pos+8 <= len ? pos+8 : -1;
        case 8: {                  
            if(pos+8 > len) return -1;
            uint64_t sl = r64(b+pos);
            if(sl > (uint64_t)(len - pos - 8)) return -1;
            return pos+8+(long)sl;
        }
        case 9: {                  
            if(pos+12 > len) return -1;
            uint32_t et = r32(b+pos);
            uint64_t n  = r64(b+pos+4);
            if(n > (1ULL << 20) || n > (uint64_t)(len - pos - 12)) return -1;
            long p = pos+12;
            for(uint64_t i=0;i<n;i++){
                p = skip_value_impl(b, p, len, et, depth+1);
                if(p < 0) return -1;
            }
            return p;
        }
        default: return -1;
    }
}

static long skip_value(const uint8_t *b, long pos, long len, uint32_t type){
    return skip_value_impl(b, pos, len, type, 0);
}

 
static int parse_gguf_meta(const uint8_t *b, long len, gtens **out, int *out_n){
    if(len < 24 || memcmp(b, "GGUF", 4) != 0){ fprintf(stderr, MT_E "error: " MT_R "meta.mtb is not GGUF\n"); return -1; }
    uint32_t ver = r32(b+4);
    if(ver < 2 || ver > 3){ fprintf(stderr, MT_E "error: " MT_R "unsupported GGUF version %u\n", ver); return -1; }
    uint64_t nt = r64(b+8), nkv = r64(b+16);
    if(nt > (1ULL << 20) || nkv > (1ULL << 20)) return -1;
    if(nt > (uint64_t)(len - 24) / 24 + 1 || nkv > (uint64_t)(len - 24) / 13 + 1) return -1;
    long pos = 24;
    for(uint64_t i=0;i<nkv;i++){
        if(pos+8 > len) return -1;
        uint64_t kl = r64(b+pos); pos += 8;
        if(pos+(long)kl+4 > len) return -1;
        pos += (long)kl;
        uint32_t vt = r32(b+pos); pos += 4;
        pos = skip_value(b, pos, len, vt);
        if(pos < 0) return -1;
    }
    gtens *t = (gtens*)calloc(nt ? nt : 1, sizeof(gtens));
    if(!t) return -1;
    for(uint64_t i=0;i<nt;i++){
        if(pos+8 > len) { free(t); return -1; }
        uint64_t nl = r64(b+pos); pos += 8;
        if(nl > 63 || pos+(long)nl > len){ free(t); return -1; }
        memcpy(t[i].name, b+pos, (size_t)nl); t[i].name[nl] = 0;
        pos += (long)nl;
        if(pos+4 > len){ free(t); return -1; }
        uint32_t nd = r32(b+pos); pos += 4;
        if(nd < 1 || nd > 4 || pos+8*nd > len){ free(t); return -1; }
        pos += 8*nd;                        
        if(pos+12 > len){ free(t); return -1; }
        t[i].type = r32(b+pos); pos += 4;
        t[i].g_off = r64(b+pos); pos += 8;
    }
    *out = t; *out_n = (int)nt;
    return 0;
}

typedef struct {
    char     name[68];
    uint64_t off;       
    uint64_t nbytes;
    uint32_t type;
} mtens;

static int parse_mtml_dir(const uint8_t *h, long hlen, mtens **out, int *out_n, uint64_t *data_off){
    if(hlen < 64 || memcmp(h, "MTML", 4) != 0){ fprintf(stderr, MT_E "error: " MT_R "model.mtml magic mismatch\n"); return -1; }
    uint32_t n = r32(h+8);
    *data_off = r64(h+24);
    if(n > (1ULL << 20)){ fprintf(stderr, MT_E "error: " MT_R "MTML tensor count too large\n"); return -1; }
    int nl_len = 64, f_type_o = 64, f_ndim_o = 68, f_ne_o = 72, f_off_o = 88;
    int ent_sz = mt_mtml_layout(h, n, &nl_len, &f_type_o, &f_ndim_o, &f_ne_o, &f_off_o);
    if(ent_sz <= 0 || hlen < 64 + (long)n*ent_sz){ fprintf(stderr, MT_E "error: " MT_R "MTML dir truncated\n"); return -1; }
    if(*data_off < 64 + (uint64_t)n * (uint64_t)ent_sz){
        fprintf(stderr, MT_E "error: " MT_R "MTML data offset out of range\n"); return -1;
    }
    mtens *t = (mtens*)calloc(n ? n : 1, sizeof(mtens));
    if(!t) return -1;
    for(uint32_t i=0;i<n;i++){
        const uint8_t *e = h + 64 + (size_t)i*ent_sz;
        memcpy(t[i].name, e, nl_len); t[i].name[nl_len] = 0;
        t[i].off    = r64(e+f_off_o);
        t[i].nbytes = r64(e + ent_sz - 8);
        t[i].type   = r32(e + f_type_o);
    }
    *out = t; *out_n = (int)n;
    return 0;
}

static mtens *find_mten(mtens *t, int n, const char *name){
    for(int i=0;i<n;i++) if(!strcmp(t[i].name, name)) return &t[i];
    return NULL;
}

int main(int argc, char **argv){
    int info_only = 0;
    const char *in = NULL, *out = NULL;
    if(argc == 3 && !strcmp(argv[1], "-i")){ in = argv[2]; info_only = 1; }
    else if(argc == 3){ in = argv[1]; out = argv[2]; }
    else { usage(); return 1; }

    mt_zip *z = mt_zip_open(in);
    if(!z){ fprintf(stderr, MT_E "error: " MT_R "not a .mtmd (no zip central directory): %s\n", in); return 1; }

    const mt_zip_entry *emeta = mt_zip_find(z, "meta.mtb");
    const mt_zip_entry *eml   = mt_zip_find(z, "model.mtml");
    if(!emeta || !eml){
        fprintf(stderr, MT_E "error: " MT_R "missing %s member\n", emeta ? "model.mtml" : "meta.mtb");
        mt_zip_close(z); return 1;
    }

     
    size_t meta_len = 0;
    uint8_t *meta = mt_zip_read(z, emeta, &meta_len);
    if(!meta){ mt_zip_close(z); return 1; }
    gtens *gt = NULL; int gn = 0;
    if(parse_gguf_meta(meta, (long)meta_len, &gt, &gn) != 0){ free(meta); mt_zip_close(z); return 1; }

     
    long dir_bytes = 64 + (long)0;        
    uint8_t h64[64];
    int rfd = open(in, O_RDONLY);
    if(rfd < 0){ free(meta); free(gt); mt_zip_close(z); return 1; }
    if(pread(rfd, h64, 64, (off_t)eml->data_off) != 64){ close(rfd); free(meta); free(gt); mt_zip_close(z); return 1; }
    uint32_t tn = r32(h64+8);
    uint64_t mtml_data_off = r64(h64+24);
     
    if(tn > (1ULL << 20) || tn > (UINT32_MAX / MTML_DIR_ENTRY)){
        close(rfd); free(meta); free(gt); mt_zip_close(z); return 1;
    }
    size_t probe_len = 64 + (size_t)tn * MTML_DIR_ENTRY;
    uint8_t *mh = (uint8_t*)malloc(probe_len);
    if(!mh){ close(rfd); free(meta); free(gt); mt_zip_close(z); return 1; }
    if(pread(rfd, mh, probe_len, (off_t)eml->data_off) != (ssize_t)probe_len){
        free(mh); close(rfd); free(meta); free(gt); mt_zip_close(z); return 1;
    }
    int nl_len2 = 64, ft2 = 64, fn2 = 68, fne2 = 72, fo2 = 88;
    int ent2 = mt_mtml_layout(mh, tn, &nl_len2, &ft2, &fn2, &fne2, &fo2);
    long hdr_len = 64 + (long)tn*ent2;
    if(hdr_len > (long)probe_len){
        free(mh); close(rfd); free(meta); free(gt); mt_zip_close(z); return 1;
    }
    if(0){
    }
    mtens *mt = NULL; int mn = 0; uint64_t doff2 = 0;
    if(parse_mtml_dir(mh, hdr_len, &mt, &mn, &doff2) != 0){ free(mh); close(rfd); free(meta); free(gt); mt_zip_close(z); return 1; }
    mtml_data_off = doff2;
    (void)dir_bytes;

    printf("\n  " MT_C "llm-smdx-gguf-mtmd" MT_R "  %s\n", in);
    printf("  " MT_D "gguf tensors %d   mtml tensors %d   data_off %llu" MT_R "\n\n",
           gn, mn, (unsigned long long)mtml_data_off);

     
    uint64_t need_end = 0;
    int bad = 0;
    for(int i=0;i<gn;i++){
        mtens *m = find_mten(mt, mn, gt[i].name);
        if(!m){
            fprintf(stderr, MT_E "error: " MT_R "tensor %s missing in model.mtml\n", gt[i].name);
            bad = 1; break;
        }
        if(mt_dx_is(m->type)){
            fprintf(stderr, MT_E "error: " MT_R "tensor %s uses dx quantization; GGUF cannot store dx types, keep the .mtmd or re-quantize from the source GGUF\n", gt[i].name);
            bad = 1; break;
        }
        if(gt[i].g_off > UINT64_MAX - m->nbytes){ bad = 1; break; }
        uint64_t end = gt[i].g_off + m->nbytes;
        if(end > need_end) need_end = end;
    }
    if(bad){ free(mh); free(mt); close(rfd); free(meta); free(gt); mt_zip_close(z); return 1; }

    if(info_only){
        printf("  " MT_O "%-32s %-8s %-14s %s" MT_R "\n", "name", "bytes", "gguf_offset", "mtml_offset");
        for(int i=0;i<gn;i++){
            mtens *m = find_mten(mt, mn, gt[i].name);
            printf("  %-32s %-8llu %-14llu %llu\n", gt[i].name,
                   (unsigned long long)m->nbytes,
                   (unsigned long long)gt[i].g_off,
                   (unsigned long long)m->off);
        }
        printf("\n  " MT_G "restored size would be %.2f MB" MT_R "\n\n",
               (double)((uint64_t)meta_len + need_end) / 1048576.0);
        free(mh); free(mt); close(rfd); free(meta); free(gt); mt_zip_close(z);
        return 0;
    }

     
    int wfd = open(out, O_WRONLY|O_CREAT|O_TRUNC, 0644);
    if(wfd < 0){ fprintf(stderr, MT_E "error: " MT_R "cannot create %s\n", out); return 1; }
    if(write(wfd, meta, meta_len) != (ssize_t)meta_len){
        fprintf(stderr, MT_E "error: " MT_R "write header failed\n"); close(wfd); remove(out); return 1;
    }
    uint64_t total = (uint64_t)meta_len + need_end;
    if(ftruncate(wfd, (off_t)total) != 0){ close(wfd); remove(out); return 1; }

    for(int i=0;i<gn;i++){
        mtens *m = find_mten(mt, mn, gt[i].name);
        if(mtml_data_off > eml->usize ||
           m->off > eml->usize - mtml_data_off ||
           m->nbytes > eml->usize - mtml_data_off - m->off){
            fprintf(stderr, MT_E "error: " MT_R "tensor %s exceeds model.mtml\n", gt[i].name);
            close(wfd); close(rfd); remove(out); return 1;
        }
        uint64_t rd_off = (uint64_t)eml->data_off + mtml_data_off + m->off;
        uint64_t wr_off = (uint64_t)meta_len + gt[i].g_off;
         
        const uint64_t CH = 4u<<20;
        uint8_t *buf = (uint8_t*)malloc((size_t)CH);
        if(!buf){ close(wfd); close(rfd); remove(out); return 1; }
        uint64_t done = 0;
        int ok = 1;
        while(done < m->nbytes){
            uint64_t chunk = m->nbytes - done; if(chunk > CH) chunk = CH;
            if(pread(rfd, buf, (size_t)chunk, (off_t)(rd_off+done)) != (ssize_t)chunk){ ok = 0; break; }
            if(pwrite(wfd, buf, (size_t)chunk, (off_t)(wr_off+done)) != (ssize_t)chunk){ ok = 0; break; }
            done += chunk;
        }
        free(buf);
        if(!ok){
            fprintf(stderr, MT_E "error: " MT_R "copy failed: %s\n", gt[i].name);
            close(wfd); close(rfd); remove(out); return 1;
        }
        if((i & 15) == 0) { printf("  " MT_D "[%d/%d] %s" MT_R "\r", i+1, gn, gt[i].name); fflush(stdout); }
    }
    close(wfd); close(rfd);
    printf("\n  " MT_G "wrote" MT_R " %s  %.2f MB  %d tensors\n\n",
           out, (double)total/1048576.0, gn);

    free(mh); free(mt); free(meta); free(gt);
    mt_zip_close(z);
    return 0;
}
