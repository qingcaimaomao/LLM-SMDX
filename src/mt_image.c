#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "mt_image.h"

 
/* PPM header fields are whitespace separated and may carry # comments */
static int ppm_int(FILE *f, int *out){
    int c;
    for(;;){
        c = fgetc(f);
        if(c == '#'){ while(c != EOF && c != '\n') c = fgetc(f); continue; }
        if(c == EOF) return -1;
        if(isspace(c)) continue;
        break;
    }
    if(c < '0' || c > '9') return -1;
    long v = 0;
    while(c >= '0' && c <= '9'){
        v = v * 10 + (c - '0');
        if(v > 1000000000L) return -1;
        c = fgetc(f);
    }
    if(c != EOF) ungetc(c, f);
    *out = (int)v;
    return 0;
}

static float *load_ppm(FILE *f, int *w, int *h){
    char magic[3] = {0};
    if(fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P6")) return NULL;
    int maxv = 0;
    if(ppm_int(f, w) || ppm_int(f, h) || ppm_int(f, &maxv)) return NULL;
    if(*w <= 0 || *h <= 0 || *w > 8192 || *h > 8192) return NULL;
    if(maxv != 255) return NULL;   /* only 8-bit samples are handled */
    (void)fgetc(f);    
    size_t n = (size_t)(*w) * (size_t)(*h) * 3;
    unsigned char *buf = (unsigned char*)malloc(n);
    if(!buf || fread(buf, 1, n, f) != n){ free(buf); return NULL; }
    float *out = (float*)malloc(sizeof(float)*n);
    if(!out){ free(buf); return NULL; }
    int wh = (*w)*(*h);
    for(int c = 0; c < 3; c++)
        for(int i = 0; i < wh; i++)
            out[(size_t)c*wh + i] = (float)buf[(size_t)i*3 + c] / (float)maxv;
    free(buf);
    return out;
}

#ifdef MT_USE_PNG
#include <png.h>

 
static float *load_png(FILE *f, int *w, int *h){
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if(!png) return NULL;
    png_infop info = png_create_info_struct(png);
    if(!info){ png_destroy_read_struct(&png, NULL, NULL); return NULL; }
    if(setjmp(png_jmpbuf(png))){
        png_destroy_read_struct(&png, &info, NULL);
        return NULL;
    }
    png_init_io(png, f);
    png_read_info(png, info);
    png_set_expand(png);             
    png_set_gray_to_rgb(png);
    png_set_strip_alpha(png);
    if(png_get_bit_depth(png, info) == 16) png_set_strip_16(png);  
    png_set_interlace_handling(png);
    png_read_update_info(png, info);

    int width  = (int)png_get_image_width(png, info);
    int height = (int)png_get_image_height(png, info);
    if(width <= 0 || height <= 0 || width > 8192 || height > 8192){
        png_destroy_read_struct(&png, &info, NULL); return NULL;
    }

    png_bytep *rows = (png_bytep*)malloc(sizeof(png_bytep)*height);
    unsigned char *px = (unsigned char*)malloc((size_t)width*height*3);
    if(!rows || !px){ free(rows); free(px); png_destroy_read_struct(&png,&info,NULL); return NULL; }
    for(int y = 0; y < height; y++) rows[y] = px + (size_t)y*width*3;
    png_read_image(png, rows);
    free(rows);
    png_destroy_read_struct(&png, &info, NULL);

    float *out = (float*)malloc(sizeof(float)*(size_t)width*height*3);
    if(!out){ free(px); return NULL; }
    int wh = width*height;
    for(int c = 0; c < 3; c++)
        for(int i = 0; i < wh; i++)
            out[(size_t)c*wh + i] = (float)px[(size_t)i*3 + c] / 255.0f;
    free(px);
    *w = width; *h = height;
    return out;
}
#endif

#ifdef MT_USE_JPEG
#include <jpeglib.h>

static float *load_jpeg(FILE *f, int *w, int *h){
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, f);
    if(jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK){
        jpeg_destroy_decompress(&cinfo); return NULL;
    }
    jpeg_start_decompress(&cinfo);
    int width = (int)cinfo.output_width;
    int height = (int)cinfo.output_height;
    int comps = cinfo.output_components;
    if(width <= 0 || height <= 0 || width > 8192 || height > 8192 ||
       (comps != 1 && comps < 3)){
        jpeg_destroy_decompress(&cinfo); return NULL;
    }

    unsigned char *px = (unsigned char*)malloc((size_t)width*height*3);
    JSAMPROW row = (JSAMPROW)malloc((size_t)width*comps);
    if(!px || !row){ free(px); free(row); jpeg_destroy_decompress(&cinfo); return NULL; }

    while(cinfo.output_scanline < (unsigned)height){
        if(jpeg_read_scanlines(&cinfo, &row, 1) != 1){
            free(px); free(row); jpeg_destroy_decompress(&cinfo); return NULL;
        }
        int y = (int)cinfo.output_scanline - 1;
        for(int x = 0; x < width; x++){
            unsigned char r, g, b;
            if(comps == 1){ r = g = b = row[x]; }
            else { r = row[x*3]; g = row[x*3+1]; b = row[x*3+2]; }
            px[((size_t)y*width + x)*3 + 0] = r;
            px[((size_t)y*width + x)*3 + 1] = g;
            px[((size_t)y*width + x)*3 + 2] = b;
        }
    }
    free(row);
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);

    float *out = (float*)malloc(sizeof(float)*(size_t)width*height*3);
    if(!out){ free(px); return NULL; }
    int wh = width*height;
    for(int c = 0; c < 3; c++)
        for(int i = 0; i < wh; i++)
            out[(size_t)c*wh + i] = (float)px[(size_t)i*3 + c] / 255.0f;
    free(px);
    *w = width; *h = height;
    return out;
}
#endif

static int sig_png(const unsigned char *s){
    static const unsigned char png[8] = {137,80,78,71,13,10,26,10};
    for(int i = 0; i < 8; i++) if(s[i] != png[i]) return 0;
    return 1;
}
static int sig_jpeg(const unsigned char *s){
    return s[0] == 0xFF && s[1] == 0xD8 && s[2] == 0xFF;
}

float *mt_image_load(const char *path, int *w, int *h){
    FILE *f = fopen(path, "rb");
    if(!f) return NULL;
    unsigned char sig[8] = {0};
    size_t rd = fread(sig, 1, 8, f);
    rewind(f);

    float *out = NULL;
    if(rd >= 8 && sig_png(sig)){
#ifdef MT_USE_PNG
        out = load_png(f, w, h);
#else
        fprintf(stderr, "[image] PNG 未启用：需以 -DMT_USE_PNG -lpng16 -lz 重新编译\n");
#endif
    } else if(rd >= 3 && sig_jpeg(sig)){
#ifdef MT_USE_JPEG
        out = load_jpeg(f, w, h);
#else
        fprintf(stderr, "[image] JPEG 未启用：需以 -DMT_USE_JPEG -ljpeg 重新编译\n");
#endif
    } else {
        out = load_ppm(f, w, h);
    }
    fclose(f);
    return out;
}
