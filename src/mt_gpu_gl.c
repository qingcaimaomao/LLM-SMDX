/* OpenGL */

#include "mt_gpu_backend.h"
#include "mt_log.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <stdarg.h>

/* 我为何活着 */
#ifndef EGL_CONTEXT_MAJOR_VERSION
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#endif
#ifndef EGL_CONTEXT_MINOR_VERSION
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#endif
#ifndef EGL_CONTEXT_OPENGL_PROFILE_MASK
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#endif
#ifndef EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#endif
#ifndef EGL_OPENGL_ES3_BIT
#define EGL_OPENGL_ES3_BIT 0x0040
#endif
#ifndef EGL_OPENGL_ES2_BIT
#define EGL_OPENGL_ES2_BIT 0x0004
#endif
#ifndef EGL_OPENGL_BIT
#define EGL_OPENGL_BIT 0x0008
#endif
#ifndef EGL_PLATFORM_ANDROID_KHR
#define EGL_PLATFORM_ANDROID_KHR 0x3141
#endif

typedef EGLDisplay (EGLAPIENTRYP PFN_GET_PLATFORM_DISPLAY_EXT_COMPAT)(EGLenum, void*, const EGLint*);
typedef EGLDisplay (EGLAPIENTRYP PFN_GET_PLATFORM_DISPLAY_CORE_COMPAT)(EGLenum, void*, const void*);
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#ifdef MT_GL_ES
#include <GLES3/gl31.h>
#define MT_GL_NAME "OpenGL ES"
#define MT_GLSL_HEAD "#version 310 es\nprecision highp float;\nprecision highp int;\n"
#else
#define GL_GLEXT_PROTOTYPES 1
#include <GL/gl.h>
#include <GL/glext.h>
#define MT_GL_NAME "OpenGL"
#define MT_GLSL_HEAD "#version 430\n"
#endif

#define MT_GL_MAX_BUFS 1024

typedef struct {
    GLuint id;
    size_t bytes;
} mt_gl_buf;

static EGLDisplay g_dpy = EGL_NO_DISPLAY;
static EGLSurface g_surf = EGL_NO_SURFACE;
static EGLContext g_ctx = EGL_NO_CONTEXT;
static GLuint g_prog = 0;
static GLint g_u_rows = -1, g_u_cols = -1, g_u_woff = -1;
static mt_gl_buf g_bufs[MT_GL_MAX_BUFS];
static int g_nbufs = 0;

 

static const char *g_cs_src =
MT_GLSL_HEAD
"layout(local_size_x = 128) in;\n"
"layout(std430, binding = 0) buffer WBuf { uint w[]; };\n"
"layout(std430, binding = 1) buffer XBuf { float x[]; };\n"
"layout(std430, binding = 2) buffer YBuf { float y[]; };\n"
"uniform uint rows;\n"
"uniform uint cols;\n"
"uniform uint w_off;\n"
"\n"
"float fp16_to_fp32(uint h){\n"
"    uint s = (h >> 15) & 1u;\n"
"    uint e = (h >> 10) & 0x1Fu;\n"
"    uint m = h & 0x3FFu;\n"
"    uint u;\n"
"    if(e == 0u){\n"
"        if(m == 0u) u = s << 31;\n"
"        else {\n"
"            e = 127u - 15u + 1u;\n"
"            while((m & 0x400u) == 0u){ m <<= 1u; e--; }\n"
"            m &= 0x3FFu;\n"
"            u = (s<<31)|(e<<23)|(m<<13);\n"
"        }\n"
"    } else if(e == 31u) u = (s<<31)|0x7F800000u|(m<<13);\n"
"    else u = (s<<31)|((e-15u+127u)<<23)|(m<<13);\n"
"    return uintBitsToFloat(u);\n"
"}\n"
"\n"
"uint get_byte(uint base_uint, uint byte_off){\n"
"    uint wi = base_uint + (byte_off >> 2);\n"
"    uint sh = (byte_off & 3u) * 8u;\n"
"    return (w[wi] >> sh) & 0xFFu;\n"
"}\n"
"\n"
"void get_sc_m(uint base_scales, uint j, out uint sc, out uint m){\n"
"    if(j < 4u){\n"
"        sc = get_byte(base_scales, j)     & 63u;\n"
"        m  = get_byte(base_scales, j + 4u) & 63u;\n"
"    } else {\n"
"        sc = (get_byte(base_scales, j + 4u) & 0xFu) | ((get_byte(base_scales, j - 4u) >> 6u) << 4u);\n"
"        m  = (get_byte(base_scales, j + 4u) >> 4u)   | ((get_byte(base_scales, j)      >> 6u) << 4u);\n"
"    }\n"
"}\n"
"\n"
"void main(){\n"
"    uint row = gl_GlobalInvocationID.x;\n"
"    if(row >= rows) return;\n"
"    uint nblk = cols / 256u;\n"
"    float acc = 0.0;\n"
"    for(uint b = 0u; b < nblk; b++){\n"
"        uint base = w_off + (row * nblk + b) * 36u;\n"
"        uint dw   = w[base];\n"
"        float d    = fp16_to_fp32(dw & 0xFFFFu);\n"
"        float dmin = fp16_to_fp32(dw >> 16);\n"
"        uint x_base = b * 256u;\n"
"        for(uint j = 0u; j < 4u; j++){\n"
"            uint sc0, m0, sc1, m1;\n"
"            get_sc_m(base + 1u, 2u*j,     sc0, m0);\n"
"            get_sc_m(base + 1u, 2u*j + 1u, sc1, m1);\n"
"            float d0 = d * float(sc0), mn0 = dmin * float(m0);\n"
"            float d1 = d * float(sc1), mn1 = dmin * float(m1);\n"
"            for(uint l = 0u; l < 32u; l++){\n"
"                uint qbyte = get_byte(base + 4u, j * 32u + l);\n"
"                float lo = d0 * float(qbyte & 0xFu) - mn0;\n"
"                float hi = d1 * float(qbyte >> 4)    - mn1;\n"
"                acc += lo * x[x_base + j*64u + l];\n"
"                acc += hi * x[x_base + j*64u + 32u + l];\n"
"            }\n"
"        }\n"
"    }\n"
"    y[row] = acc;\n"
"}\n";

static double now_ms(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

static void gl_msg(const char *fmt, ...){
    va_list ap;
    va_start(ap, fmt);
    fputs("[GL] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(ap);
}

static void gl_destroy(void){
    if(g_dpy != EGL_NO_DISPLAY){
        eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if(g_ctx != EGL_NO_CONTEXT) eglDestroyContext(g_dpy, g_ctx);
        if(g_surf != EGL_NO_SURFACE) eglDestroySurface(g_dpy, g_surf);
        eglTerminate(g_dpy);
    }
    g_dpy = EGL_NO_DISPLAY;
    g_surf = EGL_NO_SURFACE;
    g_ctx = EGL_NO_CONTEXT;
    g_prog = 0;
    g_nbufs = 0;
}

 

static int gl_open_display(void){
    EGLint major = 0, minor = 0;

    g_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if(g_dpy != EGL_NO_DISPLAY && eglInitialize(g_dpy, &major, &minor)){
        gl_msg("EGL %d.%d (default display)", major, minor);
        gl_msg("EGL vendor=%s version=%s",
               eglQueryString(g_dpy, EGL_VENDOR) ? eglQueryString(g_dpy, EGL_VENDOR) : "?",
               eglQueryString(g_dpy, EGL_VERSION) ? eglQueryString(g_dpy, EGL_VERSION) : "?");
        return 1;
    }
    EGLint err_default = eglGetError();
    if(g_dpy != EGL_NO_DISPLAY){
        eglTerminate(g_dpy);
        g_dpy = EGL_NO_DISPLAY;
    }
    gl_msg("EGL default display failed (0x%x)", err_default);

    PFN_GET_PLATFORM_DISPLAY_EXT_COMPAT get_platform =
        (PFN_GET_PLATFORM_DISPLAY_EXT_COMPAT)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if(get_platform){
        g_dpy = get_platform(EGL_PLATFORM_ANDROID_KHR, EGL_DEFAULT_DISPLAY, NULL);
        if(g_dpy != EGL_NO_DISPLAY && eglInitialize(g_dpy, &major, &minor)){
            gl_msg("EGL %d.%d (android platform ext)", major, minor);
            gl_msg("EGL vendor=%s version=%s",
                   eglQueryString(g_dpy, EGL_VENDOR) ? eglQueryString(g_dpy, EGL_VENDOR) : "?",
                   eglQueryString(g_dpy, EGL_VERSION) ? eglQueryString(g_dpy, EGL_VERSION) : "?");
            return 1;
        }
        gl_msg("EGL android platform ext failed (0x%x)", eglGetError());
        if(g_dpy != EGL_NO_DISPLAY){ eglTerminate(g_dpy); g_dpy = EGL_NO_DISPLAY; }
    }
    PFN_GET_PLATFORM_DISPLAY_CORE_COMPAT get_platform_core =
        (PFN_GET_PLATFORM_DISPLAY_CORE_COMPAT)eglGetProcAddress("eglGetPlatformDisplay");
    if(get_platform_core){
        g_dpy = get_platform_core(EGL_PLATFORM_ANDROID_KHR, EGL_DEFAULT_DISPLAY, NULL);
        if(g_dpy != EGL_NO_DISPLAY && eglInitialize(g_dpy, &major, &minor)){
            gl_msg("EGL %d.%d (android platform core)", major, minor);
            gl_msg("EGL vendor=%s version=%s",
                   eglQueryString(g_dpy, EGL_VENDOR) ? eglQueryString(g_dpy, EGL_VENDOR) : "?",
                   eglQueryString(g_dpy, EGL_VERSION) ? eglQueryString(g_dpy, EGL_VERSION) : "?");
            return 1;
        }
        gl_msg("EGL android platform core failed (0x%x)", eglGetError());
        if(g_dpy != EGL_NO_DISPLAY){ eglTerminate(g_dpy); g_dpy = EGL_NO_DISPLAY; }
    }

#ifdef EGL_PLATFORM_SURFACELESS_MESA
    if(get_platform){
        g_dpy = get_platform(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
        if(g_dpy != EGL_NO_DISPLAY && eglInitialize(g_dpy, &major, &minor)){
            gl_msg("EGL %d.%d (surfaceless mesa)", major, minor);
            gl_msg("EGL vendor=%s version=%s",
                   eglQueryString(g_dpy, EGL_VENDOR) ? eglQueryString(g_dpy, EGL_VENDOR) : "?",
                   eglQueryString(g_dpy, EGL_VERSION) ? eglQueryString(g_dpy, EGL_VERSION) : "?");
            return 1;
        }
        gl_msg("EGL surfaceless mesa failed (0x%x)", eglGetError());
        if(g_dpy != EGL_NO_DISPLAY){ eglTerminate(g_dpy); g_dpy = EGL_NO_DISPLAY; }
    }
#endif
    return 0;
}

static int gl_choose_configs(EGLConfig *out, int max){
#ifdef MT_GL_ES
    EGLint render_types[2] = { EGL_OPENGL_ES3_BIT, EGL_OPENGL_ES2_BIT };
#else
    EGLint render_types[1] = { EGL_OPENGL_BIT };
#endif
    EGLint surface_types[3] = { EGL_PBUFFER_BIT, EGL_WINDOW_BIT, 0 };
    int count = 0;
    for(int r=0;r<(int)(sizeof(render_types)/sizeof(render_types[0]));r++){
        for(int s=0;s<3;s++){
            EGLint attr[5] = {
                EGL_SURFACE_TYPE, surface_types[s],
                EGL_RENDERABLE_TYPE, render_types[r],
                EGL_NONE
            };
            EGLConfig cfg;
            EGLint n = 0;
            if(!eglChooseConfig(g_dpy, attr, &cfg, 1, &n) || n < 1) continue;
            int dup = 0;
            for(int k=0;k<count;k++) if(out[k] == cfg) dup = 1;
            if(dup) continue;
            out[count++] = cfg;
            gl_msg("EGL config surface=0x%x render=0x%x",
                   surface_types[s], render_types[r]);
            if(count >= max) return count;
        }
    }
    return count;
}

static int gl_make_context(EGLConfig cfg){
#ifdef MT_GL_ES
    EGLint attrs[4][5] = {
        { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE },
        { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE },
        { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE, EGL_NONE, EGL_NONE },
        { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE, EGL_NONE, EGL_NONE }
    };
#else
    EGLint attrs[3][7] = {
        { EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
          EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE },
        { EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
          EGL_NONE, EGL_NONE, EGL_NONE },
        { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
          EGL_NONE, EGL_NONE, EGL_NONE }
    };
#endif
    int nattr = (int)(sizeof(attrs)/sizeof(attrs[0]));
    for(int i=0;i<nattr;i++){
        EGLContext ctx = eglCreateContext(g_dpy, cfg, EGL_NO_CONTEXT, attrs[i]);
        if(ctx == EGL_NO_CONTEXT) continue;

         
        if(eglMakeCurrent(g_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)){
            g_ctx = ctx;
            g_surf = EGL_NO_SURFACE;
            gl_msg("context current: surfaceless");
            return 1;
        }
        EGLint err_nosurface = eglGetError();

         
        EGLint pb_attr[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
        EGLSurface surf = eglCreatePbufferSurface(g_dpy, cfg, pb_attr);
        if(surf != EGL_NO_SURFACE){
            if(eglMakeCurrent(g_dpy, surf, surf, ctx)){
                g_ctx = ctx;
                g_surf = surf;
                gl_msg("context current: pbuffer");
                return 1;
            }
            eglDestroySurface(g_dpy, surf);
        }
        eglDestroyContext(g_dpy, ctx);
        gl_msg("context attempt %d failed (surfaceless=0x%x, pbuffer=0x%x)",
               i, err_nosurface, eglGetError());
    }
    return 0;
}

static int mt_gl_probe(void){
    if(g_dpy != EGL_NO_DISPLAY && g_ctx != EGL_NO_CONTEXT) return 1;

    if(!gl_open_display()){
        gl_msg("no usable EGL display (Termux needs a working libEGL/GLES2)");
        return 0;
    }

#ifdef MT_GL_ES
    if(!eglBindAPI(EGL_OPENGL_ES_API)){
        gl_msg("eglBindAPI(ES) failed (0x%x)", eglGetError());
        gl_destroy();
        return 0;
    }
#else
    if(!eglBindAPI(EGL_OPENGL_API)){
        gl_msg("eglBindAPI(GL) failed (0x%x)", eglGetError());
        gl_destroy();
        return 0;
    }
#endif

    EGLConfig cfgs[12];
    int ncfg = gl_choose_configs(cfgs, 12);
    if(ncfg <= 0){
        gl_msg("eglChooseConfig found no config (0x%x)", eglGetError());
        gl_destroy();
        return 0;
    }
    int context_ok = 0;
    for(int i=0;i<ncfg && !context_ok;i++){
        context_ok = gl_make_context(cfgs[i]);
    }
    if(!context_ok){
        gl_msg("no EGL context (hardware may lack surfaceless/pbuffer support)");
        gl_destroy();
        return 0;
    }

    const char *ver = (const char*)glGetString(GL_VERSION);
    const char *ren = (const char*)glGetString(GL_RENDERER);
    if(!ver){
        gl_msg("glGetString returned NULL");
        gl_destroy();
        return 0;
    }
    gl_msg("%s | %s", ver, ren ? ren : "?");
    if(ren && (strstr(ren, "llvmpipe") || strstr(ren, "softpipe") ||
               strstr(ren, "swrast") || strstr(ren, "software"))){
        gl_msg("WARNING: software renderer, this is CPU emulation, not a real GPU");
    }
    return 1;
}

static int mt_gl_init(void){
    if(g_prog) return 1;
    if(!mt_gl_probe()) return 0;

    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    if(!sh){
        MT_LOG("[GL] glCreateShader failed\n");
        return 0;
    }
    const char *src = g_cs_src;
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if(!ok){
        char log[2048];
        GLsizei len = 0;
        glGetShaderInfoLog(sh, sizeof(log), &len, log);
        MT_LOG("[GL] shader compile failed: %.*s\n", (int)len, log);
        glDeleteShader(sh);
        return 0;
    }
    g_prog = glCreateProgram();
    glAttachShader(g_prog, sh);
    glLinkProgram(g_prog);
    glGetProgramiv(g_prog, GL_LINK_STATUS, &ok);
    if(!ok){
        char log[2048];
        GLsizei len = 0;
        glGetProgramInfoLog(g_prog, sizeof(log), &len, log);
        MT_LOG("[GL] program link failed: %.*s\n", (int)len, log);
        glDeleteShader(sh);
        glDeleteProgram(g_prog);
        g_prog = 0;
        return 0;
    }
    glDeleteShader(sh);

    glUseProgram(g_prog);
    g_u_rows = glGetUniformLocation(g_prog, "rows");
    g_u_cols = glGetUniformLocation(g_prog, "cols");
    g_u_woff = glGetUniformLocation(g_prog, "w_off");
    if(g_u_rows < 0 || g_u_cols < 0 || g_u_woff < 0){
        MT_LOG("[GL] uniform location missing: rows=%d cols=%d w_off=%d\n",
               g_u_rows, g_u_cols, g_u_woff);
        return 0;
    }
    MT_LOG("[GL] Q4_K compute program ready\n");
    return 1;
}

static int mt_gl_alloc(size_t bytes, int device_local, uint32_t *out_idx){
    (void)device_local;
    if(!g_prog || bytes == 0 || !out_idx) return -1;
    if(g_nbufs >= MT_GL_MAX_BUFS) return -1;
    GLuint id = 0;
    glGenBuffers(1, &id);
    if(!id) return -1;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, id);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, NULL, GL_DYNAMIC_COPY);
    GLenum err = glGetError();
    if(err != GL_NO_ERROR){
        MT_LOG("[GL] glBufferData(%zu) error 0x%x\n", bytes, err);
        glDeleteBuffers(1, &id);
        return -1;
    }
    *out_idx = (uint32_t)g_nbufs;
    g_bufs[g_nbufs].id = id;
    g_bufs[g_nbufs].bytes = bytes;
    g_nbufs++;
    return 0;
}

static int mt_gl_write(uint32_t idx, size_t offset, const void *src, size_t len){
    if(idx >= (uint32_t)g_nbufs || !src) return -1;
    if(offset + len > g_bufs[idx].bytes) return -1;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_bufs[idx].id);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, (GLintptr)offset, (GLsizeiptr)len, src);
    return glGetError() == GL_NO_ERROR ? 0 : -1;
}

static int mt_gl_read(uint32_t idx, size_t offset, void *dst, size_t len){
    if(idx >= (uint32_t)g_nbufs || !dst) return -1;
    if(offset + len > g_bufs[idx].bytes) return -1;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, g_bufs[idx].id);
    void *p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, (GLintptr)offset,
                               (GLsizeiptr)len, GL_MAP_READ_BIT);
    if(!p) return -1;
    memcpy(dst, p, len);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    return glGetError() == GL_NO_ERROR ? 0 : -1;
}

static int mt_gl_q4k_matvec(uint32_t W, size_t w_off, uint32_t x, uint32_t y,
                            uint32_t rows, uint32_t cols, double *out_ms){
    if(!g_prog || W >= (uint32_t)g_nbufs || x >= (uint32_t)g_nbufs || y >= (uint32_t)g_nbufs)
        return -1;
    glUseProgram(g_prog);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, g_bufs[W].id);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, g_bufs[x].id);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, g_bufs[y].id);
    glUniform1ui(g_u_rows, rows);
    glUniform1ui(g_u_cols, cols);
    glUniform1ui(g_u_woff, (uint32_t)w_off);

    double t0 = now_ms();
    GLuint groups = (rows + 127u) / 128u;
    glDispatchCompute(groups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    double t1 = now_ms();
    if(out_ms) *out_ms = t1 - t0;
    return glGetError() == GL_NO_ERROR ? 0 : -1;
}

static void mt_gl_shutdown(void){
    if(g_prog){
        glDeleteProgram(g_prog);
        g_prog = 0;
    }
    for(int i=0;i<g_nbufs;i++) glDeleteBuffers(1, &g_bufs[i].id);
    g_nbufs = 0;
    gl_destroy();
}

static void mt_gl_stats(void){
    const char *ren = (const char*)glGetString(GL_RENDERER);
    MT_LOG("[GL] renderer=%s buffers=%d\n", ren ? ren : "?", g_nbufs);
}

const mt_gpu_backend_ops_t mt_gpu_backend_ops = {
    .name = MT_GL_NAME,
    .abi_version = MT_GPU_BACKEND_ABI,
    .probe = mt_gl_probe,
    .init = mt_gl_init,
    .shutdown = mt_gl_shutdown,
    .alloc_bytes = mt_gl_alloc,
    .write_bytes = mt_gl_write,
    .read_host = mt_gl_read,
    .q4k_matvec = mt_gl_q4k_matvec,
    .stats = mt_gl_stats,
};
