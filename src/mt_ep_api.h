#ifndef MT_EP_API_H
#define MT_EP_API_H

#include <stdint.h>

#define SXEP_ABI 1u

#if defined(__GNUC__)
#define SXEP_EXPORT __attribute__((visibility("default")))
#else
#define SXEP_EXPORT
#endif

enum {
    SXEP_OK     = 0,
    SXEP_EPERM  = -1,
    SXEP_ENOSYS = -2,
    SXEP_EINVAL = -3
};

typedef struct sxep_api {
    uint32_t    abi_version;
    const char *package;
    void       *host;

    void  (*log)(void *host, int level, const char *msg);

    int   (*cfg_get_int)(void *host, const char *key, int def);
    int   (*cfg_set_int)(void *host, const char *key, int val);
    float (*cfg_get_float)(void *host, const char *key, float def);
    int   (*cfg_set_float)(void *host, const char *key, float val);

    int   (*kernel_register)(void *host, const char *name, void *fn);
    int   (*hook_register)(void *host, const char *name, void *fn, void *user);

    char *(*read_line)(void *host);
    int   (*infer)(void *host, const char *prompt, char *out, int cap);
    void  (*print)(void *host, const char *text);
} sxep_api;

SXEP_EXPORT int  sxep_main(sxep_api *api);
SXEP_EXPORT uint32_t sxep_abi(void);
SXEP_EXPORT void sxep_on_model(const char *path, int n_layers, int n_embd, int n_vocab);
SXEP_EXPORT int  sxep_on_prompt(const char *text);
SXEP_EXPORT int  sxep_loop(sxep_api *api);

#endif
