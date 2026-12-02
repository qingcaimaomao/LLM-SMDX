#ifndef MT_CLI_HTTP_H
#define MT_CLI_HTTP_H
#include <stddef.h>

 

 

/* 生成回调的特殊返回码：等生成锁超时（队列等待超时），HTTP 层转 503 */
#define MT_CLI_HTTP_BUSY (-9)

typedef int (*mt_cli_http_gen_fn)(void *ud, const char *prompt, int max_new,
                                  char *out, int cap);

 
typedef struct {
    const char *name;        
    const char *path;        
    const char *arch;        
    const char *quant;       
    const char *kv_name;     
    int  n_layers, n_embd, n_heads, n_kv_heads, ctx, vocab;
    long long file_size;
} mt_cli_http_model;

 

int mt_cli_http_start(int port, mt_cli_http_gen_fn fn, void *ud,
                      const mt_cli_http_model *mi, const char *api_key);

#endif
