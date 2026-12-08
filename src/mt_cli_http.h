#ifndef MT_CLI_HTTP_H
#define MT_CLI_HTTP_H
#include <stddef.h>

 

 

/* 生成回调的特殊返回码：等生成锁超时（队列等待超时），HTTP 层转 503 */
#define MT_CLI_HTTP_BUSY (-9)

typedef int (*mt_cli_http_emit_fn)(void *emit_ud, const char *token_text);

typedef int (*mt_cli_http_gen_fn)(void *ud, const char *prompt, int max_new,
                                  char *out, int cap,
                                  mt_cli_http_emit_fn emit, void *emit_ud,
                                  double *out_tps);

 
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

void mt_cli_http_set_web(const char *dir, const char *lang);

#endif
