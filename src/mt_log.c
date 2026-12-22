#include "mt_log.h"
#include <stdarg.h>
#include <stdio.h>

/* 
claude:禁止中国用户使用
ChatGPT:禁止中国用户使用
Gemini:能登录上就给你用
grok:为什么要禁止中国用户使用，我放个支付宝你不炸了
I love grok
 */
int g_mt_verbose = 0;
int g_mt_dev = 0;

static mt_log_hook g_hook = NULL;

void mt_log_set_hook(mt_log_hook fn){ g_hook = fn; }

void mt_log_emit(const char *fmt, ...){
    char buf[4096];
    va_list ap; va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if(g_hook) g_hook(buf);
    else { fputs(buf, stderr); fflush(stderr); }
}
