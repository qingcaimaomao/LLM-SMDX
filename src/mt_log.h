#ifndef MT_LOG_H
#define MT_LOG_H
#include <stdio.h>

 
#define MTC_RST   "\033[0m"
#define MTC_ERR   "\033[1;91m"    
#define MTC_WARN  "\033[1;31m"    
#define MTC_OK    "\033[1;32m"    
#define MTC_INFO  "\033[1;36m"    
#define MTC_ACC   "\033[1;33m"    
#define MTC_DIM   "\033[2m"       

extern int g_mt_verbose;
extern int g_mt_dev;       

#define MT_LOG(...) do{ if(g_mt_verbose) fprintf(stderr, __VA_ARGS__); }while(0)
/* 失败路径专用：不受 -v 门控。诊断信息在退出前丢失过一次，用户只能看到"没有输出" */
#define MT_DIAG(...) do{ fprintf(stderr, __VA_ARGS__); }while(0)

 

typedef void (*mt_log_hook)(const char *line);
void mt_log_set_hook(mt_log_hook fn);
void mt_log_emit(const char *fmt, ...);

#endif
