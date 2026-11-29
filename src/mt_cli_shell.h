#ifndef MT_CLI_SHELL_H
#define MT_CLI_SHELL_H
#include "mt_cli_args.h"
#include "mt_forward.h"

void mt_shell_banner(const mt_cli_args *a, const mt_cfg *cfg, int vocab, const mt_gguf_file *f);
 
const char *mt_shell_quant_hint(const char *path);
const char *mt_shell_quant_hint_file(const char *path, const mt_gguf_file *f);
void mt_shell_prompt(void);

#endif
