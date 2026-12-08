#ifndef MT_EP_H
#define MT_EP_H

#include "mt_cli_args.h"

int  mt_ep_load_all(const char *dir, mt_cli_args *args);
void mt_ep_notify_model(const char *path, int n_layers, int n_embd, int n_vocab);
int  mt_ep_notify_prompt(const char *text);

int  mt_ep_takeover_ready(void);
const char *mt_ep_takeover_name(void);
int  mt_ep_run_loop(void);

void mt_ep_set_infer(int (*fn)(const char *prompt, char *out, int cap, void *ud), void *ud);

#endif
