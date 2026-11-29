#ifndef MT_BPE_H
#define MT_BPE_H
#include "mt_gguf.h"

typedef struct mt_bpe mt_bpe;

mt_bpe *mt_bpe_load(mt_gguf_file *f);
void    mt_bpe_free(mt_bpe *b);

 
int     mt_bpe_encode(mt_bpe *b, const char *text, int *out, int cap);

 
char   *mt_bpe_decode(mt_bpe *b, const int *ids, int n);

int     mt_bpe_vocab_size(mt_bpe *b);

int mt_bpe_find_special(mt_bpe *b, const char *name);
int mt_bpe_token_to_bytes(mt_bpe *b, int id, char *out, int cap);
#endif
