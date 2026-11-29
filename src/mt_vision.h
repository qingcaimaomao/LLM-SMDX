#ifndef MT_VISION_H
#define MT_VISION_H
#include "mt_gguf.h"
int mt_vision_available(mt_gguf_file *f);
int mt_vision_forward(mt_gguf_file *f, const float *pix, int W, int H,
                      float *emb, int emb_cap, int *emb_dim, int *n_tok_out);
#endif
