#ifndef MT_SAMPLER_H
#define MT_SAMPLER_H

typedef struct {
    float temperature;    
    int   top_k;          
    float top_p;          
    unsigned rng;
     

    float repeat_penalty;
    int   repeat_last_n;
    int   hist[256];      
    int   hist_pos;
    int   hist_len;
    int   loop_guard;     /* 0 disables the repetitive-output detector */
} mt_sampler;

void mt_sampler_init(mt_sampler *s);
int  mt_sample(float *logits, int n, mt_sampler *s);
void mt_sampler_push(mt_sampler *s, int tok);
 
int  mt_sampler_is_loop(const mt_sampler *s);

#endif
