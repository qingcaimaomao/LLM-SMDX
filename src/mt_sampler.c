#include "mt_sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void mt_sampler_init(mt_sampler *s){
    s->temperature=0.8f; s->top_k=40; s->top_p=0.95f; s->rng=123456789u;
    s->repeat_penalty=1.0f; s->repeat_last_n=64;
    s->hist_pos=0; s->hist_len=0; s->loop_guard=1;
}

void mt_sampler_push(mt_sampler *s, int tok){
    s->hist[s->hist_pos] = tok;
    s->hist_pos = (s->hist_pos + 1) % 256;
    if(s->hist_len < 256) s->hist_len++;
}

int mt_sampler_is_loop(const mt_sampler *s){
    if(!s || !s->loop_guard) return 0;
    if(s->hist_len < 48) return 0;
     

    /* require three identical blocks in a row; comparing two blocks alone
       flags legitimate enumeration ("list 1..N", counting, tables). */
    for(int p = 1; p <= 12; p++){
        if(s->hist_len < 3*p) continue;
        int ok = 1;
        for(int i = 0; i < p; i++){
            int a = (s->hist_pos - 3*p + i + 256*3) % 256;
            int b = (s->hist_pos - 2*p + i + 256*3) % 256;
            int c = (s->hist_pos -   p + i + 256*3) % 256;
            if(s->hist[a] != s->hist[b] || s->hist[b] != s->hist[c]){ ok = 0; break; }
        }
        if(ok) return 1;
    }
    return 0;
}

static unsigned xorshift(unsigned *s){
    unsigned x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x;
}
static float rnd(unsigned *s){
    return (xorshift(s)>>8) * (1.0f/16777216.0f);
}

typedef struct { float v; int i; } mt_vi;
static __attribute__((unused)) int mt_cmp_desc(const void*a,const void*b){
    float x=((const mt_vi*)a)->v, y=((const mt_vi*)b)->v;
    return (x<y)-(x>y);
}

int mt_sample(float *logits,int n,mt_sampler *s){
    if(!logits || !s || n<=0) return -1;

/* 吞下绝望，吞下苦难，就像封建社会的人吞下观音土，不同的是，吞下观音土的人肚子会涨的很大，会死；而吞下苦难的人肚子会越来越小，只能不断的吞下苦难来饱腹…… */
    if(!isfinite(s->temperature) || s->temperature <= 0.0f){
        int best=0; float bv=logits[0];
        for(int i=1;i<n;i++)if(logits[i]>bv){bv=logits[i];best=i;}
        return best;
    }
     

    if(s->repeat_penalty != 1.0f && s->hist_len > 0 && s->repeat_last_n > 0){
        int lim = s->repeat_last_n < s->hist_len ? s->repeat_last_n : s->hist_len;
        for(int h=0; h<lim; h++){
            int idx = (s->hist_pos - 1 - h + 256*2) % 256;
            int t = s->hist[idx];
            if(t < 0 || t >= n) continue;
            if(logits[t] > 0.0f) logits[t] /= s->repeat_penalty;
            else                 logits[t] *= s->repeat_penalty;
        }
    }
     
    if(!isfinite(s->top_p) || s->top_p <= 0.0f) s->top_p = 1.0f;
    if(s->top_p > 1.0f) s->top_p = 1.0f;
    float inv=1.0f/s->temperature;
    for(int i=0;i<n;i++)logits[i]*=inv;

     

    int k = (s->top_k > 0 && s->top_k < n) ? s->top_k : n;
    if(k > 256) k = 256;
    mt_vi top[256];
    int cnt = 0;
    for(int i = 0; i < n; i++){
        float v = logits[i];
        if(cnt < k){
            int j = cnt++;
            while(j > 0 && top[j-1].v < v){ top[j] = top[j-1]; j--; }
            top[j].v = v; top[j].i = i;
        } else if(v > top[cnt-1].v){
            int j = cnt - 1;
            while(j > 0 && top[j-1].v < v){ top[j] = top[j-1]; j--; }
            top[j].v = v; top[j].i = i;
        }
    }
    mt_vi *arr = top;

     
     
    double sum=0;
    k = cnt;
    for(int i=0;i<k;i++){ sum += exp(arr[i].v - arr[0].v); }
    double acc=0; int cut=k;
    for(int i=0;i<k;i++){
        double p=exp(arr[i].v - arr[0].v)/sum;
        acc+=p;
        if(acc>=s->top_p){ cut=i+1; break; }
    }
     
    double r=(double)rnd(&s->rng)*acc;
    double a2=0; int chosen=arr[0].i;
    for(int i=0;i<cut;i++){
        double p=exp(arr[i].v - arr[0].v)/sum;
        a2+=p;
        if(r<=a2){ chosen=arr[i].i; break; }
    }
     
    return chosen;
}
