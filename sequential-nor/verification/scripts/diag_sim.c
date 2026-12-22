/* diag_sim.c: bit-sliced simulation of the diagonal automaton from all '?' on a ring of N = 64*W sites.
   z_i = NOR_K(y_{i-1},y_i) w.p. 1-eps, 0 w.p. eps*d, NOT_K(y_{i-1}) w.p. eps*(1-d).
   build: cc -O3 -o diag_sim diag_sim.c -lm
   usage: diag_sim W eps d T seed     prints at log-spaced times: t, eps^2 t, density of '?', closed blocks per site,
   walls (value changes between adjacent closed sites, at even t) per site.                                   */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
static uint64_t s0, s1;
static inline uint64_t rnd(void){ uint64_t a=s0, b=s1; s0=b; a^=a<<23; a^=a>>17; a^=b^(b>>26); s1=a; return a+b; }
static inline double urand(void){ return (rnd()>>11)*(1.0/9007199254740992.0); }
int main(int argc,char**argv){
  if(argc<6){ fprintf(stderr,"usage: diag_sim W eps d T seed\n"); return 1; }
  int W=atoi(argv[1]); double eps=atof(argv[2]), d=atof(argv[3]); long T=atol(argv[4]); s0=0x9E3779B97F4A7C15ULL*(atol(argv[5])+1); s1=0xD1B54A32D192ED03ULL^s0;
  for(int i=0;i<20;i++) rnd();
  long N=64L*W;
  uint64_t *c=calloc(W,8), *v=calloc(W,8), *zc=calloc(W,8), *zv=calloc(W,8);
  double lg=log1p(-eps);
  long next=(long)floor(log(1-urand())/lg);   /* index of the next noisy site in the stream of site-steps */
  long pos=0; double tnext=1;
  for(long t=1;t<=T;t++){
    for(int w=0;w<W;w++){
      uint64_t cp=(c[w]<<1)|(c[(w+W-1)%W]>>63), vp=(v[w]<<1)|(v[(w+W-1)%W]>>63);
      uint64_t one=cp&~vp&c[w]&~v[w], zero=(cp&vp)|(c[w]&v[w]);
      zc[w]=one|zero; zv[w]=one;
    }
    /* noise */
    long base=(t-1)*N;
    while(next<base+N){ long i=next-base; int w=i>>6, b=i&63; uint64_t m=1ULL<<b;
      if(urand()<d){ zc[w]|=m; zv[w]&=~m; }
      else { long j=(i+N-1)%N; int cw=j>>6, cb=j&63; int cl=(c[cw]>>cb)&1, vl=(v[cw]>>cb)&1;
        if(cl){ zc[w]|=m; if(vl) zv[w]&=~m; else zv[w]|=m; } else { zc[w]&=~m; zv[w]&=~m; } }
      next+=1+(long)floor(log(1-urand())/lg); }
    uint64_t *tc=c,*tv=v; c=zc; v=zv; zc=tc; zv=tv;
    if(t>=tnext||t==T){
      long cl=0, blocks=0, walls=0;
      for(int w=0;w<W;w++){ cl+=__builtin_popcountll(c[w]);
        uint64_t cp=(c[w]<<1)|(c[(w+W-1)%W]>>63), vp=(v[w]<<1)|(v[(w+W-1)%W]>>63);
        blocks+=__builtin_popcountll(c[w]&~cp); walls+=__builtin_popcountll(c[w]&cp&(v[w]^vp)); }
      printf("%ld %.5g %.6g %.5g %.5g\n",t,eps*eps*t,1-(double)cl/N,(double)blocks/N,(double)walls/N); fflush(stdout);
      tnext=ceil(tnext*1.25); }
  }
  (void)pos; return 0;
}
