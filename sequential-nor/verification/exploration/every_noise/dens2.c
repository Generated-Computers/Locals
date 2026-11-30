// stationary density of ones (x) and walls in the ideal tower (co-moving y-picture), long run
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]); int W=atoi(v[2]),L=atoi(v[3]); double d=0.45;
 char *X=malloc(W),*X2=malloc(W); for(int k=0;k<W;k++) X[k]=(k%2);
 for(int r=1;r<=L;r++){ int px=X[W-1]; long ones=0;
   for(int k=0;k<W;k++){ int b= U()<eps ? (U()<d) : X[(k+1)%W]; int nx=!(px|b); X2[k]=nx; px=nx; ones+=nx; }
   char*t=X;X=X2;X2=t; double nd=(double)ones/W; if(r>L/2) d=0.9*d+0.1*nd; else d=nd;
   if(r%(L/5)==0){ long w=0; for(int k=0;k<W;k++){ int y=X[k]^(k&1), y1=X[(k+1)%W]^((k+1)&1); if(y!=y1) w++; } printf("eps %.3f row %6d density %.5f 1-2d %.5f walls/cell %.5f\n",eps,r,nd,1-2*nd,(double)w/W); } }
}
