// one copy from all 1 (co-moving frame): fraction of walls whose nearer neighbouring wall is at distance 3
// (a domain of length 3 next to it), compared with sqrt(eps); and the mean domain length.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long long s=88172645463325252ULL;
static inline unsigned long long R64(){ s^=s<<13; s^=s>>7; s^=s<<17; return s;}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int W=atoi(v[3]),L=atoi(v[4]); W-=W%2;
 unsigned long long tF=(unsigned long long)(eps*d*18446744073709551615.0), tN=(unsigned long long)(eps*18446744073709551615.0);
 unsigned char *A=malloc(W),*B=malloc(W); for(int k=0;k<W;k++) A[k]=1;
 for(int r=1;r<=L;r++){
   int st=-1; for(int k=0;k<W&&st<0;k++){ int in=A[(k+1)%W]; if((k%2==0&&in==0)||(k%2==1&&in==1)) st=k; } if(st<0) st=0;
   int prev=1;
   for(int j=0;j<W;j++){ int k=(st+j)%W; unsigned long long u=R64(); int in;
     if(u<tF) in=(k%2==0)?0:1; else if(u<tN) in=(k%2==0)?1:0; else in=A[(k+1)%W];
     int nv= j==0? in : ((k%2==0)?(prev&&in):(prev||in)); B[k]=nv; prev=nv; }
   unsigned char*t=A;A=B;B=t; }
 // walls and domain lengths
 int *wl=malloc(sizeof(int)*W); int nw=0; for(int k=0;k<W;k++) if(A[k]!=A[(k+W-1)%W]) wl[nw++]=k;
 long close=0; double sumlen=0;
 for(int i=0;i<nw;i++){ int a=(wl[i]-wl[(i+nw-1)%nw]+W)%W, b=(wl[(i+1)%nw]-wl[i]+W)%W; if(a<=3||b<=3) close++; sumlen+=b; }
 printf("eps %.3f d %.2f: walls/cell %.4f, walls next to a length-3 domain %.4f (sqrt(eps) %.3f, ratio %.2f), mean domain %.1f\n",
   eps,d,(double)nw/W,(double)close/nw,sqrt(eps),(double)close/nw/sqrt(eps),sumlen/nw);
}
