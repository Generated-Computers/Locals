// three-state form of the coupled pair (0 = both 0, 1 = discrepancy, 2 = both 1), co-moving frame, ring of width W.
// AND cells (even c) take the min, OR cells (odd c) take the max; input = old(c+1), or forced (AND 0 / OR 2) w.p. eps*d,
// or neutral (AND 2 / OR 0) w.p. eps*(1-d). Start: all 1 (every position open). Print p_s and the run statistics.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static unsigned long long s=88172645463325252ULL;
static inline unsigned long long R64(){ s^=s<<13; s^=s>>7; s^=s<<17; return s;}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int W=atoi(v[3]),L=atoi(v[4]),every=atoi(v[5]); W-=W%2;
 unsigned long long tF=(unsigned long long)(eps*d*18446744073709551615.0), tN=(unsigned long long)(eps*18446744073709551615.0);
 unsigned char *A=malloc(W),*B=malloc(W); for(int k=0;k<W;k++) A[k]=1;
 for(int r=1;r<=L;r++){
   // start the sweep at a cell whose output does not depend on the left: AND with input 0 or OR with input 2
   int st=-1; for(int k=0;k<W&&st<0;k++){ int in=A[(k+1)%W]; if((k%2==0&&in==0)||(k%2==1&&in==2)) st=k; }
   if(st<0) st=0;
   int prev=1;
   for(int j=0;j<W;j++){ int k=(st+j)%W; unsigned long long u=R64(); int in;
     if(u<tF) in=(k%2==0)?0:2; else if(u<tN) in=(k%2==0)?2:0; else in=A[(k+1)%W];
     int nv; if(j==0) nv=in; else nv=(k%2==0)?(prev<in?prev:in):(prev>in?prev:in);
     B[k]=nv; prev=nv; }
   unsigned char*t=A;A=B;B=t;
   if(r%every==0){ long m=0,runs=0; for(int k=0;k<W;k++){ if(A[k]==1){ m++; if(A[(k+W-1)%W]!=1) runs++; } }
     printf("eps %.3f row %6d p %.3e runs/cell %.3e mean run %.1f\n",eps,r,(double)m/W,(double)runs/W,runs?(double)m/runs:0); fflush(stdout);
     if(m==0) break; } }
}
