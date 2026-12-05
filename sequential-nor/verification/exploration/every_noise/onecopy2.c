// single copy U (values 0/1) from all-1, co-moving frame; AND at even c, OR at odd c.
// Reports: magnetization deviation mu = P(U(x)=1)+P(U(x+1)=1)-1 (parity averaged), wall density,
// densities of length-3 domains of each kind, and the predicted first-order bias 2 eps (1-2d)(n03-n13)
// next to the nucleation term 3 eps^2 d(1-d) mu, so their ratio can be read off.
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline unsigned long long R64(){ s^=s<<13; s^=s>>7; s^=s<<17; return s;}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int W=atoi(v[3]),L=atoi(v[4]),every=atoi(v[5]); W-=W%2;
 unsigned long long tF=(unsigned long long)(eps*d*18446744073709551615.0), tN=(unsigned long long)(eps*18446744073709551615.0);
 unsigned char *A=malloc(W),*B=malloc(W); for(int k=0;k<W;k++) A[k]=1;
 for(int r=1;r<=L;r++){
   int st=-1; for(int k=0;k<W&&st<0;k++){ int in=A[(k+1)%W]; if((k%2==0&&in==0)||(k%2==1&&in==1)) st=k; } if(st<0) st=0;
   int prev=1;
   for(int j=0;j<W;j++){ int k=(st+j)%W; unsigned long long u=R64(); int in;
     if(u<tF) in=(k%2==0)?0:1; else if(u<tN) in=(k%2==0)?1:0; else in=A[(k+1)%W];
     int nv= j==0? in : ((k%2==0)?(prev&&in):(prev||in)); B[k]=nv; prev=nv; }
   unsigned char*t=A;A=B;B=t;
   if(r%every==0){ long ones=0,walls=0,n03=0,n13=0;
     for(int k=0;k<W;k++){ ones+=A[k]; if(A[k]!=A[(k+W-1)%W]){ walls++; int v0=A[k],L1=1; while(L1<6&&A[(k+L1)%W]==v0) L1++; if(L1==3){ if(v0) n13++; else n03++; } } }
     double mu=2.0*ones/W-1, bias=2*eps*(1-2*d)*(double)(n03-n13)/W, nuc=3*eps*eps*d*(1-d)*mu;
     printf("row %5d mu %.4e walls %.4f n03 %.2e n13 %.2e bias %.2e nucleation %.2e ratio %.3f\n",r,mu,(double)walls/W,(double)n03/W,(double)n13/W,bias,nuc,nuc!=0?bias/nuc:0); fflush(stdout); } }
}
