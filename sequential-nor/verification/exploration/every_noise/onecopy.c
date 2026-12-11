// one copy, co-moving frame, ring; start (1^a 0^g)*; print density of ones and wall count per row
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int a=atoi(v[3]),g=atoi(v[4]),W=atoi(v[5]),L=atoi(v[6]); W-=W%(a+g);
 char *P=malloc(W),*P2=malloc(W);
 for(int k=0;k<W;k++){ int m=(k-1+a+g)%(a+g); P[k]= m<a; }
 for(int r=1;r<=L;r++){ int pp=P[W-1];
   for(int k=0;k<W;k++){ int andc=(k%2==0); int ip; double u=U(); if(u<eps*d) ip= andc?0:1; else if(u<eps) ip= andc?1:0; else ip=P[(k+1)%W];
     int np= andc?(pp&&ip):(pp||ip); P2[k]=np; pp=np; }
   char*t=P;P=P2;P2=t; long ones=0,w=0,iso=0; for(int k=0;k<W;k++){ ones+=P[k]; if(P[k]!=P[(k+W-1)%W]) w++; if(P[k]!=P[(k+W-1)%W] && P[k]!=P[(k+1)%W]) iso++; }
   printf("row %3d ones %.5f walls/cell %.5f isolated cells %.5f\n",r,(double)ones/W,(double)w/W,(double)iso/W); }
}
