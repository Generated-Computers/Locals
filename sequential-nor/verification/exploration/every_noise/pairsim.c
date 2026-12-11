// coupled pair in the co-moving frame (column c, AND at even c), periodic boundary; start Y+ = (1^a 0^g)*, Y- = 0
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int a=atoi(v[3]),g=atoi(v[4]),W=atoi(v[5]),L=atoi(v[6]); W-=W%(a+g);
 char *P=malloc(W),*M=malloc(W),*P2=malloc(W),*M2=malloc(W);
 for(int k=0;k<W;k++){ int m=(k-1+a+g)%(a+g); P[k]= m<a; M[k]=0; }
 for(int r=1;r<=L;r++){ int pp=P[W-1],pm=M[W-1]; // sweep on a ring: start from the last cell of the old row (approximation at the seam)
   for(int k=0;k<W;k++){ int andc=(k%2==0); int ip,im; double u=U(); if(u<eps*d){ ip=im= andc?0:1; } else if(u<eps){ ip=im= andc?1:0; } else { ip=P[(k+1)%W]; im=M[(k+1)%W]; }
     int np= andc?(pp&&ip):(pp||ip), nm= andc?(pm&&im):(pm||im); P2[k]=np; M2[k]=nm; pp=np; pm=nm; }
   char*t=P;P=P2;P2=t; t=M;M=M2;M2=t;
   long dm=0,mp=0,mm=0; for(int k=0;k<W;k++){ dm+=P[k]&&!M[k]; mp+=P[k]; mm+=M[k]; }
   if(r<=8||r%20==0) printf("row %4d D %.5f  Y+ ones %.5f  Y- ones %.5f\n",r,(double)dm/W,(double)mp/W,(double)mm/W); }
}
