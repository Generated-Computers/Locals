// coupled pair, co-moving frame, ring of width W. Background: long domains of length B (odd, alternating 1/0) in both copies.
// Insert isolated D-domains of length L: different-copy (Y+ wall shifted left by L relative to Y-) at the left wall of each 1-domain.
// Track D-mass and number of D-domains over rows (many independent copies via a wide ring).
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int B=atoi(v[3]),L=atoi(v[4]),W=atoi(v[5]),Rw=atoi(v[6]);
 int per=2*B; W-=W%per; char *P=malloc(W),*M=malloc(W),*P2=malloc(W),*M2=malloc(W);
 // background: 1-domain on [1, B] (odd ends since B odd), 0-domain on [B+1, 2B] mod per (even ends)
 for(int k=0;k<W;k++){ int m=k%per; int y=(m>=1&&m<=B); P[k]=y; M[k]=y; }
 // different-copy D at left wall: Y+ starts its 1-domain L cells earlier (L even keeps parity: wall at odd 1-L)
 for(int k=0;k<W;k++){ int m=k%per; if(m>=per+1-L || (m<1 && 1-L<=m-per)) P[k]=1; }
 for(int k=0;k<W;k++){ int m=k%per; if(m>per-L || m==0) P[k]=1; }
 long dm0=0; for(int k=0;k<W;k++) dm0+=P[k]&&!M[k];
 printf("start D/period %.3f\n",(double)dm0/(W/per));
 for(int r=1;r<=Rw;r++){ int pp=P[W-1],pm=M[W-1];
   for(int k=0;k<W;k++){ int andc=(k%2==0); int ip,im; double u=U(); if(u<eps*d){ ip=im= andc?0:1; } else if(u<eps){ ip=im= andc?1:0; } else { ip=P[(k+1)%W]; im=M[(k+1)%W]; }
     int np= andc?(pp&&ip):(pp||ip), nm= andc?(pm&&im):(pm||im); P2[k]=np; M2[k]=nm; pp=np; pm=nm; }
   char*t=P;P=P2;P2=t; t=M;M=M2;M2=t;
   if(r%(Rw/8)==0){ long dm=0,nd=0; for(int k=0;k<W;k++){ int dd=P[k]&&!M[k]; dm+=dd; if(dd&&!(P[(k+W-1)%W]&&!M[(k+W-1)%W])) nd++; }
     printf("row %5d D/period %.4f domains/period %.4f\n",r,(double)dm/(W/per),(double)nd/(W/per)); } }
}
