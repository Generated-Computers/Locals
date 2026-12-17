// two ideal towers, same noise, different bottom rows: fraction of columns that differ, per layer
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]); int W=atoi(v[2]), L=atoi(v[3]); int mode=atoi(v[4]);
 char *a=malloc(W),*b=malloc(W),*a2=malloc(W),*b2=malloc(W); double d=0.45;
 for(int k=0;k<W;k++){ a[k]=U()<0.4; b[k]=U()<0.4; if(k&&a[k-1])a[k]=0; if(k&&b[k-1])b[k]=0; }
 if(mode==1) for(int k=0;k<W;k++){ a[k]=(k%2==0); b[k]=(k%2==1);} 
 for(int l=0;l<L;l++){ long diff=0; for(int k=0;k<W;k++) diff+=(a[k]!=b[k]);
   if(l%(L/20)==0) printf("layer %5d diff %.6f\n",l,(double)diff/W);
   int pa=0,pb=0; for(int k=0;k<W;k++){ int ra,rb; if(U()<eps){ int f=U()<d; ra=rb=f;} else {ra=a[k]; rb=b[k];}
     a2[k]=!(pa|ra); b2[k]=!(pb|rb); pa=a2[k]; pb=b2[k]; }
   char*t=a;a=a2;a2=t; t=b;b=b2;b2=t; }
}
