// open density of each row of the R-row chain above a periodic input word (exact distribution evolution)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int NR,NS; static double eps,d;
static void gate(int pv,int po,int b,int ob,int*x,int*o){ *x=!(pv|b); if(!pv&&b)*o=ob; else if(pv&&b)*o=po&&ob; else if(!pv&&!b)*o=po||ob; else *o=po; }
int main(int c,char**v){ NR=atoi(v[1]); NS=1<<(2*NR); eps=atof(v[2]); d=atof(v[3]); int w[64],p=0; for(char*t=v[4];*t;t++) w[p++]=*t-'0';
 double *pi=calloc(NS,sizeof(double)),*q=malloc(NS*sizeof(double)); pi[0]=1; int reps=20000/p+50; double acc[16]={0}; long cntn=0;
 for(int r=0;r<reps;r++) for(int k=0;k<p;k++){ int y=w[k]; memset(q,0,NS*sizeof(double));
   for(int s=0;s<NS;s++) if(pi[s]>1e-16){ // enumerate noise for each row
     int nst=1; for(int i=0;i<NR;i++) nst*=3;
     for(int m=0;m<nst;m++){ int mm=m; double pr=pi[s]; int b=y&1, ob=y>>1, ns=0;
       for(int row=0;row<NR;row++){ int ch=mm%3; mm/=3; double pl= ch==0?1-eps: ch==1? eps*d: eps*(1-d); pr*=pl;
         int bb= ch==0? b: (ch==1?1:0), oo= ch==0? ob:0; int x=(s>>(2*row))&1, o=(s>>(2*row+1))&1, nx,no; gate(x,o,bb,oo,&nx,&no);
         ns|=(nx<<(2*row))|(no<<(2*row+1)); b=nx; ob=no; }
       q[ns]+=pr; } }
   double*t=pi;pi=q;q=t;
   if(r>=reps/2){ cntn++; for(int row=0;row<NR;row++){ double a=0; for(int s=0;s<NS;s++) if((s>>(2*row+1))&1) a+=pi[s]; acc[row]+=a; } } }
 printf("eps %.3f word %s:",eps,v[4]); for(int row=0;row<NR;row++) printf(" %.5f",acc[row]/cntn); printf("\n"); }
