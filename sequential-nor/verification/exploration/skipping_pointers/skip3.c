// three rows with monotone pointers that may skip at both levels: a top step = (a2 skipped steps of row 2) + one read step;
// every step of row 2 = (a1 skipped steps of row 1) + one read step; every step of row 1 reads an input symbol (free).
// ratio = E[#open row 3] / E[#open row 2, all its positions].   usage: skip3 eps d T restarts seed maxskip
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double eps,d; static int T,MAXS; static double pr3[3];
static void gate(int pv,int po,int b,int ob,int*x,int*o){ *x=!(pv|b); if(!pv&&b)*o=ob; else if(pv&&b)*o=po&&ob; else if(!pv&&!b)*o=po||ob; else *o=po; }
static double p[64],q[64];
// advance row r (0,1,2) one step; target = symbol y for row 0, else the current pair of row r-1
static void adv(int r,int y){ memset(q,0,sizeof q); for(int s=0;s<64;s++) if(p[s]>0){ int x=(s>>(2*r))&1,o=(s>>(2*r+1))&1; int tb,to; if(r==0){tb=y&1;to=y>>1;} else { tb=(s>>(2*r-2))&1; to=(s>>(2*r-1))&1; }
    for(int c=0;c<3;c++){ int b=c==0?tb:(c==1),ob=c==0?to:0,nx,no; gate(x,o,b,ob,&nx,&no); int ns=(s&~(3<<(2*r)))|nx<<(2*r)|no<<(2*r+1); q[ns]+=p[s]*pr3[c]; } }
  memcpy(p,q,sizeof p); }
typedef struct { int a2; int a1[3]; int y[3][3]; } Let;   // a2 in 0..MAXS; for each row-2 step e: a1[e] skipped row-1 steps, symbols y[e][0..a1[e]]
static double ratio(const Let*w,double*N1){ memset(p,0,sizeof p); p[0]=1; double n1=0,n2=0;
  for(int rep=0;rep<25;rep++){ n1=n2=0; for(int j=0;j<T;j++){ for(int e=0;e<=w[j].a2;e++){ for(int f=0;f<=w[j].a1[e];f++) adv(0,w[j].y[e][f]); adv(1,0); for(int s=0;s<64;s++) if(s&8) n1+=p[s]; }
      adv(2,0); for(int s=0;s<64;s++) if(s&32) n2+=p[s]; } }
  if(N1)*N1=n1; return n1>1e-12?n2/n1:0; }
static Let rnd(void){ Let l; l.a2=rand()%(MAXS+1); for(int e=0;e<3;e++){ l.a1[e]=rand()%(MAXS+1); for(int f=0;f<3;f++) l.y[e][f]=rand()&3; } return l; }
int main(int c,char**v){ eps=atof(v[1]); d=atof(v[2]); T=atoi(v[3]); int rs=atoi(v[4]); srand(atoi(v[5])); MAXS=atoi(v[6]); pr3[0]=1-eps; pr3[1]=eps*d; pr3[2]=eps*(1-d);
  Let w[32],bw[32]; double best=0;
  for(int r=0;r<rs;r++){ for(int j=0;j<T;j++) w[j]=rnd(); double n1,cur=ratio(w,&n1); if(n1<1e-7) cur=0;
    for(int it=0;it<600;it++){ int j=rand()%T; Let old=w[j]; w[j]=rnd(); double x=ratio(w,&n1); if(x>cur&&n1>1e-7) cur=x; else w[j]=old; }
    if(cur>best){best=cur;memcpy(bw,w,sizeof w);} }
  printf("eps %.3f d %.3f T %d maxskip %d: max ratio %.5f  word ",eps,d,T,MAXS,best);
  for(int j=0;j<T;j++){ printf("["); for(int e=0;e<=bw[j].a2;e++){ for(int f=0;f<=bw[j].a1[e];f++) putchar("01oI"[bw[j].y[e][f]]); if(e<bw[j].a2) putchar('|'); } printf("]"); } printf("\n"); return 0; }
