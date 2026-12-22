// R-row chain driven by a periodic input word; phi compares the top two rows:
// phi = (oR_new + kap*[oR_old=1,oR_new=0]) - theta*(o(R-1)_new + kap*[o(R-1)_old=1,o(R-1)_new=0])
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int NR, NS; static double eps,d,theta,kap;
static void gate(int pv,int po,int b,int ob,int*x,int*o){ *x=!(pv|b); if(!pv&&b)*o=ob; else if(pv&&b)*o=po&&ob; else if(!pv&&!b)*o=po||ob; else *o=po; }
typedef struct { int n; int t[243]; double p[243]; } Row; static Row *TR[4]; static double *RW[4];
static int cnt; static int tt[243]; static double pp[243]; static double rr;
static void rec(int y,int s,int row,int b,int ob,int ns,double p){ if(row==NR){ tt[cnt]=ns; pp[cnt]=p; cnt++;
    int oR=(s>>(2*NR-1))&1, oR1=(s>>(2*NR-3))&1, nR=(ns>>(2*NR-1))&1, nR1=(ns>>(2*NR-3))&1;
    rr+=p*((nR+kap*(oR&&!nR)) - theta*(nR1+kap*(oR1&&!nR1))); return; }
  int x=(s>>(2*row))&1, o=(s>>(2*row+1))&1; double pl[3]={1-eps,eps*d,eps*(1-d)}; int lb[3]={b,1,0}, lo[3]={ob,0,0};
  for(int i=0;i<3;i++){ int nx,no; gate(x,o,lb[i],lo[i],&nx,&no); rec(y,s,row+1,nx,no,ns|(nx<<(2*row))|(no<<(2*row+1)),p*pl[i]); } }
static void build(void){ for(int y=0;y<4;y++){ TR[y]=malloc(sizeof(Row)*NS); RW[y]=malloc(sizeof(double)*NS);
   for(int s=0;s<NS;s++){ cnt=0; rr=0; rec(y,s,0,y&1,y>>1,0,1.0); TR[y][s].n=cnt; memcpy(TR[y][s].t,tt,sizeof(int)*cnt); memcpy(TR[y][s].p,pp,sizeof(double)*cnt); RW[y][s]=rr; } } }
static double *pi,*q;
static double avg(const int*w,int p){ memset(pi,0,sizeof(double)*NS); pi[0]=1; double acc=0; int reps=3000/p+60;
 for(int r=0;r<reps;r++) for(int k=0;k<p;k++){ int y=w[k]; double a=0; memset(q,0,sizeof(double)*NS);
   for(int s=0;s<NS;s++) if(pi[s]>1e-15){ a+=pi[s]*RW[y][s]; Row*R=&TR[y][s]; for(int j=0;j<R->n;j++) q[R->t[j]]+=pi[s]*R->p[j]; }
   if(r>=reps/2) acc+=a; double*t=pi;pi=q;q=t; }
 return acc/((reps-reps/2)*p); }
static int adm(const int*w,int p){ for(int k=0;k<p;k++) if((w[k]&1)&&(w[(k+1)%p]&1)) return 0; return 1; }
static unsigned long long rs=1234567; static int rnd(int n){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs%n; }
int main(int c,char**v){ if(c>8){ NR=atoi(v[1]); NS=1<<(2*NR); eps=atof(v[2]); d=atof(v[3]); theta=atof(v[4]); kap=atof(v[5]); pi=malloc(sizeof(double)*NS); q=malloc(sizeof(double)*NS); build(); int w[64],p=0; for(char*t=v[8];*t;t++) w[p++]=*t-'0'; printf("R %d eps %.3f theta %.4f kap %.2f word %s: %.3e\n",NR,eps,theta,kap,v[8],avg(w,p)); return 0; }
 NR=atoi(v[1]); NS=1<<(2*NR); eps=atof(v[2]); d=atof(v[3]); theta=atof(v[4]); kap=atof(v[5]); int pmax=atoi(v[6]); int restarts=atoi(v[7]);
 pi=malloc(sizeof(double)*NS); q=malloc(sizeof(double)*NS); build(); double best=-1e9; int bw[64],bp=0;
 for(int p=2;p<=pmax;p++) for(int rr=0;rr<restarts;rr++){ int w[64]; do{ for(int k=0;k<p;k++) w[k]=rnd(4);}while(!adm(w,p));
   double cur=avg(w,p); int improved=1; while(improved){ improved=0; for(int k=0;k<p;k++) for(int y=0;y<4;y++){ if(y==w[k]) continue; int old=w[k]; w[k]=y; if(adm(w,p)){ double a=avg(w,p); if(a>cur+1e-12){cur=a; improved=1; continue;} } w[k]=old; } }
   if(cur>best){best=cur; bp=p; memcpy(bw,w,sizeof(int)*p);} }
 printf("R %d eps %.3f theta %.5f kap %.2f: best %.3e period %d word ",NR,eps,theta,kap,best,bp);
 for(int k=0;k<bp;k++) printf("%d%d ",bw[k]&1,bw[k]>>1); printf("\n"); }
