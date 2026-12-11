// R rows; the top row reads row R-1 through a monotone pointer that may skip positions:
// a letter is (y) = normal step, or (y1,y2) = the rows below the top advance one step with y1 (unread), then a full step with y2.
// Inputs need not be admissible if FREE=1 (the row below row 1 is read with skips or repeats as well).
// ratio = E[#open top] / E[#open in row R-1 over all its positions].  usage: skip eps d R T restarts seed free maxskip
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double eps,d; static int R,T,NS,NO,NOL,FREE,MAXS; static int *nxt,*nxl; static double *pr,*prl;
static void gate(int pv,int po,int b,int ob,int*x,int*o){ *x=!(pv|b); if(!pv&&b)*o=ob; else if(pv&&b)*o=po&&ob; else if(!pv&&!b)*o=po||ob; else *o=po; }
static void build(int rows,int**tab,double**p3,int*no){ int n=1; for(int i=0;i<rows;i++)n*=3; *no=n; *tab=malloc(sizeof(int)*4*NS*n); *p3=malloc(sizeof(double)*n); double p[3]={1-eps,eps*d,eps*(1-d)};
  for(int k=0;k<n;k++){ double q=1; int kk=k; for(int i=0;i<rows;i++){ q*=p[kk%3]; kk/=3; } (*p3)[k]=q; }
  for(int y=0;y<4;y++)for(int s=0;s<NS;s++)for(int k=0;k<n;k++){ int rb=y&1,ro=y>>1,kk=k,ns=s;
    for(int i=0;i<rows;i++){ int x=(s>>(2*i))&1,o=(s>>(2*i+1))&1,c=kk%3; kk/=3; int b=c==0?rb:(c==1),ob=c==0?ro:0,nx,no2; gate(x,o,b,ob,&nx,&no2); ns&=~(3<<(2*i)); ns|=nx<<(2*i)|no2<<(2*i+1); rb=nx; ro=no2; }
    (*tab)[(y*NS+s)*n+k]=ns; } }
static double p[4096],q[4096];
static void app(const int*tab,const double*p3,int no,int y){ memset(q,0,sizeof(double)*NS); for(int s=0;s<NS;s++) if(p[s]>0){ const int*nx=tab+(y*NS+s)*no; for(int k=0;k<no;k++) q[nx[k]]+=p[s]*p3[k]; } memcpy(p,q,sizeof(double)*NS); }
// word letter: bits 0-1 y (full step), bits 2-3 skip count (0..MAXS-1), bits 4.. symbols of skipped steps (2 bits each, up to 2)
static double ratio(const int*w,double*N1){ memset(p,0,sizeof(double)*NS); p[0]=1; double n1=0,n2=0; int b1=1<<(2*(R-2)+1), b2=1<<(2*(R-1)+1);
  for(int rep=0;rep<25;rep++){ n1=n2=0; for(int j=0;j<T;j++){ int sk=(w[j]>>2)&3; for(int e=0;e<sk;e++){ app(nxl,prl,NOL,(w[j]>>(4+2*e))&3); for(int s=0;s<NS;s++) if(s&b1) n1+=p[s]; }
      app(nxt,pr,NO,w[j]&3); for(int s=0;s<NS;s++){ if(s&b2) n2+=p[s]; if(s&b1) n1+=p[s]; } } }
  if(N1)*N1=n1; return n1>1e-12?n2/n1:0; }
static int rnd(void){ int sk=rand()%MAXS; return (rand()&3)|sk<<2|(rand()&15)<<4; }
static int valid(const int*w){ int any=0; for(int j=0;j<T;j++){ if(w[j]&2) any=1; int sk=(w[j]>>2)&3; for(int e=0;e<sk;e++) if((w[j]>>(4+2*e))&2) any=1; }
  if(!any) return 0; if(FREE) return 1;
  int seq[256],n=0; for(int j=0;j<T;j++){ int sk=(w[j]>>2)&3; for(int e=0;e<sk;e++) seq[n++]=(w[j]>>(4+2*e))&3; seq[n++]=w[j]&3; }
  for(int i=0;i<n;i++) if((seq[i]&1)&&(seq[(i+1)%n]&1)) return 0; return n>1; }
int main(int c,char**v){ eps=atof(v[1]); d=atof(v[2]); R=atoi(v[3]); T=atoi(v[4]); int rs=atoi(v[5]); srand(atoi(v[6])); FREE=atoi(v[7]); MAXS=atoi(v[8]); NS=1<<(2*R);
  build(R,&nxt,&pr,&NO); build(R-1,&nxl,&prl,&NOL); int w[64],bw[64]; double best=0;
  for(int r=0;r<rs;r++){ do{ for(int j=0;j<T;j++) w[j]=rnd(); }while(!valid(w)); double cur=ratio(w,NULL);
    for(int it=0;it<400;it++){ int j=rand()%T,old=w[j]; w[j]=rnd(); double n1,x=valid(w)?ratio(w,&n1):0; if(x>cur&&n1>1e-7) cur=x; else w[j]=old; }
    if(cur>best){best=cur;memcpy(bw,w,sizeof w);} }
  printf("eps %.3f d %.3f rows %d T %d free %d maxskip %d: max ratio %.5f  word ",eps,d,R,T,FREE,MAXS-1,best);
  for(int j=0;j<T;j++){ int sk=(bw[j]>>2)&3; for(int e=0;e<sk;e++) printf("(%c)","01oI"[(bw[j]>>(4+2*e))&3]); putchar("01oI"[bw[j]&3]); } printf("\n"); return 0; }
