/* diag_fcheck.c: independent floating-point re-check of a Lemma 177(ii) certificate (a cross-check, not part of the proof).
   Written from Definition diagca and the paragraph after Lemma diagweights, not from diag_pcheck.c.
   Encoding: a word w_1..w_L (w_1 leftmost) is indexed by sum_k sym(w_k) 3^(k-1)  (w_1 LEAST significant),
   sym: '0'->0, '1'->1, '?'->2 (star).
   build: cc -O2 -o diag_fcheck diag_fcheck.c -lm
   usage: diag_fcheck file G [mode]
     mode 0 (default): grid G x G of (u,v) in [0,1]^2: max over y,(u,v) of phi_y + h(suf) - h(pre)
     mode 1: also Karp max mean cycle for (L),(U) and for phi (no h), and effective extra c, at the points
             (u,v) in {0,1/3,2/3,1}^2 plus (0.5,0.5)
     mode 2: print value at (u,v)=(0.3,0.7) for each y in diag_pcheck's index order (for comparing with PCHECK_EVAL) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MAXW 2187
static int m; static double C, c, D, e1, e2, d1, d2;
static double A[4][MAXW], Hh[4][MAXW]; /* [0]=1, [1]=u, [2]=v, [3]=uv */
static int P3[12];
static double rat(const char*s){ long double n=0, dd=1; const char*p=strchr(s,'/'); n=strtold(s,NULL); if(p) dd=strtold(p+1,NULL); return (double)(n/dd); }
static int sym(char ch){ return ch=='0'?0:ch=='1'?1:ch=='?'?2:-1; }
static int widx(const char*w,int L){ int z=0; for(int k=L-1;k>=0;k--){ int s=sym(w[k]); if(s<0) return -1; z=3*z+s; } return z; }
static int dig(int z,int k){ return (z/P3[k])%3; } /* k-th symbol, 0-based from the left */
static int nor_s(int a,int b){ if(a==1||b==1) return 0; if(a==0&&b==0) return 1; return 2; }
static int not_s(int a){ return a==2?2:1-a; }
static double av[MAXW], hv[MAXW];
static void setpoint(double u,double v){ int nz=P3[m]; for(int z=0;z<nz;z++){ av[z]=(A[0][z]+A[1][z]*u+A[2][z]*v+A[3][z]*u*v)/D; hv[z]=(Hh[0][z]+Hh[1][z]*u+Hh[2][z]*v+Hh[3][z]*u*v)/D; } }
/* phi for edge y (length m+1) at (eps,dd) */
static double phi(int y,double eps,double dd,double cc){
  double p[8][3]; double pst=0;
  for(int i=1;i<=m;i++){ int L=dig(y,i-1), B=dig(y,i); for(int o=0;o<3;o++) p[i][o]=0;
    p[i][nor_s(L,B)]+=1-eps; p[i][0]+=eps*dd; p[i][not_s(L)]+=eps*(1-dd); pst+=p[i][2]; }
  /* E = sum_z a(z) prod_i p_i(z_i), z_1 least significant: contract from the most significant (z_m) down */
  static double buf[2][MAXW]; int nz=P3[m];
  for(int z=0;z<nz;z++) buf[0][z]=av[z];
  int cur=0, len=nz;
  for(int i=m;i>=1;i--){ int nl=len/3; for(int z=0;z<nl;z++){ double s=0; for(int o=0;o<3;o++) s+=buf[cur][z+o*nl]*p[i][o]; buf[1-cur][z]=s; } cur=1-cur; len=nl; }
  double E=buf[cur][0];
  int suf=y/3;            /* y_1..y_m (drop y_0, the least significant) */
  return E-av[suf]+cc/m*pst; }
static double karp(int nv,int ne,int*fr,int*to,double*w){ /* max mean cycle */
  int n=nv; double *Dk=malloc(sizeof(double)*(n+1)*nv);
  for(int v=0;v<nv;v++) Dk[v]=0;
  for(int k=1;k<=n;k++){ double*Dp=Dk+(k-1)*nv, *Dc=Dk+k*nv; for(int v=0;v<nv;v++) Dc[v]=-INFINITY;
    for(int e=0;e<ne;e++){ double t=Dp[fr[e]]+w[e]; if(t>Dc[to[e]]) Dc[to[e]]=t; } }
  double best=-INFINITY;
  for(int v=0;v<nv;v++){ double Dn=Dk[n*nv+v]; if(Dn==-INFINITY) continue; double mn=INFINITY;
    for(int k=0;k<n;k++){ double Dv=Dk[k*nv+v]; if(Dv==-INFINITY) continue; double t=(Dn-Dv)/(n-k); if(t<mn) mn=t; }
    if(mn>best) best=mn; }
  free(Dk); return best; }
int main(int argc,char**argv){
  P3[0]=1; for(int i=1;i<12;i++) P3[i]=3*P3[i-1];
  FILE*f=fopen(argv[1],"r"); int G=atoi(argv[2]); int mode=argc>3?atoi(argv[3]):0;
  char line[512], a1[64],a2[64],a3[64],a4[64]; int nA=0,nH=0;
  while(fgets(line,sizeof line,f)){
    if(!strncmp(line,"box ",4)){ sscanf(line+4,"%s %s %s %s",a1,a2,a3,a4); e1=rat(a1); e2=rat(a2); d1=rat(a3); d2=rat(a4); }
    else if(!strncmp(line,"param ",6)){ sscanf(line+6,"%s %s %s %s",a1,a2,a3,a4); m=atoi(a1); C=rat(a2); c=rat(a3); D=rat(a4); }
    else if(line[0]=='A'||line[0]=='H'){ sscanf(line+2,"%s %s %s",a1,a2,a3); int iu=a1[0]-'0', iv=a1[1]-'0'; int k=iu+2*iv; /* u^iu v^iv */
      int z=widx(a2,m); double val=strtod(a3,NULL); if(line[0]=='A'){ A[k][z]=val; nA++; } else { Hh[k][z]=val; nH++; } } }
  fclose(f);
  fprintf(stderr,"box eps [%.6g,%.6g] d [%.6g,%.6g] m %d C %g c %.6g D %g  nA %d nH %d\n",e1,e2,d1,d2,m,C,c,D,nA,nH);
  int ny=P3[m+1];
  if(mode==2){ double u=0.3,v=0.7; setpoint(u,v); double eps=e1+(e2-e1)*u, dd=d1+(d2-d1)*v;
    /* diag_pcheck index: y_0 most significant */
    for(int yp=0;yp<ny;yp++){ int y=0; int hasq=0; for(int k=0;k<=m;k++){ int s=(yp/P3[m-k])%3; if(s==2) hasq=1; y+=s*P3[k]; }
      if(!hasq) continue; int suf=y/3, pre=y%P3[m]; printf("%d %.15e\n",yp,phi(y,eps,dd,c)+hv[suf]-hv[pre]); }
    return 0; }
  double best=-1e300; double bu=0,bv=0; int by=-1; double worst0=0; /* max |value| for star-free y */
  for(int gi=0;gi<G;gi++) for(int gj=0;gj<G;gj++){ double u=G>1?(double)gi/(G-1):0.5, v=G>1?(double)gj/(G-1):0.5; setpoint(u,v);
    double eps=e1+(e2-e1)*u, dd=d1+(d2-d1)*v;
    for(int y=0;y<ny;y++){ int suf=y/3, pre=y%P3[m]; double val=phi(y,eps,dd,c)+hv[suf]-hv[pre];
      int hq=0; for(int k=0;k<=m;k++) if(dig(y,k)==2) hq=1;
      if(!hq){ if(fabs(val)>worst0) worst0=fabs(val); continue; }
      if(val>best){ best=val; bu=u; bv=v; by=y; } } }
  char ys[16]; for(int k=0;k<=m;k++){ int s=dig(by,k); ys[k]=s==2?'?':'0'+s; } ys[m+1]=0;
  printf("grid %dx%d: max phi+h(suf)-h(pre) = %.6e at u=%.4f v=%.4f y=%s ; star-free max|val| = %.3e\n",G,G,best,bu,bv,ys,worst0);
  if(mode==1){
    double pts[17][2]; int np=0; for(int i=0;i<4;i++) for(int j=0;j<4;j++){ pts[np][0]=i/3.0; pts[np][1]=j/3.0; np++; } pts[np][0]=0.5; pts[np][1]=0.5; np++;
    int nv=P3[m], nvl=P3[m-1];
    int *fr=malloc(sizeof(int)*ny), *to=malloc(sizeof(int)*ny); double *w=malloc(sizeof(double)*ny);
    for(int y=0;y<ny;y++){ fr[y]=y%P3[m]; to[y]=y/3; }       /* edge y: from y_0..y_{m-1} to y_1..y_m */
    int *frl=malloc(sizeof(int)*nv), *tol=malloc(sizeof(int)*nv); double *wl=malloc(sizeof(double)*nv);
    for(int z=0;z<nv;z++){ frl[z]=z%nvl; tol[z]=z/3; }
    for(int p=0;p<np;p++){ double u=pts[p][0], v=pts[p][1]; setpoint(u,v); double eps=e1+(e2-e1)*u, dd=d1+(d2-d1)*v;
      for(int z=0;z<nv;z++) wl[z]=(dig(z,0)==2)-av[z]; double L=karp(nvl,nv,frl,tol,wl);
      for(int z=0;z<nv;z++) wl[z]=av[z]-C*(dig(z,0)==2); double U=karp(nvl,nv,frl,tol,wl);
      for(int y=0;y<ny;y++) w[y]=phi(y,eps,dd,c); double Ph=karp(nv,ny,fr,to,w);
      /* largest extra gamma with max mean cycle of phi + gamma*(1/m)sum P* <= 0 (bisection, on log scale) */
      double lo=0, hi=1e-2; for(int it=0;it<40;it++){ double g=0.5*(lo+hi); for(int y=0;y<ny;y++) w[y]=phi(y,eps,dd,c+g); double r=karp(nv,ny,fr,to,w); if(r<=1e-15) lo=g; else hi=g; }
      printf("  (u,v)=(%.3f,%.3f) eps=%.6f d=%.6f: maxmean (L) %.3e (U) %.3e phi %.3e ; c=%.4e, extra c allowed ~ %.4e\n",u,v,eps,dd,L,U,Ph,c,lo); fflush(stdout); }
  }
  return 0; }
