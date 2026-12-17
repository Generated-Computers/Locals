/* diag_ipm.c: the linear program for a weight function of the diagonal automaton, solved by a primal-dual
   interior-point method (Mehrotra) in floating point.  This is a search only: diag_search.py rounds its output and
   checks it exactly with diag_box.py, and diag_check.py checks the cover independently.

   PCA on {0,1,?}: z_i = R(y_{i-1},y_i); R(L,B) = NOR_K(L,B) w.p. 1-eps, 0 w.p. eps*d, NOT_K(L) w.p. eps*(1-d).
   Variables x: a(z) for words z of length m with a '?', c, h (words of length m), g, g2 (length m-1), with h, g, g2
   equal to 0 on the ?-free words.  Maximize c subject to
     (D) at every point (eps,d) given, for every word y of length m+1:
         sum_z a(z) P(y->z) - a(y_1..y_m) + (c/m) sum_i P(z_i=?) + h(y_1..y_m) - h(y_0..y_{m-1}) <= 0
     (L) -a(z) - g(z_2..z_m) + g(z_1..z_{m-1}) <= -[z_1=?]
     (U)  a(z) + g2(z_2..z_m) - g2(z_1..z_{m-1}) <= C [z_1=?]
     |a(z)| <= B, |c| <= B.
   usage: diag_ipm m B C eps1 d1 [eps2 d2 ...]     (decimal numbers)
   prints "cstar <value> status <iterations or -1>" and lines "a(word) = value".                              */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int m, P3[16];
static int digit(int w,int len,int i){ return (w/P3[len-1-i])%3; }
static int hasq(int w,int len){ for(int i=0;i<len;i++) if(digit(w,len,i)==2) return 1; return 0; }
static void rule(double e,double d,int L,int B,double pr[3]){ pr[0]=pr[1]=pr[2]=0;
  int nor=(L==1||B==1)?0:((L==0&&B==0)?1:2), nt=L==2?2:1-L; pr[nor]+=1-e; pr[0]+=e*d; pr[nt]+=e*(1-d); }

int main(int argc,char**argv){
  if(argc<6||(argc-4)%2){ fprintf(stderr,"usage: diag_ipm m B C eps1 d1 [eps2 d2 ...]\n"); return 1; }
  m=atoi(argv[1]); double Bv=atof(argv[2]), Cv=atof(argv[3]); int npts=(argc-4)/2;
  P3[0]=1; for(int i=1;i<16;i++) P3[i]=3*P3[i-1];
  int nz=P3[m], nv=P3[m-1];
  int *aidx=malloc(sizeof(int)*nz), na=0; for(int z=0;z<nz;z++) aidx[z]=hasq(z,m)?na++:-1;
  /* columns: a (na), c, h on the words of length m with a '?', g and g2 on the words of length m-1 with a '?'.
     On the ?-free words h, g, g2 are 0 (they are constant there, as the ?-free edges form a strongly connected graph
     whose rows read h(suffix) - h(prefix) <= 0), and the rows of ?-free words are dropped, so that the remaining
     system has an interior.                                                                                     */
  int *hidx=malloc(sizeof(int)*nz), nh=0; for(int z=0;z<nz;z++) hidx[z]=hasq(z,m)?nh++:-1;
  int *gidx=malloc(sizeof(int)*nv), ng=0; for(int z=0;z<nv;z++) gidx[z]=hasq(z,m-1)?ng++:-1;
  int oa=0, oc=na, oh=na+1, og=oh+nh, og2=og+ng, n=og2+ng;
  int nD=npts*(P3[m+1]-(1<<(m+1))), M=nD+na+na+2*(na+1);
  double *A=calloc((size_t)M*n,sizeof(double)), *b=calloc(M,sizeof(double));
  #define AA(i,j) A[(size_t)(i)*n+(j)]
  int r=0;
  if(0) fprintf(stderr,"%d\n",M);
  for(int pt=0;pt<npts;pt++){ double e=atof(argv[4+2*pt]), d=atof(argv[5+2*pt]);
    for(int y=0;y<P3[m+1];y++){ double pr[16][3]; if(!hasq(y,m+1)) continue;
      for(int i=1;i<=m;i++) rule(e,d,digit(y,m+1,i-1),digit(y,m+1,i),pr[i]);
      for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; double p=1; for(int i=1;i<=m&&p!=0;i++) p*=pr[i][digit(z,m,i-1)]; AA(r,oa+aidx[z])+=p; }
      int suf=y%P3[m], pre=y/3;
      if(aidx[suf]>=0) AA(r,oa+aidx[suf])-=1;
      double av=0; for(int i=1;i<=m;i++) av+=pr[i][2]; AA(r,oc)+=av/m;
      if(hidx[suf]>=0) AA(r,oh+hidx[suf])+=1; if(hidx[pre]>=0) AA(r,oh+hidx[pre])-=1;
      b[r]=0; r++; } }
  for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; AA(r,oa+aidx[z])-=1; int s=z%P3[m-1], p=z/3; if(gidx[s]>=0) AA(r,og+gidx[s])-=1; if(gidx[p]>=0) AA(r,og+gidx[p])+=1; b[r]=-(digit(z,m,0)==2); r++; }
  for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; AA(r,oa+aidx[z])+=1; int s=z%P3[m-1], p=z/3; if(gidx[s]>=0) AA(r,og2+gidx[s])+=1; if(gidx[p]>=0) AA(r,og2+gidx[p])-=1; b[r]=Cv*(digit(z,m,0)==2); r++; }
  for(int j=0;j<=na;j++){ AA(r,j)=1; b[r]=Bv; r++; AA(r,j)=-1; b[r]=Bv; r++; }
  if(r!=M){ fprintf(stderr,"row count %d != %d\n",r,M); return 1; }
  /* objective: maximize c^T x with c = e_oc.  Primal-dual infeasible-start IPM (Mehrotra). */
  double *x=calloc(n,sizeof(double)), *s=malloc(sizeof(double)*M), *yv=malloc(sizeof(double)*M);
  double *rp=malloc(sizeof(double)*M), *rd=malloc(sizeof(double)*n), *Hm=malloc(sizeof(double)*n*n), *rhs=malloc(sizeof(double)*n);
  double *dx=malloc(sizeof(double)*n), *ds=malloc(sizeof(double)*M), *dy=malloc(sizeof(double)*M), *Dg=malloc(sizeof(double)*M), *rc=malloc(sizeof(double)*M);
  double *dxa=malloc(sizeof(double)*n), *dsa=malloc(sizeof(double)*M), *dya=malloc(sizeof(double)*M);
  for(int i=0;i<M;i++){ s[i]=1; yv[i]=1; }
  int it, status=-1;
  for(it=0;it<200;it++){
    /* residuals: rp = b - A x - s ; rd = cobj - A^T y */
    double nrp=0,nrd=0,mu=0;
    for(int i=0;i<M;i++){ double t=b[i]-s[i]; for(int j=0;j<n;j++) t-=AA(i,j)*x[j]; rp[i]=t; if(fabs(t)>nrp) nrp=fabs(t); mu+=s[i]*yv[i]; }
    mu/=M;
    for(int j=0;j<n;j++){ double t=(j==oc)?1:0; for(int i=0;i<M;i++) t-=AA(i,j)*yv[i]; rd[j]=t; if(fabs(t)>nrd) nrd=fabs(t); }
    double pobj=x[oc], dobj=0; for(int i=0;i<M;i++) dobj+=b[i]*yv[i];
    if(nrp<1e-10&&nrd<1e-10&&mu<1e-12){ status=it; break; }
    /* normal matrix H = A^T D A, D = y/s */
    for(int i=0;i<M;i++) Dg[i]=yv[i]/s[i];
    memset(Hm,0,sizeof(double)*n*n);
    for(int i=0;i<M;i++){ double di=Dg[i]; double *Ai=&AA(i,0);
      for(int j=0;j<n;j++){ double aij=Ai[j]; if(aij==0) continue; double f=di*aij; double *Hj=&Hm[(size_t)j*n]; for(int k=0;k<=j;k++) Hj[k]+=f*Ai[k]; } }
    for(int j=0;j<n;j++) for(int k=0;k<j;k++) Hm[(size_t)k*n+j]=Hm[(size_t)j*n+k];
    double mx=0; for(int j=0;j<n;j++) if(Hm[(size_t)j*n+j]>mx) mx=Hm[(size_t)j*n+j];
    for(int j=0;j<n;j++) Hm[(size_t)j*n+j]+=1e-13*mx+1e-300;
    /* Cholesky in place (lower) */
    int bad=0;
    for(int j=0;j<n;j++){ double t=Hm[(size_t)j*n+j]; for(int k=0;k<j;k++) t-=Hm[(size_t)j*n+k]*Hm[(size_t)j*n+k];
      if(t<=0){ bad=1; t=1e-300; } t=sqrt(t); Hm[(size_t)j*n+j]=t;
      for(int i=j+1;i<n;i++){ double u=Hm[(size_t)i*n+j]; for(int k=0;k<j;k++) u-=Hm[(size_t)i*n+k]*Hm[(size_t)j*n+k]; Hm[(size_t)i*n+j]=u/t; } }
    if(bad){ status=-2; }
    /* solve for a given rc (complementarity residual target): returns dx, dy, ds */
    #define SOLVE(RC,DX,DY,DS) do{ \
      for(int j=0;j<n;j++){ double t=rd[j]; for(int i=0;i<M;i++){ double w=AA(i,j); if(w!=0) t+=w*(Dg[i]*rp[i]-(RC)[i]/s[i]); } rhs[j]=t; } \
      for(int j=0;j<n;j++){ double t=rhs[j]; for(int k=0;k<j;k++) t-=Hm[(size_t)j*n+k]*rhs[k]; rhs[j]=t/Hm[(size_t)j*n+j]; } \
      for(int j=n-1;j>=0;j--){ double t=rhs[j]; for(int k=j+1;k<n;k++) t-=Hm[(size_t)k*n+j]*rhs[k]; rhs[j]=t/Hm[(size_t)j*n+j]; } \
      for(int j=0;j<n;j++) (DX)[j]=rhs[j]; \
      for(int i=0;i<M;i++){ double adx=0; for(int j=0;j<n;j++) adx+=AA(i,j)*(DX)[j]; (DS)[i]=rp[i]-adx; (DY)[i]=((RC)[i]-yv[i]*(DS)[i])/s[i]; } }while(0)
    /* predictor: rc = -S Y e */
    for(int i=0;i<M;i++) rc[i]=-s[i]*yv[i];
    SOLVE(rc,dxa,dya,dsa);
    double ap=1,ad=1; for(int i=0;i<M;i++){ if(dsa[i]<0&&-s[i]/dsa[i]<ap) ap=-s[i]/dsa[i]; if(dya[i]<0&&-yv[i]/dya[i]<ad) ad=-yv[i]/dya[i]; }
    double muaff=0; for(int i=0;i<M;i++) muaff+=(s[i]+ap*dsa[i])*(yv[i]+ad*dya[i]); muaff/=M;
    double sig=pow(muaff/mu,3); if(sig>1) sig=1;
    for(int i=0;i<M;i++) rc[i]=sig*mu-s[i]*yv[i]-dsa[i]*dya[i];
    SOLVE(rc,dx,dy,ds);
    ap=1; ad=1; for(int i=0;i<M;i++){ if(ds[i]<0&&-s[i]/ds[i]<ap) ap=-s[i]/ds[i]; if(dy[i]<0&&-yv[i]/dy[i]<ad) ad=-yv[i]/dy[i]; }
    ap*=0.99; ad*=0.99; if(ap>1) ap=1; if(ad>1) ad=1;
    for(int j=0;j<n;j++) x[j]+=ap*dx[j];
    for(int i=0;i<M;i++){ s[i]+=ap*ds[i]; yv[i]+=ad*dy[i]; }
    if(getenv("IPMDEBUG")) fprintf(stderr,"it %d pobj %.10g dobj %.10g rp %.2e rd %.2e mu %.2e\n",it,pobj,dobj,nrp,nrd,mu);
  }
  /* report the value of c and the largest violation of the rows at x */
  double viol=0; for(int i=0;i<M;i++){ double t=-b[i]; for(int j=0;j<n;j++) t+=AA(i,j)*x[j]; if(t>viol) viol=t; }
  printf("cstar %.15g status %d maxviol %.3g\n",x[oc],status,viol);
  for(int z=0;z<nz;z++) if(aidx[z]>=0){ printf("  a("); for(int i=0;i<m;i++) printf("%c","01?"[digit(z,m,i)]); printf(") = %.15g\n",x[oa+aidx[z]]); }
  return 0; }
