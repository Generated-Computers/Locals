/* diag_ipmp.c: the linear program of Lemma 177(ii), with weights and potentials bilinear in the box parameters
   u=(eps-e1)/(e2-e1), v=(d-d1)/(d2-d1): a(z;u,v)=sum A_ij(z) u^i v^j and h(w;u,v)=sum H_ij(w) u^i v^j over i<=Ke, j<=Kd.
   Maximize c subject to (D) at the points of an np x np grid of the box (for every word y of length m+1 with a ?:
   sum_z a(z)P(y->z) - a(y_1..y_m) + (c/m) sum_i P(z_i=?) + h(y_1..y_m) - h(y_0..y_{m-1}) <= -tau), and (L), (U) at the
   four corners with potentials g, g2 per corner, as in diag_ipm.c.  Primal-dual interior-point method (Mehrotra) with
   the constraint matrix stored sparse and the normal equations formed by BLAS (Accelerate on macOS).
   A search only: its output is rounded and checked exactly by diag_pcheck.c.
   build: cc -O3 -o diag_ipmp diag_ipmp.c -framework Accelerate -lm
   usage: diag_ipmp m B C e1 e2 d1 d2 Ke Kd np
   prints "cstar <c> status <s> maxviol <v>", then lines "A ij word value" and "H ij word value".            */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
static int m, P3[16];
static int digit(int w,int len,int i){ return (w/P3[len-1-i])%3; }
static int hasq(int w,int len){ for(int i=0;i<len;i++) if(digit(w,len,i)==2) return 1; return 0; }
static void rule(double e,double d,int L,int B,double pr[3]){ pr[0]=pr[1]=pr[2]=0;
  int nor=(L==1||B==1)?0:((L==0&&B==0)?1:2), nt=L==2?2:1-L; pr[nor]+=1-e; pr[0]+=e*d; pr[nt]+=e*(1-d); }
/* sparse rows */
static long nnz=0, cap=0; static int *ci; static double *cv; static long *rptr; static int M=0, n;
static double *rowbuf; static int *rowmark, *rowlist, rowlen;
static void radd(int j,double v){ if(v==0) return; if(!rowmark[j]){ rowmark[j]=1; rowlist[rowlen++]=j; rowbuf[j]=0; } rowbuf[j]+=v; }
static void rend(void){ if(nnz+rowlen>cap){ cap=2*(nnz+rowlen)+1000000; ci=realloc(ci,sizeof(int)*cap); cv=realloc(cv,sizeof(double)*cap); }
  for(int k=0;k<rowlen;k++){ int j=rowlist[k]; if(rowbuf[j]!=0){ ci[nnz]=j; cv[nnz]=rowbuf[j]; nnz++; } rowmark[j]=0; } rowlen=0; M++; rptr[M]=nnz; }
static void spmv(const double*x,double*y){ for(int i=0;i<M;i++){ double t=0; for(long k=rptr[i];k<rptr[i+1];k++) t+=cv[k]*x[ci[k]]; y[i]=t; } }
static void spmvT(const double*y,double*x){ memset(x,0,sizeof(double)*n); for(int i=0;i<M;i++){ double yi=y[i]; if(yi==0) continue; for(long k=rptr[i];k<rptr[i+1];k++) x[ci[k]]+=cv[k]*yi; } }
static double *Bs; static int BR=512;
static int nrmfac(const double*Dg,double*Hm){   /* Hm = A^T diag(Dg) A (lower, row-major), then Cholesky */
  for(int i0=0;i0<M;i0+=BR){ int nb=M-i0<BR?M-i0:BR; memset(Bs,0,sizeof(double)*(size_t)nb*n);
    for(int i=0;i<nb;i++){ double sq=sqrt(Dg[i0+i]); for(long k=rptr[i0+i];k<rptr[i0+i+1];k++) Bs[(size_t)i*n+ci[k]]=sq*cv[k]; }
    cblas_dsyrk(CblasRowMajor,CblasLower,CblasTrans,n,nb,1.0,Bs,n,i0==0?0.0:1.0,Hm,n); }
  double mx=0; for(int j=0;j<n;j++) if(Hm[(size_t)j*n+j]>mx) mx=Hm[(size_t)j*n+j];
  for(int j=0;j<n;j++) Hm[(size_t)j*n+j]+=1e-13*mx+1e-300;
  __LAPACK_int nn=n, info=0; char up='U'; dpotrf_(&up,&nn,Hm,&nn,&info); return info; }
static void hsolve(double*Hm,double*r){ __LAPACK_int nn=n, one=1, info=0; char up='U'; dpotrs_(&up,&nn,&one,Hm,&nn,r,&nn,&info); }

int main(int argc,char**argv){
  if(argc<11){ fprintf(stderr,"usage: diag_ipmp m B C e1 e2 d1 d2 Ke Kd np\n"); return 1; }
  m=atoi(argv[1]); double Bv=atof(argv[2]), Cv=atof(argv[3]), e1=atof(argv[4]), e2=atof(argv[5]), d1=atof(argv[6]), d2=atof(argv[7]);
  int Ke=atoi(argv[8]), Kd=atoi(argv[9]), np=atoi(argv[10]);
  double tau=getenv("IPMTAU")?atof(getenv("IPMTAU")):1e-8;   /* slack in (D), so that rounding the weights keeps it */
  P3[0]=1; for(int i=1;i<16;i++) P3[i]=3*P3[i-1];
  int nz=P3[m], nv=P3[m-1];
  int *aidx=malloc(sizeof(int)*nz), na=0; for(int z=0;z<nz;z++) aidx[z]=hasq(z,m)?na++:-1;
  int *gidx=malloc(sizeof(int)*nv), ng=0; for(int z=0;z<nv;z++) gidx[z]=hasq(z,m-1)?ng++:-1;
  int nmono=(Ke+1)*(Kd+1), mi[4], mj[4]; { int k=0; for(int i=0;i<=Ke;i++) for(int j=0;j<=Kd;j++){ mi[k]=i; mj[k]=j; k++; } }
  int oA=0, oc=nmono*na, oH=oc+1, oG=oH+nmono*na, ncor=4; n=oG+ncor*2*ng;
  int ny=0; for(int y=0;y<P3[m+1];y++) if(hasq(y,m+1)) ny++;
  int Mmax=np*np*ny+ncor*2*na+2*(oc+1);
  rptr=malloc(sizeof(long)*(Mmax+1)); rptr[0]=0; rowbuf=calloc(n,sizeof(double)); rowmark=calloc(n,sizeof(int)); rowlist=malloc(sizeof(int)*n); rowlen=0;
  double *b=calloc(Mmax,sizeof(double));
  for(int pu=0;pu<np;pu++) for(int pv=0;pv<np;pv++){
    double u=np>1?(double)pu/(np-1):0.5, v=np>1?(double)pv/(np-1):0.5, e=e1+(e2-e1)*u, d=d1+(d2-d1)*v;
    double mono[4]; for(int k=0;k<nmono;k++) mono[k]=(mi[k]?u:1)*(mj[k]?v:1);
    for(int y=0;y<P3[m+1];y++){ double pr[16][3]; if(!hasq(y,m+1)) continue;
      for(int i=1;i<=m;i++) rule(e,d,digit(y,m+1,i-1),digit(y,m+1,i),pr[i]);
      int suf=y%P3[m], pre=y/3;
      for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; double p=1; for(int i=1;i<=m&&p!=0;i++) p*=pr[i][digit(z,m,i-1)];
        if(p!=0) for(int k=0;k<nmono;k++) radd(oA+k*na+aidx[z],p*mono[k]); }
      for(int k=0;k<nmono;k++){
        if(aidx[suf]>=0){ radd(oA+k*na+aidx[suf],-mono[k]); radd(oH+k*na+aidx[suf],mono[k]); }
        if(aidx[pre]>=0) radd(oH+k*na+aidx[pre],-mono[k]); }
      double av=0; for(int i=1;i<=m;i++) av+=pr[i][2]; radd(oc,av/m);
      b[M]=-tau; rend(); } }
  for(int co=0;co<ncor;co++){ double u=co&1, v=(co>>1)&1; double mono[4]; for(int k=0;k<nmono;k++) mono[k]=(mi[k]?u:1)*(mj[k]?v:1);
    int og=oG+co*2*ng, og2=og+ng;
    for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; for(int k=0;k<nmono;k++) radd(oA+k*na+aidx[z],-mono[k]);
      int s=z%P3[m-1], p=z/3; if(gidx[s]>=0) radd(og+gidx[s],-1); if(gidx[p]>=0) radd(og+gidx[p],1); b[M]=-(digit(z,m,0)==2); rend(); }
    for(int z=0;z<nz;z++){ if(aidx[z]<0) continue; for(int k=0;k<nmono;k++) radd(oA+k*na+aidx[z],mono[k]);
      int s=z%P3[m-1], p=z/3; if(gidx[s]>=0) radd(og2+gidx[s],1); if(gidx[p]>=0) radd(og2+gidx[p],-1); b[M]=Cv*(digit(z,m,0)==2); rend(); } }
  for(int j=0;j<=oc;j++){ radd(j,1); b[M]=Bv; rend(); radd(j,-1); b[M]=Bv; rend(); }
  fprintf(stderr,"n %d M %d nnz %ld\n",n,M,nnz);
  double *x=calloc(n,sizeof(double)), *s=malloc(sizeof(double)*M), *yv=malloc(sizeof(double)*M);
  double *rp=malloc(sizeof(double)*M), *rd=malloc(sizeof(double)*n), *Hm=malloc(sizeof(double)*(size_t)n*n), *rhs=malloc(sizeof(double)*n);
  double *dx=malloc(sizeof(double)*n), *ds=malloc(sizeof(double)*M), *dy=malloc(sizeof(double)*M), *Dg=malloc(sizeof(double)*M), *rc=malloc(sizeof(double)*M);
  Bs=malloc(sizeof(double)*(size_t)BR*n); double *tmpM=malloc(sizeof(double)*M);
  double *dxa=malloc(sizeof(double)*n), *dsa=malloc(sizeof(double)*M), *dya=malloc(sizeof(double)*M);
  /* Mehrotra starting point: x = argmin |Ax-b|, y = least-norm solution of A^T y = e_c, then shifted positive */
  for(int i=0;i<M;i++) Dg[i]=1;
  nrmfac(Dg,Hm);
  spmvT(b,rhs); hsolve(Hm,rhs); memcpy(x,rhs,sizeof(double)*n);
  spmv(x,tmpM); for(int i=0;i<M;i++) s[i]=b[i]-tmpM[i];
  memset(rhs,0,sizeof(double)*n); rhs[oc]=1; hsolve(Hm,rhs); spmv(rhs,yv);
  { double ms=0,my=0; for(int i=0;i<M;i++){ if(-s[i]>ms) ms=-s[i]; if(-yv[i]>my) my=-yv[i]; }
    double dsh=1.5*ms+1e-2, dyh=1.5*my+1e-2; for(int i=0;i<M;i++){ s[i]+=dsh; yv[i]+=dyh; }
    double sy=0,ss=0,yy=0; for(int i=0;i<M;i++){ sy+=s[i]*yv[i]; ss+=s[i]; yy+=yv[i]; }
    for(int i=0;i<M;i++){ s[i]+=0.5*sy/yy; yv[i]+=0.5*sy/ss; } }
  int it, status=-1; double lastp=1e300; int stable=0;
  for(it=0;it<200;it++){
    double nrp=0,nrd=0,mu=0;
    spmv(x,rp); for(int i=0;i<M;i++){ rp[i]=b[i]-s[i]-rp[i]; if(fabs(rp[i])>nrp) nrp=fabs(rp[i]); mu+=s[i]*yv[i]; }
    mu/=M;
    spmvT(yv,rd); for(int j=0;j<n;j++) rd[j]=-rd[j]; rd[oc]+=1;
    for(int j=0;j<n;j++) if(fabs(rd[j])>nrd) nrd=fabs(rd[j]);
    double pobj=x[oc], dobj=0; for(int i=0;i<M;i++) dobj+=b[i]*yv[i];
    if(getenv("IPMDEBUG")) fprintf(stderr,"it %d pobj %.12g dobj %.12g rp %.2e rd %.2e mu %.2e\n",it,pobj,dobj,nrp,nrd,mu);
    if(nrp<1e-9&&mu<1e-13){ if(fabs(pobj-lastp)<1e-12*(1+fabs(pobj))) stable++; else stable=0; if(stable>=2){ status=it; break; } }
    lastp=pobj;
    for(int i=0;i<M;i++) Dg[i]=yv[i]/s[i];
    if(nrmfac(Dg,Hm)) status=-2;
    #define SOLVE(RC,DX,DY,DS) do{ \
      for(int i=0;i<M;i++) tmpM[i]=Dg[i]*rp[i]-(RC)[i]/s[i]; \
      spmvT(tmpM,rhs); for(int j=0;j<n;j++) rhs[j]+=rd[j]; hsolve(Hm,rhs); \
      for(int j=0;j<n;j++) (DX)[j]=rhs[j]; spmv(DX,tmpM); \
      for(int i=0;i<M;i++){ (DS)[i]=rp[i]-tmpM[i]; (DY)[i]=((RC)[i]-yv[i]*(DS)[i])/s[i]; } }while(0)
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
  }
  spmv(x,tmpM); double viol=0; for(int i=0;i<M;i++){ double t=tmpM[i]-b[i]; if(t>viol) viol=t; }
  printf("cstar %.15g status %d maxviol %.3g\n",x[oc],status,viol);
  for(int k=0;k<nmono;k++) for(int z=0;z<nz;z++) if(aidx[z]>=0){ printf("A %d%d ",mi[k],mj[k]); for(int i=0;i<m;i++) printf("%c","01?"[digit(z,m,i)]); printf(" %.17g\n",x[oA+k*na+aidx[z]]); }
  for(int k=0;k<nmono;k++) for(int z=0;z<nz;z++) if(aidx[z]>=0){ printf("H %d%d ",mi[k],mj[k]); for(int i=0;i<m;i++) printf("%c","01?"[digit(z,m,i)]); printf(" %.17g\n",x[oH+k*na+aidx[z]]); }
  return 0; }
