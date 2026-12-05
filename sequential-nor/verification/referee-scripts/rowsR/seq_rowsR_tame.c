/* Referee test of Lemma "tame arrays" (Subsection "More rows").
   The operators A and B are linear with nonnegative coefficients, so the lemma holds for
   all nonnegative base numbers iff it holds for unit masses.  For every unit mass (one of
   U^r_e, V^r_e, S^r_e, x^r_0) we build Q_r and hat Q_r (r = 2..RMAX) exactly from
   (eq:rowsR2), (eq:rowsRb), separately the part with the factor R eps/m_0 ("em-part")
   and the part without it ("0-part"), and report the largest ratio to the right side of
   (eq:rowstame) with C = 1, polynomial degree P and exponent eta; and the same for the
   sums of Lemma (c) for w = 1 and w_j = rho^{eta' j}, eta' = eta/2.
   A ratio that grows with J would refute the claim (for these P, eta).
   Usage: seq_rowsR_tame K J kappa r1 [X_{-K} = x0 ? 1 : 0]                              */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define RMAX 5
static int K, J, M, XFIX;
static double kap, r1, rho;
#define IX(i,l) ((size_t)((i)+K-1)*M+((l)+K-1))   /* columns -K+1..J */
typedef struct { double *U[RMAX+1], *V[RMAX+1], *S[RMAX+1]; double x0[RMAX+1]; } Base;
static double *col(void){ return calloc(M+2,sizeof(double)); }
static double *arr(void){ return calloc((size_t)M*M,sizeof(double)); }
#define C_(a,e) ((a)[(e)+K])   /* column arrays indexed from -K */

static void opA(double *out, const double *X, const double *Y, const double *S, double x0, double em, double xk)
{ /* adds A[X,Y,S;x0] to out; xk = value used for X_{-K} */
  double *pre = calloc(M+2,sizeof(double));   /* pre[e+K] = sum_{-K<e'<=e} Y */
  for (int e=-K+1;e<=J;e++) C_(pre,e)=C_(pre,e-1)+C_(Y,e);
  for (int l=-K+1;l<=J;l++){
    double a1=0, F;
    for (int i=-K+1;i<=J;i++){
      int c=i; int mm = (c-1<l)?c-1:l;
      double W = (mm==-K? xk : C_(X,mm)) + (c<=l ? C_(pre,l)-C_(pre,c-1) : 0.0);
      a1 = kap*a1 + W/kap;
      F=0; /* third term */
      out[IX(i,l)] += em*a1 + pow(kap,i+K-1)*(x0+C_(pre,l));
    }
  }
  for (int i=-K+1;i<=J;i++){ double F=0;
    for (int l=-K+1;l<=J;l++){ int ex=i-l-1; if(ex<0)ex=0; F+=pow(kap,ex)*C_(S,l); out[IX(i,l)]+=F; } }
  free(pre);
}
static void opB(double *out, const double *Q, const double *S, double x0)
{
  double *G = arr();
  for (int c=-K+1;c<=J;c++){
    /* P(lam) = sum_{l'<=lam} r1^{lam-l'} (Q(c,l')+S_l'), lam up to c-1 */
    double *P = calloc(M+2,sizeof(double)), *T = calloc(M+2,sizeof(double));
    for (int lam=-K+1; lam<=c-1; lam++) C_(P,lam)=r1*C_(P,lam-1)+Q[IX(c,lam)]+C_(S,lam);
    for (int e=c;e<=J;e++) C_(T,e)=(e>c?C_(T,e-1):0.0)+Q[IX(c,e)];
    for (int l=-K+1;l<=J;l++){
      int lam=(c-1<l)?c-1:l;
      G[IX(c,l)] = pow(r1,lam+K)*x0 + C_(P,lam) + (l>=c?C_(T,l):0.0);
    }
    free(P); free(T);
  }
  for (int l=-K+1;l<=J;l++){ double b=0;
    for (int i=-K+1;i<=J;i++){ b = kap*b + G[IX(i,l)]/kap; out[IX(i,l)] += b; } }
  for (int i=-K+1;i<=J;i++){ double F=0;
    for (int l=-K+1;l<=J;l++){ int ex=i-l-1; if(ex<0)ex=0; F+=pow(kap,ex)*C_(S,l); out[IX(i,l)]+=F; } }
  free(G);
}
static double *Q[RMAX+1], *Qh[RMAX+1];
static void build(const Base *b, double em)
{
  for (int r=2;r<=RMAX;r++){ memset(Q[r],0,sizeof(double)*M*M); memset(Qh[r],0,sizeof(double)*M*M); }
  opA(Q[2],b->U[2],b->U[1],b->S[2],b->x0[2],em, XFIX?b->x0[2]:0.0);
  opA(Qh[2],b->V[2],b->U[1],b->S[2],0.0,em,0.0);
  for (int r=3;r<=RMAX;r++){
    opA(Q[r],b->U[r],b->U[r-1],b->S[r],b->x0[r],em, XFIX?b->x0[r]:0.0); opB(Q[r],Q[r-1],b->S[r],b->x0[r]);
    opA(Qh[r],b->V[r],b->V[r-1],b->S[r],0.0,em,0.0);  opB(Qh[r],Qh[r-1],b->S[r],0.0);
  }
}
static double dist(int e,int i,int l){ int lo=i<l?i:l, hi=i<l?l:i; return e<lo?lo-e:(e>hi?e-hi:0); }
static double Lc(const double *Qa, int kind, double etap)
{ /* the left side of Lemma (c); kind 0: w=1, kind 1: w_j=rho^{etap j} */
  double tot=0;
  double *acc = calloc(M+2,sizeof(double)); /* acc over j of sum_i kap^{j-i-1} inner(i,j) */
  /* inner(i,j) = L1(i) + T(i,j);  Z(j) = sum_{i<=j} kap^{j-i-1} inner(i,j).  O(M^2) directly */
  double *L1 = calloc(M+2,sizeof(double));
  for (int i=-K+1;i<=J;i++){ double p=0; for(int l=-K+1;l<i;l++) p=r1*p+Qa[IX(i,l)]; C_(L1,i)=p; }
  for (int i=-K+1;i<=J;i++){ double T=0, kp=1.0/kap;
    for (int j=i;j<=J;j++){ T+=Qa[IX(i,j)]; if(j>=1) C_(acc,j)+=kp*(C_(L1,i)+T); kp*=kap; } }
  for (int j=1;j<=J;j++){ double w = kind? pow(rho,etap*j):1.0; tot += w*(C_(acc,j)+Qa[IX(j,j)]); }
  free(acc); free(L1); return tot;
}
int main(int argc,char**argv)
{
  if(argc<5){ fprintf(stderr,"usage\n"); return 2; }
  K=atoi(argv[1]); J=atoi(argv[2]); kap=atof(argv[3]); r1=atof(argv[4]); XFIX=argc>5?atoi(argv[5]):0;
  M=J+K; rho=kap>r1?kap:r1;
  for(int r=2;r<=RMAX;r++){ Q[r]=arr(); Qh[r]=arr(); }
  double *Q0s[RMAX+1], *Qh0s[RMAX+1];
  for(int r=2;r<=RMAX;r++){ Q0s[r]=arr(); Qh0s[r]=arr(); }
  Base b; for(int r=0;r<=RMAX;r++){ b.U[r]=col(); b.V[r]=col(); b.S[r]=col(); b.x0[r]=0; }
  /* results: [arraykind 0=Q,1=Qh][r][cls]  cls: 0 em-part, 1 0-part of N^{r-}, 2 S, 3 x0, 4 forbidden (must be 0) */
  static double mx[2][RMAX+1][5], mc[2][RMAX+1][2][4];
  /* list of unit masses: type 0 U^q (q=1..RMAX), 1 V^q (q=2..), 2 S^q (q=2..), 3 x0^q (q=2..) */
  for (int type=0;type<4;type++) for (int q=(type==0?1:2); q<=RMAX; q++){
    int e_lo = (type==3)? 0 : -K+1, e_hi = (type==3)? 0 : J;
    for (int e0=e_lo;e0<=e_hi;e0++){
      if (type!=3 && J>80 && !(e0<=12 || e0>=J-8 || (e0%17)==0)) continue;
      double *tgt = type==0?b.U[q]:type==1?b.V[q]:b.S[q];
      if(type==3) b.x0[q]=1; else C_(tgt,e0)=1;
      build(&b,0.0);
      for(int r=2;r<=RMAX;r++){ memcpy(Q0s[r],Q[r],sizeof(double)*M*M); memcpy(Qh0s[r],Qh[r],sizeof(double)*M*M); }
      build(&b,1.0);
      for (int ak=0;ak<2;ak++) for (int r=2;r<=RMAX;r++){
        double *full = ak?Qh[r]:Q[r], *zero = ak?Qh0s[r]:Q0s[r];
        double eta = pow(0.5,r-1); int P=r;
        int allowed0;   /* may the 0-part be nonzero? */
        int allowed1;   /* may the em-part be nonzero? */
        if (type==0){ allowed1 = q<=r; allowed0 = q<=r; }
        else if (type==1){ allowed1 = ak && q<=r; allowed0 = ak && q<r; }
        else { allowed1 = 0; allowed0 = q<=r; }
        for (int i=-K+1;i<=J;i++) for (int l=-K+1;l<=J;l++){
          double q1 = full[IX(i,l)]-zero[IX(i,l)], q0 = zero[IX(i,l)];
          double poly = pow(1.0+abs(i-l),P), d = (type==3)?0:dist(e0,i,l);
          int mn = i<l?i:l; double bd = pow(rho,eta*(mn+K)), dd = pow(rho,eta*d);
          double v;
          if (!allowed1 && q1>1e-300) { if (q1>mx[ak][r][4]) mx[ak][r][4]=q1; }
          else { v=q1/(poly*dd); if(v>mx[ak][r][0]) mx[ak][r][0]=v; }
          if (!allowed0 && q0>1e-300) { if (q0>mx[ak][r][4]) mx[ak][r][4]=q0; }
          else if (type<=1){ v=q0/(poly*dd*bd); if(v>mx[ak][r][1]) mx[ak][r][1]=v; }
          else if (type==2){ v=q0/(poly*dd); if(v>mx[ak][r][2]) mx[ak][r][2]=v; }
          else { v=q0/(poly*bd); if(v>mx[ak][r][3]) mx[ak][r][3]=v; }
        }
        /* Lemma (c) */
        double *one = arr();
        for (size_t t=0;t<(size_t)M*M;t++) one[t]=full[t]-zero[t];
        int em1 = e0>1?e0:1;
        for (int kind=0;kind<2;kind++){
          double etap=eta/2, w = kind?pow(rho,etap*em1):1.0;
          double L1v=Lc(one,kind,etap), L0v=Lc(zero,kind,etap), v;
          v=L1v/w; if(v>mc[ak][r][kind][0]) mc[ak][r][kind][0]=v;
          if (type<=1){ v=L0v/pow(rho,eta*em1/4); if(v>mc[ak][r][kind][1]) mc[ak][r][kind][1]=v; }
          else if (type==2){ v=L0v/w; if(v>mc[ak][r][kind][2]) mc[ak][r][kind][2]=v; }
          else { v=L0v; if(v>mc[ak][r][kind][3]) mc[ak][r][kind][3]=v; }
        }
        free(one);
      }
      if(type==3) b.x0[q]=0; else C_(tgt,e0)=0;
    }
  }
  printf("K=%d J=%d kappa=%.2f r1=%.2f  (X_{-K}=%s)\n",K,J,kap,r1,XFIX?"x0":"0");
  for (int ak=0;ak<2;ak++) for (int r=2;r<=RMAX;r++){
    printf(" %s_%d tame(P=%d,eta=%.4f): em %.4g  N- %.4g  S %.4g  x0 %.4g  forbidden %.3g |"
           " (c) w=1: em %.4g N- %.4g S %.4g x0 %.4g | w=rho^: em %.4g N- %.4g S %.4g x0 %.4g\n",
      ak?"hatQ":"Q",r,r,pow(0.5,r-1),mx[ak][r][0],mx[ak][r][1],mx[ak][r][2],mx[ak][r][3],mx[ak][r][4],
      mc[ak][r][0][0],mc[ak][r][0][1],mc[ak][r][0][2],mc[ak][r][0][3],
      mc[ak][r][1][0],mc[ak][r][1][1],mc[ak][r][1][2],mc[ak][r][1][3]);
  }
  return 0;
}
