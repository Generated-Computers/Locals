// The ideal tower read along anti-diagonals tau = row + column is a one-sided 1D PCA on sites r >= 1:
//   sigma_tau(r) = sigma_{tau-1}(r) AND xi   (tau even),   sigma_{tau-1}(r) OR xi   (tau odd),
//   xi = sigma_{tau-1}(r-1) w.p. 1-eps, else forced (AND 0 / OR 1) w.p. eps*d, neutral (AND 1 / OR 0) w.p. eps*(1-d).
// Boundary site 0 is held at 1 (copy A) and at 0 (copy B) with common noise; report P(A != B) at sites s
// in the stationary regime, to compare with the open fraction p_s of the tower.
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline unsigned long long R64(){ s^=s<<13; s^=s>>7; s^=s<<17; return s;}
int main(int c,char**v){ double eps=atof(v[1]),d=atof(v[2]); int S=atoi(v[3]); long T=atol(v[4]); int burn=atoi(v[5]);
 unsigned long long tF=(unsigned long long)(eps*d*18446744073709551615.0), tN=(unsigned long long)(eps*18446744073709551615.0);
 unsigned char *A=calloc(S+1,1),*B=calloc(S+1,1); A[0]=1; B[0]=0; double *cnt=calloc(S+1,sizeof(double)); long n=0;
 for(long tau=1;tau<=T;tau++){ int even=(tau%2==0);
   for(int r=S;r>=1;r--){ unsigned long long u=R64(); int xa,xb;
     if(u<tF){ xa=xb= even?0:1; } else if(u<tN){ xa=xb= even?1:0; } else { xa=A[r-1]; xb=B[r-1]; }
     A[r]= even?(A[r]&xa):(A[r]|xa); B[r]= even?(B[r]&xb):(B[r]|xb); }
   if(tau>burn){ n++; for(int r=1;r<=S;r++) cnt[r]+=(A[r]!=B[r]); } }
 for(int r=50;r<=S;r+=50) printf("eps %.2f site %4d P(differ) %.3e\n",eps,r,cnt[r]/n);
}
