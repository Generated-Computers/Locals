/* diag_compare.c: a simulation (not part of any proof) of the open tower (row 0 open, rows computed left to right) against the diagonal PCA from
   all '?', on a cycle of N columns.  Values 0, 1, 2 = '?'.  Prints the '?' fractions p_s (tower) and
   q_s (diagonal PCA) at a few depths.  usage: diag_compare eps d N smax seed                                     */
#include <stdio.h>
#include <stdlib.h>
static unsigned long long S; static inline double U(void){ S^=S<<13; S^=S>>7; S^=S<<17; return (S>>11)*(1.0/9007199254740992.0); }
static inline int nor(int a,int b){ if(a==1||b==1) return 0; if(a==0&&b==0) return 1; return 2; }
static inline int nt(int a){ return a==2?2:1-a; }
int main(int argc,char**argv){ double e=atof(argv[1]), d=atof(argv[2]); int N=atoi(argv[3]), smax=atoi(argv[4]); S=atoll(argv[5])|1;
  char *row=malloc(N), *nrow=malloc(N), *y=malloc(N), *z=malloc(N); unsigned char *kind=malloc(N);
  for(int c=0;c<N;c++){ row[c]=2; y[c]=2; }
  for(int s=1;s<=smax;s++){
    /* tower: kind 0 keep, 1 firm, 2 read (0,0) */
    int c0=-1; for(int c=0;c<N;c++){ double u=U(); kind[c]= u<e*d?1:(u<e?2:0); if(kind[c]==1&&c0<0) c0=c; }
    if(c0<0){ fprintf(stderr,"no firm cell\n"); return 1; }
    for(int k=0;k<N;k++){ int c=(c0+k)%N, l=(c+N-1)%N; int L=nrow[l];
      if(k==0){ nrow[c]=0; continue; }
      nrow[c]= kind[c]==1?0:(kind[c]==2?nt(L):nor(L,row[c])); }
    char*t=row; row=nrow; nrow=t;
    /* diagonal PCA: z_c = R(y_{c-1}, y_c) */
    for(int c=0;c<N;c++){ int L=y[(c+N-1)%N], B=y[c]; double u=U(); z[c]= u<e*d?0:(u<e?nt(L):nor(L,B)); }
    t=y; y=z; z=t;
    if(s%25==0||s<=5){ long po=0,qo=0; for(int c=0;c<N;c++){ po+=row[c]==2; qo+=y[c]==2; }
      printf("s %4d  tower p_s %.6f   diagonal q_s %.6f\n",s,(double)po/N,(double)qo/N); fflush(stdout); } }
  return 0; }
