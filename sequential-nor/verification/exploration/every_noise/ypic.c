// ideal tower in the checkerboard picture y = x xor ((r+k)&1): AND cells (r+k even), OR cells (r+k odd)
// Y+ from all-1 bottom, Y- from all-0 bottom, same noise; compare D = Y+ & !Y- with the Kleene (f-rule) open set
#include <stdio.h>
#include <stdlib.h>
static unsigned long long s=88172645463325252ULL;
static inline double U(){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*(1.0/9007199254740992.0);}
int main(int c,char**v){ double eps=atof(v[1]); int W=atoi(v[2]), L=atoi(v[3]); double d=atof(v[4]);
 char *P=malloc(W),*M=malloc(W),*X=malloc(W),*O=malloc(W),*P2=malloc(W),*M2=malloc(W),*X2=malloc(W),*O2=malloc(W);
 for(int k=0;k<W;k++){ P[k]=1; M[k]=0; O[k]=1; X[k]=(U()<0.3); if(k&&X[k-1])X[k]=0; }
 long mism=0;
 for(int r=1;r<=L;r++){
   int pp=1,pm=0,px=0,po=0; // left boundary: treat as known (column -1): choose values consistent
   pp=pm=((r-1)&1)? 1:0; px=0; po=0; // left of column 0 nothing open; y(left)= x xor parity, x(left)=0
   long dm=0,om=0,nd=0;
   for(int k=0;k<W;k++){ int and_=((r+k)&1)==0; int rewired=U()<eps; int beta=U()<d;
     int ip,im,bx,bo; if(rewired){ bx=beta; bo=0; int yin= and_? !beta : beta; ip=im=yin; } else { ip=P[k]; im=M[k]; bx=X[k]; bo=O[k]; }
     int np= and_? (pp&&ip):(pp||ip); int nm= and_? (pm&&im):(pm||im);
     int nx=!(px|bx), no; if(!px&&bx) no=bo; else if(px&&bx) no=po&&bo; else if(!px&&!bx) no=po||bo; else no=po;
     P2[k]=np; M2[k]=nm; X2[k]=nx; O2[k]=no; pp=np; pm=nm; px=nx; po=no;
     int dd=np&&!nm; dm+=dd; om+=no; if(dd!=no) mism++; if(dd && (k==0 || !(P2[k-1]&&!M2[k-1]))) nd++; }
   char*t; t=P;P=P2;P2=t; t=M;M=M2;M2=t; t=X;X=X2;X2=t; t=O;O=O2;O2=t;
   if(r%(L/10)==0) printf("row %5d Dmass %.6f open %.6f Ddomains %ld meanlen %.2f\n",r,(double)dm/W,(double)om/W,nd,nd?(double)dm/nd:0);
 }
 printf("mismatches between D and Kleene open: %ld\n",mism);
}
