/* rt5.c: rt4.c plus the route table of one lie and one cut, and exact windows at both ends
   (Section "Bounded-memory deduction on block bases", subsections "A route game of one lie and one cut",
   "A real bottleneck, and exact windows at both ends", "Certificates").
   Instance, game and potential as in rt4.c: n0 zero gates, blocks 0..T of width m, every gate of block t >= 1 reads a
   uniform position of block t-1 (with probability eps a uniform earlier position instead), output y_n = last position of
   block T; W = exact game value (R3 = W(empty) + 1); Phi = route potential (MODE 4), DROP=1 drop rule; closures to a
   fixpoint: forced answers (FC, default 1), exact top window of TOPK blocks, monotone closure (MONO, default 1).
   Output: R3, Phi(empty), per-probe deficits over the positions reachable when Duplicator answers by argmax Phi (REACH),
   certificate R3 >= (Phi(empty) - d)/(d + 1) + 1 (with UN units per round: (Phi - d)/(d + UN) + 1).
   usage: rt5 n0 m T eps seed
   The route table (Definition "route table" of the paper): SELF=<bits> (default -1 = off, i.e. rt4.c) builds Et[c][i] as
   the greatest fixpoint of the cell rule documented above computeE() below; held truths then use row c, Phi uses row 0.
   Bits: 1 self-cut, 2 OR truth branch, 4 blocked OR option, 8 AND clamp, 16 up, 32 joint, 64 co-input, 128 bottleneck
   closure (BNH=8 blocks), 256 two lies. ETC = swap charge tau (paper: 1). SELF=0 reproduces DROP=1 of rt4.c exactly.
   Windows: TOPK=<K> exact top window, BOTK=<B> exact bottom window (states whose pebbles, the facts 0, 1 and the readers
   of 0 aside, all lie in blocks <= B), TOPSET=1 lets the top window raise Phi (a variant that fails).
   Paper settings: UN=1 KC=0 ETC=1 SELF=511 DROP=1 TOPK=13 BOTK=5 (script runk.sh), e.g.
       UN=1 KC=0 ETC=1 SELF=511 DROP=1 TOPK=13 BOTK=5 EX=1 REX=2 ./rt5 4 12 20 0 1
   Diagnostics: ETRACE="i [c]" follows the table's best move from cell (c truth, i lie) and prints every candidate and the
   exact W along the way; WDUMP="lo hi [1]" exact single-lie values W({i lie}) against E[0][i] by block (1: per node);
   PRX="lo hi" [PRC=c] structure dump; UN=<u> KC=<k> fractional line charges (a variant that fails: chain edge KC/UN rounds).
   rt4.c's modes (DUMPB, DLO, NDBONLY, NDB2, NDB3, ORP, ORD, WGAP, WL, DBGS, PV, PVH, HL, HV, HG, RESTRICT, HPOL, MODE, R,
   R2, AL, JC, FT, NCUT, EX, REX, JIN) work as there. Memory: (n+1)^2 ints for the table (1 MB at n = 500) plus the game. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static double urand(void){ return (rand()+0.5)/((double)RAND_MAX+1.0); }
static int n,n0,m,T,N,*J,*X,*lev;
static int ncl,(*cv)[3],(*cs)[3],*clen,**occ,*nocc;
static long NS;
static void addcl(int len,int v0,int s0,int v1,int s1,int v2,int s2){
  cv[ncl][0]=v0;cs[ncl][0]=s0;cv[ncl][1]=v1;cs[ncl][1]=s1;cv[ncl][2]=v2;cs[ncl][2]=s2;clen[ncl]=len;
  int vs[3]={v0,v1,v2};
  for(int a=0;a<len;a++){int v=vs[a],dup=0; for(int b=0;b<a;b++) if(vs[b]==v) dup=1; if(!dup) occ[v][nocc[v]++]=ncl;}
  ncl++;
}
static long C2(long x){ return x*(x-1)/2; }
static long sidx(int s,const int*v,const int*b){
  if(s==0) return 0;
  if(s==1) return 1+2L*v[0]+b[0];
  return 1+2L*N+4L*(C2(v[1])+v[0])+b[0]+2*b[1];
}
static void sortins(int s,int*v,int*b){
  for(int i=1;i<s;i++){ int x=v[i],y=b[i],j=i-1; while(j>=0&&v[j]>x){v[j+1]=v[j];b[j+1]=b[j];j--;} v[j+1]=x;b[j+1]=y; }
}
static int fals(int s,const int*v,const int*b,int newv){
  for(int q=0;q<nocc[newv];q++){ int c=occ[newv][q];
    int all=1,sat=0;
    for(int a=0;a<clen[c]&&all;a++){ int x=cv[c][a], f=-1;
      for(int t=0;t<s;t++) if(v[t]==x){f=b[t];break;}
      if(f<0) all=0; else if(f==cs[c][a]) sat=1; }
    if(all&&!sat) return 1; }
  return 0;
}
static int fals_all(int s,const int*v,const int*b){ for(int i=0;i<s;i++) if(fals(s,v,b,v[i])) return 1; return 0; }
#define FOR_STATES(...) for(int s=0;s<=2;s++){ long ntup= s==0?1: s==1? N : C2(N); \
    for(long e=0;e<ntup;e++){ int v[3],b[3]; \
      if(s==1) v[0]=e; else if(s==2){ int y=1; while(C2(y+1)<=e) y++; v[1]=y; v[0]=e-C2(y); } \
      for(int bits=0;bits<(1<<s);bits++){ for(int i=0;i<s;i++) b[i]=(bits>>i)&1; __VA_ARGS__ } } }
/* value of probing p:bb from S with table G (0 if falsified, else 1 + min over kept subsets) */
static int UN=1; static unsigned char *Wg=0; /* UN: units per round for Phi and the route tables; the exact W (Wg) counts rounds */
static int cval(unsigned char*G,int s,const int*v,const int*b,int p,int bb){
  int v2[3],b2[3]; for(int i=0;i<s;i++){v2[i]=v[i];b2[i]=b[i];} v2[s]=p;b2[s]=bb;
  if(fals(s+1,v2,b2,p)) return 0;
  sortins(s+1,v2,b2); int mn=255;
  if(s+1<=2) mn=G[sidx(s+1,v2,b2)];
  else for(int d=0;d<3;d++){ int v3[2],b3[2],q=0; for(int i=0;i<3;i++) if(i!=d){v3[q]=v2[i];b3[q]=b2[i];q++;} int x=G[sidx(2,v3,b3)]; if(x<mn) mn=x; }
  { int u= G==Wg? 1 : UN; return mn+u>=255?255:mn+u; }
}
static unsigned char* solveW(void){
  unsigned char*G=malloc(NS); memset(G,255,NS); Wg=G; int changed=1,sw=0;
  while(changed&&sw<500){ changed=0; sw++;
    FOR_STATES( if(fals_all(s,v,b)) continue; long sid=sidx(s,v,b); int best=G[sid];
      for(int p=0;p<=n&&best>0;p++){ int dup=0; for(int i=0;i<s;i++) if(v[i]==p) dup=1; if(dup) continue;
        int worst=0; for(int bb=0;bb<2;bb++){ int c=cval(G,s,v,b,p,bb); if(c>worst) worst=c; if(worst>=best) break; }
        if(worst<best) best=worst; }
      if(best<G[sid]){ G[sid]=best; changed=1; } ) }
  return G;
}
/* unit propagation from the held pebbles; uv value (-1 unforced; first value kept on a clash), ud distance;
   returns 1 if a conflict was met (smallest conflict distance in confd); propagation continues past conflicts */
static signed char *uv; static int *ustk,nus,*uq,*ud,confd,confv,confc;
static int upclose(int s,const int*v,const int*b){
  for(int i=0;i<nus;i++) uv[ustk[i]]=-1; nus=0; int qh=0,qt=0; confd=999;
#define ASG(x,val,dd) { int x_=(x),v_=(val); if(uv[x_]<0){ uv[x_]=v_; ud[x_]=(dd); ustk[nus++]=x_; uq[qt++]=x_; } else if(uv[x_]!=v_){ if((dd)<confd){ confd=(dd); confv=x_; confc=-1; } } }
  for(int i=0;i<s;i++){ if(v[i]==0) continue; ASG(v[i],b[i],0); }
  while(qh<qt){ int y=uq[qh++];
    for(int q=0;q<nocc[y];q++){ int c=occ[y][q]; if(clen[c]==1) continue;
      int sat=0,nun=0,uvar=-1,usg=0;
      for(int a=0;a<clen[c];a++){ int z=cv[c][a]; if(z==0){ if(cs[c][a]==1) sat=1; continue; }
        if(uv[z]<0){ nun++; uvar=z; usg=cs[c][a]; } else if(uv[z]==cs[c][a]) sat=1; }
      if(sat) continue; if(nun==0){ if(ud[y]+1<confd){ confd=ud[y]+1; confv=y; confc=c; } continue; } if(nun==1) ASG(uvar,usg,ud[y]+1); } }
  return confd<999;
}
static int R=1,R2=1,AL=1,KC=0,NCUT=1; enum{INF=250};
static char *ncut; /* forced TRUE by the output claim in one step: a permanent cut (y_n can always be probed) */
static int *Dc;
static inline int tfix(int j){ return j==0 || ncut[j] || (uv[j]>=0 && uv[j]==X[j] && ud[j]<=R); }
static inline int lfix(int j){ return j!=0 && uv[j]>=0 && uv[j]!=X[j] && ud[j]<=R2; }
static void routeD(void){
  Dc[0]=0;
  for(int i=1;i<=n;i++){
    if(tfix(i)){ Dc[i]=0; continue; }
    int a=i-1, bb=J[i], ni= a==bb?1:2; int ins[2]={a,bb}, cost[2]={KC,UN}; if(ni==1) cost[0]=KC;
    if(X[i]==0){ int d=INF, dead=0;            /* claim 1: inputs claimed 0; true-1 inputs must lie (AND) */
      for(int t=0;t<ni;t++){ int j=ins[t];
        if(X[j]==1){ int dj= j==0? 0 : tfix(j)? 0 : Dc[j]; int c= dj+cost[t]; if(c<d) d=c; }
        else if(lfix(j)) dead=1; }
      Dc[i]= dead? 0 : d; }
    else { int d=0, sup=0;                      /* claim 0: some (truly 0) input claimed 1 (OR) */
      for(int t=0;t<ni;t++){ int j=ins[t]; if(j==0) continue;
        if(tfix(j)) continue; (void)sup;
        int c= Dc[j]+cost[t]; if(c>d) d=c; }
      Dc[i]= d; } }
}
static int phicalc(int s,const int*v,const int*b){
  int conf=upclose(s,v,b);
  routeD(); int ph=Dc[n]; if(conf && AL*confd<ph) ph=AL*confd;
  if(uv[n]>=0 && uv[n]==X[n] && AL*ud[n]<ph) ph=AL*ud[n];
  for(int k=0;k<nus;k++){ int i=ustk[k]; if(lfix(i)){ int c= AL*ud[i]+Dc[i]; if(c<ph) ph=c; } }
  return ph>254?254:ph;
}
/* MODE 3: Spoiler can use the constraints of only ONE held pebble while he follows a route (he holds the route pointer
   and that pebble). Phi = min over options c in {none} + held pebbles of: Dc[n], Dc[x] for held lies x, AL*d + Dc[f] for
   lies f fixed by c alone, AL*d where c alone forces y_n or a held lie true; plus JOINT propagation of both held pebbles
   only up to distance JC (conflict, y_n forced true, fixed lies). */
static int MODE=4, JC=1, FT=1;
static int phicalc3(int s,const int*v,const int*b){
  int ph=INF, jl[64], jd[64], njl=0;
  /* direct consequences of the held pebbles TOGETHER: a variable z in a clause with a held pebble such that one or both
     values of z falsify a clause on S + z (what one probe shows; joint propagation beyond one probe may need 4 pebbles) */
  for(int i=0;i<s;i++) for(int q=0;q<nocc[v[i]];q++){ int c=occ[v[i]][q];
    for(int a=0;a<clen[c];a++){ int z=cv[c][a], held=0; for(int t=0;t<s;t++) if(v[t]==z) held=1; if(held) continue;
      int v2[3],b2[3]; for(int t=0;t<s;t++){v2[t]=v[t];b2[t]=b[t];} v2[s]=z;
      b2[s]=0; int f0=fals(s+1,v2,b2,z); b2[s]=1; int f1=fals(s+1,v2,b2,z);
      if(f0&&f1) return 0;
      if(f0!=f1 && JC>=1){ int val= f0?1:0; if(z==n && val==X[n]) return 0; /* y_n forced true: the next probe wins */
        if(z!=0 && val!=X[z] && njl<64){ jl[njl]=z; jd[njl]=1; njl++; } } } }
  for(int opt=-1;opt<s;opt++){ if(opt>=0 && v[opt]==0) continue;
    if(opt<0) upclose(0,v,b); else upclose(1,&v[opt],&b[opt]);
    routeD();
    if(Dc[n]<ph) ph=Dc[n];
    if(uv[n]>=0 && uv[n]==X[n] && AL*ud[n]<ph) ph=AL*ud[n];
    for(int i=0;i<s;i++){ int x=v[i]; if(x==0 || b[i]==X[x]) continue;
      if(uv[x]>=0 && uv[x]==X[x]){ if(AL*ud[x]<ph) ph=AL*ud[x]; } else if(Dc[x]<ph) ph=Dc[x]; }
    for(int k=0;k<nus;k++){ int i=ustk[k]; if(lfix(i)){ int c=AL*ud[i]+Dc[i]; if(c<ph) ph=c; } }
    for(int k=0;k<njl;k++){ int c=AL*jd[k]+Dc[jl[k]]; if(c<ph) ph=c; } }
  return ph>254?254:ph;
}
/* MODE 4: as MODE 3, but a held "cut" pebble c only blocks what 3 pebbles can enforce while Spoiler follows a route
   holding (pointer, c): c itself cannot lie; a child forced true by c alone (one 2-clause step) kills an AND/forced parent
   at once, but at an OR parent Duplicator may still route the lie through it, and then Spoiler must drop c to follow
   (the rest of that route is valued without a cut, Dc0). Two-state recursion Dc1 (c held) / Dc0 (no cut). */
static int *Dc0,*Dc1, DROP=0;
static void routeD0(void){ for(int i=0;i<nus;i++) uv[ustk[i]]=-1; nus=0; routeD(); for(int i=0;i<=n;i++) Dc0[i]=Dc[i]; }
static void routeD1o(int c,int bc){ /* uv/ud must hold the propagation of {c:bc} */
  Dc1[0]=0;
  for(int i=1;i<=n;i++){
    if(i==c){ Dc1[i]= bc==X[c]? 0 : Dc0[i]; continue; }
    int a=i-1, bb=J[i], ni= a==bb?1:2; int ins[2]={a,bb}, cost[2]={KC,UN}; if(ni==1) cost[0]=KC;
    if(X[i]==0){ int d=INF, dead=0;
      for(int t=0;t<ni;t++){ int j=ins[t];
        if(X[j]==1){ int dj;
          if(j==0 || ncut[j]) dj=0; else if(j==c) dj= bc==X[c]? 0 : Dc1[j]; else if(uv[j]>=0 && uv[j]==X[j] && ud[j]<=1) dj=0; else dj=Dc1[j];
          int cc=dj+cost[t]; if(cc<d) d=cc; }
        else if(j!=0 && ((j==c && bc!=X[c]) || (j!=c && uv[j]>=0 && uv[j]!=X[j] && ud[j]<=1))) dead=1; }
      Dc1[i]= dead? 0 : d; }
    else if(DROP){ /* DROP rule: Spoiler holding (v, c) probes one option first; a truthful answer forces him to drop c to follow
        the other option (re-pebbling c fails: Duplicator may then lie at c). Two options: min_f max(A_f, B_other). */
      int A[2],B[2],k=0;
      for(int t=0;t<ni;t++){ int j=ins[t]; if(j==0 || ncut[j]) continue;
        int dj;
        if(j==c) { if(bc==X[c]) continue; dj=Dc1[j]; }
        else if(uv[j]>=0 && uv[j]==X[j] && ud[j]<=1) dj=Dc0[j];
        else dj=Dc1[j];
        A[k]=dj+cost[t]; B[k]=Dc0[j]+cost[t]; if(A[k]>B[k]) A[k]=B[k]; k++; }
      if(k==0) Dc1[i]=0; else if(k==1) Dc1[i]=A[0];
      else { int f0= A[0]>B[1]? A[0]:B[1], f1= A[1]>B[0]? A[1]:B[0]; Dc1[i]= f0<f1? f0:f1; } }
    else { int d=0;
      for(int t=0;t<ni;t++){ int j=ins[t]; if(j==0 || ncut[j]) continue;
        int dj;
        if(j==c) { if(bc==X[c]) continue; dj=Dc1[j]; }
        else if(uv[j]>=0 && uv[j]==X[j] && ud[j]<=1) dj=Dc0[j];   /* route through a cut child: Spoiler must drop c */
        else dj=Dc1[j];
        int cc=dj+cost[t]; if(cc>d) d=cc; }
      Dc1[i]=d; } }
}
/* SELF >= 0: the one-cut route table Et[c][i] (c = 0: no cut; c > 0: the truth at c held), bottom-up, replacing Dc0
   (row 0) and the one-cut depth of a held TRUTH (row c); held lies still use routeD1o. Spoiler holds (lie i, truth c),
   probes one variable, drops one. Bits:
   1  AND self-cut: probe the true-0 input o (its truth is forced), drop c, keep o, follow the true-1 input with cut o;
   2  OR truth branch: after a truthful answer at the probed option f the other option o must lie and is followed with
      f as the cut (the drop rule followed it with no cut);
   4  OR blocked option (forced true by c in one step): it cannot lie while c is held, so probing it forces the truth
      (the drop rule gave it the no-cut value);
   8  AND clamp: Spoiler may drop c (min with the no-cut value).
   Moves off the downward route (the table becomes the greatest fixpoint, Gauss-Seidel sweeps from INF):
   16 UP: a lie at i claimed 1 (X[i] = 0) forces every parent p to 0; if X[p] = 1, p lies and the lie moves up to p
      (keeping c; charge UPC times the edge cost); if X[p] = 0, p's truth is forced and Spoiler may swap the cut to p;
   32 JOINT: c a truth-0 parent of i and i claimed 0 (X[i] = 1): c's other input s is forced to 1; if X[s] = 1 Spoiler
      swaps the cut to s, if X[s] = 0 the lie moves sideways to s (keeping c);
   64 CO-INPUT: c and i inputs of one parent p, X[c] = 0, i claimed 0: p is forced to 1, a lie; the lie moves up to p.
   SELF = 0 reproduces MODE 4 with DROP = 1. ETC: extra charge for a swap. */
static int *Et=0, SELF=-1, ETC=0, UPC=1, BNH=8, *Pst=0, *Pls=0, *Lst=0, *Lls=0; static unsigned char *Bk=0;
#define EE(c,i) Et[(long)(c)*(n+1)+(i)]
#define BK(c,j) Bk[(long)(c)*(n+1)+(j)]
#define MN(a,b) ((a)<(b)?(a):(b))
#define MX(a,b) ((a)>(b)?(a):(b))
static inline int EV(int c,int j){ return (j==0 || ncut[j] || (c>0 && BK(c,j)))? 0 : EE(c,j); }
static inline int ecost(int p,int j){ return (p-1==j)? KC : UN; } /* edge p -> input j */
/* EDBG (ETRACE): every candidate move is printed with the cell it leads to (for a max, the binding branch); the best one is
   kept in Etag/Esc/Esi. Without EDBG the cell value is exactly the old rule (each min over a list is split into candidates). */
static int EDBG=0, Esc=-1, Esi=-1, Ebest=INF; static const char *Etag="";
#define EC(x,tag,c2,i2) do{ int _x=(x); if(_x<val) val=_x; if(EDBG){ printf("      %-9s %4d  -> (%d,%d)\n",(tag),_x,(int)(c2),(int)(i2)); \
    if(_x<Ebest){ Ebest=_x; Etag=(tag); Esc=(c2); Esi=(i2); } } }while(0)
static int eCell(int c,int i){
      if(c==0 ? ncut[i] : i==c) return 0;
      int a=i-1, bb=J[i], ni= a==bb?1:2; int ins[2]={a,bb}, cost[2]={KC,UN}; if(ni==1) cost[0]=KC;
      int val=INF;
      if(X[i]==0){
        for(int t=0;t<ni;t++){ int j=ins[t]; if(X[j]!=1) continue;
          if(j==0 || ncut[j] || (c>0 && BK(c,j))){ EC(cost[t],"AND-blk",-1,j); continue; }
          EC(EE(c,j)+cost[t],"AND",c,j);
          if(SELF&8) EC(EE(0,j)+cost[t],"AND-clmp",0,j);
          if((SELF&1) && ni==2){ int o=ins[1-t]; if(o!=0 && X[o]==0 && o!=c) EC(EV(o,j)+ETC+cost[t],"AND-self",o,j); } }
        if(val>=INF) val=0; }
      else { int st[2];
        for(int t=0;t<ni;t++){ int j=ins[t]; st[t]= (j==0 || ncut[j] || j==c)? 0 : (c>0 && BK(c,j))? 1 : 2; }
        if(ni==1){ int j=ins[0];
          if(st[0]==2){ EC(EE(c,j)+cost[0],"OR1",c,j); EC(EE(0,j)+cost[0],"OR1-0",0,j); }
          else if(st[0]==1){ if(SELF&4) EC(0,"OR1-blk",-1,j); else EC(EV(0,j)+cost[0],"OR1-b0",0,j); }
          else EC(0,"OR1-dead",-1,j); }
        else { int any=0;
          for(int t=0;t<2;t++){ if(st[t]==0) continue; any=1; int f=ins[t], o=ins[1-t];
            int Bv= st[1-t]==0? 0 : cost[1-t]+((SELF&2)? EV(f,o) : EV(0,o));
            int Ac= st[t]==2? (EE(c,f)<=EE(0,f)? c : 0) : 0;
            int Av= st[t]==2? MN(EE(c,f),EE(0,f))+cost[t] : (SELF&4)? -1 : EV(0,f)+cost[t];
            int vt= Av<0? Bv : MX(Av,Bv);
            if(Av<0 || Bv>=Av) EC(vt, st[1-t]==0? "OR-Bdead" : "OR-B", st[1-t]==0? -1 : (SELF&2)? f : 0, o);
            else EC(vt,"OR-A",Ac,f); }
          if(!any) val=0; } }
      if((SELF&16) && X[i]==0) for(int q=Pst[i];q<Pst[i+1];q++){ int p=Pls[q]; if(p==c) continue;
        if(X[p]==1){ if(ncut[p] || (c>0 && BK(c,p))) EC(UPC*ecost(p,i),"UP-blk",-1,p);
          else { EC(UPC*ecost(p,i)+EE(c,p),"UP",c,p); EC(UPC*ecost(p,i)+EE(0,p),"UP-0",0,p); } }
        else if(!ncut[p]) EC(EV(p,i)+ETC,"UP-swap",p,i); }
      if((SELF&32) && c>0 && X[i]==1 && X[c]==0 && (c-1==i || J[c]==i) && c-1!=J[c]){ int s= c-1==i? J[c] : c-1;
        if(s!=0 && !ncut[s]){ if(X[s]==1) EC(EV(s,i)+ETC,"JNT-swap",s,i); else { EC(EV(c,s)+ETC,"JNT-side",c,s); EC(EV(0,s)+ETC,"JNT-side0",0,s); } } }
      if((SELF&64) && c>0 && X[i]==1 && X[c]==0) for(int q=Pst[i];q<Pst[i+1];q++){ int p=Pls[q]; int o= p-1==i? J[p] : p-1;
        if(o!=c || p-1==J[p]) continue;
        if(ncut[p] || BK(c,p)) EC(UPC*ecost(p,i),"COI-blk",-1,p); else { EC(UPC*ecost(p,i)+EE(c,p),"COI",c,p); EC(UPC*ecost(p,i)+EE(0,p),"COI-0",0,p); } }
      if((SELF&256) && c>0 && X[i]==1 && X[c]==0){ /* two-lie companion: a lie s claimed 1 forced by (i, c) (JOINT sibling,
          or CO-INPUT parent) forces truths w (its true-0 inputs, its true-0 parents); Spoiler holds (i, s), probes w, keeps (i, w) */
        int sl[4], ns=0;
        if((c-1==i || J[c]==i) && c-1!=J[c]){ int s= c-1==i? J[c] : c-1; if(s && !ncut[s] && X[s]==0) sl[ns++]=s; }
        for(int q=Pst[i];q<Pst[i+1];q++){ int p=Pls[q]; int o= p-1==i? J[p] : p-1; if(o==c && p-1!=J[p] && !ncut[p] && ns<4) sl[ns++]=p; }
        for(int k=0;k<ns;k++){ int s=sl[k]; for(int q=Lst[s];q<Lst[s+1];q++){ int w=Lls[q]; if(w==i || w==c) continue; EC(EV(w,i)+ETC,"2LIE",w,i); } } }
      if((SELF&128) && val>UN){ /* bottleneck closure: Spoiler holding (i lie, c) probes d; truth -> he keeps (i, d), lie -> (c, d lie)
                                  or (d lie) alone: E[c][i] <= 1 + max(E[d][i], min(E[c][d], E[0][d])), d within BNH levels */
        int lo=lev[i]-BNH, hi=lev[i]+1;
        for(int d=1; d<=n; d++){ if(lev[d]<lo) continue; if(lev[d]>hi) break; if(d==i || d==c || ncut[d]) continue;
          int tv= EV(d,i); if(tv+UN>=val) continue; int l1=EV(c,d), l0=EV(0,d), lv=MN(l1,l0);
          if(tv>=lv) EC(UN+tv,"BNK-T",d,i); else EC(UN+lv,"BNK-L",l1<=l0? c : 0,d); } }
      return val>INF? INF : val;
}
static void computeE(void){
  long NN=(long)(n+1)*(n+1); Et=malloc(sizeof(int)*NN); Bk=calloc(NN,1);
  for(int c=1;c<=n;c++){ int cc=c, bc=X[c]; upclose(1,&cc,&bc); BK(c,c)=1;
    for(int k=0;k<nus;k++){ int z=ustk[k]; if(ud[z]==1 && uv[z]==X[z]) BK(c,z)=1; } }
  { /* Lst/Lls: truths forced in one step by a lie at s (claimed 1 - X[s]) */
    Lst=calloc(n+2,sizeof(int)); int cap=8*(n+1), tot=0; Lls=malloc(sizeof(int)*cap);
    for(int s=0;s<=n;s++){ Lst[s]=tot; if(s==0) continue; int ss=s, bs=1-X[s]; upclose(1,&ss,&bs);
      for(int k=0;k<nus;k++){ int z=ustk[k]; if(z && ud[z]==1 && uv[z]==X[z]){ if(tot>=cap){ cap*=2; Lls=realloc(Lls,sizeof(int)*cap); } Lls[tot++]=z; } } }
    Lst[n+1]=tot; }
  for(int i=0;i<nus;i++) uv[ustk[i]]=-1; nus=0;
  Pst=calloc(n+2,sizeof(int)); for(int p=1;p<=n;p++){ Pst[p-1]++; if(J[p]!=p-1) Pst[J[p]]++; }
  for(int i=0,acc=0;i<=n+1;i++){ int t=Pst[i]; Pst[i]=acc; acc+=t; }
  Pls=malloc(sizeof(int)*(2*n+2)); { int *fill=calloc(n+2,sizeof(int));
    for(int p=1;p<=n;p++){ Pls[Pst[p-1]+fill[p-1]++]=p; if(J[p]!=p-1) Pls[Pst[J[p]]+fill[J[p]]++]=p; } free(fill); }
  if(getenv("UPC")) UPC=atoi(getenv("UPC")); if(getenv("BNH")) BNH=atoi(getenv("BNH"));
  for(long k=0;k<NN;k++) Et[k]=INF; for(int c=0;c<=n;c++) EE(c,0)=0;
  int ch=1, sw=0;
  while(ch && sw<2000){ ch=0; sw++;
    for(int i=1;i<=n;i++) for(int c=0;c<=n;c++){ int v=eCell(c,i); if(v<EE(c,i)){ EE(c,i)=v; ch=1; } }
    if(!(SELF&(16|32|64|128|256))) break; }
  fprintf(stderr,"SELF %d: %d sweeps; E[0][n] %d (old Dc0[n] %d)\n",SELF,sw,EE(0,n),Dc0[n]);
  for(int i=0;i<=n;i++) Dc0[i]=EE(0,i);
}
static void routeD1(int c,int bc){
  if(SELF>=0 && c>0 && bc==X[c]){ memcpy(Dc1,&EE(c,0),sizeof(int)*(n+1)); return; }
  routeD1o(c,bc); }
static int phicalc4(int s,const int*v,const int*b){
  int ph=Dc0[n], jl[64], njl=0;
  for(int i=0;i<s;i++){ if(v[i]==0) continue; if(b[i]!=X[v[i]] && Dc0[v[i]]<ph) ph=Dc0[v[i]]; }
  for(int i=0;i<s;i++) for(int q=0;q<nocc[v[i]];q++){ int c=occ[v[i]][q];
    for(int a=0;a<clen[c];a++){ int z=cv[c][a], held=0; for(int t=0;t<s;t++) if(v[t]==z) held=1; if(held) continue;
      int v2[3],b2[3]; for(int t=0;t<s;t++){v2[t]=v[t];b2[t]=b[t];} v2[s]=z;
      b2[s]=0; int f0=fals(s+1,v2,b2,z); b2[s]=1; int f1=fals(s+1,v2,b2,z);
      if(f0&&f1) return 0;
      if(f0!=f1){ int val= f0?1:0; if(z==n && val==X[n]) return 0; if(z!=0 && val!=X[z] && njl<64) jl[njl++]=z; } } }
  for(int k=0;k<njl;k++) if(AL*UN+Dc0[jl[k]]<ph) ph=AL*UN+Dc0[jl[k]];
  /* free top: y_n's claim needs no pebble (Spoiler probes y_n last), so at y_n and its forced children BOTH held
     pebbles cut; below the first OR node the pointer is held and one cut remains (G = min over the cut kept). */
  int nc=0, cv_[2], cb_[2]; for(int o=0;o<s;o++) if(v[o]){ cv_[nc]=v[o]; cb_[nc]=b[o]; nc++; }
  if(nc>=1 && FT){ static signed char *ct=0, *cl=0; static int *DcA=0,*DcB=0;
    if(!ct){ ct=calloc(n+1,1); cl=calloc(n+1,1); DcA=malloc(sizeof(int)*(n+1)); DcB=malloc(sizeof(int)*(n+1)); }
    int touched[128], nt=0;
    for(int o=0;o<nc;o++){ upclose(1,&cv_[o],&cb_[o]); routeD1(cv_[o],cb_[o]); int*D= o==0?DcA:DcB; for(int i=0;i<=n;i++) D[i]=Dc1[i];
      for(int k=0;k<nus;k++){ int z=ustk[k]; if(ud[z]>1 || nt>=128) continue; if(uv[z]==X[z]) ct[z]=1; else cl[z]=1; touched[nt++]=z; } }
    #define GV(k) (nc==1? DcA[k] : (DcA[k]<DcB[k]? DcA[k] : DcB[k]))
    #define CUT(k) ((k)==0 || ncut[k] || ct[k])
    int F;
    if(X[n]==1){ F=0; int ins[2]={n-1,J[n]}, cost[2]={KC,UN}, ni= n-1==J[n]?1:2;
      for(int t=0;t<ni;t++){ int j=ins[t]; if(CUT(j)) continue; int c=cost[t]+GV(j); if(c>F) F=c; } }
    else { F=INF; int ins[2]={n-1,J[n]}, cost[2]={KC,UN}, ni= n-1==J[n]?1:2, dead=0;
      for(int t=0;t<ni;t++){ int j=ins[t];
        if(X[j]==0){ if(j && cl[j]) dead=1; continue; }
        int fj;
        if(CUT(j)) fj=0;
        else { fj=0; int in2[2]={j-1,J[j]}, c2[2]={KC,UN}, n2= j-1==J[j]?1:2;
          for(int u=0;u<n2;u++){ int k=in2[u]; if(CUT(k)) continue; int c=c2[u]+GV(k); if(c>fj) fj=c; } }
        if(cost[t]+fj<F) F=cost[t]+fj; }
      if(dead) F=0; }
    if(F<ph) ph=F;
    for(int k=0;k<nt;k++){ ct[touched[k]]=0; cl[touched[k]]=0; }
    #undef GV
    #undef CUT
  }
  for(int o=0;o<s;o++){ int c=v[o]; if(c==0) continue;
    upclose(1,&v[o],&b[o]); routeD1(c,b[o]);
    if(Dc1[n]<ph) ph=Dc1[n];
    if(uv[n]>=0 && uv[n]==X[n] && ud[n]<=1 && AL*UN<ph) ph=AL*UN;
    for(int i=0;i<s;i++){ int x=v[i]; if(x==0 || x==c || b[i]==X[x]) continue; if(Dc1[x]<ph) ph=Dc1[x]; }
    for(int k=0;k<nus;k++){ int z=ustk[k]; if(z!=c && uv[z]!=X[z] && ud[z]<=1 && AL*UN+Dc1[z]<ph) ph=AL*UN+Dc1[z]; }
    for(int k=0;k<njl;k++) if(AL*UN+Dc1[jl[k]]<ph) ph=AL*UN+Dc1[jl[k]]; }
  return ph>254?254:ph;
}
/* MODE 5: a two-dimensional route table Dct[c][i] = route depth of a lie at i while Spoiler also holds the truth c
   (c = 0: no cut), with two moves MODE 4 lacks:
   (a) cut swap at an OR node whose input j is forced true by c: Spoiler probes j (truth), drops c, keeps j, and the
       other input must lie: Dct[j][other];
   (b) sideways lies: if i (truly 1) claims 0 and a parent p of i is fixed to its true value 0 (p = c, p forced by the
       output claim (ncut), or p forced by c), the other input s of p must claim 1; if s is truly 0 it lies, and Spoiler
       may refute s instead (keeping c if p = c or p is ncut, swapping c for p if p is forced by c).
   Values are the greatest fixpoint below INF (Gauss-Seidel sweeps; the sideways moves can form cycles). */
static int *Dct, TC=0, SC=0, SWY=1, TRF=1, SWA=1, *pst, *pls;
#define DD(c,i) Dct[(long)(c)*(n+1)+(i)]
static inline int pcut(int j){ return j==0 || ncut[j]; }
static inline int isC(int c,int j){ /* j forced to its true value by holding the truth c (one 2-clause step), or j = c */
  if(c<=0) return 0; if(j==c) return 1;
  if(X[c]==1){ if(j==c-1 || j==J[c]) return 1; if(j<=n && (j==c+1 || J[j]==c)) return 1; }
  return 0;
}
static inline int mx2(int a,int b){ return a>b?a:b; }
static inline int mn2(int a,int b){ return a<b?a:b; }
static int dcell(int c,int i){
  if(pcut(i) || isC(c,i)) return 0;
  int a=i-1, bb=J[i], ni= a==bb?1:2; int ins[2]={a,bb}, cost[2]={KC,1}; if(ni==1) cost[0]=KC;
  int down;
  if(X[i]==0){ down=INF;                         /* claim 1: Spoiler picks a true-1 input, which must lie */
    for(int t=0;t<ni;t++){ int j=ins[t]; if(X[j]!=1) continue;
      int dj= (pcut(j)||isC(c,j))? 0 : DD(c,j); down=mn2(down,dj+cost[t]);
      if(SWA && ni==2){ int o=ins[1-t]; if(o!=0 && X[o]==0 && o!=c) down=mn2(down, DD(o,j)+cost[t]+TC); } } }
  else {                                         /* claim 0: Duplicator picks an input to make 1 */
    int kind[2]; for(int t=0;t<ni;t++){ int j=ins[t]; kind[t]= (pcut(j)||j==c)? 2 : isC(c,j)? 1 : 0; }
    if(ni==1) down= kind[0]==0? DD(c,ins[0])+cost[0] : 0;
    else if(kind[0]==2 && kind[1]==2) down=0;
    else if(kind[0]==2 || kind[1]==2){ int t= kind[0]==2?1:0; down= kind[t]==0? DD(c,ins[t])+cost[t] : 0; }
    else if(kind[0]==1 && kind[1]==1) down= TRF? mn2(DD(ins[0],ins[1])+cost[1], DD(ins[1],ins[0])+cost[0])+TC : 0;
    else if(kind[0]==0 && kind[1]==0){ /* Spoiler probes one input f first: lie -> follow it with c; truth -> the other
                                            must lie, followed with c or with f as the new cut */
      int o0= mx2(DD(c,ins[0])+cost[0], mn2(DD(c,ins[1]), DD(ins[0],ins[1])+TC)+cost[1]);
      int o1= mx2(DD(c,ins[1])+cost[1], mn2(DD(c,ins[0]), DD(ins[1],ins[0])+TC)+cost[0]);
      down= mn2(o0,o1); }
    else { int t= kind[0]==1?0:1; int j=ins[t], f=ins[1-t];
      int sa= mx2(DD(c,f)+cost[1-t], mn2(DD(0,j), DD(f,j)+TC)+cost[t]);   /* probe f first, keep c */
      int sb= TRF? DD(j,f)+cost[1-t]+TC : INF;                             /* probe j first: swap the cut to j */
      down= mn2(sa,sb); } }
  int sv=INF;
  if(SWY && X[i]==1) for(int q=pst[i];q<pst[i+1];q++){ int p=pls[q]; if(p==n || X[p]!=0) continue;
    if(!(pcut(p) || isC(c,p))) continue;
    int pa=p-1, pb=J[p]; if(pa==pb){ sv=mn2(sv,SC); continue; }
    int s= pa==i? pb : pa, ce= pa==i? 1 : KC; if(s==0 || X[s]!=0) continue;
    int vv;
    if(p==c) vv=DD(c,s); else if(pcut(p)) vv=DD(c,s)+SC; else vv=DD(p,s)+SC+TC;
    sv=mn2(sv,vv+ce); }
  return mn2(down,sv);
}
static void computeDcut(void){
  pst=calloc(n+2,sizeof(int)); for(int p=1;p<=n;p++){ pst[p-1]++; if(J[p]!=p-1) pst[J[p]]++; }
  for(int i=0,acc=0;i<=n+1;i++){ int t=pst[i]; pst[i]=acc; acc+=t; }
  pls=malloc(sizeof(int)*(2*n+2)); int *fill=calloc(n+2,sizeof(int));
  for(int p=1;p<=n;p++){ pls[pst[p-1]+fill[p-1]++]=p; if(J[p]!=p-1) pls[pst[J[p]]+fill[J[p]]++]=p; }
  Dct=malloc(sizeof(int)*(long)(n+1)*(n+1)); for(long k=0;k<(long)(n+1)*(n+1);k++) Dct[k]=INF;
  int ch=1, sw=0;
  while(ch && sw<1000){ ch=0; sw++;
    for(int i=1;i<=n;i++) for(int c=0;c<n;c++){ int x=dcell(c,i); if(x>INF) x=INF; if(x<DD(c,i)){ DD(c,i)=x; ch=1; } } }
  fprintf(stderr,"Dcut: %d sweeps; Dct[0][n] %d (Dc0[n] %d)\n",sw,DD(0,n),Dc0[n]);
}
static int phicalc5(int s,const int*v,const int*b){
  int ph=phicalc4(s,v,b);
  if(DD(0,n)<ph) ph=DD(0,n);
  int ct[2], nct=0;
  for(int i=0;i<s;i++){ int x=v[i]; if(x==0) continue;
    if(b[i]==X[x]){ if(x<n){ if(DD(x,n)<ph) ph=DD(x,n); ct[nct++]=x; } }
    else { if(DD(0,x)<ph) ph=DD(0,x);
      for(int k=0;k<s;k++){ int y=v[k]; if(y==0 || y==x || b[k]!=X[y] || y>=n) continue; if(DD(y,x)<ph) ph=DD(y,x); } } }
  if(nct==2 && FT){ /* free top with the D tables: at y_n and its forced children both held truths cut; below the first
                       OR node Spoiler keeps the better one (GV = min over the kept cut) */
    #define CUT5(k) (pcut(k) || isC(ct[0],k) || isC(ct[1],k))
    #define GV5(k) mn2(DD(ct[0],k),DD(ct[1],k))
    int ins[2]={n-1,J[n]}, cost[2]={KC,1}, ni= n-1==J[n]?1:2, F;
    if(X[n]==1){ F=0; for(int t=0;t<ni;t++){ int j=ins[t]; if(CUT5(j)) continue; F=mx2(F,cost[t]+GV5(j)); } }
    else { F=INF;
      for(int t=0;t<ni;t++){ int j=ins[t]; if(X[j]==0) continue; int fj=0;
        if(!CUT5(j)){ int in2[2]={j-1,J[j]}, c2[2]={KC,1}, n2= j-1==J[j]?1:2;
          for(int u=0;u<n2;u++){ int k=in2[u]; if(CUT5(k)) continue; fj=mx2(fj,c2[u]+GV5(k)); } }
        F=mn2(F,cost[t]+fj); } }
    if(F<ph) ph=F;
    #undef CUT5
    #undef GV5
  }
  return ph>254?254:ph;
}
static inline int fact(int i){ return i==0 || i==1 || J[i]==0; }
static const char* tl(int x,int b){ return b==X[x]?"T":"L"; }
static void pv(unsigned char*W,int s,int*v,int*b,int depth,int ind){ /* print an exact winning line for Spoiler */
  int vv[2],bb[2]; for(int i=0;i<s;i++){vv[i]=v[i];bb[i]=b[i];} sortins(s,vv,bb); int w=W[sidx(s,vv,bb)];
  for(int p=0;p<=n;p++){ int dup=0; for(int i=0;i<s;i++) if(vv[i]==p) dup=1; if(dup) continue;
    int c0=cval(W,s,vv,bb,p,0), c1=cval(W,s,vv,bb,p,1); if((c0>c1?c0:c1)!=w) continue;
    for(int bp=0;bp<2;bp++){ int c= bp?c1:c0; printf("%*s{",ind,""); for(int i=0;i<s;i++) printf("%s%d%s",i?" ":"",vv[i],tl(vv[i],bb[i]));
      printf("} W %d: probe %d (lev %d, X %d, in %d %d) %s -> ",w,p,lev[p],X[p],p-1,J[p],tl(p,bp));
      if(c==0){ printf("falsified\n"); continue; }
      int v2[3],b2[3]; for(int i=0;i<s;i++){v2[i]=vv[i];b2[i]=bb[i];} v2[s]=p;b2[s]=bp; sortins(s+1,v2,b2);
      int kv[2],kb[2],ks=s+1,best=999;
      if(s+1<=2){ ks=s+1; for(int i=0;i<ks;i++){kv[i]=v2[i];kb[i]=b2[i];} best=W[sidx(ks,kv,kb)]; }
      else for(int d=0;d<3;d++){ int v3[2],b3[2],q=0; for(int i=0;i<3;i++) if(i!=d){v3[q]=v2[i];b3[q]=b2[i];q++;} int x=W[sidx(2,v3,b3)]; if(x<best){ best=x; ks=2; kv[0]=v3[0];kv[1]=v3[1];kb[0]=b3[0];kb[1]=b3[1]; } }
      printf("keep {"); for(int i=0;i<ks;i++) printf("%s%d%s",i?" ":"",kv[i],tl(kv[i],kb[i])); printf("} W %d\n",best);
      if(depth>1 && best<255) pv(W,ks,kv,kb,depth-1,ind+2); }
    return; }
}
/* HONEST TOP (rt4): a world wv exact at every gate at levels >= HL except a fault set F of level-HL gates (output
   flipped), true values below HL, y_n lying. In window states (all non-fact pebbles at levels >= HL) that agree with wv,
   Duplicator must answer window probes by wv; probes below the window stay free. */
static int *wv, HL=-1, nF=0, F[4], HPOL=0; static long *atexit_tviol,*atexit_tchk,*atexit_birth,*atexit_born;
static int evalw(int nf,const int*f){ /* returns 1 if the faults are simple (inputs undisturbed) and y_n lies */
  int lo=n0+HL*m+1, ok=1;
  for(int i=0;i<lo&&i<=n;i++) wv[i]=X[i];
  for(int i=lo;i<=n;i++){ wv[i]=!(wv[i-1]|wv[J[i]]);
    for(int k=0;k<nf;k++) if(f[k]==i){ if(wv[i-1]!=X[i-1] || wv[J[i]]!=X[J[i]]) ok=0;
      /* the fault must be refutable only through inputs below the window: a truly-0 gate claimed 1 whose chain input
         i-1 is in the window must have X[i-1] = 0 (else Spoiler refutes it with i-1 at once) */
      if(getenv("HV") && X[i]==0 && i-1>=lo && X[i-1]==1) ok=0;
      wv[i]=!wv[i]; } }
  return ok && wv[n]!=X[n];
}
int main(int argc,char**argv){
  if(argc<6){ fprintf(stderr,"usage: rt5 n0 m T eps seed\n"); return 1; }
  n0=atoi(argv[1]); m=atoi(argv[2]); T=atoi(argv[3]); double eps=atof(argv[4]); srand(atoi(argv[5]));
  if(getenv("R")) R=atoi(getenv("R")); if(getenv("R2")) R2=atoi(getenv("R2")); if(getenv("AL")) AL=atoi(getenv("AL")); if(getenv("KC")) KC=atoi(getenv("KC")); if(getenv("UN")) UN=atoi(getenv("UN")); if(getenv("MODE")) MODE=atoi(getenv("MODE")); if(getenv("JC")) JC=atoi(getenv("JC")); if(getenv("FT")) FT=atoi(getenv("FT"));
  int EX=getenv("EX")?atoi(getenv("EX")):3;
  n=n0+(T+1)*m;
  J=calloc(n+1,sizeof(int));X=calloc(n+1,sizeof(int));
  for(int i=1;i<=n;i++){ int t=(i-n0-1)/m; int bs;
    if(i<=n0 || t<1 || t>T) bs=0; else bs = n0+(t-1)*m+1+rand()%m;
    J[i]= (urand()<eps)? rand()%i : bs; }
  J[1]=0; if(getenv("JIN")){ int nn; if(scanf("%d",&nn)!=1) return 1; if(nn!=n){ fprintf(stderr,"JIN: n %d, expected %d\n",nn,n); return 1; } for(int i=1;i<=n;i++) if(scanf("%d",&J[i])!=1) return 1; }
  X[0]=1; for(int i=1;i<=n;i++) X[i]=!(X[i-1]|X[J[i]]);
  lev=malloc(sizeof(int)*(n+1)); for(int i=0;i<=n;i++){ lev[i]= i<=n0? -1 : (i-n0-1)/m; if(lev[i]>T) lev[i]=T; }
  int maxcl=3*n+4; cv=malloc(sizeof(*cv)*maxcl);cs=malloc(sizeof(*cs)*maxcl);clen=malloc(sizeof(int)*maxcl);
  nocc=calloc(n+1,sizeof(int)); occ=malloc(sizeof(int*)*(n+1)); int *cnt=calloc(n+1,sizeof(int));
  for(int k=1;k<=n;k++){cnt[k]+=3;cnt[k-1]+=3;cnt[J[k]]+=3;} cnt[0]++; cnt[n]++;
  for(int v=0;v<=n;v++) occ[v]=malloc(sizeof(int)*(cnt[v]+2));
  ncl=0; addcl(1,0,1,0,0,0,0);
  for(int k=1;k<=n;k++){int a=k-1,b=J[k],c=k; addcl(2,c,0,a,0,0,0); if(b!=a){addcl(2,c,0,b,0,0,0);addcl(3,c,1,a,1,b,1);} else addcl(2,c,1,a,1,0,0);}
  addcl(1,n,1-X[n],0,0,0,0);
  N=n+1; NS=1+2L*N+4L*C2(N);
  uv=malloc(n+1); memset(uv,-1,n+1); ustk=malloc(sizeof(int)*(n+2)); uq=malloc(sizeof(int)*(n+2)); ud=malloc(sizeof(int)*(n+2)); nus=0;
  Dc=malloc(sizeof(int)*(n+1)); Dc0=malloc(sizeof(int)*(n+1)); Dc1=malloc(sizeof(int)*(n+1)); ncut=calloc(n+1,1);
  if(getenv("NCUT")) NCUT=atoi(getenv("NCUT")); if(getenv("DROP")) DROP=atoi(getenv("DROP"));
  if(NCUT){ int vn=n, bn=1-X[n]; upclose(1,&vn,&bn); for(int k=0;k<nus;k++){ int z=ustk[k]; if(z!=n && ud[z]==1 && uv[z]==X[z]) ncut[z]=1; } }
  { /* RIG r: a node whose lie alone (with y_0) reaches a unit-propagation conflict within distance r is rigid: it cannot
       carry a lie route, so it is treated as a permanent cut (its refutation is cheap) */
    int RIG=getenv("RIG")?atoi(getenv("RIG")):0, nr=0; long hr[16]={0};
    if(RIG>0) for(int u=1;u<n;u++){ int bu=1-X[u]; if(upclose(1,&u,&bu) && confd<=RIG){ if(!ncut[u]) nr++; ncut[u]=1; hr[confd<15?confd:15]++; } }
    if(RIG>0){ fprintf(stderr,"RIG %d: %d rigid nodes; by conflict distance:",RIG,nr); for(int d=0;d<16;d++) if(hr[d]) fprintf(stderr," %d:%ld",d,hr[d]); fprintf(stderr,"\n"); } }
  routeD0();
  if(getenv("SELF")) SELF=atoi(getenv("SELF")); if(getenv("ETC")) ETC=atoi(getenv("ETC")); if(SELF>=0) computeE();
  if(getenv("PRX")){ int lo,hi; sscanf(getenv("PRX"),"%d %d",&lo,&hi); /* structure dump: node, X, inputs (X), level, Dc0, blocked-by-forcing */
    for(int i=lo;i<=hi&&i<=n;i++){ printf("%d lev %d X %d in %d(X%d) %d(X%d) Dc0 %d%s",i,lev[i],X[i],i-1,X[i-1],J[i],X[J[i]],Dc0[i],ncut[i]?" ncut":"");
      if(getenv("PRC")){ int c=atoi(getenv("PRC")); if(SELF>=0) printf("  E[%d] %d%s",c,EE(c,i),BK(c,i)?" blocked":""); }
      printf("\n"); }
    return 0; }
  if(getenv("TC")) TC=atoi(getenv("TC")); if(getenv("SC")) SC=atoi(getenv("SC")); if(getenv("SWY")) SWY=atoi(getenv("SWY"));
  if(getenv("TRF")) TRF=atoi(getenv("TRF")); if(getenv("SWA")) SWA=atoi(getenv("SWA"));
  if(MODE==5) computeDcut();
  wv=malloc(sizeof(int)*(n+1)); if(getenv("HPOL")) HPOL=atoi(getenv("HPOL"));
  if(getenv("HL")){ HL=atoi(getenv("HL")); int lo=n0+HL*m+1, hi=n0+(HL+1)*m; if(hi>n) hi=n;
    if(getenv("HG")){ nF=sscanf(getenv("HG"),"%d %d %d",&F[0],&F[1],&F[2]); }
    else { int best=-1, ns=0, np2=0, bp=-1;
      for(int x=lo;x<=hi;x++){ int f1[1]={x}; if(evalw(1,f1)){ ns++; if(Dc0[x]>best){ best=Dc0[x]; F[0]=x; nF=1; } } }
      if(nF==0) for(int x=lo;x<=hi;x++) for(int y=x+1;y<=hi;y++){ int f2[2]={x,y}; if(evalw(2,f2)){ np2++; int sc=Dc0[x]<Dc0[y]?Dc0[x]:Dc0[y]; if(sc>bp){ bp=sc; F[0]=x; F[1]=y; nF=2; } } }
      printf("honest top HL %d: %d single faults flip y_n, %d pairs tried-ok; ",HL,ns,np2); }
    if(nF==0 || !evalw(nF,F)){ printf("no simple fault set flips y_n at level %d\n",HL); return 0; }
    printf("faults:"); for(int k=0;k<nF;k++) printf(" %d (X %d, Dc0 %d, lev %d)",F[k],X[F[k]],Dc0[F[k]],lev[F[k]]);
    int nl=0; for(int i=lo;i<=n;i++) if(wv[i]!=X[i]) nl++; printf("; D(n) %d; world lies above: %d\n",Dc0[n],nl);
    { static char buf[16]; snprintf(buf,16,"%d",T-HL+1); setenv("TOPK",buf,1); } }
  if(getenv("ONLYW")) return 0;
  if(getenv("NDBONLY")){ /* closed-form checks at scale (no game solving):
       (1) one-cut route depth: loss D(n) - Dc1[n | cut c truth] by depth of c below the output;
       (2) route-depth defect delta(p) = lev(p) + 1 - Dc0[p] by depth (how many nodes are not full depth);
       (3) upward reach of unit propagation from a single truth c (with y_0, without y_n): highest level forced minus lev(c);
       (4) conflicts of unit propagation from {c truth, y_n claim}: deepest c with a conflict within distance r. */
    int H=T+1; int *wl=calloc(H+1,sizeof(int)), *nl=calloc(H+1,sizeof(int)), *dl=calloc(H+1,sizeof(int)), *ur=calloc(64,sizeof(int)), deepc[16]; long *dh=calloc(8,sizeof(long));
    for(int r=0;r<16;r++) deepc[r]=-1;
    for(int c=1;c<n;c++){ if(fact(c)) continue; int d=T-lev[c]; if(d<0||d>H) continue; int bt=X[c];
      upclose(1,&c,&bt); int top=lev[c]; for(int k=0;k<nus;k++){ int z=ustk[k]; if(z && lev[z]>top) top=lev[z]; } int up=top-lev[c]; ur[up<63?up:63]++;
      routeD1(c,bt); int loss=Dc0[n]-Dc1[n]; if(loss>wl[d]) wl[d]=loss; if(loss>=1) nl[d]++;
      int del=lev[c]+1-Dc0[c]; if(del>dl[d]) dl[d]=del; dh[del<0?0:del>7?7:del]++;
      int vv[2]={c,n}, bb2[2]={bt,1-X[n]}; if(upclose(2,vv,bb2)){ for(int r=confd;r<16;r++) if(d>deepc[r]) deepc[r]=d; } }
    printf("NDBONLY n %d m %d T %d seed %s: D(n) %d\n  one-cut loss by depth (max, #nodes with loss>=1):",n,m,T,argv[5],Dc0[n]);
    for(int d=0;d<=H&&d<=T;d++) if(wl[d]>0) printf(" d%d:%d(%d)",d,wl[d],nl[d]); printf("\n  deepest depth with loss>=1 excluding d<=1: ");
    { int dd=-1; for(int d=2;d<=T;d++) if(wl[d]>=1) dd=d; printf("%d; with loss>=2: ",dd); dd=-1; for(int d=2;d<=T;d++) if(wl[d]>=2) dd=d; printf("%d\n",dd); }
    printf("  defect delta histogram 0..7:"); for(int k=0;k<8;k++) printf(" %ld",dh[k]); printf("\n  upward reach of a single truth's propagation (levels) 0..:");
    { int mx=0; for(int k=0;k<64;k++) if(ur[k]) mx=k; for(int k=0;k<=mx;k++) printf(" %d",ur[k]); }
    printf("\n  deepest c whose truth + output claim propagate to a conflict within distance r=1..15:"); for(int r=1;r<16;r++) printf(" %d",deepc[r]); printf("\n");
    return 0; }
  if(getenv("WGAP")){ /* (W'): non-first two-option OR nodes with option gap >= 2 in the no-cut depth, by level */
    long viol=0, orn=0, firstg2=0; int lv[64], nlv=0;
    for(int i=n0+m+1;i<=n;i++){ if(X[i]!=1) continue; int a=i-1, bb=J[i]; if(a==bb || a==0 || bb==0 || ncut[a] || ncut[bb]) continue; orn++;
      int gap=abs((Dc0[a]+KC)-(Dc0[bb]+1)); int firsti=(i==n0+lev[i]*m+1);
      if(gap>=2){ if(firsti) firstg2++; else { viol++; if(nlv<64) lv[nlv++]=lev[i]; } } }
    printf("WGAP m %d T %d seed %s: two-option OR nodes %ld; gap>=2 at first nodes %ld, at other nodes (W' violations) %ld at levels:",m,T,argv[5],orn,firstg2,viol);
    for(int k=0;k<nlv;k++) printf(" %d",lv[k]); printf("\n"); return 0; }
  if(getenv("ORP")){ /* one-cut route depth with the RE-PEBBLE rule at OR nodes. Spoiler holds (pointer v, cut c) at an OR node
       and probes an option first; if Duplicator answers it truthfully, the other option must lie and Spoiler must hold (v, first)
       to probe it, so he drops c: he follows without the cut (Dc0) or re-pebbles c (+1). OR value =
       min over first-probed option f of max(A_f, min(B_o, 1 + A_o)), A = value with the cut, B = without (Dc0).
       AND nodes and everything else as routeD1. Prints the closed-form loss table for this rule. */
    int *Dp=malloc(sizeof(int)*(n+1)); int H=T+1; long lad[5]={0}; int *wl=calloc(H+1,sizeof(int)), *nl=calloc(H+1,sizeof(int)); int wc=-1, wls=0;
    for(int c=n0+m+1;c<n;c++){ if(fact(c)) continue; int d=T-lev[c]; int bc=X[c]; upclose(1,&c,&bc);
      Dp[0]=0;
      for(int i=1;i<=n;i++){
        if(i==c){ Dp[i]=0; continue; }
        int a=i-1, bb=J[i], ni= a==bb?1:2; int ins[2]={a,bb}, cost[2]={KC,1}; if(ni==1) cost[0]=KC;
        if(X[i]==0){ int dd=INF;
          for(int t=0;t<ni;t++){ int j=ins[t]; if(X[j]!=1) continue; int dj;
            if(j==0 || ncut[j]) dj=0; else if(j==c) dj=0; else if(uv[j]>=0 && uv[j]==X[j] && ud[j]<=1) dj=0; else dj=Dp[j];
            if(dj+cost[t]<dd) dd=dj+cost[t]; }
          Dp[i]=dd; }
        else { int A[2],B[2],k=0;
          for(int t=0;t<ni;t++){ int j=ins[t]; if(j==0 || ncut[j] || j==c) continue;
            int aj= (uv[j]>=0 && uv[j]==X[j] && ud[j]<=1)? Dc0[j] : Dp[j]; A[k]=aj+cost[t]; B[k]=Dc0[j]+cost[t]; if(A[k]>B[k]) A[k]=B[k]; k++; }
          if(k==0) Dp[i]=0; else if(k==1) Dp[i]=A[0];
          else { int rp= getenv("ORD")? 999 : 1; /* ORD: the dropped cut cannot be re-pebbled (Duplicator may then lie at c) */
                 int v0= A[0]; int o0= B[1]<rp+A[1]? B[1] : rp+A[1]; int f0= v0>o0? v0:o0;
                 int v1= A[1]; int o1= B[0]<rp+A[0]? B[0] : rp+A[0]; int f1= v1>o1? v1:o1; Dp[i]= f0<f1? f0:f1; } } }
      int loss=Dc0[n]-Dp[n]; if(d>=0 && d<=H){ if(loss>wl[d]) wl[d]=loss; if(loss>=1) nl[d]++; } if(d>=2 && loss>wls){ wls=loss; wc=c; }
      /* ladder check: every two-option OR node with lam >= 2 (drop rule) should be a level-first node or have gap >= 2 */
      for(int i=lev[c]+1>0? n0+(lev[c]+1)*m+1 : 1; i<=n; i++){ if(X[i]!=1 || i==c) continue; int lam_=Dc0[i]-Dp[i]; if(lam_<2) continue;
        int a=i-1, bb=J[i]; int av=0; if(a!=0 && !ncut[a] && a!=c) av++; if(bb!=a && bb!=0 && !ncut[bb] && bb!=c) av++;
        int firsti= (i==n0+lev[i]*m+1);
        if(av<2){ if(firsti) lad[0]++; else lad[1]++; continue; }
        int gap= abs((Dc0[a]+KC)-(Dc0[bb]+1)); if(firsti) lad[2]++; else if(gap>=2) lad[3]++; else lad[4]++; } }
    printf("ORP n %d m %d T %d seed %s: D(n) %d; one-cut loss with the re-pebble rule by depth (max(#cuts loss>=1)):",n,m,T,argv[5],Dc0[n]);
    for(int d=0;d<=H&&d<=T;d++) if(wl[d]>0) printf(" d%d:%d(%d)",d,wl[d],nl[d]); printf("\n  worst cut at depth >= 2: %d (lev %d) loss %d\n",wc,wc>0?lev[wc]:-1,wls);
    printf("  OR nodes with lam >= 2 above their cut: single-option first %ld, single-option other %ld, two-option first %ld, two-option other with gap>=2 %ld, two-option other gap<=1 (VIOLATION) %ld\n",lad[0],lad[1],lad[2],lad[3],lad[4]);
    return 0; }
  if(getenv("NDB3")){ /* the worst deep cut and its damage, level by level */
    int best=-1, bl=0; for(int c=n0+m+1;c<=n;c++){ if(fact(c)||lev[c]>T-2) continue; int bt=X[c]; upclose(1,&c,&bt); routeD1(c,bt); int l=Dc0[n]-Dc1[n]; if(l>bl){ bl=l; best=c; } }
    if(best<0){ printf("no cut with loss\n"); return 0; }
    int c=best, bt=X[c]; upclose(1,&c,&bt); routeD1(c,bt);
    printf("worst cut %d (lev %d, X %d, J %d, first %d): loss %d; D(n) %d; inputs %d(X%d) %d(X%d)\n",c,lev[c],X[c],J[c],n0+lev[c]*m+1,bl,Dc0[n],c-1,X[c-1],J[c],X[J[c]]);
    int show=getenv("NDB3")?atoi(getenv("NDB3")):12;
    for(int t=lev[c];t<=T && t<=lev[c]+show;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; printf("  lev %d:",t);
      for(int v=lo;v<=hi;v++){ int l=Dc0[v]-Dc1[v]; int d=lev[v]+1-Dc0[v]; printf(" %d%s%s(d%d,J%d)",v,X[v]?"o":"a",l>=2?"S":l==1?"l":"",d,J[v]); } printf("\n"); }
    /* how many nodes per level have lam>=2 all the way up */
    printf("  |S| per level from the cut up:"); for(int t=lev[c];t<=T;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; int k=0; for(int v=lo;v<=hi;v++) if(Dc0[v]-Dc1[v]>=2) k++; printf(" %d",k); } printf("\n");
    return 0; }
  if(getenv("NDB2")){ /* damage sets of one-cut route depth, per cut c and per level above it.
       defect d0 = lev + 1 - Dc0; lam = Dc0 - Dc1 (cut c held true). S = {lam >= 2}, L = {lam >= 1}.
       Checks (levels >= lev(c)+3): plain recursion (OR: Dc1 = max over available options, AND: min over true-1 inputs);
       every S node: AND -> a true-1 input in S; OR -> best option (min defect') in S and the other option is a partner
       (lam + gap >= 2) or excluded. Stats: S survival height, partner-set sizes. */
    int *d0=malloc(sizeof(int)*(n+1)), *lam=malloc(sizeof(int)*(n+1));
    for(int v=0;v<=n;v++) d0[v]=lev[v]+1-Dc0[v];
    long dd[8]={0}; for(int v=n0+1;v<=n;v++){ int x=d0[v]; dd[x<0?0:x>7?7:x]++; }
    int H=64; long surv[65]={0}, ncut_=0, mism[8]={0}, bad[8]={0}, cs[8]={0}, single=0, sAND=0, sOR=0, totS=0, totL=0, totP=0, lvls=0;
    long mxP[16]={0}, mxL[16]={0}, mxS[16]={0}, low[3][6]={{0}}, nx1=0;
    for(int c=n0+m+1;c<=n;c++){ if(fact(c) || lev[c]>T-3) continue; ncut_++; int bt=X[c];
      upclose(1,&c,&bt); routeD1(c,bt); for(int v=0;v<=n;v++) lam[v]=Dc0[v]-Dc1[v];
      { /* Lemma T check (X[c]=1: no damage outside c and its readers) and birth classification (X[c]=0) */
        static long tviol=0, tchk=0, birth[8]={0}, bornS=0; static int init=0; if(!init){ init=1; atexit_tviol=&tviol; atexit_tchk=&tchk; atexit_birth=birth; atexit_born=&bornS; }
        for(int v=1;v<=n;v++){ if(v==c) continue; int rd=(v-1==c)||(J[v]==c); if(X[c]==1){ tchk++; if(!rd && lam[v]!=0) tviol++; }
          else if(rd && X[v]==1 && lam[v]>=2){ bornS++; int a=v-1, b=J[v]; int firstv=(lev[v]>=0 && v==n0+lev[v]*m+1);
            int other= (a==c)? b : a; int dpo= other==a ? d0[a]+(firstv?1:0) : d0[b]; int dpc= (a==c)? d0[c]+(firstv?1:0) : d0[c];
            int excl= other==0 || ncut[other] || a==b; int k= excl? 0 : (firstv && b==c && other==a)? 1 : (dpo-dpc>=3)? 3 : 2; birth[k]++; } } }
      int top=-1, mp=0, ml=0, ms=0;
      for(int t=lev[c];t<=lev[c]+2&&t<=T;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; int k=t-lev[c], ns1=0, ns0=0;
        for(int v=lo;v<=hi;v++) if(v!=c && lam[v]>=2){ if(X[v]) ns1++; else ns0++; }
        low[k][0]+=ns1; low[k][1]+=ns0; if(ns1+ns0) low[k][2]++; if(ns1) low[k][3]++; low[k][4+(X[c]?1:0)]+= (ns1+ns0)?1:0; }
      for(int t=lev[c]+3;t<=T;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; int nS=0,nL=0,nP=0;
        for(int v=lo;v<=hi;v++){
          int a=v-1, b=J[v]; int first=(v==lo);
          /* plain recursion prediction */
          int pred;
          if(ncut[v]) pred=0;
          else if(X[v]==0){ pred=INF; int ins[2]={a,b}, cst[2]={KC,1}, ni=a==b?1:2; for(int k=0;k<ni;k++){ int j=ins[k]; if(X[j]!=1) continue; int dj= (j==0||ncut[j])?0:Dc1[j]; if(dj+cst[k]<pred) pred=dj+cst[k]; } }
          else { pred=0; int ins[2]={a,b}, cst[2]={KC,1}, ni=a==b?1:2; for(int k=0;k<ni;k++){ int j=ins[k]; if(j==0||ncut[j]) continue; if(Dc1[j]+cst[k]>pred) pred=Dc1[j]+cst[k]; } }
          int h=t-lev[c]; if(pred!=Dc1[v]) mism[h<7?h:7]++;
          if(lam[v]>=1) nL++;
          int dl=d0[v]; if(lam[v]<2 && ((lam[v]>=1 && dl>=1) || dl>=2)) nP++;
          if(lam[v]<2) continue; nS++;
          if(X[v]==0){ sAND++; int ok=0; if(X[a]==1 && lam[a]>=2) ok=1; if(X[b]==1 && lam[b]>=2) ok=1; if(!ok) bad[h<7?h:7]++; }
          else { sOR++; int av[2], na=0, dp[2]; if(a!=0 && !ncut[a]){ av[na]=a; dp[na]=d0[a]+(first?1:0); na++; } if(b!=a && b!=0 && !ncut[b]){ av[na]=b; dp[na]=d0[b]; na++; }
            if(na<=1){ single++; continue; }
            int bi= dp[0]<=dp[1]? 0:1, oi=1-bi; int ok= lam[av[bi]]>=2 && lam[av[oi]]+dp[oi]-dp[bi]>=2;
            if(dp[0]==dp[1]) ok= lam[av[0]]>=2 && lam[av[1]]>=2;
            if(!ok) bad[h<7?h:7]++;
            else { int gap=dp[oi]-dp[bi], lo2=lam[av[oi]]; int typ= lo2>=2? 0 : gap>=2? 2 : 1; cs[(av[bi]==b?0:4)+typ]++; } } }
        if(nS) top=t; if(nP>mp) mp=nP; if(nL>ml) ml=nL; if(nS>ms) ms=nS; totS+=nS; totL+=nL; totP+=nP; lvls++; }
      int hs= top<0? 0 : top-lev[c]; for(int k=0;k<=hs&&k<=H;k++) surv[k]++;
      mxP[mp<15?mp:15]++; mxL[ml<15?ml:15]++; mxS[ms<15?ms:15]++; }
    printf("NDB2 n %d m %d T %d seed %s: D(n) %d; defect histogram 0..7 (levels>=0):",n,m,T,argv[5],Dc0[n]); for(int k=0;k<8;k++) printf(" %ld",dd[k]);
    printf("\n  cuts %ld; plain-recursion mismatches by height 3..7+:",ncut_); for(int k=3;k<8;k++) printf(" %ld",mism[k]);
    printf("; lemma violations by height 3..7+:"); for(int k=3;k<8;k++) printf(" %ld",bad[k]);
    printf("\n  S nodes: AND %ld, OR %ld (single-option %ld); OR cases [J best: partner S / lam1+gap1 / gap2 | chain best: same]: %ld %ld %ld | %ld %ld %ld",sAND,sOR,single,cs[0],cs[1],cs[2],cs[4],cs[5],cs[6]);
    printf("\n  cuts whose S reaches height h above the cut, h=3..:"); { int mxh=3; for(int k=3;k<=H;k++) if(surv[k]) mxh=k; for(int k=3;k<=mxh&&k<=H;k++) printf(" %ld",surv[k]); }
    printf("\n  per cut, max over levels of |S|, |L|, |partners not in S| (counts of cuts with max 0..15+):\n    S:"); for(int k=0;k<16;k++) printf(" %ld",mxS[k]);
    printf("\n    L:"); for(int k=0;k<16;k++) printf(" %ld",mxL[k]); printf("\n    P:"); for(int k=0;k<16;k++) printf(" %ld",mxP[k]);
    printf("\n  mean per level: |S| %.4f |L| %.4f |P| %.4f\n",(double)totS/lvls,(double)totL/lvls,(double)totP/lvls);
    for(int c=n0+m+1;c<=n;c++) if(!fact(c) && lev[c]<=T-3 && X[c]) nx1++;
    for(int k=0;k<3;k++) printf("  height %d: S nodes OR %ld AND %ld; cuts with S here %ld (with an OR S node %ld; cut X=0: %ld, X=1: %ld)\n",k,low[k][0],low[k][1],low[k][2],low[k][3],low[k][4],low[k][5]);
    printf("  cuts with X = 1: %ld of %ld\n",nx1,ncut_);
    if(atexit_tviol) printf("  Lemma T: nodes with lam != 0 outside c and its readers, over X[c]=1 cuts: %ld of %ld checked\n",*atexit_tviol,*atexit_tchk);
    if(atexit_born) printf("  births (OR readers of X[c]=0 cuts with lam >= 2): %ld; other option excluded %ld, first node with J = c (boundary gap) %ld, other gap 2 %ld, gap >= 3 %ld\n",*atexit_born,atexit_birth[0],atexit_birth[1],atexit_birth[2],atexit_birth[3]);
    { int spr[8]={0}; for(int t=0;t<=T;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; int mn=99,mx=-99; for(int v=lo;v<=hi;v++){ if(ncut[v]) continue; if(d0[v]<mn) mn=d0[v]; if(d0[v]>mx) mx=d0[v]; } int sp=mx-mn; spr[sp<7?sp:7]++; }
      printf("  defect spread within a level (max - min), levels 0..T, histogram 0..7+:"); for(int k=0;k<8;k++) printf(" %d",spr[k]);
      int fl0=99; printf("; floor min-defect by level rises at levels:"); for(int t=0;t<=T;t++){ int lo=n0+t*m+1, hi=n0+(t+1)*m; if(hi>n) hi=n; int mn=99; for(int v=lo;v<=hi;v++) if(!ncut[v] && d0[v]<mn) mn=d0[v]; if(fl0!=99 && mn!=fl0) printf(" %d(%d->%d)",t,fl0,mn); fl0=mn; } printf("\n"); }
    return 0; }
  if(getenv("RESTRICT") && HL>=0){ /* formula restriction F|w: variables at levels >= HL fixed to the world; satisfied clauses
       dropped, false literals removed. R3(F) >= R3(F|w) (Duplicator answers fixed variables by w). Prints R3(F|w) and exits. */
    unsigned char*W0=solveW(); int r0=W0[0]+1; free(W0);
    int oncl=ncl; int (*ov)[3]=malloc(sizeof(int[3])*oncl), (*os)[3]=malloc(sizeof(int[3])*oncl), *ol=malloc(sizeof(int)*oncl);
    memcpy(ov,cv,sizeof(int[3])*oncl); memcpy(os,cs,sizeof(int[3])*oncl); memcpy(ol,clen,sizeof(int)*oncl);
    ncl=0; for(int v=0;v<=n;v++) nocc[v]=0; int drop=0,shorten=0,empty=0,units=0,ulie=0;
    for(int c=0;c<oncl;c++){ int nv[3]={0,0,0},ns[3]={0,0,0},k=0,sat=0;
      for(int a=0;a<ol[c];a++){ int x=ov[c][a]; if(x!=0 && lev[x]>=HL){ if(wv[x]==os[c][a]) sat=1; } else { nv[k]=x; ns[k]=os[c][a]; k++; } }
      if(sat){ drop++; continue; } if(k==0){ empty++; continue; } if(k<ol[c]){ shorten++; if(k==1){ units++; if(ns[0]!=X[nv[0]]) ulie++; } }
      addcl(k,nv[0],ns[0],nv[1],ns[1],nv[2],ns[2]); }
    unsigned char*W1=solveW();
    printf("  RESTRICT HL %d: R3(F) %d, R3(F|w) %d; clauses dropped %d, shortened %d (new units %d, of them lies %d), emptied %d\n",HL,r0,W1[0]+1,drop,shorten,units,ulie,empty);
    return 0; }
  unsigned char*W=solveW();
  if(getenv("WDUMP")){ /* WDUMP="lo hi [1]": per level, exact W({i lie}) and the table value E[0][i] (min/max over the level);
                          with a third argument 1, one line per node */
    int lo,hi,per=0; sscanf(getenv("WDUMP"),"%d %d %d",&lo,&hi,&per);
    for(int t=lo;t<=hi;t++){ int a=n0+t*m+1, z=n0+(t+1)*m; if(z>n) z=n; int wmn=999,wmx=-1,emn=999,emx=-1;
      for(int i=a;i<=z;i++){ if(fact(i)) continue; int vi=i, bi=1-X[i]; int w=W[sidx(1,&vi,&bi)]; if(w<wmn) wmn=w; if(w>wmx) wmx=w; if(Dc0[i]<emn) emn=Dc0[i]; if(Dc0[i]>emx) emx=Dc0[i];
        if(per) printf("   %d lev %d X %d in %d(X%d) %d(X%d): W(lie) %d E0 %d\n",i,t,X[i],i-1,X[i-1],J[i],X[J[i]],w,Dc0[i]); }
      printf("lev %d: W(lie) %d..%d  E0 %d..%d\n",t,wmn,wmx,emn,emx); }
    return 0; }
  if(getenv("ETRACE") && SELF>=0){ /* ETRACE="i [c]": follow the table's best move from cell (c truth, i lie), printing the exact
                                       W of each state on the way (W -1: the state is falsified at once) */
    int i=0,c=0; sscanf(getenv("ETRACE"),"%d %d",&i,&c);
    for(int step=0; step<80 && i>0; step++){ int w;
      if(c>0){ int v2[2]={c,i}, b2[2]={X[c],1-X[i]}; sortins(2,v2,b2); w= fals_all(2,v2,b2)? -1 : W[sidx(2,v2,b2)]; }
      else { int v1=i, b1=1-X[i]; w= W[sidx(1,&v1,&b1)]; }
      printf("  cell (%dT lev %d | %dL lev %d, X %d, in %d(X%d) %d(X%d)): E %d, exact W %d\n",c,c?lev[c]:-1,i,lev[i],X[i],i-1,X[i-1],J[i],X[J[i]],EE(c,i),w);
      EDBG=1; Ebest=INF; Esc=-1; Esi=-1; Etag="none"; int v=eCell(c,i); EDBG=0;
      printf("    best %s %d (table %d) -> (%d,%d)\n",Etag,v,EE(c,i),Esc,Esi);
      if(Esc<0 || Esi<=0 || EE(c,i)==0) break; c=Esc; i=Esi; }
    return 0; }
  if(getenv("WL")){ /* WL="c v1 v2 ...": exact W of {c truth}, {v lie}, {c truth, v lie} vs the one-cut model depths */
    int vs[64], nv=0; { char *p=getenv("WL"); int x,k; while(nv<64 && sscanf(p,"%d%n",&x,&k)==1){ vs[nv++]=x; p+=k; } }
    int c=vs[0], bc=X[c]; upclose(1,&c,&bc); routeD1(c,bc);
    { int v1[1]={c}, b1[1]={bc}; printf("W(empty) %d, W({%dT}) %d; model Dc0[n] %d, Dc1[n] %d\n",W[0],c,W[sidx(1,v1,b1)],Dc0[n],Dc1[n]); }
    for(int i=1;i<nv;i++){ int v=vs[i], bv=1-X[v]; int v1[1]={v}, b1[1]={bv}; int w1=W[sidx(1,v1,b1)];
      int v2[2]={c,v}, b2[2]={bc,bv}; sortins(2,v2,b2); int w2=W[sidx(2,v2,b2)];
      printf("  v %d (lev %d, X %d): W({vL}) %d, W({cT, vL}) %d; model Dc0[v] %d, Dc1[v] %d\n",v,lev[v],X[v],w1,w2,Dc0[v],Dc1[v]); }
    return 0; }
  if(getenv("DBGS")){ /* DBGS="v0 b0 [v1 b1]": print the propagation closure and the source depths of one state */
    int v[2],b[2],s=sscanf(getenv("DBGS"),"%d %d %d %d",&v[0],&b[0],&v[1],&b[1])/2;
    int c=upclose(s,v,b); printf("state:"); for(int i=0;i<s;i++) printf(" %d%s",v[i],tl(v[i],b[i])); { int vv[2]={v[0],v[1]},bb[2]={b[0],b[1]}; sortins(s,vv,bb); printf("  W %d  conflict %d (dist %d, var %d, clause %d: len %d vars %d %d %d signs %d %d %d)\n",W[sidx(s,vv,bb)],c,c?confd:-1,confv,confc,confc>=0?clen[confc]:0,confc>=0?cv[confc][0]:0,confc>=0?cv[confc][1]:0,confc>=0?cv[confc][2]:0,confc>=0?cs[confc][0]:0,confc>=0?cs[confc][1]:0,confc>=0?cs[confc][2]:0); }
    { routeD(); printf("  Dc[n] %d; closure (var T/L dist Dc lev X, inputs):",Dc[n]);
      for(int z=1;z<=n;z++) if(uv[z]>=0) printf("\n    %d %s d%d Dc %d lev %d X %d in %d(X%d) %d(X%d)",z,uv[z]==X[z]?"T":"L",ud[z],Dc[z],lev[z],X[z],z-1,X[z-1],J[z],X[J[z]]);
      printf("\n  phi %d (mode 2), %d (mode 3), %d (mode 4)\n",phicalc(s,v,b),phicalc3(s,v,b),phicalc4(s,v,b)); }
    { int vv[2]={v[0],v[1]},bb[2]={b[0],b[1]}; sortins(s,vv,bb); int w=W[sidx(s,vv,bb)]; printf("  W-optimal probes:");
      for(int p=0;p<=n;p++){ int dup=0; for(int i=0;i<s;i++) if(vv[i]==p) dup=1; if(dup) continue; int c0=cval(W,s,vv,bb,p,0), c1=cval(W,s,vv,bb,p,1);
        if((c0>c1?c0:c1)==w) printf(" %d(lev %d X %d in %d %d: W %d/%d)",p,lev[p],X[p],p-1,J[p],X[p]?c1:c0,X[p]?c0:c1); } printf("   [truth/lie]\n"); }
    if(getenv("PV")){ int vv[2]={v[0],v[1]},bb[2]={b[0],b[1]}; pv(W,s,vv,bb,atoi(getenv("PV")),2); }
    int z=getenv("DBGZ")?atoi(getenv("DBGZ")):0; while(z>0){ printf("  route from %d: Dc %d X %d in %d(X%d,Dc %d) %d(X%d,Dc %d)\n",z,Dc[z],X[z],z-1,X[z-1],Dc[z-1],J[z],X[J[z]],Dc[J[z]]);
      int a=z-1,bb=J[z]; if(X[z]==0){ z= X[a]==1&&(X[bb]==0||Dc[a]<=Dc[bb]+1)? a : bb; } else { z= Dc[a]>=Dc[bb]+1? a : bb; } if(z==0) break; }
    return 0; }

  unsigned char*phi=malloc(NS); memset(phi,0,NS);
  long hw[40]={0}; int wmin=999,wmax=-999;
  FOR_STATES( if(fals_all(s,v,b)) continue; long sid=sidx(s,v,b); int ph= MODE==5? phicalc5(s,v,b) : MODE==4? phicalc4(s,v,b) : MODE==3? phicalc3(s,v,b) : phicalc(s,v,b); phi[sid]=ph;
    if(W[sid]<255){ int dw=(int)W[sid]-ph; if(dw<wmin) wmin=dw; if(dw>wmax) wmax=dw; hw[dw+20<0?0:dw+20>39?39:dw+20]++; } )
  int FC=getenv("FC")?atoi(getenv("FC")):1, fcs=0, TOPK=getenv("TOPK")?atoi(getenv("TOPK")):0, BOTK=getenv("BOTK")?atoi(getenv("BOTK")):0, tsw=0, MONO=getenv("MONO")?atoi(getenv("MONO")):1, osw=0;
  if(TOPK>0 && getenv("TOPSET") && atoi(getenv("TOPSET"))){ /* TOPSET: window states start at infinity, so the closures below compute
      the game value with Phi paid when play leaves the window (it may RAISE Phi there), instead of min(table, game) */
    long nset=0; FOR_STATES( if(fals_all(s,v,b)) continue; int intop=1; for(int i=0;i<s;i++) if(!fact(v[i]) && lev[v[i]]<T-TOPK+1) intop=0;
      if(intop){ phi[sidx(s,v,b)]=255; nset++; } )
    fprintf(stderr,"TOPSET: %ld window states start at infinity\n",nset); }
  /* closures, repeated until nothing changes:
     FC   forced moves: Phi*(S) <= 1 + min_K Phi*(K) over probes z with a unique non-falsifying answer; 0 if some z falsifies both ways;
     TOPK exact top window: states whose held pebbles (facts of y_0 aside) all lie in the top TOPK levels are valued by the game;
     MONO monotone: Phi(S) <= Phi(S') for S' a subset of S (Spoiler may drop pebbles; W obeys this too). */
  for(int och=1; och && osw<100; ){ och=0; osw++;
    if(FC){ int ch=1; while(ch && fcs<3000){ ch=0; fcs++;
      FOR_STATES( if(fals_all(s,v,b)) continue; long sid=sidx(s,v,b); int cur=phi[sid]; if(cur==0) continue;
        int zs[64], nz=0; zs[nz++]=n; zs[nz++]=0;
        for(int i=0;i<s;i++) for(int q=0;q<nocc[v[i]];q++){ int c=occ[v[i]][q]; for(int a=0;a<clen[c];a++) if(nz<64) zs[nz++]=cv[c][a]; }
        for(int k=0;k<nz&&cur>0;k++){ int z=zs[k], held=0; for(int t=0;t<s;t++) if(v[t]==z) held=1; if(held) continue;
          int c0=cval(phi,s,v,b,z,0), c1=cval(phi,s,v,b,z,1);
          int v2[3],b2[3]; for(int t=0;t<s;t++){v2[t]=v[t];b2[t]=b[t];} v2[s]=z; b2[s]=0; int f0=fals(s+1,v2,b2,z); b2[s]=1; int f1=fals(s+1,v2,b2,z);
          int c= (f0&&f1)? 0 : f0? c1 : f1? c0 : 999; if(c<cur) cur=c; }
        if(cur<phi[sid]){ phi[sid]=cur; ch=1; och=1; } ) } }
    if(TOPK>0 || BOTK>0){ int ch=1; while(ch && tsw<5000){ ch=0; tsw++;
      FOR_STATES( if(fals_all(s,v,b)) continue; int intop=TOPK>0, inbot=BOTK>0; for(int i=0;i<s;i++) if(!fact(v[i])){ if(lev[v[i]]<T-TOPK+1) intop=0; if(lev[v[i]]>BOTK) inbot=0; } if(!intop && !inbot) continue; /* BOTK: exact bottom window */
        long sid=sidx(s,v,b); int best=phi[sid];
        int wc= HL>=0; for(int i=0;i<s;i++) if(!fact(v[i]) && b[i]!=wv[v[i]]) wc=0;
        for(int p=0;p<=n&&best>0;p++){ int dup=0; for(int i=0;i<s;i++) if(v[i]==p) dup=1; if(dup) continue;
          int g; if(HPOL && !fact(p) && lev[p]>=T-TOPK+1){ int v2[3],b2[3]; for(int t=0;t<s;t++){v2[t]=v[t];b2[t]=b[t];} v2[s]=p;
              b2[s]=1-X[p]; int fl=fals(s+1,v2,b2,p); b2[s]=X[p]; int ft=fals(s+1,v2,b2,p);
              int ans= HPOL==1? (fl? X[p] : 1-X[p]) : (ft? 1-X[p] : X[p]); g=cval(phi,s,v,b,p,ans); }
          else if(wc && !fact(p) && lev[p]>=HL) g=cval(phi,s,v,b,p,wv[p]);
          else { int c0=cval(phi,s,v,b,p,0), c1=cval(phi,s,v,b,p,1); g=c0>c1?c0:c1; } if(g<best) best=g; }
        if(best<phi[sid]){ phi[sid]=best; ch=1; och=1; } ) } }
    if(MONO){ FOR_STATES( if(fals_all(s,v,b) || s==0) continue; long sid=sidx(s,v,b); int cur=phi[sid];
        if(s==1){ if(phi[0]<cur) cur=phi[0]; }
        else for(int i=0;i<2;i++){ int x=phi[sidx(1,&v[i],&b[i])]; if(x<cur) cur=x; }
        if(cur<phi[sid]){ phi[sid]=cur; och=1; } ) }
    if(!FC && !TOPK) break; }
  fprintf(stderr,"closures: %d outer rounds, FC %d sweeps, TOPK %d sweeps\n",osw,fcs,tsw);
  if(getenv("DUMPB")){ int lo=n0+(T-TOPK+1)*m+1; if(getenv("DLO")) lo=n0+atoi(getenv("DLO"))*m+1; int *bs=malloc(sizeof(int)*(n+1)); int nlie=0, ntie=0;
    int v[2]={0},b[2]={0};
    for(int i=0;i<=n;i++) bs[i]=X[i];
    printf("DUMPB from empty (from node %d), values truth/lie:",lo);
    for(int p=lo;p<=n;p++){ int c0=cval(phi,0,v,b,p,0), c1=cval(phi,0,v,b,p,1); int ct= X[p]?c1:c0, cl= X[p]?c0:c1;
      bs[p]= ct>cl? X[p] : cl>ct? !X[p] : X[p]; if(ct==cl) ntie++; if(bs[p]!=X[p]) nlie++;
      if((p-lo)%m==0) printf("\n  lev %d:",lev[p]); printf(" %d:%d/%d%s",p,ct,cl,bs[p]!=X[p]?"*":""); }
    int bad=0; for(int k=lo;k<=n;k++){ if(bs[k]!=!(bs[k-1]|bs[J[k]])) { bad++; printf("\n  gate %d violated: b %d, in %d:%d %d:%d (X %d %d %d)",k,bs[k],k-1,bs[k-1],J[k],bs[J[k]],X[k],X[k-1],X[J[k]]); } }
    printf("\n  argmax map: %d lies, %d ties, %d violated gates, y_n %s\n",nlie,ntie,bad,bs[n]!=X[n]?"lies":"TRUE");
    { int nb=0, nall=0, nfree=0, ncost=0, lowc=999; /* (TL2) lie value = 1 + min(Dc0, Phi(empty)) ?  costly truths by level */
      for(int p=1;p<=n;p++){ if(fact(p)) continue; int c0=cval(phi,0,v,b,p,0), c1=cval(phi,0,v,b,p,1); int ct= X[p]?c1:c0, cl= X[p]?c0:c1; nall++;
        int pred=1+(Dc0[p]<phi[0]?Dc0[p]:phi[0]); if(cl!=pred){ nb++; if(nb<=8) printf("  TL2 exception %d (lev %d): lie %d, 1+min(Dc0 %d, Phi %d) = %d\n",p,lev[p],cl,Dc0[p],phi[0],pred); }
        if(ct<=phi[0]){ ncost++; if(lev[p]<lowc) lowc=lev[p]; } else nfree++; }
      printf("  TL2: lie value = 1 + min(Dc0, Phi(empty)) at %d of %d nodes; costly truths %d (lowest level %d), free truths %d\n",nall-nb,nall,ncost,lowc,nfree);
      /* NDB: worst single-truth cost by distance below the output, for this phi and for the closed-form one-cut route depth Dc1[n] */
      int wc[64], wd[64]; for(int k=0;k<64;k++){ wc[k]=-99; wd[k]=-99; }
      for(int p=1;p<n;p++){ if(fact(p)) continue; int k=T-lev[p]; if(k<0||k>63) continue; int bt=X[p];
        int ct=cval(phi,0,v,b,p,bt); int cost=phi[0]+1-ct; if(cost>wc[k]) wc[k]=cost;
        upclose(1,&p,&bt); routeD1(p,bt); int cd=Dc0[n]-Dc1[n]; if(cd>wd[k]) wd[k]=cd; }
      printf("  NDB worst truth cost by distance below the output 0..%d (phi | one-cut route depth):",T); for(int k=0;k<=T&&k<64;k++) printf(" %d|%d",wc[k],wd[k]); printf("\n");
      /* UPC: does unit propagation from {p: truth, y_n: claim} reach a conflict?  compare with the truth's cost */
      long tab[2][2]={{0,0},{0,0}}; int shown=0; long cdist[2][16]={{0}};
      for(int p=1;p<n;p++){ if(fact(p)) continue; int bt=X[p]; int ct=cval(phi,0,v,b,p,bt); int cost=phi[0]+1-ct; int costly= cost>=1;
        int vv[2]={p,n}, bb2[2]={bt,1-X[n]}; int cf=upclose(2,vv,bb2); tab[costly][cf]++; if(cf) cdist[costly][confd<15?confd:15]++;
        if(costly!=cf && shown<10){ shown++; printf("    UPC mismatch: %d (lev %d) cost %d, conflict %d%s\n",p,lev[p],cost,cf,cf?"":""); } }
      { /* SP: one-pebble hypotheses of the reduction lemma. M(p) = max_b cval(empty, p, b). Window p (lev >= T-TOPK+1):
           M(p) >= min(V+1, 1 + Dc0[p] - cTL); bulk p: M(p) >= min(V+1, 1 + D(n) - cNDB). Bound: V >= min(Phi_B(empty) [=Dc0 n],
           1 + min_window Dc0 - cTL, 1 + D(n) - cNDB). */
        int V=phi[0], cTL=-99, cNDB=-99, wmin=999, wl=T-TOPK+1, aTL=-1, aN=-1;
        for(int p=1;p<=n;p++){ if(fact(p)) continue; int c0=cval(phi,0,v,b,p,0), c1=cval(phi,0,v,b,p,1); int M=c0>c1?c0:c1; if(M>V) continue;
          if(lev[p]>=wl){ int c=1+Dc0[p]-M; if(c>cTL){ cTL=c; aTL=p; } } else { int c=1+Dc0[n]-M; if(c>cNDB){ cNDB=c; aN=p; } } }
        for(int p=1;p<=n;p++) if(!fact(p) && lev[p]>=wl){ int c0=cval(phi,0,v,b,p,0), c1=cval(phi,0,v,b,p,1); int M=c0>c1?c0:c1; if(M<=V && Dc0[p]<wmin) wmin=Dc0[p]; }
        int bnd=Dc0[n]; if(cTL>-99 && 1+wmin-cTL<bnd) bnd=1+wmin-cTL; if(cNDB>-99 && 1+Dc0[n]-cNDB<bnd) bnd=1+Dc0[n]-cNDB;
        printf("  SP: V %d, D(n) %d, window from level %d (min route depth over binding window nodes %d); cTL %d (at %d), cNDB %d (at %d); bound min(D(n), 1+%d-cTL, 1+D(n)-cNDB) = %d\n",
          V,Dc0[n],wl,wmin,cTL,aTL,cNDB,aN,wmin,bnd); }
      { /* FUNNEL form of the reduction: F = {p : truth value <= V}. Outside F the truth answer is worth >= V+1. If every p in F has
           lie value >= 1 + min(V, D(p) - cF) then V >= min(Phi_B(empty), 1 + min_F D(p) - cF). */
        int V=phi[0], cF=0, minD=999, lowl=999, nF=0, argD=-1;
        for(int p=1;p<=n;p++){ if(fact(p)) continue; int c0=cval(phi,0,v,b,p,0), c1=cval(phi,0,v,b,p,1); int ct= X[p]?c1:c0, cl= X[p]?c0:c1;
          if(ct>V) continue; nF++; if(lev[p]<lowl) lowl=lev[p];
          if(cl<=V){ int c=1+Dc0[p]-cl; if(c>cF) cF=c; if(Dc0[p]<minD){ minD=Dc0[p]; argD=p; } } }
        int bnd=Dc0[n]; if(minD<999 && 1+minD-cF<bnd) bnd=1+minD-cF;
        printf("  FUNNEL: V %d, D(n) %d; |F| %d, lowest level %d (depth %d); binding funnel nodes: min D %d (node %d), cF %d; bound %d (loss bound %d, true loss %d)\n",
          V,Dc0[n],nF,lowl,T-lowl,minD,argD,cF,bnd,Dc0[n]-bnd,Dc0[n]-V); }
      printf("  UPC: costly&conflict %ld, costly&no-conflict %ld, free&conflict %ld, free&no-conflict %ld; conflict distance (costly):",tab[1][1],tab[1][0],tab[0][1],tab[0][0]);
      for(int d=0;d<16;d++) if(cdist[1][d]) printf(" %d:%ld",d,cdist[1][d]); printf("  (free):"); for(int d=0;d<16;d++) if(cdist[0][d]) printf(" %d:%ld",d,cdist[0][d]); printf("\n"); } }
  { for(int k=0;k<40;k++) hw[k]=0; wmin=999; wmax=-999;
    FOR_STATES( if(fals_all(s,v,b)) continue; long sid=sidx(s,v,b); if(W[sid]<255){ int dw=(int)W[sid]-phi[sid]; if(dw<wmin) wmin=dw; if(dw>wmax) wmax=dw; hw[dw+20<0?0:dw+20>39?39:dw+20]++; } ) }
  printf("n %d m %d T %d eps %s seed %s  TOPK %d (%d sweeps)  FC %d (%d sweeps)  MODE %d JC %d R %d R2 %d AL %d KC %d:  R3 %d  Phi(empty) %d;  W - Phi in [%d, %d]:",n,m,T,argv[4],argv[5],TOPK,tsw,FC,fcs,MODE,JC,R,R2,AL,KC,W[0]+1,phi[0],wmin,wmax);
  for(int k=0;k<40;k++) if(hw[k]) printf(" %d:%ld",k-20,hw[k]); printf("\n");
  if(getenv("PVH")){ int dep=atoi(getenv("PVH")); int s=0, v[3]={0}, b[3]={0};  /* Spoiler's best line against Phi */
    for(int st=0; st<dep; st++){ long sid=sidx(s,v,b); int intop=1; for(int i=0;i<s;i++) if(!fact(v[i]) && lev[v[i]]<HL) intop=0;
      int wc= HL>=0 && intop; for(int i=0;i<s;i++) if(!fact(v[i]) && b[i]!=wv[v[i]]) wc=0;
      int bestg=999,bp=-1,bb=0;
      for(int p=0;p<=n;p++){ int dup=0; for(int i=0;i<s;i++) if(v[i]==p) dup=1; if(dup) continue; int g,ans;
        if(wc && !fact(p) && lev[p]>=HL){ ans=wv[p]; g=cval(phi,s,v,b,p,ans); }
        else { int c0=cval(phi,s,v,b,p,0), c1=cval(phi,s,v,b,p,1); ans= c0>c1?0: c1>c0?1: X[p]; g= ans?c1:c0; }
        if(g<bestg){ bestg=g; bp=p; bb=ans; } }
      printf("  PVH step %d: S={",st); for(int i=0;i<s;i++) printf("%s%d%s(lev %d)",i?" ":"",v[i],tl(v[i],b[i]),lev[v[i]]);
      printf("} phi %d W %d%s; best probe %d (lev %d, X %d, w %d, in %d %d) answered %s: value %d\n",phi[sid],W[sid],wc?" [honest]":"",bp,lev[bp],X[bp],wv[bp],bp-1,J[bp],tl(bp,bb),bestg);
      if(bestg<=0) break;
      int v2[3],b2[3]; for(int i=0;i<s;i++){v2[i]=v[i];b2[i]=b[i];} v2[s]=bp; b2[s]=bb; sortins(s+1,v2,b2);
      if(s+1<=2){ s=s+1; for(int i=0;i<s;i++){v[i]=v2[i];b[i]=b2[i];} }
      else { int bm=999,bd=0; for(int d=0;d<3;d++){ int v3[2],b3[2],q=0; for(int i=0;i<3;i++) if(i!=d){v3[q]=v2[i];b3[q]=b2[i];q++;} int x=phi[sidx(2,v3,b3)]; if(x<bm){bm=x;bd=d;} }
        int q=0; for(int i=0;i<3;i++) if(i!=bd){ v[q]=v2[i]; b[q]=b2[i]; q++; } s=2; }
      /* voluntary drops (MONO): keep the subset of minimal phi */
      if(s==2){ int a0=phi[sidx(1,&v[0],&b[0])], a1=phi[sidx(1,&v[1],&b[1])], f=phi[sidx(2,v,b)];
        if(a0<=f && a0<=a1){ s=1; } else if(a1<=f){ v[0]=v[1]; b[0]=b[1]; s=1; } } } }
  long hd[40]={0}, np=0; int mxd=-99, mxk[8]={-99,-99,-99,-99,-99,-99,-99,-99};
  for(int pass=0;pass<2;pass++){ int nex=0;
    FOR_STATES( if(fals_all(s,v,b)) continue; long sid=sidx(s,v,b); int ph=phi[sid];
      for(int p=0;p<=n;p++){ int dup=0; for(int i=0;i<s;i++) if(v[i]==p) dup=1; if(dup) continue;
        int c0=cval(phi,s,v,b,p,0), c1=cval(phi,s,v,b,p,1); int g=c0>c1?c0:c1; int d=ph-g;
        if(pass==0){ np++; if(d>mxd) mxd=d; if(d>=0) hd[d>39?39:d]++;
          int top=lev[p]; for(int i=0;i<s;i++) if(v[i] && lev[v[i]]>top) top=lev[v[i]]; int K=T-top; if(K>7) K=7; if(K<0) K=0; if(d>mxk[K]) mxk[K]=d; }
        else if(d==mxd && d>0 && nex<EX){ nex++; printf("    def %d: S={",d); for(int i=0;i<s;i++) printf("%s%d%s(lev %d,X %d)",i?" ":"",v[i],tl(v[i],b[i]),lev[v[i]],X[v[i]]);
          printf("} Phi %d W %d; probe %d (lev %d, X %d, inputs %d %d): truth %d lie %d (W: %d %d)\n",ph,W[sid],p,lev[p],X[p],p-1,J[p],c0==c0? (X[p]?c1:c0):0,X[p]?c0:c1,
            X[p]?cval(W,s,v,b,p,1):cval(W,s,v,b,p,0), X[p]?cval(W,s,v,b,p,0):cval(W,s,v,b,p,1)); } } )
    if(pass==0){ printf("  per-probe deficit over %ld (state, probe) pairs, 0..:",np); for(int d=0;d<=mxd&&d<40;d++) printf(" %ld",hd[d]); printf("  (max %d)",mxd);
      if(mxd>=0) printf("  => R3 >= (Phi(empty) - d)/(d + UN) + 1 = %.1f",(phi[0]-mxd)/(double)(mxd+UN)+1); printf("\n");
      printf("    max deficit by distance from the top (T - highest level among held pebbles and probe) 0,1,..,7+:"); for(int k=0;k<8;k++) printf(" %d",mxk[k]); printf("\n");
      if(mxd<=0) break; } }
  { /* REACH: states reachable from the empty state when Duplicator answers every probe with argmax_b cval_Phi (ties:
       truth) and Spoiler plays anything. The potential argument only needs the deficit bound on these states. */
    unsigned char *rv=calloc(NS,1); long *qs=malloc(sizeof(long)*NS); int *qv=malloc(sizeof(int)*NS*3); int qh=0,qt=0;
    long nr=0, hr[40]={0}; int mr=-99, mrk[8]={-99,-99,-99,-99,-99,-99,-99,-99}, nex=0, REX=getenv("REX")?atoi(getenv("REX")):3;
    rv[0]=1; qs[qt]=0; qv[3*qt]=0; qt++;  /* encode state by (s, v0, v1) and bits */
    /* simple queue of explicit states */
    int (*Q)[5]=malloc(sizeof(int[5])*NS); qh=0; qt=0; Q[qt][0]=0; qt++;
    while(qh<qt){ int s=Q[qh][0], v[2]={Q[qh][1],Q[qh][2]}, b[2]={Q[qh][3],Q[qh][4]}; qh++; nr++;
      long sid=sidx(s,v,b); int ph=phi[sid];
      int top0=-99; for(int i=0;i<s;i++) if(v[i] && lev[v[i]]>top0) top0=lev[v[i]];
      for(int p=0;p<=n;p++){ int dup=0; for(int i=0;i<s;i++) if(v[i]==p) dup=1; if(dup) continue;
        int c0=cval(phi,s,v,b,p,0), c1=cval(phi,s,v,b,p,1); int bs= c0>c1? 0 : c1>c0? 1 : X[p]; int g= bs?c1:c0;
        int d=ph-g; if(d>mr) mr=d; if(d>=0) hr[d>39?39:d]++;
        int top= lev[p]>top0? lev[p] : top0; int K=T-top; if(K>7) K=7; if(K<0) K=0; if(d>mrk[K]) mrk[K]=d;
        if(nex<REX && (getenv("RTH")? d>=atoi(getenv("RTH")) : (d>=2 && d==mr))){ nex++; printf("    reach def %d: S={",d); for(int i=0;i<s;i++) printf("%s%d%s(lev %d)",i?" ":"",v[i],tl(v[i],b[i]),lev[v[i]]);
          printf("} Phi %d W %d; probe %d (lev %d): truth %d lie %d\n",ph,W[sid],p,lev[p],X[p]?c1:c0,X[p]?c0:c1); }
        if(g==0) continue;
        int v2[3],b2[3]; for(int i=0;i<s;i++){v2[i]=v[i];b2[i]=b[i];} v2[s]=p;b2[s]=bs; sortins(s+1,v2,b2);
        if(s+1<=2){ long k=sidx(s+1,v2,b2); if(!rv[k]){ rv[k]=1; Q[qt][0]=s+1; for(int i=0;i<s+1;i++){Q[qt][1+i]=v2[i];Q[qt][3+i]=b2[i];} qt++; } }
        else for(int dd=0;dd<3;dd++){ int v3[2],b3[2],q=0; for(int i=0;i<3;i++) if(i!=dd){v3[q]=v2[i];b3[q]=b2[i];q++;}
          long k=sidx(2,v3,b3); if(!rv[k]){ rv[k]=1; Q[qt][0]=2; Q[qt][1]=v3[0];Q[qt][2]=v3[1];Q[qt][3]=b3[0];Q[qt][4]=b3[1]; qt++; } } } }
    printf("  REACH (Duplicator answers by argmax Phi, ties truth): %ld reachable states; deficit 0..:",nr); for(int d=0;d<=mr&&d<40;d++) printf(" %ld",hr[d]);
    printf("  (max %d)",mr); if(mr>=0) printf("  => R3 >= %.1f",(phi[0]-mr)/(double)(mr+UN)+1); printf("\n    by distance from the top 0..7+:"); for(int k=0;k<8;k++) printf(" %d",mrk[k]); printf("\n");
    free(rv); free(qs); free(qv); free(Q); }
  return 0;
}
