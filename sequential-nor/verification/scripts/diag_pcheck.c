/* diag_pcheck.c: exact check (Lemma 177(ii)) of weight-function certificates whose weights and potentials are bilinear in the box
   parameters.  Shares no code with the search.  For each certificate file
       box e1 e2 d1 d2                 (rationals; eps = e1+(e2-e1)u, d = d1+(d2-d1)v, u,v in [0,1])
       param m C c D                   (window m, integer C, rational c > 0, integer denominator D)
       A ij word num                   (a(word;u,v) = sum_ij u^i v^j num/D, words over 0,1,? with a '?')
       H ij word num                   (h(word;u,v) likewise)
   it checks in exact integer arithmetic (GMP):
   (L),(U) at the four corners: no cycle of positive weight on the de Bruijn graph of words of length m-1 with edge
       weights [z_1=?]-a(z), resp. a(z)-C[z_1=?]; since a is a convex combination of its corner values, (L) and (U)
       then hold on the whole box;
   (D) for every word y of length m+1 with a '?' and every (u,v) in [0,1]^2:
         sum_z a(z)P(y->z) - a(y_1..y_m) + (c/m) sum_i P(z_i=?) + h(y_1..y_m) - h(y_0..y_{m-1}) <= 0,
       by computing the left side as a polynomial in (u,v) of degree <= m+1 in each variable and checking that all
       its Bernstein coefficients are <= 0.  Every cycle of the de Bruijn graph then has nonpositive weight for
       phi_y, the h-terms cancelling around the cycle.  Words y without '?' give 0 (a and h vanish there).
   Prints one line per file: "OK e1 e2 d1 d2 m c C" or "FAIL ... reason".  With -r, also checks that the boxes
   that pass cover the rectangle [e_lo,e_hi] x [d_lo,d_hi] (every cell of the grid of all box edges lies in a box)
   and prints the smallest rate c/C.
   With PCHECK_EVAL set it also prints, for each y, the polynomial at (u,v)=(0.3,0.7) as a double (a cross-check).
   build: cc -O2 -o diag_pcheck diag_pcheck.c -lgmp -lm   (add -I/opt/homebrew/include -L/opt/homebrew/lib on macOS)
   usage: diag_pcheck [-r e_lo e_hi d_lo d_hi] file [file ...]                                                                                 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>
#include <math.h>
#define MAXM 7
static int m, P3[16];
static int digit(int w,int len,int i){ return (w/P3[len-1-i])%3; }
static int hasq(int w,int len){ for(int i=0;i<len;i++) if(digit(w,len,i)==2) return 1; return 0; }
#define NC (MAXM+2)
typedef struct { mpz_t c[NC][NC]; } poly;           /* c[i][j]: coefficient of u^i v^j */
static void pinit(poly*p){ for(int i=0;i<NC;i++) for(int j=0;j<NC;j++) mpz_init(p->c[i][j]); }
static void pzero(poly*p){ for(int i=0;i<NC;i++) for(int j=0;j<NC;j++) mpz_set_ui(p->c[i][j],0); }
/* acc += q * s, where s is bilinear (s[0]=1, s[1]=u, s[2]=v, s[3]=uv coefficients); deg = degree bound of q */
static void paddmul(poly*acc,poly*q,mpz_t s[4],int deg){
  for(int i=0;i<=deg;i++) for(int j=0;j<=deg;j++){ if(!mpz_sgn(q->c[i][j])) continue;
    if(mpz_sgn(s[0])) mpz_addmul(acc->c[i][j],q->c[i][j],s[0]);
    if(mpz_sgn(s[1])) mpz_addmul(acc->c[i+1][j],q->c[i][j],s[1]);
    if(mpz_sgn(s[2])) mpz_addmul(acc->c[i][j+1],q->c[i][j],s[2]);
    if(mpz_sgn(s[3])) mpz_addmul(acc->c[i+1][j+1],q->c[i][j],s[3]); } }
static int bad_cycle(int nn,int ne,int*from,int*to,mpz_t*w){   /* positive cycle? longest-walk relaxation */
  mpz_t *dist=malloc(sizeof(mpz_t)*nn), t; mpz_init(t); for(int i=0;i<nn;i++) mpz_init_set_ui(dist[i],0);
  int res=0;
  for(int round=0;round<=nn;round++){ int ch=0;
    for(int e=0;e<ne;e++){ mpz_add(t,dist[from[e]],w[e]); if(mpz_cmp(t,dist[to[e]])>0){ mpz_set(dist[to[e]],t); ch=1; } }
    if(!ch) break; if(round==nn) res=1; }
  for(int i=0;i<nn;i++) mpz_clear(dist[i]); free(dist); mpz_clear(t); return res; }
static int wordidx(const char*s,int len){ int z=0; for(int i=0;i<len;i++){ int d=s[i]=='0'?0:s[i]=='1'?1:s[i]=='?'?2:-1; if(d<0) return -1; z=3*z+d; } return z; }

static mpq_t g_box[4], g_rate;   /* box and c/C of the last file that was read */
static const char* check(const char*path,char*desc){
  FILE*f=fopen(path,"r"); if(!f) return "cannot open";
  char line[512], w1[64], w2[64], w3[64], w4[64]; mpq_t e1,e2,d1,d2,cq; mpq_inits(e1,e2,d1,d2,cq,NULL);
  mpz_t Cz,Dz; mpz_inits(Cz,Dz,NULL); int havebox=0, haveparam=0; m=0;
  static mpz_t Aw[4][2187], Hw[4][2187]; static int init=0;
  if(!init){ for(int k=0;k<4;k++) for(int z=0;z<2187;z++){ mpz_init(Aw[k][z]); mpz_init(Hw[k][z]); } init=1; }
  for(int k=0;k<4;k++) for(int z=0;z<2187;z++){ mpz_set_ui(Aw[k][z],0); mpz_set_ui(Hw[k][z],0); }
  while(fgets(line,sizeof line,f)){
    if(sscanf(line,"box %63s %63s %63s %63s",w1,w2,w3,w4)==4){
      if(mpq_set_str(e1,w1,10)||mpq_set_str(e2,w2,10)||mpq_set_str(d1,w3,10)||mpq_set_str(d2,w4,10)) return "bad box";
      mpq_canonicalize(e1); mpq_canonicalize(e2); mpq_canonicalize(d1); mpq_canonicalize(d2); havebox=1; }
    else if(sscanf(line,"param %63s %63s %63s %63s",w1,w2,w3,w4)==4){ m=atoi(w1);
      if(m<2||m>MAXM||mpz_set_str(Cz,w2,10)||mpq_set_str(cq,w3,10)||mpz_set_str(Dz,w4,10)) return "bad param";
      mpq_canonicalize(cq); haveparam=1; }
    else if((line[0]=='A'||line[0]=='H')&&sscanf(line+1,"%63s %63s %63s",w1,w2,w3)==3){
      if(!haveparam) return "weights before param";
      int k=(w1[0]-'0')*2+(w1[1]-'0'); if(strlen(w1)!=2||k<0||k>3) return "bad monomial";
      if((int)strlen(w2)!=m) return "bad word length"; int z=wordidx(w2,m); if(z<0) return "bad word";
      if(!hasq(z,m)) return "weight on a word without ?";
      if(mpz_set_str(line[0]=='A'?Aw[k][z]:Hw[k][z],w3,10)) return "bad number"; } }
  fclose(f);
  if(!havebox||!haveparam) return "missing header";
  if(mpq_cmp(e1,e2)>=0||mpq_cmp(d1,d2)>=0||mpq_sgn(e1)<=0||mpq_sgn(d1)<=0) return "bad box order";
  { mpq_t one; mpq_init(one); mpq_set_ui(one,1,1); if(mpq_cmp(e2,one)>0||mpq_cmp(d2,one)>0) return "box outside (0,1]"; mpq_clear(one); }
  if(mpq_sgn(cq)<=0||mpz_sgn(Cz)<=0||mpz_sgn(Dz)<=0) return "nonpositive c, C or D";
  gmp_sprintf(desc,"%Qd %Qd %Qd %Qd m %d c %Qd C %Zd",e1,e2,d1,d2,m,cq,Cz);
  mpq_set(g_box[0],e1); mpq_set(g_box[1],e2); mpq_set(g_box[2],d1); mpq_set(g_box[3],d2);
  { mpq_t Cq; mpq_init(Cq); mpq_set_z(Cq,Cz); mpq_div(g_rate,cq,Cq); mpq_clear(Cq); }
  int nz=P3[m], nv=P3[m-1];
  /* (L) and (U) at the corners */
  { int ne=nz; int *fr=malloc(sizeof(int)*ne), *to=malloc(sizeof(int)*ne); mpz_t *w=malloc(sizeof(mpz_t)*ne), a; mpz_init(a);
    for(int z=0;z<nz;z++){ fr[z]=z/3; to[z]=z%nv; mpz_init(w[z]); }
    for(int co=0;co<4;co++){ int cu=co&1, cv=co>>1;
      for(int pass=0;pass<2;pass++){
        for(int z=0;z<nz;z++){ mpz_set(a,Aw[0][z]); if(cv) mpz_add(a,a,Aw[1][z]); if(cu) mpz_add(a,a,Aw[2][z]); if(cu&&cv) mpz_add(a,a,Aw[3][z]);
          int q1=digit(z,m,0)==2;
          if(pass==0){ mpz_neg(w[z],a); if(q1) mpz_add(w[z],w[z],Dz); }          /* D([z1=?]) - D a */
          else { mpz_set(w[z],a); if(q1) mpz_submul(w[z],Cz,Dz); } }           /* D a - C D [z1=?] */
        if(bad_cycle(nv,ne,fr,to,w)){ return pass==0?"(L) fails at a corner":"(U) fails at a corner"; } } }
    for(int z=0;z<nz;z++) mpz_clear(w[z]); free(w); free(fr); free(to); mpz_clear(a); }
  /* (D) */
  mpz_t QE,QD,E1,EW,D1,DW,tmp,S1,S0,cn,cd; mpz_inits(QE,QD,E1,EW,D1,DW,tmp,S1,S0,cn,cd,NULL);
  mpz_lcm(QE,mpq_denref(e1),mpq_denref(e2)); mpz_lcm(QD,mpq_denref(d1),mpq_denref(d2));
  mpz_divexact(E1,QE,mpq_denref(e1)); mpz_mul(E1,E1,mpq_numref(e1));
  mpz_divexact(EW,QE,mpq_denref(e2)); mpz_mul(EW,EW,mpq_numref(e2)); mpz_sub(EW,EW,E1);
  mpz_divexact(D1,QD,mpq_denref(d1)); mpz_mul(D1,D1,mpq_numref(d1));
  mpz_divexact(DW,QD,mpq_denref(d2)); mpz_mul(DW,DW,mpq_numref(d2)); mpz_sub(DW,DW,D1);
  mpz_mul(S0,QE,QD); mpz_pow_ui(S1,S0,m); mpz_set(cn,mpq_numref(cq)); mpz_set(cd,mpq_denref(cq));
  /* the three bilinear site weights, scaled by QE*QD */
  mpz_t keep[4], firm[4], nott[4], sp[3][4]; for(int k=0;k<4;k++){ mpz_inits(keep[k],firm[k],nott[k],sp[0][k],sp[1][k],sp[2][k],NULL); }
  mpz_sub(tmp,QE,E1); mpz_mul(keep[0],tmp,QD); mpz_mul(keep[1],EW,QD); mpz_neg(keep[1],keep[1]);
  mpz_mul(firm[0],E1,D1); mpz_mul(firm[1],EW,D1); mpz_mul(firm[2],E1,DW); mpz_mul(firm[3],EW,DW);
  mpz_sub(tmp,QD,D1); mpz_mul(nott[0],E1,tmp); mpz_mul(nott[1],EW,tmp); mpz_mul(nott[2],E1,DW); mpz_neg(nott[2],nott[2]); mpz_mul(nott[3],EW,DW); mpz_neg(nott[3],nott[3]);
  /* storage for the contraction */
  int lvlsize=P3[m]; poly *T[MAXM+1]; for(int k=0;k<=m;k++){ T[k]=malloc(sizeof(poly)*P3[k]); for(int i=0;i<P3[k];i++) pinit(&T[k][i]); }
  poly R; pinit(&R); int n=m+1;
  long binom[NC][NC]; for(int i=0;i<NC;i++) for(int j=0;j<NC;j++) binom[i][j]=(j==0||j==i)?1:(j>i?0:binom[i-1][j-1]+binom[i-1][j]);
  mpz_t Lc,fac[NC],b; mpz_inits(Lc,b,NULL); mpz_set_ui(Lc,1); for(int i=0;i<=n;i++) mpz_lcm_ui(Lc,Lc,binom[n][i]);
  for(int i=0;i<=n;i++){ mpz_init(fac[i]); mpz_divexact_ui(fac[i],Lc,binom[n][i]); }
  const char*res=NULL;
  for(int y=0;y<P3[m+1]&&!res;y++){ if(!hasq(y,m+1)) continue;
    /* site output distributions sp_i[outcome] for i=1..m, as bilinear polys */
    mpz_t site[MAXM+1][3][4];
    for(int i=1;i<=m;i++){ int L=digit(y,m+1,i-1), B=digit(y,m+1,i); int nor=(L==1||B==1)?0:((L==0&&B==0)?1:2), nt=L==2?2:1-L;
      for(int o=0;o<3;o++) for(int k=0;k<4;k++) mpz_init_set_ui(site[i][o][k],0);
      for(int k=0;k<4;k++){ mpz_add(site[i][nor][k],site[i][nor][k],keep[k]); mpz_add(site[i][0][k],site[i][0][k],firm[k]); mpz_add(site[i][nt][k],site[i][nt][k],nott[k]); } }
    /* level m: T[m][z] = sum_ij A_ij(z) u^i v^j  (monomial index k = 2i+j) */
    for(int z=0;z<P3[m];z++){ pzero(&T[m][z]); mpz_set(T[m][z].c[0][0],Aw[0][z]); mpz_set(T[m][z].c[0][1],Aw[1][z]); mpz_set(T[m][z].c[1][0],Aw[2][z]); mpz_set(T[m][z].c[1][1],Aw[3][z]); }
    for(int k=m;k>=1;k--){ int deg=m-k+1;
      for(int z=0;z<P3[k-1];z++){ pzero(&T[k-1][z]); for(int o=0;o<3;o++) paddmul(&T[k-1][z],&T[k][3*z+o],site[k][o],deg); } }
    /* R = m*cd*T1 + m*cd*S1*(sum_ij u^i v^j(-A(suf)+H(suf)-H(pre))) + cn*D*(QE QD)^(m-1) * sum_i site_i(?) */
    pzero(&R); int suf=y%P3[m], pre=y/3;
    for(int i=0;i<=n;i++) for(int j=0;j<=n;j++){ mpz_mul_ui(R.c[i][j],T[0][0].c[i][j],m); mpz_mul(R.c[i][j],R.c[i][j],cd); }
    for(int k=0;k<4;k++){ int i=k>>1, j=k&1; mpz_set_ui(tmp,0); mpz_sub(tmp,tmp,Aw[k][suf]); mpz_add(tmp,tmp,Hw[k][suf]); mpz_sub(tmp,tmp,Hw[k][pre]);
      mpz_mul(tmp,tmp,S1); mpz_mul(tmp,tmp,cd); mpz_mul_ui(tmp,tmp,m); mpz_add(R.c[i][j],R.c[i][j],tmp); }
    { mpz_t sc; mpz_init(sc); mpz_pow_ui(sc,S0,m-1); mpz_mul(sc,sc,cn); mpz_mul(sc,sc,Dz);
      for(int i=1;i<=m;i++) for(int k=0;k<4;k++){ mpz_mul(tmp,site[i][2][k],sc);
          int iu=(k==1||k==3), iv=(k==2||k==3); mpz_add(R.c[iu][iv],R.c[iu][iv],tmp); }
      mpz_clear(sc); }
    if(getenv("PCHECK_EVAL")){ double uu=0.3, vv=0.7, val=0, sc=mpz_get_d(Dz)*mpz_get_d(S1)*m*mpz_get_d(cd);
      for(int i=0;i<=n;i++) for(int j=0;j<=n;j++) val+=mpz_get_d(R.c[i][j])*pow(uu,i)*pow(vv,j);
      fprintf(stderr,"EVAL %d %.12e\n",y,val/sc); }
    /* Bernstein coefficients, times Lc^2 */
    for(int j=0;j<=n&&!res;j++) for(int k=0;k<=n&&!res;k++){ mpz_set_ui(b,0);
      for(int i=0;i<=j;i++) for(int l=0;l<=k;l++){ if(!mpz_sgn(R.c[i][l])) continue; mpz_mul_ui(tmp,R.c[i][l],binom[j][i]*binom[k][l]); mpz_mul(tmp,tmp,fac[i]); mpz_mul(tmp,tmp,fac[l]); mpz_add(b,b,tmp); }
      if(mpz_sgn(b)>0) res="(D) fails"; }
    for(int i=1;i<=m;i++) for(int o=0;o<3;o++) for(int k=0;k<4;k++) mpz_clear(site[i][o][k]);
  }
  for(int k=0;k<=m;k++){ for(int i=0;i<P3[k];i++) for(int a=0;a<NC;a++) for(int c=0;c<NC;c++) mpz_clear(T[k][i].c[a][c]); free(T[k]); }
  return res?res:"ok";
}
static int qcmp(const void*a,const void*b){ return mpq_cmp(*(mpq_t*)a,*(mpq_t*)b); }
int main(int argc,char**argv){
  P3[0]=1; for(int i=1;i<16;i++) P3[i]=3*P3[i-1];
  for(int k=0;k<4;k++) mpq_init(g_box[k]); mpq_init(g_rate);
  int a0=1, cover=0; mpq_t R[4]; for(int k=0;k<4;k++) mpq_init(R[k]);
  if(argc>6&&!strcmp(argv[1],"-r")){ cover=1; for(int k=0;k<4;k++){ if(mpq_set_str(R[k],argv[2+k],10)){ fprintf(stderr,"bad rectangle\n"); return 2; } mpq_canonicalize(R[k]); } a0=6; }
  int nf=argc-a0, bad=0, nok=0; mpq_t (*B)[4]=malloc(sizeof(mpq_t[4])*(nf+1)); mpq_t minr; mpq_init(minr); int haver=0;
  for(int a=a0;a<argc;a++){ char desc[1024]="?"; const char*r=check(argv[a],desc);
    if(strcmp(r,"ok")){ bad++; printf("FAIL %s %s : %s\n",desc,argv[a],r); }
    else { printf("OK %s %s\n",desc,argv[a]); for(int k=0;k<4;k++){ mpq_init(B[nok][k]); mpq_set(B[nok][k],g_box[k]); } nok++;
      if(!haver||mpq_cmp(g_rate,minr)<0){ mpq_set(minr,g_rate); haver=1; } }
    fflush(stdout); }
  if(!cover) return bad?1:0;
  /* coverage: the grid of all box edges inside the rectangle */
  int ne=0, nd=0; mpq_t *E=malloc(sizeof(mpq_t)*(2*nok+2)), *D=malloc(sizeof(mpq_t)*(2*nok+2));
  for(int k=0;k<2*nok+2;k++){ mpq_init(E[k]); mpq_init(D[k]); }
  mpq_set(E[ne++],R[0]); mpq_set(E[ne++],R[1]); mpq_set(D[nd++],R[2]); mpq_set(D[nd++],R[3]);
  for(int i=0;i<nok;i++){ for(int k=0;k<2;k++){ if(mpq_cmp(B[i][k],R[0])>0&&mpq_cmp(B[i][k],R[1])<0) mpq_set(E[ne++],B[i][k]);
      if(mpq_cmp(B[i][2+k],R[2])>0&&mpq_cmp(B[i][2+k],R[3])<0) mpq_set(D[nd++],B[i][2+k]); } }
  qsort(E,ne,sizeof(mpq_t),qcmp); qsort(D,nd,sizeof(mpq_t),qcmp);
  long cells=0, unc=0; mpq_t em,dm,two; mpq_inits(em,dm,two,NULL); mpq_set_ui(two,2,1);
  for(int i=0;i+1<ne;i++){ if(!mpq_cmp(E[i],E[i+1])) continue; mpq_add(em,E[i],E[i+1]); mpq_div(em,em,two);
    for(int j=0;j+1<nd;j++){ if(!mpq_cmp(D[j],D[j+1])) continue; mpq_add(dm,D[j],D[j+1]); mpq_div(dm,dm,two); cells++;
      int in=0; for(int b=0;b<nok&&!in;b++) in=mpq_cmp(B[b][0],em)<=0&&mpq_cmp(em,B[b][1])<=0&&mpq_cmp(B[b][2],dm)<=0&&mpq_cmp(dm,B[b][3])<=0;
      if(!in){ unc++; if(unc<=5) gmp_printf("uncovered cell around eps %Qd d %Qd\n",em,dm); } } }
  gmp_printf("checked %d boxes: %d bad; grid cells %ld, uncovered %ld; smallest rate c/C = %Qd = %.4g; %s\n",
    nf,bad,cells,unc,minr,mpq_get_d(minr),(bad==0&&unc==0&&nok>0)?"COVER VERIFIED":"NOT VERIFIED");
  return (bad==0&&unc==0&&nok>0)?0:1; }
