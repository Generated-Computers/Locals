// (spin.c) What the start of a read costs, and whether read threads that never sleep remove it. Read-only, cold reads
// (F_NOCACHE, no read-ahead). A trial = the experts one cell waits for (n = 1, 2, 4, 8 of one layer, chosen at random),
// timed from the request to the last byte in place, after GAP microseconds in which the caller sleeps (the GPU computes).
// mode 0: dispatch_apply (rdlib.c, what every earlier number used)
// mode 1: P threads of our own, asleep on a condition variable between reads
// mode 2: P threads of our own that never sleep (they spin on a counter); the caller spins for the end too
// layout rec: an expert is one record (one pread, or CH preads of equal parts); layout sto: its 9 ranges as the build stores them.
// usage: spin <plan> <rec|sto> <mode> <P> <CH> <gap us> <trials> [busy]   (busy: the caller spins through the gap instead of sleeping)
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
typedef struct { int fd; long long off, len; char *buf; } rg_t;
enum { MAXR = 96 };
static rg_t job[MAXR]; static int njob;
static atomic_int nextr, doner; static atomic_ulong gen; static int stop;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER; static unsigned long cgen;
static void one(rg_t *r){ long long a=r->off&~16383LL, e=(r->off+r->len+16383)&~16383LL, got=0;
  while(got<e-a){ ssize_t g=pread(r->fd,r->buf+got,(size_t)(e-a-got),a+got); if(g<=0) break; got+=g; }
  if(got<(r->off-a)+r->len){ perror("pread"); abort(); } }
static void pull(void){ for(;;){ int k=atomic_fetch_add(&nextr,1); if(k>=njob) return; one(&job[k]); atomic_fetch_add(&doner,1); } }
static void *spinner(void *x){ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0); unsigned long seen=0;
  for(;;){ unsigned long g; while((g=atomic_load_explicit(&gen,memory_order_acquire))==seen){ __asm__ volatile("yield"); } seen=g; if(stop) return 0; pull(); } }
static void *sleeper(void *x){ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0); unsigned long seen=0;
  for(;;){ pthread_mutex_lock(&mu); while(cgen==seen) pthread_cond_wait(&cv,&mu); seen=cgen; pthread_mutex_unlock(&mu); if(stop) return 0; pull(); } }
static double run(int mode){
  double t0=now(); atomic_store(&nextr,0); atomic_store(&doner,0);
  if(mode==0){ dispatch_apply((size_t)njob, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0), ^(size_t k){ one(&job[k]); }); return (now()-t0)*1e3; }
  if(mode==1){ pthread_mutex_lock(&mu); cgen++; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu); }
  else atomic_fetch_add_explicit(&gen,1,memory_order_release);
  pull(); while(atomic_load(&doner)<njob){ __asm__ volatile("yield"); }
  return (now()-t0)*1e3;
}
static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b; return x<y?-1:x>y;}
int main(int c,char**v){
  FILE*f=fopen(v[1],"r"); int sto=!strcmp(v[2],"sto"), mode=atoi(v[3]), P=atoi(v[4]), CH=atoi(v[5]), gap=atoi(v[6]), trials=atoi(v[7]), busy=c>8;
  int nf; fscanf(f,"%d\n",&nf); char path[2048]; int fds[16];
  for(int i=0;i<nf;i++){ fgets(path,sizeof path,f); path[strcspn(path,"\n")]=0; fds[i]=open(path,O_RDONLY); if(fds[i]<0){perror(path);return 1;} fcntl(fds[i],F_NOCACHE,1); fcntl(fds[i],F_RDAHEAD,0); }
  struct { long long pos, rec; int nr; int rf[16]; long long ro[16], rs[16]; } L[8]; int nl=0;
  while(fscanf(f,"%lld %lld %d",&L[nl].pos,&L[nl].rec,&L[nl].nr)==3){ for(int k=0;k<L[nl].nr;k++) fscanf(f,"%d %lld %lld",&L[nl].rf[k],&L[nl].ro[k],&L[nl].rs[k]); nl++; }
  char *bufs[MAXR]; for(int i=0;i<MAXR;i++) if(posix_memalign((void**)&bufs[i],16384,1<<21)) return 1;
  for(int i=0;i<MAXR;i++) memset(bufs[i],1,1<<21);
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
  pthread_t th[32]; if(mode) for(int i=0;i<P;i++) pthread_create(&th[i],0,mode==2?spinner:sleeper,0);
  static double res[4][20000]; int nres[4]={0,0,0,0}; const int NS[4]={1,2,4,8}; srandom(12345+mode);
  for(int t=-40;t<trials;t++){ int q=(t+40)%4, n=NS[q], l=random()%nl; int ex[8];
    for(int i=0;i<n;i++){ again: ex[i]=random()%256; for(int j=0;j<i;j++) if(ex[j]==ex[i]) goto again; }
    njob=0;
    for(int i=0;i<n;i++){
      if(!sto){ long long part=(L[l].rec/CH+16383)&~16383LL; for(int k=0;k<CH;k++){ long long o=k*part, ln=L[l].rec-o<part?L[l].rec-o:part; if(ln<=0) break;
          job[njob]=(rg_t){fds[0],L[l].pos+ex[i]*L[l].rec+o,ln,bufs[i]+o}; njob++; } }
      else for(int k=0;k<L[l].nr;k++){ job[njob]=(rg_t){fds[L[l].rf[k]],L[l].ro[k]+ex[i]*L[l].rs[k],L[l].rs[k],bufs[njob]}; njob++; }
    }
    if(busy){ double t0=now(); while((now()-t0)*1e6<gap){} } else usleep(gap);
    double ms=run(mode); if(t>=0) res[q][nres[q]++]=ms; }
  stop=1; if(mode==1){ pthread_mutex_lock(&mu); cgen++; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu); } else atomic_fetch_add(&gen,1);
  double mean[4], sx=0,sy=0,sxx=0,sxy=0;
  printf("%s mode %d P %d CH %d gap %d%s:", v[2], mode, P, CH, gap, busy?" busy":"");
  for(int q=0;q<4;q++){ qsort(res[q],nres[q],sizeof(double),cmpd); double m=0; for(int i=0;i<nres[q];i++) m+=res[q][i]; mean[q]=m/nres[q];
    printf("  n=%d mean %.3f p50 %.3f p90 %.3f", NS[q], mean[q], res[q][nres[q]/2], res[q][nres[q]*9/10]);
    sx+=NS[q]; sy+=mean[q]; sxx+=NS[q]*NS[q]; sxy+=NS[q]*mean[q]; }
  double b=(4*sxy-sx*sy)/(4*sxx-sx*sx), a=(sy-b*sx)/4; printf("  | a %.3f b %.3f\n", a, b);
  return 0; }
