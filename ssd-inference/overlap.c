// (overlap.c) How a waited read and a read running behind the computation interfere on this SSD. Read-only, cold.
// plan: "nfiles", paths, then lines "trial role file off len": role 0 = one expert read without waiting (9 ranges),
// role 1 = the experts a cell waits for (9 ranges each). Trial kinds by trial number mod 3:
//   0: the unwaited expert alone;  1: the waited group alone;  2: the unwaited one started, the waited group DELAY ms later.
// usage: overlap <plan> <delay ms>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
typedef struct { int trial, role, file; long long off, len; } rd_t;
static int fds[64]; static void *bufs[2][128];
static double group(rd_t *rr, long k, int pool){
  double t0=now();
  dispatch_apply((size_t)k, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0), ^(size_t x){
    long long a=rr[x].off&~16383LL, e=(rr[x].off+rr[x].len+16383)&~16383LL; long long got=0;
    while(got<e-a){ ssize_t g=pread(fds[rr[x].file],(char*)bufs[pool][x]+got,(size_t)(e-a-got),a+got); if(g<=0) break; got+=g; } if(got<(rr[x].off-a)+rr[x].len){ perror("pread"); abort(); } });
  return (now()-t0)*1e3;
}
static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b; return x<y?-1:x>y;}
static void stat(const char*name,double*v,long n){ if(!n) return; qsort(v,n,sizeof(double),cmpd); double m=0; for(long i=0;i<n;i++) m+=v[i]; printf("%-46s n=%ld mean=%.3f p50=%.3f p90=%.3f ms\n",name,n,m/n,v[n/2],v[n*9/10]); }
int main(int c,char**v){
  FILE*f=fopen(v[1],"r"); double delay=atof(v[2]); int nf; fscanf(f,"%d\n",&nf); char path[2048];
  for(int i=0;i<nf;i++){ fgets(path,sizeof path,f); path[strcspn(path,"\n")]=0; fds[i]=open(path,O_RDONLY); if(fds[i]<0){perror(path);return 1;} fcntl(fds[i],F_NOCACHE,1); fcntl(fds[i],F_RDAHEAD,0);}
  rd_t *r=malloc(sizeof(rd_t)*400000); long n=0; while(fscanf(f,"%d %d %d %lld %lld",&r[n].trial,&r[n].role,&r[n].file,&r[n].off,&r[n].len)==5) n++;
  for(int p=0;p<2;p++) for(int i=0;i<128;i++) posix_memalign(&bufs[p][i],16384,1<<20);
  static double a[4][20000]; long na[4]={0,0,0,0};
  for(long i=0;i<n;){ long j=i; while(j<n&&r[j].trial==r[i].trial) j++;
    long u=i; while(u<j&&r[u].role==0) u++; long ku=u-i, kw=j-u; rd_t*U=r+i,*W=r+u; int kind=r[i].trial%3;
    if(kind==0) a[0][na[0]++]=group(U,ku,0);
    else if(kind==1) a[1][na[1]++]=group(W,kw,1);
    else { __block double tu=0; dispatch_semaphore_t s=dispatch_semaphore_create(0);
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0), ^{ tu=group(U,ku,0); dispatch_semaphore_signal(s); });
      double t0=now(); while((now()-t0)*1e3<delay){}
      a[2][na[2]++]=group(W,kw,1); dispatch_semaphore_wait(s,DISPATCH_TIME_FOREVER); a[3][na[3]++]=tu; }
    usleep(2000); i=j; }
  stat("unwaited expert alone",a[0],na[0]); stat("waited group alone",a[1],na[1]);
  stat("waited group, an unwaited read running",a[2],na[2]); stat("unwaited expert, a waited group arriving",a[3],na[3]);
  return 0; }
