// Execute read "rounds" (sets of ranges that must all arrive before the computation can go on), cold, F_NOCACHE.
// plan file: first line "nfiles", then nfiles paths, then lines "round file offset length"; rounds are contiguous in the file.
// usage: rounds <plan> <parallel 0|1>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
typedef struct { int round, file; long long off, len; } rd_t;
static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b; return x<y?-1:x>y;}
int main(int c,char**v){
  FILE*f=fopen(v[1],"r"); int par=atoi(v[2]); int nf; fscanf(f,"%d\n",&nf); static int fds[64]; char path[2048];
  for(int i=0;i<nf;i++){ fgets(path,sizeof path,f); path[strcspn(path,"\n")]=0; fds[i]=open(path,O_RDONLY); if(fds[i]<0){perror(path);return 1;} fcntl(fds[i],F_NOCACHE,1); fcntl(fds[i],F_RDAHEAD,0);}
  rd_t *r=malloc(sizeof(rd_t)*4000000); long n=0; while(fscanf(f,"%d %d %lld %lld",&r[n].round,&r[n].file,&r[n].off,&r[n].len)==4) n++;
  enum{MAXR=256}; static void*bufs[MAXR]; for(int i=0;i<MAXR;i++) posix_memalign(&bufs[i],16384,16<<20);
  double *lat=malloc(sizeof(double)*n); long nr=0; long long bytes=0; __block long long sum=0;
  dispatch_queue_t q=dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0);
  double T0=now();
  for(long i=0;i<n;){ long j=i; while(j<n&&r[j].round==r[i].round) j++; long k=j-i; rd_t*rr=r+i;
    double t0=now();
    if(par) dispatch_apply(k,q,^(size_t x){ long long a=rr[x].off&~16383LL, e=(rr[x].off+rr[x].len+16383)&~16383LL; ssize_t g=pread(fds[rr[x].file],bufs[x],e-a,a); if(g<=0) abort(); sum+=((unsigned char*)bufs[x])[0]; });
    else for(long x=0;x<k;x++){ long long a=rr[x].off&~16383LL, e=(rr[x].off+rr[x].len+16383)&~16383LL; ssize_t g=pread(fds[rr[x].file],bufs[x],e-a,a); if(g<=0) abort(); sum+=((unsigned char*)bufs[x])[0]; }
    lat[nr++]=now()-t0; for(long x=0;x<k;x++) bytes+=rr[x].len; i=j; }
  double W=now()-T0; qsort(lat,nr,sizeof(double),cmpd); double m=0; for(long i=0;i<nr;i++) m+=lat[i]; m/=nr;
  printf("rounds=%ld reads=%ld par=%d bytes/round=%.0f KB  round_ms mean=%.3f p50=%.3f p90=%.3f p99=%.3f  MB/s=%.0f\n",nr,n,par,bytes/1e3/nr,m*1e3,lat[nr/2]*1e3,lat[nr*9/10]*1e3,lat[nr*99/100]*1e3,bytes/W/1e6);
  return 0; }
