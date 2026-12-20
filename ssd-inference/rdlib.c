// (rdlib.c) Native reads for ra_late.py: n byte ranges read in parallel, each as whole 16 KB pages into an aligned
// scratch buffer and copied to its destination. Returns the milliseconds from first request to last byte in place.
// pool: 0 or 1, so that two calls may run at the same time. Files are opened by the caller (F_NOCACHE, no read-ahead).
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
enum { MAXN = 96, SCR = 1 << 20 };
static void *scr[2][MAXN];
int rd_init(void){ for(int p=0;p<2;p++) for(int i=0;i<MAXN;i++) if(posix_memalign(&scr[p][i],16384,SCR)) return 1; return 0; }
double read_ranges(int pool, int n, const int *fds, const uint64_t *dst, const uint64_t *lens, const int64_t *offs){
  if(n>MAXN) return -1.0;
  __block int bad=0;
  double t0=now();
  dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0), ^(size_t k){
    long long a=offs[k]&~16383LL, e=(offs[k]+(long long)lens[k]+16383)&~16383LL;
    if(e-a>SCR){ bad=1; return; }
    long long got=0; while(got<e-a){ ssize_t g=pread(fds[k],(char*)scr[pool][k]+got,(size_t)(e-a-got),a+got); if(g<=0) break; got+=g; }
    if(got<(offs[k]-a)+(long long)lens[k]){ bad=1; return; }
    memcpy((void*)(uintptr_t)dst[k],(char*)scr[pool][k]+(offs[k]-a),(size_t)lens[k]);
  });
  return bad ? -1.0 : (now()-t0)*1e3;
}
