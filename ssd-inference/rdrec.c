// (rdrec.c) n records of one file read in parallel into aligned buffers (cold: the caller opens the file F_NOCACHE);
// returns the milliseconds from the request to the last byte. For split_bench.py.
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
static void *scr[16];
int rr_init(void){ for(int i=0;i<16;i++) if(posix_memalign(&scr[i],16384,1<<21)) return 1; return 0; }
double read_recs(int n, int fd, const int64_t *offs, int64_t len){
  __block int bad=0; double t0=now();
  dispatch_apply((size_t)n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0), ^(size_t k){
    long long got=0; while(got<len){ ssize_t g=pread(fd,(char*)scr[k]+got,(size_t)(len-got),offs[k]+got); if(g<=0){ bad=1; break; } got+=g; } });
  return bad ? -1.0 : (now()-t0)*1e3;
}
