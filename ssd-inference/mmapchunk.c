// Random chunks of <block> bytes copied out of an mmap (cold), per thread; compare with ssdbench rand (pread).
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach/mach_time.h>
static double now(void){static mach_timebase_info_data_t tb; if(!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9;}
static uint64_t rng(uint64_t*s){uint64_t z=(*s+=0x9E3779B97F4A7C15ull); z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; return z^(z>>31);}
typedef struct { uint8_t *m; size_t block; long count; uint64_t seed; off_t fsize; uint64_t sum; double tsum; int willneed; } job_t;
static void *w(void *p){ job_t*j=p; uint8_t*buf=malloc(j->block); memset(buf,1,j->block); uint64_t s=j->seed; off_t nb=j->fsize/j->block;
  for(long i=0;i<j->count;i++){ off_t off=(off_t)(rng(&s)%nb)*j->block; double t0=now();
    if(j->willneed) madvise(j->m+off,j->block,MADV_WILLNEED);
    memcpy(buf,j->m+off,j->block); j->tsum+=now()-t0; for(size_t k=0;k<j->block;k+=4096) j->sum+=buf[k]; }
  free(buf); return 0; }
int main(int c,char**v){ struct stat st; stat(v[1],&st); size_t block=strtoull(v[2],0,10); int th=atoi(v[3]); long cnt=atol(v[4]); uint64_t seed=strtoull(v[5],0,10); int adv=atoi(v[6]);
  int fd=open(v[1],O_RDONLY); uint8_t*m=mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
  if(adv==1) madvise(m,st.st_size,MADV_RANDOM); if(adv==2) madvise(m,st.st_size,MADV_SEQUENTIAL);
  pthread_t t[64]; job_t j[64]; for(int i=0;i<th;i++) j[i]=(job_t){.m=m,.block=block,.count=cnt,.seed=seed*1000+i,.fsize=st.st_size,.willneed=adv==3};
  double t0=now(); for(int i=0;i<th;i++) pthread_create(&t[i],0,w,&j[i]); uint64_t sum=0; double ts=0; for(int i=0;i<th;i++){pthread_join(t[i],0); sum+=j[i].sum; ts+=j[i].tsum;}
  double wl=now()-t0; printf("mmapchunk adv=%d block=%zu threads=%d n=%ld wall=%.3fs MB/s=%.1f mean_ms_per_chunk=%.3f (sum %llu)\n",adv,block,th,cnt*th,wl,cnt*th*(double)block/wl/1e6,ts/(cnt*th)*1e3,(unsigned long long)sum); return 0; }
