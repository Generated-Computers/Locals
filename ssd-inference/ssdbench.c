// Read-only SSD benchmark for macOS. Never writes to the target file.
// cc -O2 -o ssdbench ssdbench.c -lpthread
//
// modes:
//   seq   <file> <block> <threads> <total_bytes> <start_offset>   sequential pread, F_NOCACHE
//   rand  <file> <block> <threads> <reads_per_thread> <seed>      random aligned pread, F_NOCACHE
//   mmap  <file> <threads> <touches_per_thread> <seed> <advice>   random 16K page touches through mmap
//                                                                 advice: 0 default, 1 MADV_RANDOM
//   mmapseq <file> <bytes> <start_offset>                          sequential read through mmap (memcpy)
//   bufrand <file> <block> <threads> <reads_per_thread> <seed>    random pread WITHOUT F_NOCACHE (cold page cache)
//   incore <file> <samples> <seed>                                 fraction of sampled pages resident (mincore)
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <mach/mach_time.h>

static double now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}
static uint64_t rng(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

typedef struct {
    const char *path; int fd; size_t block; long count; uint64_t seed; off_t fsize;
    off_t start; int nocache; double *lat; long nlat; uint8_t *map; int id; uint64_t sum;
    long page;
} job_t;

static void *rand_worker(void *p) {
    job_t *j = p;
    int fd = open(j->path, O_RDONLY);
    if (j->nocache) fcntl(fd, F_NOCACHE, 1);
    fcntl(fd, F_RDAHEAD, 0);
    void *buf; posix_memalign(&buf, 16384, j->block);
    uint64_t s = j->seed;
    off_t nblk = j->fsize / j->block;
    for (long i = 0; i < j->count; i++) {
        off_t off = (off_t)(rng(&s) % nblk) * j->block;
        double t0 = now();
        ssize_t r = pread(fd, buf, j->block, off);
        double t1 = now();
        if (r != (ssize_t)j->block) { perror("pread"); exit(1); }
        j->lat[i] = t1 - t0;
        j->sum += ((uint8_t *)buf)[0];
    }
    free(buf); close(fd);
    return 0;
}
static void *seq_worker(void *p) {
    job_t *j = p;
    int fd = open(j->path, O_RDONLY);
    fcntl(fd, F_NOCACHE, 1);
    fcntl(fd, F_RDAHEAD, 0);
    void *buf; posix_memalign(&buf, 16384, j->block);
    off_t off = j->start;
    for (long i = 0; i < j->count; i++) {
        ssize_t r = pread(fd, buf, j->block, off);
        if (r != (ssize_t)j->block) { perror("pread"); exit(1); }
        off += j->block;
        j->sum += ((uint8_t *)buf)[0];
    }
    free(buf); close(fd);
    return 0;
}
static void *mmap_worker(void *p) {
    job_t *j = p;
    uint64_t s = j->seed;
    off_t npage = j->fsize / j->page;
    for (long i = 0; i < j->count; i++) {
        off_t pg = (off_t)(rng(&s) % npage);
        double t0 = now();
        j->sum += j->map[pg * j->page];
        double t1 = now();
        j->lat[i] = t1 - t0;
    }
    return 0;
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static void stats(double *all, long n, double wall, size_t block, int threads, const char *tag) {
    qsort(all, n, sizeof(double), cmpd);
    double mean = 0; for (long i = 0; i < n; i++) mean += all[i]; mean /= n;
    printf("%s block=%zu threads=%d n=%ld wall=%.3fs iops=%.0f MB/s=%.1f lat_us mean=%.1f p50=%.1f p90=%.1f p99=%.1f max=%.1f\n",
           tag, block, threads, n, wall, n / wall, n * (double)block / wall / 1e6,
           mean * 1e6, all[n / 2] * 1e6, all[n * 9 / 10] * 1e6, all[n * 99 / 100] * 1e6, all[n - 1] * 1e6);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 1; }
    const char *mode = argv[1], *path = argv[2];
    struct stat st; if (stat(path, &st)) { perror("stat"); return 1; }
    long page = sysconf(_SC_PAGESIZE);
    if (!strcmp(mode, "rand") || !strcmp(mode, "bufrand")) {
        size_t block = strtoull(argv[3], 0, 10); int th = atoi(argv[4]); long cnt = atol(argv[5]);
        uint64_t seed = strtoull(argv[6], 0, 10);
        pthread_t t[64]; job_t j[64]; double *lat = malloc(sizeof(double) * cnt * th);
        for (int i = 0; i < th; i++) {
            j[i] = (job_t){.path = path, .block = block, .count = cnt, .seed = seed * 1000 + i, .fsize = st.st_size,
                           .nocache = !strcmp(mode, "rand"), .lat = lat + i * cnt};
        }
        double t0 = now();
        for (int i = 0; i < th; i++) pthread_create(&t[i], 0, rand_worker, &j[i]);
        for (int i = 0; i < th; i++) pthread_join(t[i], 0);
        double w = now() - t0;
        stats(lat, cnt * th, w, block, th, mode);
    } else if (!strcmp(mode, "seq")) {
        size_t block = strtoull(argv[3], 0, 10); int th = atoi(argv[4]);
        uint64_t total = strtoull(argv[5], 0, 10); off_t start = strtoull(argv[6], 0, 10);
        pthread_t t[64]; job_t j[64];
        uint64_t per = total / th; long cnt = per / block;
        for (int i = 0; i < th; i++)
            j[i] = (job_t){.path = path, .block = block, .count = cnt, .start = start + (off_t)i * per, .fsize = st.st_size};
        double t0 = now();
        for (int i = 0; i < th; i++) pthread_create(&t[i], 0, seq_worker, &j[i]);
        for (int i = 0; i < th; i++) pthread_join(t[i], 0);
        double w = now() - t0;
        printf("seq block=%zu threads=%d bytes=%llu wall=%.3fs MB/s=%.1f\n", block, th,
               (unsigned long long)cnt * block * th, w, (double)cnt * block * th / w / 1e6);
    } else if (!strcmp(mode, "mmap")) {
        int th = atoi(argv[3]); long cnt = atol(argv[4]); uint64_t seed = strtoull(argv[5], 0, 10);
        int adv = atoi(argv[6]);
        int fd = open(path, O_RDONLY);
        uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { perror("mmap"); return 1; }
        if (adv == 1) madvise(m, st.st_size, MADV_RANDOM);
        pthread_t t[64]; job_t j[64]; double *lat = malloc(sizeof(double) * cnt * th);
        for (int i = 0; i < th; i++)
            j[i] = (job_t){.count = cnt, .seed = seed * 1000 + i, .fsize = st.st_size, .lat = lat + i * cnt, .map = m, .page = page};
        double t0 = now();
        for (int i = 0; i < th; i++) pthread_create(&t[i], 0, mmap_worker, &j[i]);
        for (int i = 0; i < th; i++) pthread_join(t[i], 0);
        double w = now() - t0;
        stats(lat, cnt * th, w, page, th, adv ? "mmap_random" : "mmap_default");
        // touch the same pages again: now resident
        t0 = now();
        for (int i = 0; i < th; i++) pthread_create(&t[i], 0, mmap_worker, &j[i]);
        for (int i = 0; i < th; i++) pthread_join(t[i], 0);
        w = now() - t0;
        stats(lat, cnt * th, w, page, th, "mmap_warm_retouch");
        munmap(m, st.st_size); close(fd);
    } else if (!strcmp(mode, "mmapseq")) {
        uint64_t bytes = strtoull(argv[3], 0, 10); off_t start = strtoull(argv[4], 0, 10);
        int fd = open(path, O_RDONLY);
        uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        uint8_t *buf = malloc(bytes);
        memset(buf, 1, bytes);  // prefault destination
        double t0 = now();
        memcpy(buf, m + start, bytes);
        double w = now() - t0;
        printf("mmapseq_cold bytes=%llu wall=%.3fs MB/s=%.1f\n", (unsigned long long)bytes, w, bytes / w / 1e6);
        t0 = now();
        memcpy(buf, m + start, bytes);
        w = now() - t0;
        printf("mmapseq_warm bytes=%llu wall=%.3fs MB/s=%.1f\n", (unsigned long long)bytes, w, bytes / w / 1e6);
        free(buf); munmap(m, st.st_size); close(fd);
    } else if (!strcmp(mode, "incore")) {
        long samples = atol(argv[3]); uint64_t s = strtoull(argv[4], 0, 10);
        int fd = open(path, O_RDONLY);
        uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        long in = 0; char v;
        for (long i = 0; i < samples; i++) {
            off_t pg = (off_t)(rng(&s) % (st.st_size / page));
            if (mincore(m + pg * page, page, &v) == 0 && (v & MINCORE_INCORE)) in++;
        }
        printf("incore %ld of %ld sampled pages resident (%.2f%%), page=%ld\n", in, samples, 100.0 * in / samples, page);
        munmap(m, st.st_size); close(fd);
    }
    return 0;
}
