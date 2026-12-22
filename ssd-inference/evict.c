// Ask the kernel to drop cached pages of one file (no data is modified): msync(MS_INVALIDATE) on a read-only mapping.
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
int main(int c, char **v) {
    struct stat st; stat(v[1], &st); int fd = open(v[1], O_RDONLY);
    unsigned char *m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    int r = msync(m, st.st_size, MS_INVALIDATE);
    printf("msync invalidate -> %d\n", r); if (r) perror("msync");
    return 0;
}
