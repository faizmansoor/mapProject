#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <omp.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE 40000000 /* 40M doubles = 320 MB per array (>40x L3 cache) */
#endif

#ifndef NTIMES
#define NTIMES 12
#endif

static double *a, *b, *c;

int main(int argc, char **argv) {
    size_t n = STREAM_ARRAY_SIZE;
    if (argc > 1) n = (size_t)atoll(argv[1]);

    if (posix_memalign((void **)&a, 64, n * sizeof(double)) != 0 ||
        posix_memalign((void **)&b, 64, n * sizeof(double)) != 0 ||
        posix_memalign((void **)&c, 64, n * sizeof(double)) != 0) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    /* NUMA first-touch parallel initialization */
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }

    double scalar = 3.0;
    double bytes[4] = {
        2.0 * sizeof(double) * (double)n, /* Copy */
        2.0 * sizeof(double) * (double)n, /* Scale */
        3.0 * sizeof(double) * (double)n, /* Add */
        3.0 * sizeof(double) * (double)n  /* Triad */
    };
    const char *names[4] = {"Copy", "Scale", "Add", "Triad"};
    double times[4][NTIMES];

    for (int k = 0; k < NTIMES; k++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) c[i] = a[i];
        times[0][k] = omp_get_wtime() - t0;

        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) b[i] = scalar * c[i];
        times[1][k] = omp_get_wtime() - t0;

        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
        times[2][k] = omp_get_wtime() - t0;

        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + scalar * c[i];
        times[3][k] = omp_get_wtime() - t0;
    }

    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        threads = omp_get_num_threads();
    }

    printf("STREAM Array Size: %zu elements (%.2f MB/array), Threads: %d\n",
           n, (double)(n * sizeof(double)) / (1024.0 * 1024.0), threads);
    printf("Function    Best Rate GB/s    Avg time (ms)    Min time (ms)    Max time (ms)\n");

    for (int j = 0; j < 4; j++) {
        double avg = 0.0, mint = FLT_MAX, maxt = 0.0;
        for (int k = 1; k < NTIMES; k++) { /* skip warmup k=0 */
            avg += times[j][k];
            if (times[j][k] < mint) mint = times[j][k];
            if (times[j][k] > maxt) maxt = times[j][k];
        }
        avg /= (NTIMES - 1);
        double bw_gb_s = (bytes[j] / mint) / 1e9;
        printf("%-10s  %14.3f    %13.4f    %13.4f    %13.4f\n",
               names[j], bw_gb_s, avg * 1e3, mint * 1e3, maxt * 1e3);
    }

    free(a);
    free(b);
    free(c);
    return 0;
}
