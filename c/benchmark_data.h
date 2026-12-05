/* Shares deterministic synthetic data and recall counting between the CLI and tests. */
#ifndef BENCHMARK_DATA_H
#define BENCHMARK_DATA_H

#include "random.h"
#include <math.h>
#include <stddef.h>

enum {BENCH_CLUSTERS = 50};
#define BENCH_CLUSTER_SIGMA_RATIO 0.1

static inline void fill_random_vectors(float *data, size_t values, uint32_t *seed)
{
    for (size_t i = 0; i < values; ++i) {
        data[i] = (float)random_open_unit(seed);
    }
}

/* Coordinates of centers are uniform in [0,1], whose standard deviation is 1/sqrt(12). */
static inline void fill_clustered_vectors(float *data, int count, int dim, const float *centers,
                                          uint32_t *seed)
{
    const double sigma = BENCH_CLUSTER_SIGMA_RATIO / sqrt(12.0);
    const double full_turn = 6.28318530717958647692;
    for (int i = 0; i < count; ++i) {
        uint32_t cluster = (uint32_t)(random_open_unit(seed) * BENCH_CLUSTERS);
        const float *center = centers + (size_t)cluster * (size_t)dim;
        float *row = data + (size_t)i * (size_t)dim;
        for (int d = 0; d < dim;) {
            /* Box–Muller gives two independent standard-normal samples. */
            double radius = sigma * sqrt(-2.0 * log(random_open_unit(seed)));
            double angle = full_turn * random_open_unit(seed);
            row[d] = (float)(center[d] + radius * cos(angle));
            ++d;
            if (d < dim) {
                row[d] = (float)(center[d] + radius * sin(angle));
                ++d;
            }
        }
    }
}

static inline int count_hits(const int *expected, int k, const int *actual, int count)
{
    int hits = 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < k; ++j) {
            if (actual[i] == expected[j]) {
                ++hits;
                break;
            }
        }
    }
    return hits;
}
#endif
