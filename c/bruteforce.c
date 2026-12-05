/* Scans every vector and retains the nearest k as the exact baseline. */
#include "bruteforce.h"

#include "heap.h"
#include "timer.h"

int bruteforce_search(const float *vectors, int n, int dim, Metric metric,
                      const float *query, int k, int *out_ids, float *out_dists,
                      SearchStats *stats)
{
    double start = stats ? timer_us() : 0.0;
    if (stats) {
        *stats = (SearchStats){0};
    }
    if (n < 0 || dim <= 0 || k < 0 || !metric_valid(metric) ||
        (size_t)dim > SIZE_MAX / sizeof(float) ||
        (size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)dim ||
        !vector_is_finite(query, (size_t)dim)) {
        return -1;
    }
    int limit = k < n ? k : n;
    if (limit == 0) {
        return 0;
    }
    if (!vectors || !out_ids || !out_dists) {
        return -1;
    }

    Heap nearest = {.order = HEAP_MAX};
    if (!heap_reserve(&nearest, (size_t)limit)) {
        return -1;
    }
    for (int id = 0; id < n; ++id) {
        const float *vector = vectors + (size_t)id * (size_t)dim;
        float dist = metric == METRIC_L2 ? distance_l2(vector, query, (size_t)dim)
                                         : distance_cosine(vector, query, (size_t)dim);
        heap_keep_nearest(&nearest, (HeapItem){id, dist}, (size_t)limit);
    }
    /* The max-heap pops the farthest result first, so fill backward. */
    for (int i = limit; i > 0; --i) {
        HeapItem item;
        heap_pop(&nearest, &item);
        out_ids[i - 1] = item.id;
        out_dists[i - 1] = item.distance;
    }
    heap_free(&nearest);
    if (stats) {
        *stats = (SearchStats){(uint64_t)n, (uint64_t)n, timer_us() - start};
    }
    return limit;
}
