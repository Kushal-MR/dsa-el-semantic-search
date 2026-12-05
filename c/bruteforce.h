/* Declares the exact search used to check graph recall. */
#ifndef BRUTEFORCE_H
#define BRUTEFORCE_H

#include "distance.h"
#include "search_stats.h"

/* Searches n consecutive, finite dim-dimensional vectors. Returns -1 on error.
   The outputs hold up to min(k, n) items, sorted by distance then ID. */
HNSW_API int bruteforce_search(const float *vectors, int n, int dim, Metric metric,
                      const float *query, int k, int *out_ids, float *out_dists,
                      SearchStats *stats);

#endif
