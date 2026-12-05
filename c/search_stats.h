/* Defines the per-query counters reported by both search methods. */
#ifndef SEARCH_STATS_H
#define SEARCH_STATS_H

#include <stdint.h>

#ifdef _WIN32
#define HNSW_API __declspec(dllexport)
#else
#define HNSW_API __attribute__((visibility("default")))
#endif

typedef struct {
    uint64_t distance_computations;
    uint64_t nodes_visited;
    double time_us;
} SearchStats;

#endif
