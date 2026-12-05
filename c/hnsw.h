/* Declares the C API for building and querying the HNSW graph. */
#ifndef HNSW_H
#define HNSW_H

#include "distance.h"
#include "search_stats.h"

typedef struct HNSW HNSW;

typedef enum {
    NEIGHBOUR_HEURISTIC = 0,
    NEIGHBOUR_SIMPLE = 1
} NeighbourMode;

typedef struct {
    uint64_t vector_bytes;
    uint64_t link_bytes;
} HNSWMemory;

typedef struct { int layer; int node_id; int event; float dist; int from_id; } TraceStep;

typedef enum {
    TRACE_ENTRY = 0,
    TRACE_HOP,
    TRACE_DROP_LAYER,
    TRACE_VISIT,
    TRACE_ACCEPT,
    TRACE_RESULT
} TraceEvent;

/* Calls on one index must be serialized because traversal reuses scratch space. */
HNSW_API HNSW *hnsw_create(int dim, Metric metric, int M, int efConstruction, uint32_t seed);
HNSW_API HNSW *hnsw_create_with_mode(int dim, Metric metric, int M, int efConstruction,
                            uint32_t seed, NeighbourMode mode);
/* Returns the new sequential ID or -1. The index copies the input vector. */
HNSW_API int hnsw_insert(HNSW *index, const float *vector);
/* Returns the result count or -1. Outputs must hold min(k, index size) values.
   Results are sorted by distance then ID. Stats may be NULL. */
HNSW_API int hnsw_search(HNSW *index, const float *query, int k, int efSearch, int *out_ids,
                float *out_dists, SearchStats *stats);
/* DROP_LAYER keeps the descent node and records its new, lower layer.
   DROP_LAYER, ENTRY and RESULT have no edge and use from_id = -1. */
HNSW_API int hnsw_search_trace(HNSW *index, const float *query, int k, int efSearch, int *out_ids,
                      float *out_dists, SearchStats *stats, TraceStep *trace, int trace_cap,
                      int *trace_len, int *truncated);
/* Copies at most max_out IDs. Pass NULL and 0 to query the list size. */
HNSW_API int hnsw_get_neighbours(const HNSW *index, int node_id, int layer, int *out_ids, int max_out);
/* Tombstone deletion. A marked node is never returned by hnsw_search, but the
   search still walks through it, so the graph stays connected.
   mark returns 1 if newly marked, 0 if already marked, -1 for a bad ID. */
HNSW_API int hnsw_mark_deleted(HNSW *index, int node_id);
HNSW_API int hnsw_is_deleted(const HNSW *index, int node_id);
HNSW_API int hnsw_get_deleted_count(const HNSW *index);
HNSW_API int hnsw_get_max_level(const HNSW *index);
/* The top layer of one node, or -1 for a bad ID. */
HNSW_API int hnsw_get_node_level(const HNSW *index, int node_id);
HNSW_API int hnsw_get_count(const HNSW *index);
HNSW_API int hnsw_get_dim(const HNSW *index);
/* Allocated vector and adjacency ID buffers, including their spare capacity. */
HNSW_API HNSWMemory hnsw_memory_usage(const HNSW *index);
/* Save returns 1 on success; load returns NULL for unreadable or invalid files. */
HNSW_API int hnsw_save(const HNSW *index, const char *path);
HNSW_API HNSW *hnsw_load(const char *path);
HNSW_API void hnsw_free(HNSW *index);

#endif
