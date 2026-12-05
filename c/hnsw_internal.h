/* Shares graph and search internals with the hand-built graph tests. */
#ifndef HNSW_INTERNAL_H
#define HNSW_INTERNAL_H

#include "heap.h"
#include "hnsw.h"
#include "vector_store.h"

typedef struct {
    int32_t *ids;
    size_t count;
    size_t capacity;
} Neighbors;

typedef struct {
    Neighbors *layers;
    int level;
} Node;

struct HNSW {
    VectorStore vectors;
    Node *nodes;
    size_t node_capacity;
    uint32_t *visited;
    size_t visited_capacity;
    uint32_t visit_stamp;
    Heap candidates;
    Heap results;
    HeapItem *entry_buffer;
    size_t entry_capacity;
    HeapItem *prune_buffer;
    size_t prune_capacity;
    float *normalized_query;
    int entry_point;
    int max_level;
    size_t max_neighbors;
    size_t ef_construction;
    double level_scale;
    uint32_t random_state;
    NeighbourMode neighbour_mode;
    /* Tombstones: deleted[id] == 1 hides a node from search results. The node
       stays in the graph so paths through it still work. */
    uint8_t *deleted;
    size_t deleted_capacity;
    size_t deleted_count;
};

static inline int hnsw_node_deleted(const HNSW *index, int32_t id)
{
    return (size_t)id < index->deleted_capacity && index->deleted[id];
}

static inline size_t hnsw_degree_limit(const HNSW *index, int layer)
{
    return layer == 0 ? index->max_neighbors * 2 : index->max_neighbors;
}

/* Entry distances are already known. The result is left in index->results. */
int search_layer(struct HNSW *index, const float *query, const HeapItem *entries,
                 size_t entry_count, size_t ef, int layer, SearchStats *stats);
int hnsw_graph_valid(const HNSW *index);
int hnsw_reserve_nodes(HNSW *index, size_t needed);
int hnsw_reserve_neighbors(Neighbors *links, size_t needed);

#endif
