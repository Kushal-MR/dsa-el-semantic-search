/* Builds and searches a layered nearest-neighbor graph in memory. */
#include "hnsw_internal.h"

#include "array.h"
#include "random.h"
#include "timer.h"
#include <math.h>
#include <string.h>

typedef struct {
    TraceStep *steps;
    int cap, length, truncated;
} Trace;

/* Specialize at each caller so GCC/Clang remove all trace work for NULL. */
#define SEARCH_INLINE static inline __attribute__((always_inline))

SEARCH_INLINE void record_step(Trace *trace, int layer, HeapItem item, TraceEvent event, int from_id)
{
    if (trace) {
        if (trace->length < trace->cap) {
            trace->steps[trace->length++] = (TraceStep){layer, item.id, event, item.distance,
                                                       from_id};
        } else {
            trace->truncated = 1;
        }
    }
}

static uint32_t next_visit_stamp(struct HNSW *index)
{
    ++index->visit_stamp;
    if (index->visit_stamp == 0) {
        /* Old stamps only need clearing once the counter wraps. */
        memset(index->visited, 0, index->vectors.count * sizeof(*index->visited));
        index->visit_stamp = 1;
    }
    return index->visit_stamp;
}

static float distance_to_node(const struct HNSW *index, const float *query, int32_t id)
{
    const float *vector = vector_store_at(&index->vectors, (size_t)id);
    return distance_normalized(index->vectors.metric, query, vector, index->vectors.dim);
}

/* skip_deleted is set only for the final layer-0 search of a query. Deleted
   nodes are still expanded as candidates, so the search can pass through them,
   but they never enter the result heap. Insertion keeps them as neighbours. */
SEARCH_INLINE int search_layer_impl(HNSW *index, const float *query, const HeapItem *entries,
                                     size_t entry_count, size_t ef, int layer, SearchStats *stats,
                                     Trace *trace, int skip_deleted)
{
    Heap *candidates = &index->candidates, *results = &index->results;
    candidates->count = 0;
    results->count = 0;
    if (!heap_reserve(results, ef)) {
        return 0;
    }
    uint32_t stamp = next_visit_stamp(index);
    for (size_t i = 0; i < entry_count; ++i) {
        HeapItem entry = entries[i];
        if (index->visited[entry.id] == stamp) {
            continue;
        }
        index->visited[entry.id] = stamp;
        if (stats) {
            ++stats->nodes_visited;
        }
        if (!heap_push(candidates, entry)) {
            return 0;
        }
        if (!(skip_deleted && hnsw_node_deleted(index, entry.id))) {
            heap_keep_nearest(results, entry, ef);
        }
    }

    HeapItem current;
    HeapItem previous = entries[0];
    while (heap_pop(candidates, &current)) {
        if (results->count == ef && current.distance > heap_peek(results)->distance) {
            break;
        }
        if (trace && layer > 0) {
            if (current.distance < previous.distance) {
                record_step(trace, layer, current, TRACE_HOP, previous.id);
            }
            previous = current;
        }
        /* Copy the list descriptor. Its entries are unchanged during traversal. */
        Neighbors links = index->nodes[current.id].layers[layer];
        for (size_t i = 0; i < links.count; ++i) {
            int32_t id = links.ids[i];
            if (index->visited[id] == stamp) {
                continue;
            }
            index->visited[id] = stamp;
            HeapItem item = {id, distance_to_node(index, query, id)};
            record_step(trace, layer, item, TRACE_VISIT, current.id);
            if (stats) {
                ++stats->nodes_visited;
                ++stats->distance_computations;
            }
            if (results->count < ef || heap_item_compare(item, *heap_peek(results)) < 0) {
                if (!heap_push(candidates, item)) {
                    return 0;
                }
                if (!(skip_deleted && hnsw_node_deleted(index, id))) {
                    heap_keep_nearest(results, item, ef);
                    record_step(trace, layer, item, TRACE_ACCEPT, current.id);
                }
            }
        }
    }
    return 1;
}

int search_layer(HNSW *index, const float *query, const HeapItem *entries,
                 size_t entry_count, size_t ef, int layer, SearchStats *stats)
{
    return search_layer_impl(index, query, entries, entry_count, ef, layer, stats, NULL, 0);
}

HNSW *hnsw_create(int dim, Metric metric, int M, int efConstruction, uint32_t seed)
{
    return hnsw_create_with_mode(dim, metric, M, efConstruction, seed, NEIGHBOUR_HEURISTIC);
}

HNSW *hnsw_create_with_mode(int dim, Metric metric, int M, int efConstruction,
                            uint32_t seed, NeighbourMode mode)
{
    if (dim <= 0 || (size_t)dim > SIZE_MAX / sizeof(float) || !metric_valid(metric) ||
        M < 2 || M > INT32_MAX / 2 || efConstruction < M ||
        (mode != NEIGHBOUR_HEURISTIC && mode != NEIGHBOUR_SIMPLE)) {
        return NULL;
    }
    HNSW *index = calloc(1, sizeof(*index));
    if (index) {
        vector_store_init(&index->vectors, (size_t)dim, metric);
        index->candidates.order = HEAP_MIN;
        index->results.order = HEAP_MAX;
        index->entry_point = -1;
        index->max_level = -1;
        index->max_neighbors = (size_t)M;
        index->ef_construction = (size_t)efConstruction;
        index->level_scale = 1.0 / log((double)M);
        index->random_state = seed;
        index->neighbour_mode = mode;
    }
    return index;
}

static void node_free(Node *node)
{
    if (!node->layers) {
        return;
    }
    for (int layer = 0; layer <= node->level; ++layer) {
        free(node->layers[layer].ids);
    }
    free(node->layers);
}

HNSWMemory hnsw_memory_usage(const HNSW *index)
{
    HNSWMemory memory = {0};
    memory.vector_bytes =
        (uint64_t)index->vectors.capacity * index->vectors.dim * sizeof(float);
    for (size_t i = 0; i < index->vectors.count; ++i) {
        const Node *node = &index->nodes[i];
        for (int layer = 0; layer <= node->level; ++layer) {
            const Neighbors *links = &node->layers[layer];
            memory.link_bytes += (uint64_t)links->capacity * sizeof(*links->ids);
        }
    }
    return memory;
}

void hnsw_free(HNSW *index)
{
    if (!index) {
        return;
    }
    for (size_t i = 0; i < index->vectors.count; ++i) {
        node_free(&index->nodes[i]);
    }
    free(index->nodes);
    free(index->visited);
    free(index->entry_buffer);
    free(index->prune_buffer);
    free(index->normalized_query);
    free(index->deleted);
    vector_store_free(&index->vectors);
    heap_free(&index->candidates);
    heap_free(&index->results);
    free(index);
}

int hnsw_reserve_nodes(HNSW *index, size_t needed)
{
    if (needed > index->node_capacity) {
        Node *nodes = array_grow(index->nodes, &index->node_capacity, needed, sizeof(*nodes));
        if (!nodes) {
            return 0;
        }
        index->nodes = nodes;
    }
    if (needed > index->visited_capacity) {
        size_t old = index->visited_capacity;
        uint32_t *visited = array_grow(index->visited, &index->visited_capacity, needed,
                                       sizeof(*visited));
        if (!visited) {
            return 0;
        }
        index->visited = visited;
        memset(visited + old, 0, (index->visited_capacity - old) * sizeof(*visited));
    }
    return 1;
}

int hnsw_reserve_neighbors(Neighbors *links, size_t needed)
{
    if (needed <= links->capacity) {
        return 1;
    }
    int32_t *ids = array_grow(links->ids, &links->capacity, needed, sizeof(*ids));
    if (!ids) {
        return 0;
    }
    links->ids = ids;
    return 1;
}

SEARCH_INLINE int greedy_descent(HNSW *index, const float *query, int bottom, HeapItem *entry,
                                 SearchStats *stats, Trace *trace)
{
    int id = index->entry_point;
    *entry = (HeapItem){id, distance_to_node(index, query, id)};
    record_step(trace, index->max_level, *entry, TRACE_ENTRY, -1);
    if (stats) {
        ++stats->distance_computations;
    }
    for (int layer = index->max_level; layer > bottom; --layer) {
        if (!search_layer_impl(index, query, entry, 1, 1, layer, stats, trace, 0)) {
            return 0;
        }
        *entry = *heap_peek(&index->results);
        record_step(trace, layer - 1, *entry, TRACE_DROP_LAYER, -1);
    }
    return 1;
}

static void select_neighbors(const HNSW *index, const HeapItem *ordered, size_t count,
                             Neighbors *links, size_t limit)
{
    int32_t *selected = links->ids;
    if (index->neighbour_mode == NEIGHBOUR_SIMPLE) {
        for (size_t i = 0; i < limit; ++i) {
            selected[i] = ordered[i].id;
        }
        links->count = limit;
        return;
    }

    size_t used = 0;
    for (size_t i = 0; i < count && used < limit; ++i) {
        HeapItem candidate = ordered[i];
        const float *vector = vector_store_at(&index->vectors, (size_t)candidate.id);
        size_t j = 0;
        /* The base must be strictly closer to this candidate than each selected node. */
        while (j < used && candidate.distance < distance_to_node(index, vector, selected[j])) {
            ++j;
        }
        if (j == used) {
            selected[used++] = candidate.id;
        }
    }
    /* keepPrunedConnections adds the closest rejected candidates in the same order. */
    for (size_t i = 0; i < count && used < limit; ++i) {
        int32_t id = ordered[i].id;
        size_t j = 0;
        while (j < used && selected[j] != id) {
            ++j;
        }
        if (j == used) {
            selected[used++] = id;
        }
    }
    links->count = used;
}

static int compare_neighbors(const void *left, const void *right)
{
    return heap_item_compare(*(const HeapItem *)left, *(const HeapItem *)right);
}

int hnsw_graph_valid(const HNSW *index)
{
    size_t n = index->vectors.count;
    int entry = index->entry_point;
    if (n == 0) {
        return entry == -1 && index->max_level == -1;
    }
    if (entry < 0 || (size_t)entry >= n || index->max_level < 0 ||
        index->nodes[entry].level != index->max_level) {
        return 0;
    }
    for (size_t id = 0; id < n; ++id) {
        const Node *node = &index->nodes[id];
        if (!node->layers || node->level < 0 || node->level > index->max_level) {
            return 0;
        }
        for (int layer = 0; layer <= node->level; ++layer) {
            const Neighbors *links = &node->layers[layer];
            if (links->count > hnsw_degree_limit(index, layer) || links->count > links->capacity ||
                (links->count && !links->ids)) {
                return 0;
            }
            for (size_t i = 0; i < links->count; ++i) {
                int32_t other = links->ids[i];
                if (other < 0 || (size_t)other >= n || (size_t)other == id ||
                    index->nodes[other].level < layer) {
                    return 0;
                }
                for (size_t j = 0; j < i; ++j) {
                    if (links->ids[j] == other) {
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

static void prune_neighbors(HNSW *index, int32_t id, Neighbors *links, size_t limit)
{
    const float *base = vector_store_at(&index->vectors, (size_t)id);
    HeapItem *ordered = index->prune_buffer;
    for (size_t i = 0; i < links->count; ++i) {
        int32_t neighbor = links->ids[i];
        ordered[i] = (HeapItem){neighbor, distance_to_node(index, base, neighbor)};
    }
    qsort(ordered, links->count, sizeof(*ordered), compare_neighbors);
    select_neighbors(index, ordered, links->count, links, limit);
}

static int prepare_insertion(HNSW *index, Node *node, const float *vector, size_t old_count)
{
    size_t ef = index->ef_construction < old_count ? index->ef_construction : old_count;
    HeapItem *entries = array_grow(index->entry_buffer, &index->entry_capacity, ef,
                                   sizeof(*entries));
    if (!entries) {
        return 0;
    }
    index->entry_buffer = entries;
    HeapItem entry;
    if (!greedy_descent(index, vector, node->level, &entry, NULL, NULL)) {
        return 0;
    }
    entries[0] = entry;
    size_t count = 1;
    int top = node->level < index->max_level ? node->level : index->max_level;
    for (int layer = top; layer >= 0; --layer) {
        if (!search_layer(index, vector, entries, count, ef, layer, NULL)) {
            return 0;
        }
        count = index->results.count;
        for (size_t i = count; i > 0; --i) {
            heap_pop(&index->results, &entries[i - 1]);
        }
        Neighbors *links = &node->layers[layer];
        size_t limit = index->max_neighbors < count ? index->max_neighbors : count;
        if (!hnsw_reserve_neighbors(links, limit)) {
            return 0;
        }
        select_neighbors(index, entries, count, links, limit);
        for (size_t i = 0; i < links->count; ++i) {
            Neighbors *reverse = &index->nodes[links->ids[i]].layers[layer];
            size_t needed = reverse->count + 1;
            if (!hnsw_reserve_neighbors(reverse, needed)) {
                return 0;
            }
            if (needed > hnsw_degree_limit(index, layer)) {
                HeapItem *buffer = array_grow(index->prune_buffer, &index->prune_capacity,
                                              needed, sizeof(*buffer));
                if (!buffer) {
                    return 0;
                }
                index->prune_buffer = buffer;
            }
        }
        /* Keep the full result set as entry points for the layer below. */
    }
    return 1;
}

int hnsw_insert(HNSW *index, const float *vector)
{
    if (!index || !vector || index->vectors.count >= INT32_MAX) {
        return -1;
    }
    int32_t id = (int32_t)index->vectors.count;
    if (!hnsw_reserve_nodes(index, (size_t)id + 1) ||
        !vector_store_append(&index->vectors, vector)) {
        return -1;
    }
    uint32_t next_seed = index->random_state;
    int level = (int)floor(-log(random_open_unit(&next_seed)) * index->level_scale);
    Node node = {.level = level, .layers = calloc((size_t)level + 1, sizeof(Neighbors))};
    const float *stored = vector_store_at(&index->vectors, (size_t)id);
    if (!node.layers || (id > 0 && !prepare_insertion(index, &node, stored, (size_t)id))) {
        node_free(&node);
        --index->vectors.count;
        return -1;
    }

    /* All allocations succeeded. Existing links can now be changed safely. */
    index->nodes[id] = node;
    for (int layer = 0; layer <= level; ++layer) {
        Neighbors links = node.layers[layer];
        size_t limit = hnsw_degree_limit(index, layer);
        for (size_t i = 0; i < links.count; ++i) {
            int32_t neighbor = links.ids[i];
            Neighbors *reverse = &index->nodes[neighbor].layers[layer];
            reverse->ids[reverse->count++] = id;
            if (reverse->count > limit) {
                prune_neighbors(index, neighbor, reverse, limit);
            }
        }
    }
    if (level > index->max_level) {
        index->max_level = level;
        index->entry_point = id;
    }
    index->random_state = next_seed;
    return id;
}

SEARCH_INLINE int search_impl(HNSW *index, const float *query, int k, int efSearch, int *out_ids,
                              float *out_dists, SearchStats *stats, Trace *trace)
{
    double start = stats ? timer_us() : 0.0;
    if (stats) {
        *stats = (SearchStats){0};
    }
    if (!index || !query || k < 0 || efSearch <= 0) {
        return -1;
    }
    size_t n = index->vectors.count;
    if (k == 0 || n == 0) {
        return 0;
    }
    if (!out_ids || !out_dists) {
        return -1;
    }
    size_t dim = index->vectors.dim;
    if (index->vectors.metric == METRIC_COSINE) {
        if (!index->normalized_query) {
            index->normalized_query = malloc(dim * sizeof(float));
        }
        if (!vector_normalize(index->normalized_query, query, dim)) {
            return -1;
        }
        query = index->normalized_query;
    } else if (!vector_is_finite(query, dim)) {
        return -1;
    }
    size_t live = n - index->deleted_count;
    if (live == 0) {
        return 0;
    }
    size_t limit = (size_t)k < live ? (size_t)k : live;
    size_t ef = (size_t)efSearch > limit ? (size_t)efSearch : limit;
    if (ef > n) {
        ef = n;
    }
    HeapItem entry;
    if (!greedy_descent(index, query, 0, &entry, stats, trace) ||
        !search_layer_impl(index, query, &entry, 1, ef, 0, stats, trace, 1)) {
        return -1;
    }
    Heap *results = &index->results;
    if (limit > results->count) {
        limit = results->count;
    }
    HeapItem item;
    while (results->count > limit) {
        heap_pop(results, &item);
    }
    for (size_t i = limit; i > 0; --i) {
        heap_pop(results, &item);
        out_ids[i - 1] = item.id;
        out_dists[i - 1] = item.distance;
    }
    if (trace) {
        for (size_t i = 0; i < limit; ++i) {
            record_step(trace, 0, (HeapItem){out_ids[i], out_dists[i]}, TRACE_RESULT, -1);
        }
    }
    if (stats) {
        stats->time_us = timer_us() - start;
    }
    return (int)limit;
}

int hnsw_search(HNSW *index, const float *query, int k, int efSearch, int *out_ids,
                float *out_dists, SearchStats *stats)
{
    return search_impl(index, query, k, efSearch, out_ids, out_dists, stats, NULL);
}

int hnsw_search_trace(HNSW *index, const float *query, int k, int efSearch, int *out_ids,
                      float *out_dists, SearchStats *stats, TraceStep *trace, int trace_cap,
                      int *trace_len, int *truncated)
{
    if (!trace_len || !truncated) {
        return -1;
    }
    *trace_len = 0;
    *truncated = 0;
    if (trace_cap < 0 || (trace_cap > 0 && !trace)) {
        return -1;
    }
    Trace recording = {.steps = trace, .cap = trace_cap};
    int count = search_impl(index, query, k, efSearch, out_ids, out_dists, stats, &recording);
    *trace_len = recording.length;
    *truncated = recording.truncated;
    return count;
}

int hnsw_get_neighbours(const HNSW *index, int node_id, int layer, int *out_ids, int max_out)
{
    if (!index || node_id < 0 || (size_t)node_id >= index->vectors.count ||
        layer < 0 || max_out < 0 || (!out_ids && max_out > 0)) {
        return -1;
    }
    const Node *node = &index->nodes[node_id];
    if (layer > node->level) {
        return 0;
    }
    const Neighbors *links = &node->layers[layer];
    if (!out_ids) {
        return (int)links->count;
    }
    int count = (size_t)max_out < links->count ? max_out : (int)links->count;
    for (int i = 0; i < count; ++i) {
        out_ids[i] = links->ids[i];
    }
    return count;
}

int hnsw_mark_deleted(HNSW *index, int node_id)
{
    if (!index || node_id < 0 || (size_t)node_id >= index->vectors.count) {
        return -1;
    }
    if ((size_t)node_id >= index->deleted_capacity) {
        /* Grow to cover every current node; new slots start as not deleted. */
        size_t old = index->deleted_capacity;
        uint8_t *flags = array_grow(index->deleted, &index->deleted_capacity,
                                    index->vectors.count, sizeof(*flags));
        if (!flags) {
            return -1;
        }
        memset(flags + old, 0, index->deleted_capacity - old);
        index->deleted = flags;
    }
    if (index->deleted[node_id]) {
        return 0;
    }
    index->deleted[node_id] = 1;
    ++index->deleted_count;
    return 1;
}

int hnsw_is_deleted(const HNSW *index, int node_id)
{
    if (!index || node_id < 0 || (size_t)node_id >= index->vectors.count) {
        return -1;
    }
    return hnsw_node_deleted(index, node_id);
}

int hnsw_get_deleted_count(const HNSW *index)
{
    return index ? (int)index->deleted_count : -1;
}

int hnsw_get_max_level(const HNSW *index)
{
    return index ? index->max_level : -1;
}

int hnsw_get_node_level(const HNSW *index, int node_id)
{
    if (!index || node_id < 0 || (size_t)node_id >= index->vectors.count) {
        return -1;
    }
    return index->nodes[node_id].level;
}

int hnsw_get_count(const HNSW *index)
{
    return index ? (int)index->vectors.count : -1;
}

int hnsw_get_dim(const HNSW *index)
{
    return index ? (int)index->vectors.dim : -1;
}
