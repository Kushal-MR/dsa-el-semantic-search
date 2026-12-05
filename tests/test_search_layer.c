/* Checks single-layer traversal using a graph with known paths and distances. */
#include "hnsw_internal.h"

#include <assert.h>
#include <stdio.h>

static void expect_result(Heap *results, int32_t id, float distance)
{
    HeapItem item;
    assert(heap_pop(results, &item) && item.id == id && item.distance == distance);
}

int main(void)
{
    /* The branch 2 -> 3 -> 4 can reach the best match via a distant node.
       A narrow search early-stops, while a wider search explores the branch. */
    float vectors[] = {3, 2.5f, 2, 10, 0, 1};
    Neighbors lists[] = {
        {.ids = (int32_t[]){1, 2}, .count = 2},
        {.ids = (int32_t[]){0}, .count = 1},
        {.ids = (int32_t[]){0, 3}, .count = 2},
        {.ids = (int32_t[]){2, 4}, .count = 2},
        {.ids = (int32_t[]){3}, .count = 1},
        {0}
    };
    Node nodes[6];
    for (int i = 0; i < 6; ++i) {
        nodes[i] = (Node){.layers = &lists[i]};
    }
    uint32_t visited[6] = {0};
    struct HNSW index = {
        .vectors = {.data = vectors, .count = 6, .dim = 1, .metric = METRIC_L2},
        .nodes = nodes,
        .visited = visited,
        .candidates = {.order = HEAP_MIN},
        .results = {.order = HEAP_MAX}
    };
    const float query[] = {0};
    const HeapItem entry = {0, 9};
    SearchStats stats = {0};
    assert(search_layer(&index, query, &entry, 1, 1, 0, &stats));
    assert(stats.nodes_visited == 4 && stats.distance_computations == 3);
    expect_result(&index.results, 2, 4);
    assert(index.results.count == 0 && visited[4] == 0);

    stats = (SearchStats){0};
    assert(search_layer(&index, query, &entry, 1, 5, 0, &stats));
    assert(stats.nodes_visited == 5 && stats.distance_computations == 4);
    expect_result(&index.results, 3, 100);
    expect_result(&index.results, 0, 9);
    expect_result(&index.results, 1, 6.25f);
    expect_result(&index.results, 2, 4);
    expect_result(&index.results, 4, 0);

    const HeapItem entries[] = {{0, 9}, {5, 1}, {0, 9}};
    index.visit_stamp = UINT32_MAX;
    visited[5] = 1;
    stats = (SearchStats){0};
    assert(search_layer(&index, query, entries, 3, 2, 0, &stats));
    assert(index.visit_stamp == 1 && stats.nodes_visited == 5 && stats.distance_computations == 3);
    expect_result(&index.results, 2, 4);
    expect_result(&index.results, 5, 1);
    heap_free(&index.candidates);
    heap_free(&index.results);
    puts("search_layer tests passed (early stop, multiple entries, cycles, and stamp rollover)");
    return 0;
}
