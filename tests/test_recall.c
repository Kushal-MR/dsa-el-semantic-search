/* Tests full-index insertion, both metrics, and recall against the exact scan. */
#include "benchmark_data.h"
#include "bruteforce.h"
#include "hnsw_internal.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void test_neighbour_selection(void)
{
    const float rows[] = {0.9f, 1.0f, -1.1f, 0.0f};
    assert(!hnsw_create_with_mode(1, METRIC_L2, 2, 8, 42, (NeighbourMode)-1));
    HNSW *heuristic = hnsw_create(1, METRIC_L2, 2, 8, 42);
    HNSW *simple = hnsw_create_with_mode(1, METRIC_L2, 2, 8, 42, NEIGHBOUR_SIMPLE);
    assert(heuristic && simple);
    for (int i = 0; i < 4; ++i) {
        assert(hnsw_insert(heuristic, &rows[i]) == i);
        assert(hnsw_insert(simple, &rows[i]) == i);
    }
    const Neighbors *diverse = &heuristic->nodes[3].layers[0];
    const Neighbors *closest = &simple->nodes[3].layers[0];
    assert(diverse->count == 2 && diverse->ids[0] == 0 && diverse->ids[1] == 2);
    assert(closest->count == 2 && closest->ids[0] == 0 && closest->ids[1] == 1);
    hnsw_free(simple);
    hnsw_free(heuristic);
}

static void test_cosine_index(void)
{
    const float rows[][2] = {{4, 0}, {0, 3}, {-2, 0}, {1, 1}, {0, 0}, {8, 0}};
    const float query[] = {7, 0};
    const float invalid[] = {NAN, 0};
    const int n = (int)(sizeof(rows) / sizeof(*rows));
    int ids[6], exact_ids[6];
    float scores[6], exact_scores[6];
    assert(!hnsw_create(2, METRIC_L2, 1, 4, 0));
    assert(!hnsw_create(2, METRIC_L2, 4, 3, 0));
    assert(!hnsw_create(0, METRIC_L2, 4, 8, 0));
    HNSW *index = hnsw_create(2, METRIC_COSINE, 4, 16, 0);
    assert(index);
    assert(hnsw_search(index, query, 3, 3, NULL, NULL, NULL) == 0);
    for (int i = 0; i < n; ++i) {
        assert(hnsw_insert(index, invalid) == -1);
        assert(hnsw_insert(index, rows[i]) == i);
    }
    SearchStats stats;
    assert(hnsw_search(index, query, n + 3, 1, ids, scores, &stats) == n);
    assert(bruteforce_search(&rows[0][0], n, 2, METRIC_COSINE, query, n,
                             exact_ids, exact_scores, NULL) == n);
    for (int i = 0; i < n; ++i) {
        assert(ids[i] == exact_ids[i]);
        assert(fabsf(scores[i] - exact_scores[i]) < 1e-6f);
    }
    assert(stats.distance_computations >= (uint64_t)n);
    assert(stats.nodes_visited >= stats.distance_computations);
    assert(hnsw_search(index, invalid, 2, 2, ids, scores, NULL) == -1);
    assert(hnsw_search(index, query, 2, 2, ids, scores, NULL) == 2);
    assert(ids[0] == 0 && ids[1] == 5);
    hnsw_free(index);
}

static void test_graph_links(NeighbourMode mode)
{
    enum {N = 256, DIM = 8, M = 4};
    HNSW *index = hnsw_create_with_mode(DIM, METRIC_L2, M, 32, 42, mode);
    float row[DIM];
    uint32_t seed = 12345;
    assert(index);
    for (int i = 0; i < N; ++i) {
        fill_random_vectors(row, DIM, &seed);
        assert(hnsw_insert(index, row) == i);
    }
    assert(index->max_level > 0);
    assert(hnsw_graph_valid(index));
    for (int layer = 0; layer <= 1; ++layer) {
        int id = index->entry_point;
        Neighbors *links = &index->nodes[id].layers[layer];
        assert(links->count >= 2);
        int32_t original = links->ids[1];
        const int32_t invalid[] = {links->ids[0], id, -1, N};
        for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
            links->ids[1] = invalid[i];
            assert(!hnsw_graph_valid(index));
        }
        links->ids[1] = original;
        if (layer > 0) {
            int other = 0;
            while (index->nodes[other].level > 0) {
                ++other;
            }
            links->ids[1] = other;
            assert(!hnsw_graph_valid(index));
            links->ids[1] = original;
        }
        size_t count = links->count, capacity = links->capacity;
        links->count = links->capacity = (layer == 0 ? 2 * M : M) + 1;
        assert(!hnsw_graph_valid(index));
        links->count = count;
        links->capacity = capacity;
    }
    assert(hnsw_graph_valid(index));
    hnsw_free(index);
}

static void test_recall(int dim, int ef)
{
    enum {N = 10000, QUERIES = 100, K = 10, M = 24, EF_CONSTRUCTION = 128};
    float *vectors = malloc((size_t)N * (size_t)dim * sizeof(*vectors));
    float *query = malloc((size_t)dim * sizeof(*query));
    HNSW *index = hnsw_create(dim, METRIC_L2, M, EF_CONSTRUCTION, 42);
    assert(vectors && query && index);
    uint32_t seed = 12345;
    fill_random_vectors(vectors, (size_t)N * (size_t)dim, &seed);
    for (int i = 0; i < N; ++i) {
        assert(hnsw_insert(index, vectors + (size_t)i * (size_t)dim) == i);
    }
    assert(hnsw_graph_valid(index));
    int hits = 0;
    for (int i = 0; i < QUERIES; ++i) {
        fill_random_vectors(query, (size_t)dim, &seed);
        int exact[K], approximate[K];
        float exact_dists[K], approximate_dists[K];
        SearchStats stats;
        assert(bruteforce_search(vectors, N, dim, METRIC_L2, query, K,
                                 exact, exact_dists, NULL) == K);
        assert(hnsw_search(index, query, K, ef, approximate, approximate_dists, &stats) == K);
        assert(stats.distance_computations > 0 && stats.nodes_visited >= stats.distance_computations);
        for (int j = 0; j < K; ++j) {
            int id = approximate[j];
            assert(id >= 0 && id < N);
            assert(approximate_dists[j] ==
                   distance_l2(query, vectors + (size_t)id * (size_t)dim, (size_t)dim));
            if (j > 0) {
                assert(heap_item_compare((HeapItem){approximate[j - 1], approximate_dists[j - 1]},
                                         (HeapItem){id, approximate_dists[j]}) < 0);
            }
        }
        hits += count_hits(exact, K, approximate, K);
    }
    printf("%dD: recall@10 %.3f (N=%d, queries=%d, efSearch=%d)\n",
           dim, (double)hits / (QUERIES * K), N, QUERIES, ef);
    assert(hits * 100 >= 95 * QUERIES * K);
    hnsw_free(index);
    free(query);
    free(vectors);
}

int main(void)
{
    test_neighbour_selection();
    test_graph_links(NEIGHBOUR_SIMPLE);
    test_graph_links(NEIGHBOUR_HEURISTIC);
    puts("graph links passed in both modes (degree caps, duplicates, self-links, and IDs)");
    test_cosine_index();
    test_recall(2, 32);
    test_recall(128, 128);
    return 0;
}
