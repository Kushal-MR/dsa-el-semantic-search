/* Checks trace order, result parity, and bounded writes with full and tiny buffers. */
#include "benchmark_data.h"
#include "hnsw.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    enum {N = 512, DIM = 24, K = 10, QUERIES = 1000, CAP = 2 * N + 100};
    HNSW *index = hnsw_create(DIM, METRIC_L2, 12, 80, 42);
    uint32_t seed = 321;
    float vector[DIM], exact_dists[K], dists[K];
    int exact_ids[K], ids[K];
    assert(index && hnsw_get_count(index) == 0 && hnsw_get_max_level(index) == -1);
    for (int i = 0; i < N; ++i) {
        fill_random_vectors(vector, DIM, &seed);
        assert(hnsw_insert(index, vector) == i);
    }
    int top = hnsw_get_max_level(index);
    assert(top > 0 && hnsw_get_count(index) == N && hnsw_get_dim(index) == DIM);
    assert(hnsw_get_neighbours(index, 0, top + 1, NULL, 0) == 0);
    assert(hnsw_get_neighbours(index, N, 0, NULL, 0) < 0);
    int neighbour;
    assert(hnsw_get_neighbours(index, 0, 0, &neighbour, 1) == 1);
    assert(neighbour > 0 && neighbour < N);
    TraceStep steps[CAP];
    size_t hops = 0;
    for (int q = 0; q < QUERIES; ++q) {
        fill_random_vectors(vector, DIM, &seed);
        int ef = 16 + q % 113, count, truncated;
        SearchStats normal, traced;
        assert(hnsw_search(index, vector, K, ef, exact_ids, exact_dists, &normal) == K);
        assert(hnsw_search_trace(index, vector, K, ef, ids, dists, &traced,
                                 steps, CAP, &count, &truncated) == K);
        assert(normal.nodes_visited == traced.nodes_visited &&
               normal.distance_computations == traced.distance_computations);
        assert(memcmp(exact_ids, ids, sizeof(ids)) == 0);
        assert(memcmp(exact_dists, dists, sizeof(dists)) == 0);
        assert(!truncated && count >= K + 1 && count <= CAP);
        assert(steps[0].event == TRACE_ENTRY && steps[0].layer == top);
        int seen[N] = {0};
        float distances_by_id[N];
        int descent_node = steps[0].node_id, drops = 0;
        for (int i = 0; i < count; ++i) {
            TraceStep step = steps[i];
            assert(step.node_id >= 0 && step.node_id < N);
            assert(step.layer >= 0 && step.layer <= top);
            if (i > 0) {
                assert(step.layer <= steps[i - 1].layer);
            }
            if (step.event == TRACE_ENTRY || step.event == TRACE_RESULT ||
                step.event == TRACE_DROP_LAYER) {
                assert(step.from_id == -1);
            } else {
                assert(step.from_id >= 0 && step.from_id < N && seen[step.from_id]);
                int links[24], found = 0;
                int length = hnsw_get_neighbours(index, step.from_id, step.layer, links, 24);
                for (int j = 0; j < length; ++j) {
                    found |= links[j] == step.node_id;
                }
                assert(found);
            }
            if (step.event == TRACE_HOP) {
                assert(step.layer > 0 && step.dist < distances_by_id[step.from_id]);
                ++hops;
            }
            if (step.event == TRACE_ACCEPT && step.layer > 0) {
                descent_node = step.node_id;
            }
            if (step.event == TRACE_DROP_LAYER) {
                assert(i > 0 && step.layer == steps[i - 1].layer - 1);
                assert(step.node_id == descent_node && seen[step.node_id]);
                assert(step.dist == distances_by_id[step.node_id]);
                ++drops;
            }
            seen[step.node_id] = 1;
            distances_by_id[step.node_id] = step.dist;
            assert((step.event == TRACE_RESULT) == (i >= count - K));
            if (step.event == TRACE_RESULT) {
                int rank = i - (count - K);
                assert(step.node_id == ids[rank] && step.dist == dists[rank]);
            }
        }
        assert(drops == top);
    }
    assert(hops > 0);

    int count, truncated;
    TraceStep tiny[1];
    assert(hnsw_search_trace(index, vector, K, 128, ids, dists, NULL,
                             tiny, 1, &count, &truncated) == K);
    assert(count == 1 && truncated && tiny[0].event == TRACE_ENTRY);
    assert(hnsw_search(index, vector, K, 128, exact_ids, exact_dists, NULL) == K);
    assert(memcmp(exact_ids, ids, sizeof(ids)) == 0);
    assert(memcmp(exact_dists, dists, sizeof(dists)) == 0);
    assert(hnsw_search_trace(index, vector, K, 128, ids, dists, NULL,
                             NULL, 0, &count, &truncated) == K);
    assert(count == 0 && truncated);
    assert(hnsw_search_trace(index, vector, K, 128, ids, dists, NULL,
                             NULL, 1, &count, &truncated) < 0);
    hnsw_free(index);
    puts("Trace checks passed for 1000 queries, ordered events, real edges and bounded buffers");
    return 0;
}
