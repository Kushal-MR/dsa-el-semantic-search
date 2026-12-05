/* Tests tombstone deletion: deleted nodes never appear in results, the graph
   still routes through them, and recall over the live nodes stays high. */
#include "bruteforce.h"
#include "hnsw.h"
#include "random.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 3000, DIM = 32, K = 10, QUERIES = 200 };

static void fill(float *rows, int count, uint32_t *state)
{
    for (int i = 0; i < count * DIM; ++i) {
        rows[i] = (float)random_open_unit(state);
    }
}

static void test_api_edges(void)
{
    const float rows[3][2] = {{0, 0}, {1, 0}, {2, 0}};
    const float query[2] = {0, 0};
    int ids[3];
    float dists[3];
    HNSW *index = hnsw_create(2, METRIC_L2, 4, 8, 7);
    assert(index);
    assert(hnsw_mark_deleted(index, 0) == -1);          /* empty index */
    for (int i = 0; i < 3; ++i) {
        assert(hnsw_insert(index, rows[i]) == i);
    }
    assert(hnsw_mark_deleted(index, -1) == -1);
    assert(hnsw_mark_deleted(index, 3) == -1);
    assert(hnsw_is_deleted(index, 0) == 0);
    assert(hnsw_mark_deleted(index, 0) == 1);
    assert(hnsw_mark_deleted(index, 0) == 0);           /* already deleted */
    assert(hnsw_is_deleted(index, 0) == 1 && hnsw_get_deleted_count(index) == 1);

    /* The closest node is deleted, so the next two come back. */
    assert(hnsw_search(index, query, 3, 8, ids, dists, NULL) == 2);
    assert(ids[0] == 1 && ids[1] == 2);

    /* A node inserted after deletions starts live. */
    const float extra[2] = {0.5f, 0};
    assert(hnsw_insert(index, extra) == 3);
    assert(hnsw_is_deleted(index, 3) == 0);
    assert(hnsw_search(index, query, 1, 8, ids, dists, NULL) == 1 && ids[0] == 3);

    for (int i = 1; i < 4; ++i) {
        assert(hnsw_mark_deleted(index, i) == 1);
    }
    assert(hnsw_search(index, query, 3, 8, ids, dists, NULL) == 0);   /* all deleted */
    hnsw_free(index);
}

static void test_recall_after_deletes(void)
{
    uint32_t state = 42;
    float *rows = malloc(sizeof(float) * N * DIM);
    float *live_rows = malloc(sizeof(float) * N * DIM);
    float *queries = malloc(sizeof(float) * QUERIES * DIM);
    int *live_to_id = malloc(sizeof(int) * N);
    assert(rows && live_rows && queries && live_to_id);
    fill(rows, N, &state);
    fill(queries, QUERIES, &state);

    HNSW *index = hnsw_create(DIM, METRIC_L2, 16, 100, 42);
    assert(index);
    for (int i = 0; i < N; ++i) {
        assert(hnsw_insert(index, rows + (size_t)i * DIM) == i);
    }
    /* Delete every third node, including the entry point's neighbourhood. */
    int live = 0;
    for (int i = 0; i < N; ++i) {
        if (i % 3 == 0) {
            assert(hnsw_mark_deleted(index, i) == 1);
        } else {
            memcpy(live_rows + (size_t)live * DIM, rows + (size_t)i * DIM, sizeof(float) * DIM);
            live_to_id[live++] = i;
        }
    }
    assert(hnsw_get_deleted_count(index) == N - live);

    int found = 0;
    for (int q = 0; q < QUERIES; ++q) {
        const float *query = queries + (size_t)q * DIM;
        int ids[K], exact[K];
        float dists[K], exact_dists[K];
        assert(hnsw_search(index, query, K, 64, ids, dists, NULL) == K);
        assert(bruteforce_search(live_rows, live, DIM, METRIC_L2, query, K, exact,
                                 exact_dists, NULL) == K);
        for (int i = 0; i < K; ++i) {
            assert(ids[i] % 3 != 0);                        /* never a deleted node */
            for (int j = 0; j < K; ++j) {
                found += ids[i] == live_to_id[exact[j]];
            }
        }
    }
    double recall = (double)found / (QUERIES * K);
    printf("Deleted %d of %d nodes: recall@10 over live nodes %.3f\n", N - live, N, recall);
    assert(recall >= 0.9);
    hnsw_free(index);
    free(rows);
    free(live_rows);
    free(queries);
    free(live_to_id);
}

int main(void)
{
    test_api_edges();
    test_recall_after_deletes();
    puts("Tombstone deletion tests passed");
    return 0;
}
