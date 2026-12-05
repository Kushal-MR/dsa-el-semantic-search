/* Tests runtime dimensions, normalization, vector growth and exact top-k. */
#include "bruteforce.h"
#include "vector_store.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

static void test_distances(void)
{
    const float a[] = {3, 4, 0}, b[] = {0, 0, 5}, opposite[] = {-3, -4, 0};
    const float zero[] = {0, 0, 0}, huge[] = {FLT_MAX, FLT_MAX, 0};
    const float tiny[] = {FLT_MIN, FLT_MIN, 0}, invalid[] = {NAN, 0, 0};
    float normalized[3];
    assert(distance_l2(a, b, 3) == 50.0f);
    assert(distance_l2(a, a, 3) == 0.0f);
    assert(vector_normalize(normalized, a, 3));
    assert(fabsf(normalized[0] - 0.6f) < 1e-6f);
    assert(fabsf(normalized[1] - 0.8f) < 1e-6f);
    assert(distance_normalized(METRIC_COSINE, normalized, b, 3) == 1.0f);
    assert(distance_cosine(a, a, 3) == 0.0f);
    assert(distance_cosine(a, opposite, 3) == 2.0f);
    assert(distance_cosine(a, zero, 3) == 1.0f);
    assert(vector_normalize(normalized, zero, 3) && normalized[0] == 0.0f);
    assert(vector_normalize(normalized, huge, 3));
    assert(fabsf(normalized[0] - sqrtf(0.5f)) < 1e-6f);
    assert(vector_normalize(normalized, tiny, 3));
    assert(fabsf(normalized[0] - sqrtf(0.5f)) < 1e-6f);
    assert(!vector_normalize(normalized, invalid, 3));
}

static void test_vector_store(void)
{
    VectorStore store;
    vector_store_init(&store, 2, METRIC_L2);
    for (int i = 0; i < 257; ++i) {
        float vector[] = {(float)i, (float)-i};
        assert(vector_store_append(&store, vector));
    }
    assert(store.count == 257 && store.capacity == 512);
    for (size_t i = 0; i < store.count; ++i) {
        const float *row = vector_store_at(&store, i);
        assert(row == store.data + i * 2 && row[0] == (float)i && row[1] == -(float)i);
    }
    assert(!vector_store_append(&store, (const float[]){INFINITY, 0}));
    assert(!vector_store_reserve(&store, SIZE_MAX));
    assert(store.count == 257);
    vector_store_free(&store);

    vector_store_init(&store, 2, METRIC_COSINE);
    assert(vector_store_append(&store, (const float[]){0, 8}));
    assert(vector_store_at(&store, 0)[1] == 1.0f);
    vector_store_free(&store);
}

static void test_bruteforce(void)
{
    const float rows[] = {3, 4, 0, 1, 0, 0, 2, 0, 0, -4, 0, 0};
    const float l2_query[] = {1.5f, 0, 0}, cosine_query[] = {10, 0, 0};
    int ids[4];
    float distances[4];
    SearchStats stats;
    assert(bruteforce_search(rows, 4, 3, METRIC_L2, l2_query, 2, ids, distances, &stats) == 2);
    assert(ids[0] == 1 && ids[1] == 2 && distances[0] == 0.25f && distances[1] == 0.25f);
    assert(stats.distance_computations == 4 && stats.nodes_visited == 4 && stats.time_us >= 0);
    assert(bruteforce_search(rows, 4, 3, METRIC_COSINE, cosine_query, 8, ids, distances, NULL) == 4);
    assert(ids[0] == 1 && ids[1] == 2 && ids[2] == 0 && ids[3] == 3);
    assert(distances[0] == 0.0f && distances[3] == 2.0f);
    assert(bruteforce_search(NULL, 0, 3, METRIC_L2, l2_query, 2, NULL, NULL, &stats) == 0);
    assert(stats.distance_computations == 0);
    assert(bruteforce_search(rows, 4, 0, METRIC_L2, l2_query, 2, ids, distances, NULL) == -1);
}

int main(void)
{
    test_distances();
    test_vector_store();
    test_bruteforce();
    puts("distance, vector storage, and brute-force tests passed");
    return 0;
}
