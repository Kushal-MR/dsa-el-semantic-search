/* Tests binary round trips, insertion after reload, and malformed file rejection. */
#include "benchmark_data.h"
#include "hnsw_internal.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

enum {N = 1024, DIM = 32, M = 12, K = 10, QUERIES = 1000, HEADER_BYTES = 44};

static void assert_same_graph(const HNSW *original, const HNSW *loaded)
{
    size_t n = original->vectors.count;
    assert(hnsw_graph_valid(loaded));
    assert(n == loaded->vectors.count && original->vectors.dim == loaded->vectors.dim);
    assert(original->vectors.metric == loaded->vectors.metric);
    assert(original->max_neighbors == loaded->max_neighbors);
    assert(original->ef_construction == loaded->ef_construction);
    assert(original->neighbour_mode == loaded->neighbour_mode);
    assert(original->random_state == loaded->random_state);
    assert(original->entry_point == loaded->entry_point && original->max_level == loaded->max_level);
    if (n > 0) {
        assert(memcmp(original->vectors.data, loaded->vectors.data,
                      n * original->vectors.dim * sizeof(float)) == 0);
    }
    for (size_t i = 0; i < n; ++i) {
        assert(original->nodes[i].level == loaded->nodes[i].level);
        for (int layer = 0; layer <= original->nodes[i].level; ++layer) {
            const Neighbors *a = &original->nodes[i].layers[layer];
            const Neighbors *b = &loaded->nodes[i].layers[layer];
            assert(a->count == b->count);
            if (a->count > 0) {
                assert(memcmp(a->ids, b->ids, a->count * sizeof(*a->ids)) == 0);
            }
        }
    }
}

static void test_round_trip(const char *path, Metric metric, NeighbourMode mode)
{
    HNSW *original = hnsw_create_with_mode(DIM, metric, M, 80, 42, mode);
    assert(original);
    uint32_t seed = 12345;
    float vector[DIM];
    for (int i = 0; i < N; ++i) {
        fill_random_vectors(vector, DIM, &seed);
        assert(hnsw_insert(original, vector) == i);
    }
    assert(hnsw_save(original, path));
    HNSW *loaded = hnsw_load(path);
    assert(loaded);
    assert_same_graph(original, loaded);

    const int widths[] = {16, 32, 64, 128, 192, 256};
    for (int q = 0; q < QUERIES; ++q) {
        int original_ids[K], loaded_ids[K];
        float original_dists[K], loaded_dists[K];
        int width = widths[q % (sizeof(widths) / sizeof(*widths))];
        fill_random_vectors(vector, DIM, &seed);
        assert(hnsw_search(original, vector, K, width, original_ids, original_dists, NULL) == K);
        assert(hnsw_search(loaded, vector, K, width, loaded_ids, loaded_dists, NULL) == K);
        for (int i = 0; i < K; ++i) {
            assert(original_ids[i] == loaded_ids[i]);
        }
        assert(memcmp(original_dists, loaded_dists, sizeof(original_dists)) == 0);
    }
    printf("Save/load %s + %s: identical IDs and bitwise distances for %d queries\n",
           metric == METRIC_L2 ? "L2" : "cosine",
           mode == NEIGHBOUR_HEURISTIC ? "heuristic" : "simple", QUERIES);

    for (int i = N; i < N + 16; ++i) {
        fill_random_vectors(vector, DIM, &seed);
        assert(hnsw_insert(original, vector) == i);
        assert(hnsw_insert(loaded, vector) == i);
    }
    assert_same_graph(original, loaded);
    hnsw_free(loaded);
    hnsw_free(original);
}

static void overwrite_word(const char *path, long offset, uint32_t value)
{
    FILE *file = fopen(path, "r+b");
    assert(file && fseek(file, offset, SEEK_SET) == 0);
    for (unsigned i = 0; i < 4; ++i) {
        assert(fputc((unsigned char)(value >> (8 * i)), file) != EOF);
    }
    assert(fclose(file) == 0);
}

static void test_invalid_files(const char *path)
{
    HNSW *index = hnsw_create(1, METRIC_L2, 2, 8, 42);
    assert(index);
    assert(hnsw_save(index, path));
    HNSW *empty = hnsw_load(path);
    assert(empty);
    assert_same_graph(index, empty);
    hnsw_free(empty);
    assert(hnsw_insert(index, (const float[]){1.0f}) == 0);
    assert(hnsw_insert(index, (const float[]){2.0f}) == 1);
    assert(hnsw_save(index, path));
    long first_link = HEADER_BYTES + 2 * 4 + 8;
    assert(index->nodes[0].layers[0].count == 1);
    overwrite_word(path, first_link, 2);
    assert(!hnsw_load(path));
    assert(hnsw_save(index, path));
    overwrite_word(path, first_link, 0);
    assert(!hnsw_load(path));
    assert(hnsw_save(index, path));
    overwrite_word(path, 4, 2);
    assert(!hnsw_load(path));
    assert(hnsw_save(index, path));

    FILE *file = fopen(path, "ab");
    assert(file && fwrite("junk", 1, 4, file) == 4 && fclose(file) == 0);
    assert(!hnsw_load(path));
    assert(hnsw_save(index, path));
    unsigned char header[HEADER_BYTES];
    file = fopen(path, "rb");
    assert(file && fread(header, 1, sizeof(header), file) == sizeof(header) && fclose(file) == 0);
    file = fopen(path, "wb");
    assert(file && fwrite(header, 1, sizeof(header), file) == sizeof(header) && fclose(file) == 0);
    assert(!hnsw_load(path));
    assert(remove(path) == 0 && !hnsw_load(path));
    assert(!hnsw_save(index, ""));
    hnsw_free(index);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    test_round_trip(argv[1], METRIC_L2, NEIGHBOUR_HEURISTIC);
    test_round_trip(argv[1], METRIC_COSINE, NEIGHBOUR_SIMPLE);
    test_invalid_files(argv[1]);
    puts("Persistence checks passed for empty, replaced, invalid, and truncated files");
    return 0;
}
