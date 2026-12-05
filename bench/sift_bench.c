/* Benchmarks the official TexMex SIFT1M binary files using the existing C index. */
#include "bruteforce.h"
#include "hnsw_internal.h"
#include "timer.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DIM = 128, K = 10, QUERIES = 1000, VERIFY = 100, GT_WIDTH = 100,
       FULL_BASE = 1000000, FULL_QUERIES = 10000, M = 16, EF_CONSTRUCTION = 200 };
static const uint32_t seed = 42;
static const int widths[] = {16, 32, 64, 128, 192, 256, 512};

typedef struct {
    float queries[QUERIES][DIM];
    int shipped[QUERIES][K];
    int exact[QUERIES][K];
} Workload;

typedef struct {
    double evals;
    double us;
    double recall;
} Row;

static uint32_t le32(const unsigned char *data)
{
    return (uint32_t)data[0] | (uint32_t)data[1] << 8 |
           (uint32_t)data[2] << 16 | (uint32_t)data[3] << 24;
}

static int read_row(FILE *file, int width, unsigned char *record)
{
    size_t size = ((size_t)width + 1) * 4;
    return fread(record, 1, size, file) == size && le32(record) == (uint32_t)width;
}

static int read_fvec(FILE *file, float *vector)
{
    unsigned char record[(DIM + 1) * 4];
    if (!read_row(file, DIM, record)) {
        return 0;
    }
    for (int i = 0; i < DIM; ++i) {
        uint32_t bits = le32(record + (i + 1) * 4);
        memcpy(&vector[i], &bits, sizeof(bits));
    }
    return 1;
}

static int read_ivec(FILE *file, int *ids)
{
    unsigned char record[(GT_WIDTH + 1) * 4];
    if (!read_row(file, GT_WIDTH, record)) {
        return 0;
    }
    for (int i = 0; i < GT_WIDTH; ++i) {
        uint32_t id = le32(record + (i + 1) * 4);
        if (id >= FULL_BASE) {
            return 0;
        }
        if (i < K) {
            for (int j = 0; j < i; ++j) {
                if (ids[j] == (int)id) {
                    return 0;
                }
            }
            ids[i] = (int)id;
        }
    }
    return 1;
}

static FILE *open_dataset(const char *folder, const char *name, int count, int width)
{
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", folder, name) >= (int)sizeof(path)) {
        fprintf(stderr, "Dataset path too long: %s\n", folder);
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return NULL;
    }
    long expected = (long)count * (width + 1) * 4;
    if (fseek(file, 0, SEEK_END) != 0 || ftell(file) != expected ||
        fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "%s: expected exactly %ld bytes\n", path, expected);
        fclose(file);
        return NULL;
    }
    printf("%s: %ld bytes, %d rows, width %d\n", name, expected, count, width);
    return file;
}

static int load_queries(Workload *data, const char *folder, int full)
{
    FILE *file = open_dataset(folder, "sift_query.fvecs", FULL_QUERIES, DIM);
    if (!file) {
        return 0;
    }
    for (int q = 0; q < QUERIES; ++q) {
        if (!read_fvec(file, data->queries[q])) {
            fprintf(stderr, "Invalid query row %d\n", q);
            fclose(file);
            return 0;
        }
    }
    fclose(file);
    if (!full) {
        return 1;
    }
    file = open_dataset(folder, "sift_groundtruth.ivecs", FULL_QUERIES, GT_WIDTH);
    if (!file) {
        return 0;
    }
    for (int q = 0; q < QUERIES; ++q) {
        if (!read_ivec(file, data->shipped[q])) {
            fprintf(stderr, "Invalid ground-truth row %d\n", q);
            fclose(file);
            return 0;
        }
    }
    fclose(file);
    return 1;
}

static HNSW *build_index(const char *folder, int n, double *seconds)
{
    FILE *base = open_dataset(folder, "sift_base.fvecs", FULL_BASE, DIM);
    if (!base) {
        return NULL;
    }
    double start = timer_us();
    HNSW *index = hnsw_create_with_mode(DIM, METRIC_L2, M, EF_CONSTRUCTION,
                                       seed, NEIGHBOUR_HEURISTIC);
    // Reserve once before streaming rows. The index owns the only base matrix.
    if (!index || !vector_store_reserve(&index->vectors, (size_t)n) ||
        !hnsw_reserve_nodes(index, (size_t)n)) {
        fprintf(stderr, "Could not reserve the index for %d vectors\n", n);
        hnsw_free(index);
        fclose(base);
        return NULL;
    }
    for (int id = 0; id < n; ++id) {
        float vector[DIM];
        if (!read_fvec(base, vector) || hnsw_insert(index, vector) != id) {
            fprintf(stderr, "Failed to read or insert base row %d\n", id);
            hnsw_free(index);
            fclose(base);
            return NULL;
        }
        if ((id + 1) % 50000 == 0) {
            printf("Build progress: %d/%d inserts, %.2f s\n", id + 1, n,
                   (timer_us() - start) / 1e6);
        }
    }
    *seconds = (timer_us() - start) / 1e6;
    fclose(base);
    return index;
}

static int overlap(const int *left, const int *right)
{
    int matches = 0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            if (left[i] == right[j]) {
                ++matches;
                break;
            }
        }
    }
    return matches;
}

static int run_exact(const HNSW *index, Workload *data, int n, Row *baseline)
{
    int verified = 0;
    int tied = 0;
    for (int q = 0; q < QUERIES; ++q) {
        float distances[K];
        SearchStats stats;
        const float *query = data->queries[q];
        if (bruteforce_search(index->vectors.data, n, DIM, METRIC_L2, query, K,
                             data->exact[q], distances, &stats) != K) {
            fprintf(stderr, "Brute force failed for query %d\n", q);
            return 0;
        }
        baseline->evals += (double)stats.distance_computations / QUERIES;
        baseline->us += stats.time_us / QUERIES;
        if (n == FULL_BASE && q < VERIFY) {
            if (overlap(data->shipped[q], data->exact[q]) == K) {
                ++verified;
            } else {
                // An equal top-k distance multiset permits only ties at the cutoff.
                int distance_matched[K] = {0};
                int matches = 0;
                for (int i = 0; i < K; ++i) {
                    const float *vector = vector_store_at(&index->vectors, data->shipped[q][i]);
                    float shipped_dist = distance_l2(vector, query, DIM);
                    for (int j = 0; j < K; ++j) {
                        if (!distance_matched[j] && shipped_dist == distances[j]) {
                            distance_matched[j] = 1;
                            ++matches;
                            break;
                        }
                    }
                }
                if (matches != K) {
                    fprintf(stderr, "Ground truth did not match exact top-%d for query %d\n", K, q);
                    return 0;
                }
                ++tied;
            }
        }
        if ((q + 1) % 100 == 0) {
            printf("Exact progress: %d/%d queries\n", q + 1, QUERIES);
        }
    }
    if (n == FULL_BASE) {
        printf("Ground truth verification: %d/%d identical top-%d ID sets; "
               "%d tie-equivalent sets\n", verified, VERIFY, K, tied);
    }
    baseline->recall = 1.0;
    return 1;
}

static int run_hnsw(HNSW *index, const Workload *data, int n, int ef, Row *row)
{
    int matches = 0;
    for (int q = 0; q < QUERIES; ++q) {
        int ids[K];
        float distances[K];
        SearchStats stats;
        if (hnsw_search(index, data->queries[q], K, ef, ids, distances, &stats) != K) {
            fprintf(stderr, "HNSW failed for query %d at efSearch=%d\n", q, ef);
            return 0;
        }
        matches += overlap(ids, n == FULL_BASE ? data->shipped[q] : data->exact[q]);
        row->evals += (double)stats.distance_computations / QUERIES;
        row->us += stats.time_us / QUERIES;
    }
    row->recall = (double)matches / (QUERIES * K);
    return 1;
}

static int write_report(const char *path, int n, double build_s, HNSWMemory memory,
                        const Row *rows, size_t count)
{
    FILE *csv = fopen(path, "w");
    if (!csv) {
        perror(path);
        return 0;
    }
    uint64_t used = (uint64_t)n * DIM * sizeof(float);
    printf("Build %.6f s | vectors used %.3f MB | links %.3f MB | total %.3f MB\n",
           build_s, used / 1e6, memory.link_bytes / 1e6, (used + memory.link_bytes) / 1e6);
    printf("%-12s %8s %10s %14s %14s\n", "Method", "efSearch", "Recall@10", "Evals/query", "us/query");
    fprintf(csv, "dataset,n,dim,metric,m,ef_construction,neighbour_mode,seed,queries,k,"
                 "ground_truth,method,ef_search,recall_at_10,avg_evaluations_per_query,"
                 "avg_us_per_query,build_s,vector_used_bytes,link_bytes,total_index_bytes\n");
    for (size_t i = 0; i < count; ++i) {
        char ef[16] = "";
        if (i) {
            snprintf(ef, sizeof(ef), "%d", widths[i - 1]);
        }
        const char *method = i ? "HNSW" : "brute_force";
        printf("%-12s %8s %9.2f%% %14.2f %14.3f\n",
               method, i ? ef : "-", rows[i].recall * 100.0, rows[i].evals, rows[i].us);
        fprintf(csv, "sift1m,%d,%d,l2,%d,%d,heuristic,%" PRIu32 ",%d,%d,%s,%s,%s,"
                     "%.6f,%.3f,%.6f,%.6f,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                n, DIM, M, EF_CONSTRUCTION, seed, QUERIES, K,
                n == FULL_BASE ? "shipped" : "brute_force_prefix", method, ef, rows[i].recall,
                rows[i].evals, rows[i].us, build_s, used, memory.link_bytes, used + memory.link_bytes);
    }
    int ok = !ferror(csv);
    if (fclose(csv) != 0 || !ok) {
        fprintf(stderr, "Could not finish writing %s\n", path);
        return 0;
    }
    printf("CSV: %s\n", path);
    return 1;
}

int main(int argc, char **argv)
{
    _Static_assert(sizeof(float) == 4, "fvecs requires 32-bit float");
    if (argc != 4 || (strcmp(argv[2], "100000") && strcmp(argv[2], "1000000"))) {
        fprintf(stderr, "Usage: %s DATASET_FOLDER {100000|1000000} OUTPUT_CSV\n", argv[0]);
        return EXIT_FAILURE;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    int n = atoi(argv[2]);
    int full = n == FULL_BASE;
    printf("SIFT1M N=%d dim=%d metric=L2 M=%d efConstruction=%d seed=%" PRIu32
           " neighbour=heuristic queries=%d k=%d\n", n, DIM, M, EF_CONSTRUCTION, seed, QUERIES, K);
    puts(full ? "Recall reference: shipped full-base ground truth"
              : "Recall reference: exact brute force over the first 100,000 base vectors");
    Workload *data = malloc(sizeof(*data));
    double build_s;
    if (!data || !load_queries(data, argv[1], full)) {
        free(data);
        return EXIT_FAILURE;
    }
    HNSW *index = build_index(argv[1], n, &build_s);
    if (!index) {
        free(data);
        return EXIT_FAILURE;
    }
    HNSWMemory memory = hnsw_memory_usage(index);
    Row rows[1 + sizeof(widths) / sizeof(widths[0])] = {0};
    int ok = run_exact(index, data, n, &rows[0]);
    for (size_t i = 0; ok && i < sizeof(widths) / sizeof(widths[0]); ++i) {
        ok = run_hnsw(index, data, n, widths[i], &rows[i + 1]);
    }
    if (ok) {
        ok = write_report(argv[3], n, build_s, memory, rows, sizeof(rows) / sizeof(rows[0]));
    }
    hnsw_free(index);
    free(data);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
