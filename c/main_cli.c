/* Runs repeatable vector benchmarks and reports search, build, and memory costs. */
#include "benchmark_data.h"
#include "bruteforce.h"
#include "hnsw.h"
#include "array.h"
#include "timer.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum {TOP_K = 10};

typedef struct {
    int n;
    int dim;
    int M;
    int ef_construction;
    int queries;
    Metric metric;
    NeighbourMode neighbour_mode;
    int clustered;
    uint32_t seed;
    const char *ef_values;
    const char *csv_path;
} Options;

typedef struct {
    double distances;
    double time_us;
} Totals;

typedef struct {
    const Options *options;
    FILE *table;
    FILE *csv;
    double exact_us;
    double build_us;
    HNSWMemory memory;
} Report;

static const char *metric_name(Metric metric)
{
    return metric == METRIC_L2 ? "l2" : "cosine";
}

static const char *mode_name(NeighbourMode mode)
{
    return mode == NEIGHBOUR_HEURISTIC ? "NEIGHBOUR_HEURISTIC" : "NEIGHBOUR_SIMPLE";
}

static const char *dataset_name(const Options *options)
{
    return options->clustered ? "clustered" : "uniform";
}

static void print_config(const Options *options, FILE *out)
{
    fprintf(out, "N=%d dim=%d metric=%s M=%d efConstruction=%d seed=%" PRIu32
                 " neighbour=%s queries=%d k=%d dataset=%s efSearch=%s",
            options->n, options->dim, metric_name(options->metric), options->M,
            options->ef_construction, options->seed, mode_name(options->neighbour_mode),
            options->queries, TOP_K, dataset_name(options), options->ef_values);
    if (options->clustered) {
        fprintf(out, " clusters=%d sigma/centre_spread=%.2f",
                BENCH_CLUSTERS, BENCH_CLUSTER_SIGMA_RATIO);
    }
    fputc('\n', out);
    fflush(out);
}

static void usage(FILE *out)
{
    fputs("Usage: hnsw_cli test | hnsw_cli bench [options]\n"
          "  --n N                        Number of indexed vectors (default 10000)\n"
          "  --dim D                      Vector dimensions (128)\n"
          "  --m M                        New connections per layer (16)\n"
          "  --ef-construction EF         Build search width (200)\n"
          "  --ef-search A,B,...           Query widths (16,32,64,128,192,256)\n"
          "  --queries Q                   Number of queries (1000)\n"
          "  --seed U32                    Random seed (42)\n"
          "  --metric l2|cosine            Distance metric (l2)\n"
          "  --neighbour heuristic|simple  Neighbour mode (heuristic)\n"
          "  --dataset uniform|clustered   Vector distribution (uniform)\n"
          "  --csv PATH                    Write a CSV file as well as the table\n"
          "  --csv -                       Write only CSV to stdout\n", out);
}

static int parse_unsigned(const char *text, unsigned long min, unsigned long max,
                          unsigned long *value, char **end)
{
    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    errno = 0;
    *value = strtoul(text, end, 10);
    return errno == 0 && *value >= min && *value <= max;
}

static int parse_option(Options *options, const char *flag, const char *value)
{
    if (strcmp(flag, "--metric") == 0) {
        if (strcmp(value, "l2") == 0) {
            options->metric = METRIC_L2;
        } else if (strcmp(value, "cosine") == 0) {
            options->metric = METRIC_COSINE;
        } else {
            return 0;
        }
    } else if (strcmp(flag, "--neighbour") == 0) {
        if (strcmp(value, "heuristic") == 0) {
            options->neighbour_mode = NEIGHBOUR_HEURISTIC;
        } else if (strcmp(value, "simple") == 0) {
            options->neighbour_mode = NEIGHBOUR_SIMPLE;
        } else {
            return 0;
        }
    } else if (strcmp(flag, "--dataset") == 0) {
        if (strcmp(value, "uniform") == 0) {
            options->clustered = 0;
        } else if (strcmp(value, "clustered") == 0) {
            options->clustered = 1;
        } else {
            return 0;
        }
    } else if (strcmp(flag, "--ef-search") == 0) {
        options->ef_values = value;
    } else if (strcmp(flag, "--csv") == 0) {
        options->csv_path = value;
    } else if (strcmp(flag, "--seed") == 0) {
        unsigned long number;
        char *end;
        if (!parse_unsigned(value, 0, UINT32_MAX, &number, &end) || *end != '\0') {
            return 0;
        }
        options->seed = (uint32_t)number;
    } else {
        struct {
            const char *name;
            int *destination;
        } fields[] = {
            {"--n", &options->n}, {"--dim", &options->dim}, {"--m", &options->M},
            {"--ef-construction", &options->ef_construction}, {"--queries", &options->queries}
        };
        for (size_t i = 0; i < sizeof(fields) / sizeof(*fields); ++i) {
            if (strcmp(fields[i].name, flag) == 0) {
                unsigned long number;
                char *end;
                if (!parse_unsigned(value, 1, INT_MAX, &number, &end) || *end != '\0') {
                    return 0;
                }
                *fields[i].destination = (int)number;
                return 1;
            }
        }
        return 0;
    }
    return 1;
}

static size_t parse_ef_values(const char *text, int **values)
{
    size_t count = 0, capacity = 0;
    for (;;) {
        unsigned long number;
        char *end;
        if (!parse_unsigned(text, TOP_K, INT_MAX, &number, &end) ||
            (*end != ',' && *end != '\0')) {
            return 0;
        }
        int *grown = array_grow(*values, &capacity, count + 1, sizeof(*grown));
        if (!grown) {
            return 0;
        }
        *values = grown;
        grown[count++] = (int)number;
        if (*end == '\0') {
            return count;
        }
        text = end + 1;
    }
}

static void *allocate_rows(int count, int width, size_t item_size)
{
    if ((size_t)count > SIZE_MAX / item_size / (size_t)width) {
        return NULL;
    }
    return malloc((size_t)count * (size_t)width * item_size);
}

static int measure_exact(const Options *options, const float *vectors, const float *queries,
                         int *exact_ids, Totals *totals)
{
    float dists[TOP_K];
    int warm_ids[TOP_K];
    int n = options->n, dim = options->dim;
    Metric metric = options->metric;
    if (bruteforce_search(vectors, n, dim, metric, queries, TOP_K, warm_ids, dists, NULL) != TOP_K) {
        return 0;
    }
    for (int q = 0; q < options->queries; ++q) {
        const float *query = queries + (size_t)q * (size_t)dim;
        int *ids = exact_ids + (size_t)q * TOP_K;
        SearchStats stats;
        if (bruteforce_search(vectors, n, dim, metric, query, TOP_K, ids, dists, &stats) != TOP_K) {
            return 0;
        }
        totals->distances += (double)stats.distance_computations;
        totals->time_us += stats.time_us;
    }
    return 1;
}

static int measure_hnsw(HNSW *index, const Options *options, const float *queries,
                        const int *exact_ids, int ef, Totals *totals, double *recall)
{
    int ids[TOP_K];
    float dists[TOP_K];
    if (hnsw_search(index, queries, TOP_K, ef, ids, dists, NULL) < 0) {
        return 0;
    }
    uint64_t hits = 0;
    for (int q = 0; q < options->queries; ++q) {
        const float *query = queries + (size_t)q * (size_t)options->dim;
        SearchStats stats;
        int count = hnsw_search(index, query, TOP_K, ef, ids, dists, &stats);
        if (count < 0) {
            return 0;
        }
        hits += (uint64_t)count_hits(exact_ids + (size_t)q * TOP_K, TOP_K, ids, count);
        totals->distances += (double)stats.distance_computations;
        totals->time_us += stats.time_us;
    }
    *recall = (double)hits / ((double)options->queries * TOP_K);
    return 1;
}

static double vectors_used_mb(const Options *options)
{
    return (double)options->n * options->dim * 4 / 1000000.0;
}

static void report_row(const Report *report, const char *method, int ef, double recall,
                       Totals totals)
{
    const Options *options = report->options;
    double evals = totals.distances / options->queries;
    double time_us = totals.time_us / options->queries;
    double speedup = ef == 0 ? 1.0 : (time_us > 0.0 ? report->exact_us / time_us : 0.0);
    double checked = 100.0 * evals / options->n;
    char width[16] = "-";
    if (ef > 0) {
        snprintf(width, sizeof(width), "%d", ef);
    }
    if (report->table) {
        fprintf(report->table, "%-11s %8s %9.2f%% %12.1f %12.3f %11.2fx %13.2f%%\n",
                method, width, 100.0 * recall, evals, time_us, speedup, checked);
    }
    if (report->csv) {
        fprintf(report->csv,
                "%s,%d,%.2f,%d,%d,%s,%d,%d,%" PRIu32 ",%s,%d,%d,%s,%s,"
                "%.6f,%.3f,%.3f,%.6f,%.6f,%.3f,%" PRIu64 ",%.6f,%" PRIu64 ",%" PRIu64 "\n",
                dataset_name(options), options->clustered ? BENCH_CLUSTERS : 0,
                options->clustered ? BENCH_CLUSTER_SIGMA_RATIO : 0.0,
                options->n, options->dim, metric_name(options->metric), options->M,
                options->ef_construction, options->seed, mode_name(options->neighbour_mode),
                options->queries, TOP_K, method, ef > 0 ? width : "", recall, evals,
                time_us, speedup, checked, report->build_us, report->memory.vector_bytes,
                vectors_used_mb(options), report->memory.link_bytes,
                report->memory.vector_bytes + report->memory.link_bytes);
    }
}

static int report_results(HNSW *index, const Report *report, const float *queries,
                          const int *exact_ids, Totals exact, const int *efs, size_t count)
{
    uint64_t bytes = report->memory.vector_bytes + report->memory.link_bytes;
    if (report->table) {
        fprintf(report->table,
                "Build %.3f s | index vectors + links %" PRIu64 " bytes (%.2f MiB)"
                "\n%-24s %18s %18s\n%24.6f %18.6f %18.6f\n\n",
                report->build_us / 1000000.0, bytes, (double)bytes / (1024 * 1024),
                "Vectors capacity (MB)", "Vectors used (MB)", "Links capacity (MB)",
                (double)report->memory.vector_bytes / 1000000.0,
                vectors_used_mb(report->options), (double)report->memory.link_bytes / 1000000.0);
        fprintf(report->table, "%-11s %8s %10s %12s %12s %12s %14s\n", "Method", "efSearch",
                "Recall@10", "Evals/query", "us/query", "Speedup", "% checked");
    }
    if (report->csv) {
        fputs("dataset,clusters,sigma_over_centre_spread,n,dim,metric,m,ef_construction,seed,"
              "neighbour_mode,queries,k,method,ef_search,recall_at_10,avg_evaluations_per_query,"
              "avg_query_us,speedup_vs_brute_force,dataset_checked_pct,hnsw_build_us,"
              "hnsw_vector_bytes,vectors_used_mb,hnsw_link_bytes,hnsw_index_bytes\n", report->csv);
    }
    report_row(report, "Brute force", 0, 1.0, exact);
    for (size_t i = 0; i < count; ++i) {
        Totals hnsw = {0};
        double recall;
        if (!measure_hnsw(index, report->options, queries, exact_ids, efs[i], &hnsw, &recall)) {
            return 0;
        }
        report_row(report, "HNSW", efs[i], recall, hnsw);
    }
    return 1;
}

static int generate_data(const Options *options, float *vectors, float *queries)
{
    uint32_t data_seed = options->seed;
    uint32_t query_seed = options->seed ^ UINT32_C(0x9e3779b9);
    size_t dim = (size_t)options->dim;
    if (!options->clustered) {
        fill_random_vectors(vectors, (size_t)options->n * dim, &data_seed);
        fill_random_vectors(queries, (size_t)options->queries * dim, &query_seed);
        return 1;
    }
    float *centers = allocate_rows(BENCH_CLUSTERS, options->dim, sizeof(*centers));
    if (!centers) {
        return 0;
    }
    fill_random_vectors(centers, BENCH_CLUSTERS * dim, &data_seed);
    fill_clustered_vectors(vectors, options->n, options->dim, centers, &data_seed);
    fill_clustered_vectors(queries, options->queries, options->dim, centers, &query_seed);
    free(centers);
    return 1;
}

static int benchmark(const Options *options, const int *efs, size_t ef_count)
{
    int csv_stdout = options->csv_path && strcmp(options->csv_path, "-") == 0;
    print_config(options, csv_stdout ? stderr : stdout);
    HNSW *index = NULL;
    float *vectors = allocate_rows(options->n, options->dim, sizeof(*vectors));
    float *queries = allocate_rows(options->queries, options->dim, sizeof(*queries));
    int *exact_ids = allocate_rows(options->queries, TOP_K, sizeof(*exact_ids));
    FILE *csv = NULL;
    int success = 0, output_failed;
    if (!vectors || !queries || !exact_ids || !generate_data(options, vectors, queries)) {
        fputs("Could not allocate the benchmark data.\n", stderr);
        goto cleanup;
    }
    double build_start = timer_us();
    index = hnsw_create_with_mode(options->dim, options->metric, options->M,
                                  options->ef_construction, options->seed, options->neighbour_mode);
    if (!index) {
        fputs("Could not create the HNSW index.\n", stderr);
        goto cleanup;
    }
    for (int i = 0; i < options->n; ++i) {
        if (hnsw_insert(index, vectors + (size_t)i * (size_t)options->dim) != i) {
            fprintf(stderr, "Could not insert vector %d.\n", i);
            goto cleanup;
        }
    }
    double build_us = timer_us() - build_start;
    Totals exact = {0};
    if (!measure_exact(options, vectors, queries, exact_ids, &exact)) {
        fputs("Exact search failed.\n", stderr);
        goto cleanup;
    }
    if (options->csv_path) {
        if (csv_stdout) {
            csv = stdout;
        } else {
            csv = fopen(options->csv_path, "w");
            if (!csv) {
                perror(options->csv_path);
                goto cleanup;
            }
        }
    }
    Report report = {options, csv_stdout ? NULL : stdout, csv, exact.time_us / options->queries,
                     build_us, hnsw_memory_usage(index)};
    if (!report_results(index, &report, queries, exact_ids, exact, efs, ef_count)) {
        fputs("HNSW search failed.\n", stderr);
        goto cleanup;
    }
    success = 1;

cleanup:
    output_failed = csv && ferror(csv);
    if (csv && csv != stdout && fclose(csv) == EOF) {
        output_failed = 1;
    }
    if (fflush(stdout) == EOF || ferror(stdout) || output_failed) {
        fputs("Could not finish writing benchmark results.\n", stderr);
        success = 0;
    }
    free(exact_ids);
    free(queries);
    free(vectors);
    hnsw_free(index);
    return success;
}

static int smoke_test(Metric metric)
{
    enum {N = 32, DIM = 3};
    uint32_t seed = 42;
    float vectors[N * DIM], query[DIM];
    float exact_dists[TOP_K], graph_dists[TOP_K];
    int exact[TOP_K], graph[TOP_K];
    fill_random_vectors(vectors, N * DIM, &seed);
    fill_random_vectors(query, DIM, &seed);
    HNSW *index = hnsw_create(DIM, metric, 8, N, seed);
    if (!index) {
        return 0;
    }
    int success = 1;
    for (int i = 0; i < N; ++i) {
        if (hnsw_insert(index, vectors + i * DIM) != i) {
            success = 0;
            break;
        }
    }
    if (success) {
        success = bruteforce_search(vectors, N, DIM, metric, query, TOP_K, exact, exact_dists,
                                     NULL) == TOP_K &&
                  hnsw_search(index, query, TOP_K, N, graph, graph_dists, NULL) == TOP_K;
    }
    for (int i = 0; success && i < TOP_K; ++i) {
        success = exact[i] == graph[i] && fabsf(exact_dists[i] - graph_dists[i]) < 1e-6f;
    }
    hnsw_free(index);
    return success;
}

int main(int argc, char **argv)
{
    if ((argc == 2 && strcmp(argv[1], "--help") == 0) ||
        (argc == 3 && strcmp(argv[1], "bench") == 0 && strcmp(argv[2], "--help") == 0)) {
        usage(stdout);
        return EXIT_SUCCESS;
    }
    if (argc == 2 && strcmp(argv[1], "test") == 0) {
        if (!smoke_test(METRIC_L2) || !smoke_test(METRIC_COSINE)) {
            fputs("CLI smoke test failed.\n", stderr);
            return EXIT_FAILURE;
        }
        puts("CLI smoke test passed for squared L2 and cosine.");
        return EXIT_SUCCESS;
    }
    if (argc < 2 || strcmp(argv[1], "bench") != 0) {
        usage(stderr);
        return EXIT_FAILURE;
    }
    Options options = {.n = 10000, .dim = 128, .M = 16, .ef_construction = 200, .queries = 1000,
                       .seed = 42, .metric = METRIC_L2, .ef_values = "16,32,64,128,192,256",
                       .neighbour_mode = NEIGHBOUR_HEURISTIC};
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 == argc || !parse_option(&options, argv[i], argv[i + 1])) {
            fprintf(stderr, "Invalid option or value: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    if (options.n < TOP_K || options.M < 2 || options.M > INT32_MAX / 2 ||
        options.ef_construction < options.M) {
        fputs("Require N >= 10, 2 <= M <= INT32_MAX/2, and efConstruction >= M.\n", stderr);
        return EXIT_FAILURE;
    }
    int *efs = NULL;
    size_t ef_count = parse_ef_values(options.ef_values, &efs);
    if (ef_count == 0) {
        fputs("Pass --ef-search as a comma-separated list of integers >= 10.\n", stderr);
        free(efs);
        return EXIT_FAILURE;
    }
    int success = benchmark(&options, efs, ef_count);
    free(efs);
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
