# Intelligent Search for Study Notes · Report notes

The local study-notes app extracts text from PDFs, HTML, Word, and PowerPoint files, embeds chunks with all-MiniLM-L6-v2, and retrieves them with a C implementation of HNSW. The benchmarks below measure the vector index separately from extraction and embedding.

## Algorithm summary

| Structure | Role |
| --- | --- |
| Layered graph | Each node has an array of layers, with a separate growable adjacency list of 32-bit IDs per layer. |
| Contiguous vector array | Stores the coordinates for ID `i` starting at `i × dim`. Capacity doubles as the index grows. |
| Candidate min-heap | Gives traversal the nearest unchecked candidate. |
| Result max-heap | Keeps the best `ef` items found so far. Its root gives the distance threshold for admitting or stopping candidates. |
| Visited stamps | A traversal increments a 32-bit stamp and writes it to each discovered node. The array is cleared if the stamp wraps. |
| Exact scan | Computes every distance and keeps the best `k` with the same max-heap implementation. |

### Insertion and search

1. Give each new node a top layer `floor(-ln(U) / ln(M))`, with seeded `U` strictly between zero and one. Every node joins layer 0. A node above the current highest layer becomes the new entry point.
2. Start at the entry point and descend with `ef=1` until reaching a layer occupied by the new node. At each layer from there down to 0, search with `efConstruction` and pass that layer’s result set into the next layer.
3. Select up to `M` links. In heuristic mode, scan nearest-first and accept a candidate only when it is closer to the new node than to every selected neighbour. Fill any remaining slots with the closest rejected candidates. Add reciprocal links, then apply the same selection rule to lists that exceed `M` above layer 0 or `2M` on layer 0. Simple mode uses the closest candidates in both places. Each overflowing list is pruned independently, so a link can remain in one direction.
4. For a query, descend through the upper layers with `ef=1`, then search layer 0 with at least `k` slots. In each layer, pop candidates in nearest-first order. Stop when the result heap is full and the closest remaining candidate is farther than its worst result. Return up to `k` results ordered by distance, then by ID.

The traversal and diversity heuristic follow [Malkov and Yashunin, Algorithms 1–5](https://arxiv.org/abs/1603.09320).

Squared L2 compares the sum of squared coordinate differences. Cosine search stores normalized vectors and ranks by `1 − dot(query, vector)` after normalizing the query. The exact cosine scan accepts raw vectors and evaluates their cosine directly.

## Parameters and complexity

- `M` controls graph connectivity and memory use. Raising it can improve recall and raises the number of links a traversal may inspect.
- `efConstruction` controls how many candidates are available when choosing links. A larger value increases build work and can improve graph quality.
- `efSearch` controls how many results the layer-0 traversal keeps while exploring. A wider search usually improves recall and increases latency. The API raises the width to at least the requested result count and caps it at the number of vectors.

A distance evaluation costs `O(d)` for `d` dimensions. An exact scan uses `N` evaluations and a size-`k` heap, with an upper bound of `O(Nd + N log k)`. HNSW descends through sparse upper layers, then explores layer 0. Query cost depends on distance evaluations and heap operations. Short paths can give roughly logarithmic search scaling, while a query can visit a linear number of nodes. Building repeats graph search, link selection, and pruning for each insertion.

The index stores `O(Nd)` coordinates and an expected `O(NM)` links across all layers. Stamps use `O(N)` storage. The two reusable heaps hold discovered candidates and at most `ef` results, respectively.

## Benchmark method

All reported benchmarks use squared L2, `M=16`, `efConstruction=200`, seed 42, `k=10`, and 1,000 queries per case. The synthetic suite sweeps `efSearch` over 16, 32, 64, 128, 192, and 256. SIFT also runs at 512. The two uniform 128D runs share vectors and queries.

The clustered runs use a mixture of 50 equally weighted centers with coordinates drawn uniformly from [0,1]. A vector is sampled by adding independent Gaussian noise to a chosen center. The noise standard deviation per coordinate is `0.1 / sqrt(12)`, or one tenth of the standard deviation of the uniform center coordinates. The two dataset sizes use the same centers and queries.

Recall@10 is the average share of reference top-ten IDs recovered. Speedup divides the mean brute-force time by the mean HNSW time. Dataset checked divides evaluations per query by `N`, counting repeat evaluations on different layers. All times are means per query unless labelled build time. Build time covers creating and filling the index.

The synthetic CSVs report allocated vector and neighbour-ID capacity. The SIFT CSVs report used vector bytes (`N × dim × 4`) and allocated neighbour-ID capacity. Both memory measures exclude index descriptors, visited stamps, heaps, and benchmark scratch buffers.

## Measured results

The tables use the checked-in Windows run results. The synthetic suite used GCC 16.1.0 at `-O2`. SIFT used x64 LLVM-MinGW Clang 23.1.7 at `-O2`.

### Uniform 2D, 10,000 vectors · heuristic

Build 0.697 s. The index uses 1,911,296 bytes (131,072 for vectors and 1,780,224 for links). [CSV](../bench/results/random_2d.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query | Speedup | Dataset checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 10,000.0 | 45.729 | 1.00× | 100.00% |
| HNSW | 16 | 100.00% | 123.0 | 6.442 | 7.10× | 1.23% |
| HNSW | 32 | 100.00% | 151.9 | 8.619 | 5.31× | 1.52% |
| HNSW | 64 | 100.00% | 204.1 | 17.718 | 2.58× | 2.04% |
| HNSW | 128 | 100.00% | 295.8 | 33.614 | 1.36× | 2.96% |
| HNSW | 192 | 100.00% | 380.3 | 48.220 | 0.95× | 3.80% |
| HNSW | 256 | 100.00% | 461.2 | 62.699 | 0.73× | 4.61% |

### Uniform 128D, 10,000 vectors · simple

Build 4.547 s. The index uses 9,967,424 bytes (8,388,608 for vectors and 1,578,816 for links). [CSV](../bench/results/random_128d_simple.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query | Speedup | Dataset checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 10,000.0 | 908.439 | 1.00× | 100.00% |
| HNSW | 16 | 38.58% | 571.1 | 88.943 | 10.21× | 5.71% |
| HNSW | 32 | 54.44% | 928.2 | 151.982 | 5.98× | 9.28% |
| HNSW | 64 | 71.83% | 1,521.5 | 237.170 | 3.83× | 15.21% |
| HNSW | 128 | 86.04% | 2,519.5 | 416.615 | 2.18× | 25.19% |
| HNSW | 192 | 92.27% | 3,322.4 | 592.151 | 1.53× | 33.22% |
| HNSW | 256 | 95.09% | 3,983.9 | 713.590 | 1.27× | 39.84% |

### Uniform 128D, 10,000 vectors · heuristic

Build 8.104 s. The index uses 10,065,280 bytes (8,388,608 for vectors and 1,676,672 for links). [CSV](../bench/results/random_128d.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query | Speedup | Dataset checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 10,000.0 | 897.810 | 1.00× | 100.00% |
| HNSW | 16 | 37.40% | 594.3 | 86.322 | 10.40× | 5.94% |
| HNSW | 32 | 54.12% | 972.3 | 147.853 | 6.07× | 9.72% |
| HNSW | 64 | 72.28% | 1,613.5 | 248.473 | 3.61× | 16.14% |
| HNSW | 128 | 87.60% | 2,696.8 | 437.255 | 2.05× | 26.97% |
| HNSW | 192 | 93.69% | 3,589.5 | 611.482 | 1.47× | 35.89% |
| HNSW | 256 | 96.39% | 4,330.2 | 781.103 | 1.15× | 43.30% |

### Clustered 128D, 10,000 vectors · heuristic

Build 3.075 s. The index uses 10,092,672 bytes (8,388,608 for vectors and 1,704,064 for links). [CSV](../bench/results/clustered_128d_10000.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query | Speedup | Dataset checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 10,000.0 | 897.851 | 1.00× | 100.00% |
| HNSW | 16 | 98.55% | 229.0 | 40.936 | 21.93× | 2.29% |
| HNSW | 32 | 99.87% | 254.3 | 52.285 | 17.17× | 2.54% |
| HNSW | 64 | 100.00% | 267.7 | 68.258 | 13.15× | 2.68% |
| HNSW | 128 | 100.00% | 283.9 | 90.737 | 9.90× | 2.84% |
| HNSW | 192 | 100.00% | 333.8 | 106.643 | 8.42× | 3.34% |
| HNSW | 256 | 100.00% | 581.8 | 174.715 | 5.14× | 5.82% |

### Clustered 128D, 100,000 vectors · heuristic

Build 68.684 s. The index uses 83,907,912 bytes (67,108,864 for vectors and 16,799,048 for links). [CSV](../bench/results/clustered_128d_100000.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query | Speedup | Dataset checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 100,000.0 | 9,099.939 | 1.00× | 100.00% |
| HNSW | 16 | 71.49% | 503.8 | 123.082 | 73.93× | 0.50% |
| HNSW | 32 | 86.85% | 755.2 | 194.473 | 46.79× | 0.76% |
| HNSW | 64 | 96.33% | 1,124.6 | 311.933 | 29.17× | 1.12% |
| HNSW | 128 | 99.30% | 1,546.0 | 473.303 | 19.23× | 1.55% |
| HNSW | 192 | 99.68% | 1,764.1 | 570.492 | 15.95× | 1.76% |
| HNSW | 256 | 99.94% | 1,890.3 | 630.958 | 14.42× | 1.89% |

### SIFT 128D, 100,000 vectors · heuristic

Build 91.199 s. Memory was 68.887 MB (51.200 MB of vectors used and 17.687 MB of links). Reference results came from an exact scan of the first 100,000 base vectors. [CSV](../bench/results/sift_100k.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query |
| --- | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 100,000.00 | 10,222.616 |
| HNSW | 16 | 90.25% | 444.22 | 120.490 |
| HNSW | 32 | 96.41% | 688.62 | 192.936 |
| HNSW | 64 | 99.09% | 1,126.35 | 335.109 |
| HNSW | 128 | 99.89% | 1,869.45 | 621.087 |
| HNSW | 192 | 99.97% | 2,510.18 | 984.246 |
| HNSW | 256 | 100.00% | 3,087.25 | 1,010.029 |
| HNSW | 512 | 100.00% | 5,006.61 | 1,719.594 |

### SIFT 128D, 1,000,000 vectors · heuristic

Build 1,437.137 s. Memory was 688.075 MB (512.000 MB of vectors used and 176.075 MB of links). The run used the shipped reference. An exact check of the first 100 queries found 99 identical ID sets and one tied set at the rank-10 boundary. Both SIFT brute-force rows time an exact scan for all 1,000 queries. [CSV](../bench/results/sift_1m.csv)

| Method | efSearch | Recall@10 | Evaluations/query | µs/query |
| --- | ---: | ---: | ---: | ---: |
| Brute force | — | 100.00% | 1,000,000.00 | 110,266.514 |
| HNSW | 16 | 80.13% | 536.88 | 220.083 |
| HNSW | 32 | 90.49% | 830.65 | 390.499 |
| HNSW | 64 | 96.48% | 1,374.25 | 578.361 |
| HNSW | 128 | 98.88% | 2,371.57 | 1,127.107 |
| HNSW | 192 | 99.62% | 3,281.60 | 1,525.584 |
| HNSW | 256 | 99.81% | 4,133.30 | 1,889.126 |
| HNSW | 512 | 99.92% | 7,167.89 | 3,243.714 |

## Heuristic vs. simple neighbour selection

On the shared uniform 128D workload, heuristic recall was lower at widths 16 and 32 and higher from width 64 onward. At width 256 it reached 96.39% versus 95.09% for simple selection, with 4,330.2 versus 3,983.9 evaluations per query. The heuristic took 8.104 s to build versus 4.547 s for simple selection.

The instrumented runs are included in the [sanitizer log](../bench/results/sanitizer.log). Their tables use sanitizer timings.

## Index persistence

The version 1 file begins with a 44-byte header. It contains the `HNSW` magic, version, dimension, metric, `M`, vector count, highest layer, entry ID, construction width, neighbour mode, and current random-generator state. Header fields are little-endian 32-bit words. An empty index uses all-one bits for its highest layer and entry ID.

The header is followed by contiguous IEEE binary32 vectors in ID order. Each node record stores its highest layer, then its adjacency lists starting at layer 0. Each list stores a count followed by the neighbour IDs in traversal order. The loader validates the header, vector values, and graph links. It restores stored vector bits and adjacency order so a reloaded index can match the original search results and continue inserting nodes with the same seed state.

The round-trip tests compare 1,000 queries for squared L2 with the heuristic and another 1,000 for cosine with closest-M. They check result IDs and distance bits and then verify that subsequent insertions produce the same graph.

## Limitations

- HNSW is approximate. Recall changes with the dataset and search width. At width 64 the heuristic reached 72.28% on uniform 128D and 100.00% on clustered 128D at the same 10,000-vector size. Uniform 128D was the hardest of the measured 10,000-vector synthetic cases.
- Build time and resident memory grow with the index. At 1M SIFT vectors, the vector and link buffers alone used 688.075 MB, and the build took 1,437.137 s.
- Ingest searches extracted text. Scanned pages without a text layer are skipped, and embedded images are outside the extraction pipeline.
- The tables cover one machine and one graph seed. They do not measure variation across hardware, seeds, or query sets.
