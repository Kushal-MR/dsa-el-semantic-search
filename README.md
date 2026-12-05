# Intelligent Search for Study Notes

Search your study notes by meaning in a local browser app. Python extracts text from PDF, HTML, Word, and PowerPoint files and embeds it with all-MiniLM-L6-v2. A C11 HNSW index ranks nearby chunks. The interface links back to notes and shows how HNSW compares with brute-force search.

## Build and test

Use GCC and GNU Make. Run these commands from the project root on Linux or macOS.

```sh
make -C c all test
make -C c bench
```

On Windows, use the 64-bit MSYS2 MinGW GCC and Make. The default MSYS2 installation uses `C:\msys64\mingw64\bin`. Run these commands in PowerShell.

```powershell
$env:Path = 'C:\msys64\mingw64\bin;' + $env:Path
mingw32-make -C c all test
mingw32-make -C c bench
```

The `lib` target builds `c/build/libhnsw.so` on Unix or `c/build/libhnsw.dll` on Windows. The `cli` target builds `c/build/hnsw_cli` or `c/build/hnsw_cli.exe`. The `test` target runs the unit tests and the CLI smoke test. The `bench` target runs the five standard benchmark configurations, prints a table for each, and writes the results under `bench/results`.

Use a compiler with both AddressSanitizer and UndefinedBehaviorSanitizer runtimes to run the sanitizer build.

```sh
make -C c sanitize
make -C c sanitize-bench
```

With LLVM-MinGW on Windows, add its `bin` directory to `PATH` so the sanitizer DLL can load. Use the following commands. The Windows sanitizer build also tracks live project allocations at exit.

```powershell
mingw32-make -C c CC=clang sanitize
mingw32-make -C c CC=clang sanitize-bench
```

Sanitized benchmark CSVs have the suffix `_sanitized.csv`.

## Test the Python wrapper

Build the normal shared library with `mingw32-make -C c lib` on Windows or `make -C c lib` on Linux. With NumPy and pytest installed, run `python -m pytest -s tests/test_wrapper.py` from the project root. Use `from python.hnsw_wrapper import HNSWIndex` to open an index from Python. Use the index as a context manager to release its C memory when leaving the block.

## Search the sample notes

Build the normal shared library and install `python/requirements.txt` into your Python environment. The first ingest uses the Hugging Face model download flag.

```powershell
python -m pip install -r python/requirements.txt
python -m python.ingest --download-model
python -m python.query_cli "how does the browser back button remember pages"
python -m pytest tests/test_wrapper.py tests/test_ingest.py
```

The model cache is in `.cache/models`. It lets later ingest and query runs work offline. Place PDF, HTML, HTM, DOCX, or PPTX files in `Notes/<Subject>/` or its subfolders. Ingest maps the folder `1` to DSA. If `Notes/` does not exist, ingest creates the sample notes. The default output directory is `artifacts/`, where ingest writes `vectors.npy`, `meta.json` and `index.bin`. Use `--notes-dir` and `--output-dir` to choose a separate corpus and its output location.

## Open the local web app

After the first ingest, run `python -m python.server` from the project root and open <http://127.0.0.1:8000/>. The app supports page links, related notes, and a replay of the C search trace. Select **Reindex notes** after adding or updating notes. The server keeps the previous index available until the replacement is ready.

Notes Galaxy plots one dot per chunk using a two-dimensional NumPy PCA projection. Ingest writes the coordinates to `artifacts/projection.json`. Pan by dragging, and zoom with the wheel or the buttons. Click a dot to open its note card. A search outlines the matching dots and overlays the trace. **Related** highlights outgoing layer-0 neighbours in amber.

Select **Run race** to compare HNSW with a brute-force scan over the same query vector. HNSW's counter follows distance evaluations in the trace. The brute-force counter illustrates a sequential scan. The displayed times come from the C searches and exclude embedding and replay. Recall is the fraction of exact matches recovered by HNSW.

With the model cached and the normal shared library built, run `python -m pytest -s tests/test_wrapper.py tests/test_ingest.py tests/test_server.py` to test the wrapper, ingest, and web API.

## Run a custom benchmark

```powershell
./c/build/hnsw_cli.exe bench --n 10000 --dim 128 --m 16 --ef-construction 200 --ef-search '16,32,64,128,192,256' --queries 1000 --seed 42 --metric l2 --dataset uniform --neighbour heuristic --csv bench/results/random_128d.csv
```

## SIFT1M benchmark

Extract `sift_base.fvecs`, `sift_query.fvecs`, and `sift_groundtruth.ivecs` from the
TexMex `sift.tar.gz` archive into `bench/datasets/sift/sift/`. On Linux run:

```sh
make -C c BUILD=build/sift sift
./c/build/sift/sift_bench bench/datasets/sift/sift 100000 bench/results/sift_100k.csv
./c/build/sift/sift_bench bench/datasets/sift/sift 1000000 bench/results/sift_1m.csv
python bench/plot_sift.py
```

On Windows use `mingw32-make` with an x64 toolchain and run `sift_bench.exe`.
Plotting requires Matplotlib. Both stages use the first 1,000 queries. The 100k
stage computes its reference top-10 against the first 100,000 base vectors. The
1M stage uses the shipped ground truth and checks its top-10 sets against brute
force for the first 100 queries. Brute-force timing in both stages comes from
all 1,000 queries against the index's resident vector array. Reported memory is
the sum of used vector bytes and allocated adjacency ID bytes.

On Unix, use `./c/build/hnsw_cli` and the same arguments. The other options include `--neighbour simple` for closest-M selection, `--dataset clustered` for a Gaussian mixture, and `--metric cosine` for cosine search. Use `--csv -` for machine-readable stdout. The CLI's `test` subcommand runs a small end-to-end check for both metrics.

## Use the C API

- `hnsw_create` sets the dimension, metric, graph degree parameter `M`, construction search width, and seed. It defaults to heuristic neighbour selection. Use `hnsw_create_with_mode` to choose either mode explicitly.
- `hnsw_insert` copies a vector and returns its sequential ID, starting at zero.
- `hnsw_search` returns the number of results written to the ID and distance arrays. Allocate room for at least `min(k, index size)` entries.
- `hnsw_search_trace` returns the same results and records events up to the caller's trace capacity. The truncation flag indicates that there were more events. Edge events carry the outgoing adjacency source as `from_id`. A layer drop records the same node and its distance on the new lower layer, with `from_id=-1`. The next edge on that layer has its own event. Entry and final result events also use `from_id=-1`. `hnsw_get_neighbours` copies the outgoing IDs at a requested layer.
- `bruteforce_search` takes a contiguous array of finite vectors and returns the exact top-k for the chosen metric.
- `hnsw_save` writes one binary index file and returns 1 on success. `hnsw_load` returns an index ready for search and insertion, or `NULL` if the file cannot be loaded.
- `hnsw_free` releases the graph, vectors, and scratch buffers.

Lower distances are closer. Cosine search normalizes vectors on insertion and normalizes each query once. It gives a zero vector cosine distance 1. Calls using the same index must be serialized because the index reuses its search workspace.

See [report notes](docs/REPORT_NOTES.md) for the algorithm, data structures, file format, complexity, and benchmark results.
