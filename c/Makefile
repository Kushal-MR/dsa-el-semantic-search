# Builds the C library, benchmark CLI, and tests with no external libraries.
CC = gcc
CFLAGS ?= -O2
BUILD ?= build
CPPFLAGS += -I.
C_STANDARD = c11
BASE_CFLAGS = -std=$(C_STANDARD) -Wall -Wextra -Werror
LDLIBS += -lm

ifeq ($(OS),Windows_NT)
EXE = .exe
LIBRARY = libhnsw.dll
LIB_EXPORT_FLAGS = -Wl,--exclude-all-symbols
else
EXE =
LIBRARY = libhnsw.so
CPPFLAGS += -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64
BASE_CFLAGS += -fPIC -fvisibility=hidden
endif

CORE = distance heap vector_store bruteforce hnsw hnsw_io
TESTS = test_distance test_heap test_search_layer test_recall test_persistence test_trace test_delete
CORE_OBJECTS = $(addprefix $(BUILD)/,$(addsuffix .o,$(CORE)))
TEST_OBJECTS = $(addprefix $(BUILD)/,$(addsuffix .o,$(TESTS)))
TEST_BINS = $(addprefix $(BUILD)/,$(addsuffix $(EXE),$(TESTS)))
CLI = $(BUILD)/hnsw_cli$(EXE)
SIFT = $(BUILD)/sift_bench$(EXE)
BENCH_RESULTS = ../bench/results
BENCH_SUFFIX =
BENCH_FLAGS = --metric l2 --m 16 --ef-construction 200 --ef-search 16,32,64,128,192,256 --queries 1000 --seed 42
SANITIZE_FLAGS = -fsanitize=address,undefined
ifeq ($(OS),Windows_NT)
SANITIZE_TRACKING = TRACK_ALLOCATIONS=1
endif
ifeq ($(TRACK_ALLOCATIONS),1)
TRACKER = $(BUILD)/allocation_tracker.o
TRACKER_DEFINES = -Dmalloc=tracked_malloc -Dcalloc=tracked_calloc -Drealloc=tracked_realloc -Dfree=tracked_free
endif

.PHONY: all lib cli test bench sift sanitize sanitize-bench
all: lib cli
lib: $(BUILD)/$(LIBRARY)
cli: $(CLI)
sift: $(SIFT)

ifeq ($(OS),Windows_NT)
# Older MinGW.org headers hide _fdopen and _fileno in strict ISO C mode.
$(BUILD)/hnsw_io.o: C_STANDARD = gnu11
endif

$(BUILD):
	mkdir "$@"

$(BUILD)/%.o: %.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(TRACKER_DEFINES) $(BASE_CFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_%.o: ../tests/test_%.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(TRACKER_DEFINES) $(BASE_CFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/allocation_tracker.o: ../tests/allocation_tracker.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(BASE_CFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/$(LIBRARY): $(CORE_OBJECTS) $(TRACKER) Makefile
	$(CC) $(LDFLAGS) -static-libgcc $(LIB_EXPORT_FLAGS) -shared $(filter %.o,$^) -o $@ $(LDLIBS)

$(CLI): $(BUILD)/main_cli.o $(CORE_OBJECTS) $(TRACKER)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/sift_bench.o: ../bench/sift_bench.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(BASE_CFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(SIFT): $(BUILD)/sift_bench.o $(CORE_OBJECTS) $(TRACKER)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(TEST_BINS): $(BUILD)/%$(EXE): $(BUILD)/%.o $(CORE_OBJECTS) $(TRACKER)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

test: $(TEST_BINS) $(CLI)
	"./$(BUILD)/test_distance$(EXE)"
	"./$(BUILD)/test_heap$(EXE)"
	"./$(BUILD)/test_search_layer$(EXE)"
	"./$(BUILD)/test_recall$(EXE)"
	"./$(BUILD)/test_persistence$(EXE)" "$(BUILD)/test_persistence.hnsw"
	"./$(BUILD)/test_trace$(EXE)"
	"./$(BUILD)/test_delete$(EXE)"
	"./$(CLI)" test

$(BENCH_RESULTS):
	mkdir "$@"

bench: $(CLI) | $(BENCH_RESULTS)
	"./$(CLI)" bench $(BENCH_FLAGS) --dataset uniform --dim 2 --n 10000 --neighbour heuristic --csv "$(BENCH_RESULTS)/random_2d$(BENCH_SUFFIX).csv"
	"./$(CLI)" bench $(BENCH_FLAGS) --dataset uniform --dim 128 --n 10000 --neighbour simple --csv "$(BENCH_RESULTS)/random_128d_simple$(BENCH_SUFFIX).csv"
	"./$(CLI)" bench $(BENCH_FLAGS) --dataset uniform --dim 128 --n 10000 --neighbour heuristic --csv "$(BENCH_RESULTS)/random_128d$(BENCH_SUFFIX).csv"
	"./$(CLI)" bench $(BENCH_FLAGS) --dataset clustered --dim 128 --n 10000 --neighbour heuristic --csv "$(BENCH_RESULTS)/clustered_128d_10000$(BENCH_SUFFIX).csv"
	"./$(CLI)" bench $(BENCH_FLAGS) --dataset clustered --dim 128 --n 100000 --neighbour heuristic --csv "$(BENCH_RESULTS)/clustered_128d_100000$(BENCH_SUFFIX).csv"

sanitize sanitize-bench:
	$(MAKE) BUILD=build-sanitize $(SANITIZE_TRACKING) CFLAGS="-O1 -g $(SANITIZE_FLAGS) -fno-sanitize-recover=all -fno-omit-frame-pointer" LDFLAGS="$(SANITIZE_FLAGS)" $(if $(filter sanitize-bench,$@),bench BENCH_SUFFIX=_sanitized,test)

-include $(CORE_OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d) $(BUILD)/main_cli.d $(BUILD)/sift_bench.d
